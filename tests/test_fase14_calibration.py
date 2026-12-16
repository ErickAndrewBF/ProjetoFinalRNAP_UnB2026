"""Pruebas de la Fase 14: calibración dinámica de ``tau`` y CLI.

Cubren la sección 3 de ``cline_docs/plan_fase14.md``:

* :meth:`src.compression_scorer.CompressionScorer.calibrate_tau_from_pairs`
  (núcleo compartido con ``calibrate_tau``);
* :func:`scripts.run_reranking.calibration_pairs_knn` (pares consulta -> vecino
  de su clase, sin ``self``, deterministas);
* :func:`scripts.run_reranking.calibrate_compression_tau` en los modos
  ``none``/``random``/``knn`` y su documentación en ``compression.json``;
* los flags ``--calibrate-tau``/``--calibrate-percentile``/``--calibrate-target``.

Ejecución::

    env/bin/python -m unittest tests.test_fase14_calibration -v
"""

from __future__ import annotations

import argparse
import doctest
import importlib
import json
import unittest

import numpy as np
import torch

from src.compression_scorer import DEFAULT_AFFINITY_TAU, CompressionScorer, to_affinity
from tests.helpers import load_script

RR = load_script("run_reranking")

N_TRAIN, D, N_CLASSES = 120, 64, 2
F = torch.nn.functional


def clustered_embeddings(seed: int = 0):
    """Embeddings con dos conglomerados (uno por clase) y ruido controlado.

    Es el régimen que motiva el modo ``knn``: el vecino de la misma clase queda
    mucho más cerca que un par aleatorio del conjunto.
    """
    torch.manual_seed(seed)
    centres = F.normalize(torch.randn(N_CLASSES, D), dim=1)
    labels = torch.tensor([index % N_CLASSES for index in range(N_TRAIN)])
    noise = 0.35 * torch.randn(N_TRAIN, D)
    return F.normalize(centres[labels] + noise, dim=1), labels


def make_args(**overrides) -> argparse.Namespace:
    """``argparse.Namespace`` con los flags de calibración de la CLI."""
    values = {
        "calibrate_tau": "none",
        "calibrate_percentile": 95.0,
        "calibrate_target": 0.05,
        "calibrate_samples": 20,
        "calibrate_neighbors": 2,
        "knn_backend": "exact",
        "pcnn_n": 1,
        "seed": 0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class CalibrateTauFromPairsTest(unittest.TestCase):
    """Calibración sobre pares explícitos en el motor de compresión."""

    PAIRS = [
        ("ABCDEFGH" * 8, "ABCDEFGH" * 8 + "IJ"),
        ("0123456789" * 6, "ABCDEFGH" * 8),
        ("ABCDEFGH" * 8, "0123456789" * 6),
    ]

    def test_invariants(self) -> None:
        """``source``, número de pares y ``tau = -ln(target) / d_ref``."""
        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        tau = scorer.calibrate_tau_from_pairs(self.PAIRS)
        record = scorer.tau_calibration
        self.assertIsNotNone(record)
        self.assertEqual(record["source"], "knn")
        self.assertEqual(record["pairs"], len(self.PAIRS))
        self.assertEqual(record["distances"], len(self.PAIRS))
        self.assertEqual(record["samples"], 3)  # cadenas distintas en los pares
        self.assertNotIn("max_samples", record)
        self.assertNotIn("seed", record)
        self.assertTrue(np.isclose(
            tau, -np.log(record["target_affinity"]) / record["distance_reference"]
        ))
        self.assertAlmostEqual(
            float(
                to_affinity(
                    np.array([record["distance_reference"]]), "exp", tau
                )[0]
            ),
            0.05,
            places=9,
        )

    def test_apply_and_source(self) -> None:
        """``apply=False`` no toca ``tau`` y ``source`` se puede etiquetar."""
        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        applied = scorer.calibrate_tau_from_pairs(self.PAIRS)
        dry = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        dry_tau = dry.calibrate_tau_from_pairs(self.PAIRS, apply=False)
        self.assertEqual(dry.tau, DEFAULT_AFFINITY_TAU)
        self.assertTrue(np.isclose(dry_tau, applied))
        self.assertIs(dry.tau_calibration["applied"], False)

        labelled = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        labelled.calibrate_tau_from_pairs(self.PAIRS, source="reales")
        self.assertEqual(labelled.tau_calibration["source"], "reales")

    def test_guards(self) -> None:
        """Sin pares el ``tau`` queda intacto; un par mal formado es ``ValueError``."""
        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        self.assertEqual(scorer.calibrate_tau_from_pairs([]), DEFAULT_AFFINITY_TAU)
        with self.assertRaises(ValueError):
            scorer.calibrate_tau_from_pairs([("solo-una",)])
        with self.assertRaises(ValueError):
            scorer.calibrate_tau_from_pairs(self.PAIRS, percentile=0.0)
        with self.assertRaises(ValueError):
            scorer.calibrate_tau_from_pairs(self.PAIRS, target_affinity=1.0)

    def test_degenerate_compressor(self) -> None:
        """Un compresor que siempre falla deja el diagnóstico con ``None``."""

        class _FailingCompressor:
            def get_compressed_length(self, payload: str) -> int:
                raise RuntimeError("fallo simulado")

        scorer = CompressionScorer(
            _FailingCompressor(), "ncd", affinity_mapping="exp"
        )
        self.assertEqual(
            scorer.calibrate_tau_from_pairs(self.PAIRS), DEFAULT_AFFINITY_TAU
        )
        self.assertEqual(scorer.tau_calibration["distances"], 0)
        self.assertIsNone(scorer.tau_calibration["distance_reference"])
        self.assertIs(scorer.tau_calibration["applied"], False)


class CalibrationPairsKnnTest(unittest.TestCase):
    """Pares ``(consulta, vecino de su clase)`` extraídos del índice."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.E_train, cls.y_train = clustered_embeddings()
        cls.index = RR.build_class_index(
            "exact", cls.E_train, cls.y_train, metric="cosine"
        )

    def test_pairs_are_local_and_valid(self) -> None:
        """Vecinos de la misma clase, sin ``self`` y en índices globales."""
        pairs = RR.calibration_pairs_knn(
            self.index, self.E_train, self.y_train, n_neighbors=2, max_samples=10
        )
        self.assertEqual(len(pairs), 20)
        self.assertEqual(len(pairs), len(set(pairs)))
        for query, neighbor in pairs:
            self.assertNotEqual(query, neighbor)
            self.assertEqual(int(self.y_train[query]), int(self.y_train[neighbor]))
            self.assertTrue(0 <= query < N_TRAIN and 0 <= neighbor < N_TRAIN)

    def test_pairs_deterministic(self) -> None:
        """Misma semilla -> mismos pares; otra semilla -> otro muestreo."""
        first = RR.calibration_pairs_knn(
            self.index, self.E_train, self.y_train, n_neighbors=1, max_samples=6
        )
        self.assertEqual(
            RR.calibration_pairs_knn(
                self.index, self.E_train, self.y_train, n_neighbors=1, max_samples=6
            ),
            first,
        )
        other = RR.calibration_pairs_knn(
            self.index,
            self.E_train,
            self.y_train,
            n_neighbors=1,
            max_samples=6,
            seed=11,
        )
        self.assertNotEqual(other, first)

    def test_empty_inputs(self) -> None:
        """Sin muestras de train no hay pares (no debe lanzar)."""
        self.assertEqual(
            RR.calibration_pairs_knn(
                self.index, self.E_train[:0], self.y_train[:0], max_samples=4
            ),
            [],
        )


class CalibrateCompressionTauTest(unittest.TestCase):
    """``calibrate_compression_tau``: modos ``none``/``random``/``knn``."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.E_train, cls.y_train = clustered_embeddings()
        cls.scorer = RR.build_compression_scorer(
            "zstd", "ncd", affinity_mapping="exp", train_features=cls.E_train
        )

    def _fresh_scorer(self) -> CompressionScorer:
        return RR.build_compression_scorer(
            "zstd", "ncd", affinity_mapping="exp", train_features=self.E_train
        )

    def test_mode_none(self) -> None:
        """``none`` no calibra ni toca ``tau``."""
        scorer = self._fresh_scorer()
        self.assertIsNone(
            RR.calibrate_compression_tau(
                make_args(), scorer, self.E_train, self.y_train
            )
        )
        self.assertEqual(scorer.tau, DEFAULT_AFFINITY_TAU)
        self.assertIsNone(scorer.tau_calibration)

    def test_mode_random(self) -> None:
        """``random`` usa ``calibrate_tau`` (pares aleatorios de train)."""
        scorer = self._fresh_scorer()
        record = RR.calibrate_compression_tau(
            make_args(calibrate_tau="random"), scorer, self.E_train, self.y_train
        )
        self.assertEqual(record["mode"], "random")
        self.assertEqual(record["source"], "random")
        self.assertIs(record["applied"], True)
        self.assertAlmostEqual(
            float(scorer.tau),
            float(-np.log(0.05) / record["distance_reference"]),
            places=6,
        )

    def test_mode_knn_is_local(self) -> None:
        """``knn`` calibra en el régimen local: ``d_ref`` menor y ``tau`` mayor."""
        random_scorer = self._fresh_scorer()
        random_record = RR.calibrate_compression_tau(
            make_args(calibrate_tau="random"),
            random_scorer,
            self.E_train,
            self.y_train,
        )
        scorer = self._fresh_scorer()
        record = RR.calibrate_compression_tau(
            make_args(calibrate_tau="knn", calibrate_neighbors=2),
            scorer,
            self.E_train,
            self.y_train,
            knn_metric="cosine",
        )
        self.assertEqual(record["mode"], "knn")
        self.assertEqual(record["source"], "knn")
        self.assertEqual(record["pairs"], 40)
        self.assertLess(
            record["distance_reference"], random_record["distance_reference"]
        )
        self.assertGreater(scorer.tau, random_scorer.tau)

    def test_neighbors_default_to_pcnn_n(self) -> None:
        """``calibrate_neighbors=None`` toma ``--pcnn-n``."""
        scorer = self._fresh_scorer()
        record = RR.calibrate_compression_tau(
            make_args(calibrate_tau="knn", calibrate_neighbors=None, pcnn_n=3),
            scorer,
            self.E_train,
            self.y_train,
        )
        self.assertEqual(record["pairs"], 3 * 20)

    def test_errors(self) -> None:
        """Modo desconocido -> ``ValueError``; motor sin ajustar -> ``RuntimeError``."""
        scorer = self._fresh_scorer()
        with self.assertRaises(ValueError):
            RR.calibrate_compression_tau(
                make_args(calibrate_tau="magia"), scorer, self.E_train, self.y_train
            )
        unfitted = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        with self.assertRaises(RuntimeError):
            RR.calibrate_compression_tau(
                make_args(calibrate_tau="random"), unfitted, self.E_train, self.y_train
            )


class CompressionPayloadTest(unittest.TestCase):
    """``compression.json`` documenta el mapeo distancia -> afinidad (Fase 14)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.E_train, cls.y_train = clustered_embeddings()
        cls.scorer = RR.build_compression_scorer(
            "zstd", "ncd", affinity_mapping="exp", train_features=cls.E_train
        )
        RR.calibrate_compression_tau(
            make_args(calibrate_tau="knn", calibrate_neighbors=1),
            cls.scorer,
            cls.E_train,
            cls.y_train,
        )

    def test_payload_documents_mapping(self) -> None:
        """``affinity_mapping``, ``tau`` y el bloque ``calibration`` completos."""
        payload = RR.compression_payload(
            self.scorer, make_args(calibrate_tau="knn"), "compression", "pcnn"
        )
        json.dumps(payload, allow_nan=False)  # serializable sin NaN/inf
        self.assertEqual(payload["phase"], 14)
        self.assertEqual(payload["affinity_mapping"], "exp")
        self.assertEqual(payload["tau"], self.scorer.tau)
        self.assertEqual(payload["tau_calibration"]["source"], "knn")
        calibration = payload["calibration"]
        self.assertEqual(calibration["mode"], "knn")
        self.assertIs(calibration["applied"], True)
        self.assertEqual(calibration["source"], "knn")
        self.assertEqual(calibration["percentile"], 95.0)
        self.assertEqual(calibration["target_affinity"], 0.05)
        self.assertEqual(calibration["max_samples"], 20)
        self.assertEqual(calibration["n_neighbors"], 2)
        self.assertEqual(payload["compressor"], "zstd")
        self.assertEqual(payload["metric"], "ncd")

    def test_payload_without_calibration(self) -> None:
        """Sin calibración el bloque lo declara explícitamente."""
        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="linear")
        payload = RR.compression_payload(
            scorer, make_args(), "compression", "pcnn"
        )
        self.assertEqual(payload["affinity_mapping"], "linear")
        self.assertEqual(payload["tau"], DEFAULT_AFFINITY_TAU)
        self.assertEqual(payload["calibration"]["mode"], "none")
        self.assertIs(payload["calibration"]["applied"], False)
        self.assertEqual(payload["tau_calibration"]["source"], "none")


class CalibrationCliTest(unittest.TestCase):
    """Flags de la CLI de ``scripts/run_reranking.py`` (Fase 14)."""

    def test_defaults(self) -> None:
        """Por defecto no se calibra y los hiperparámetros son los del plan."""
        args = RR.build_arg_parser().parse_args(["--classifier-ckpt", "x.pt"])
        self.assertEqual(args.calibrate_tau, "none")
        self.assertEqual(args.calibrate_percentile, 95.0)
        self.assertEqual(args.calibrate_target, 0.05)
        self.assertEqual(args.calibrate_samples, 30)
        self.assertIsNone(args.calibrate_neighbors)
        self.assertEqual(RR.VALID_CALIBRATION_MODES, ("none", "random", "knn"))
        self.assertEqual(RR.DEFAULT_CALIBRATE_PERCENTILE, 95.0)
        self.assertEqual(RR.DEFAULT_CALIBRATE_TARGET, 0.05)
        self.assertEqual(RR.DEFAULT_CALIBRATE_SAMPLES, 30)

    def test_choices(self) -> None:
        """``--calibrate-tau`` sólo admite los tres modos del plan."""
        parser = RR.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--classifier-ckpt", "x.pt",
                               "--calibrate-tau", "magia"])
        args = parser.parse_args(
            [
                "--classifier-ckpt", "x.pt",
                "--similarity-engine", "compression",
                "--affinity-mapping", "exp",
                "--calibrate-tau", "knn",
                "--calibrate-percentile", "90",
                "--calibrate-target", "0.1",
                "--calibrate-neighbors", "3",
            ]
        )
        self.assertEqual(args.calibrate_tau, "knn")
        self.assertEqual(args.calibrate_percentile, 90.0)
        self.assertEqual(args.calibrate_target, 0.1)
        self.assertEqual(args.calibrate_neighbors, 3)


class DoctestTest(unittest.TestCase):
    """Doctests del motor de compresión y del script de re-ranking."""

    def test_doctests(self) -> None:
        """``src.compression_scorer`` y ``scripts/run_reranking.py`` sin fallos."""
        modules = [importlib.import_module("src.compression_scorer")]
        if not hasattr(RR, "__doc__"):  # pragma: no cover - siempre presente
            self.fail("run_reranking sin docstring")
        modules.append(RR)
        for module in modules:
            with self.subTest(module=module.__name__):
                suite = doctest.DocTestSuite(module)
                result = unittest.TestResult()
                suite.run(result)
                failures = list(result.failures) + list(result.errors)
                self.assertFalse(failures, failures[:1])
                self.assertGreaterEqual(result.testsRun, 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
