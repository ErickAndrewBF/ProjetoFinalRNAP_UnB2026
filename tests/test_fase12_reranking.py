"""Pruebas del motor de re-ranking de la Fase 12 (``scripts/run_reranking.py``).

Migradas de ``/tmp/fase12_check.py`` (Fase 14). Cubren la resolución de la CLI,
el índice de vecinos por clase (``exact`` y ``faiss``), la rejilla del PCNN,
las afinidades del motor de compresión, la regla ``Score = P_C * mean_m a`` y
la escritura de los artefactos JSON.

Ejecución::

    env/bin/python -m unittest tests.test_fase12_reranking -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from tests.helpers import has_faiss, load_script

RR = load_script("run_reranking")

N_TRAIN, N_TEST, D, C = 60, 12, 16, 2
F = torch.nn.functional


class RerankingEngineTest(unittest.TestCase):
    """Motor de re-ranking de la Fase 12 (sin checkpoints reales)."""

    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(0)
        cls.E_train = F.normalize(torch.randn(N_TRAIN, D), dim=1)
        cls.E_test = F.normalize(torch.randn(N_TEST, D), dim=1)
        cls.y_train = torch.tensor([0] * (N_TRAIN // 2) + [1] * (N_TRAIN // 2))
        cls.y_test = torch.tensor([i % C for i in range(N_TEST)])
        cls.probabilities = torch.softmax(torch.randn(N_TEST, C), dim=1)
        cls.index = RR.build_class_index(
            "exact", cls.E_train, cls.y_train, metric="cosine"
        )
        cls.class_ids, cls.class_probs = RR.pcnn_candidate_classes(
            cls.probabilities, 2
        )
        cls.grid, cls.grid_scores = RR.pcnn_neighbors(
            cls.index, cls.E_test, cls.class_ids, 2
        )
        cls.scorer = RR.build_compression_scorer(
            "zstd", "ncd", method="sax", n_bins=16, train_features=cls.E_train
        )
        cls.affinities = RR.compression_affinities(
            cls.scorer, cls.E_test, cls.E_train, cls.grid
        )
        cls.pred, cls.conf, cls.scores = RR.rerank_pcnn(
            cls.class_ids, cls.class_probs, cls.affinities, num_classes=C
        )

    # -- 1. resolución de la CLI ------------------------------------------ #
    def test_resolve_cli_metrics(self) -> None:
        """``--metric`` se enruta al k-NN o al compresor (Fase 12)."""
        self.assertEqual(RR.resolve_cli_metrics("ncd"), ("cosine", "ncd"))
        self.assertEqual(RR.resolve_cli_metrics("l2"), ("l2", None))
        self.assertEqual(RR.resolve_cli_metrics(), ("cosine", None))
        self.assertEqual(RR.resolve_cli_metrics("cdm", "l2"), ("l2", "cdm"))
        with self.assertRaises(ValueError):
            RR.resolve_cli_metrics("euclidean")

    def test_resolve_rerank_mode(self) -> None:
        """El modo por defecto depende del motor de similitud."""
        self.assertEqual(RR.resolve_rerank_mode(None, "compression"), "pcnn")
        self.assertEqual(RR.resolve_rerank_mode(None, "comparator_s"), "poe")

    # -- 2. índice por clase ---------------------------------------------- #
    def test_class_index(self) -> None:
        """Índice por clase: forma, vecinos y coherencia de las etiquetas."""
        index = self.index
        self.assertEqual(index.backend, "exact")
        self.assertEqual(index.classes, (0, 1))
        self.assertEqual(index.class_counts(), {0: 30, 1: 30})
        self.assertEqual(len(index), N_TRAIN)

        ids, scores = index.search(self.E_test, 0, 3)
        self.assertEqual(tuple(ids.shape), (N_TEST, 3))
        self.assertTrue(bool((self.y_train[ids] == 0).all()))
        self.assertTrue(bool((scores[:, 0] >= scores[:, -1]).all()))

        ids_l2, _ = RR.build_class_index(
            "exact", self.E_train, self.y_train, metric="l2"
        ).search(self.E_test, 1, 2)
        self.assertTrue(bool((self.y_train[ids_l2] == 1).all()))

    def test_class_index_backends(self) -> None:
        """``auto`` usa faiss si está instalado; ``faiss`` explícito también."""
        backend = RR.build_class_index("auto", self.E_train, self.y_train).backend
        self.assertEqual(backend, "faiss" if has_faiss() else "exact")
        if not has_faiss():
            with self.assertRaises(SystemExit):
                RR.build_class_index("faiss", self.E_train, self.y_train)
            return
        faiss_index = RR.build_class_index("faiss", self.E_train, self.y_train)
        self.assertEqual(faiss_index.backend, "faiss")
        ids, scores = faiss_index.search(self.E_test, 0, 2)
        exact_ids, _ = self.index.search(self.E_test, 0, 2)
        self.assertTrue(bool(torch.equal(ids, exact_ids)), (ids, exact_ids))
        self.assertEqual(tuple(scores.shape), (N_TEST, 2))

    # -- 3. rejilla del PCNN ---------------------------------------------- #
    def test_pcnn_candidate_classes(self) -> None:
        """Top-``K`` clases de ``C`` y sus probabilidades."""
        self.assertEqual(tuple(self.class_ids.shape), (N_TEST, 2))
        self.assertTrue(
            torch.allclose(
                self.class_probs, self.probabilities.gather(1, self.class_ids)
            )
        )

    def test_pcnn_neighbors(self) -> None:
        """``n`` vecinos por clase candidata (Fase 12, sección 3)."""
        self.assertEqual(tuple(self.grid.shape), (N_TEST, 2, 2))
        self.assertEqual(tuple(self.grid_scores.shape), (N_TEST, 2, 2))
        self.assertTrue(
            bool((self.y_train[self.grid] == self.class_ids.unsqueeze(-1)).all())
        )
        grid1, _ = RR.pcnn_neighbors(self.index, self.E_test, self.class_ids, 1)
        self.assertEqual(tuple(grid1.shape), (N_TEST, 2, 1))
        self.assertTrue(bool(torch.equal(grid1[:, :, 0], self.grid[:, :, 0])))

    # -- 4. afinidades y regla PCNN --------------------------------------- #
    def test_compression_affinities(self) -> None:
        """Afinidades del motor informacional en ``[0, 1]`` y caché poblada."""
        self.assertTrue(self.scorer.categorizer.fitted)
        self.assertEqual(tuple(self.affinities.shape), (N_TEST, 2, 2))
        self.assertTrue(bool((self.affinities >= 0).all()))
        self.assertTrue(bool((self.affinities <= 1).all()))
        self.assertTrue(bool(torch.isfinite(self.affinities).all()))
        stats = self.scorer.cache_stats()
        self.assertEqual(stats["cached_payloads"], stats["compressions"], stats)
        self.assertEqual(int(self.scorer.train_compressed_lengths.size), N_TRAIN)

    def test_rerank_pcnn(self) -> None:
        """``Score(c_k) = P_C(c_k) * mean_m Affinity(x, nn_{c_k,m})``."""
        self.assertEqual(tuple(self.pred.shape), (N_TEST,))
        self.assertTrue(bool((self.conf >= 0).all() and (self.conf <= 1).all()))
        self.assertEqual(tuple(self.scores.shape), (N_TEST, C))
        self.assertTrue(
            bool(
                (
                    (self.pred == self.class_ids[:, 0])
                    | (self.pred == self.class_ids[:, 1])
                ).all()
            )
        )
        manual = torch.zeros(N_TEST, C).scatter(
            1, self.class_ids, self.class_probs * self.affinities.mean(dim=2)
        )
        self.assertTrue(torch.allclose(self.scores, manual, atol=1e-6))

    def test_other_compressors(self) -> None:
        """Otros compresores y métricas del motor (ncd/clm/cdm)."""
        for compressor, metric in (("zstd", "ncd"), ("lz4", "clm"), ("gzip", "cdm")):
            with self.subTest(compressor=compressor, metric=metric):
                motor = RR.build_compression_scorer(
                    compressor, metric, train_features=self.E_train
                )
                affinities = RR.compression_affinities(
                    motor, self.E_test[:4], self.E_train, self.grid[:4]
                )
                self.assertEqual(tuple(affinities.shape), (4, 2, 2))
                self.assertTrue(bool(torch.isfinite(affinities).all()))

    # -- 5. artefactos ----------------------------------------------------- #
    def _pcnn_section(self) -> dict:
        """Bloque de trazabilidad del PCNN para ``metrics.json``."""
        return RR.pcnn_settings(
            similarity_engine="compression",
            pcnn_k=2,
            pcnn_n=2,
            knn_backend=self.index.backend,
            knn_metric="cosine",
            n_candidates=20,
            scorer=self.scorer,
        )

    def test_metrics_payload(self) -> None:
        """``metrics.json`` serializable con los bloques de la Fase 12."""
        report = RR.classification_metrics(self.pred, self.y_test)
        section = self._pcnn_section()
        section["accuracy"] = {"acc1": RR._round_optional(report.get("acc1"))}
        payload = RR.build_metrics_payload(
            report,
            {"K1": 50.0, "K3": 60.0},
            {"K1": {"acc_af": 50.0, "acc_cc": 50.0}},
            rerank_mode="pcnn",
            rerank_report=report,
            metric="cosine",
            n_candidates=20,
            k=5,
            similarity_engine="compression",
            info_metric="ncd",
            pcnn_section=section,
        )
        self.assertTrue(len(json.dumps(payload, allow_nan=False)))
        self.assertEqual(payload["pcnn"]["protocol"], "pcnn")
        self.assertEqual(payload["settings"]["similarity_engine"], "compression")
        self.assertEqual(payload["settings"]["info_metric"], "ncd")
        self.assertIn("pcnn", payload["rerank"])

    def test_predictions_payload(self) -> None:
        """``predictions.json`` incluye el bloque ``pcnn`` por muestra."""

        class _FakeDataset:
            def __init__(self, n: int) -> None:
                self.samples = [(f"img_{i}.jpg", i % C) for i in range(n)]

            def __len__(self) -> int:
                return len(self.samples)

        payload = RR.build_predictions_payload(
            _FakeDataset(N_TEST),
            self.y_test,
            self.probabilities.argmax(dim=1),
            self.probabilities.max(dim=1).values,
            self.grid[:, 0, :],
            pred_rerank=self.pred,
            conf_rerank=self.conf,
            y_train=self.y_train,
            pcnn={
                "class_ids": self.class_ids,
                "class_probabilities": self.class_probs,
                "neighbors": self.grid,
                "affinities": self.affinities,
                "scores": self.scores,
            },
        )
        self.assertTrue(len(json.dumps(payload, allow_nan=False)))
        self.assertIn("pcnn", payload["samples"][0])
        self.assertEqual(
            payload["samples"][0]["pcnn"]["classes"], self.class_ids[0].tolist()
        )
        self.assertEqual(
            set(payload["samples"][0]["pcnn"]["scores"]), set(RR.CLASS_NAMES)
        )

    def test_write_artifacts(self) -> None:
        """``write_artifacts`` escribe config/metrics/predictions/compression."""
        report = RR.classification_metrics(self.pred, self.y_test)
        payload = RR.build_metrics_payload(
            report,
            {"K1": 50.0},
            {},
            rerank_mode="pcnn",
            rerank_report=report,
            metric="cosine",
            n_candidates=20,
            k=5,
            similarity_engine="compression",
            info_metric="ncd",
            pcnn_section=self._pcnn_section(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = RR.write_artifacts(
                out,
                {"version": "test", "phase": 14},
                payload,
                {"samples": []},
                extra_payloads={"compression": {"scorer": self.scorer.to_dict()}},
            )
            for name in ("config", "metrics", "predictions", "compression"):
                self.assertTrue(paths[name].is_file(), name)
            saved = json.loads(paths["metrics"].read_text(encoding="utf-8"))
            self.assertEqual(saved["pcnn"]["similarity_engine"], "compression")


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
