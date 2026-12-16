"""Pruebas de la Fase 13: API del motor y scripts de evaluación.

Migradas de ``/tmp/fase13_check.py`` (Fase 14) y **adaptadas a pandas**: el CSV
se relee con ``pandas.read_csv`` y se comprueban los helpers vectorizados
(``to_frame``, ``sort_records``, ``best_by``, ``filter_records``).

Ejecución::

    env/bin/python -m unittest tests.test_fase13_evaluation -v
"""

from __future__ import annotations

import importlib
import inspect
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import src
from src import compression_scorer as cs
from src.compression_scorer import (
    DEFAULT_AFFINITY_TAU,
    CompressionScorer,
    smoke_test_scorer,
    to_affinity,
)

from tests.helpers import PROJECT_ROOT, load_script

EVALUATE = load_script("evaluate_experiments")
PLOT = load_script("plot_comparison")

#: Ejecución real de la Fase 13 (se omite si no está en disco).
REFERENCE_RUN = PROJECT_ROOT / "outputs/rerank/smoke_fase12_zstd_ncd"
EMBEDDINGS = REFERENCE_RUN / "embeddings.npz"


def _payloads(count: int = 60, seed: int = 7) -> list:
    """Cadenas reproducibles para las pruebas de calibración."""
    rng = np.random.default_rng(seed)
    alphabet = "ABCDEFGHIJKLMNOP"
    return [
        "".join(alphabet[int(symbol)] for symbol in rng.integers(0, 16, size=64))
        for _ in range(count)
    ]


class ScorerApiTest(unittest.TestCase):
    """Renombrado de la Fase 13 y superficie pública del paquete."""

    def test_smoke_test_rename(self) -> None:
        """``smoke_test_scorer`` sustituye a ``run_smoke_test`` en el motor."""
        self.assertIs(src.smoke_test_scorer, smoke_test_scorer)
        self.assertEqual(src.run_smoke_test.__module__, "src.categorizer")
        self.assertFalse(hasattr(cs, "run_smoke_test"))
        self.assertIn("smoke_test_scorer", cs.__all__)
        self.assertIn("smoke_test_scorer", src.__all__)

    def test_package_version(self) -> None:
        """La versión del paquete avanza con la fase (Fase 14 -> 0.8.0)."""
        self.assertEqual(src.__version__, "0.8.0")
        self.assertEqual(len(src.__all__), len(set(src.__all__)))


class CalibrateTauRandomTest(unittest.TestCase):
    """``calibrate_tau`` sobre pares aleatorios (protocolo de la Fase 13)."""

    def test_signature(self) -> None:
        """La firma pública no cambia en la Fase 14."""
        defaults = {
            name: parameter.default
            for name, parameter in inspect.signature(
                CompressionScorer.calibrate_tau
            ).parameters.items()
        }
        self.assertEqual(
            list(defaults),
            [
                "self",
                "sample_payloads",
                "percentile",
                "max_samples",
                "target_affinity",
                "seed",
                "apply",
            ],
        )
        self.assertEqual(
            (
                defaults["percentile"],
                defaults["max_samples"],
                defaults["target_affinity"],
                defaults["seed"],
                defaults["apply"],
            ),
            (95.0, 30, 0.05, 0, True),
        )

    def test_calibration_math(self) -> None:
        """``tau = -ln(target) / d_ref`` y diagnóstico coherente."""
        strings = _payloads()
        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        tau = scorer.calibrate_tau(strings, max_samples=12, seed=3)
        record = scorer.tau_calibration
        self.assertEqual(scorer.tau, tau)
        self.assertIs(record["applied"], True)
        self.assertEqual(record["samples"], 12)
        self.assertEqual(record["pairs"], 12 * 11 // 2)
        self.assertEqual(record["source"], "random")
        self.assertLessEqual(record["distance_min"], record["distance_reference"])
        self.assertLessEqual(record["distance_reference"], record["distance_max"])
        expected = -np.log(record["target_affinity"]) / record["distance_reference"]
        self.assertTrue(np.isclose(tau, expected), (tau, expected))
        self.assertAlmostEqual(
            float(
                to_affinity(np.array([record["distance_reference"]]), "exp", tau)[0]
            ),
            0.05,
            places=9,
        )
        self.assertGreater(
            float(to_affinity(np.array([0.1]), "exp", tau)[0]),
            float(to_affinity(np.array([0.2]), "exp", tau)[0]),
        )


    def test_determinism_and_apply_flags(self) -> None:
        """Misma semilla -> mismo ``tau``; ``apply=False`` no toca el motor."""
        strings = _payloads()
        reference = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        tau = reference.calibrate_tau(strings, max_samples=12, seed=3)

        repeat = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        self.assertEqual(repeat.calibrate_tau(strings, max_samples=12, seed=3), tau)

        dry = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        dry_tau = dry.calibrate_tau(strings, max_samples=12, seed=3, apply=False)
        self.assertEqual(dry.tau, DEFAULT_AFFINITY_TAU)
        self.assertTrue(np.isclose(dry_tau, tau))
        self.assertIs(dry.tau_calibration["applied"], False)

        custom = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        custom_tau = custom.calibrate_tau(
            strings, percentile=50.0, target_affinity=0.5, max_samples=12, seed=3
        )
        self.assertNotEqual(custom_tau, tau)
        self.assertTrue(np.isfinite(custom_tau))
        self.assertLess(
            custom.tau_calibration["distance_reference"],
            reference.tau_calibration["distance_reference"],
        )

    def test_guards(self) -> None:
        """Muestras insuficientes, compresores degenerados y argumentos inválidos."""
        strings = _payloads()

        class _ConstantCompressor:
            def get_compressed_length(self, payload: str) -> int:
                return 42

        class _FailingCompressor:
            def get_compressed_length(self, payload: str) -> int:
                raise RuntimeError("fallo simulado")

        short = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        self.assertEqual(short.calibrate_tau(["AAAA"]), DEFAULT_AFFINITY_TAU)
        self.assertEqual(short.calibrate_tau([]), DEFAULT_AFFINITY_TAU)

        constant = CompressionScorer(
            _ConstantCompressor(), "ncd", affinity_mapping="exp"
        )
        self.assertEqual(
            constant.calibrate_tau(strings, max_samples=8, seed=1),
            DEFAULT_AFFINITY_TAU,
        )
        failing = CompressionScorer(
            _FailingCompressor(), "ncd", affinity_mapping="exp"
        )
        self.assertEqual(
            failing.calibrate_tau(strings[:4], max_samples=4), DEFAULT_AFFINITY_TAU
        )
        self.assertIs(failing.tau_calibration["applied"], False)

        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        for bad_call in (
            {"percentile": 0.0},
            {"percentile": 101.0},
            {"target_affinity": 0.0},
            {"target_affinity": 1.0},
            {"target_affinity": -0.5},
            {"max_samples": 1},
        ):
            with self.subTest(bad_call=bad_call):
                with self.assertRaises(ValueError):
                    scorer.calibrate_tau(strings, **bad_call)

    def test_to_dict(self) -> None:
        """``to_dict`` expone ``tau`` y ``tau_calibration`` serializables."""
        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        scorer.calibrate_tau(_payloads(), max_samples=10, seed=2)
        payload = json.loads(json.dumps(scorer.to_dict(), allow_nan=False))
        self.assertEqual(payload["tau_calibration"]["samples"], 10)
        self.assertEqual(payload["tau"], scorer.tau)


@unittest.skipUnless(EMBEDDINGS.is_file(), "sin embeddings de la Fase 12 en disco")
class CalibrateTauRealEmbeddingsTest(unittest.TestCase):
    """Calibración sobre los embeddings reales de la Fase 12."""

    def test_real_embeddings(self) -> None:
        """``d_ref`` dentro del rango y ``exp`` separa más que ``linear``."""
        from src.categorizer import DeepEmbeddingCategorizer

        data = np.load(EMBEDDINGS)
        train_features = data["E_train"]
        categorizer = DeepEmbeddingCategorizer(method="sax", n_bins=16)
        categorizer.fit(train_features)
        scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        scorer.categorizer = categorizer
        tau = scorer.calibrate_tau(
            categorizer.transform_to_strings(train_features),
            max_samples=30,
            seed=0,
        )
        record = scorer.tau_calibration
        self.assertTrue(np.isfinite(tau) and tau > 0.0)
        self.assertLessEqual(record["distance_min"], record["distance_reference"])
        self.assertLessEqual(record["distance_reference"], record["distance_max"])
        probes = np.array([record["distance_min"], record["distance_reference"]])
        linear_spread = float(np.subtract(*to_affinity(probes, "linear", tau)))
        exp_spread = float(np.subtract(*to_affinity(probes, "exp", tau)))
        self.assertGreater(exp_spread, linear_spread)


class EvaluateHelpersTest(unittest.TestCase):
    """Helpers de ``scripts/evaluate_experiments.py`` (tabla y filtros con pandas)."""

    SYNTHETIC = [
        {"run_name": "a_zstd", "engine": "compression", "compressor": "zstd",
         "metric": "ncd", "acc1": 70.0, "smoke": False},
        {"run_name": "b_lz4", "engine": "compression", "compressor": "lz4",
         "metric": "ncd", "acc1": 60.0, "smoke": False},
        {"run_name": "c_lzf", "engine": "compression", "compressor": "lzf",
         "metric": "ncd", "acc1": 20.0, "smoke": False},
        {"run_name": "d_s", "engine": "comparator_s", "compressor": "",
         "metric": "", "acc1": 74.0, "smoke": True},
    ]

    def test_constants(self) -> None:
        """Contrato de columnas y compresores ignorados por defecto."""
        self.assertEqual(EVALUATE.CSV_COLUMNS[:2], ("run_name", "engine"))
        self.assertEqual(
            EVALUATE.DEFAULT_IGNORE_COMPRESSORS,
            ("lzf", "onlinerlbwt", "shoco", "smaz"),
        )
        self.assertNotIn("_csv_cell", dir(EVALUATE))

    def test_to_frame(self) -> None:
        """``to_frame`` fija los *dtypes* del CSV (``acc1`` float, ``n_test`` Int64)."""
        frame = EVALUATE.to_frame(self.SYNTHETIC)
        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(list(frame.columns), list(EVALUATE.CSV_COLUMNS))
        self.assertEqual(str(frame["acc1"].dtype), "float64")
        self.assertEqual(str(frame["n_test"].dtype), "Int64")
        self.assertTrue(frame["n_test"].isna().all())
        self.assertEqual(frame["run_name"].tolist()[0], "a_zstd")

    def test_filter_records(self) -> None:
        """Los filtros conservan el orden de prioridad y anotan el motivo."""
        kept, dropped = EVALUATE.filter_records(
            self.SYNTHETIC, ignore_compressors=["lzf"], exclude_smoke=True
        )
        self.assertEqual([record["run_name"] for record in kept], ["a_zstd", "b_lz4"])
        self.assertEqual(
            sorted(reason for _, reason in dropped),
            ["--exclude-smoke", "--ignore-compressors"],
        )
        kept, _ = EVALUATE.filter_records(
            self.SYNTHETIC, only_compressors=["lz4"]
        )
        self.assertEqual([r["run_name"] for r in kept], ["b_lz4", "d_s"])
        kept, _ = EVALUATE.filter_records(self.SYNTHETIC, ignore_runs=["b_*"])
        self.assertEqual(
            [r["run_name"] for r in kept], ["a_zstd", "c_lzf", "d_s"]
        )
        kept, _ = EVALUATE.filter_records(
            self.SYNTHETIC, only_engines=["compression"]
        )
        self.assertEqual(len(kept), 3)
        kept, _ = EVALUATE.filter_records(self.SYNTHETIC, ignore_metrics=["ncd"])
        self.assertEqual([r["run_name"] for r in kept], ["d_s"])
        kept, dropped = EVALUATE.filter_records(self.SYNTHETIC, min_acc1=65.0)
        self.assertEqual([r["run_name"] for r in kept], ["a_zstd", "d_s"])
        self.assertEqual(dropped[0][1], "--min-acc1 (60.00 < 65.00)")

    def test_sort_and_best(self) -> None:
        """Orden estable por columna numérica y mejor fila por compresor."""
        ascending = EVALUATE.sort_records(self.SYNTHETIC, ascending=True)
        self.assertEqual(ascending[0]["run_name"], "c_lzf")
        best = {
            str(record["compressor"] or ""): record
            for record in EVALUATE.best_by(self.SYNTHETIC)
        }
        self.assertEqual(set(best), {"", "zstd", "lz4", "lzf"})
        duplicated = self.SYNTHETIC + [
            {"run_name": "e_zstd2", "engine": "compression", "compressor": "zstd",
             "metric": "ncd", "acc1": 80.0, "smoke": False},
        ]
        self.assertEqual(EVALUATE.best_by(duplicated)[0]["run_name"], "e_zstd2")

    def test_formatting(self) -> None:
        """Formato de celdas, tabla alineada y descripción de filtros."""
        self.assertEqual(
            EVALUATE.format_table(["a", "bb"], [["x", "1"]]).splitlines()[2].split(),
            ["x", "1"],
        )
        self.assertEqual(EVALUATE.format_cell("acc1", None), "-")
        self.assertEqual(EVALUATE.format_cell("acc1", 73.7374), "73.74")
        self.assertEqual(EVALUATE.format_cell("n_neighbors", 3.0), "3")
        self.assertEqual(len(EVALUATE.describe_filters({})), 1)

    @unittest.skipUnless(
        (REFERENCE_RUN / "metrics.json").is_file(), "sin ejecución de referencia"
    )
    def test_extract_run_record(self) -> None:
        """``extract_run_record`` lee una corrida real y otra de la Fase 5."""
        record = EVALUATE.extract_run_record(REFERENCE_RUN)
        self.assertIsNotNone(record)
        self.assertEqual(record["engine"], "compression")
        self.assertEqual((record["compressor"], record["metric"]), ("zstd", "ncd"))
        self.assertAlmostEqual(record["acc1"], 73.7374, places=3)
        self.assertEqual(record["rerank"], "pcnn")
        self.assertEqual(record["n_test"], 198)
        self.assertIsNotNone(record["best_knn_acc1"])

        phase5 = EVALUATE.extract_run_record(
            PROJECT_ROOT / "outputs/rerank/smoke_fase5"
        )
        self.assertEqual(phase5["engine"], "comparator_s")
        self.assertEqual(phase5["compressor"], "")


def _fake_run(
    name: str, acc1: float, compressor: str = "zstd", smoke: bool = False
) -> tuple:
    """``(nombre, metrics, config)`` de una corrida sintética."""
    metrics = {
        "classifier": {"acc1": 70.0, "acc_af": 90.0, "acc_cc": 10.0, "total": 100},
        "knn": {"K1": 50.0, "K5": 55.0},
        "rerank": {
            "pcnn": {
                "acc1": acc1,
                "acc_af": 95.0,
                "acc_cc": 5.0,
                "delta_vs_classifier": acc1 - 70.0,
                "delta_vs_knn": acc1 - 55.0,
                "best_knn": "K5",
            }
        },
        "settings": {
            "rerank": "pcnn",
            "similarity_engine": "compression",
            "n_candidates": 10,
        },
        "pcnn": {
            "k_classes": 2,
            "n_neighbors": 3,
            "knn_backend": "exact",
            "seconds": 1.5,
            "compression": {
                "compressor": compressor,
                "metric": "ncd",
                "affinity_mapping": "linear",
            },
        },
    }
    config = {
        "phase": 14,
        "smoke": smoke,
        "similarity_engine": "compression",
        "compressor": compressor,
        "info_metric": "ncd",
        "timestamp": "2026-11-08T00:00:00",
    }
    return name, metrics, config


class EvaluateFlowTest(unittest.TestCase):
    """Flujo completo de ``evaluate_experiments.main`` en un directorio temporal."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fase14_eval_"))
        for name, metrics, config in (
            _fake_run("run_zstd", 73.0),
            _fake_run("run_lz4", 60.0, compressor="lz4"),
            _fake_run("run_lzf", 20.0, compressor="lzf"),
        ):
            run_dir = self.tmp / name
            run_dir.mkdir()
            (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        self.csv = self.tmp / "summary_evaluation.csv"
        self.md = self.tmp / "summary_evaluation.md"
        self.json = self.tmp / "summary_evaluation.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_full_flow(self) -> None:
        """CSV/Markdown/JSON escritos, con ``lzf`` descartado por defecto."""
        code = EVALUATE.main(["--outputs-dir", str(self.tmp), "--quiet"])
        self.assertEqual(code, 0)
        for path in (self.csv, self.md, self.json):
            self.assertTrue(path.is_file(), path)
        frame = pd.read_csv(self.csv)
        self.assertEqual(len(frame), 2)
        self.assertEqual(sorted(frame["run_name"]), ["run_lz4", "run_zstd"])
        first, second = frame["acc1"].iloc[0], frame["acc1"].iloc[1]
        self.assertGreaterEqual(float(first), float(second))
        self.assertEqual(frame["n_test"].tolist(), [100, 100])
        text = self.md.read_text(encoding="utf-8")
        self.assertIn("run_lzf", text)
        self.assertIn("--ignore-compressors", text)
        payload = json.loads(self.json.read_text(encoding="utf-8"))
        self.assertEqual(payload["count"], 2)
        self.assertEqual(len(payload["excluded"]), 1)

    def test_filters_cli(self) -> None:
        """``--only-compressors`` reescribe el CSV y un directorio vacío da 0 filas."""
        code = EVALUATE.main(
            [
                "--outputs-dir",
                str(self.tmp),
                "--only-compressors",
                "lzf",
                "--quiet",
                "--csv",
                str(self.tmp / "alt.csv"),
            ]
        )
        self.assertEqual(code, 0)
        frame = pd.read_csv(self.tmp / "alt.csv")
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame["compressor"].tolist(), ["lzf"])
        self.assertEqual(
            EVALUATE.main(["--outputs-dir", str(self.tmp / "no-existe")]), 0
        )


class PlotComparisonTest(unittest.TestCase):
    """``scripts/plot_comparison.py`` con pandas + matplotlib (backend ``Agg``)."""

    ROWS = [
        {"run_name": "a_zstd", "engine": "compression", "compressor": "zstd",
         "metric": "ncd", "rerank": "pcnn", "acc1": 73.74, "acc_af": 98.63,
         "acc_cc": 3.85, "classifier_acc1": 74.24, "best_knn_acc1": 58.59},
        {"run_name": "b_s", "engine": "comparator_s", "compressor": None,
         "metric": None, "rerank": "poe", "acc1": 74.24, "acc_af": 98.63,
         "acc_cc": 5.77, "classifier_acc1": 74.24, "best_knn_acc1": 58.59},
    ]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="fase14_plot_"))
        cls.csv = cls.tmp / "summary.csv"
        EVALUATE.write_csv(
            cls.ROWS,
            cls.csv,
            (
                "run_name", "engine", "compressor", "metric", "rerank",
                "acc1", "acc_af", "acc_cc", "classifier_acc1", "best_knn_acc1",
            ),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_constants(self) -> None:
        """Modos y métricas admitidos por el gráfico."""
        self.assertEqual(PLOT.VALID_MODES, ("bar", "grouped", "curve"))
        self.assertEqual(PLOT.VALID_VALUES, ("acc1", "acc_af", "acc_cc"))

    def test_load_frame(self) -> None:
        """``load_frame`` lee el CSV con pandas y castea los numéricos."""
        frame = PLOT.load_frame(self.csv)
        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(len(frame), 2)
        self.assertEqual(float(frame.loc[0, "acc1"]), 73.74)
        self.assertTrue(PLOT.load_frame(self.tmp / "no-existe.csv").empty)

    def test_records_helpers(self) -> None:
        """``load_summary``/``prepare_records``/etiquetas/``baseline_values``."""
        rows = PLOT.load_summary(self.csv)
        self.assertEqual(len(rows), 2)
        self.assertIsInstance(rows[0]["acc1"], float)
        by_name = {record["run_name"]: record for record in rows}
        self.assertIsNone(by_name["b_s"]["compressor"])
        self.assertEqual(by_name["a_zstd"]["compressor"], "zstd")
        labels = PLOT.axis_labels(rows)
        self.assertEqual(len(set(labels)), len(labels))
        prepared = PLOT.prepare_records(rows, top_n=1)
        self.assertEqual(len(prepared), 1)
        self.assertGreaterEqual(prepared[0]["acc1"], rows[1]["acc1"])
        self.assertEqual(len(PLOT.prepare_records(rows, min_value=99.0)), 0)
        self.assertEqual(PLOT.baseline_values(rows), (74.24, 58.59))
        self.assertEqual(
            PLOT.short_label(
                {"engine": "compression", "compressor": "zstd", "metric": "ncd",
                 "rerank": "pcnn"}
            ),
            "zstd/ncd",
        )

    def test_png_modes(self) -> None:
        """Los tres modos generan un PNG válido y no trivial."""
        for mode in ("bar", "grouped", "curve"):
            with self.subTest(mode=mode):
                target = self.tmp / f"plot_{mode}.png"
                code = PLOT.main(
                    ["--csv", str(self.csv), "--output", str(target),
                     "--mode", mode, "--dpi", "80"]
                )
                self.assertEqual(code, 0)
                self.assertEqual(target.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                self.assertGreater(target.stat().st_size, 5000)
        code = PLOT.main(
            ["--csv", str(self.csv), "--output", str(self.tmp / "nb.png"),
             "--dpi", "80", "--no-baseline"]
        )
        self.assertEqual(code, 0)
        self.assertTrue((self.tmp / "nb.png").is_file())

    def test_error_codes(self) -> None:
        """CSV ausente o sin filas utilizables -> código 1."""
        self.assertEqual(
            PLOT.main(["--csv", str(self.tmp / "no.csv"),
                       "--output", str(self.tmp / "x.png")]),
            1,
        )
        self.assertEqual(
            PLOT.main(["--csv", str(self.csv), "--output", str(self.tmp / "y.png"),
                       "--min-value", "99"]),
            1,
        )


class DoctestTest(unittest.TestCase):
    """Los *doctests* de los dos scripts de evaluación (contratos públicos)."""

    def test_doctests(self) -> None:
        """``evaluate_experiments`` y ``plot_comparison`` sin fallos."""
        import doctest

        for name in ("evaluate_experiments", "plot_comparison"):
            with self.subTest(script=name):
                suite = doctest.DocTestSuite(load_script(name))
                result = unittest.TestResult()
                suite.run(result)
                failures = list(result.failures) + list(result.errors)
                self.assertFalse(failures, failures[:1])
                self.assertGreaterEqual(result.testsRun, 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
