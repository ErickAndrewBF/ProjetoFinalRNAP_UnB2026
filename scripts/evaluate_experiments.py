from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("evaluate_experiments")
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs" / "rerank"
DEFAULT_IGNORE_COMPRESSORS: Tuple[str, ...] = ("lzf", "onlinerlbwt", "shoco", "smaz")

CSV_COLUMNS: Sequence[str] = (
    "run_name",
    "eval_split",
    "selection_source",
    "engine",
    "compressor",
    "metric",
    "categorizer",
    "n_bins",
    "aggregation",
    "rerank",
    "k_classes",
    "n_neighbors",
    "knn_backend",
    "affinity_mapping",
    "calibrated_tau",
    "n_candidates",
    "n_eval",
    "acc1",
    "acc_af",
    "acc_cc",
    "delta_vs_classifier",
    "delta_vs_knn",
    "best_knn",
    "classifier_acc1",
    "best_knn_acc1",
    "mean_affinity",
    "knn_seconds",
    "pcnn_seconds",
    "smoke",
    "timestamp",
)

NUMERIC_COLUMNS: Sequence[str] = (
    "n_bins",
    "k_classes",
    "n_neighbors",
    "calibrated_tau",
    "n_candidates",
    "n_eval",
    "acc1",
    "acc_af",
    "acc_cc",
    "delta_vs_classifier",
    "delta_vs_knn",
    "classifier_acc1",
    "best_knn_acc1",
    "mean_affinity",
    "knn_seconds",
    "pcnn_seconds",
)

INTEGER_COLUMNS: Sequence[str] = ("n_bins", "k_classes", "n_neighbors", "n_candidates", "n_eval")

DISPLAY_COLUMNS: Sequence[str] = (
    "run_name",
    "eval_split",
    "selection_source",
    "engine",
    "compressor",
    "categorizer",
    "n_bins",
    "rerank",
    "n_neighbors",
    "acc1",
    "acc_af",
    "acc_cc",
    "delta_vs_classifier",
    "pcnn_seconds",
)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def discover_runs(outputs_dir: Path) -> List[Path]:
    if not outputs_dir.is_dir():
        return []
    return sorted(
        [e for e in outputs_dir.iterdir() if e.is_dir() and (e / "metrics.json").is_file()],
        key=lambda e: e.name,
    )


def extract_run_record(run_dir: Path) -> Optional[Dict[str, Any]]:
    if not (run_dir / "metrics.json").is_file():
        return None
    metrics = read_json(run_dir / "metrics.json")
    config = read_json(run_dir / "config.json")
    compression = read_json(run_dir / "compression.json")

    settings = metrics.get("settings") or {}
    classifier = metrics.get("classifier") or {}
    knn = metrics.get("knn") or {}
    pcnn = metrics.get("pcnn") or {}
    rerank_dict = metrics.get("rerank") or {}
    pcnn_comp = pcnn.get("compression") or {}

    declared_mode = settings.get("rerank") or config.get("rerank_mode") or "none"
    block = rerank_dict.get(str(declared_mode)) if isinstance(rerank_dict, dict) else None
    if block is None and isinstance(rerank_dict, dict) and rerank_dict:
        declared_mode, block = next(iter(rerank_dict.items()))
    block = block or {}
    measured = block if block else classifier

    engine = str(config.get("similarity_engine") or settings.get("similarity_engine") or "comparator_s").strip().lower()
    mapping = compression.get("affinity_mapping") or config.get("affinity_mapping") or ""
    tau_rec = compression.get("tau_calibration") or config.get("tau_calibration") or {}
    calibrated_tau = _as_float(tau_rec.get("tau")) if tau_rec.get("applied") else _as_float(compression.get("tau"))

    knn_scores = [(_as_float(v.get("acc1") if isinstance(v, dict) else v), str(k)) for k, v in knn.items()]
    knn_scores = [(s, k) for s, k in knn_scores if s is not None]
    best_knn_acc1, best_knn_name = max(knn_scores) if knn_scores else (None, "")
    accuracy = pcnn.get("accuracy") or {}

    return {
        "run_name": run_dir.name,
        "eval_split": config.get("eval_split") or settings.get("eval_split") or "test",
        "selection_source": config.get("selection_source") or settings.get("selection_source") or "none",
        "engine": engine,
        "compressor": config.get("compressor") or compression.get("compressor") or "",
        "metric": config.get("info_metric") or settings.get("info_metric") or compression.get("metric") or "",
        "categorizer": config.get("categorizer") or compression.get("categorizer") or "",
        "n_bins": config.get("n_bins") if config.get("n_bins") is not None else compression.get("n_bins"),
        "aggregation": config.get("aggregation") or compression.get("aggregation") or pcnn_comp.get("aggregation") or "",
        "rerank": str(declared_mode),
        "k_classes": pcnn.get("k_classes"),
        "n_neighbors": pcnn.get("n_neighbors"),
        "knn_backend": pcnn.get("knn_backend") or "",
        "affinity_mapping": mapping,
        "calibrated_tau": calibrated_tau,
        "n_candidates": settings.get("n_candidates") or pcnn.get("n_candidates"),
        "n_eval": classifier.get("total"),
        "acc1": _as_float(measured.get("acc1")),
        "acc_af": _as_float(measured.get("acc_af")),
        "acc_cc": _as_float(measured.get("acc_cc")),
        "delta_vs_classifier": _as_float(block.get("delta_vs_classifier")),
        "delta_vs_knn": _as_float(block.get("delta_vs_knn")),
        "best_knn": block.get("best_knn") or best_knn_name or "",
        "classifier_acc1": _as_float(classifier.get("acc1")),
        "best_knn_acc1": best_knn_acc1,
        "mean_affinity": _as_float(accuracy.get("mean_affinity")),
        "knn_seconds": _as_float(knn.get("seconds")),
        "pcnn_seconds": _as_float(pcnn.get("seconds")),
        "smoke": bool(config.get("smoke", False)),
        "timestamp": str(config.get("timestamp") or ""),
    }


def format_cell(column: str, value: Any) -> str:
    if value is None or value == "" or (isinstance(value, float) and np.isnan(value)):
        return "-"
    num = _as_float(value)
    if num is None:
        return str(value)
    if column in INTEGER_COLUMNS:
        return str(int(num))
    if column in ("calibrated_tau", "pcnn_seconds", "knn_seconds"):
        return f"{num:.4f}" if column == "knn_seconds" and num < 0.01 else f"{num:.3f}"
    return f"{num:.2f}"


def write_csv(records: Sequence[Dict[str, Any]], path: Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(records))
    for col in CSV_COLUMNS:
        if col not in frame.columns:
            frame[col] = None
    frame = frame[list(CSV_COLUMNS)]
    frame.to_csv(target, index=False, na_rep="", float_format="%.4f", lineterminator="\n")
    return target


def write_markdown(records: Sequence[Dict[str, Any]], path: Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    lines = [
        "# Resumen de experimentos de re-ranking",
        "",
        f"Generado: `{stamp}` | Ejecuciones: **{len(records)}**",
        "",
    ]
    if records:
        lines.append("## Tabla consolidada")
        lines.append("")
        lines.append("| " + " | ".join(DISPLAY_COLUMNS) + " |")
        lines.append("|" + "|".join("---" for _ in DISPLAY_COLUMNS) + "|")
        for rec in records:
            cells = [format_cell(c, rec.get(c)) for c in DISPLAY_COLUMNS]
            lines.append("| " + " | ".join(cells) + " |")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Consolida metrics.json en CSV, Markdown y JSON.")
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS_DIR))
    parser.add_argument("--sort-by", default="acc1", choices=list(CSV_COLUMNS))
    parser.add_argument("--ascending", action="store_true")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    outputs_dir = Path(args.outputs_dir).expanduser().resolve()
    run_dirs = discover_runs(outputs_dir)
    if not run_dirs:
        return 0

    records = [r for r in (extract_run_record(d) for d in run_dirs) if r is not None]
    frame = pd.DataFrame(records)
    if not frame.empty and args.sort_by in frame.columns:
        for col in NUMERIC_COLUMNS:
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if args.sort_by == "acc1" and "pcnn_seconds" in frame.columns and not args.ascending:
            frame = frame.sort_values(
                by=["acc1", "pcnn_seconds"], ascending=[False, True], kind="stable", na_position="last"
            )
        else:
            frame = frame.sort_values(
                by=args.sort_by, ascending=bool(args.ascending), kind="stable", na_position="last"
            )
        records = frame.where(pd.notna(frame), None).to_dict("records")

    csv_path = write_csv(records, Path(args.csv) if args.csv else outputs_dir / "summary_evaluation.csv")
    md_path = write_markdown(records, Path(args.markdown) if args.markdown else outputs_dir / "summary_evaluation.md")
    clean_records = [{k: v for k, v in r.items() if not (isinstance(v, float) and np.isnan(v))} for r in records]
    json_path = Path(args.json_out) if args.json_out else outputs_dir / "summary_evaluation.json"
    json_path.write_text(
        json.dumps({"count": len(clean_records), "runs": clean_records}, indent=2, default=str), encoding="utf-8"
    )

    if not args.quiet and records:
        top = records[0]
        print(
            f"Consolidado ({len(records)} runs): Mejor acc1={format_cell('acc1', top.get('acc1'))}% ({top['run_name']}) -> {csv_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())