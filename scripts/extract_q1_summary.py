from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_BASE_DIR: Path = Path("/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/outputs/Q1_Flies_Unified")
DEFAULT_OUT_DIR: Path = Path("/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/outputs/Q1_Flies_Consolidated")

NUMERIC_FIELDS: Tuple[str, ...] = (
    "acc1",
    "acc_af",
    "acc_cc",
    "delta_vs_classifier",
    "delta_vs_knn",
    "classifier_acc1",
    "best_knn_acc1",
    "calibrated_tau",
    "n_neighbors",
    "knn_seconds",
    "pcnn_seconds",
)

CAT_PATTERNS: Tuple[str, ...] = (
    "sax16",
    "sax32",
    "sax64",
    "uniform16",
    "uniform32",
    "uniform64",
    "ternary3",
)


def parse_exp_dir_metadata(exp_name: str) -> Dict[str, Optional[str]]:
    """Extrae metadatos del nombre de carpeta del experimento si siguen el patrón esperado."""
    meta: Dict[str, Optional[str]] = {
        "exp_dir": exp_name,
        "data_mode": None,
        "arch": None,
        "training_regime": None,
        "sampling": None,
        "size": None,
    }
    m_data = re.search(r"Data-([^-_]+)", exp_name)
    m_arch = re.search(r"Arch-([^-_]+)", exp_name)
    m_samp = re.search(r"Samp-([^-_]+)", exp_name)
    m_size = re.search(r"Size-([^-_]+)", exp_name)
    m_reg = re.search(r"[-_](Pretrained|Scratch)[_-]", exp_name, flags=re.IGNORECASE)
    if m_reg:
        meta["training_regime"] = m_reg.group(1).capitalize()
    if m_data:
        meta["data_mode"] = m_data.group(1)
    if m_arch:
        meta["arch"] = m_arch.group(1)
    if m_samp:
        meta["sampling"] = m_samp.group(1)
    if m_size:
        meta["size"] = m_size.group(1)

    if "-Pretrained-" in exp_name or "_Pretrained_" in exp_name:
        meta["training_regime"] = "Pretrained"
    elif "-Scratch-" in exp_name or "_Scratch_" in exp_name:
        meta["training_regime"] = "Scratch"

    return meta


def infer_discretization(record: Dict[str, Any]) -> Optional[str]:
    """Identifica el esquema de categorización/discretización desde run_name o columnas."""
    for col in ("discretization", "quantization", "categorization", "scheme"):
        val = record.get(col)
        if val:
            return str(val)
    run_name = str(record.get("run_name") or "").lower()
    for pat in CAT_PATTERNS:
        if pat in run_name:
            return pat
    return None


def infer_exp_mapping(record: Dict[str, Any]) -> Optional[str]:
    """Rescata información de mapeo/exponencial (affinity_mapping o 'exp' en run_name)."""
    mapping = record.get("affinity_mapping")
    run_name = str(record.get("run_name") or "").lower()
    has_exp_token = bool(re.search(r"(^|[_/-])exp($|[_/-])", run_name))
    if mapping and has_exp_token and str(mapping).lower() not in run_name:
        return f"{mapping}+exp"
    if mapping:
        return str(mapping)
    if has_exp_token:
        return "exp"
    return None


def _s_variant(record: Dict[str, Any]) -> str:
    run_name = str(record.get("run_name") or "").lower()
    if "finetuned" in run_name or "unfrozen" in run_name or "nofreeze" in run_name:
        return "finetuned"
    if "frozen" in run_name or "freeze" in run_name:
        return "frozen"
    return "generic"


def _sort_key_acc_then_time(record: Dict[str, Any], metric: str = "acc1") -> Tuple[float, float]:
    """Ordena por mayor métrica (por defecto acc1) y, en empate, menor pcnn_seconds."""
    val = record.get(metric)
    acc = float(val) if isinstance(val, (int, float)) and np.isfinite(val) else float("-inf")
    sec = record.get("pcnn_seconds")
    t = float(sec) if isinstance(sec, (int, float)) and np.isfinite(sec) and float(sec) > 0 else float("inf")
    return (acc, -t)


def load_records(csv_path: Path) -> List[Dict[str, Any]]:
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_values=[""])
    records: List[Dict[str, Any]] = []
    for row in frame.to_dict("records"):
        rec: Dict[str, Any] = {}
        for k, v in row.items():
            if k in NUMERIC_FIELDS:
                num = pd.to_numeric(v, errors="coerce")
                rec[k] = None if pd.isna(num) else float(num)
            else:
                rec[k] = str(v).strip() if v is not None and not pd.isna(v) and str(v).strip() else None
        records.append(rec)
    return records


def _extract_knn_record(records: Sequence[Dict[str, Any]], meta: Dict[str, Optional[str]]) -> Optional[Dict[str, Any]]:
    """Extrae la fila de mejor k-NN si existe o construye un registro desde best_knn_acc1."""
    knn_rows = [
        r for r in records
        if ("knn" in str(r.get("engine") or "").lower() or "knn" in str(r.get("run_name") or "").lower())
        and isinstance(r.get("acc1"), float)
    ]
    if knn_rows:
        best = max(knn_rows, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        return {
            **meta,
            "method": "CxKNN",
            "engine": best.get("engine") or "best_knn",
            "run_name": best.get("run_name"),
            "compressor": best.get("compressor"),
            "discretization": infer_discretization(best),
            "exp_mapping": infer_exp_mapping(best),
            "n_neighbors": best.get("n_neighbors"),
            "calibrated_tau": best.get("calibrated_tau"),
            "acc1": best.get("acc1"),
            "acc_af": best.get("acc_af"),
            "acc_cc": best.get("acc_cc"),
            "delta_vs_classifier": best.get("delta_vs_classifier"),
            "delta_vs_knn": best.get("delta_vs_knn"),
            "knn_seconds": best.get("knn_seconds"),
            "pcnn_seconds": best.get("pcnn_seconds"),
        }

    knn_vals = [float(r["best_knn_acc1"]) for r in records if isinstance(r.get("best_knn_acc1"), float)]
    if not knn_vals:
        return None
    best_knn_acc = max(knn_vals)
    knn_times = [
        float(r["knn_seconds"]) for r in records
        if isinstance(r.get("knn_seconds"), float) and float(r["knn_seconds"]) > 0
    ]
    best_knn_key = next((r.get("best_knn") for r in records if r.get("best_knn")), None)
    cls_acc = next((float(r["classifier_acc1"]) for r in records if isinstance(r.get("classifier_acc1"), float)), None)
    return {
        **meta,
        "method": "CxKNN",
        "engine": "best_knn",
        "run_name": best_knn_key or "best_knn",
        "compressor": None,
        "discretization": None,
        "exp_mapping": None,
        "n_neighbors": None,
        "calibrated_tau": None,
        "acc1": best_knn_acc,
        "acc_af": None,
        "acc_cc": None,
        "delta_vs_classifier": (best_knn_acc - cls_acc) if cls_acc is not None else None,
        "delta_vs_knn": 0.0,
        "knn_seconds": min(knn_times) if knn_times else None,
        "pcnn_seconds": None,
    }


def _extract_classifier_record(records: Sequence[Dict[str, Any]], meta: Dict[str, Optional[str]]) -> Optional[Dict[str, Any]]:
    """Extrae el rendimiento del clasificador base C."""
    c_rows = [
        r for r in records
        if str(r.get("engine") or "").strip().lower() in ("classifier_c", "classifier", "c")
        and isinstance(r.get("acc1"), float)
    ]
    if c_rows:
        best = max(c_rows, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        return {
            **meta,
            "method": "C",
            "engine": best.get("engine"),
            "run_name": best.get("run_name") or "classifier_c",
            "compressor": None,
            "discretization": None,
            "exp_mapping": None,
            "n_neighbors": None,
            "calibrated_tau": None,
            "acc1": best.get("acc1"),
            "acc_af": best.get("acc_af"),
            "acc_cc": best.get("acc_cc"),
            "delta_vs_classifier": 0.0,
            "delta_vs_knn": best.get("delta_vs_knn"),
            "knn_seconds": None,
            "pcnn_seconds": None,
        }

    cls_vals = [float(r["classifier_acc1"]) for r in records if isinstance(r.get("classifier_acc1"), float)]
    if not cls_vals:
        return None
    cls_acc = cls_vals[0]
    knn_vals = [float(r["best_knn_acc1"]) for r in records if isinstance(r.get("best_knn_acc1"), float)]
    best_knn = max(knn_vals) if knn_vals else None
    return {
        **meta,
        "method": "C",
        "engine": "classifier_c",
        "run_name": "classifier_c",
        "compressor": None,
        "discretization": None,
        "exp_mapping": None,
        "n_neighbors": None,
        "calibrated_tau": None,
        "acc1": cls_acc,
        "acc_af": None,
        "acc_cc": None,
        "delta_vs_classifier": 0.0,
        "delta_vs_knn": (cls_acc - best_knn) if best_knn is not None else None,
        "knn_seconds": None,
        "pcnn_seconds": None,
    }


def _to_row(record: Dict[str, Any], method: str, rank: int, meta: Dict[str, Optional[str]]) -> Dict[str, Any]:
    return {
        **meta,
        "method": method,
        "rank_in_method": rank,
        "engine": record.get("engine"),
        "run_name": record.get("run_name"),
        "compressor": record.get("compressor"),
        "discretization": infer_discretization(record),
        "exp_mapping": infer_exp_mapping(record),
        "n_neighbors": record.get("n_neighbors"),
        "calibrated_tau": record.get("calibrated_tau"),
        "acc1": record.get("acc1"),
        "acc_af": record.get("acc_af"),
        "acc_cc": record.get("acc_cc"),
        "delta_vs_classifier": record.get("delta_vs_classifier"),
        "delta_vs_knn": record.get("delta_vs_knn"),
        "knn_seconds": record.get("knn_seconds"),
        "pcnn_seconds": record.get("pcnn_seconds"),
    }


def process_experiment(exp_dir: Path, metric: str = "acc1", top_k_ncd: int = 3) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    csv_path = exp_dir / "rerank_matrix" / "summary_evaluation.csv"
    if not csv_path.is_file():
        return [], []

    records = load_records(csv_path)
    if not records:
        return [], []

    meta = parse_exp_dir_metadata(exp_dir.name)
    best_rows: List[Dict[str, Any]] = []
    top_ncd_rows: List[Dict[str, Any]] = []

    c_row = _extract_classifier_record(records, meta)
    if c_row is not None:
        c_row["rank_in_method"] = 1
        best_rows.append(c_row)

    knn_row = _extract_knn_record(records, meta)
    if knn_row is not None:
        knn_row["rank_in_method"] = 1
        best_rows.append(knn_row)

    s_candidates = [
        r for r in records
        if str(r.get("engine") or "").strip().lower() == "comparator_s"
        and isinstance(r.get(metric), float)
    ]

    s_frozen = sorted(
        [r for r in s_candidates if _s_variant(r) == "frozen"],
        key=lambda r: _sort_key_acc_then_time(r, metric),
        reverse=True,
    )
    s_finetuned = sorted(
        [r for r in s_candidates if _s_variant(r) == "finetuned"],
        key=lambda r: _sort_key_acc_then_time(r, metric),
        reverse=True,
    )
    s_generic = sorted(
        [r for r in s_candidates if _s_variant(r) == "generic"],
        key=lambda r: _sort_key_acc_then_time(r, metric),
        reverse=True,
    )

    if s_frozen:
        best_rows.append(_to_row(s_frozen[0], "CxS_frozen", 1, meta))
    if s_finetuned:
        best_rows.append(_to_row(s_finetuned[0], "CxS_finetuned", 1, meta))
    if not s_frozen and not s_finetuned and s_generic:
        best_rows.append(_to_row(s_generic[0], "CxS", 1, meta))

    ncd_candidates = sorted(
        [
            r for r in records
            if str(r.get("engine") or "").strip().lower() == "compression"
            and isinstance(r.get(metric), float)
        ],
        key=lambda r: _sort_key_acc_then_time(r, metric),
        reverse=True,
    )

    for idx, rec in enumerate(ncd_candidates[:top_k_ncd], start=1):
        row = _to_row(rec, "CxNCD", idx, meta)
        top_ncd_rows.append(row)
        if idx == 1:
            best_rows.append(row)

    return best_rows, top_ncd_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Consolida los mejores resultados por modelo/método y el Top-3 de CxNCD por experimento."
    )
    parser.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR), help="Carpeta raíz Q1_Flies_Unified")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Carpeta de salida para CSVs consolidados")
    parser.add_argument("--metric", default="acc1", choices=["acc1", "acc_af", "acc_cc"], help="Métrica principal para ordenar")
    parser.add_argument("--top-k-ncd", type=int, default=3, help="Cantidad de mejores corridas CxNCD a conservar por experimento")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    base_dir = Path(args.base_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()

    if not base_dir.is_dir():
        print(f"[ERROR] No existe el directorio base: {base_dir}")
        return 1

    exp_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir()])
    all_best: List[Dict[str, Any]] = []
    all_top_ncd: List[Dict[str, Any]] = []
    missing_csv: List[str] = []

    for exp_dir in exp_dirs:
        best_rows, ncd_rows = process_experiment(exp_dir, metric=args.metric, top_k_ncd=int(args.top_k_ncd))
        if not best_rows and not ncd_rows:
            missing_csv.append(exp_dir.name)
            continue
        all_best.extend(best_rows)
        all_top_ncd.extend(ncd_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_csv_path = out_dir / "consolidated_best_per_exp.csv"
    ncd_csv_path = out_dir / "consolidated_top3_ncd_per_exp.csv"

    pd.DataFrame(all_best).to_csv(best_csv_path, index=False)
    pd.DataFrame(all_top_ncd).to_csv(ncd_csv_path, index=False)

    print(f"[OK] Experimentos procesados: {len(exp_dirs) - len(missing_csv)}/{len(exp_dirs)}")
    print(f"[OK] Guardado: {best_csv_path} ({len(all_best)} filas)")
    print(f"[OK] Guardado: {ncd_csv_path} ({len(all_top_ncd)} filas)")
    if missing_csv:
        print(f"[WARN] Sin summary_evaluation.csv ({len(missing_csv)}): {', '.join(missing_csv)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())