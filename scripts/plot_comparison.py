from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CSV: Path = PROJECT_ROOT / "outputs" / "rerank" / "summary_evaluation.csv"
DEFAULT_OUTPUT: Path = PROJECT_ROOT / "outputs" / "rerank" / "comparison_plot.png"

NUMERIC_FIELDS: Tuple[str, ...] = (
    "acc1", "acc_af", "acc_cc", "delta_vs_classifier", "delta_vs_knn",
    "classifier_acc1", "best_knn_acc1", "calibrated_tau", "n_neighbors",
)

ENGINE_COLORS: Dict[str, str] = {
    "comparator_s": "#1f77b4",
    "compression": "#ff7f0e",
}
FALLBACK_COLOR = "#7f7f7f"
GROUPED_SERIES: Tuple[Tuple[str, str], ...] = (
    ("acc1", "#1f77b4"),
    ("acc_af", "#2ca02c"),
    ("acc_cc", "#d62728"),
)
BASELINE_COLORS: Tuple[str, str] = ("#d62728", "#2ca02c")
VALID_VALUES: Tuple[str, str, str] = ("acc1", "acc_af", "acc_cc")
VALID_MODES: Tuple[str, str, str] = ("bar", "grouped", "curve")


def load_summary(csv_path: Path) -> List[Dict[str, Any]]:
    path = Path(csv_path)
    if not path.is_file():
        return []
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for col in NUMERIC_FIELDS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    records = []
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


def short_label(record: Dict[str, Any]) -> str:
    engine = str(record.get("engine") or "").strip().lower()
    compressor = record.get("compressor")
    n_nb = record.get("n_neighbors")
    suffix = f" (n={int(n_nb)})" if n_nb is not None else ""
    if engine == "compression" and compressor:
        return f"{compressor}/{record.get('metric') or 'ncd'}{suffix}"
    return f"S{suffix}"


def axis_labels(records: Sequence[Dict[str, Any]]) -> List[str]:
    labels = [short_label(r) for r in records]
    counts = {l: labels.count(l) for l in labels}
    return [
        f"{l}\n({r.get('run_name')})" if counts[l] > 1 and r.get("run_name") else l
        for l, r in zip(labels, records)
    ]


def prepare_records(
    records: Sequence[Dict[str, Any]], value: str = "acc1", top_n: Optional[int] = None, min_value: Optional[float] = None
) -> List[Dict[str, Any]]:
    valid = [r for r in records if isinstance(r.get(value), float)]
    if min_value is not None:
        valid = [r for r in valid if float(r[value]) >= float(min_value)]
    valid.sort(key=lambda r: float(r[value]), reverse=True)
    if top_n is not None and int(top_n) > 0:
        valid = valid[: int(top_n)]
    return valid


def baseline_values(records: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    cls_vals = [float(r["classifier_acc1"]) for r in records if isinstance(r.get("classifier_acc1"), float)]
    knn_vals = [float(r["best_knn_acc1"]) for r in records if isinstance(r.get("best_knn_acc1"), float)]
    return (cls_vals[0] if cls_vals else None, max(knn_vals) if knn_vals else None)


def _decorate(
    plt: Any, axes: Any, labels: Sequence[str], ylabel: str, title: str,
    baseline: Optional[float], best_knn: Optional[float], custom_handles: Optional[List[Any]] = None,
) -> None:
    axes.set_xticks(range(len(labels)))
    axes.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axes.set_xlabel("Configuración experimental", fontweight="bold")
    axes.set_ylabel(ylabel, fontweight="bold")
    axes.set_title(title, fontsize=13, fontweight="bold")
    axes.set_ylim(0, 105)
    axes.grid(axis="y", linestyle="--", alpha=0.7)

    handles = list(custom_handles) if custom_handles is not None else [
        plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black", label=e)
        for e, c in ENGINE_COLORS.items()
    ]
    if baseline is not None:
        axes.axhline(baseline, color=BASELINE_COLORS[0], linestyle="--", linewidth=1.3)
        handles.append(plt.Line2D([0], [0], color=BASELINE_COLORS[0], linestyle="--", label=f"C = {baseline:.2f}%"))
    if best_knn is not None:
        axes.axhline(best_knn, color=BASELINE_COLORS[1], linestyle=":", linewidth=1.3)
        handles.append(plt.Line2D([0], [0], color=BASELINE_COLORS[1], linestyle=":", label=f"mejor k-NN = {best_knn:.2f}%"))
    axes.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grafica la comparación de re-ranking (red S vs compresión).")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--title", default="Rendimiento Top-1: red S vs. motores de compresión")
    parser.add_argument("--mode", default="bar", choices=list(VALID_MODES))
    parser.add_argument("--value", default="acc1", choices=list(VALID_VALUES))
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--min-value", type=float, default=None)
    parser.add_argument("--no-baseline", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    csv_path = Path(args.csv).expanduser()
    if not csv_path.is_file():
        return 1

    records = prepare_records(load_summary(csv_path), value=args.value, top_n=args.top_n, min_value=args.min_value)
    if not records:
        return 1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cls_acc, best_knn = (None, None) if args.no_baseline else baseline_values(records)
    labels = axis_labels(records)
    fig_w = max(6.5, 0.85 * len(records) + 4.0)
    figure, axes = plt.subplots(figsize=(fig_w, 6.0))

    if args.mode == "grouped":
        # Filtra dinámicamente las series que tengan datos (en CUB-200 omite acc_af y acc_cc si están vacías)
        active_series = [
            (field, color) for field, color in GROUPED_SERIES
            if any(isinstance(r.get(field), float) for r in records)
        ] or [("acc1", "#1f77b4")]
        width = 0.8 / len(active_series)
        middle = (len(active_series) - 1) / 2.0
        group_handles = []
        for pos, (field, color) in enumerate(active_series):
            vals = [float(r.get(field) or 0.0) for r in records]
            offsets = [idx + (pos - middle) * width for idx in range(len(vals))]
            bars = axes.bar(offsets, vals, width=width, color=color, edgecolor="black", linewidth=0.5, label=field)
            group_handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="black", label=field))
            for bar, h in zip(bars, vals):
                axes.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
        _decorate(plt, axes, labels, "Exactitud (%)", args.title, cls_acc, best_knn, custom_handles=group_handles)
    elif args.mode == "curve":
        vals = [float(r.get(args.value) or 0.0) for r in records]
        axes.plot(range(len(vals)), vals, marker="o", color=ENGINE_COLORS["comparator_s"], linewidth=1.8)
        for pos, h in enumerate(vals):
            axes.annotate(f"{h:.2f}", (pos, h), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        _decorate(plt, axes, labels, f"{args.value.upper()} (%)", args.title, cls_acc, best_knn)
    else:
        vals = [float(r.get(args.value) or 0.0) for r in records]
        colors = [ENGINE_COLORS.get(str(r.get("engine")), FALLBACK_COLOR) for r in records]
        bars = axes.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.6)
        for bar, h in zip(bars, vals):
            axes.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)
        _decorate(plt, axes, labels, f"{args.value.upper()} (%)", args.title, cls_acc, best_knn)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())