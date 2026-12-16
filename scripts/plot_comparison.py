from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CSV: Path = PROJECT_ROOT / "outputs" / "rerank" / "summary_evaluation.csv"
DEFAULT_OUTPUT: Path = PROJECT_ROOT / "outputs" / "rerank" / "comparison_plot.png"

NUMERIC_FIELDS: Tuple[str, ...] = (
    "acc1", "acc_af", "acc_cc", "delta_vs_classifier", "delta_vs_knn",
    "classifier_acc1", "best_knn_acc1", "calibrated_tau", "n_neighbors",
    "knn_seconds", "pcnn_seconds",
)

ENGINE_COLORS: Dict[str, str] = {
    "classifier_c": "#7f7f7f",
    "best_knn": "#2ca02c",
    "comparator_s_frozen": "#1f77b4",
    "comparator_s_finetuned": "#9467bd",
    "comparator_s": "#1f77b4",
    "compression": "#ff7f0e",
}
GROUPED_SERIES: Tuple[Tuple[str, str], ...] = (
    ("acc1", "#1f77b4"),
    ("acc_af", "#2ca02c"),
    ("acc_cc", "#d62728"),
)
VALID_VALUES: Tuple[str, str, str] = ("acc1", "acc_af", "acc_cc")
VALID_MODES: Tuple[str, ...] = ("bar", "grouped", "curve", "executive", "pareto")


def _fmt_sec(sec: Optional[float]) -> str:
    """Formata segundos sem truncar milissegundos do k-NN para 0.00s."""
    if sec is None or not isinstance(sec, (int, float)) or not np.isfinite(sec) or sec <= 0:
        return ""
    if sec < 0.01:
        return f"{sec:.4f}s"
    if sec < 0.1:
        return f"{sec:.3f}s"
    return f"{sec:.2f}s"


def _extract_knn_time(records: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Extrai o menor tempo válido de k-NN presente nos registros do CSV."""
    vals: List[float] = []
    for r in records:
        v = r.get("knn_seconds")
        if v is None:
            continue
        try:
            f = float(v)
            if np.isfinite(f) and f > 0:
                vals.append(f)
        except (TypeError, ValueError):
            continue
    return min(vals) if vals else None


def _s_variant(record: Dict[str, Any]) -> str:
    run_name = str(record.get("run_name") or "").lower()
    if "finetuned" in run_name or "unfrozen" in run_name or "nofreeze" in run_name:
        return "finetuned"
    if "frozen" in run_name or "freeze" in run_name:
        return "frozen"
    return "generic"


def _record_color(record: Dict[str, Any]) -> str:
    engine = str(record.get("engine") or "").strip().lower()
    if engine == "comparator_s":
        variant = _s_variant(record)
        if variant == "finetuned":
            return ENGINE_COLORS["comparator_s_finetuned"]
        return ENGINE_COLORS["comparator_s_frozen"]
    return ENGINE_COLORS.get(engine, "#7f7f7f")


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
    mapping = record.get("affinity_mapping")
    suffix = f" (n={int(n_nb)})" if n_nb is not None else ""
    if engine == "compression" and compressor:
        run_name = str(record.get("run_name") or "")
        cat_part = ""
        for cat in ("sax16", "sax32", "sax64", "uniform16", "uniform32", "uniform64", "ternary3"):
            if cat in run_name:
                cat_part = f"/{cat}"
                break
        map_part = f"/{mapping}" if mapping == "exp" else ""
        return f"{compressor}{cat_part}{map_part}{suffix}"
    variant = _s_variant(record)
    if variant == "frozen":
        return f"S Frozen{suffix}"
    if variant == "finetuned":
        return f"S Finetuned{suffix}"
    return f"Red S{suffix}"


def axis_labels(records: Sequence[Dict[str, Any]]) -> List[str]:
    labels = [short_label(r) for r in records]
    counts = {l: labels.count(l) for l in labels}
    return [
        f"{l}\n({r.get('run_name')})" if counts[l] > 1 and r.get("run_name") else l
        for l, r in zip(labels, records)
    ]


def _sort_key_acc_then_time(r: Dict[str, Any], value: str = "acc1") -> Tuple[float, float]:
    """Ordena por maior acurácia e, em caso de empate exato, pelo menor tempo pcnn_seconds."""
    acc = float(r.get(value) or 0.0)
    sec = r.get("pcnn_seconds")
    t = float(sec) if isinstance(sec, (int, float)) and np.isfinite(sec) else float("inf")
    return (acc, -t)


def prepare_records(
    records: Sequence[Dict[str, Any]], value: str = "acc1", top_n: Optional[int] = None, min_value: Optional[float] = None
) -> List[Dict[str, Any]]:
    valid = [r for r in records if isinstance(r.get(value), float)]
    if min_value is not None:
        valid = [r for r in valid if float(r[value]) >= float(min_value)]
    valid.sort(key=lambda r: _sort_key_acc_then_time(r, value), reverse=True)
    if top_n is not None and int(top_n) > 0:
        s_frozen = [r for r in valid if str(r.get("engine")) == "comparator_s" and _s_variant(r) == "frozen"][:2]
        s_finetuned = [r for r in valid if str(r.get("engine")) == "comparator_s" and _s_variant(r) == "finetuned"][:2]
        s_generic = [r for r in valid if str(r.get("engine")) == "comparator_s" and _s_variant(r) == "generic"][:2]
        s_runs = s_frozen + s_finetuned + s_generic
        c_runs = [r for r in valid if str(r.get("engine")) == "compression"][: max(1, int(top_n) - len(s_runs))]
        combined = s_runs + c_runs
        combined.sort(key=lambda r: _sort_key_acc_then_time(r, value), reverse=True)
        return combined
    return valid


def baseline_values(records: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    cls_vals = [float(r["classifier_acc1"]) for r in records if isinstance(r.get("classifier_acc1"), float)]
    knn_vals = [float(r["best_knn_acc1"]) for r in records if isinstance(r.get("best_knn_acc1"), float)]
    return (cls_vals[0] if cls_vals else None, max(knn_vals) if knn_vals else None)


def _smart_ylim(values: Sequence[float], baseline: Optional[float], best_knn: Optional[float]) -> Tuple[float, float]:
    pool = [v for v in values if v is not None and np.isfinite(v)]
    if baseline is not None:
        pool.append(baseline)
    if best_knn is not None:
        pool.append(best_knn)
    if not pool:
        return (0.0, 105.0)
    lo, hi = min(pool), max(pool)
    span = max(hi - lo, 2.5)
    bottom = max(0.0, lo - max(2.0, 0.35 * span))
    top = min(103.5, hi + max(1.8, 0.30 * span))
    return (bottom, top)


def save_executive_chart(plt: Any, all_records: Sequence[Dict[str, Any]], output_path: Path, dpi: int = 300) -> None:
    cls_acc, best_knn = baseline_values(all_records)
    s_runs = [r for r in all_records if str(r.get("engine")) == "comparator_s" and isinstance(r.get("acc1"), float)]
    ncd_runs = [r for r in all_records if str(r.get("engine")) == "compression" and isinstance(r.get("acc1"), float)]

    s_frozen = [r for r in s_runs if _s_variant(r) == "frozen"]
    s_finetuned = [r for r in s_runs if _s_variant(r) == "finetuned"]
    s_generic = [r for r in s_runs if _s_variant(r) == "generic"]

    best_ncd = max(ncd_runs, key=lambda r: _sort_key_acc_then_time(r, "acc1")) if ncd_runs else None

    bars_data: List[Tuple[str, float, str, str]] = []
    if cls_acc is not None:
        bars_data.append(("Classificador\nBase (C)", cls_acc, ENGINE_COLORS["classifier_c"], "Baseline"))

    if best_knn is not None:
        knn_sec = _extract_knn_time(all_records)
        knn_time_str = f" | {_fmt_sec(knn_sec)}" if knn_sec is not None else ""
        best_k_keys = [r.get("best_knn") for r in all_records if r.get("best_knn")]
        k_name = best_k_keys[0] if best_k_keys else "k-NN"
        bars_data.append((f"Melhor k-NN\n({k_name} Cosseno)", best_knn, ENGINE_COLORS["best_knn"], f"{best_knn - (cls_acc or best_knn):+.2f}%{knn_time_str}"))

    if s_frozen:
        best_sf = max(s_frozen, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        sf_acc = float(best_sf["acc1"])
        sf_sec = best_sf.get("pcnn_seconds")
        sf_time = f" | {_fmt_sec(sf_sec)}" if sf_sec is not None else ""
        bars_data.append((f"S (Frozen)\n({short_label(best_sf)})", sf_acc, ENGINE_COLORS["comparator_s_frozen"], f"{sf_acc - (cls_acc or sf_acc):+.2f}%{sf_time}"))

    if s_finetuned:
        best_sft = max(s_finetuned, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        sft_acc = float(best_sft["acc1"])
        sft_sec = best_sft.get("pcnn_seconds")
        sft_time = f" | {_fmt_sec(sft_sec)}" if sft_sec is not None else ""
        bars_data.append((f"S (Finetuned)\n({short_label(best_sft)})", sft_acc, ENGINE_COLORS["comparator_s_finetuned"], f"{sft_acc - (cls_acc or sft_acc):+.2f}%{sft_time}"))

    if not s_frozen and not s_finetuned and s_generic:
        best_s = max(s_generic, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        s_acc = float(best_s["acc1"])
        s_sec = best_s.get("pcnn_seconds")
        s_time = f" | {_fmt_sec(s_sec)}" if s_sec is not None else ""
        bars_data.append((f"Rede S\n({short_label(best_s)})", s_acc, ENGINE_COLORS["comparator_s"], f"{s_acc - (cls_acc or s_acc):+.2f}%{s_time}"))

    if best_ncd is not None:
        n_acc = float(best_ncd["acc1"])
        n_sec = best_ncd.get("pcnn_seconds")
        n_time = f" | {_fmt_sec(n_sec)}" if n_sec is not None else ""
        bars_data.append((f"NCD (Proposto)\n({short_label(best_ncd)})", n_acc, ENGINE_COLORS["compression"], f"{n_acc - (cls_acc or n_acc):+.2f}%{n_time}"))

    if len(bars_data) < 2:
        return

    fig, ax = plt.subplots(figsize=(max(8.0, 1.7 * len(bars_data)), 5.2))
    names = [b[0] for b in bars_data]
    vals = [b[1] for b in bars_data]
    cols = [b[2] for b in bars_data]
    notes = [b[3] for b in bars_data]

    bars = ax.bar(range(len(vals)), vals, color=cols, edgecolor="black", linewidth=0.8, width=0.55)
    ylo, yhi = _smart_ylim(vals, cls_acc, best_knn)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Acurácia Top-1 no Teste (%)", fontweight="bold")
    ax.set_title("Resumo Executivo: Baseline vs. Re-ranking PCNN", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    if cls_acc is not None:
        ax.axhline(cls_acc, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.8)

    for bar, v, note in zip(bars, vals, notes):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + (yhi - ylo) * 0.02,
            f"{v:.2f}%\n({note})",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )
    fig.savefig(output_path, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)


def save_pareto_chart(plt: Any, all_records: Sequence[Dict[str, Any]], output_path: Path, dpi: int = 300) -> None:
    valid = [
        r for r in all_records
        if isinstance(r.get("acc1"), float) and isinstance(r.get("pcnn_seconds"), float) and float(r["pcnn_seconds"]) > 0
    ]
    if len(valid) < 2:
        return

    cls_acc, best_knn = baseline_values(all_records)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    s_runs = [r for r in valid if str(r.get("engine")) == "comparator_s"]
    s_frozen = [r for r in s_runs if _s_variant(r) == "frozen"]
    s_finetuned = [r for r in s_runs if _s_variant(r) == "finetuned"]
    s_generic = [r for r in s_runs if _s_variant(r) == "generic"]

    if s_frozen:
        best_sf = max(s_frozen, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        ax.scatter([float(best_sf["pcnn_seconds"])], [float(best_sf["acc1"])],
                   c=ENGINE_COLORS["comparator_s_frozen"], marker="s", s=110, edgecolors="black", alpha=0.9, label="PCNN + S (Frozen)")
        ax.annotate(short_label(best_sf), (float(best_sf["pcnn_seconds"]), float(best_sf["acc1"])),
                    textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold")

    if s_finetuned:
        best_sft = max(s_finetuned, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        ax.scatter([float(best_sft["pcnn_seconds"])], [float(best_sft["acc1"])],
                   c=ENGINE_COLORS["comparator_s_finetuned"], marker="D", s=110, edgecolors="black", alpha=0.9, label="PCNN + S (Finetuned)")
        ax.annotate(short_label(best_sft), (float(best_sft["pcnn_seconds"]), float(best_sft["acc1"])),
                    textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold")

    if not s_frozen and not s_finetuned and s_generic:
        best_s = max(s_generic, key=lambda r: _sort_key_acc_then_time(r, "acc1"))
        ax.scatter([float(best_s["pcnn_seconds"])], [float(best_s["acc1"])],
                   c=ENGINE_COLORS["comparator_s"], marker="s", s=110, edgecolors="black", alpha=0.9, label="PCNN + S (Melhor)")
        ax.annotate(short_label(best_s), (float(best_s["pcnn_seconds"]), float(best_s["acc1"])),
                    textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold")

    ncd_runs = [r for r in valid if str(r.get("engine")) == "compression"]
    best_ncd_per_comp: Dict[str, Dict[str, Any]] = {}
    for r in ncd_runs:
        comp = str(r.get("compressor") or "unknown")
        if comp not in best_ncd_per_comp or _sort_key_acc_then_time(r, "acc1") > _sort_key_acc_then_time(best_ncd_per_comp[comp], "acc1"):
            best_ncd_per_comp[comp] = r

    knn_sec = _extract_knn_time(all_records)
    if best_knn is not None and knn_sec is not None:
        best_k_keys = [r.get("best_knn") for r in all_records if r.get("best_knn")]
        k_name = best_k_keys[0] if best_k_keys else "k-NN"
        ax.scatter([knn_sec], [best_knn],
                   c=ENGINE_COLORS["best_knn"], marker="^", s=115, edgecolors="black", alpha=0.9, label="Melhor k-NN (FAISS)")
        ax.annotate(f"k-NN ({k_name})\n{_fmt_sec(knn_sec)}", (knn_sec, best_knn),
                    textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold")

    if best_ncd_per_comp:
        xs = [float(r["pcnn_seconds"]) for r in best_ncd_per_comp.values()]
        ys = [float(r["acc1"]) for r in best_ncd_per_comp.values()]
        ax.scatter(xs, ys, c=ENGINE_COLORS["compression"], marker="o", s=110, edgecolors="black", alpha=0.9, label="PCNN + NCD (Melhor por compressor)")
        for r in best_ncd_per_comp.values():
            ax.annotate(short_label(r), (float(r["pcnn_seconds"]), float(r["acc1"])),
                        textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold")

    if cls_acc is not None:
        ax.axhline(cls_acc, color="#d62728", linestyle="--", linewidth=1.3, label=f"Classificador Base C ({cls_acc:.2f}%)")

    ax.set_xscale("log")
    ax.set_xlabel("Tempo de Inferência / Re-ranking no Teste (segundos, escala log)", fontweight="bold")
    ax.set_ylabel("Acurácia Top-1 no Teste (%)", fontweight="bold")
    ax.set_title("Compromisso Acurácia vs. Custo Computacional", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    fig.savefig(output_path, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grafica la comparación de re-ranking (red S vs compresión).")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--title", default="Rendimiento Top-1: Clasificador C vs. Red S vs. Compresión NCD")
    parser.add_argument("--mode", default="bar", choices=list(VALID_MODES))
    parser.add_argument("--value", default="acc1", choices=list(VALID_VALUES))
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--min-value", type=float, default=None)
    parser.add_argument("--no-baseline", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    csv_path = Path(args.csv).expanduser()
    if not csv_path.is_file():
        return 1

    all_records = load_summary(csv_path)
    records = prepare_records(all_records, value=args.value, top_n=args.top_n, min_value=args.min_value)
    if not records:
        return 1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "bar" and args.value == "acc1":
        save_executive_chart(plt, all_records, output.parent / "plot_executive.png", dpi=int(args.dpi))
        save_pareto_chart(plt, all_records, output.parent / "plot_pareto_time.png", dpi=int(args.dpi))

    if args.mode == "executive":
        save_executive_chart(plt, all_records, output, dpi=int(args.dpi))
        return 0
    if args.mode == "pareto":
        save_pareto_chart(plt, all_records, output, dpi=int(args.dpi))
        return 0

    cls_acc, best_knn = (None, None) if args.no_baseline else baseline_values(all_records)
    labels = axis_labels(records)
    fig_w = max(7.0, 0.85 * (len(records) + 2) + 4.0)
    figure, axes = plt.subplots(figsize=(fig_w, 6.0))

    if args.mode == "grouped":
        active_series = [
            (field, color) for field, color in GROUPED_SERIES
            if any(isinstance(r.get(field), float) for r in records)
        ] or [("acc1", "#1f77b4")]
        width = 0.8 / len(active_series)
        middle = (len(active_series) - 1) / 2.0
        group_handles = []
        all_vals = []
        for pos, (field, color) in enumerate(active_series):
            vals = [float(r.get(field) or 0.0) for r in records]
            all_vals.extend(vals)
            offsets = [idx + (pos - middle) * width for idx in range(len(vals))]
            bars = axes.bar(offsets, vals, width=width, color=color, edgecolor="black", linewidth=0.5, label=field)
            group_handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="black", label=field))
            for bar, h in zip(bars, vals):
                axes.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
        ylo, yhi = _smart_ylim(all_vals, cls_acc, best_knn)
        axes.set_ylim(ylo, yhi)
        axes.set_xticks(range(len(labels)))
        axes.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        axes.set_ylabel("Acurácia (%)", fontweight="bold")
        axes.set_title(args.title, fontsize=13, fontweight="bold")
        axes.grid(axis="y", linestyle="--", alpha=0.7)
        axes.legend(handles=group_handles, loc="lower left", fontsize=9)
    else:
        plot_labels: List[str] = []
        vals: List[float] = []
        colors: List[str] = []
        top_notes: List[str] = []

        if cls_acc is not None:
            plot_labels.append("Classificador C\n(Base)")
            vals.append(cls_acc)
            colors.append(ENGINE_COLORS["classifier_c"])
            top_notes.append(f"{cls_acc:.2f}%")

        if best_knn is not None:
            knn_sec = _extract_knn_time(all_records)
            knn_time = f" ({_fmt_sec(knn_sec)})" if knn_sec is not None else ""
            best_k_keys = [r.get("best_knn") for r in all_records if r.get("best_knn")]
            k_name = best_k_keys[0] if best_k_keys else "k-NN"
            plot_labels.append(f"Melhor k-NN\n({k_name}){knn_time}")
            vals.append(best_knn)
            colors.append(ENGINE_COLORS["best_knn"])
            top_notes.append(f"{best_knn:.2f}%\n{_fmt_sec(knn_sec)}" if knn_sec is not None else f"{best_knn:.2f}%")

        for l, r in zip(labels, records):
            v = float(r.get(args.value) or 0.0)
            sec = r.get("pcnn_seconds")
            t_str = _fmt_sec(sec)
            plot_labels.append(f"{l}\n({t_str})" if t_str else l)
            vals.append(v)
            colors.append(_record_color(r))
            top_notes.append(f"{v:.2f}%\n{t_str}" if t_str else f"{v:.2f}%")

        bars = axes.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.6)
        ylo, yhi = _smart_ylim(vals, cls_acc, best_knn)
        axes.set_ylim(ylo, yhi)
        for bar, h, note in zip(bars, vals, top_notes):
            axes.text(bar.get_x() + bar.get_width() / 2, h + (yhi - ylo) * 0.015, note, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        axes.set_xticks(range(len(plot_labels)))
        axes.set_xticklabels(plot_labels, rotation=45, ha="right", fontsize=8.5)
        axes.set_ylabel(f"{args.value.upper()} (%)", fontweight="bold")
        axes.set_title(args.title, fontsize=13, fontweight="bold")
        axes.grid(axis="y", linestyle="--", alpha=0.7)

        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=ENGINE_COLORS["classifier_c"], edgecolor="black", label="Classificador Base C"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ENGINE_COLORS["best_knn"], edgecolor="black", label="Melhor k-NN"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ENGINE_COLORS["comparator_s_frozen"], edgecolor="black", label="PCNN + S (Frozen)"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ENGINE_COLORS["comparator_s_finetuned"], edgecolor="black", label="PCNN + S (Finetuned)"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ENGINE_COLORS["compression"], edgecolor="black", label="PCNN + Compressão NCD"),
        ]
        if cls_acc is not None:
            axes.axhline(cls_acc, color="#d62728", linestyle="--", linewidth=1.2, label=f"Linha base C = {cls_acc:.2f}%")
        axes.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)

    figure.savefig(output, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())