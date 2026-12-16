from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_CSV: Path = Path(
    "/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/outputs/Q1_Flies_Consolidated/consolidated_best_per_exp.csv"
)
DEFAULT_OUT_DIR: Path = Path(
    "/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/outputs/Q1_Flies_Consolidated"
)

SIZE_ORDER: Tuple[str, ...] = ("pico", "nano", "tiny")

ACC1_METHODS: Tuple[str, ...] = ("C", "CxKNN", "CxS_frozen", "CxS_finetuned", "CxNCD")
ACC1_LABELS: Dict[str, str] = {
    "C": "Base C",
    "CxKNN": "C × k-NN",
    "CxS_frozen": "C × S (Frozen)",
    "CxS_finetuned": "C × S (Finetuned)",
    "CxNCD": "C × NCD (Proposto)",
}
ACC1_COLORS: Dict[str, str] = {
    "C": "#7f7f7f",
    "CxKNN": "#2ca02c",
    "CxS_frozen": "#1f77b4",
    "CxS_finetuned": "#9467bd",
    "CxNCD": "#ff7f0e",
}

CLASS_METHODS: Tuple[str, ...] = ("CxS_frozen", "CxS_finetuned", "CxNCD")
CLASS_LABELS: Dict[str, str] = {
    "CxS_frozen": "C × S (Frozen)",
    "CxS_finetuned": "C × S (Finetuned)",
    "CxNCD": "C × NCD (Proposto)",
}


def _fmt_sec(sec: float) -> str:
    if not np.isfinite(sec) or sec <= 0:
        return ""
    if sec < 0.01:
        return f"{sec:.4f}s"
    return f"{sec:.2f}s"


def _filter_jumbo_scratch_segmented(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[
        (df["data_mode"] == "Segmented")
        & (df["arch"] == "jumbo")
        & (df["size"].isin(SIZE_ORDER))
    ].copy()
    if "training_regime" in sub.columns and sub["training_regime"].notna().any():
        scratch_only = sub[sub["training_regime"].fillna("").str.lower() == "scratch"]
        if not scratch_only.empty:
            sub = scratch_only
    return sub


def plot_accuracy_panel(ax: plt.Axes, df_sub: pd.DataFrame, title: str) -> float:
    sizes = [s for s in SIZE_ORDER if s in df_sub["size"].values]
    x = np.arange(len(sizes))
    n_m = len(ACC1_METHODS)
    width = 0.155
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

    min_val = 100.0
    for idx, method in enumerate(ACC1_METHODS):
        vals: List[float] = []
        notes: List[str] = []
        for sz in sizes:
            row = df_sub[(df_sub["size"] == sz) & (df_sub["method"] == method)]
            if row.empty or pd.isna(row.iloc[0]["acc1"]):
                vals.append(0.0)
                notes.append("")
                continue
            r = row.iloc[0]
            acc = float(r["acc1"])
            vals.append(acc)
            if acc > 0:
                min_val = min(min_val, acc)

            t_str = ""
            if method == "CxKNN" and pd.notna(r.get("knn_seconds")) and float(r["knn_seconds"]) > 0:
                t_str = f"\n({_fmt_sec(float(r['knn_seconds']))})"
            elif method in ("CxS_frozen", "CxS_finetuned", "CxNCD") and pd.notna(r.get("pcnn_seconds")) and float(r["pcnn_seconds"]) > 0:
                t_str = f"\n({_fmt_sec(float(r['pcnn_seconds']))})"
            notes.append(f"{acc:.1f}%{t_str}")

        bars = ax.bar(
            x + offsets[idx],
            vals,
            width=width,
            color=ACC1_COLORS[method],
            edgecolor="black",
            linewidth=0.6,
            label=ACC1_LABELS[method],
        )
        for bar, v, note in zip(bars, vals, notes):
            if v > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.5,
                    note,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Jumbo-{s.capitalize()}" for s in sizes], fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    return min_val


def make_accuracy_chart(df_jumbo: pd.DataFrame, out_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    m0 = plot_accuracy_panel(axes[0], df_jumbo[df_jumbo["sampling"] == "none"], "(a) Sem Reponderação (Samp-none)")
    m1 = plot_accuracy_panel(axes[1], df_jumbo[df_jumbo["sampling"] == "mst"], "(b) Com MST / FG-CCDB (Samp-mst)")

    low = max(55.0, min(m0, m1) - 5.0)
    axes[0].set_ylim(low, 105.0)
    axes[0].set_ylabel("Acurácia Top-1 no Teste (%)", fontsize=10, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), fontsize=8.5, framealpha=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvo: {out_path}")


def make_class_balance_chart(df_jumbo: pd.DataFrame, out_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    panels = [
        ("none", "(a) Sem Reponderação (Samp-none)"),
        ("mst", "(b) Com MST / FG-CCDB (Samp-mst)"),
    ]

    for ax, (samp, ptitle) in zip(axes, panels):
        sub = df_jumbo[df_jumbo["sampling"] == samp]
        sizes = [s for s in SIZE_ORDER if s in sub["size"].values]
        # Cada escala tem 2 grupos de barras: A. fraterculus (acc_af) e C. capitata (acc_cc)
        group_labels: List[str] = []
        for sz in sizes:
            group_labels.append(f"{sz.capitalize()}\n(A. frat.)")
            group_labels.append(f"{sz.capitalize()}\n(C. cap.)")

        n_groups = len(group_labels)
        x = np.arange(n_groups)
        n_m = len(CLASS_METHODS)
        width = 0.24
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

        for idx, method in enumerate(CLASS_METHODS):
            vals: List[float] = []
            for sz in sizes:
                row = sub[(sub["size"] == sz) & (sub["method"] == method)]
                if row.empty:
                    vals.extend([0.0, 0.0])
                else:
                    r = row.iloc[0]
                    vals.append(float(r["acc_af"]) if pd.notna(r.get("acc_af")) else 0.0)
                    vals.append(float(r["acc_cc"]) if pd.notna(r.get("acc_cc")) else 0.0)

            bars = ax.bar(
                x + offsets[idx],
                vals,
                width=width,
                color=ACC1_COLORS[method],
                edgecolor="black",
                linewidth=0.6,
                label=CLASS_LABELS[method],
            )
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 0.6,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        fontweight="bold",
                        rotation=90,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(group_labels, fontsize=8.0, fontweight="bold")
        ax.set_title(ptitle, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.6)

    axes[0].set_ylim(50.0, 112.0)
    axes[0].set_ylabel("Acurácia por Espécie no Teste (%)", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=9.0, framealpha=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvo: {out_path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Gera gráficos analíticos principais para Jumbo (Scratch, Segmented).")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv)
    df_jumbo = _filter_jumbo_scratch_segmented(df)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_accuracy_chart(df_jumbo, out_dir / "plot_jumbo_accuracy.png", int(args.dpi))
    make_class_balance_chart(df_jumbo, out_dir / "plot_jumbo_class_balance.png", int(args.dpi))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())