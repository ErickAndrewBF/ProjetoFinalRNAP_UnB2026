#!/usr/bin/env python3
"""Gráfico comparativo de experimentos de re-ranking (Fase 13).

Implementa la sección 3 de ``cline_docs/plan_fase13.md``: lee el CSV que genera
``scripts/evaluate_experiments.py`` (``summary_evaluation.csv``) y dibuja la
comparación de exactitud Top-1 entre la red ``S`` y el motor de compresión.

Modos de dibujo (``--mode``)
----------------------------
``bar`` (por defecto)
    Barras de ``--value`` (``acc1``) por configuración, coloreadas por motor de
    similitud y con líneas de referencia del clasificador ``C`` y del mejor
    k-NN.
``grouped``
    Barras agrupadas ``acc1``/``acc_af``/``acc_cc`` por configuración (útil para
    ver el sesgo hacia ``af`` del conjunto de prueba).
``curve``
    Curva acumulada (configuraciones ordenadas de mejor a peor) para comparar
    rápidamente la forma del rendimiento.

Salida
------
``<output-dir>/comparison_plot.png`` a ``--dpi`` (300 por defecto) con el
backend ``Agg`` (no requiere pantalla), listo para la tesis.

El CSV se lee con **pandas** (``pd.read_csv``) y el filtrado/orden de las
configuraciones se hace con ``to_numeric``/``sort_values``/``head`` (Fase 14);
matplotlib sigue siendo la única dependencia opcional en tiempo de dibujo.

Uso
---
::

    # 1) consolidar resultados y 2) dibujar
    env/bin/python scripts/evaluate_experiments.py
    env/bin/python scripts/plot_comparison.py

    # sólo las 8 mejores configuraciones, barras agrupadas
    env/bin/python scripts/plot_comparison.py --mode grouped --top-n 8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

LOGGER = logging.getLogger("plot_comparison")

#: Raíz del proyecto (``scripts/`` -> ``..``).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

#: CSV del consolidado (``scripts/evaluate_experiments.py``).
DEFAULT_CSV: Path = PROJECT_ROOT / "outputs" / "rerank" / "summary_evaluation.csv"

#: PNG de salida por defecto.
DEFAULT_OUTPUT: Path = PROJECT_ROOT / "outputs" / "rerank" / "comparison_plot.png"

#: Columnas que se convierten a ``float`` al leer el CSV.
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
)

#: Color por motor de similitud (el resto de motores usa el gris).
ENGINE_COLORS: Dict[str, str] = {
    "comparator_s": "#4C72B0",
    "compression": "#DD8452",
}

#: Color de reserva para motores desconocidos.
FALLBACK_COLOR = "#8C8C8C"

#: Métricas de exactitud que se pueden dibujar en los modos ``bar``/``curve``.
VALID_VALUES: Tuple[str, str, str] = ("acc1", "acc_af", "acc_cc")

#: Modos de dibujo admitidos.
VALID_MODES: Tuple[str, str, str] = ("bar", "grouped", "curve")


# --------------------------------------------------------------------------- #
# 1. Lectura del CSV y etiquetas
# --------------------------------------------------------------------------- #
def load_frame(csv_path: Path) -> pd.DataFrame:
    """``DataFrame`` del CSV del consolidado (vacío si el fichero no existe).

    Las columnas de :data:`NUMERIC_FIELDS` se fuerzan a ``float`` con
    ``pandas.to_numeric`` (las celdas vacías quedan como ``NaN``); el resto se
    lee como texto para no perder identificadores.

    Examples
    --------
    >>> load_frame(Path("no-existe.csv")).empty
    True
    """
    path = Path(csv_path)
    if not path.is_file():
        return pd.DataFrame(columns=list(NUMERIC_FIELDS))
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for column in NUMERIC_FIELDS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def cast_record(row: Dict[str, Any]) -> Dict[str, Any]:
    """Normaliza una fila: ``""``/``NaN`` -> ``None`` y numéricos -> ``float``.

    Examples
    --------
    >>> cast_record({"run_name": "a", "acc1": "73.74", "compressor": ""})
    {'run_name': 'a', 'acc1': 73.74, 'compressor': None}
    """
    record: Dict[str, Any] = {}
    for key, value in row.items():
        if key in NUMERIC_FIELDS:
            number = pd.to_numeric(value, errors="coerce")
            record[key] = None if pd.isna(number) else float(number)
        else:
            missing = value is None or (
                not isinstance(value, str) and pd.isna(value)
            )
            text = "" if missing else str(value).strip()
            record[key] = text or None
    return record


def load_summary(csv_path: Path) -> List[Dict[str, Any]]:
    """Filas del CSV del consolidado (``[]`` si el fichero no existe).

    Examples
    --------
    >>> load_summary(Path("no-existe.csv"))
    []
    """
    frame = load_frame(csv_path)
    return [cast_record(row) for row in frame.to_dict("records")]


def short_label(record: Dict[str, Any]) -> str:
    """Etiqueta corta de la configuración para el eje ``x``.

    ``compression`` -> ``compresor/métrica`` (más ``/rerank`` si no es ``pcnn``);
    ``comparator_s`` -> ``S/rerank``.

    Examples
    --------
    >>> short_label({"engine": "compression", "compressor": "zstd",
    ...              "metric": "ncd", "rerank": "pcnn"})
    'zstd/ncd'
    >>> short_label({"engine": "compression", "compressor": "lz4",
    ...              "metric": "clm", "rerank": "sknn"})
    'lz4/clm/sknn'
    >>> short_label({"engine": "comparator_s", "rerank": "poe"})
    'S/poe'
    """
    engine = str(record.get("engine") or "").strip().lower()
    rerank = str(record.get("rerank") or "").strip().lower()
    compressor = record.get("compressor")
    if engine == "compression" and compressor:
        label = f"{compressor}/{record.get('metric') or '?'}"
        return f"{label}/{rerank}" if rerank and rerank != "pcnn" else label
    return f"S/{rerank or 'none'}"


def axis_labels(records: Sequence[Dict[str, Any]]) -> List[str]:
    """Etiquetas del eje ``x``, desambiguadas con el run si se repiten.

    Examples
    --------
    >>> axis_labels([{"engine": "comparator_s", "rerank": "poe"},
    ...              {"engine": "comparator_s", "rerank": "poe",
    ...               "run_name": "smoke_fase5"}])
    ['S/poe', 'S/poe\\n(run: smoke_fase5)']
    """
    labels = [short_label(record) for record in records]
    counts = {label: labels.count(label) for label in labels}
    resolved: List[str] = []
    for label, record in zip(labels, records):
        name = str(record.get("run_name") or "")
        if counts[label] > 1 and name:
            resolved.append(f"{label}\n(run: {name})")
        else:
            resolved.append(label)
    return resolved


def prepare_records(
    records: Sequence[Dict[str, Any]],
    value: str = "acc1",
    top_n: Optional[int] = None,
    min_value: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Filtra por ``min_value``, ordena por ``value`` (desc.) y recorta a ``top_n``.

    Todo con pandas: ``to_numeric`` + ``notna`` descartan las filas sin la
    métrica pedida, ``sort_values`` ordena y ``head`` recorta.

    Examples
    --------
    >>> rows = [{"acc1": 10.0}, {"acc1": 70.0}, {"acc1": None}]
    >>> [row["acc1"] for row in prepare_records(rows)]
    [70.0, 10.0]
    >>> [row["acc1"] for row in prepare_records(rows, top_n=1)]
    [70.0]
    >>> [row["acc1"] for row in prepare_records(rows, min_value=50.0)]
    [70.0]
    """
    frame = pd.DataFrame(list(records))
    if frame.empty or value not in frame.columns:
        return []
    frame = frame.assign(**{value: pd.to_numeric(frame[value], errors="coerce")})
    frame = frame[frame[value].notna()]
    if min_value is not None:
        frame = frame[frame[value] >= float(min_value)]
    if frame.empty:
        return []
    frame = frame.sort_values(by=value, ascending=False, kind="stable")
    if top_n is not None and int(top_n) > 0:
        frame = frame.head(int(top_n))
    return [cast_record(row) for row in frame.to_dict("records")]


def baseline_values(
    records: Sequence[Dict[str, Any]],
) -> Tuple[Optional[float], Optional[float]]:
    """``(acc1 del clasificador C, mejor acc1 de k-NN)`` de los registros.

    Examples
    --------
    >>> baseline_values([{"classifier_acc1": 74.2, "best_knn_acc1": 54.5}])
    (74.2, 54.5)
    >>> baseline_values([{}])
    (None, None)
    """
    classifier = [
        float(record["classifier_acc1"])
        for record in records
        if isinstance(record.get("classifier_acc1"), float)
    ]
    knn = [
        float(record["best_knn_acc1"])
        for record in records
        if isinstance(record.get("best_knn_acc1"), float)
    ]
    return (classifier[0] if classifier else None, max(knn) if knn else None)


# --------------------------------------------------------------------------- #
# 2. Dibujo (matplotlib con backend Agg)
# --------------------------------------------------------------------------- #
#: Series del modo ``grouped``: ``(columna, color)``.
GROUPED_SERIES: Tuple[Tuple[str, str], ...] = (
    ("acc1", "#4C72B0"),
    ("acc_af", "#55A868"),
    ("acc_cc", "#C44E52"),
)

#: Colores de las líneas de referencia (``C`` y mejor k-NN).
BASELINE_COLORS: Tuple[str, str] = ("#C44E52", "#55A868")


def import_pyplot() -> Any:
    """``matplotlib.pyplot`` configurado con el backend ``Agg`` (sin pantalla).

    Raises
    ------
    ImportError
        Si ``matplotlib`` no está instalado en el entorno.
    """
    import matplotlib  # noqa: PLC0415 - import diferido (dependencia opcional)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    return plt


def _decorate(
    plt: Any,
    axes: Any,
    labels: Sequence[str],
    ylabel: str,
    title: str,
    baseline: Optional[float],
    best_knn: Optional[float],
) -> None:
    """Ejes, rejilla, título y leyenda comunes a los tres modos."""
    axes.set_xticks(range(len(labels)))
    axes.set_xticklabels(labels, rotation=45, ha="right")
    axes.set_xlabel("Configuración experimental", fontweight="bold")
    axes.set_ylabel(ylabel, fontweight="bold")
    axes.set_title(title, fontsize=14, fontweight="bold")
    axes.set_ylim(0, 100)
    axes.grid(axis="y", linestyle="--", alpha=0.7)

    handles = [
        plt.Rectangle(
            (0, 0), 1, 1, facecolor=color, edgecolor="black", label=engine
        )
        for engine, color in ENGINE_COLORS.items()
    ]
    if baseline is not None:
        axes.axhline(
            baseline, color=BASELINE_COLORS[0], linestyle="--", linewidth=1.2
        )
        handles.append(
            plt.Line2D(
                [0],
                [0],
                color=BASELINE_COLORS[0],
                linestyle="--",
                label=f"C = {baseline:.2f}%",
            )
        )
    if best_knn is not None:
        axes.axhline(
            best_knn, color=BASELINE_COLORS[1], linestyle=":", linewidth=1.2
        )
        handles.append(
            plt.Line2D(
                [0],
                [0],
                color=BASELINE_COLORS[1],
                linestyle=":",
                label=f"mejor k-NN = {best_knn:.2f}%",
            )
        )
    axes.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)


def _figure_size(count: int) -> Tuple[float, float]:
    """Ancho proporcional al número de configuraciones (mínimo 6.5 pulgadas)."""
    return (max(6.5, 0.85 * max(count, 1) + 4.0), 6.0)


def draw_bar_chart(
    plt: Any,
    records: Sequence[Dict[str, Any]],
    value: str = "acc1",
    title: str = "",
    baseline: Optional[float] = None,
    best_knn: Optional[float] = None,
) -> Any:
    """Barras de ``value``, una por configuración, coloreadas por motor."""
    labels = axis_labels(records)
    values = [float(record.get(value) or 0.0) for record in records]
    colors = [
        ENGINE_COLORS.get(str(record.get("engine")), FALLBACK_COLOR)
        for record in records
    ]
    figure, axes = plt.subplots(figsize=_figure_size(len(values)))
    bars = axes.bar(
        range(len(values)), values, color=colors, edgecolor="black", linewidth=0.6
    )
    for bar, height in zip(bars, values):
        axes.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1.0,
            f"{height:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    _decorate(plt, axes, labels, f"{value.upper()} (%)", title, baseline, best_knn)
    return figure


def draw_grouped_chart(
    plt: Any,
    records: Sequence[Dict[str, Any]],
    title: str = "",
    baseline: Optional[float] = None,
) -> Any:
    """Barras agrupadas ``acc1``/``acc_af``/``acc_cc`` por configuración."""
    labels = axis_labels(records)
    figure, axes = plt.subplots(figsize=_figure_size(len(records)))
    width = 0.8 / len(GROUPED_SERIES)
    middle = (len(GROUPED_SERIES) - 1) / 2
    for position, (field, color) in enumerate(GROUPED_SERIES):
        values = [float(record.get(field) or 0.0) for record in records]
        offsets = [
            index + (position - middle) * width for index in range(len(values))
        ]
        bars = axes.bar(
            offsets,
            values,
            width=width,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            label=field,
        )
        for bar, height in zip(bars, values):
            axes.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.8,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    _decorate(plt, axes, labels, "Exactitud (%)", title, baseline, None)
    return figure


def draw_curve_chart(
    plt: Any,
    records: Sequence[Dict[str, Any]],
    value: str = "acc1",
    title: str = "",
    baseline: Optional[float] = None,
    best_knn: Optional[float] = None,
) -> Any:
    """Curva acumulada de ``value`` (configuraciones de mejor a peor)."""
    labels = axis_labels(records)
    values = [float(record.get(value) or 0.0) for record in records]
    figure, axes = plt.subplots(figsize=_figure_size(len(values)))
    axes.plot(
        range(len(values)),
        values,
        marker="o",
        color=ENGINE_COLORS["comparator_s"],
        linewidth=1.8,
        label=value,
    )
    for position, height in enumerate(values):
        axes.annotate(
            f"{height:.2f}",
            (position, height),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    _decorate(plt, axes, labels, f"{value.upper()} (%)", title, baseline, best_knn)
    return figure


def draw_figure(
    plt: Any,
    records: Sequence[Dict[str, Any]],
    mode: str = "bar",
    value: str = "acc1",
    title: str = "",
    baseline: Optional[float] = None,
    best_knn: Optional[float] = None,
) -> Any:
    """Despacha al modo de dibujo pedido (:data:`VALID_MODES`)."""
    if mode == "grouped":
        return draw_grouped_chart(plt, records, title=title, baseline=baseline)
    if mode == "curve":
        return draw_curve_chart(
            plt,
            records,
            value=value,
            title=title,
            baseline=baseline,
            best_knn=best_knn,
        )
    return draw_bar_chart(
        plt,
        records,
        value=value,
        title=title,
        baseline=baseline,
        best_knn=best_knn,
    )


# --------------------------------------------------------------------------- #
# 3. CLI
# --------------------------------------------------------------------------- #
#: Título por defecto del gráfico.
DEFAULT_TITLE = "Rendimiento Top-1: red S vs. motores de compresión (Fase 13)"


def build_arg_parser() -> argparse.ArgumentParser:
    """``argparse`` del gráfico comparativo (plan_fase13.md, sección 3)."""
    parser = argparse.ArgumentParser(
        description=(
            "Dibuja la comparación de exactitud del re-ranking (red S vs. motor "
            "de compresión) a partir del CSV generado por "
            "scripts/evaluate_experiments.py."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    source = parser.add_argument_group("entrada y salida")
    source.add_argument(
        "--csv",
        default=str(DEFAULT_CSV),
        help="CSV del consolidado (scripts/evaluate_experiments.py).",
    )
    source.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="PNG de salida.",
    )
    source.add_argument("--dpi", type=int, default=300, help="Resolución del PNG.")
    source.add_argument(
        "--title", default=DEFAULT_TITLE, help="Título del gráfico."
    )

    drawing = parser.add_argument_group("dibujo")
    drawing.add_argument(
        "--mode",
        default="bar",
        choices=list(VALID_MODES),
        help="Tipo de gráfico: barras, barras agrupadas por clase o curva.",
    )
    drawing.add_argument(
        "--value",
        default="acc1",
        choices=list(VALID_VALUES),
        help="Métrica a dibujar en los modos 'bar' y 'curve'.",
    )
    drawing.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Dibuja sólo las N mejores configuraciones (0 o vacío = todas).",
    )
    drawing.add_argument(
        "--min-value",
        type=float,
        default=None,
        help="Descarta configuraciones con --value por debajo de este valor.",
    )
    drawing.add_argument(
        "--no-baseline",
        action="store_true",
        help="No dibuja las líneas de referencia de C y del mejor k-NN.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Genera el PNG comparativo y devuelve el código de salida (0 = OK)."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    csv_path = Path(args.csv).expanduser()
    if not csv_path.is_file():
        print(
            f"No se encontró {csv_path}. Ejecute primero "
            "scripts/evaluate_experiments.py para generar el CSV."
        )
        return 1

    records = prepare_records(
        load_summary(csv_path),
        value=args.value,
        top_n=args.top_n,
        min_value=args.min_value,
    )
    if not records:
        print(
            f"El CSV {csv_path} no tiene filas utilizables para "
            f"--value {args.value}."
        )
        return 1

    try:
        plt = import_pyplot()
    except ImportError:
        print(
            "matplotlib no está instalado en este entorno: "
            "env/bin/pip install matplotlib"
        )
        return 1

    classifier_acc1, best_knn = baseline_values(records)
    if args.no_baseline:
        classifier_acc1, best_knn = None, None
    figure = draw_figure(
        plt,
        records,
        mode=args.mode,
        value=args.value,
        title=args.title,
        baseline=classifier_acc1,
        best_knn=best_knn,
    )

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(figure)

    labels = ", ".join(short_label(record) for record in records)
    print(
        f"Gráfico guardado en {output} "
        f"({output.stat().st_size} bytes, {int(args.dpi)} dpi, modo {args.mode})"
    )
    print(f"Configuraciones ({len(records)}): {labels}")
    if classifier_acc1 is not None:
        reference = f"Referencias: C={classifier_acc1:.2f}%"
        if best_knn is not None:
            reference += f" | mejor k-NN={best_knn:.2f}%"
        print(reference)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())




