#!/usr/bin/env python3
"""Consolidación y filtrado dinámico de experimentos de re-ranking (Fase 13).

Implementa la sección 2 de ``cline_docs/plan_fase13.md``: barre
``outputs/rerank/*/`` (una carpeta por ejecución de
``scripts/run_reranking.py``), lee ``metrics.json`` + ``config.json`` (y
``compression.json`` cuando existe) y construye una tabla única con la exactitud
del *re-ranking* de cada configuración. Los filtros son **dinámicos**: se pueden
incluir o excluir compresores, motores, métricas informacionales y ejecuciones
completas sin editar el script.

Salidas (por defecto junto a los resultados)::

    <outputs-dir>/summary_evaluation.csv     # tabla plana (una fila por run)
    <outputs-dir>/summary_evaluation.md      # tabla Markdown + descartadas
    <outputs-dir>/summary_evaluation.json    # registros + filtros aplicados

Notas
-----
* **pandas** (Fase 14): la tabla se construye con :func:`to_frame`, se filtra
  con máscaras vectorizadas y se escribe con ``DataFrame.to_csv``
  (``float_format="%.4f"``, ``na_rep=""``). ``scripts/plot_comparison.py`` lee
  después ese mismo CSV con ``pandas.read_csv``.
* Los nombres de columna siguen el vocabulario de ``metrics.json``
  (``acc1``/``acc_af``/``acc_cc``), no el ``accuracy_top1`` del borrador del
  plan, para poder cruzar la tabla con los artefactos sin traducciones.
* Los compresores por defecto ignorados (:data:`DEFAULT_IGNORE_COMPRESSORS`)
  **se suman** a ``--ignore-compressors``; use ``--no-default-ignores`` para
  desactivarlos y quedarse sólo con lo que se pase por línea de comandos.

Uso
---
::

    # Todo lo que haya en outputs/rerank, menos los compresores por defecto
    env/bin/python scripts/evaluate_experiments.py

    # Sólo zstd/lz4/brotli, ignorando además las ejecuciones de humo
    env/bin/python scripts/evaluate_experiments.py \
        --only-compressors zstd lz4 brotli --exclude-smoke

    # Excluir los runs de humo de la Fase 5 y exigir una exactitud mínima
    env/bin/python scripts/evaluate_experiments.py \
        --ignore-runs 'smoke_fase5*' --min-acc1 70
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("evaluate_experiments")

#: Raíz del proyecto (``scripts/`` -> ``..``).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

#: Directorio por defecto con las ejecuciones (una carpeta por corrida).
DEFAULT_OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs" / "rerank"

#: Compresores excluidos por defecto (ver la nota del encabezado).
DEFAULT_IGNORE_COMPRESSORS: Tuple[str, ...] = (
    "lzf",
    "onlinerlbwt",
    "shoco",
    "smaz",
)

#: Columnas del CSV/Markdown, en orden estable.
CSV_COLUMNS: Tuple[str, ...] = (
    "run_name",
    "engine",
    "compressor",
    "metric",
    "rerank",
    "k_classes",
    "n_neighbors",
    "knn_backend",
    "affinity_mapping",
    "calibrated_tau",
    "n_candidates",
    "n_test",
    "acc1",
    "acc_af",
    "acc_cc",
    "delta_vs_classifier",
    "delta_vs_knn",
    "best_knn",
    "classifier_acc1",
    "best_knn_acc1",
    "mean_affinity",
    "pcnn_seconds",
    "smoke",
    "timestamp",
)

#: Columnas numéricas (se ordenan como números y se alinean a la derecha).
NUMERIC_COLUMNS: Tuple[str, ...] = (
    "k_classes",
    "n_neighbors",
    "calibrated_tau",
    "n_candidates",
    "n_test",
    "acc1",
    "acc_af",
    "acc_cc",
    "delta_vs_classifier",
    "delta_vs_knn",
    "classifier_acc1",
    "best_knn_acc1",
    "mean_affinity",
    "pcnn_seconds",
)


# --------------------------------------------------------------------------- #
# 1. Lectura de artefactos
# --------------------------------------------------------------------------- #
def read_json(path: Path) -> Dict[str, Any]:
    """Lee ``path`` y devuelve ``{}`` si no existe o no es un objeto JSON.

    Examples
    --------
    >>> read_json(Path("no-existe.json"))
    {}
    """
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        LOGGER.warning("No se pudo leer %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _as_float(value: Any) -> Optional[float]:
    """Convierte ``value`` a ``float``; ``None`` si no es numérico.

    Examples
    --------
    >>> _as_float(73.7), _as_float(None), _as_float("74.2")
    (73.7, None, 74.2)
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_missing(value: Any) -> bool:
    """``True`` para ``None``, ``NaN``, ``pd.NA`` y ``NaT``.

    Examples
    --------
    >>> _is_missing(None), _is_missing(float("nan")), _is_missing("zstd")
    (True, True, False)
    """
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - valores no escalares
        return False


def _py_scalar(value: Any) -> Any:
    """Escalar nativo (``int``/``float``/``str``) o ``None`` si falta.

    Examples
    --------
    >>> _py_scalar(np.int64(7)), _py_scalar(np.float64("nan")), _py_scalar("x")
    (7, None, 'x')
    """
    if _is_missing(value):
        return None
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _clean_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convierte los escalares de pandas/NumPy a tipos nativos y vacía los nulos.

    Examples
    --------
    >>> _clean_records([{"acc1": np.float64(73.5), "compressor": np.nan}])
    [{'acc1': 73.5, 'compressor': None}]
    """
    return [
        {key: _py_scalar(value) for key, value in record.items()}
        for record in records
    ]


def to_frame(
    records: Sequence[Dict[str, Any]],
    columns: Sequence[str] = CSV_COLUMNS,
) -> pd.DataFrame:
    """``DataFrame`` de los registros con las columnas y *dtypes* del CSV.

    Las columnas de :data:`NUMERIC_COLUMNS` se fuerzan a ``float64``, los
    recuentos de :data:`INTEGER_COLUMNS` a ``Int64`` (admite nulos) y el resto
    queda como texto; así ``to_csv(float_format="%.4f")`` escribe ``73.7374``
    para ``acc1`` y ``198`` para ``n_test``, igual que la versión de la Fase 13.

    Examples
    --------
    >>> frame = to_frame([{"run_name": "a", "acc1": 73.7373, "n_test": 198}])
    >>> list(frame.columns[:2]), float(frame.loc[0, "acc1"])
    (['run_name', 'engine'], 73.7373)
    >>> int(frame.loc[0, "n_test"]), frame.loc[0, "compressor"] is None
    (198, True)
    """
    frame = pd.DataFrame(list(records))
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    frame = frame[list(columns)]
    for column in columns:
        if column in INTEGER_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(
                "Int64"
            )
        elif column in NUMERIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            frame[column] = frame[column].astype("object")
    return frame


def extract_rerank_block(
    metrics: Dict[str, Any], mode: Optional[str] = None
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Devuelve ``(modo, bloque)`` de exactitud del *re-ranking*.

    ``metrics["rerank"]`` es ``{}`` con ``--rerank none``, tiene una sola clave
    (``pcnn``/``poe``/``sknn``) y admite más de una si se compararon modos en la
    misma corrida; en ese caso se prefiere ``mode``, luego el único modo
    presente y, si hay varios, el de mayor ``acc1``.

    Examples
    --------
    >>> metrics = {"rerank": {"pcnn": {"acc1": 70.0}, "poe": {"acc1": 60.0}}}
    >>> extract_rerank_block(metrics)[0]
    'pcnn'
    >>> extract_rerank_block(metrics, "poe")[1]["acc1"]
    60.0
    >>> extract_rerank_block({"rerank": {}})
    (None, {})
    """
    rerank = metrics.get("rerank") or {}
    if not isinstance(rerank, dict) or not rerank:
        return None, {}
    blocks = {
        str(name): block
        for name, block in rerank.items()
        if isinstance(block, dict)
    }
    if not blocks:
        return None, {}
    if mode is not None and mode in blocks:
        return mode, blocks[mode]
    if len(blocks) == 1:
        name = next(iter(blocks))
        return name, blocks[name]
    name = max(blocks, key=lambda key: _as_float(blocks[key].get("acc1")) or 0.0)
    return name, blocks[name]


def best_knn_accuracy(
    knn: Dict[str, Any],
) -> Tuple[Optional[float], Optional[str]]:
    """Mejor ``acc1`` de los ``K`` evaluados y su nombre (``"K10"``, etc.).

    ``metrics["knn"]`` es ``{"K1": 54.54, "K3": ...}`` en este proyecto; se
    acepta también ``{"K1": {"acc1": 54.54}}`` por robustez frente a formatos
    alternativos.

    Examples
    --------
    >>> best_knn_accuracy({"K1": 50.0, "K5": 55.5})
    (55.5, 'K5')
    >>> best_knn_accuracy({"K1": {"acc1": 50.0}})
    (50.0, 'K1')
    >>> best_knn_accuracy({})
    (None, None)
    """
    scores: List[Tuple[float, str]] = []
    for name, block in (knn or {}).items():
        acc1 = _as_float(block.get("acc1") if isinstance(block, dict) else block)
        if acc1 is not None:
            scores.append((acc1, str(name)))
    if not scores:
        return None, None
    acc1, name = max(scores)
    return acc1, name



# --------------------------------------------------------------------------- #
# 2. Descubrimiento y extracción de ejecuciones
# --------------------------------------------------------------------------- #
def discover_runs(outputs_dir: Path) -> List[Path]:
    """Subcarpetas de ``outputs_dir`` que contienen ``metrics.json``.

    Examples
    --------
    >>> discover_runs(Path("/ruta/que/no/existe"))
    []
    """
    if not outputs_dir.is_dir():
        return []
    runs = [
        entry
        for entry in outputs_dir.iterdir()
        if entry.is_dir() and (entry / "metrics.json").is_file()
    ]
    return sorted(runs, key=lambda entry: entry.name)


def extract_run_record(run_dir: Path) -> Optional[Dict[str, Any]]:
    """Resume una ejecución en un registro plano (una fila de la tabla).

    Cruza ``config.json`` (qué se ejecutó), ``metrics.json`` (qué se obtuvo) y
    ``compression.json`` (mapeo y ``tau`` del motor) y tolera tanto los runs de
    la Fase 12 como los de la Fase 5 (sin ``similarity_engine`` ni bloque
    ``pcnn``). ``calibrated_tau`` es el ``tau`` efectivo del mapeo ``exp``
    (calibrado con ``calibrate_tau`` o pasado con ``--affinity-tau``) y queda
    vacío con ``linear``/``inverse``, que no lo usan.

    Examples
    --------
    >>> extract_run_record(Path("/ruta/que/no/existe")) is None
    True
    """
    if not (run_dir / "metrics.json").is_file():
        return None
    metrics = read_json(run_dir / "metrics.json")
    config = read_json(run_dir / "config.json")
    compression = read_json(run_dir / "compression.json")

    settings = metrics.get("settings") or {}
    classifier = metrics.get("classifier") or {}
    knn = metrics.get("knn") or {}
    pcnn = metrics.get("pcnn") or {}
    engine_compression = pcnn.get("compression") or {}

    declared_mode = settings.get("rerank") or config.get("rerank_mode")
    mode, block = extract_rerank_block(
        metrics, str(declared_mode) if declared_mode else None
    )
    rerank_mode = mode or str(declared_mode or "none")
    #: Con ``--rerank none`` no hay bloque de re-ranking: valen las de ``C``.
    measured = block or classifier

    engine = str(
        config.get("similarity_engine")
        or settings.get("similarity_engine")
        or "comparator_s"
    ).strip().lower()
    mapping = compression.get("affinity_mapping") or engine_compression.get(
        "affinity_mapping"
    )
    tau_record = compression.get("tau_calibration") or {}
    if tau_record.get("applied"):
        calibrated_tau = _as_float(tau_record.get("tau"))
    elif str(mapping or "").strip().lower() == "exp":
        calibrated_tau = _as_float(compression.get("tau"))
    else:
        calibrated_tau = None

    best_knn_acc1, best_knn_name = best_knn_accuracy(knn)
    accuracy = pcnn.get("accuracy") or {}

    return {
        "run_name": run_dir.name,
        "engine": engine,
        "compressor": config.get("compressor")
        or engine_compression.get("compressor")
        or "",
        "metric": config.get("info_metric")
        or settings.get("info_metric")
        or engine_compression.get("metric")
        or "",
        "rerank": rerank_mode,
        "k_classes": pcnn.get("k_classes"),
        "n_neighbors": pcnn.get("n_neighbors"),
        "knn_backend": pcnn.get("knn_backend") or "",
        "affinity_mapping": mapping or "",
        "calibrated_tau": calibrated_tau,
        "n_candidates": settings.get("n_candidates") or pcnn.get("n_candidates"),
        "n_test": classifier.get("total"),
        "acc1": _as_float(measured.get("acc1")),
        "acc_af": _as_float(measured.get("acc_af")),
        "acc_cc": _as_float(measured.get("acc_cc")),
        "delta_vs_classifier": _as_float(block.get("delta_vs_classifier")),
        "delta_vs_knn": _as_float(block.get("delta_vs_knn")),
        "best_knn": block.get("best_knn") or best_knn_name or "",
        "classifier_acc1": _as_float(classifier.get("acc1")),
        "best_knn_acc1": best_knn_acc1,
        "mean_affinity": _as_float(accuracy.get("mean_affinity")),
        "pcnn_seconds": _as_float(pcnn.get("seconds")),
        "smoke": bool(config.get("smoke", False)),
        "timestamp": str(config.get("timestamp") or ""),
        "phase": config.get("phase"),
        "path": str(run_dir),
    }


# --------------------------------------------------------------------------- #
# 3. Filtros dinámicos y ordenación
# --------------------------------------------------------------------------- #
def matches_any(value: str, patterns: Sequence[str]) -> bool:
    """``True`` si ``value`` coincide con algún patrón glob de ``patterns``.

    Examples
    --------
    >>> matches_any("smoke_fase5_final", ["smoke_fase5*"])
    True
    >>> matches_any("zstd", [])
    False
    """
    return any(fnmatch.fnmatchcase(value, pattern) for pattern in patterns)


def _normalize(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    """Minúsculas y sin espacios; ``None`` se propaga (filtro desactivado)."""
    if values is None:
        return None
    return [str(value).strip().lower() for value in values]


def filter_records(
    records: Sequence[Dict[str, Any]],
    *,
    ignore_runs: Sequence[str] = (),
    only_runs: Optional[Sequence[str]] = None,
    ignore_engines: Sequence[str] = (),
    only_engines: Optional[Sequence[str]] = None,
    ignore_compressors: Sequence[str] = (),
    only_compressors: Optional[Sequence[str]] = None,
    ignore_metrics: Sequence[str] = (),
    only_metrics: Optional[Sequence[str]] = None,
    exclude_smoke: bool = False,
    only_smoke: bool = False,
    min_acc1: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    """Aplica los filtros y devuelve ``(conservados, descartados)``.

    Cada descarte viaja con el motivo (``"--ignore-runs"``, ``"--min-acc1"``,
    ...) para poder auditar la tabla final. Los filtros de compresor y de
    métrica informacional sólo se aplican a los runs del motor ``compression``:
    una corrida con la red ``S`` no tiene compresor y no debe caer por esa vía.
    Los patrones de ``--only-runs``/``--ignore-runs`` admiten ``*``/``?``.

    Examples
    --------
    >>> runs = [
    ...     {"run_name": "a", "engine": "compression", "compressor": "lzf",
    ...      "metric": "ncd", "acc1": 10.0, "smoke": False},
    ...     {"run_name": "b", "engine": "compression", "compressor": "zstd",
    ...      "metric": "ncd", "acc1": 70.0, "smoke": False},
    ... ]
    >>> kept, dropped = filter_records(runs, ignore_compressors=["lzf"])
    >>> [record["run_name"] for record in kept], len(dropped)
    (['b'], 1)
    >>> kept, dropped = filter_records(runs, min_acc1=50.0)
    >>> kept[0]["run_name"], dropped[0][1]
    ('b', '--min-acc1 (10.00 < 50.00)')

    Notas
    -----
    ``--only-compressors``/``--only-metrics`` **desactivan** sus listas de
    ignorados (así se puede revivir un compresor vetado por defecto), igual que
    en la versión de la Fase 13; los filtros de ejecución y de motor sí se
    combinan entre sí.
    """
    only_runs_l = _normalize(only_runs)
    ignore_runs_l = _normalize(ignore_runs) or []
    only_engines_l = _normalize(only_engines)
    ignore_engines_l = _normalize(ignore_engines) or []
    only_compressors_l = _normalize(only_compressors)
    ignore_compressors_l = _normalize(ignore_compressors) or []
    only_metrics_l = _normalize(only_metrics)
    ignore_metrics_l = _normalize(ignore_metrics) or []
    threshold = None if min_acc1 is None else float(min_acc1)

    frame = pd.DataFrame(list(records))
    if frame.empty:
        return [], []
    for column in ("run_name", "engine", "compressor", "metric"):
        if column not in frame.columns:
            frame[column] = ""
    names = frame["run_name"].fillna("").astype(str).str.strip()
    engines = frame["engine"].fillna("").astype(str).str.strip().str.lower()
    compressors = frame["compressor"].fillna("").astype(str).str.strip().str.lower()
    metrics = frame["metric"].fillna("").astype(str).str.strip().str.lower()
    accuracies = pd.to_numeric(frame.get("acc1"), errors="coerce").fillna(0.0)
    smoke = (
        frame["smoke"].fillna(False).astype(bool)
        if "smoke" in frame.columns
        else pd.Series(False, index=frame.index)
    )
    compressed = engines == "compression"

    conditions: List[Tuple[np.ndarray, Any]] = []

    def add(mask: Any, reason: Any) -> None:
        """Registra ``(máscara, motivo)`` respetando el orden de prioridad."""
        conditions.append(
            (
                np.asarray(mask.fillna(False) if hasattr(mask, "fillna") else mask,
                           dtype=bool),
                reason,
            )
        )

    if only_runs_l is not None:
        add(
            ~names.str.lower().map(lambda value: matches_any(value, only_runs_l)),
            "--only-runs",
        )
    if ignore_runs_l:
        add(
            names.str.lower().map(lambda value: matches_any(value, ignore_runs_l)),
            "--ignore-runs",
        )
    if exclude_smoke:
        add(smoke, "--exclude-smoke")
    if only_smoke:
        add(~smoke, "--only-smoke")
    if only_engines_l is not None:
        add(~engines.isin(only_engines_l), "--only-engines")
    if ignore_engines_l:
        add(engines.isin(ignore_engines_l), "--ignore-engines")
    if only_compressors_l is not None:
        add(compressed & ~compressors.isin(only_compressors_l), "--only-compressors")
    elif ignore_compressors_l:
        # Misma semántica que la Fase 13: ``--only-compressors`` desactiva la
        # lista de ignorados (permite revivir un compresor vetado por defecto).
        add(compressed & compressors.isin(ignore_compressors_l), "--ignore-compressors")
    if only_metrics_l is not None:
        add(compressed & ~metrics.isin(only_metrics_l), "--only-metrics")
    elif ignore_metrics_l:
        add(compressed & metrics.isin(ignore_metrics_l), "--ignore-metrics")
    if threshold is not None:
        below = accuracies < threshold
        add(
            below,
            np.array(
                [
                    f"--min-acc1 ({value:.2f} < {threshold:.2f})"
                    for value in accuracies
                ],
                dtype=object,
            ),
        )

    if not conditions:
        return _clean_records(frame.to_dict("records")), []

    reasons = np.select(
        [mask for mask, _ in conditions],
        [reason for _, reason in conditions],
        default="",
    )
    kept_mask = np.array([not str(reason) for reason in reasons], dtype=bool)
    kept = _clean_records(frame[kept_mask].to_dict("records"))
    dropped = [
        (str(name), str(reason))
        for name, reason in zip(names[~kept_mask], reasons[~kept_mask])
    ]
    return kept, dropped


def sort_records(
    records: Sequence[Dict[str, Any]],
    key: str = "acc1",
    ascending: bool = False,
) -> List[Dict[str, Any]]:
    """Ordena los registros por ``key`` (numérica o textual) con pandas.

    Los valores ausentes van al final en ambos sentidos (``na_position``).

    Examples
    --------
    >>> rows = [{"acc1": 10.0}, {"acc1": 70.0}]
    >>> [row["acc1"] for row in sort_records(rows)]
    [70.0, 10.0]
    >>> [row["acc1"] for row in sort_records(rows, ascending=True)]
    [10.0, 70.0]
    >>> [row.get("acc1") for row in sort_records(rows + [{"x": 1}])]
    [70.0, 10.0, None]
    """
    frame = pd.DataFrame(list(records))
    if frame.empty or key not in frame.columns:
        return _clean_records(list(records))
    if key in NUMERIC_COLUMNS:
        frame = frame.assign(**{key: pd.to_numeric(frame[key], errors="coerce")})
    else:
        frame = frame.assign(**{key: frame[key].astype("object")})
    frame = frame.sort_values(
        by=key, ascending=bool(ascending), kind="stable", na_position="last"
    )
    return _clean_records(frame.to_dict("records"))


# --------------------------------------------------------------------------- #
# 4. Formato de tablas y descripción de filtros
# --------------------------------------------------------------------------- #
#: Columnas que se muestran en consola y en el Markdown (subconjunto del CSV).
DISPLAY_COLUMNS: Tuple[str, ...] = (
    "run_name",
    "engine",
    "compressor",
    "metric",
    "rerank",
    "n_neighbors",
    "acc1",
    "acc_af",
    "acc_cc",
    "delta_vs_classifier",
)

#: Columnas que son recuentos (se imprimen sin decimales).
INTEGER_COLUMNS: Tuple[str, ...] = (
    "k_classes",
    "n_neighbors",
    "n_candidates",
    "n_test",
)

#: Orden en el que se describen los filtros en el Markdown y la consola.
FILTER_KEYS: Tuple[str, ...] = (
    "outputs_dir",
    "only_runs",
    "ignore_runs",
    "only_engines",
    "ignore_engines",
    "only_compressors",
    "ignore_compressors",
    "only_metrics",
    "ignore_metrics",
    "exclude_smoke",
    "only_smoke",
    "min_acc1",
    "sort_by",
)


def format_cell(column: str, value: Any) -> str:
    """Celda textual de ``column``: ``-`` si está vacía, 2 decimales si es número.

    Examples
    --------
    >>> format_cell("acc1", 73.7374), format_cell("acc1", None)
    ('73.74', '-')
    >>> format_cell("compressor", ""), format_cell("n_neighbors", 3)
    ('-', '3')
    >>> format_cell("calibrated_tau", 3.2471)
    '3.247'
    """
    if value is None or value == "":
        return "-"
    number = _as_float(value)
    if number is None:
        return str(value)
    if column in INTEGER_COLUMNS:
        return str(int(number))
    if column in ("calibrated_tau", "pcnn_seconds"):
        return f"{number:.3f}"
    return f"{number:.2f}"


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    aligns: Optional[Sequence[str]] = None,
) -> str:
    """Tabla de texto alineada por columnas (``<`` izquierda, ``>`` derecha).

    Examples
    --------
    >>> format_table(["run", "acc1"], [["zstd", "73.74"], ["S", "74.24"]])
    'run   acc1\\n----  -----\\nzstd  73.74\\nS     74.24'
    >>> print(format_table(["n"], [["7"], ["12"]], aligns=[">"]))
     n
    --
     7
    12
    """
    names = [str(header) for header in headers]
    align_list = list(aligns) if aligns else ["<"] * len(names)
    if len(align_list) != len(names):
        raise ValueError(
            "aligns debe tener una entrada por columna: "
            f"{len(align_list)} != {len(names)}."
        )
    body = [[str(cell) for cell in row] for row in rows]
    widths = [len(name) for name in names]
    for row in body:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render(cells: Sequence[str]) -> str:
        parts = [
            cells[index].rjust(widths[index])
            if align_list[index] == ">"
            else cells[index].ljust(widths[index])
            for index in range(len(cells))
        ]
        return "  ".join(parts).rstrip()

    lines = [render(names), render(["-" * width for width in widths])]
    lines.extend(render(row) for row in body)
    return "\n".join(lines)


def format_records_table(
    records: Sequence[Dict[str, Any]],
    columns: Sequence[str] = DISPLAY_COLUMNS,
) -> str:
    """Tabla de consola (:func:`format_table` + :func:`format_cell`).

    Examples
    --------
    >>> rows = [{"run_name": "a", "compressor": "zstd", "acc1": 73.7374}]
    >>> table = format_records_table(rows, ("run_name", "compressor", "acc1"))
    >>> table.splitlines()[0].split(), table.splitlines()[2].split()
    (['run_name', 'compressor', 'acc1'], ['a', 'zstd', '73.74'])
    """
    aligns = [">" if column in NUMERIC_COLUMNS else "<" for column in columns]
    rows = [
        [format_cell(column, record.get(column)) for column in columns]
        for record in records
    ]
    return format_table(columns, rows, aligns=aligns)


def describe_filters(filters: Dict[str, Any]) -> List[str]:
    """Frases Markdown con los filtros activos (una por filtro).

    Examples
    --------
    >>> describe_filters({"ignore_compressors": ["lzf"]})
    ['- `--ignore-compressors`: lzf']
    >>> describe_filters({})
    ['- (sin filtros: se incluyen todas las ejecuciones encontradas)']
    """
    lines: List[str] = []
    for key in FILTER_KEYS:
        value = filters.get(key)
        if not value:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, (list, tuple)):
            lines.append(f"- `{flag}`: {', '.join(str(item) for item in value)}")
        else:
            lines.append(f"- `{flag}`: {value}")
    return lines or [
        "- (sin filtros: se incluyen todas las ejecuciones encontradas)"
    ]


def best_by(
    records: Sequence[Dict[str, Any]], key: str = "compressor"
) -> List[Dict[str, Any]]:
    """Mejor ``acc1`` por valor de ``key``, de mayor a menor (``groupby``).

    Examples
    --------
    >>> rows = [{"compressor": "zstd", "acc1": 70.0},
    ...         {"compressor": "zstd", "acc1": 75.0},
    ...         {"compressor": "lz4", "acc1": 60.0}]
    >>> [(row["compressor"], row["acc1"]) for row in best_by(rows)]
    [('zstd', 75.0), ('lz4', 60.0)]
    """
    frame = pd.DataFrame(list(records))
    if frame.empty or key not in frame.columns:
        return []
    frame = frame.assign(acc1=pd.to_numeric(frame.get("acc1"), errors="coerce"))
    frame = frame[frame["acc1"].notna()]
    if frame.empty:
        return []
    groups = frame[key].fillna("").astype(str)
    winners = frame["acc1"].groupby(groups, sort=False).idxmax()
    return sort_records(
        _clean_records(frame.loc[winners].to_dict("records")), key="acc1"
    )


# --------------------------------------------------------------------------- #
# 5. Escritura de resúmenes
# --------------------------------------------------------------------------- #
def write_csv(
    records: Sequence[Dict[str, Any]],
    path: Path,
    columns: Sequence[str] = CSV_COLUMNS,
) -> Path:
    """Escribe la tabla plana (una fila por ejecución) con pandas.

    ``float_format="%.4f"`` y ``na_rep=""`` reproducen el formato exacto de la
    Fase 13 (``acc1`` con 4 decimales, celdas vacías para lo ausente y recuentos
    enteros sin decimales).

    Examples
    --------
    >>> import tempfile
    >>> target = Path(tempfile.mkdtemp()) / "t.csv"
    >>> write_csv([{"run_name": "a", "acc1": 73.737373, "n_test": 198}],
    ...           target, ("run_name", "acc1", "n_test")).is_file()
    True
    >>> print(target.read_text().strip().splitlines()[1])
    a,73.7374,198
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = to_frame(records, columns)
    frame.to_csv(
        target,
        index=False,
        na_rep="",
        float_format="%.4f",
        lineterminator="\n",
    )
    return target


def write_markdown(
    records: Sequence[Dict[str, Any]],
    path: Path,
    excluded: Sequence[Tuple[str, str]] = (),
    filters: Optional[Dict[str, Any]] = None,
    columns: Sequence[str] = DISPLAY_COLUMNS,
    title: str = "Resumen de experimentos de re-ranking (Fase 13)",
) -> Path:
    """Tabla Markdown + filtros aplicados + ejecuciones descartadas."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    lines: List[str] = [
        f"# {title}",
        "",
        f"Generado: `{stamp}`",
        "",
        f"- Ejecuciones incluidas: **{len(records)}**",
    ]
    if excluded:
        lines.append(f"- Ejecuciones descartadas: **{len(excluded)}**")
    lines.append("")

    if records:
        lines.append("## Configuraciones incluidas")
        lines.append("")
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join("---" for _ in columns) + "|")
        for record in records:
            cells = [format_cell(column, record.get(column)) for column in columns]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("## Mejor configuración por compresor")
        lines.append("")
        lines.append("| compresor | métrica | re-ranking | acc1 |")
        lines.append("|---|---|---|---|")
        for record in best_by(records):
            lines.append(
                "| {} | {} | {} | {} |".format(
                    format_cell("compressor", record.get("compressor")),
                    format_cell("metric", record.get("metric")),
                    format_cell("rerank", record.get("rerank")),
                    format_cell("acc1", record.get("acc1")),
                )
            )
        lines.append("")

    lines.append("## Filtros aplicados")
    lines.append("")
    lines.extend(describe_filters(filters or {}))
    lines.append("")

    if excluded:
        lines.append("## Ejecuciones descartadas")
        lines.append("")
        lines.append("| ejecución | motivo |")
        lines.append("|---|---|")
        for name, reason in excluded:
            lines.append(f"| {name} | {reason} |")
        lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def write_json_report(
    records: Sequence[Dict[str, Any]],
    path: Path,
    excluded: Sequence[Tuple[str, str]] = (),
    filters: Optional[Dict[str, Any]] = None,
) -> Path:
    """Registro completo (incluye ``path``/``phase``) para trazabilidad."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "filters": dict(filters or {}),
        "count": len(records),
        "runs": _clean_records(records),
        "excluded": [
            {"run_name": name, "reason": reason} for name, reason in excluded
        ],
    }
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return target


# --------------------------------------------------------------------------- #
# 6. CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    """``argparse`` agrupado del consolidado (plan_fase13.md, sección 2)."""
    parser = argparse.ArgumentParser(
        description=(
            "Consolida outputs/rerank/*/metrics.json en una tabla (CSV, Markdown "
            "y JSON) y permite incluir o ignorar compresores, motores, métricas "
            "y ejecuciones de forma dinámica."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    source = parser.add_argument_group("origen")
    source.add_argument(
        "--outputs-dir",
        default=str(DEFAULT_OUTPUTS_DIR),
        help="Directorio raíz con una carpeta por ejecución (metrics.json).",
    )

    runs = parser.add_argument_group("filtros de ejecución")
    runs.add_argument(
        "--only-runs",
        nargs="+",
        default=None,
        help="Sólo estas carpetas de ejecución (admite globs, p. ej. 'fase13_*').",
    )
    runs.add_argument(
        "--ignore-runs",
        nargs="+",
        default=[],
        help="Carpetas de ejecución a descartar (admite globs).",
    )
    smoke = runs.add_mutually_exclusive_group()
    smoke.add_argument(
        "--exclude-smoke",
        action="store_true",
        help="Descarta las corridas con 'smoke': true en config.json.",
    )
    smoke.add_argument(
        "--only-smoke",
        action="store_true",
        help="Se queda sólo con las corridas de humo (smoke: true).",
    )
    runs.add_argument(
        "--min-acc1",
        type=float,
        default=None,
        help="Exige acc1 >= este valor (en porcentaje).",
    )

    engines = parser.add_argument_group("filtros de motor")
    engines.add_argument(
        "--only-engines",
        nargs="+",
        default=None,
        help="Sólo estos motores de similitud (comparator_s, compression).",
    )
    engines.add_argument(
        "--ignore-engines",
        nargs="+",
        default=[],
        help="Motores de similitud a descartar.",
    )
    engines.add_argument(
        "--sort-by",
        default="acc1",
        choices=list(CSV_COLUMNS),
        help="Columna de ordenación de la tabla.",
    )
    engines.add_argument(
        "--ascending",
        action="store_true",
        help="Ordena de menor a mayor (por defecto, de mayor a menor).",
    )

    compressors = parser.add_argument_group("filtros de compresión")
    compressors.add_argument(
        "--ignore-compressors",
        nargs="+",
        default=None,
        help=(
            "Compresores a descartar; se SUMAN a la lista por defecto "
            f"{list(DEFAULT_IGNORE_COMPRESSORS)}."
        ),
    )
    compressors.add_argument(
        "--no-default-ignores",
        action="store_true",
        help="No aplicar la lista de compresores ignorados por defecto.",
    )
    compressors.add_argument(
        "--only-compressors",
        nargs="+",
        default=None,
        help="Si se especifica, sólo se conservan estos compresores.",
    )
    compressors.add_argument(
        "--ignore-metrics",
        nargs="+",
        default=[],
        help="Métricas informacionales a descartar (ncd, cdm, clm).",
    )
    compressors.add_argument(
        "--only-metrics",
        nargs="+",
        default=None,
        help="Si se especifica, sólo se conservan estas métricas.",
    )

    output = parser.add_argument_group("salida")
    output.add_argument(
        "--csv",
        default=None,
        help="Ruta del CSV (por defecto <outputs-dir>/summary_evaluation.csv).",
    )
    output.add_argument(
        "--markdown",
        default=None,
        help="Ruta del Markdown (por defecto <outputs-dir>/summary_evaluation.md).",
    )
    output.add_argument(
        "--json-out",
        default=None,
        help="Ruta del JSON (por defecto <outputs-dir>/summary_evaluation.json).",
    )
    output.add_argument(
        "--print-limit",
        type=int,
        default=25,
        help="Filas máximas de la tabla por consola (0 = todas).",
    )
    output.add_argument(
        "--quiet",
        action="store_true",
        help="No imprime la tabla; sólo escribe los ficheros.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Consolida las ejecuciones y devuelve el código de salida (0 = OK)."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    outputs_dir = Path(args.outputs_dir).expanduser().resolve()
    run_dirs = discover_runs(outputs_dir)
    if not run_dirs:
        print(
            "No se encontró ninguna ejecución con metrics.json en "
            f"{outputs_dir}. Ejecute antes scripts/run_reranking.py."
        )
        return 0

    records = [
        record
        for record in (extract_run_record(run_dir) for run_dir in run_dirs)
        if record is not None
    ]
    defaults = [] if args.no_default_ignores else list(DEFAULT_IGNORE_COMPRESSORS)
    ignore_compressors = list(
        dict.fromkeys([*defaults, *(args.ignore_compressors or [])])
    )
    filters: Dict[str, Any] = {
        "outputs_dir": str(outputs_dir),
        "only_runs": args.only_runs,
        "ignore_runs": args.ignore_runs,
        "only_engines": args.only_engines,
        "ignore_engines": args.ignore_engines,
        "only_compressors": args.only_compressors,
        "ignore_compressors": ignore_compressors,
        "only_metrics": args.only_metrics,
        "ignore_metrics": args.ignore_metrics,
        "exclude_smoke": args.exclude_smoke,
        "only_smoke": args.only_smoke,
        "min_acc1": args.min_acc1,
        "sort_by": args.sort_by,
    }

    kept, dropped = filter_records(
        records,
        ignore_runs=args.ignore_runs,
        only_runs=args.only_runs,
        ignore_engines=args.ignore_engines,
        only_engines=args.only_engines,
        ignore_compressors=ignore_compressors,
        only_compressors=args.only_compressors,
        ignore_metrics=args.ignore_metrics,
        only_metrics=args.only_metrics,
        exclude_smoke=args.exclude_smoke,
        only_smoke=args.only_smoke,
        min_acc1=args.min_acc1,
    )
    kept = sort_records(kept, key=args.sort_by, ascending=args.ascending)
    for name, reason in dropped:
        LOGGER.info("Descartada %s (%s)", name, reason)

    csv_path = write_csv(
        kept,
        Path(args.csv) if args.csv else outputs_dir / "summary_evaluation.csv",
    )
    md_path = write_markdown(
        kept,
        Path(args.markdown)
        if args.markdown
        else outputs_dir / "summary_evaluation.md",
        excluded=dropped,
        filters=filters,
    )
    json_path = write_json_report(
        kept,
        Path(args.json_out)
        if args.json_out
        else outputs_dir / "summary_evaluation.json",
        excluded=dropped,
        filters=filters,
    )

    if args.quiet:
        LOGGER.info("CSV=%s | Markdown=%s | JSON=%s", csv_path, md_path, json_path)
        return 0

    print(
        f"\n--- RESUMEN CONSOLIDADO DE EXPERIMENTOS ({len(kept)} de "
        f"{len(records)} ejecuciones) ---"
    )
    if not kept:
        print("Ninguna ejecución cumple con los filtros especificados.")
    else:
        limit = (
            len(kept) if args.print_limit <= 0 else min(args.print_limit, len(kept))
        )
        print(format_records_table(kept[:limit]))
        if limit < len(kept):
            print(f"... ({len(kept) - limit} filas más en {csv_path})")
        compressor_rows = best_by(kept)
        if len(compressor_rows) > 1:
            print("\n--- MEJOR CONFIGURACIÓN POR COMPRESOR ---")
            print(
                format_records_table(
                    compressor_rows,
                    ("compressor", "metric", "rerank", "acc1"),
                )
            )
        top = kept[0]
        print(
            f"\nMejor {args.sort_by}="
            f"{format_cell(args.sort_by, top.get(args.sort_by))} "
            f"({top['run_name']}) | clasificador C: "
            f"{format_cell('acc1', top.get('classifier_acc1'))} % | mejor k-NN: "
            f"{format_cell('acc1', top.get('best_knn_acc1'))} %"
        )
    if dropped:
        print(f"Descartadas: {len(dropped)} (detalle en {md_path})")
    print(f"\nResumen guardado en:\n  {csv_path}\n  {md_path}\n  {json_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

