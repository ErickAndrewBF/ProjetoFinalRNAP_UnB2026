"""Fachada de :mod:`src.cbnn` (Compression-Based Nearest Neighbours).

Fase 10 (``cline_docs/plan_fase10.md``): expone de forma unificada los **17
compresores** compilados (C/C++/Cython) y las utilidades para medir distancias
informacionales (``ncd``, ``cdm``, ``clm``) entre cadenas discretas.

Los compresores viven en :mod:`src.cbnn.compressors` (una clase por algoritmo,
todas derivadas de :class:`~src.cbnn.compressors.base.BaseCompressor`) y se
registran en :data:`COMPRESSOR_REGISTRY` para poder recorrer todas las
combinaciones de forma programática:

>>> from src.cbnn import AVAILABLE_COMPRESSORS, create_compressor
>>> len(AVAILABLE_COMPRESSORS)
17
>>> compressor = create_compressor("zstd")
>>> compressor.get_compressed_length("ABCDABCD") > 0
True

Estos compresores consumen **texto** (``str``; internamente lo codifican a
UTF-8). Para pasar de *embeddings* continuos a cadenas discretas use
:class:`src.categorizer.DeepEmbeddingCategorizer`.
"""

from __future__ import annotations

import argparse
import logging
from typing import Dict, List, Optional, Sequence, Tuple, Type, Union

import numpy as np

from .bktree import (
    AVAILABLE_BKTREES,
    BKTREE_REGISTRY,
    BKTreeWrapper,
    VALID_BKTREE_METRICS,
    create_bktree,
)

from .sequentials import (
    AbstractSequential,
    DamerauLevenshteinSequential,
    JaroWinklerSequential,
    LevenshteinSequential,
    SimonWhiteSequential,
)

from .compressors import (
    BaseCompressor,
    BrotliCompressor,
    Bz2Compressor,
    FSECompressor,
    FsstCompressor,
    GzipCompressor,
    Huff0Compressor,
    Lz4Compressor,
    LzavCompressor,
    LzfCompressor,
    LzmaCompressor,
    OnlineRLBWTCompressor,
    QuicklzCompressor,
    ShocoCompressor,
    SmazCompressor,
    SnappyCompressor,
    ZlibCompressor,
    ZstdCompressor,
)
from .metrics import Distance, aggregate_strings, concatenate_with_space

LOGGER = logging.getLogger(__name__)

#: Nombres de los 17 compresores exigidos por ``plan_fase10.md`` (sección 1).
EXPECTED_COMPRESSORS: Tuple[str, ...] = (
    "brotli",
    "bz2",
    "fse",
    "fsst",
    "gzip",
    "huff0",
    "lz4",
    "lzav",
    "lzf",
    "lzma",
    "onlinerlbwt",
    "quicklz",
    "shoco",
    "smaz",
    "snappy",
    "zlib",
    "zstd",
)

COMPRESSOR_REGISTRY: Dict[str, Type[BaseCompressor]] = {
    "brotli": BrotliCompressor,
    "bz2": Bz2Compressor,
    "fse": FSECompressor,
    "fsst": FsstCompressor,
    "gzip": GzipCompressor,
    "huff0": Huff0Compressor,
    "lz4": Lz4Compressor,
    "lzav": LzavCompressor,
    "lzf": LzfCompressor,
    "lzma": LzmaCompressor,
    "onlinerlbwt": OnlineRLBWTCompressor,
    "quicklz": QuicklzCompressor,
    "shoco": ShocoCompressor,
    "smaz": SmazCompressor,
    "snappy": SnappyCompressor,
    "zlib": ZlibCompressor,
    "zstd": ZstdCompressor,
}

SEQUENTIAL_REGISTRY = {
    "damerau_levenshtein": DamerauLevenshteinSequential,
    "jaro_winkler": JaroWinklerSequential,
    "levenshtein": LevenshteinSequential,
    "simon_white": SimonWhiteSequential,
}

AVAILABLE_SEQUENTIALS = tuple(sorted(SEQUENTIAL_REGISTRY.keys()))
AVAILABLE_COMPRESSORS: Tuple[str, ...] = tuple(sorted(COMPRESSOR_REGISTRY.keys()))
AVAILABLE_METRICS: Tuple[str, str, str] = ("ncd", "cdm", "clm")
#: Formas de emparejar la consulta con el candidato antes de comprimir.
VALID_AGGREGATIONS: Tuple[str, ...] = ("space", "concat", "interleave")


def _to_text(value: Union[str, bytes]) -> str:
    """Normaliza ``str``/``bytes`` al ``str`` que esperan los compresores."""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.decode("latin-1")
    return str(value)


def create_compressor(
    name: Union[str, Type[BaseCompressor], BaseCompressor],
) -> BaseCompressor:
    """Instancia un compresor del registro (o valida uno ya construido).

    Parameters
    ----------
    name:
        Nombre del registro (``"zstd"``, ``"brotli"``...), la clase del
        compresor o una instancia ya construida (se devuelve tal cual).

    Returns
    -------
    BaseCompressor
        Compresor listo para usar.

    Raises
    ------
    ValueError
        Si el nombre no está en :data:`COMPRESSOR_REGISTRY`.

    Examples
    --------
    >>> create_compressor("lz4").get_compressed_length("hello world") > 0
    True
    >>> isinstance(create_compressor(ZstdCompressor), ZstdCompressor)
    True
    """
    if isinstance(name, BaseCompressor):
        return name
    if isinstance(name, type) and issubclass(name, BaseCompressor):
        return name()
    key = str(name).strip().lower()
    if key not in COMPRESSOR_REGISTRY:
        raise ValueError(
            f"Compresor desconocido: {name!r}. Opciones: {list(AVAILABLE_COMPRESSORS)}"
        )
    return COMPRESSOR_REGISTRY[key]()


def compute_compression_distances(
    query_str: Union[str, bytes],
    candidate_strs: Sequence[Union[str, bytes]],
    compressor: BaseCompressor,
    metric: str = "ncd",
    candidate_lengths: Optional[np.ndarray] = None,
    aggregation: str = "space",
) -> np.ndarray:
    """Calcula la distancia informacional entre ``query_str`` y cada candidato.

    Parameters
    ----------
    query_str:
        Cadena de consulta (``str`` o ``bytes``; se normaliza a ``str``).
    candidate_strs:
        Cadenas candidatas contra las que se mide la distancia.
    compressor:
        Instancia de :class:`BaseCompressor` (ver :func:`create_compressor`).
    metric:
        ``"ncd"``, ``"cdm"`` o ``"clm"`` (ver :data:`AVAILABLE_METRICS`).
    candidate_lengths:
        Longitudes comprimidas pre-calculadas de los candidatos (``C(y)``); si
        se omite se recalculan. Reutilizarlas evita re-comprimir los K1
        candidatos en cada consulta.
    aggregation:
        Cómo se concatenan consulta y candidato antes de comprimir:
        ``"space"`` (``f"{a} {b}"``, por defecto), ``"concat"`` (sin separador)
        o ``"interleave"`` (entrelazado carácter a carácter). Ver
        :data:`VALID_AGGREGATIONS`.

    Returns
    -------
    numpy.ndarray
        Vector ``float64`` de longitud ``len(candidate_strs)`` con la métrica
        pedida por candidato.

    Raises
    ------
    ValueError
        Si ``metric`` o ``aggregation`` no son válidos, o si
        ``candidate_lengths`` no tiene la longitud de ``candidate_strs``.
    """
    metric_key = str(metric).strip().lower()
    if metric_key not in AVAILABLE_METRICS:
        raise ValueError(f"Métrica inválida: {metric!r}. Use {AVAILABLE_METRICS}.")

    aggregation_key = str(aggregation).strip().lower()
    if aggregation_key not in VALID_AGGREGATIONS:
        raise ValueError(
            f"Agregación inválida: {aggregation!r}. Use {VALID_AGGREGATIONS}."
        )

    candidates: List[str] = [_to_text(cand) for cand in candidate_strs]
    if not candidates:
        return np.empty(0, dtype=np.float64)

    if candidate_lengths is None:
        c_candidates = np.array(
            [compressor.get_compressed_length(cand) for cand in candidates],
            dtype=np.float64,
        )
    else:
        c_candidates = np.asarray(candidate_lengths, dtype=np.float64)
        if c_candidates.shape != (len(candidates),):
            raise ValueError(
                "candidate_lengths debe tener una longitud por candidato: "
                f"{c_candidates.shape} != ({len(candidates)},)."
            )

    query = _to_text(query_str)
    c_query = float(compressor.get_compressed_length(query))
    c_query_arr = np.full(len(candidates), c_query, dtype=np.float64)

    c_combined = np.empty(len(candidates), dtype=np.float64)
    for idx, cand in enumerate(candidates):
        if aggregation_key == "concat":
            joined = f"{query}{cand}"
        elif aggregation_key == "interleave":
            joined = aggregate_strings(query, cand, by_character=True)
        else:
            joined = concatenate_with_space(query, cand)
        c_combined[idx] = float(compressor.get_compressed_length(joined))

    dist_obj = Distance(c_candidates, c_query_arr, c_combined)
    return np.asarray(getattr(dist_obj, metric_key), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Smoke-test de validación (plan_fase10.md, sección 1)
# --------------------------------------------------------------------------- #
def run_smoke_test(
    names: Optional[Sequence[str]] = None,
    sample: str = "ABCDABCDABCDABCD",
    candidates: Sequence[str] = (
        "ABCDABCDABCDABCD",
        "ABCDABCDABCDABAB",
        "WXYZ0123WXYZ0123",
    ),
) -> Dict[str, int]:
    """Valida el registro y los 17 compresores (``plan_fase10.md``, sección 1).

    Comprueba:

    1. El registro contiene exactamente los 17 nombres de
       :data:`EXPECTED_COMPRESSORS` y todos son subclases de ``BaseCompressor``.
    2. Cada compresor se instancia y comprime: ``get_compressed_length(sample)``
       devuelve un ``int`` positivo y ``get_bits_per_character`` un ``float``
       finito.
    3. ``create_compressor`` acepta nombre, clase e instancia y rechaza los
       nombres desconocidos.
    4. Las tres métricas (``ncd``, ``cdm``, ``clm``) devuelven vectores
       finitos con las tres agregaciones (``space``, ``concat``,
       ``interleave``), y aceptar ``bytes`` da el mismo resultado que ``str``.
       Con ``concat`` algunas NCD pueden salir negativas si
       ``C(xy) < min(C(x), C(y))``: es una propiedad conocida de la métrica y
       se informa, no se considera un fallo.

    Parameters
    ----------
    names:
        Subconjunto de compresores a probar (``None`` = los 17).
    sample:
        Cadena de prueba para comprimir.
    candidates:
        Candidatos usados en el chequeo de distancias.

    Returns
    -------
    dict
        Longitud comprimida de ``sample`` por compresor (para inspección).

    Raises
    ------
    AssertionError
        Si algún chequeo falla.
    """
    if names is None:
        selected = list(AVAILABLE_COMPRESSORS)
    else:
        selected = [str(name).strip().lower() for name in names]

    print("\n=== 1. Registro de compresores ===")
    print(f"  COMPRESSOR_REGISTRY: {len(COMPRESSOR_REGISTRY)} entradas")
    assert set(COMPRESSOR_REGISTRY) == set(EXPECTED_COMPRESSORS), sorted(
        set(EXPECTED_COMPRESSORS) ^ set(COMPRESSOR_REGISTRY)
    )
    assert len(EXPECTED_COMPRESSORS) == 17, len(EXPECTED_COMPRESSORS)
    print(f"  AVAILABLE_COMPRESSORS = {list(AVAILABLE_COMPRESSORS)}")
    for key, cls in COMPRESSOR_REGISTRY.items():
        assert isinstance(cls, type) and issubclass(cls, BaseCompressor), key

    print("\n=== 2. Instanciación y compresión ===")
    lengths: Dict[str, int] = {}
    print(f"  {'compresor':<12} {'C(x)':>6} {'bits/car':>9}")
    print(f"  {'-' * 12} {'-' * 6} {'-' * 9}")
    for key in selected:
        compressor = create_compressor(key)
        length = compressor.get_compressed_length(sample)
        bits = compressor.get_bits_per_character(sample)
        assert isinstance(length, int) and length > 0, (key, length)
        assert isinstance(bits, float) and np.isfinite(bits), (key, bits)
        lengths[key] = length
        print(f"  {key:<12} {length:>6} {bits:>9.3f}")
    assert len(lengths) == len(selected), (len(lengths), len(selected))

    print("\n=== 3. create_compressor (nombre, clase e instancia) ===")
    from_class = create_compressor(COMPRESSOR_REGISTRY[selected[0]])
    from_instance = create_compressor(from_class)
    assert isinstance(from_class, COMPRESSOR_REGISTRY[selected[0]])
    assert from_instance is from_class
    try:
        create_compressor("no-existe")
    except ValueError as exc:
        print(f"  OK ValueError: {str(exc)[:70]}")
    else:  # pragma: no cover - sólo si el registro acepta basura
        raise AssertionError("create_compressor aceptó un nombre desconocido")

    print("\n=== 4. Distancias informacionales ===")
    negatives: List[Tuple[str, str, str, float]] = []
    for key in selected:
        compressor = create_compressor(key)
        minima = {}
        for metric in AVAILABLE_METRICS:
            for aggregation in VALID_AGGREGATIONS:
                dists = compute_compression_distances(
                    sample,
                    candidates,
                    compressor,
                    metric=metric,
                    aggregation=aggregation,
                )
                assert dists.shape == (len(candidates),), (key, metric, dists.shape)
                assert np.all(np.isfinite(dists)), (key, metric, aggregation, dists)
                if np.any(dists < 0.0):
                    negatives.append((key, metric, aggregation, float(dists.min())))
                minima[(metric, aggregation)] = float(dists.min())
        # bytes y str deben producir exactamente el mismo resultado
        as_str = compute_compression_distances(sample, candidates, compressor)
        as_bytes = compute_compression_distances(
            sample.encode("utf-8"),
            [cand.encode("utf-8") for cand in candidates],
            compressor,
        )
        assert np.allclose(as_str, as_bytes), (key, as_str, as_bytes)
        print(
            f"  {key:<12} ncd_min={minima[('ncd', 'space')]:.4f} "
            f"cdm_min={minima[('cdm', 'space')]:.4f} "
            f"clm_min={minima[('clm', 'space')]:.4f}"
        )

    probe = create_compressor(selected[0])
    empty = compute_compression_distances(sample, [], probe)
    assert empty.shape == (0,), empty.shape
    if negatives:
        print(
            f"  Nota: {len(negatives)} combinaciones dieron NCD/CDM negativa "
            "(C(xy) < min(C(x), C(y))), p. ej. "
            f"{negatives[0][0]}/{negatives[0][1]}/{negatives[0][2]}="
            f"{negatives[0][3]:.4f}"
        )
    for bad_metric, bad_agg in (("xyz", "space"), ("ncd", "xyz")):
        try:
            compute_compression_distances(
                sample, candidates, probe, metric=bad_metric, aggregation=bad_agg
            )
        except ValueError:
            continue
        # pragma: no cover - sólo si la validación de argumentos se rompe
        raise AssertionError(  # pragma: no cover
            f"aceptó metric={bad_metric} agg={bad_agg}"
        )

    print("\nTodos los chequeos de la Fase 10 (compresores) pasaron correctamente.")
    return lengths


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada del smoke-test: ``python -m src.cbnn``."""
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test de la Fase 10: registro de los 17 compresores y "
            "distancias informacionales (ncd/cdm/clm)."
        )
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help=(
            "Subconjunto de compresores a validar (por defecto los 17): "
            f"{list(AVAILABLE_COMPRESSORS)}"
        ),
    )
    parser.add_argument(
        "--sample", default="ABCDABCDABCDABCD", help="Cadena de prueba a comprimir."
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_smoke_test(names=args.only, sample=args.sample)
    return 0


__all__ = [
    "AVAILABLE_COMPRESSORS",
    "AVAILABLE_METRICS",
    "COMPRESSOR_REGISTRY",
    "EXPECTED_COMPRESSORS",
    "VALID_AGGREGATIONS",
    "BaseCompressor",
    "BrotliCompressor",
    "Bz2Compressor",
    "Distance",
    "FSECompressor",
    "FsstCompressor",
    "GzipCompressor",
    "Huff0Compressor",
    "Lz4Compressor",
    "LzavCompressor",
    "LzfCompressor",
    "LzmaCompressor",
    "OnlineRLBWTCompressor",
    "QuicklzCompressor",
    "ShocoCompressor",
    "SmazCompressor",
    "SnappyCompressor",
    "ZlibCompressor",
    "ZstdCompressor",
    "AbstractSequential",
    "DamerauLevenshteinSequential",
    "JaroWinklerSequential",
    "LevenshteinSequential",
    "SimonWhiteSequential",
    "aggregate_strings",
    "compute_compression_distances",
    "concatenate_with_space",
    "create_compressor",
    "run_smoke_test",
    "AVAILABLE_BKTREES",
    "AVAILABLE_SEQUENTIALS",
    "BKTREE_REGISTRY",
    "BKTreeWrapper",
    "SEQUENTIAL_REGISTRY",
    "VALID_BKTREE_METRICS",
    "create_bktree",
]


if __name__ == "__main__":
    raise SystemExit(main())

