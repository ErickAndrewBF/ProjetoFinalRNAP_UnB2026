"""Motor de compresión informacional (NCD/CDM/CLM) — Fase 11.

Fachada de alto nivel sobre los 17 compresores de :mod:`src.cbnn` y el
discretizador :class:`src.categorizer.DeepEmbeddingCategorizer`
(``cline_docs/plan_fase11.md``). Convierte *embeddings* en cadenas discretas y
mide distancias informacionales de forma **vectorizada**, con **caché de
pre-cómputo** de las longitudes comprimidas ``C(y)`` y exportación de registros
en JSON para el análisis posterior.

Fórmulas (las mismas de :class:`src.cbnn.metrics.Distance`, con
``x`` = consulta, ``y`` = candidato y ``xy`` = concatenación):

===========  ==========================================================
``ncd``      ``(C(xy) - min(C(x), C(y))) / max(C(x), C(y))``
``cdm``      ``C(xy) / (C(x) + C(y))``
``clm``      ``1 - (C(x) + C(y) - C(xy)) / C(xy)``
===========  ==========================================================

La diferencia con la Fase 10 es de **rendimiento y tolerancia**: aquí las
métricas se aplican con operaciones de ``numpy`` en lugar de ``np.vectorize``
(el resultado es idéntico; se verifica en :func:`smoke_test_scorer`), las
longitudes comprimidas se memoizan por contenido y cualquier anomalía numérica
de un compresor (división por cero, cadena vacía que colapsa, excepción de la
extensión C) degrada la afinidad a ``0.0`` en vez de detener el *re-ranking*.

Examples
--------
>>> from src.compression_scorer import CompressionScorer
>>> scorer = CompressionScorer("zstd", "ncd")
>>> query = "ABCDEFGH" * 8
>>> cands = [query, "0123456789" * 6 + "0123"]
>>> dists = scorer.compute_distances(query, cands)
>>> bool(dists[0] < dists[1]), dists.shape
(True, (2,))
>>> affs = scorer.compute_affinities(query, cands)
>>> bool(affs[0] > affs[1]), affs.shape
(True, (2,))

Notas
-----
* El coste dominante son las llamadas al compresor (una por par
  consulta/candidato y otra por candidato); esas llamadas no son vectorizables
  desde Python. La vectorización aplica a las métricas y a las afinidades, y la
  caché elimina la re-compresión de ``C(y)`` en cada consulta.
* ``ncd`` puede salir negativa (``C(xy) < min(C(x), C(y))``) y ``> 1`` en
  cadenas cortas por el *overhead* de cabecera del formato; es una propiedad de
  la métrica, no un fallo. :meth:`CompressionScorer.compute_affinities` recorta
  las distancias a ``[0, 2]`` antes de mapearlas.
* ``ncd(x, x)`` **no** es exactamente ``0``: ``C("x x") > C(x)`` por el
  separador y la cabecera del formato (con ``zstd`` y cadenas de 64 símbolos
  ronda ``0.22``). Lo que se cumple siempre es que es la **distancia mínima**
  y, por tanto, la **afinidad máxima**; con ``aggregation="concat"`` baja a
  ``~0.04``. Los umbrales absolutos de ``ncd`` deben calibrarse por compresor y
  por longitud, nunca asumirse.
* La pendiente ``tau`` del mapeo ``exp`` se puede calibrar (Fases 13 y 14) con
  dos entradas complementarias: :meth:`CompressionScorer.calibrate_tau` (pares
  aleatorios del *train*) y
  :meth:`CompressionScorer.calibrate_tau_from_pairs` (pares explícitos, p. ej.
  ``consulta -> vecino más cercano``, el régimen **local** que ve el PCNN y el
  que usa ``scripts/run_reranking.py --calibrate-tau knn``).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .categorizer import DeepEmbeddingCategorizer, FeatureLike
from .cbnn import (
    AVAILABLE_COMPRESSORS,
    AVAILABLE_METRICS,
    COMPRESSOR_REGISTRY,
    VALID_AGGREGATIONS,
    BaseCompressor,
    aggregate_strings,
    concatenate_with_space,
    create_compressor,
)

LOGGER = logging.getLogger(__name__)

#: Cadena o bytes (los compresores consumen texto; los bytes se decodifican).
CompressedLike = Union[str, bytes, bytearray, memoryview]

#: Compresor aceptado por el motor: nombre del registro, clase o instancia.
CompressorLike = Union[str, BaseCompressor, Any]

#: Mapeos de distancia a afinidad admitidos por
#: :meth:`CompressionScorer.compute_affinities`.
VALID_AFFINITY_MAPPINGS: Tuple[str, str, str] = ("linear", "exp", "inverse")

#: Pendiente por defecto del mapeo exponencial ``exp(-tau * d)``.
DEFAULT_AFFINITY_TAU: float = 5.0

#: Recorte superior de las distancias antes de mapearlas a afinidad.
MAX_DISTANCE: float = 2.0

#: Umbral por debajo del cual la distancia de referencia de
#: :meth:`CompressionScorer.calibrate_tau` se considera degenerada (un compresor
#: que no distingue las entradas); en ese caso la calibración no toca ``tau``.
TAU_REFERENCE_EPSILON: float = 1e-4

#: Nombre canónico del módulo: con ``python -m src.compression_scorer`` el
#: intérprete ejecuta el archivo como ``__main__``, pero el registro JSON debe
#: citar la ruta real del paquete.
MODULE_NAME: str = getattr(__spec__, "name", None) or __name__



# --------------------------------------------------------------------------- #
# 1. Utilidades numéricas y de normalización
# --------------------------------------------------------------------------- #
def _as_text(payload: CompressedLike) -> str:
    """Normaliza ``str``/``bytes`` al ``str`` que esperan los compresores.

    Los 17 compresores de :mod:`src.cbnn` codifican la entrada a UTF-8
    internamente, así que reciben texto; esta función acepta también los
    ``bytes`` que produce
    :meth:`src.categorizer.DeepEmbeddingCategorizer.transform_to_bytes`.

    Examples
    --------
    >>> _as_text("ABC"), _as_text(b"ABC")
    ('ABC', 'ABC')
    """
    if isinstance(payload, str):
        return payload
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1")
    raise TypeError(
        "Las cadenas deben ser str o bytes; se recibió "
        f"{type(payload).__name__}."
    )


def distances_from_lengths(
    candidate_lengths: Sequence[float],
    query_lengths: Sequence[float],
    combined_lengths: Sequence[float],
    metric: str = "ncd",
) -> np.ndarray:
    """Calcula ``ncd``/``cdm``/``clm`` de forma vectorizada a partir de ``C(·)``.

    Equivale a ``getattr(Distance(a, b, ab), metric)`` de
    :mod:`src.cbnn.metrics`, pero con operaciones de ``numpy`` en vez de
    ``np.vectorize`` (mismo resultado, sin bucle por elemento). Los casos
    degenerados —denominador nulo o ``NaN`` de entrada— se devuelven como
    ``NaN`` en esa posición para que el llamador decida (el motor los degrada a
    afinidad ``0.0``).

    Parameters
    ----------
    candidate_lengths:
        ``C(y)`` por candidato (``a`` en :class:`~src.cbnn.metrics.Distance`).
    query_lengths:
        ``C(x)`` de la consulta, escalar o vector.
    combined_lengths:
        ``C(xy)`` de cada par consulta/candidato.
    metric:
        ``"ncd"``, ``"cdm"`` o ``"clm"``. Ver
        :data:`src.cbnn.AVAILABLE_METRICS`.

    Returns
    -------
    numpy.ndarray
        ``float64`` con la forma difundida (*broadcast*) de las entradas.

    Raises
    ------
    ValueError
        Si ``metric`` no está en :data:`src.cbnn.AVAILABLE_METRICS`.

    Examples
    --------
    >>> distances_from_lengths([10.0], [10.0], [10.0], "ncd")
    array([0.])
    >>> distances_from_lengths([0.0], [0.0], [5.0], "ncd")
    array([nan])
    """
    metric_key = str(metric).strip().lower()
    if metric_key not in AVAILABLE_METRICS:
        raise ValueError(f"Métrica inválida: {metric!r}. Use {AVAILABLE_METRICS}.")

    cand = np.asarray(candidate_lengths, dtype=np.float64)
    query = np.asarray(query_lengths, dtype=np.float64)
    combined = np.asarray(combined_lengths, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        if metric_key == "ncd":
            denominator = np.maximum(cand, query)
            values = (combined - np.minimum(cand, query)) / denominator
        elif metric_key == "cdm":
            denominator = cand + query
            values = combined / denominator
        else:  # clm
            denominator = combined
            values = 1.0 - (cand + query - combined) / denominator

    degenerate = (denominator == 0.0) | ~np.isfinite(values)
    values = np.where(degenerate, np.nan, values)
    return np.asarray(values, dtype=np.float64)


def to_affinity(
    distances: Sequence[float],
    mapping: str = "linear",
    tau: float = DEFAULT_AFFINITY_TAU,
) -> np.ndarray:
    """Mapea distancias a afinidades en ``[0, 1]`` (mayor = más parecido).

    Primero se recortan las distancias a ``[0, MAX_DISTANCE]`` (las ``ncd``
    pueden salir negativas o ``> 1`` en cadenas cortas) y los ``NaN`` se tratan
    como la distancia máxima, de modo que un par que el compresor no pudo medir
    recibe afinidad ``0.0``.

    Parameters
    ----------
    distances:
        Distancias informacionales (``ncd``/``cdm``/``clm``).
    mapping:
        ``"linear"`` (``1 - d``), ``"exp"`` (``exp(-tau * d)``) o ``"inverse"``
        (``1 / (1 + d)``). Ver :data:`VALID_AFFINITY_MAPPINGS`.
    tau:
        Pendiente del mapeo exponencial.

    Returns
    -------
    numpy.ndarray
        Afinidades ``float64`` recortadas a ``[0, 1]``.

    Raises
    ------
    ValueError
        Si ``mapping`` no es válido.

    Examples
    --------
    >>> to_affinity([0.0, 1.0, 2.0], "linear")
    array([1., 0., 0.])
    >>> to_affinity([0.0, 0.5, 1.0], "inverse").round(4).tolist()
    [1.0, 0.6667, 0.5]
    >>> to_affinity([np.nan], "linear")
    array([0.])
    """
    mapping_key = str(mapping).strip().lower()
    if mapping_key not in VALID_AFFINITY_MAPPINGS:
        raise ValueError(
            f"Mapeo de afinidad inválido: {mapping!r}. "
            f"Use {VALID_AFFINITY_MAPPINGS}."
        )

    values = np.asarray(distances, dtype=np.float64)
    clipped = np.clip(np.nan_to_num(values, nan=MAX_DISTANCE), 0.0, MAX_DISTANCE)
    if mapping_key == "exp":
        affinities = np.exp(-float(tau) * clipped)
    elif mapping_key == "inverse":
        affinities = 1.0 / (1.0 + clipped)
    else:  # linear
        affinities = 1.0 - clipped
    return np.clip(np.asarray(affinities, dtype=np.float64), 0.0, 1.0)




# --------------------------------------------------------------------------- #
# 2. Motor de compresión informacional
# --------------------------------------------------------------------------- #
class CompressionScorer:
    """Distancias/afinidades ``ncd``/``cdm``/``clm`` con caché de pre-cómputo.

    Motor de la Fase 11 (``cline_docs/plan_fase11.md``): recibe cadenas
    discretas (de :class:`~src.categorizer.DeepEmbeddingCategorizer`) o
    *embeddings* directamente, y devuelve distancias vectorizadas o afinidades
    normalizadas entre una consulta y ``K`` candidatos.

    Parameters
    ----------
    compressor_name:
        Nombre de cualquiera de los 17 compresores de
        :data:`src.cbnn.AVAILABLE_COMPRESSORS` (por defecto ``"zlib"``). Se
        acepta además una instancia ya creada o una clase del registro, lo que
        permite inyectar un compresor instrumentado en pruebas.
    metric:
        ``"ncd"`` (por defecto), ``"cdm"`` o ``"clm"``. Ver
        :data:`src.cbnn.AVAILABLE_METRICS`.
    aggregation:
        Cómo se concatenan consulta y candidato antes de comprimir:
        ``"space"`` (por defecto), ``"concat"`` o ``"interleave"``. Ver
        :data:`src.cbnn.VALID_AGGREGATIONS`.
    affinity_mapping:
        Mapeo por defecto de distancia a afinidad (``"linear"``, ``"exp"`` o
        ``"inverse"``). Ver :data:`VALID_AFFINITY_MAPPINGS`.
    tau:
        Pendiente del mapeo exponencial.
    categorizer:
        Discretizador usado por :meth:`encode` y :meth:`score_embeddings`; si se
        omite se crea un :class:`~src.categorizer.DeepEmbeddingCategorizer`
        (``sax``, 16 bins) sin ajustar.

    Attributes
    ----------
    compressor: BaseCompressor
        Instancia del compresor.
    train_compressed_lengths: numpy.ndarray | None
        ``C(y)`` pre-calculadas por :meth:`precompute_train_lengths`.
    train_payloads: list[str] | None
        Cadenas asociadas a ``train_compressed_lengths`` (mismo orden).
    n_compressions, n_cache_hits: int
        Contadores de llamadas reales al compresor y de aciertos de caché.

    Examples
    --------
    >>> scorer = CompressionScorer("zstd", "ncd")
    >>> scorer
    CompressionScorer(compressor='zstd', metric='ncd', aggregation='space')
    >>> _ = scorer.precompute_train_lengths(["ABCD" * 8, "WXYZ" * 8])
    >>> scorer.compute_affinities("ABCD" * 8, ["ABCD" * 8, "WXYZ" * 8]).shape
    (2,)
    """

    def __init__(
        self,
        compressor_name: CompressorLike = "zlib",
        metric: str = "ncd",
        aggregation: str = "space",
        affinity_mapping: str = "linear",
        tau: float = DEFAULT_AFFINITY_TAU,
        categorizer: Optional[DeepEmbeddingCategorizer] = None,
    ) -> None:
        self.compressor_name, self.compressor = self._resolve_compressor(
            compressor_name
        )

        metric_key = str(metric).strip().lower()
        if metric_key not in AVAILABLE_METRICS:
            raise ValueError(
                f"Métrica '{metric}' no soportada. Opciones: {AVAILABLE_METRICS}."
            )
        self.metric: str = metric_key

        aggregation_key = str(aggregation).strip().lower()
        if aggregation_key not in VALID_AGGREGATIONS:
            raise ValueError(
                f"Agregación '{aggregation}' no soportada. "
                f"Opciones: {VALID_AGGREGATIONS}."
            )
        self.aggregation: str = aggregation_key

        mapping_key = str(affinity_mapping).strip().lower()
        if mapping_key not in VALID_AFFINITY_MAPPINGS:
            raise ValueError(
                f"Mapeo de afinidad '{affinity_mapping}' no soportado. "
                f"Opciones: {VALID_AFFINITY_MAPPINGS}."
            )
        self.affinity_mapping: str = mapping_key
        self.tau: float = float(tau)

        self.categorizer: DeepEmbeddingCategorizer = (
            categorizer
            if isinstance(categorizer, DeepEmbeddingCategorizer)
            else DeepEmbeddingCategorizer()
        )

        #: Caché ``cadena -> C(cadena)``: memoiza consultas y candidatos.
        self._length_cache: Dict[str, float] = {}
        self.train_compressed_lengths: Optional[np.ndarray] = None
        self.train_payloads: Optional[List[str]] = None
        self.n_compressions: int = 0
        self.n_cache_hits: int = 0
        self.n_failures: int = 0
        #: Diagnóstico de la última :meth:`calibrate_tau` (Fase 13); ``None`` si
        #: nunca se ha calibrado.
        self.tau_calibration: Optional[Dict[str, Any]] = None

    # -- construcción ----------------------------------------------------- #
    @staticmethod
    def _resolve_compressor(value: CompressorLike) -> Tuple[str, BaseCompressor]:
        """Devuelve ``(nombre, instancia)`` desde un nombre, clase u objeto.

        Acepta el nombre de un compresor del registro, su clase, una instancia
        de :class:`~src.cbnn.compressors.base.BaseCompressor` o cualquier objeto
        con ``get_compressed_length`` (útil para inyectar dobles en pruebas).

        Raises
        ------
        ValueError
            Si el nombre no está en :data:`src.cbnn.AVAILABLE_COMPRESSORS`.
        TypeError
            Si el objeto no expone ``get_compressed_length``.
        """
        if isinstance(value, str):
            name = value.strip().lower()
            if name not in AVAILABLE_COMPRESSORS:
                raise ValueError(
                    f"Compresor '{value}' no soportado. "
                    f"Opciones: {list(AVAILABLE_COMPRESSORS)}."
                )
            return name, create_compressor(name)

        if isinstance(value, type):
            for name, cls in COMPRESSOR_REGISTRY.items():
                if value is cls:
                    return name, create_compressor(value)
            return str(value.__name__).lower(), create_compressor(value)

        if not callable(getattr(value, "get_compressed_length", None)):
            raise TypeError(
                "El compresor debe ser un nombre del registro, una clase de "
                "src.cbnn o una instancia con get_compressed_length(); se "
                f"recibió {type(value).__name__}."
            )
        if isinstance(value, BaseCompressor):
            for name, cls in COMPRESSOR_REGISTRY.items():
                if isinstance(value, cls):
                    return name, value
        return type(value).__name__.lower(), value

    def __repr__(self) -> str:
        """``CompressionScorer(compressor=..., metric=..., aggregation=...)``."""
        return (
            f"CompressionScorer(compressor={self.compressor_name!r}, "
            f"metric={self.metric!r}, aggregation={self.aggregation!r})"
        )

    # -- caché de pre-cómputo --------------------------------------------- #
    @property
    def cached_lengths(self) -> int:
        """Número de cadenas distintas con ``C(·)`` memoizada."""
        return len(self._length_cache)

    def clear_cache(self) -> None:
        """Vacía la caché de longitudes y reinicia los contadores.

        No toca :attr:`train_compressed_lengths` salvo para descartarlo si se
        pide con ``clear_cache()``; aquí simplemente se borra todo el estado
        derivado.
        """
        self._length_cache.clear()
        self.train_compressed_lengths = None
        self.train_payloads = None
        self.n_compressions = 0
        self.n_cache_hits = 0
        self.n_failures = 0

    def compressed_length(self, payload: CompressedLike) -> float:
        """``C(payload)`` con memoización por contenido.

        Parameters
        ----------
        payload:
            Cadena (``str``) o bytes de la muestra.

        Returns
        -------
        float
            Longitud comprimida en bytes.

        Raises
        ------
        RuntimeError
            Si el compresor falla con esa cadena (ver
            :meth:`_safe_length` para la variante tolerante).
        """
        text = _as_text(payload)
        cached = self._length_cache.get(text)
        if cached is not None:
            self.n_cache_hits += 1
            return cached
        try:
            length = float(self.compressor.get_compressed_length(text))
        except Exception as exc:  # noqa: BLE001 - extensión C, puede ser cualquiera
            raise RuntimeError(
                f"El compresor {self.compressor_name!r} falló al comprimir una "
                f"cadena de {len(text)} caracteres: {exc}"
            ) from exc
        self.n_compressions += 1
        self._length_cache[text] = length
        return length

    def _safe_length(self, payload: str) -> float:
        """Como :meth:`compressed_length` pero devuelve ``NaN`` si falla.

        Es la variante que usan el cálculo de distancias y los pre-cómputos: un
        compresor que no puede con una cadena deja esa posición en ``NaN`` (que
        acaba en afinidad ``0.0``) en lugar de abortar el *re-ranking*.
        """
        try:
            return self.compressed_length(payload)
        except RuntimeError as exc:
            self.n_failures += 1
            if self.n_failures == 1:
                LOGGER.warning("Compresión fallida (se degradará a NaN): %s", exc)
            return float("nan")

    def precompute_train_lengths(
        self,
        train_bytes: Sequence[CompressedLike],
    ) -> np.ndarray:
        """Pre-calcula ``C(y)`` de todos los candidatos (caché de pre-cómputo).

        Parameters
        ----------
        train_bytes:
            Cadenas (``str`` o ``bytes``) de la galería de candidatos.

        Returns
        -------
        numpy.ndarray
            Vector ``float64`` con ``C(y)`` en el orden de ``train_bytes``.
            También queda en :attr:`train_compressed_lengths`.

        Examples
        --------
        >>> scorer = CompressionScorer("lz4")
        >>> scorer.precompute_train_lengths(["AAAA", "BBBB"]).shape
        (2,)
        >>> scorer.cached_lengths
        2
        """
        payloads = [_as_text(payload) for payload in train_bytes]
        lengths = np.array(
            [self._safe_length(payload) for payload in payloads], dtype=np.float64
        )
        self.train_payloads = payloads
        self.train_compressed_lengths = lengths
        return lengths


    # -- concatenación consulta/candidato ---------------------------------- #
    def _join(self, query: str, candidate: str) -> str:
        """Concatena ``x`` e ``y`` según :attr:`aggregation`.

        ``"space"`` usa :func:`src.cbnn.concatenate_with_space`, ``"concat"``
        une sin separador e ``"interleave"`` entrelaza carácter a carácter con
        :func:`src.cbnn.aggregate_strings`.
        """
        if self.aggregation == "concat":
            return f"{query}{candidate}"
        if self.aggregation == "interleave":
            return aggregate_strings(query, candidate, by_character=True)
        return concatenate_with_space(query, candidate)

    # -- distancias y afinidades ------------------------------------------ #
    def compute_distances(
        self,
        query: CompressedLike,
        candidate_list: Sequence[CompressedLike],
        candidate_lengths: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Distancias informacionales entre una consulta y ``K`` candidatos.

        Parameters
        ----------
        query:
            Cadena (o bytes) de la consulta ``x``.
        candidate_list:
            Cadenas (o bytes) de los candidatos ``y``.
        candidate_lengths:
            ``C(y)`` ya calculadas (p. ej. :attr:`train_compressed_lengths`).
            Si se omiten se usan las de la caché, re-comprimiendo sólo lo que
            falte.

        Returns
        -------
        numpy.ndarray
            Vector ``float64`` de longitud ``K`` con :attr:`metric` por
            candidato. Los pares degenerados (denominador nulo o compresor que
            falla) salen como ``NaN``; use :meth:`compute_affinities` para una
            versión ya saneada.

        Examples
        --------
        >>> scorer = CompressionScorer("zstd", "ncd")
        >>> scorer.compute_distances("ABCD" * 16, []).shape
        (0,)
        """
        candidates = [_as_text(candidate) for candidate in candidate_list]
        if not candidates:
            return np.empty(0, dtype=np.float64)

        cand_lengths = self._candidate_lengths(candidates, candidate_lengths)
        query_text = _as_text(query)
        query_lengths = np.full(
            len(candidates), self._safe_length(query_text), dtype=np.float64
        )
        combined_lengths = np.array(
            [
                self._safe_length(self._join(query_text, candidate))
                for candidate in candidates
            ],
            dtype=np.float64,
        )
        return distances_from_lengths(
            cand_lengths, query_lengths, combined_lengths, metric=self.metric
        )

    def _candidate_lengths(
        self,
        candidates: Sequence[str],
        candidate_lengths: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Resuelve ``C(y)`` de los candidatos (explícitas o vía caché).

        Raises
        ------
        ValueError
            Si ``candidate_lengths`` no tiene una entrada por candidato.
        """
        if candidate_lengths is None:
            return np.array(
                [self._safe_length(candidate) for candidate in candidates],
                dtype=np.float64,
            )
        lengths = np.asarray(candidate_lengths, dtype=np.float64)
        if lengths.shape != (len(candidates),):
            raise ValueError(
                "candidate_lengths debe tener una longitud por candidato: "
                f"{lengths.shape} != ({len(candidates)},)."
            )
        return lengths

    def compute_affinities(
        self,
        query: CompressedLike,
        candidate_list: Sequence[CompressedLike],
        affinity_mapping: Optional[str] = None,
        candidate_lengths: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Afinidades en ``[0, 1]`` entre una consulta y ``K`` candidatos.

        Aplica :meth:`compute_distances` y luego :func:`to_affinity`, así que un
        par imposible de medir (``NaN``) queda con afinidad ``0.0`` en vez de
        propagar el error.

        Parameters
        ----------
        query:
            Cadena (o bytes) de la consulta.
        candidate_list:
            Cadenas (o bytes) de los candidatos.
        affinity_mapping:
            ``"linear"``/``"exp"``/``"inverse"``; por defecto el del motor.
        candidate_lengths:
            ``C(y)`` pre-calculadas (opcional).

        Returns
        -------
        numpy.ndarray
            Afinidades ``float64`` en ``[0, 1]`` (mayor = más parecido).

        Examples
        --------
        >>> scorer = CompressionScorer("zstd", "ncd")
        >>> scorer.compute_affinities("ABC", []).shape
        (0,)
        """
        distances = self.compute_distances(query, candidate_list, candidate_lengths)
        mapping = (
            self.affinity_mapping if affinity_mapping is None else affinity_mapping
        )
        return to_affinity(distances, mapping=mapping, tau=self.tau)

    def compute_distance_matrix(
        self,
        queries: Sequence[CompressedLike],
        candidates: Sequence[CompressedLike],
        candidate_lengths: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Matriz ``(Q, K)`` de distancias entre ``Q`` consultas y ``K`` candidatos.

        Es el modo que explota la caché: ``C(y)`` se calcula una sola vez (con
        :meth:`precompute_train_lengths`) y se reutiliza en las ``Q`` consultas,
        de modo que el coste queda en ``Q * K`` compresiones de pares (más ``Q``
        de consulta) en vez de ``Q * 2 * K``.

        Raises
        ------
        ValueError
            Si ``queries`` o ``candidates`` están vacíos, o si
            ``candidate_lengths`` no coincide con el número de candidatos.

        Examples
        --------
        >>> scorer = CompressionScorer("zstd", "ncd")
        >>> scorer.compute_distance_matrix([], ["AB"]).shape
        Traceback (most recent call last):
        ...
        ValueError: Se requiere al menos una consulta y un candidato: Q=0, K=1.
        """
        query_list = [_as_text(query) for query in queries]
        candidate_list = [_as_text(candidate) for candidate in candidates]
        if not query_list or not candidate_list:
            raise ValueError(
                "Se requiere al menos una consulta y un candidato: "
                f"Q={len(query_list)}, K={len(candidate_list)}."
            )
        cand_lengths = self._candidate_lengths(candidate_list, candidate_lengths)

        matrix = np.empty((len(query_list), len(candidate_list)), dtype=np.float64)
        for row, query_text in enumerate(query_list):
            matrix[row] = self.compute_distances(
                query_text, candidate_list, cand_lengths
            )
        return matrix

    def compute_affinity_matrix(
        self,
        queries: Sequence[CompressedLike],
        candidates: Sequence[CompressedLike],
        affinity_mapping: Optional[str] = None,
        candidate_lengths: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """:meth:`compute_distance_matrix` mapeada a afinidades en ``[0, 1]``.

        Examples
        --------
        >>> scorer = CompressionScorer("lzma", "ncd", affinity_mapping="exp")
        >>> scorer.compute_affinity_matrix(["AAAA"], ["AAAA", "BBBB"]).shape
        (1, 2)
        """
        mapping = (
            self.affinity_mapping if affinity_mapping is None else affinity_mapping
        )
        distances = self.compute_distance_matrix(
            queries, candidates, candidate_lengths
        )
        return to_affinity(distances, mapping=mapping, tau=self.tau)

    # -- calibración de la afinidad (Fase 13) ------------------------------ #
    def calibrate_tau(
        self,
        sample_payloads: Sequence[CompressedLike],
        percentile: float = 95.0,
        max_samples: int = 30,
        target_affinity: float = 0.05,
        seed: int = 0,
        apply: bool = True,
    ) -> float:
        """Calibra :attr:`tau` con la dispersión real de distancias (Fase 13).

        Estimación de ``cline_docs/plan_fase13.md``: se muestrean
        ``max_samples`` cadenas de la muestra, se miden las distancias de todos
        los pares **distintos** (``i < j``; no se incluyen los pares ``(x, x)``,
        que no valen ``0`` por el separador de la concatenación) y se toma el
        percentil ``percentile`` como distancia de referencia ``d_ref``. La
        pendiente que hace caer la afinidad exponencial a ``target_affinity``
        justo en ``d_ref`` es::

            tau = -ln(target_affinity) / d_ref

        Con los valores por defecto (``percentile=95``,
        ``target_affinity=0.05``) el factor es ``-ln(0.05) = 2.996``: la
        afinidad del par más lejano de la muestra queda en ``0.05`` y el resto
        se reparte por encima. Así se evita el problema detectado en la Fase 12,
        donde ``linear`` comprimía todas las afinidades a ``[0.75, 0.97]`` y el
        factor ``mean_m Affinity`` del PCNN apenas discriminaba.

        Parameters
        ----------
        sample_payloads:
            Cadenas (o bytes) del set de **entrenamiento** (o de una muestra de
            él). Se submuestrean sin reemplazo.
        percentile:
            Percentil de las distancias usado como referencia (``0 < p <= 100``).
        max_samples:
            Tope de cadenas muestreadas (``>= 2``). El coste es
            ``O(max_samples ** 2)`` compresiones la primera vez; después la caché
            las reutiliza.
        target_affinity:
            Afinidad objetivo en ``d_ref`` (``0 < a < 1``).
        seed:
            Semilla del muestreo (mismo ``seed`` + misma muestra -> mismo ``tau``).
        apply:
            Si es ``True`` (por defecto) actualiza :attr:`tau`; si es ``False``
            sólo calcula y deja el motor como estaba (útil para comparar
            pendientes sin alterar el estado).

        Returns
        -------
        float
            ``tau`` calibrado, o el actual si la muestra tiene menos de dos
            cadenas, si todas las distancias son ``NaN`` o si ``d_ref`` es
            degenerado (``<= TAU_REFERENCE_EPSILON``, compresor que no distingue
            las entradas).

        Examples
        --------
        >>> scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        >>> sample = ["ABCDEFGH" * 8, "ABCDEFGH" * 8 + "IJ", "0123456789" * 6]
        >>> tau = scorer.calibrate_tau(sample)
        >>> scorer.tau == tau and tau > 0.0
        True
        >>> otro = CompressionScorer("zstd")
        >>> otro.calibrate_tau([])  # sin pares: tau intacto
        5.0
        """
        percentile_value, target = self._check_calibration_args(
            percentile, target_affinity
        )
        samples_limit = int(max_samples)
        if samples_limit < 2:
            raise ValueError(
                f"max_samples debe ser >= 2; se recibió {max_samples!r}."
            )

        payloads = [_as_text(payload) for payload in sample_payloads]
        previous = float(self.tau)
        if len(payloads) < 2:
            LOGGER.warning(
                "calibrate_tau necesita al menos 2 muestras (se recibieron %d); "
                "tau queda en %.4f.",
                len(payloads),
                previous,
            )
            return previous

        rng = np.random.default_rng(seed)
        take = min(len(payloads), samples_limit)
        indices = np.sort(rng.choice(len(payloads), size=take, replace=False))
        subset = [payloads[int(index)] for index in indices]

        chunks: List[np.ndarray] = [
            self.compute_distances(query, subset[position + 1 :])
            for position, query in enumerate(subset[:-1])
        ]
        return self._finish_calibration(
            chunks,
            percentile_value=percentile_value,
            target=target,
            apply=apply,
            previous=previous,
            samples=len(subset),
            max_samples=samples_limit,
            seed=int(seed),
            source="random",
        )

    def calibrate_tau_from_pairs(
        self,
        pairs: Sequence[Sequence[CompressedLike]],
        percentile: float = 95.0,
        target_affinity: float = 0.05,
        apply: bool = True,
        source: str = "knn",
    ) -> float:
        """Calibra :attr:`tau` con los pares **explícitos** que se le pasan (Fase 14).

        Complementa a :meth:`calibrate_tau`: en lugar de muestrear pares
        aleatorios del *train*, mide las distancias de una lista de pares ya
        elegida por el llamador. Es lo que necesita el modo
        ``--calibrate-tau knn`` de ``scripts/run_reranking.py``, donde los pares
        son ``(consulta, vecino más cercano de su misma clase)``: el régimen
        **local** en el que el protocolo PCNN pide las afinidades, mucho más
        estrecho que el de dos imágenes aleatorias del conjunto. Con el
        percentil sobre pares aleatorios, ``d_ref`` (``0.440`` en la Fase 13)
        quedaba por encima de la distancia típica consulta-vecino y el mapeo
        ``exp`` aplastaba las afinidades del PCNN.

        La pendiente se calcula igual que en :meth:`calibrate_tau`::

            d_ref = percentil(distancias, percentile)
            tau   = -ln(target_affinity) / d_ref

        Parameters
        ----------
        pairs:
            Secuencia de pares ``(x, y)`` de cadenas (o bytes); se mide
            ``distance(x, y)`` en ese orden (``ncd`` no es simétrico, pero la
            diferencia entre ``(x, y)`` e ``(y, x)`` es despreciable).
        percentile:
            Percentil de las distancias usado como referencia (``0 < p <= 100``).
        target_affinity:
            Afinidad objetivo en ``d_ref`` (``0 < a < 1``).
        apply:
            Si es ``True`` (por defecto) actualiza :attr:`tau`; si es ``False``
            sólo calcula (útil para comparar pendientes sin alterar el motor).
        source:
            Etiqueta que se guarda en :attr:`tau_calibration` (``"knn"`` por
            defecto) para auditar de dónde salieron los pares.

        Returns
        -------
        float
            ``tau`` calibrado, o el actual si no hay pares, si todas las
            distancias son ``NaN`` o si ``d_ref`` es degenerado
            (``<= TAU_REFERENCE_EPSILON``: compresor que no distingue entradas).

        Raises
        ------
        ValueError
            Si ``percentile``/``target_affinity`` están fuera de rango o si
            algún elemento de ``pairs`` no tiene exactamente dos cadenas.

        Examples
        --------
        >>> scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        >>> pairs = [("ABCDEFGH" * 8, "ABCDEFGH" * 8 + "IJ"),
        ...          ("0123456789" * 6, "ABCDEFGH" * 8)]
        >>> tau = scorer.calibrate_tau_from_pairs(pairs)
        >>> scorer.tau == tau, scorer.tau_calibration["source"]
        (True, 'knn')
        >>> otro = CompressionScorer("zstd")
        >>> otro.calibrate_tau_from_pairs([])  # sin pares: tau intacto
        5.0
        """
        percentile_value, target = self._check_calibration_args(
            percentile, target_affinity
        )
        previous = float(self.tau)
        normalized: List[Tuple[str, str]] = []
        for pair in pairs:
            items = list(pair)
            if len(items) != 2:
                raise ValueError(
                    "Cada par debe tener exactamente 2 cadenas; se recibió "
                    f"{len(items)} elemento(s) en {pair!r}."
                )
            normalized.append((_as_text(items[0]), _as_text(items[1])))

        if not normalized:
            LOGGER.warning(
                "calibrate_tau_from_pairs necesita al menos 1 par (se "
                "recibieron 0); tau queda en %.4f.",
                previous,
            )
            return previous

        chunks: List[np.ndarray] = [
            self.compute_distances(left, [right]) for left, right in normalized
        ]
        payloads = {text for pair in normalized for text in pair}
        return self._finish_calibration(
            chunks,
            percentile_value=percentile_value,
            target=target,
            apply=apply,
            previous=previous,
            samples=len(payloads),
            source=str(source) or "pairs",
        )

    @staticmethod
    def _check_calibration_args(
        percentile: float, target_affinity: float
    ) -> Tuple[float, float]:
        """Valida los hiperparámetros de calibración y los devuelve como ``float``.

        Raises
        ------
        ValueError
            Si ``percentile`` no está en ``(0, 100]`` o ``target_affinity`` no
            está en ``(0, 1)``.

        Examples
        --------
        >>> CompressionScorer._check_calibration_args(95, 0.05)
        (95.0, 0.05)
        """
        percentile_value = float(percentile)
        if not 0.0 < percentile_value <= 100.0:
            raise ValueError(
                f"percentile debe estar en (0, 100]; se recibió {percentile!r}."
            )
        target = float(target_affinity)
        if not 0.0 < target < 1.0:
            raise ValueError(
                "target_affinity debe estar en (0, 1); se recibió "
                f"{target_affinity!r}."
            )
        return percentile_value, target

    def _finish_calibration(
        self,
        chunks: Sequence[np.ndarray],
        *,
        percentile_value: float,
        target: float,
        apply: bool,
        previous: float,
        samples: int,
        max_samples: Optional[int] = None,
        seed: Optional[int] = None,
        source: str = "random",
    ) -> float:
        """Núcleo común de :meth:`calibrate_tau` y :meth:`calibrate_tau_from_pairs`.

        Reúne las distancias de ``chunks``, toma el percentil pedido como
        ``d_ref`` y convierte ``-ln(target) / d_ref`` en :attr:`tau` (si
        ``apply``). Deja siempre el diagnóstico en :attr:`tau_calibration`,
        incluido el campo ``source`` (``"random"`` o ``"knn"``) que permite
        auditar de dónde salieron los pares medidos.

        Examples
        --------
        >>> scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
        >>> tau = scorer._finish_calibration(
        ...     [np.array([0.25, 0.50])],
        ...     percentile_value=100.0, target=0.05, apply=True,
        ...     previous=5.0, samples=2,
        ... )
        >>> bool(np.isclose(tau, -np.log(0.05) / 0.5))
        True
        """
        flat = [np.asarray(chunk, dtype=np.float64) for chunk in chunks]
        flat = [chunk for chunk in flat if chunk.size]
        pairs = int(sum(chunk.size for chunk in flat))
        distances = (
            np.concatenate(flat) if flat else np.empty(0, dtype=np.float64)
        )
        finite = distances[np.isfinite(distances)]
        if finite.size == 0:
            LOGGER.warning(
                "calibrate_tau(%s): las %d distancias de la muestra son todas "
                "NaN; tau queda en %.4f.",
                source,
                pairs,
                previous,
            )
            self.tau_calibration = {
                "applied": False,
                "tau": previous,
                "previous_tau": previous,
                "percentile": percentile_value,
                "target_affinity": target,
                "distance_reference": None,
                "distance_min": None,
                "distance_mean": None,
                "distance_max": None,
                "distances": 0,
                "pairs": pairs,
                "samples": int(samples),
                "source": source,
            }
            return previous

        reference = float(np.percentile(finite, percentile_value))
        tau = previous
        if reference > TAU_REFERENCE_EPSILON:
            tau = float(-np.log(target) / reference)
            if apply:
                self.tau = tau
        else:
            LOGGER.warning(
                "calibrate_tau(%s): la distancia p%.0f de la muestra es %.3e "
                "(<= %.3e), el compresor no distingue las entradas; tau queda "
                "en %.4f.",
                source,
                percentile_value,
                reference,
                TAU_REFERENCE_EPSILON,
                previous,
            )

        record: Dict[str, Any] = {
            "applied": bool(apply),
            "tau": tau,
            "previous_tau": previous,
            "percentile": percentile_value,
            "target_affinity": target,
            "distance_reference": reference,
            "distance_min": float(finite.min()),
            "distance_mean": float(finite.mean()),
            "distance_max": float(finite.max()),
            "distances": int(finite.size),
            "pairs": pairs,
            "samples": int(samples),
            "source": source,
        }
        if max_samples is not None:
            record["max_samples"] = int(max_samples)
        if seed is not None:
            record["seed"] = int(seed)
        self.tau_calibration = record
        LOGGER.info(
            "calibrate_tau(%s/%s, %s): d_ref(p%.0f)=%.4f -> tau=%.3f "
            "(antes %.3f, %d pares de %d muestras%s).",
            self.compressor_name,
            self.metric,
            source,
            percentile_value,
            reference,
            tau,
            previous,
            finite.size,
            int(samples),
            "" if apply else ", sin aplicar",
        )
        return tau

    # -- integración con el categorizador --------------------------------- #
    def encode(self, features: FeatureLike) -> List[str]:
        """Discretiza *embeddings* a cadenas con :attr:`categorizer`.

        Atajo de
        :meth:`src.categorizer.DeepEmbeddingCategorizer.transform_to_strings`
        que garantiza usar el mismo alfabeto/umbrales para consultas y
        candidatos (el categorizador debe haberse ajustado con ``fit``).

        Examples
        --------
        >>> import numpy as np
        >>> scorer = CompressionScorer("zstd")
        >>> _ = scorer.categorizer.fit(np.random.randn(64, 8))
        >>> len(scorer.encode(np.random.randn(4, 8)))
        4
        """
        return self.categorizer.transform_to_strings(features)

    def precompute_train_lengths_from_features(
        self,
        train_features: FeatureLike,
    ) -> np.ndarray:
        """``encode`` + :meth:`precompute_train_lengths` en una sola llamada."""
        return self.precompute_train_lengths(self.encode(train_features))

    def score_embeddings(
        self,
        query_features: FeatureLike,
        candidate_features: FeatureLike,
        affinity_mapping: Optional[str] = None,
    ) -> np.ndarray:
        """Afinidades directamente entre *embeddings* (consulta única).

        Parameters
        ----------
        query_features:
            Un único vector ``(D,)`` o ``(1, D)``.
        candidate_features:
            Matriz ``(K, D)`` (o ``(K, T, D)``) con los candidatos.
        affinity_mapping:
            Mapeo de afinidad (por defecto el del motor).

        Raises
        ------
        ValueError
            Si ``query_features`` contiene más de una muestra.

        Examples
        --------
        >>> import numpy as np
        >>> scorer = CompressionScorer("zstd")
        >>> _ = scorer.categorizer.fit(np.random.randn(64, 8))
        >>> scorer.score_embeddings(np.zeros(8), np.random.randn(3, 8)).shape
        (3,)
        """
        queries = self.encode(query_features)
        if len(queries) != 1:
            raise ValueError(
                "score_embeddings espera una sola consulta; se recibió un lote de "
                f"{len(queries)} muestras. Use compute_affinity_matrix para lotes."
            )
        candidates = self.encode(candidate_features)
        return self.compute_affinities(queries[0], candidates, affinity_mapping)

    # -- registro de ejecución (JSON) ------------------------------------- #
    def cache_stats(self) -> Dict[str, Any]:
        """Resumen de la caché: compresiones reales, aciertos y fallos.

        Examples
        --------
        >>> scorer = CompressionScorer("lz4")
        >>> _ = scorer.compute_distances("AAAA", ["AAAA", "AAAA"])
        >>> stats = scorer.cache_stats()
        >>> sorted(stats)  # doctest: +NORMALIZE_WHITESPACE
        ['cached_payloads', 'compressions', 'failures', 'hit_rate', 'hits',
         'lookups']
        """
        lookups = self.n_compressions + self.n_cache_hits
        return {
            "compressions": self.n_compressions,
            "hits": self.n_cache_hits,
            "lookups": lookups,
            "hit_rate": (self.n_cache_hits / lookups) if lookups else 0.0,
            "cached_payloads": len(self._length_cache),
            "failures": self.n_failures,
        }

    def to_dict(self, include_train_lengths: bool = True) -> Dict[str, Any]:
        """Registro serializable de la configuración, caché y pre-cómputos.

        Parameters
        ----------
        include_train_lengths:
            Si es ``True`` (por defecto) se incluye el resumen estadístico de
            ``C(y)`` (no el vector completo, para no inflar el JSON).

        Examples
        --------
        >>> scorer = CompressionScorer("zstd", "cdm", aggregation="concat")
        >>> record = scorer.to_dict()
        >>> record["compressor"], record["metric"], record["aggregation"]
        ('zstd', 'cdm', 'concat')
        """
        record: Dict[str, Any] = {
            "module": MODULE_NAME,
            "compressor": self.compressor_name,
            "compressor_class": type(self.compressor).__name__,
            "metric": self.metric,
            "aggregation": self.aggregation,
            "affinity_mapping": self.affinity_mapping,
            "tau": self.tau,
            "tau_calibration": self.tau_calibration,
            "cache": self.cache_stats(),
            "categorizer": self.categorizer.to_dict()
            if self.categorizer.fitted
            else None,
        }
        if include_train_lengths and self.train_compressed_lengths is not None:
            lengths = self.train_compressed_lengths
            finite = lengths[np.isfinite(lengths)]
            record["train_lengths"] = {
                "count": int(lengths.size),
                "finite": int(finite.size),
                "min": float(finite.min()) if finite.size else None,
                "max": float(finite.max()) if finite.size else None,
                "mean": float(finite.mean()) if finite.size else None,
            }
        return record

    def save_json(
        self,
        path: Union[str, Path],
        include_train_lengths: bool = True,
    ) -> Path:
        """Escribe :meth:`to_dict` en ``path`` (UTF-8, indentado) y lo devuelve.

        Examples
        --------
        >>> import tempfile, pathlib
        >>> scorer = CompressionScorer("zstd")
        >>> out = pathlib.Path(tempfile.mkdtemp()) / "scorer.json"
        >>> scorer.save_json(out) == out
        True
        """
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                self.to_dict(include_train_lengths=include_train_lengths),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return target


# --------------------------------------------------------------------------- #
# 3. Smoke-test de validación (plan_fase11.md)
# --------------------------------------------------------------------------- #
def _synthetic_features(
    n_per_cluster: int = 8,
    dimension: int = 64,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dos conglomerados gaussianos separados (``-2`` y ``+2`` por dimensión).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Matrices ``(K, D)`` de cada conglomerado (misma etiqueta implícita).
    """
    rng = np.random.default_rng(seed)
    left = -2.0 + 0.4 * rng.standard_normal((n_per_cluster, dimension))
    right = 2.0 + 0.4 * rng.standard_normal((n_per_cluster, dimension))
    return left.astype(np.float32), right.astype(np.float32)


def smoke_test_scorer(
    compressors: Optional[Sequence[str]] = None,
    metrics: Sequence[str] = AVAILABLE_METRICS,
    n_per_cluster: int = 8,
    dimension: int = 64,
) -> Dict[str, Any]:
    """Valida :class:`CompressionScorer` de extremo a extremo.

    Comprueba:

    1. **Construcción y validación**: ``repr``, rechazo de compresor/métrica/
       agregación/mapeo inválidos, ``TypeError`` con objetos sin
       ``get_compressed_length`` y ``ValueError`` si ``candidate_lengths`` no
       coincide con ``K`` o si la matriz de distancias recibe un lote vacío.
    2. **Caso zstd + ncd** (el pedido en ``plan_fase11.md``): dos conglomerados
       sintéticos discretizados con ``sax``; la distancia intra-conglomerado debe
       ser menor que la inter y la afinidad mayor, con valores en ``[0, 1]``.
    3. **Equivalencia numérica** con
       :func:`src.cbnn.compute_compression_distances` (que usa
       :class:`src.cbnn.metrics.Distance` con ``np.vectorize``) para las tres
       métricas y las tres agregaciones.
    4. **Caché de pre-cómputo**: una segunda pasada sobre la misma galería no
       añade compresiones y devuelve exactamente la misma matriz.
    5. **Los 17 compresores × 3 métricas**: distancias finitas (o ``NaN``
       contabilizado) y afinidades dentro de rango; se informa cuántos
       compresores separan los dos conglomerados.
    6. **Tolerancia a fallos**: un compresor que siempre devuelve ``0`` y otro
       que lanza excepciones no interrumpen el cálculo (afinidad ``0.0``).
    7. **Registro JSON**: :meth:`CompressionScorer.to_dict` /
       :meth:`CompressionScorer.save_json` escriben un JSON releíble.
    8. **Calibración de ``tau``** (Fase 13): :meth:`CompressionScorer.
       calibrate_tau` estima la pendiente a partir de la dispersión de
       distancias, cumple ``exp(-tau * d_ref) == target_affinity``, es
       determinista con la misma semilla, respeta ``apply=False`` y valida sus
       argumentos.

    Parameters
    ----------
    compressors:
        Subconjunto de compresores a recorrer (``None`` = los 17).
    metrics:
        Métricas a barrer (por defecto ``ncd``/``cdm``/``clm``).
    n_per_cluster:
        Muestras sintéticas por conglomerado.
    dimension:
        Dimensión del *embedding* sintético (= longitud de la cadena).

    Returns
    -------
    dict
        Resumen con ``separating`` (compresores que separan los conglomerados),
        ``degenerate`` (combinaciones con ``NaN``), ``lengths_reference`` y
        ``tau_calibration`` (diagnóstico de la calibración de la Fase 13).

    Raises
    ------
    AssertionError
        Si algún chequeo falla.
    """
    import tempfile  # noqa: PLC0415 - sólo para el chequeo de JSON

    from .cbnn import compute_compression_distances  # noqa: PLC0415

    selected = (
        list(AVAILABLE_COMPRESSORS)
        if compressors is None
        else [str(name).strip().lower() for name in compressors]
    )
    metric_list = [str(metric).strip().lower() for metric in metrics]
    left, right = _synthetic_features(n_per_cluster, dimension)
    categorizer = DeepEmbeddingCategorizer(method="sax", n_bins=16)
    categorizer.fit(np.vstack([left, right]))
    left_strings = categorizer.transform_to_strings(left)
    right_strings = categorizer.transform_to_strings(right)
    gallery = left_strings + right_strings
    labels = [1] * len(left_strings) + [0] * len(right_strings)

    print("\n=== 1. Construcción y validación de argumentos ===")
    scorer = CompressionScorer("zstd", "ncd")
    print(f"  {scorer!r}")
    print(f"  caché inicial: {scorer.cache_stats()}")
    assert scorer.compressor_name == "zstd" and scorer.metric == "ncd"
    for bad in (
        {"compressor_name": "no-existe"},
        {"metric": "xyz"},
        {"aggregation": "xyz"},
        {"affinity_mapping": "xyz"},
    ):
        try:
            CompressionScorer(**bad)
        except ValueError as exc:
            print(f"  OK ValueError {bad} -> {str(exc).splitlines()[0][:60]}")
            continue
        raise AssertionError(f"aceptó {bad}")
    try:
        CompressionScorer(123)
    except TypeError:
        print("  OK TypeError compresor sin get_compressed_length")
    else:  # pragma: no cover
        raise AssertionError("aceptó un compresor sin get_compressed_length")
    try:
        scorer.compute_distances("ABC", ["ABC", "DEF"], candidate_lengths=[1.0])
    except ValueError:
        print("  OK ValueError candidate_lengths con longitud incorrecta")
    else:  # pragma: no cover
        raise AssertionError("aceptó candidate_lengths de longitud incorrecta")
    injected = CompressionScorer(create_compressor("zlib"), "ncd")
    assert injected.compressor_name == "zlib", injected.compressor_name
    print(f"  OK inyección de instancia -> {injected!r}")


    print("\n=== 2. Caso requerido: compresor 'zstd' + métrica 'ncd' ===")
    zstd = CompressionScorer("zstd", "ncd")
    zstd.categorizer = categorizer
    query = left_strings[0]
    candidate_list = left_strings + right_strings
    train_lengths = zstd.precompute_train_lengths(candidate_list)
    assert train_lengths.shape == (len(candidate_list),)
    print(
        f"  galería K={len(candidate_list)}  C(y): min={train_lengths.min():.0f} "
        f"max={train_lengths.max():.0f} mean={train_lengths.mean():.1f}"
    )

    distances = zstd.compute_distances(query, candidate_list)
    affinities = zstd.compute_affinities(query, candidate_list)
    assert distances.shape == (len(candidate_list),), distances.shape
    assert affinities.shape == (len(candidate_list),), affinities.shape
    assert np.all(np.isfinite(distances)), distances
    assert np.all((affinities >= 0.0) & (affinities <= 1.0)), affinities

    same = np.array(labels) == labels[0]
    intra, inter = float(distances[same].mean()), float(distances[~same].mean())
    aff_intra = float(affinities[same].mean())
    aff_inter = float(affinities[~same].mean())
    print(f"  zstd/ncd  distancia intra={intra:.4f} < inter={inter:.4f}")
    print(f"  zstd/ncd  afinidad intra={aff_intra:.4f} > inter={aff_inter:.4f}")
    print(f"  orden descendente de afinidad: {np.argsort(-affinities)[:4].tolist()}")
    assert intra < inter, (intra, inter)
    assert aff_intra > aff_inter, (aff_intra, aff_inter)
    assert np.allclose(affinities, np.clip(1.0 - distances, 0.0, 1.0)), "linear"

    print("\n=== 3. Vectorizado vs Distance (equivalencia numérica) ===")
    reference_compressor = create_compressor("zstd")
    for aggregation in VALID_AGGREGATIONS:
        for metric in metric_list:
            engine = CompressionScorer("zstd", metric, aggregation=aggregation)
            engine.categorizer = categorizer
            fast = engine.compute_distances(query, candidate_list)
            slow = compute_compression_distances(
                query,
                candidate_list,
                reference_compressor,
                metric=metric,
                aggregation=aggregation,
            )
            degenerate = ~np.isfinite(slow)
            if np.any(~degenerate):
                assert np.allclose(
                    fast[~degenerate].reshape(-1),
                    slow[~degenerate].reshape(-1),
                    atol=1e-9,
                ), (metric, aggregation, fast, slow)
            assert np.array_equal(np.isnan(fast), degenerate), (metric, aggregation)
            print(
                f"  {metric}/{aggregation:<10} K={fast.size} "
                f"iguales={int(np.count_nonzero(~degenerate))} "
                f"nan={int(np.count_nonzero(degenerate))}"
            )

    print("\n=== 4. Caché de pre-cómputo ===")
    cached = CompressionScorer("zstd", "ncd")
    cached.categorizer = categorizer
    _ = cached.precompute_train_lengths(candidate_list)
    cache_after_precompute = cached.cache_stats()
    first = cached.compute_distance_matrix(left_strings, candidate_list)
    after_first = cached.cache_stats()["compressions"]
    second = cached.compute_distance_matrix(left_strings, candidate_list)
    messages = cached.cache_stats()
    print(f"  pre-cómputo (K={len(candidate_list)}): {cache_after_precompute}")
    print(
        f"  matriz {first.shape}: primera pasada compresiones={after_first}; "
        f"segunda pasada compresiones={messages['compressions']}"
    )
    print(f"  caché final: {messages}")
    assert first.shape == (len(left_strings), len(candidate_list)), first.shape
    assert np.array_equal(first, second, equal_nan=True)
    assert messages["compressions"] == after_first, (messages, after_first)
    assert messages["hit_rate"] > 0.5, messages
    assert messages["cached_payloads"] >= len(set(gallery)), messages
    full = CompressionScorer("zstd", "ncd", aggregation="concat")
    full.categorizer = categorizer
    no_cache = full.compute_distance_matrix(left_strings[:2], candidate_list[:4])
    assert no_cache.shape == (2, 4), no_cache.shape
    print(f"  sin pre-cómputo (concat): matriz {no_cache.shape} calculada")

    print("\n=== 5. Barrido de compresores x métricas ===")
    print(
        f"  {'compresor':<12} {'métrica':<4} {'intra':>7} {'inter':>7} "
        f"{'sep':>4} {'nan':>4}"
    )
    print(f"  {'-' * 12} {'-' * 4} {'-' * 7} {'-' * 7} {'-' * 4} {'-' * 4}")
    separating: List[str] = []
    degenerate_combos: List[str] = []
    lengths_reference: Dict[str, float] = {}
    for name in selected:
        separates_any = False
        for metric in metric_list:
            engine = CompressionScorer(name, metric)
            engine.categorizer = categorizer
            dists = engine.compute_distances(query, candidate_list)
            affs = engine.compute_affinities(query, candidate_list)
            assert affs.shape == dists.shape == (len(candidate_list),)
            assert np.all((affs >= 0.0) & (affs <= 1.0)), (name, metric, affs)
            finite = np.isfinite(dists)
            n_nan = int(np.count_nonzero(~finite))
            if n_nan:
                degenerate_combos.append(f"{name}/{metric}")
            if n_nan == dists.size:
                print(
                    f"  {name:<12} {metric:<4} {'-':>7} {'-':>7} "
                    f"{'no':>4} {n_nan:>4}"
                )
                continue
            row_intra = float(np.nanmean(dists[same]))
            row_inter = float(np.nanmean(dists[~same]))
            separates = row_intra < row_inter
            separates_any = separates_any or separates
            print(
                f"  {name:<12} {metric:<4} {row_intra:>7.4f} {row_inter:>7.4f} "
                f"{('sí' if separates else 'no'):>4} {n_nan:>4}"
            )
            if metric == metric_list[0]:
                lengths_reference[name] = engine.compressed_length(query)
        if separates_any:
            separating.append(name)

    print(f"\n  Separan los conglomerados: {len(separating)}/{len(selected)}")
    print(f"  -> {separating}")
    if degenerate_combos:
        print(
            f"  Nota: {len(degenerate_combos)} combinaciones con NaN "
            f"(denominador nulo): {degenerate_combos[:6]}"
        )
    assert separating, "ningún compresor separó los conglomerados"

    print("\n=== 6. Tolerancia a fallos ===")

    class _ZeroLengthCompressor:
        """Compresor degenerado: ``C(·) == 0`` siempre (denominador nulo)."""

        def get_compressed_length(self, payload: str) -> int:
            return 0

    class _FailingCompressor:
        """Compresor que siempre lanza (extensión C rota)."""

        def get_compressed_length(self, payload: str) -> int:
            raise RuntimeError("fallo simulado de la extensión C")

    zero = CompressionScorer(_ZeroLengthCompressor(), "ncd")
    zero_distances = zero.compute_distances("ABCD" * 8, ["ABCD" * 8, "WXYZ" * 8])
    zero_affinities = zero.compute_affinities("ABCD" * 8, ["WXYZ" * 8])
    assert np.all(np.isnan(zero_distances)), zero_distances
    assert np.array_equal(zero_affinities, np.zeros(1)), zero_affinities
    print(f"  C(·)=0      -> distancias {zero_distances.tolist()} afinidad 0.0")

    failing = CompressionScorer(_FailingCompressor(), "ncd")
    bad_distances = failing.compute_distances("ABCD" * 8, ["ABCD" * 8])
    bad_affinities = failing.compute_affinities("ABCD" * 8, ["ABCD" * 8])
    assert np.all(np.isnan(bad_distances)), bad_distances
    assert np.array_equal(bad_affinities, np.zeros(1)), bad_affinities
    assert failing.cache_stats()["failures"] > 0, failing.cache_stats()
    print(
        "  excepción   -> distancia NaN y afinidad 0.0 sin abortar "
        f"({failing.cache_stats()['failures']} fallos contabilizados)"
    )

    print("\n=== 7. Registro JSON ===")
    reporter = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    reporter.categorizer = categorizer
    _ = reporter.precompute_train_lengths(candidate_list)
    _ = reporter.compute_affinities(query, candidate_list)
    record = reporter.to_dict()
    assert record["compressor"] == "zstd" and record["metric"] == "ncd"
    assert record["train_lengths"]["count"] == len(candidate_list)
    out = Path(tempfile.mkdtemp()) / "compression_scorer.json"
    assert reporter.save_json(out) == out
    reloaded = json.loads(out.read_text(encoding="utf-8"))
    assert reloaded["cache"]["compressions"] == record["cache"]["compressions"]
    assert reloaded["categorizer"]["method"] == "sax"
    print(f"  JSON escrito y releído: {out.name} ({out.stat().st_size} bytes)")
    print(f"  claves: {sorted(reloaded)}")

    print("\n=== 8. Calibración dinámica de tau (Fase 13) ===")
    calibrator = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    calibrator.categorizer = categorizer
    _ = calibrator.precompute_train_lengths(candidate_list)
    calibrated = calibrator.calibrate_tau(candidate_list)
    record_cal = calibrator.tau_calibration
    assert record_cal is not None and record_cal["applied"] is True, record_cal
    sampled = min(len(candidate_list), record_cal["max_samples"])
    assert record_cal["samples"] == sampled, record_cal
    assert record_cal["pairs"] == sampled * (sampled - 1) // 2, record_cal
    assert np.isfinite(calibrated) and calibrated > 0.0, calibrated
    assert calibrator.tau == calibrated, (calibrator.tau, calibrated)
    expected = -np.log(record_cal["target_affinity"]) / record_cal[
        "distance_reference"
    ]
    assert np.isclose(calibrated, expected), (calibrated, expected)
    spread = calibrator.compute_affinities(query, candidate_list)
    linear_spread = calibrator.compute_affinities(
        query, candidate_list, affinity_mapping="linear"
    )
    print(
        f"  {sampled} muestras, {record_cal['pairs']} pares: "
        f"d(p{record_cal['percentile']:.0f})={record_cal['distance_reference']:.4f} "
        f"[{record_cal['distance_min']:.4f}, {record_cal['distance_max']:.4f}]"
    )
    print(
        f"  tau {record_cal['previous_tau']:.3f} -> {calibrated:.3f} | afinidad "
        f"exp [{spread.min():.3f}, {spread.max():.3f}] vs linear "
        f"[{linear_spread.min():.3f}, {linear_spread.max():.3f}]"
    )
    at_reference = float(
        to_affinity(
            np.array([record_cal["distance_reference"]]),
            mapping="exp",
            tau=calibrated,
        )[0]
    )
    assert np.isclose(at_reference, record_cal["target_affinity"]), at_reference
    print(
        f"  invariante OK: exp(-tau*d_ref)={at_reference:.4f} == "
        f"target_affinity={record_cal['target_affinity']:.2f}"
    )

    replay = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    replay.categorizer = categorizer
    _ = replay.precompute_train_lengths(candidate_list)
    assert replay.calibrate_tau(candidate_list) == calibrated, "no determinista"
    dry = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    dry.categorizer = categorizer
    _ = dry.precompute_train_lengths(candidate_list)
    dry_tau = dry.calibrate_tau(candidate_list, apply=False)
    assert dry.tau == DEFAULT_AFFINITY_TAU, dry.tau
    assert np.isclose(dry_tau, calibrated), (dry_tau, calibrated)
    assert dry.tau_calibration["applied"] is False
    print(
        "  determinismo OK (misma semilla -> mismo tau) | apply=False deja "
        f"tau={dry.tau:.3f} y reporta {dry_tau:.3f}"
    )

    short = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    short.categorizer = categorizer
    assert short.calibrate_tau(["ABCD"]) == DEFAULT_AFFINITY_TAU, "sin pares"
    for bad_call in (
        {"percentile": 0.0},
        {"percentile": 101.0},
        {"target_affinity": 0.0},
        {"target_affinity": 1.0},
        {"max_samples": 1},
    ):
        try:
            short.calibrate_tau(candidate_list, **bad_call)
        except ValueError:
            continue
        raise AssertionError(f"calibrate_tau aceptó {bad_call}")
    print("  OK guardas: muestra < 2, percentile/target_affinity/max_samples")

    print("\n=== 9. Calibración sobre pares explícitos (Fase 14) ===")
    pairs = [
        (query, candidate)
        for query in left_strings[:4]
        for candidate in candidate_list[:4]
    ]
    pair_scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    pair_scorer.categorizer = categorizer
    pair_tau = pair_scorer.calibrate_tau_from_pairs(pairs)
    pair_record = pair_scorer.tau_calibration
    assert pair_record is not None and pair_record["source"] == "knn", pair_record
    assert pair_record["pairs"] == len(pairs), (pair_record["pairs"], len(pairs))
    assert pair_record["distances"] == len(pairs), pair_record["distances"]
    assert np.isfinite(pair_tau) and pair_tau > 0.0, pair_tau
    assert np.isclose(
        pair_tau, -np.log(pair_record["target_affinity"])
        / pair_record["distance_reference"]
    ), pair_tau
    assert "max_samples" not in pair_record and "seed" not in pair_record
    print(
        f"  {len(pairs)} pares locales: d_ref(p{pair_record['percentile']:.0f})="
        f"{pair_record['distance_reference']:.4f} "
        f"[{pair_record['distance_min']:.4f}, "
        f"{pair_record['distance_max']:.4f}] -> tau={pair_tau:.3f}"
    )

    pair_dry = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    pair_dry.categorizer = categorizer
    assert np.isclose(
        pair_dry.calibrate_tau_from_pairs(pairs, apply=False), pair_tau
    ), "apply=False alteró el resultado"
    assert pair_dry.tau == DEFAULT_AFFINITY_TAU, pair_dry.tau
    assert pair_dry.tau_calibration["applied"] is False
    for bad_pairs in ([], [("solo-una",)]):
        try:
            pair_dry.calibrate_tau_from_pairs(bad_pairs)
        except ValueError:
            continue
        assert not bad_pairs, (
            f"calibrate_tau_from_pairs aceptó un par mal formado: {bad_pairs}"
        )
    empty_scorer = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    assert empty_scorer.calibrate_tau_from_pairs([]) == DEFAULT_AFFINITY_TAU
    print(
        "  OK sin pares -> tau intacto | par mal formado -> ValueError | "
        f"apply=False deja tau={pair_dry.tau:.3f} y reporta {pair_tau:.3f}"
    )
    refined = CompressionScorer("zstd", "ncd", affinity_mapping="exp")
    refined.categorizer = categorizer
    random_tau = refined.calibrate_tau(candidate_list)
    random_record = dict(refined.tau_calibration or {})
    local_tau = refined.calibrate_tau_from_pairs(pairs)
    local_record = dict(refined.tau_calibration or {})
    print(
        f"  pares aleatorios (d_ref={random_record['distance_reference']:.4f}) "
        f"-> tau={random_tau:.3f} | pares locales "
        f"(d_ref={local_record['distance_reference']:.4f}) -> "
        f"tau={local_tau:.3f}"
    )
    assert local_record["source"] == "knn" and random_record["source"] == "random"

    print(
        "\nTodos los chequeos de las Fases 11, 13 y 14 (motor de compresión y "
        "calibración de tau sobre pares aleatorios y locales) pasaron "
        "correctamente."
    )
    return {
        "separating": separating,
        "degenerate": degenerate_combos,
        "lengths_reference": lengths_reference,
        "tau_calibration": record_cal,
    }




def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada del smoke-test: ``python -m src.compression_scorer``."""
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test de la Fase 11: motor de compresión informacional "
            "(NCD/CDM/CLM) con caché de pre-cómputo sobre los 17 compresores."
        )
    )
    parser.add_argument(
        "--compressor",
        default="zstd",
        help=(
            "Compresor del registro usado en el resumen final "
            f"(por defecto 'zstd'). Opciones: {list(AVAILABLE_COMPRESSORS)}"
        ),
    )
    parser.add_argument(
        "--metric",
        default="ncd",
        help=(
            "Métrica del resumen final (por defecto 'ncd'). "
            f"Opciones: {list(AVAILABLE_METRICS)}"
        ),
    )
    parser.add_argument(
        "--aggregation",
        default="space",
        help=(
            "Concatenación consulta/candidato del resumen final "
            f"(por defecto 'space'). Opciones: {list(VALID_AGGREGATIONS)}"
        ),
    )
    parser.add_argument(
        "--affinity",
        default="linear",
        help=(
            "Mapeo distancia->afinidad del resumen final "
            f"(por defecto 'linear'). Opciones: {list(VALID_AFFINITY_MAPPINGS)}"
        ),
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help=(
            "Subconjunto de compresores a barrer (por defecto los 17): "
            f"{list(AVAILABLE_COMPRESSORS)}"
        ),
    )
    parser.add_argument(
        "--dim", type=int, default=64, help="Dimensión del embedding sintético."
    )
    parser.add_argument(
        "--samples", type=int, default=8, help="Muestras por conglomerado."
    )
    parser.add_argument(
        "--json",
        default=None,
        help="Ruta donde guardar el registro JSON del motor configurado.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    smoke_test_scorer(
        compressors=args.only, n_per_cluster=args.samples, dimension=args.dim
    )

    scorer = CompressionScorer(
        args.compressor,
        args.metric,
        aggregation=args.aggregation,
        affinity_mapping=args.affinity,
    )
    left, right = _synthetic_features(args.samples, args.dim)
    scorer.categorizer.fit(np.vstack([left, right]))
    gallery = scorer.encode(np.vstack([left, right]))
    _ = scorer.precompute_train_lengths(gallery)
    affinities = scorer.compute_affinities(gallery[0], gallery)
    print(
        f"\nMotor configurado: {scorer!r} -> {len(affinities)} afinidades, "
        f"máx={affinities.max():.4f} (índice {int(affinities.argmax())})"
    )
    print(f"Caché final: {scorer.cache_stats()}")
    if args.json:
        print(f"Registro JSON: {scorer.save_json(args.json)}")
    return 0


__all__ = [
    "CompressedLike",
    "CompressionScorer",
    "CompressorLike",
    "DEFAULT_AFFINITY_TAU",
    "MAX_DISTANCE",
    "VALID_AFFINITY_MAPPINGS",
    "distances_from_lengths",
    "smoke_test_scorer",
    "to_affinity",
]


if __name__ == "__main__":
    raise SystemExit(main())

