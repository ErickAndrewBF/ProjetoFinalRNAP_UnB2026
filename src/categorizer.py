"""Discretización de embeddings para distancias informacionales — Fase 10.

Convierte activaciones continuas (embeddings globales ``(B, D)``, tokens
espaciales ``(B, T, D)`` de ViT/Jumbo o un único vector ``(D,)``) en cadenas
discretas con **un símbolo ASCII por valor**, aptas para los 17 compresores de
:mod:`src.cbnn` (``ncd``/``cdm``/``clm``).

Métodos soportados (:data:`VALID_METHODS`, ``plan_fase10.md`` sección 2):

``"sax"``
    Bins por **cuantiles empíricos** del conjunto de ajuste (SAX sobre los
    propios datos: cada símbolo acumula la misma masa de probabilidad). Es el
    método por defecto y el que mejor preserva la forma de las distribuciones
    neuronales, que suelen ser aproximadamente gaussianas.
``"uniform"``
    Bins de **igual ancho** entre el mínimo y el máximo vistos en ``fit``
    (histograma de ancho fijo).
``"ternary"``
    Sólo **3 símbolos** con umbrales ``mean ± std``: ``"0"`` (bajo), ``"1"``
    (medio) y ``"2"`` (alto); máxima abstracción (3 estados por dimensión).

El alfabeto por defecto es ASCII imprimible (``A``-``Z``, ``a``-``z``,
``0``-``9`` y puntuación, 94 símbolos) para que las cadenas sean texto válido
UTF-8 y se puedan re-comprimir sin sorpresas de codificación. Con ``ternary``
el alfabeto por defecto es ``"012"``.

Examples
--------
>>> import torch
>>> from src.categorizer import DeepEmbeddingCategorizer
>>> features = torch.randn(32, 64)
>>> cat = DeepEmbeddingCategorizer(method="sax", n_bins=8).fit(features)
>>> strings = cat.transform_to_strings(torch.randn(4, 64))
>>> len(strings), len(strings[0])
(4, 64)

Notas
-----
* El **ajuste se hace una sola vez** (``fit`` sobre ``train``) y se reutiliza
  para ``val``/``test``; use :meth:`DeepEmbeddingCategorizer.to_dict` y
  :meth:`DeepEmbeddingCategorizer.from_dict` para versionar los umbrales junto a
  los resultados.
* Las cadenas resultantes son la entrada natural de
  :func:`src.cbnn.compute_compression_distances`.
"""

from __future__ import annotations

import argparse
import logging
import string
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)

#: Nombre canónico de los métodos de discretización.
CategorizerType = Literal["sax", "uniform", "ternary"]
VALID_METHODS: Tuple[str, str, str] = ("sax", "uniform", "ternary")

#: Alias aceptados -> método canónico.
_METHOD_ALIASES: Dict[str, str] = {
    "sax": "sax",
    "quantile": "sax",
    "quantiles": "sax",
    "empirical": "sax",
    "paa": "sax",
    "uniform": "uniform",
    "equiwidth": "uniform",
    "equal_width": "uniform",
    "ternary": "ternary",
    "tern": "ternary",
    "three": "ternary",
}

#: Alfabeto por defecto: ASCII imprimible sin espacio (94 símbolos).
_SYMBOL_POOL: str = (
    string.ascii_uppercase + string.ascii_lowercase + string.digits
    + string.punctuation
)

#: Máximo de bins direccionables con un byte ASCII seguro para UTF-8.
MAX_SYMBOLS: int = len(_SYMBOL_POOL)
_EPS: float = 1e-8


# --------------------------------------------------------------------------- #
# 1. Utilidades de validación y conversión
# --------------------------------------------------------------------------- #
def _canonical_method(method: str) -> str:
    """Normaliza el nombre del método (``str.strip().lower()`` + alias).

    Raises
    ------
    ValueError
        Si el método no está en :data:`VALID_METHODS`.
    """
    key = str(method).strip().lower()
    if key not in _METHOD_ALIASES:
        raise ValueError(
            f"Método de categorización desconocido: {method!r}. "
            f"Use {list(VALID_METHODS)}."
        )
    return _METHOD_ALIASES[key]


def _to_numpy(features: FeatureLike) -> np.ndarray:
    """Convierte la entrada (tensor de PyTorch, array o secuencia) a ``float64``.

    Se desconecta del grafo (``detach``) y se mueve a CPU: la discretización es
    un paso de *post-proceso* sobre activaciones, nunca parte del *forward*.
    """
    if isinstance(features, torch.Tensor):
        array = features.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        array = np.asarray(features, dtype=np.float64)
    if array.size == 0:
        raise ValueError("La entrada del categorizador está vacía.")
    if not np.all(np.isfinite(array)):
        bad = int(array.size - np.count_nonzero(np.isfinite(array)))
        raise ValueError(
            f"La entrada contiene {bad} valores no finitos (NaN/inf); "
            "saneá los embeddings antes de categorizarlos."
        )
    return array


def _as_batch(features: FeatureLike) -> np.ndarray:
    """Devuelve un lote ``(B, D)``: un vector 1-D cuenta como lote de tamaño 1.

    Las entradas ``(B, T, D)`` (tokens espaciales) se aplanan a ``(B, T * D)``.
    """
    array = _to_numpy(features)
    if array.ndim <= 1:
        return array.reshape(1, -1)
    return array.reshape(array.shape[0], -1)


def _default_alphabet(method: str, n_symbols: int) -> str:
    """Alfabeto por defecto: ``"012"`` para *ternary*, ASCII imprimible si no."""
    if method == "ternary":
        return "012"[:n_symbols]
    return _SYMBOL_POOL[:n_symbols]


def _resolve_alphabet(method: str, n_bins: int, alphabet: Optional[str]) -> str:
    """Valida (o construye) el alfabeto de ``n_bins`` símbolos.

    Raises
    ------
    ValueError
        Si faltan símbolos, hay repetidos o alguno no es ASCII.

    Examples
    --------
    >>> _resolve_alphabet("uniform", 3, "abc")
    'abc'
    >>> _default_alphabet("ternary", 3)
    '012'
    """
    needed = 3 if method == "ternary" else n_bins
    if alphabet is None:
        return _default_alphabet(method, needed)

    symbols = str(alphabet)
    if len(symbols) < needed:
        raise ValueError(
            f"El alfabeto necesita {needed} símbolos y se recibieron "
            f"{len(symbols)} ({symbols!r})."
        )
    if len(set(symbols)) != len(symbols):
        raise ValueError(f"El alfabeto tiene símbolos repetidos: {symbols!r}.")
    if any(ord(char) > 127 for char in symbols):
        raise ValueError(f"El alfabeto debe ser ASCII (< 128): {symbols!r}.")
    return symbols[:needed]


#: Entrada admitida por el categorizador.
FeatureLike = Union[np.ndarray, torch.Tensor, Sequence[float]]


# --------------------------------------------------------------------------- #
# 2. Categorizador
# --------------------------------------------------------------------------- #
class DeepEmbeddingCategorizer:
    """Convierte activaciones continuas de ViT/Jumbo en cadenas discretas.

    Un símbolo ASCII por valor: una muestra ``(D,)`` produce una cadena de
    ``D`` caracteres y una muestra de tokens ``(T, D)`` una de ``T * D``.

    Parameters
    ----------
    method:
        ``"sax"`` (cuantiles empíricos), ``"uniform"`` (ancho fijo) o
        ``"ternary"`` (3 símbolos con ``mean ± std``). Ver :data:`VALID_METHODS`
        (se aceptan alias: ``"quantile"``, ``"equal_width"``, ``"tern"``...).
    n_bins:
        Número de símbolos para ``sax``/``uniform`` (``2 <= n_bins <= 94``).
        Con ``ternary`` se fuerza a ``3``.
    normalize:
        Si es ``True``, cada valor se estandariza (z-score) con la ``mean`` y la
        ``std`` del conjunto de ajuste antes de discretizar.
    alphabet:
        Alfabeto de un carácter por bin; ``None`` usa el alfabeto por defecto
        (ASCII imprimible, o ``"012"`` con ``ternary``).

    Attributes
    ----------
    method: str
        Método canónico.
    n_bins: int
        Símbolos efectivos (``3`` con ``ternary``).
    bin_edges: numpy.ndarray | None
        Umbrales ajustados (``n_bins + 1`` en ``sax``/``uniform``; ``2`` en
        ``ternary``). ``None`` hasta llamar a :meth:`fit`.
    mean, std: float | None
        Media y desviación del conjunto de ajuste (``std`` con suelo ``1e-8``).
    alphabet: str | None
        Alfabeto de símbolos usado en :meth:`transform_to_bytes`.

    Examples
    --------
    >>> import numpy as np
    >>> cat = DeepEmbeddingCategorizer("uniform", n_bins=4, alphabet="0123")
    >>> _ = cat.fit(np.linspace(-1.0, 1.0, 101))
    >>> cat.transform_to_bytes(np.array([-0.9, 0.0, 0.9]))
    [b'023']
    >>> cat.n_bins, cat.fitted
    (4, True)
    """

    def __init__(
        self,
        method: CategorizerType = "sax",
        n_bins: int = 16,
        normalize: bool = False,
        alphabet: Optional[str] = None,
    ) -> None:
        self.method: str = _canonical_method(method)
        n_bins = int(n_bins)
        if self.method == "ternary" and n_bins != 3:
            LOGGER.warning(
                "method='ternary' usa exactamente 3 símbolos (mean ± std); "
                "se ignora n_bins=%d.",
                n_bins,
            )
            n_bins = 3
        if self.method != "ternary" and not 2 <= n_bins <= MAX_SYMBOLS:
            raise ValueError(
                f"n_bins debe estar en [2, {MAX_SYMBOLS}] para {self.method!r}; "
                f"se recibió {n_bins}."
            )
        self.n_bins: int = n_bins
        self.normalize: bool = bool(normalize)
        self.alphabet: Optional[str] = (
            None
            if alphabet is None
            else _resolve_alphabet(self.method, self.n_bins, alphabet)
        )
        self.bin_edges: Optional[np.ndarray] = None
        self.mean: Optional[float] = None
        self.std: Optional[float] = None

    # -- estado ---------------------------------------------------------- #
    @property
    def fitted(self) -> bool:
        """``True`` si :meth:`fit` ya se ejecutó."""
        return self.bin_edges is not None

    @property
    def n_symbols(self) -> int:
        """Número de símbolos del alfabeto (``n_bins``)."""
        return self.n_bins

    def _require_fitted(self) -> None:
        """Lanza ``RuntimeError`` si se intenta transformar sin ajustar."""
        if self.bin_edges is None:
            raise RuntimeError(
                "El categorizador debe ajustarse con .fit() antes de transformar."
            )


    # -- ajuste ---------------------------------------------------------- #
    def fit(self, features: FeatureLike) -> "DeepEmbeddingCategorizer":
        """Ajusta ``mean``/``std`` y los umbrales de los bins.

        Parameters
        ----------
        features:
            Activaciones del conjunto de ajuste (normalmente el *train split*):
            ``(N, D)``, ``(N, T, D)`` o ``(D,)``. Se usa la distribución global
            de todos los valores aplanados.

        Returns
        -------
        DeepEmbeddingCategorizer
            ``self`` (permite encadenar ``DeepEmbeddingCategorizer(...).fit(x)``).

        Raises
        ------
        ValueError
            Si la entrada está vacía o contiene ``NaN``/``inf``.
        """
        flat = _to_numpy(features).reshape(-1)
        self.mean = float(flat.mean())
        std = float(flat.std())
        self.std = std if std > _EPS else _EPS

        reference = (flat - self.mean) / self.std if self.normalize else flat
        if self.method == "sax":
            quantiles = np.linspace(0.0, 100.0, self.n_bins + 1)
            edges = np.percentile(reference, quantiles)
        elif self.method == "uniform":
            edges = np.linspace(
                float(reference.min()), float(reference.max()), self.n_bins + 1
            )
        else:  # ternary: [-1, 1] si se normaliza | [mean - std, mean + std] si no
            if self.normalize:
                edges = np.array([-1.0, 1.0], dtype=np.float64)
            else:
                edges = np.array(
                    [self.mean - self.std, self.mean + self.std], dtype=np.float64
                )

        self.bin_edges = np.asarray(edges, dtype=np.float64)
        self.alphabet = _resolve_alphabet(self.method, self.n_bins, self.alphabet)

        if self.method != "ternary":
            distinct = int(np.unique(self.bin_edges).size)
            if distinct < self.n_bins + 1:
                LOGGER.warning(
                    "Sólo %d umbrales distintos para %d bins (datos degenerados "
                    "o muy discretos): se usarán menos símbolos de los pedidos.",
                    distinct,
                    self.n_bins,
                )
        return self


    # -- transformación --------------------------------------------------- #
    def _digits(self, batch: np.ndarray) -> np.ndarray:
        """Índices de bin (``0..n_bins-1``) para un lote ``(B, D)``."""
        self._require_fitted()
        assert self.bin_edges is not None  # sólo para el chequeo de tipos
        data = (batch - self.mean) / self.std if self.normalize else batch
        if self.method == "ternary":
            return np.digitize(data, self.bin_edges)
        # ``n_bins - 1`` umbrales interiores -> índices exactos 0..n_bins-1
        return np.digitize(data, self.bin_edges[1:-1])

    def transform_to_bytes(self, features: FeatureLike) -> List[bytes]:
        """Discretiza un lote y devuelve una cadena de bytes por muestra.

        Cada valor aplanado se sustituye por **un byte** del alfabeto
        (``len(cadena) == D`` para ``(B, D)``, ``T * D`` para ``(B, T, D)``).

        Parameters
        ----------
        features:
            Activaciones a transformar con los umbrales ajustados en
            :meth:`fit`.

        Returns
        -------
        list[bytes]
            Una cadena por muestra, en el orden del lote.

        Raises
        ------
        RuntimeError
            Si se llama antes de :meth:`fit`.
        """
        batch = _as_batch(features)
        digits = self._digits(batch)
        alphabet = self.alphabet or _default_alphabet(self.method, self.n_bins)
        table = np.frombuffer(alphabet.encode("ascii"), dtype=np.uint8)
        clipped = np.clip(digits, 0, table.size - 1).astype(np.intp)
        return [row.tobytes() for row in table[clipped]]

    def transform_to_strings(self, features: FeatureLike) -> List[str]:
        """Igual que :meth:`transform_to_bytes` pero devuelve ``str``.

        Es el método que se conecta con :mod:`src.cbnn`, cuyos compresores
        reciben texto (y lo codifican a UTF-8 internamente).
        """
        return [chunk.decode("ascii") for chunk in self.transform_to_bytes(features)]

    def transform(self, features: FeatureLike) -> List[bytes]:
        """Alias corto de :meth:`transform_to_bytes` (estilo *scikit-learn*)."""
        return self.transform_to_bytes(features)

    def fit_transform(self, features: FeatureLike) -> List[bytes]:
        """``fit(features)`` seguido de ``transform_to_bytes(features)``."""
        return self.fit(features).transform_to_bytes(features)


    # -- serialización ---------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        """Serializa el estado (para reutilizar los bins en ``val``/``test``).

        Returns
        -------
        dict
            ``method``, ``n_bins``, ``normalize``, ``alphabet``, ``mean``,
            ``std`` y ``bin_edges`` (lista, o ``None`` si no se ajustó).
        """
        return {
            "method": self.method,
            "n_bins": self.n_bins,
            "normalize": self.normalize,
            "alphabet": self.alphabet,
            "mean": self.mean,
            "std": self.std,
            "bin_edges": None if self.bin_edges is None else self.bin_edges.tolist(),
        }

    @classmethod
    def from_dict(cls, state: Dict[str, Any]) -> "DeepEmbeddingCategorizer":
        """Reconstruye un categorizador desde :meth:`to_dict` (sin re-ajustar)."""
        categorizer = cls(
            method=state["method"],
            n_bins=int(state.get("n_bins", 16)),
            normalize=bool(state.get("normalize", False)),
            alphabet=state.get("alphabet"),
        )
        categorizer.mean = state.get("mean")
        categorizer.std = state.get("std")
        edges = state.get("bin_edges")
        categorizer.bin_edges = (
            None if edges is None else np.asarray(edges, dtype=np.float64)
        )
        return categorizer

    def __repr__(self) -> str:
        state = "ajustado" if self.fitted else "sin ajustar"
        return (
            f"{self.__class__.__name__}(method={self.method!r}, "
            f"n_bins={self.n_bins}, normalize={self.normalize}, {state})"
        )

