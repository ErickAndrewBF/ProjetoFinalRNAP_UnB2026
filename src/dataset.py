"""Carga de datos y muestreo balanceado (Fase 1) del proyecto Tephritidae.

Este módulo implementa la tubería de datos descrita en ``cline_docs/plan_fase1.md``:

1. Lectura de ``data/processed/{train,val,test}`` con
   :class:`torchvision.datasets.ImageFolder`.
2. Transformaciones ``ToTensor()`` + normalización ImageNet, con aumento ligero
   (volteo horizontal, rotación de +-10 grados y ``ColorJitter`` suave) en ``train``.
   Las imágenes ya están a 224x224, por lo que no se redimensiona.
3. Extracción de frecuencias de clase (``af``/``cc``) y de grupo fino
   (clase x sesión, p. ej. ``cc_s2``) a partir de los nombres de archivo
   (``{clase}_s{sesion}_{indice}.jpg``).
4. Pesos por muestra y :class:`torch.utils.data.WeightedRandomSampler` con la lógica
   FG-CCDB del repositorio original
   (``referencias_codigo/FG_CCDB/show_tsne.py``, ``group_weight_specific_v4_good``).

Matemática FG-CCDB
------------------
Sea ``G[s, c]`` el número de muestras de la clase ``c`` capturadas en la sesión ``s``
y ``N_s = sum_c G[s, c]`` el total de muestras de esa sesión. El repositorio original
usa ``eps = 1e-5`` y la máscara ``(G > 0)``::

    prob[s, c] = N_s / (G[s, c] + eps) * (G[s, c] > 0)        # N_m / (group + eps)
    w[s, c]    = prob[s, c] / (G[s, c] + eps) * (G[s, c] > 0)  # weight / (group + eps)

es decir, para toda celda no vacía::

    w[s, c] = N_s / G[s, c] ** 2

El peso de una muestra es ``w[s, c]`` evaluado en su sesión y su clase, de modo que los
grupos finos minoritarios (``cc_s2`` en ``train``) reciben un peso mucho mayor que los
mayoritarios (``af_s2``).

Convenciones
------------
* Las sesiones se mapean a índices 0-based contiguos (``s1 -> 0``, ``s2 -> 1``, ...),
  igual que ``y_place`` en el repositorio original, y
  ``group_id = session_idx * n_classes + class_idx``.
* La escala absoluta de los pesos es irrelevante para ``WeightedRandomSampler``
  (sólo importan las proporciones relativas), por eso no se normalizan.

Generalización multiclase y datasets externos (Fase 9)
-----------------------------------------------------
* :func:`parse_session` es **tolerante a fallos**: si el nombre de archivo no
  contiene el patrón ``_s<numero>_`` se asume la sesión ``1`` por defecto. Así
  los datasets planos (CUB-200, Cars-196, cualquier ``ImageFolder`` sin
  metadatos) funcionan sin tocar el código: ``sessions == [1]``,
  ``n_sessions == 1`` y la matriz ``G`` pasa a tener una sola fila.
* El modo de muestreo ``"mst"`` (alias ``"fgccdb_mst"``) aplica la forma cerrada
  de FG-CCDB sobre los *modos* descubiertos de forma no supervisada por el
  modelo proxy (matriz dura ``M`` de FG-CCDB, sección 3.2). Sin esa matriz de
  modos se usa la identidad (un modo por clase), que equivale a un balanceo por
  clase y funciona igual con o sin nombres de sesión (ver :func:`mst_weights`).

Uso
---
::

    from src.dataset import get_dataloaders

    loaders = get_dataloaders("data/processed", batch_size=32, sampler_mode="fgccdb")
    images, targets = next(iter(loaders["train"]))   # (B, 3, 224, 224) y (B,) int64

Smoke-test de validación::

    env/bin/python -m src.dataset --data-root data/processed --sampler fgccdb
"""

from __future__ import annotations

import argparse
import itertools
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

# --------------------------------------------------------------------------- #
# 1. Constantes
# --------------------------------------------------------------------------- #
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGE_SIZE: int = 224

SPLITS: Tuple[str, str, str] = ("train", "val", "test")

#: Patrón de los nombres de archivo: ``af_s1_001.jpg`` -> sesión 1.
SESSION_PATTERN = re.compile(r"_s(\d+)_")

#: ``eps`` usado por ``group_weight_specific_v4_good`` en el repositorio FG-CCDB.
WEIGHT_EPS: float = 1e-5

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# 2. Transformaciones
# --------------------------------------------------------------------------- #
def build_transforms(train: bool) -> transforms.Compose:
    """Devuelve el pipeline de transformaciones para un split.

    Parameters
    ----------
    train:
        ``True`` para el split de entrenamiento (aumento ligero); ``False`` para
        ``val``/``test`` (deterministas).

    Returns
    -------
    transforms.Compose
        ``train``: ``RandomHorizontalFlip`` + ``RandomRotation(+-10)`` +
        ``ColorJitter`` suave + ``ToTensor`` + ``Normalize``.
        ``val``/``test``: ``ToTensor`` + ``Normalize``.

    Notes
    -----
    Las imágenes de ``data/processed`` ya miden 224x224 (verificado), por lo que no
    se aplica ``Resize``/``RandomResizedCrop``: se mantiene la geometría original del
    ala para no destruir información de la Segmentación previa.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if train:
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02
                ),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose([transforms.ToTensor(), normalize])


# --------------------------------------------------------------------------- #
# 3. Parseo de la sesión a partir del nombre de archivo
# --------------------------------------------------------------------------- #
def parse_session(path: str, default: int = 1) -> int:
    """Extrae el número de sesión (``s{1,2,3}``) del nombre de un archivo.

    Parameters
    ----------
    path:
        Ruta completa o nombre de archivo, p. ej. ``data/processed/train/cc/cc_s2_007.jpg``.
    default:
        Sesión asignada cuando el nombre **no** contiene el patrón
        ``_s<digitos>_`` (``1`` por defecto).

    Returns
    -------
    int
        Número de sesión (1-based, tal como aparece en el nombre) o ``default``
        si el patrón no está presente.

    Notes
    -----
    **Fase 9: parseo tolerante a fallos.** Los datasets estándar o externos
    (CUB-200, Cars-196, cualquier ``ImageFolder`` plano) no codifican la sesión
    en el nombre del archivo. En ese caso se devuelve ``default`` (``1``) para
    todas las muestras, con lo que ``sessions == [1]``, ``n_sessions == 1`` y
    la matriz ``G`` de FG-CCDB degenera en una única fila: los pesos pasan a ser
    agnósticos a la sesión sin romper la tubería de la Fase 1.

    Examples
    --------
    >>> parse_session("data/processed/train/af/af_s1_163.jpg")
    1
    >>> parse_session("cc_s3_052.jpg")
    3
    >>> parse_session("CUB_200_2011/images/001.Black_footed_Albatross/x.jpg")
    1
    """
    file_name = Path(path).name
    match = SESSION_PATTERN.search(file_name)
    if match is None:
        return int(default)
    return int(match.group(1))


# --------------------------------------------------------------------------- #
# 4. Dataset
# --------------------------------------------------------------------------- #
class TephritidaeDataset(ImageFolder):
    """``ImageFolder`` enriquecido con los metadatos de sesión y grupo fino.

    Hereda todo lo que expone :class:`torchvision.datasets.ImageFolder`
    (``samples``, ``imgs``, ``targets``, ``classes``, ``class_to_idx``) y añade los
    arreglos de frecuencias usados por los esquemas de reponderación.

    Attributes
    ----------
    class_array : numpy.ndarray, shape (N,)
        Índice de clase (``int64``) de cada muestra; equivale a ``targets``.
    session_array : numpy.ndarray, shape (N,)
        Sesión original ``s{n}`` (``int64``) leída del nombre de archivo.
    session_idx_array : numpy.ndarray, shape (N,)
        Índice 0-based de la sesión dentro de :attr:`sessions`.
    sessions : numpy.ndarray, shape (n_sessions,)
        Sesiones presentes en el split, ordenadas ascendentemente.
    session_to_idx : dict[int, int]
        Mapa sesión original -> índice 0-based (``s1 -> 0``, ``s2 -> 1``, ...).
    group_array : numpy.ndarray, shape (N,)
        Grupo fino de cada muestra: ``session_idx * n_classes + class_idx``.
    class_counts : numpy.ndarray, shape (n_classes,)
        ``bincount`` de :attr:`class_array`.
    group_counts : numpy.ndarray, shape (n_groups,)
        ``bincount`` de :attr:`group_array`.
    group_matrix : numpy.ndarray, shape (n_sessions, n_classes)
        Matriz ``G`` de FG-CCDB: ``G[s, c] = nº de muestras de clase c en sesión s``.

    Examples
    --------
    >>> ds = TephritidaeDataset("data/processed/train", transform=build_transforms(True))
    >>> ds.class_to_idx
    {'af': 0, 'cc': 1}
    >>> ds.group_matrix.shape
    (2, 2)
    """

    def __init__(self, root: str, transform=None, target_transform=None, **kwargs):
        super().__init__(
            root=root,
            transform=transform,
            target_transform=target_transform,
            **kwargs,
        )
        self._build_metadata()

    # ------------------------------------------------------------------ #
    # Metadatos
    # ------------------------------------------------------------------ #
    def _build_metadata(self) -> None:
        """Calcula los arreglos de clase, sesión y grupo fino (una sola vez)."""
        file_names = [Path(sample_path).name for sample_path, _ in self.samples]

        self.class_array = np.asarray(self.targets, dtype=np.int64)
        self.session_array = np.asarray(
            [parse_session(file_name) for file_name in file_names], dtype=np.int64
        )

        self.sessions = np.unique(self.session_array).astype(np.int64)
        self.session_to_idx = {
            int(session): idx for idx, session in enumerate(self.sessions)
        }
        self.session_idx_array = np.fromiter(
            (self.session_to_idx[int(s)] for s in self.session_array),
            dtype=np.int64,
            count=self.session_array.size,
        )

        self.n_classes = len(self.classes)
        self.n_sessions = int(self.sessions.size)
        self.n_groups = self.n_sessions * self.n_classes

        self.group_array = self.session_idx_array * self.n_classes + self.class_array

        self.class_counts = np.bincount(self.class_array, minlength=self.n_classes)
        self.group_counts = np.bincount(self.group_array, minlength=self.n_groups)
        self.group_matrix = self.group_counts.reshape(
            self.n_sessions, self.n_classes
        ).astype(np.int64)

    # ------------------------------------------------------------------ #
    # Utilidades de inspección
    # ------------------------------------------------------------------ #
    @property
    def n_samples(self) -> int:
        """Número total de muestras del split (``N``)."""
        return len(self.targets)

    @property
    def group_names(self) -> List[str]:
        """Nombres legibles de los grupos, en el mismo orden que ``group_array``.

        El orden es *session-major*: ``[af_s1, cc_s1, af_s2, cc_s2, ...]``.
        """
        return [
            f"{class_name}_s{int(session)}"
            for session in self.sessions
            for class_name in self.classes
        ]

    def get_group_name(self, index: int) -> str:
        """Nombre del grupo fino de la muestra ``index`` (p. ej. ``'cc_s2'``)."""
        return self.group_names[int(self.group_array[index])]

    def describe(self) -> str:
        """Resumen de una línea con los conteos del split (para logging)."""
        split_name = Path(self.root).name
        class_part = ", ".join(
            f"{name}={int(count)}"
            for name, count in zip(self.classes, self.class_counts)
        )
        session_part = ", ".join(str(int(session)) for session in self.sessions)
        group_part = ", ".join(
            f"{name}={int(count)}"
            for name, count in zip(self.group_names, self.group_counts)
        )
        return (
            f"{split_name}: N={self.n_samples} | clases: {class_part} | "
            f"sesiones: {session_part} | grupos: {group_part}"
        )

    def __repr__(self) -> str:  # pragma: no cover - sólo representación
        return (
            f"{self.__class__.__name__}(root='{self.root}', "
            f"N={self.n_samples}, classes={self.classes}, "
            f"sessions={self.sessions.tolist()})"
        )


# --------------------------------------------------------------------------- #
# 5. Extractores de pesos por muestra
# --------------------------------------------------------------------------- #
def _inverse_frequency(counts: np.ndarray, total: int, label: str) -> np.ndarray:
    """``total / counts`` validando que no existan celdas vacías.

    Raises
    ------
    ValueError
        Si alguna clase/grupo del split no tiene muestras (el peso sería infinito).
    """
    counts = np.asarray(counts, dtype=np.float64)
    empty = np.flatnonzero(counts <= 0)
    if empty.size > 0:
        raise ValueError(
            f"El split tiene {label}(s) sin muestras (índices {empty.tolist()}); "
            "no es posible calcular pesos de frecuencia inversa."
        )
    return total / counts


def class_weights(ds: TephritidaeDataset) -> np.ndarray:
    """Peso por muestra para balancear **clases** (``N / class_counts``).

    Equivale a ``"class"`` / ``Cbalance`` en el repositorio FG-CCDB
    (``class_weights = len(data) / data.y_counts`` y ``weights = class_weights[data.y_array]``).

    Parameters
    ----------
    ds:
        Dataset del split (normalmente ``train``).

    Returns
    -------
    numpy.ndarray, shape (N,)
        Peso ``N / class_counts[c_i]`` de cada muestra ``i``.
    """
    per_class = _inverse_frequency(ds.class_counts, ds.n_samples, "clase")
    return per_class[ds.class_array]


def group_weights(ds: TephritidaeDataset) -> np.ndarray:
    """Peso por muestra para balancear **grupos finos** (``N / group_counts``).

    Cada grupo es una combinación (clase, sesión), p. ej. ``cc_s2``; es el
    balanceo por frecuencia inversa del grupo, sin la corrección FG-CCDB.

    Parameters
    ----------
    ds:
        Dataset del split (normalmente ``train``).

    Returns
    -------
    numpy.ndarray, shape (N,)
        Peso ``N / group_counts[g_i]`` de cada muestra ``i``.
    """
    per_group = _inverse_frequency(ds.group_counts, ds.n_samples, "grupo")
    return per_group[ds.group_array]


def fgccdb_group_matrix(ds: TephritidaeDataset) -> np.ndarray:
    """Matriz ``G`` de FG-CCDB con forma ``(n_sessions, n_classes)``.

    ``G[s, c]`` es el número de muestras de la clase ``c`` capturadas en la sesión
    ``s`` (misma semántica que ``group`` en ``group_weight_specific_v4_good``).
    """
    return ds.group_matrix.astype(np.float64)


def _fgccdb_weight_matrix(group: np.ndarray) -> np.ndarray:
    """Forma cerrada ``w[m, c] = N_m / G[m, c] ** 2`` de FG-CCDB.

    Reproduce literalmente ``group_weight_specific_v4_good``
    (``referencias_codigo/FG_CCDB/show_tsne.py``) para una matriz de conteos
    ``G`` de forma ``(n_filas, n_clases)`` (filas = sesión o modo descubierto)::

        N_m    = group.sum(axis=1, keepdims=True)            # N_m por fila
        prob   = N_m / (group + 1e-5) * (group > 0)          # N_m / G
        weight = prob / (group + 1e-5) * (group > 0)         # N_m / G**2

    Las celdas vacías (``G == 0``) quedan en ``0`` por la máscara ``(G > 0)``.

    Parameters
    ----------
    group:
        Matriz de conteos ``G`` (n filas x C columnas), ``G[m, c] >= 0``.

    Returns
    -------
    numpy.ndarray, shape (n_filas, C)
        Pesos ``w[m, c]`` en ``float64``.
    """
    group = np.asarray(group, dtype=np.float64)
    active = group > 0
    n_per_row = group.sum(axis=1, keepdims=True)  # N_m (fila = sesión o modo)

    prob = n_per_row / (group + WEIGHT_EPS) * active
    return prob / (group + WEIGHT_EPS) * active


def fgccdb_group_weight_matrix(ds: TephritidaeDataset) -> np.ndarray:
    """Pesos por grupo fino ``w[s, c] = N_s / G[s, c] ** 2`` (FG-CCDB).

    Aplica :func:`_fgccdb_weight_matrix` a la matriz ``G`` de sesiones x clases
    (``referencias_codigo/FG_CCDB/show_tsne.py``, ``group_weight_specific_v4_good``).

    Returns
    -------
    numpy.ndarray, shape (n_sessions, n_classes)
        ``w[s, c]``; las filas corresponden a ``ds.sessions`` y las columnas a
        ``ds.classes``.
    """
    return _fgccdb_weight_matrix(fgccdb_group_matrix(ds))


def fgccdb_weights(ds: TephritidaeDataset) -> np.ndarray:
    """Peso por muestra según la variante condicional fina de FG-CCDB.

    Toma la matriz ``w[s, c] = N_s / G[s, c] ** 2`` y la evalúa en la sesión y la
    clase de cada muestra (``weight_sample = weight_v[group_v]`` en el original).

    Returns
    -------
    numpy.ndarray, shape (N,)
        ``w[session_idx_i, class_idx_i]`` para cada muestra ``i``.
    """
    weight = fgccdb_group_weight_matrix(ds)
    return weight[ds.session_idx_array, ds.class_array]


def _mst_mode_codes(
    ds: TephritidaeDataset, mode_assignment: Optional[np.ndarray] = None
) -> np.ndarray:
    """Índice de *modo* (0-based) de cada muestra para el muestreo MST.

    Parameters
    ----------
    ds:
        Dataset del split (normalmente ``train``).
    mode_assignment:
        Vector ``(N,)`` con el modo descubierto por el modelo proxy para cada
        muestra (``0 .. n_modes - 1``). Si es ``None`` se usa la **identidad**
        (``modo = clase``): caso degenerado de FG-CCDB-MST sin modelo proxy, un
        único modo por clase y agnóstico a la sesión.

    Returns
    -------
    numpy.ndarray, shape (N,), dtype int64

    Raises
    ------
    ValueError
        Si ``mode_assignment`` no tiene ``N`` elementos, no es entero o contiene
        índices negativos.
    """
    if mode_assignment is None:
        return ds.class_array.astype(np.int64, copy=True)

    codes = np.asarray(mode_assignment).reshape(-1)
    if codes.size != ds.n_samples:
        raise ValueError(
            "mode_assignment debe tener una entrada por muestra "
            f"({ds.n_samples}); se recibió {codes.size}."
        )
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError(
            f"mode_assignment debe ser entero (índice de modo), no {codes.dtype}."
        )
    codes = codes.astype(np.int64, copy=False)
    if np.any(codes < 0):
        raise ValueError("mode_assignment no puede contener índices negativos.")
    return codes


def mst_group_matrix(
    ds: TephritidaeDataset, mode_assignment: Optional[np.ndarray] = None
) -> np.ndarray:
    """Matriz ``G[m, c]`` de FG-CCDB-MST con forma ``(n_modes, n_classes)``.

    ``G[m, c]`` es el número de muestras de la clase ``c`` cuyo *modo*
    descubierto de forma no supervisada (sesión, iluminación, fondo, ...) es
    ``m``: la matriz dura de conteos que el paper de FG-CCDB (sección 3.2)
    obtiene tras filtrar al ``beta = 0.5`` las predicciones del modelo proxy. Es
    la entrada de :func:`_fgccdb_weight_matrix`.

    Parameters
    ----------
    ds:
        Dataset del split (normalmente ``train``).
    mode_assignment:
        Modo por muestra ``(N,)``; ``None`` usa la identidad (modo = clase).

    Returns
    -------
    numpy.ndarray, shape (n_modes, n_classes), dtype int64
    """
    codes = _mst_mode_codes(ds, mode_assignment)
    n_modes = int(codes.max()) + 1 if codes.size else int(ds.n_classes)
    matrix = np.zeros((n_modes, int(ds.n_classes)), dtype=np.int64)
    np.add.at(matrix, (codes, ds.class_array), 1)
    return matrix


def mst_weights(
    ds: TephritidaeDataset, mode_assignment: Optional[np.ndarray] = None
) -> np.ndarray:
    """Peso por muestra del modo ``"mst"`` (FG-CCDB sobre modos descubiertos).

    Aplica la forma cerrada ``w[m, c] = N_m / G[m, c] ** 2``
    (:func:`_fgccdb_weight_matrix`) a la matriz de modos de
    :func:`mst_group_matrix` y evalúa el peso en el modo y la clase de cada
    muestra.

    Notes
    -----
    Es **agnóstico al dominio**: no necesita nombres de sesión ni anotaciones
    humanas. Sin ``mode_assignment`` (identidad, ``modo = clase``) la matriz es
    diagonal, ``w[c, c] = 1 / N_c`` y el resultado equivale a un balanceo por
    clase: el mismo modo funciona en datasets planos (CUB-200) y en los archivos
    de moscas con sesiones ``_s1_``/``_s2_``. La matriz de modos descubierta por
    el modelo proxy se inyecta con ``mode_assignment`` cuando esté disponible.

    Parameters
    ----------
    ds:
        Dataset del split (normalmente ``train``).
    mode_assignment:
        Modo descubierto por muestra ``(N,)``; ``None`` usa la identidad.

    Returns
    -------
    numpy.ndarray, shape (N,), dtype float64

    Examples
    --------
    >>> w = mst_weights(ds)                      # sin modelo proxy
    >>> w.shape == (len(ds),)
    True
    """
    codes = _mst_mode_codes(ds, mode_assignment)
    weight = _fgccdb_weight_matrix(mst_group_matrix(ds, codes))
    return weight[codes, ds.class_array]


#: Alias aceptados por :func:`get_sample_weights` y :func:`build_sampler`.
_MODE_ALIASES: Dict[str, str] = {
    "none": "none",
    "null": "none",
    "off": "none",
    "class": "class",
    "classes": "class",
    "cbalance": "class",
    "group": "group",
    "groups": "group",
    "gbalance": "group",
    "fgccdb": "fgccdb",
    "fg-ccdb": "fgccdb",
    "fgccdb_v4_good": "fgccdb",
    "fgccdb_session": "fgccdb",
    "session": "fgccdb",
    "mst": "mst",
    "fgccdb_mst": "mst",
    "fg-ccdb-mst": "mst",
}

#: Modos canónicos de muestreo.
VALID_MODES: Tuple[str, ...] = ("none", "class", "group", "fgccdb", "mst")


def _canonical_mode(mode: str) -> str:
    """Normaliza ``mode`` (minúsculas y alias) y valida que exista.

    Raises
    ------
    ValueError
        Si el modo no está en :data:`_MODE_ALIASES`.
    """
    key = str(mode).strip().lower()
    if key not in _MODE_ALIASES:
        raise ValueError(
            f"Modo de muestreo desconocido: {mode!r}. "
            f"Opciones válidas: {list(_MODE_ALIASES)}"
        )
    return _MODE_ALIASES[key]


def get_sample_weights(
    ds: TephritidaeDataset,
    mode: str = "fgccdb",
    mode_assignment: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Devuelve el peso por muestra para el esquema de muestreo indicado.

    Parameters
    ----------
    ds:
        Dataset del split (normalmente ``train``).
    mode:
        * ``"none"``: pesos uniformes (sin reponderación).
        * ``"class"``: ``N / class_counts`` (balance de clases).
        * ``"group"``: ``N / group_counts`` (balance de grupos finos).
        * ``"fgccdb"``: ``N_s / G[s, c] ** 2`` (FG-CCDB, variante condicional fina).
        * ``"mst"`` (alias ``"fgccdb_mst"``): FG-CCDB sobre los modos
          descubiertos de forma no supervisada (ver :func:`mst_weights`).

        Se aceptan alias en minúsculas/mayúsculas (``"FG-CCDB"``, ``"CBalance"``,
        ``"GBalance"``, ``"FGCCDB_MST"``, ...).
    mode_assignment:
        Sólo para ``mode="mst"``: índice de modo descubierto por muestra ``(N,)``.
        ``None`` (por defecto) usa la identidad (modo = clase), que equivale al
        balanceo por clase y no requiere modelo proxy.

    Returns
    -------
    numpy.ndarray, shape (N,), dtype float64

    Raises
    ------
    ValueError
        Si ``mode`` no es válido o ``mode_assignment`` es inconsistente.

    Examples
    --------
    >>> w = get_sample_weights(ds, "fgccdb")
    >>> w.shape == (len(ds),)
    True
    """
    canonical = _canonical_mode(mode)

    if canonical == "none":
        return np.ones(ds.n_samples, dtype=np.float64)
    if canonical == "class":
        return class_weights(ds)
    if canonical == "group":
        return group_weights(ds)
    if canonical == "mst":
        return mst_weights(ds, mode_assignment=mode_assignment)
    return fgccdb_weights(ds)


def group_weight_report(
    ds: TephritidaeDataset,
    mode: str = "fgccdb",
    mode_assignment: Optional[np.ndarray] = None,
) -> List[Tuple[str, int, float]]:
    """Tabla ``(grupo, conteo, peso)`` por grupo fino (logging y validación).

    En los modos ``"none"`` y ``"class"`` el peso es constante a nivel global o por
    clase, pero se reporta a nivel de grupo para poder comparar los cuatro grupos
    finos (``af_s1``, ``cc_s1``, ``af_s2``, ``cc_s2``) y comprobar que el grupo
    minoritario recibe el peso mayor. En ``"mst"`` se reporta la media del peso de
    las muestras de cada grupo (los pesos son constantes por par modo/clase).
    """
    canonical = _canonical_mode(mode)
    counts = ds.group_counts.astype(np.float64)

    if canonical == "none":
        values = np.ones(ds.n_groups, dtype=np.float64)
    elif canonical == "class":
        per_class = _inverse_frequency(ds.class_counts, ds.n_samples, "clase")
        values = np.tile(per_class, ds.n_sessions)
    elif canonical == "group":
        values = _inverse_frequency(counts, ds.n_samples, "grupo")
    elif canonical == "mst":
        sample_weights = mst_weights(ds, mode_assignment=mode_assignment)
        values = np.array(
            [
                float(sample_weights[ds.group_array == g].mean())
                if np.any(ds.group_array == g)
                else 0.0
                for g in range(ds.n_groups)
            ],
            dtype=np.float64,
        )
    else:
        values = fgccdb_group_weight_matrix(ds).reshape(-1)

    return [
        (name, int(count), float(value))
        for name, count, value in zip(ds.group_names, ds.group_counts, values)
    ]


# --------------------------------------------------------------------------- #
# 6. Sampler y DataLoaders
# --------------------------------------------------------------------------- #
def build_sampler(
    ds: TephritidaeDataset,
    mode: str = "fgccdb",
    num_samples: Optional[int] = None,
    replacement: bool = True,
    mode_assignment: Optional[np.ndarray] = None,
) -> Optional[WeightedRandomSampler]:
    """Construye el ``WeightedRandomSampler`` para el split de entrenamiento.

    Sigue el patrón del repositorio original
    (``WeightedRandomSampler(weights, len(data), replacement=True)``): cada época se
    extraen ``num_samples = N`` índices con reemplazo y probabilidad proporcional al
    peso, de modo que las clases/grupos minoritarios (``cc`` y en especial ``cc_s2``)
    se muestrean más veces.

    Parameters
    ----------
    ds:
        Dataset del split (normalmente ``train``).
    mode:
        ``"none"`` (devuelve ``None``), ``"class"``, ``"group"``, ``"fgccdb"`` o
        ``"mst"`` (alias ``"fgccdb_mst"``).
    num_samples:
        Número de muestras por época; por defecto ``N`` (tamaño del dataset).
    replacement:
        Muestreo con reemplazo (``True``, necesario para sobremuestrear).
    mode_assignment:
        Sólo para ``mode="mst"``: índice de modo descubierto por muestra ``(N,)``.

    Returns
    -------
    WeightedRandomSampler or None
        ``None`` si ``mode="none"`` (en ese caso el ``DataLoader`` debe usar
        ``shuffle=True``).

    Raises
    ------
    ValueError
        Si ``mode`` es inválido o si los pesos contienen ``NaN``/``inf``/negativos.
    """
    canonical = _canonical_mode(mode)
    if canonical == "none":
        return None

    weights = get_sample_weights(
        ds, canonical, mode_assignment=mode_assignment
    ).astype(np.float64)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Los pesos contienen valores no finitos (NaN/inf).")
    if np.any(weights < 0):
        raise ValueError("Los pesos no pueden ser negativos.")
    if weights.sum() <= 0:
        raise ValueError("La suma de los pesos debe ser positiva.")

    n_draws = ds.n_samples if num_samples is None else int(num_samples)
    if n_draws <= 0:
        raise ValueError(f"num_samples debe ser positivo, se recibió {n_draws}.")

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=n_draws,
        replacement=replacement,
    )


def _format_weight_summary(ds: TephritidaeDataset, mode: str) -> str:
    """Resumen compacto ``grupo=peso`` para el logging de ``get_dataloaders``."""
    report = group_weight_report(ds, mode)
    return ", ".join(f"{name}={weight:.5f}" for name, _, weight in report)


def get_dataloaders(
    root: str = "data/processed",
    batch_size: int = 32,
    num_workers: int = 4,
    sampler_mode: str = "fgccdb",
    pin_memory: bool = True,
    drop_last: bool = False,
    splits: Sequence[str] = SPLITS,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, DataLoader]:
    """Crea los ``DataLoader`` de ``train``/``val``/``test`` con muestreo FG-CCDB.

    El split de entrenamiento usa :func:`build_sampler` (``shuffle=False``); ``val`` y
    ``test`` se recorren en orden, sin sampler ni shuffle. Si ``sampler_mode="none"``,
    el ``DataLoader`` de ``train`` usa ``shuffle=True``.

    Parameters
    ----------
    root:
        Directorio que contiene ``train/``, ``val/`` y ``test/``
        (por defecto ``data/processed``).
    batch_size:
        Tamaño de batch.
    num_workers:
        Procesos de carga de datos (usar ``0`` al depurar).
    sampler_mode:
        ``"fgccdb"`` (por defecto), ``"class"``, ``"group"``, ``"none"`` o
        ``"mst"`` (alias ``"fgccdb_mst"``, FG-CCDB sobre modos descubiertos).
    pin_memory:
        ``True`` si se entrena en GPU.
    drop_last:
        Sólo aplica a ``train`` (descarta el último batch incompleto).
    splits:
        Subconjuntos a construir; por defecto los tres.
    seed:
        Semilla opcional para el ``generator`` del ``DataLoader``.
    verbose:
        Registra los conteos por clase/grupo (``logger.info``) y los pesos usados.

    Returns
    -------
    dict[str, torch.utils.data.DataLoader]
        ``{"train": ..., "val": ..., "test": ...}`` (con las claves pedidas en
        ``splits``). Los datasets son ``TephritidaeDataset`` y están accesibles en
        ``loader.dataset``.

    Raises
    ------
    FileNotFoundError
        Si ``root`` o alguno de los splits no existe.
    ValueError
        Si ``batch_size``/``num_workers`` son inválidos o ``sampler_mode`` es desconocido.

    Examples
    --------
    >>> loaders = get_dataloaders("data/processed", batch_size=16, num_workers=0)
    >>> images, targets = next(iter(loaders["train"]))
    >>> tuple(images.shape[1:]), targets.dtype
    ((3, 224, 224), torch.int64)
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size debe ser positivo, se recibió {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers no puede ser negativo, se recibió {num_workers}.")

    canonical = _canonical_mode(sampler_mode)
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(
            f"No existe el directorio raíz de datos: '{root_path}'. "
            "Ejecutar antes el pipeline de preprocesamiento (data/processed)."
        )

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    loaders: Dict[str, DataLoader] = {}
    for split in splits:
        split_dir = root_path / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"No existe el split '{split}' en '{root_path}' "
                f"(se esperaba '{split_dir}')."
            )

        is_train = split == "train"
        dataset = TephritidaeDataset(
            root=str(split_dir), transform=build_transforms(train=is_train)
        )

        sampler = build_sampler(dataset, canonical) if is_train else None
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=bool(is_train and sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=bool(drop_last and is_train),
            generator=generator,
        )
        loaders[split] = loader

        if verbose:
            LOGGER.info(dataset.describe())
            if sampler is not None:
                LOGGER.info(
                    "[%s] sampler=%s | pesos por grupo: %s",
                    split,
                    canonical,
                    _format_weight_summary(dataset, canonical),
                )
            else:
                LOGGER.info("[%s] sampler=none (orden secuencial)", split)

    return loaders


# --------------------------------------------------------------------------- #
# 7. Smoke-test de validación (plan_fase1.md, sección 5)
# --------------------------------------------------------------------------- #
#: Tamaños de split congelados del dataset actual (975 imágenes en total).
EXPECTED_SPLIT_SIZES: Dict[str, int] = {"train": 680, "val": 97, "test": 198}

#: Conteos por clase congelados del dataset actual (``data/processed``).
#: Nota (2026-11): el split de entrenamiento pasó de ``af=467``/``cc=213`` a
#: ``af=465``/``cc=215`` tras la revisión de etiquetas; ``val`` y ``test`` no
#: cambiaron. Si se reprocesa el dataset, actualizar estos valores.
EXPECTED_CLASS_COUNTS: Dict[str, Dict[str, int]] = {
    "train": {"af": 465, "cc": 215},
    "val": {"af": 76, "cc": 21},
    "test": {"af": 146, "cc": 52},
}


def _sampled_indices(sampler: WeightedRandomSampler, num_samples: int) -> np.ndarray:
    """Materializa ``num_samples`` índices generados por un ``WeightedRandomSampler``."""
    return np.fromiter(
        itertools.islice(iter(sampler), int(num_samples)),
        dtype=np.int64,
        count=int(num_samples),
    )


def _expected_group_proportions(ds: TephritidaeDataset, mode: str) -> np.ndarray:
    """Proporción de muestras esperada por grupo fino bajo el esquema ``mode``."""
    weights = get_sample_weights(ds, mode)
    probability = weights / weights.sum()
    return np.array(
        [probability[ds.group_array == g].sum() for g in range(ds.n_groups)]
    )


def _expected_class_proportions(ds: TephritidaeDataset, mode: str) -> np.ndarray:
    """Proporción de muestras esperada por clase bajo el esquema ``mode``."""
    weights = get_sample_weights(ds, mode)
    probability = weights / weights.sum()
    return np.array(
        [probability[ds.class_array == c].sum() for c in range(ds.n_classes)]
    )


def run_smoke_test(
    data_root: str = "data/processed",
    batch_size: int = 32,
    num_workers: int = 0,
    mode: str = "fgccdb",
    num_samples: int = 20000,
) -> None:
    """Verifica conteos, pesos FG-CCDB, reparto del sampler y forma de los batches.

    Implementa los cuatro chequeos de la sección 5 de ``plan_fase1.md``:

    1. ``len(train|val|test) == 680|97|198`` y distribución por clase.
    2. ``class_to_idx == {'af': 0, 'cc': 1}`` y peso del grupo minoritario mayor.
    3. Proporciones muestreadas coherentes con los pesos (``class`` -> 50/50,
       ``group`` -> uniforme por grupo, ``fgccdb`` -> ``N_s / G**2``).
    4. Batches con forma ``(B, 3, 224, 224)`` y ``targets`` ``int64``.

    Raises
    ------
    AssertionError
        Si algún chequeo falla.
    """
    canonical = _canonical_mode(mode)
    loaders = get_dataloaders(
        root=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_mode=canonical,
        pin_memory=False,
        seed=0,
    )
    train_ds: TephritidaeDataset = loaders["train"].dataset

    print("\n=== 1. Conteos por split ===")
    for split, loader in loaders.items():
        print(f"  len({split}) = {len(loader.dataset)}")
    for split, expected in EXPECTED_SPLIT_SIZES.items():
        actual = len(loaders[split].dataset)
        assert actual == expected, (
            f"Se esperaban {expected} muestras en '{split}' y hay {actual}."
        )

    print("\n=== 2. Clases, sesiones y grupos ===")
    print(f"  class_to_idx(train) = {train_ds.class_to_idx}")
    assert train_ds.class_to_idx == {"af": 0, "cc": 1}, train_ds.class_to_idx
    for split, loader in loaders.items():
        ds = loader.dataset
        counts = dict(zip(ds.classes, (int(c) for c in ds.class_counts)))
        print(f"  {split}: clases={counts} sesiones={ds.sessions.tolist()}")
        assert counts == EXPECTED_CLASS_COUNTS[split], (split, counts)
    print(f"  matriz G (filas=sesiones, columnas=clases) =\n{train_ds.group_matrix}")

    print("\n=== 3. Pesos por grupo fino ===")
    for scheme in ("class", "group", "fgccdb", "mst"):
        table = ", ".join(
            f"{name}(n={count})={weight:.5f}"
            for name, count, weight in group_weight_report(train_ds, scheme)
        )
        print(f"  {scheme:<7}: {table}")

    reported = {n: w for n, _, w in group_weight_report(train_ds, "fgccdb")}
    minority, majority = "cc_s2", "af_s2"
    assert reported[minority] > reported[majority], (reported,)
    print(
        f"  OK: peso({minority})={reported[minority]:.5f} > "
        f"peso({majority})={reported[majority]:.5f}"
    )

    group = fgccdb_group_matrix(train_ds)
    expected_matrix = group.sum(axis=1, keepdims=True) / (group + WEIGHT_EPS) ** 2
    np.testing.assert_allclose(
        fgccdb_group_weight_matrix(train_ds), expected_matrix, rtol=1e-10
    )
    print("  OK: w[s, c] == N_s / G[s, c]^2 (FG-CCDB, group_weight_specific_v4_good)")

    print(f"\n=== 4. Reparto del sampler (mode='{canonical}', n={num_samples}) ===")
    sampler = build_sampler(train_ds, canonical, num_samples=num_samples)
    if sampler is None:
        print("  mode='none': sin sampler (el DataLoader usa shuffle=True).")
    else:
        drawn = _sampled_indices(sampler, num_samples)
        sampled_groups = np.bincount(
            train_ds.group_array[drawn], minlength=train_ds.n_groups
        ) / num_samples
        sampled_classes = np.bincount(
            train_ds.class_array[drawn], minlength=train_ds.n_classes
        ) / num_samples

        expected_groups = _expected_group_proportions(train_ds, canonical)
        expected_classes = _expected_class_proportions(train_ds, canonical)

        for name, observed, expected in zip(
            train_ds.group_names, sampled_groups, expected_groups
        ):
            print(f"  {name:<6} observado={observed:.4f} esperado={expected:.4f}")
        for name, observed, expected in zip(
            train_ds.classes, sampled_classes, expected_classes
        ):
            print(f"  {name:<6} observado={observed:.4f} esperado={expected:.4f}")

        np.testing.assert_allclose(sampled_groups, expected_groups, atol=0.02)
        np.testing.assert_allclose(sampled_classes, expected_classes, atol=0.02)

        if canonical == "class":
            np.testing.assert_allclose(sampled_classes, 0.5, atol=0.02)
            print("  OK: con 'class' el reparto de clases tiende a 50/50.")
        elif canonical == "group":
            np.testing.assert_allclose(
                sampled_groups, 1.0 / train_ds.n_groups, atol=0.02
            )
            print("  OK: con 'group' el reparto es uniforme entre grupos finos.")
        elif canonical == "mst":
            # Sin mode_assignment los modos son la identidad (modo = clase): la
            # matriz es diagonal y w[c, c] = 1/N_c, es decir, balance de clases.
            np.testing.assert_allclose(sampled_classes, 0.5, atol=0.02)
            print(
                "  OK: 'mst' sin matriz de modos (identidad) equivale al balance "
                "de clases, agnóstico a la sesión."
            )
        else:
            print(
                "  OK: el reparto coincide con los pesos N_s/G^2 "
                f"(cc_s2 recibe {sampled_groups[3]:.1%} de las muestras)."
            )

    print("\n=== 5. Forma de los batches ===")
    for split, loader in loaders.items():
        images, targets = next(iter(loader))
        print(
            f"  {split}: images={tuple(images.shape)} {images.dtype} | "
            f"targets={tuple(targets.shape)} {targets.dtype} | "
            f"rango=[{images.min():.3f}, {images.max():.3f}]"
        )
        assert images.shape[1:] == (3, IMAGE_SIZE, IMAGE_SIZE), images.shape
        assert images.dtype == torch.float32, images.dtype
        assert targets.dtype == torch.int64, targets.dtype
        assert images.shape[0] == min(batch_size, len(loader.dataset)), images.shape

    print("\nTodos los chequeos de la Fase 1 pasaron correctamente.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada del smoke-test: ``python -m src.dataset``."""
    parser = argparse.ArgumentParser(
        description="Smoke-test de la Fase 1: datos, pesos FG-CCDB y sampler."
    )
    parser.add_argument(
        "--data-root",
        default="data/processed",
        help="Directorio con train/val/test (por defecto data/processed).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-workers", type=int, default=0, help="Workers del DataLoader (0 al probar)."
    )
    parser.add_argument(
        "--sampler",
        default="fgccdb",
        help=f"Esquema de muestreo: {list(VALID_MODES)} (alias aceptados).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=20000,
        help="Índices a extraer del sampler para estimar proporciones.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_smoke_test(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mode=args.sampler,
        num_samples=args.num_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
