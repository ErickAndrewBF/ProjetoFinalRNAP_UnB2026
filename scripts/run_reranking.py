#!/usr/bin/env python3
"""Inferencia, búsqueda k-NN y re-ranking PCNN (Fase 5).

Implementa la sección 8 de ``cline_docs/plan_fase5.md``: un único pase de
inferencia sobre ``data/processed/{train,test}`` que

1. **extrae embeddings** del backbone Jumbo congelado (el clasificador ``C``
   entrenado en la Fase 2/4) para *train* y *test*, usando exactamente la
   entrada que consume la cabeza de ``C``::

       z        = model.forward_features(img)    # (B, J + 196, d)
       jumbo    = z[:, :J].flatten(1)            # (B, J * d)
       patches  = z[:, J:].mean(dim=1)           # (B, d)
       e        = normalize(cat([jumbo, patches], dim=1))   # (B, (J + 1) * d)

   con ``D = (J + 1) * d`` (``base``: ``D = 3072``; ``pico``: ``D = 672``);
2. **busca los k-vecinos más cercanos** de cada imagen de test con similitud
   coseno (producto punto, porque ``e`` está normalizado) o distancia L2,
   todo con ``matmul`` de PyTorch (no se introduce ``faiss``);
3. **re-rankea** los ``--n-candidates`` vecinos con la red comparadora ``S``
   (:class:`src.comparator.CrossViTComparator`, Fase 3), que puntúa cada par
   ``(imagen de test, imagen vecina)`` con una afinidad en ``[0, 1]`` y ajusta
   la predicción final mediante *Producto de Expertos* (``--rerank poe``) o
   voto re-ordenado por afinidad (``--rerank sknn``).

Fase 12 (``cline_docs/plan_fase12.md``)
---------------------------------------
El motor de similitud del re-ranking pasa a ser **seleccionable** y se añade el
protocolo oficial **PCNN** (*Probable-Class Nearest Neighbors*):

* ``--similarity-engine comparator_s`` (red ``S``) o
  ``--similarity-engine compression``: la afinidad entre la consulta y cada
  vecino la da :class:`src.compression_scorer.CompressionScorer` con uno de los
  17 compresores de :mod:`src.cbnn` (``--compressor``) y la métrica
  informacional ``--metric {ncd,cdm,clm}``, tras discretizar los *embeddings*
  con :class:`src.categorizer.DeepEmbeddingCategorizer`
  (``--categorizer``/``--n-bins``) **ajustado sobre train**;
* ``--rerank pcnn`` (por defecto con el motor de compresión): para cada imagen
  de test se toman las ``--pcnn-k`` clases más probables de ``C``, se recuperan
  ``--pcnn-n`` vecinos **dentro de cada clase** (``--knn-backend``) y se
  combinan ambas evidencias con la regla de la sección 3 del plan::

      Score(c_k) = P_C(c_k | x) * (1/n) * sum_m Affinity(x, nn_{c_k, m})

  La predicción es ``argmax_k Score(c_k)`` y la confianza el score normalizado
  entre las ``K`` clases evaluadas.
* ``--knn-metric {cosine,l2}`` fija la similitud de la búsqueda de vecinos
  (espacio de *embeddings*). ``--metric`` acepta además ``ncd``/``cdm``/``clm``
  para no tener que recordar dos banderas: el valor se enruta solo (las
  métricas de *embedding* van al k-NN y las informacionales al compresor).
* ``--cpu-threads`` y ``--score-block-size`` limitan hilos de CPU y memoria
  (matriz de similitud por bloques) para no saturar el NAS compartido.

Fase 14 (``cline_docs/plan_fase14.md``)
---------------------------------------
Calibración **dinámica** de la pendiente ``tau`` del mapeo ``exp``
(``--affinity-mapping exp``), antes de medir ninguna afinidad:

* ``--calibrate-tau none`` (por defecto): ``tau`` = ``--affinity-tau``;
* ``--calibrate-tau random``: pares aleatorios de *train*
  (:meth:`src.compression_scorer.CompressionScorer.calibrate_tau`, Fase 13);
* ``--calibrate-tau knn``: pares ``(consulta, vecino de su clase)`` obtenidos
  del índice por clase (:func:`calibration_pairs_knn` +
  :meth:`src.compression_scorer.CompressionScorer.calibrate_tau_from_pairs`),
  es decir el régimen **local** que evalúa el PCNN.

Con cualquier modo, ``tau = -ln(--calibrate-target) / d_ref`` y ``d_ref`` es el
percentil ``--calibrate-percentile`` de las distancias medidas; el mapeo usado
(``affinity_mapping``, ``tau`` y el bloque ``calibration`` con el modo, el
percentil y la afinidad objetivo) queda documentado en ``compression.json``.

Estructura de salida (siempre fuera de ``/home``)::

    <output-dir>/
    ├── config.json        # args + version + device + D + tamaños (N_train, N_test)
    │                      #   (+ affinity_mapping, affinity_tau, calibrate_tau)
    ├── metrics.json       # {"classifier": {...}, "knn": {...}, "rerank": {...},
    │                      #  "pcnn": {...}, "settings": {...}}
    ├── predictions.json   # por muestra: path, gt, pred_C, conf_C,
    │                      #             topN_indices, affinities, pred_rerank, conf_rerank
    │                      #             (+ bloque "pcnn" con clases/vecinos/afinidades)
    ├── compression.json   # sólo con --similarity-engine compression:
    │                      #             compresor, métrica, mapeo de afinidad,
    │                      #             tau + calibration{}, caché y bins
    ├── embeddings.npz     # sólo con --save-embeddings: E_train, y_train, E_test, y_test
    └── logs/rerank.log    # eco de la consola (patrón de la Fase 4)

Uso
---
::

    # ayuda completa (grupos: modelos, arquitectura, datos, k-NN, re-ranking, ...)
    env/bin/python scripts/run_reranking.py --help

    # pipeline completo con el clasificador entrenado y S aleatoria (smoke-test)
    env/bin/python scripts/run_reranking.py --size pico --batch-size 8 \\
        --num-workers 0 --smoke --rerank poe \\
        --classifier-ckpt outputs/train_classifier/<run>/checkpoints/best.pt

    # re-ranking real (requiere un checkpoint de S, formato de la sección 6)
    env/bin/python scripts/run_reranking.py --size base \\
        --classifier-ckpt outputs/train_classifier/<run>/checkpoints/best.pt \\
        --comparator-ckpt outputs/train_comparator/<run>/checkpoints/best.pt \\
        --rerank poe --metric cosine --k-values 1,3,5,10 --n-candidates 20

    # Fase 12: protocolo PCNN con el motor de compresión (no necesita S)
    env/bin/python scripts/run_reranking.py --size pico --num-workers 0
        --classifier-ckpt outputs/train_classifier/<run>/checkpoints/best.pt
        --similarity-engine compression --compressor zstd --metric ncd
        --categorizer sax --n-bins 16 --pcnn-k 2 --pcnn-n 1 --knn-backend exact

    # Fase 12: PCNN con la red comparadora S como motor de afinidad
    env/bin/python scripts/run_reranking.py --size pico
        --classifier-ckpt <C>/checkpoints/best.pt
        --comparator-ckpt <S>/checkpoints/best.pt
        --similarity-engine comparator_s --rerank pcnn --pcnn-k 2 --pcnn-n 3

    # Fase 14: PCNN + calibración local de tau (pares consulta -> vecino)
    env/bin/python scripts/run_reranking.py --size pico --num-workers 0 \\
        --classifier-ckpt <C>/checkpoints/best.pt \\
        --similarity-engine compression --compressor zstd --metric ncd \\
        --affinity-mapping exp --calibrate-tau knn \\
        --calibrate-percentile 95 --calibrate-target 0.05

    # reutilizar embeddings ya calculados (p. ej. para cambiar k o N)
    env/bin/python scripts/run_reranking.py --load-embeddings <run>/embeddings.npz ...

Notas de implementación
-----------------------
* Los ``DataLoader`` se construyen **secuenciales** (``shuffle=False``) y sin el
  muestreador FG-CCDB de la Fase 1, para que la fila ``i`` de la matriz de
  embeddings coincida con ``dataset.samples[i]``/``dataset.targets[i]`` (así se
  recupera la imagen del vecino y se pasa a ``S``).
* El preproceso es ``build_transforms(train=False)`` (``ToTensor`` +
  ``Normalize`` ImageNet): características deterministas.
* ``--smoke`` usa ``S`` **sin pesos** (inicialización aleatoria) para validar el
  pipeline completo sin checkpoint de la Fase 3; con
  ``--similarity-engine compression`` no hace falta (el motor informacional no
  tiene parámetros que entrenar).
* El ``DeepEmbeddingCategorizer`` se ajusta **sobre los embeddings de train**
  (media/desviación y umbrales de los bins) y se reutiliza para test: si se
  ajustara con test habría fuga de información.
* ``--knn-backend faiss`` es opcional: si ``faiss`` no está instalado se emite
  un error explícito con ``auto``/``exact`` como alternativa (``auto`` degrada a
  la búsqueda exacta de ``torch``).
* Los vecinos del protocolo PCNN se buscan **dentro de cada clase candidata**
  (máscara por etiqueta de train), no en toda la galería.
* No se escribe nada bajo ``/home``: todos los artefactos van a
  ``--output-dir`` (por defecto ``outputs/rerank/{stamp}``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ``python scripts/run_reranking.py`` añade ``scripts/`` a ``sys.path``: se
# inserta la raíz del repo para poder importar el paquete ``src``.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import __version__  # noqa: E402
from src.categorizer import (  # noqa: E402
    MAX_SYMBOLS,
    VALID_METHODS,
    DeepEmbeddingCategorizer,
)
from src.cbnn import AVAILABLE_COMPRESSORS, AVAILABLE_METRICS  # noqa: E402
from src.comparator import build_comparator  # noqa: E402
from src.compression_scorer import (  # noqa: E402
    DEFAULT_AFFINITY_TAU,
    VALID_AFFINITY_MAPPINGS,
    CompressionScorer,
)
from src.dataset import TephritidaeDataset, build_transforms  # noqa: E402
from src.models import (  # noqa: E402
    CLASS_NAMES,
    JUMBO_CONFIGS,
    NUM_CLASSES,
    build_jumbo,
    build_model,
    VALID_ARCHS,
)
from src.trainer import load_checkpoint, resolve_device, set_seed  # noqa: E402

LOGGER = logging.getLogger("run_reranking")

# --------------------------------------------------------------------------- #
# 1. Constantes
# --------------------------------------------------------------------------- #
#: Plantilla del ``--output-dir`` por defecto (misma política que la Fase 4).
DEFAULT_OUTPUT_TEMPLATE = "outputs/rerank/{stamp}"

#: Métricas de similitud en el espacio de *embeddings* (plan Fase 5, 3.1).
VALID_METRICS: Tuple[str, str] = ("cosine", "l2")

#: Métricas informacionales del motor de compresión (plan Fase 10/11).
INFO_METRICS: Tuple[str, ...] = tuple(AVAILABLE_METRICS)

#: Valores aceptados por ``--metric``: se enrutan según su familia (Fase 12).
VALID_CLI_METRICS: Tuple[str, ...] = VALID_METRICS + INFO_METRICS

#: Motores de similitud del re-ranking (plan Fase 12, prólogo).
VALID_SIMILARITY_ENGINES: Tuple[str, str] = ("comparator_s", "compression")

#: Backends de búsqueda de vecinos (plan Fase 12, prólogo).
VALID_KNN_BACKENDS: Tuple[str, str, str] = ("auto", "exact", "faiss")

#: Modos de re-ranking; ``pcnn`` se añade en la Fase 12.
VALID_RERANK_MODES: Tuple[str, str, str, str] = ("none", "sknn", "poe", "pcnn")

#: Valores de K reportados por defecto (plan, sección 5.1).
DEFAULT_K_VALUES: Tuple[int, ...] = (1, 3, 5, 10)

#: Afinidad agregada de una clase sin vecinos en el top-N (``poe``).
NEUTRAL_AFFINITY: float = 0.5

#: Clases candidatas por defecto del protocolo PCNN (``K=2`` para moscas).
DEFAULT_PCNN_K: int = 2

#: Vecinos promediados por clase candidata (``n in {1, 3, 5}``).
DEFAULT_PCNN_N: int = 1

#: Consultas por bloque al calcular la matriz de similitud (control de RAM).
DEFAULT_SCORE_BLOCK_SIZE: int = 512

#: Claves mínimas que debe contener un ``embeddings.npz`` reutilizable.
EMBEDDING_KEYS: Tuple[str, str, str, str] = ("E_train", "y_train", "E_test", "y_test")

#: Modos de calibración de ``tau`` (Fase 14, plan_fase14.md sección 3).
VALID_CALIBRATION_MODES: Tuple[str, str, str] = ("none", "random", "knn")

#: Percentil de las distancias usado como ``d_ref`` (``--calibrate-percentile``).
DEFAULT_CALIBRATE_PERCENTILE: float = 95.0

#: Afinidad objetivo en ``d_ref`` (``--calibrate-target``).
DEFAULT_CALIBRATE_TARGET: float = 0.05

#: Consultas de train muestreadas para calibrar (``--calibrate-samples``).
DEFAULT_CALIBRATE_SAMPLES: int = 30


# --------------------------------------------------------------------------- #
# 2. Utilidades del script
# --------------------------------------------------------------------------- #
def _parse_int_list(text: Union[str, Sequence[int]]) -> List[int]:
    """Convierte ``"1,3,5,10"`` en ``[1, 3, 5, 10]`` (plan, sección 8).

    Acepta comas y/o puntos y coma, ignora espacios y devuelve los valores
    **ordenados y sin duplicados** para que ``metrics.json`` sea determinista.

    Parameters
    ----------
    text:
        Cadena de ``argparse`` (``"1,3,5,10"``) o secuencia de enteros.

    Returns
    -------
    list[int]
        Enteros positivos ordenados de menor a mayor, sin repetidos.

    Raises
    ------
    argparse.ArgumentTypeError
        Si la lista está vacía, contiene un token no entero o un valor ``<= 0``.

    Examples
    --------
    >>> _parse_int_list("5, 1,3,1")
    [1, 3, 5]
    """
    if isinstance(text, (list, tuple)):
        tokens: List[str] = [str(item) for item in text]
    else:
        tokens = str(text).replace(";", ",").split(",")

    values: List[int] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:  # pragma: no cover - depende de la entrada
            raise argparse.ArgumentTypeError(
                f"'{token}' no es un entero; use por ejemplo 1,3,5,10."
            ) from exc
        if value <= 0:
            raise argparse.ArgumentTypeError(
                f"K debe ser positivo (se recibió {value})."
            )
        values.append(value)

    if not values:
        raise argparse.ArgumentTypeError("La lista de K no puede estar vacía.")
    return sorted(set(values))


def resolve_output_dir(
    output_dir: Optional[str], stamp: Optional[str] = None
) -> Path:
    """Resuelve ``--output-dir`` (relativo a la raíz del repo) y avisa de ``/home``."""
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    if output_dir is None:
        path = REPO_ROOT / DEFAULT_OUTPUT_TEMPLATE.format(stamp=stamp)
    else:
        path = Path(output_dir).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
    path = path.resolve()

    home = Path.home().resolve()
    if path == home or home in path.parents:
        LOGGER.warning(
            "El directorio de salida (%s) está bajo /home: el proyecto guarda "
            "los artefactos en el NAS, no en el home.",
            path,
        )
    return path


def setup_logging(output_dir: Path) -> Path:
    """Configura ``logging`` (consola + ``logs/rerank.log``); devuelve el fichero."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "rerank.log"
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.INFO)
    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(stream)
    root.addHandler(file_handler)
    return log_file


def _fmt_pct(value: Optional[float]) -> str:
    """Formatea un porcentaje para el log (``None`` -> ``"n/a"``)."""
    if value is None:
        return "n/a"
    return f"{float(value):.2f}%"

def resolve_cli_metrics(
    metric: Optional[str] = None,
    knn_metric: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Enruta ``--metric``/``--knn-metric`` a las dos familias de métricas.

    ``--metric`` comparte bandera para no obligar a recordar dos nombres
    (plan Fase 12): un valor de ``{cosine, l2}`` es la similitud de la búsqueda
    de vecinos y uno de ``{ncd, cdm, clm}`` la métrica del compresor.

    Parameters
    ----------
    metric:
        Valor de ``--metric`` (``None`` si no se pasó).
    knn_metric:
        Valor de ``--knn-metric`` (tiene prioridad para el k-NN).

    Returns
    -------
    tuple
        ``(knn_metric, info_metric)``; ``info_metric`` es ``None`` cuando el
        usuario no pidió ninguna métrica informacional.

    Raises
    ------
    ValueError
        Si alguno de los valores no pertenece a las métricas admitidas.

    Examples
    --------
    >>> resolve_cli_metrics("ncd")
    ('cosine', 'ncd')
    >>> resolve_cli_metrics("l2")
    ('l2', None)
    >>> resolve_cli_metrics(None, "cosine")
    ('cosine', None)
    >>> resolve_cli_metrics("cdm", "l2")
    ('l2', 'cdm')
    """
    requested = None if metric is None else str(metric).strip().lower()
    if requested is not None and requested not in VALID_CLI_METRICS:
        raise ValueError(
            f"Métrica desconocida: {metric!r}; use {list(VALID_CLI_METRICS)}."
        )
    forced = None if knn_metric is None else str(knn_metric).strip().lower()
    if forced is not None and forced not in VALID_METRICS:
        raise ValueError(
            f"--knn-metric desconocida: {knn_metric!r}; use {list(VALID_METRICS)}."
        )

    info_metric: Optional[str] = None
    if requested in INFO_METRICS:
        info_metric = requested
        embedding_metric: Optional[str] = None
    else:
        embedding_metric = requested

    return forced or embedding_metric or "cosine", info_metric


def resolve_rerank_mode(
    rerank: Optional[str], similarity_engine: str = "comparator_s"
) -> str:
    """Modo de re-ranking efectivo (``--rerank`` o su valor por defecto).

    Por defecto el motor de compresión usa el protocolo oficial **PCNN** y la red
    comparadora el producto de expertos (comportamiento de la Fase 5).

    Parameters
    ----------
    rerank:
        Valor de ``--rerank`` (``None`` si no se pasó).
    similarity_engine:
        ``"comparator_s"`` o ``"compression"``.

    Returns
    -------
    str
        Uno de :data:`VALID_RERANK_MODES`.

    Raises
    ------
    ValueError
        Si el modo o el motor no son válidos.

    Examples
    --------
    >>> resolve_rerank_mode(None, "compression")
    'pcnn'
    >>> resolve_rerank_mode(None, "comparator_s")
    'poe'
    >>> resolve_rerank_mode("sknn", "compression")
    'sknn'
    """
    engine = str(similarity_engine).strip().lower()
    if engine not in VALID_SIMILARITY_ENGINES:
        raise ValueError(
            f"Motor de similitud desconocido: {similarity_engine!r}; "
            f"use {list(VALID_SIMILARITY_ENGINES)}."
        )
    if rerank is None:
        return "pcnn" if engine == "compression" else "poe"
    mode = str(rerank).strip().lower()
    if mode not in VALID_RERANK_MODES:
        raise ValueError(
            f"Modo de re-ranking desconocido: {rerank!r}; "
            f"use {list(VALID_RERANK_MODES)}."
        )
    return mode




def classification_metrics(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Optional[float]]:
    """Acc1 global (en ``%``) y *recall* por clase ``af``/``cc``.

    Parameters
    ----------
    predictions, targets:
        Etiquetas enteras ``(N,)`` (tensores o arreglos, cualquier forma
        aplanable).
    class_names:
        Nombres de las clases en el orden de los índices del dataset.

    Returns
    -------
    dict
        ``{"acc1", "correct", "total", "acc_af", "acc_cc", "support_af",
        "support_cc"}``. Las exactitudes están en ``[0, 100]``; valen ``None``
        cuando no hay muestras (evita ``NaN`` y mantiene el JSON válido).

    Examples
    --------
    >>> metrics = classification_metrics([0, 1, 1], [0, 1, 0])
    >>> round(metrics["acc1"], 2), metrics["support_cc"]
    (66.67, 1)
    """
    pred = torch.as_tensor(predictions).reshape(-1).long()
    target = torch.as_tensor(targets).reshape(-1).long()
    if pred.numel() != target.numel():
        raise ValueError(
            f"predicciones ({pred.numel()}) y etiquetas ({target.numel()}) "
            "no coinciden en tamaño."
        )

    total = int(target.numel())
    correct_mask = pred == target
    correct = int(correct_mask.sum().item())

    metrics: Dict[str, Optional[float]] = {
        "acc1": 100.0 * correct / total if total else None,
        "correct": correct,
        "total": total,
    }
    for index, name in enumerate(class_names):
        in_class = target == index
        support = int(in_class.sum().item())
        hits = int((correct_mask & in_class).sum().item())
        metrics[f"acc_{name}"] = 100.0 * hits / support if support else None
        metrics[f"support_{name}"] = support
    return metrics


def _accuracy_by_class(
    metrics: Dict[str, Optional[float]],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Optional[float]]:
    """Extrae ``{"acc_af", "acc_cc"}`` de un informe de :func:`classification_metrics`."""
    return {f"acc_{name}": metrics.get(f"acc_{name}") for name in class_names}


# --------------------------------------------------------------------------- #
# 3. Argumentos (plan, sección 5.1)
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el ``argparse`` agrupado del script (plan, sección 5.1)."""
    parser = argparse.ArgumentParser(
        description=(
            "Fases 5/12: extrae embeddings del clasificador Jumbo, busca k-NN por "
            "coseno/L2 y re-rankea con el protocolo PCNN usando la red "
            "comparadora S o el motor de compresión (NCD/CDM/CLM). Escribe "
            "metrics.json, predictions.json, config.json y (con compresión) "
            "compression.json en --output-dir."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    models = parser.add_argument_group("modelos")
    models.add_argument(
        "--classifier-ckpt",
        required=True,
        help="Checkpoint del clasificador Jumbo (Fase 4, formato save_checkpoint).",
    )
    models.add_argument(
        "--comparator-ckpt",
        default=None,
        help=(
            "Checkpoint de la red comparadora S (sección 6 del plan). "
            "Obligatorio con --similarity-engine comparator_s salvo con "
            "--rerank none o --smoke."
        ),
    )

    architecture = parser.add_argument_group("arquitectura")
    architecture.add_argument(
        "--arch",
        default="jumbo",
        choices=list(VALID_ARCHS),
        help="Arquitectura del clasificador.",
    )
    architecture.add_argument(
        "--size",
        default="base",
        choices=sorted(JUMBO_CONFIGS),
        help="Tamaño Jumbo compartido por el clasificador C y el backbone de S.",
    )
    architecture.add_argument(
        "--comparator-hidden",
        type=int,
        default=1024,
        help="Neuronas ocultas de la cabeza de S.",
    )
    architecture.add_argument(
        "--cross-attn-depth",
        type=int,
        default=2,
        help="Rondas de cross-attention de S.",
    )
    architecture.add_argument(
        "--cross-attn-heads",
        type=int,
        default=8,
        help="Cabezas de la cross-attention de S.",
    )
    architecture.add_argument(
        "--cross-attn-dim-head",
        type=int,
        default=64,
        help="Dimensión por cabeza de la cross-attention de S.",
    )
    architecture.add_argument(
        "--head-dropout",
        type=float,
        default=0.1,
        help="Dropout de la cabeza de decisión de S.",
    )

    data = parser.add_argument_group("datos")
    data.add_argument(
        "--data-root",
        default="data/processed",
        help="Raíz con los splits train/ y test/.",
    )
    data.add_argument("--batch-size", type=int, default=32, help="Batch de extracción.")
    data.add_argument(
        "--num-workers", type=int, default=4, help="Workers del DataLoader (0 al depurar)."
    )
    data.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pin_memory de los DataLoader (desactivar con --no-pin-memory).",
    )

    knn = parser.add_argument_group("k-NN")
    knn.add_argument(
        "--metric",
        default=None,
        choices=list(VALID_CLI_METRICS),
        help=(
            "Métrica de similitud. Las de embedding (cosine, l2) se usan en la "
            "búsqueda k-NN; las informacionales (ncd, cdm, clm) en el motor de "
            "compresión (Fase 12). Por defecto: cosine para k-NN y ncd para el "
            "compresor."
        ),
    )
    knn.add_argument(
        "--knn-metric",
        default=None,
        choices=list(VALID_METRICS),
        help=(
            "Fuerza la similitud de la búsqueda de vecinos (útil con "
            "--metric ncd: el k-NN sigue siendo cosine/l2)."
        ),
    )
    knn.add_argument(
        "--knn-backend",
        default="auto",
        choices=list(VALID_KNN_BACKENDS),
        help=(
            "Backend de vecinos: auto (faiss si está instalado, si no exacto), "
            "exact (matmul de torch) o faiss (IndexFlat por clase)."
        ),
    )
    knn.add_argument(
        "--score-block-size",
        type=int,
        default=DEFAULT_SCORE_BLOCK_SIZE,
        help=(
            "Consultas por bloque al calcular la matriz de similitud (0 = sin "
            "bloques; limita la RAM en datasets grandes)."
        ),
    )
    knn.add_argument(
        "--k-values",
        type=_parse_int_list,
        default=list(DEFAULT_K_VALUES),
        help="Lista de K a reportar (p. ej. 1,3,5,10).",
    )
    knn.add_argument(
        "--n-candidates",
        type=int,
        default=20,
        help="Vecinos top-N a recuperar y re-ranquear (N >= max(--k-values)).",
    )

    engine = parser.add_argument_group("motor de similitud (Fase 12)")
    engine.add_argument(
        "--similarity-engine",
        default="comparator_s",
        choices=list(VALID_SIMILARITY_ENGINES),
        help=(
            "comparator_s: red S de la Fase 3; compression: motor informacional "
            "NCD/CDM/CLM sobre los embeddings categorizados."
        ),
    )
    engine.add_argument(
        "--compressor",
        default="zstd",
        choices=list(AVAILABLE_COMPRESSORS),
        help="Compresor del motor informacional (17 disponibles).",
    )
    engine.add_argument(
        "--categorizer",
        default="sax",
        choices=list(VALID_METHODS),
        help="Discretización de activaciones (sax, uniform, ternary).",
    )
    engine.add_argument(
        "--n-bins",
        type=int,
        default=16,
        help=f"Número de bines/símbolos del categorizador (2..{MAX_SYMBOLS}).",
    )
    engine.add_argument(
        "--affinity-mapping",
        default="linear",
        choices=list(VALID_AFFINITY_MAPPINGS),
        help="Mapeo distancia -> afinidad del motor de compresión.",
    )
    engine.add_argument(
        "--affinity-tau",
        type=float,
        default=DEFAULT_AFFINITY_TAU,
        help="Pendiente del mapeo exponencial de afinidad.",
    )
    engine.add_argument(
        "--calibrate-tau",
        default="none",
        choices=list(VALID_CALIBRATION_MODES),
        help=(
            "Calibra tau antes de evaluar (Fase 14): none deja --affinity-tau; "
            "random usa pares aleatorios de train (protocolo Fase 13); knn usa "
            "pares (consulta, vecino de su clase) del índice por clase."
        ),
    )
    engine.add_argument(
        "--calibrate-percentile",
        type=float,
        default=DEFAULT_CALIBRATE_PERCENTILE,
        help="Percentil de las distancias que se toma como d_ref al calibrar tau.",
    )
    engine.add_argument(
        "--calibrate-target",
        type=float,
        default=DEFAULT_CALIBRATE_TARGET,
        help=(
            "Afinidad objetivo en d_ref: tau = -ln(target) / d_ref "
            "(0 < target < 1)."
        ),
    )
    engine.add_argument(
        "--calibrate-samples",
        type=int,
        default=DEFAULT_CALIBRATE_SAMPLES,
        help="Consultas de train muestreadas para calibrar tau (>= 2).",
    )
    engine.add_argument(
        "--calibrate-neighbors",
        type=int,
        default=None,
        help=(
            "Vecinos por consulta en --calibrate-tau knn "
            "(por defecto, el valor de --pcnn-n)."
        ),
    )

    rerank = parser.add_argument_group("re-ranking")
    rerank.add_argument(
        "--rerank",
        default=None,
        choices=list(VALID_RERANK_MODES),
        help=(
            "none: sólo clasificador y k-NN; sknn: voto re-ordenado; poe: "
            "producto de expertos; pcnn: Top-K clases x n vecinos por clase "
            "(Fase 12). Por defecto: pcnn con --similarity-engine compression y "
            "poe con comparator_s."
        ),
    )
    rerank.add_argument(
        "--k",
        type=int,
        default=5,
        help="Voto final tras re-ranking (modo sknn).",
    )
    rerank.add_argument(
        "--pcnn-k",
        type=int,
        default=DEFAULT_PCNN_K,
        help="Clases candidatas (Top-K de C) evaluadas por el protocolo PCNN.",
    )
    rerank.add_argument(
        "--pcnn-n",
        type=int,
        default=DEFAULT_PCNN_N,
        help="Vecinos promediados dentro de cada clase candidata (PCNN).",
    )
    rerank.add_argument(
        "--symmetric",
        action="store_true",
        help="Promedia affinity(x1, x2) y affinity(x2, x1) (la cabeza no es simétrica).",
    )
    rerank.add_argument(
        "--pair-batch-size",
        type=int,
        default=64,
        help="Mini-batch de pares evaluados por S.",
    )

    execution = parser.add_argument_group("ejecución")
    execution.add_argument(
        "--device",
        default="auto",
        help="Dispositivo: auto (autodetección cuda -> mps -> cpu), cuda, mps o cpu.",
    )
    execution.add_argument("--seed", type=int, default=0, help="Semilla global.")
    execution.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="Hilos de CPU para torch (0 = no tocar; protege el NAS compartido).",
    )

    output = parser.add_argument_group("salida")
    output.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directorio de artefactos (por defecto "
            f"{DEFAULT_OUTPUT_TEMPLATE.format(stamp='<YYYYmmdd-HHMMSS>')})."
        ),
    )
    output.add_argument(
        "--save-embeddings",
        action="store_true",
        help="Guarda <output-dir>/embeddings.npz (E_train, y_train, E_test, y_test).",
    )
    output.add_argument(
        "--load-embeddings",
        default=None,
        help="Reutiliza un embeddings.npz ya calculado (omite la extracción).",
    )
    output.add_argument(
        "--smoke",
        action="store_true",
        help="Usa S SIN pesos (aleatoria) para validar el pipeline sin checkpoint.",
    )
    return parser


# --------------------------------------------------------------------------- #
# 4. Datos: DataLoaders secuenciales (plan, sección 2.2)
# --------------------------------------------------------------------------- #
def build_inference_datasets(
    data_root: Union[str, Path],
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[
    TephritidaeDataset,
    TephritidaeDataset,
    DataLoader,
    DataLoader,
]:
    """Crea los datasets/DataLoaders de inferencia (``shuffle=False``).

    Sin el muestreador FG-CCDB de la Fase 1 el índice ``i`` del lote coincide con
    ``dataset.samples[i]``: es lo que permite recuperar la imagen del vecino
    ``j`` con ``train_ds[j]`` y pasarla a la comparadora ``S``.

    Parameters
    ----------
    data_root:
        Raíz con ``train/`` y ``test/``.
    batch_size:
        Batch de extracción de embeddings.
    num_workers:
        Workers de los ``DataLoader`` (``0`` al depurar).
    pin_memory:
        ``pin_memory`` de los ``DataLoader``.

    Returns
    -------
    tuple
        ``(train_ds, test_ds, train_loader, test_loader)``.

    Raises
    ------
    FileNotFoundError
        Si faltan ``<data_root>/train`` o ``<data_root>/test``.
    ValueError
        Si el orden de clases de algún split difiere de ``CLASS_NAMES``
        (``af``=0, ``cc``=1): los índices deben ser los del entrenamiento.
    """
    root = Path(data_root).expanduser()
    train_root = root / "train"
    test_root = root / "test"
    for split_root in (train_root, test_root):
        if not split_root.is_dir():
            raise FileNotFoundError(f"No existe el split '{split_root}'.")

    # Preproceso de test: ToTensor + Normalize ImageNet (sin aumento).
    transform = build_transforms(train=False)
    train_ds = TephritidaeDataset(str(train_root), transform=transform)
    test_ds = TephritidaeDataset(str(test_root), transform=transform)

    for name, dataset in (("train", train_ds), ("test", test_ds)):
        if tuple(dataset.classes) != tuple(CLASS_NAMES):
            raise ValueError(
                f"El split {name} tiene clases {list(dataset.classes)}; se "
                f"esperaba {list(CLASS_NAMES)} (af=0, cc=1) para que los "
                "índices coincidan con el clasificador entrenado."
            )

    common = dict(
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
    )
    train_loader = DataLoader(train_ds, **common)
    test_loader = DataLoader(test_ds, **common)

    def _counts(dataset: TephritidaeDataset) -> Dict[str, int]:
        return {
            name: int((dataset.class_array == index).sum())
            for index, name in enumerate(CLASS_NAMES)
        }

    LOGGER.info(
        "Datos: train=%d %s | test=%d %s | batch=%d | workers=%d",
        len(train_ds),
        _counts(train_ds),
        len(test_ds),
        _counts(test_ds),
        int(batch_size),
        int(num_workers),
    )
    return train_ds, test_ds, train_loader, test_loader


# --------------------------------------------------------------------------- #
# 5. Extracción de embeddings (plan, secciones 2.1 y 2.3)
# --------------------------------------------------------------------------- #
def embedding_dim(model: torch.nn.Module) -> int:
    """Dimensión del embedding global ``D = (J + 1) * d`` del clasificador.

    ``base``: ``(3 + 1) * 768 = 3072``; ``pico``: ``(6 + 1) * 96 = 672``.
    """
    return int((int(model.J) + 1) * int(model.embed_dim))


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: Optional[Union[str, torch.device]] = None,
    collect_logits: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Extrae el embedding global de cada imagen y su etiqueta (plan, 2.1).

    El vector es exactamente la entrada de ``Jumbo.forward_head``::

        z   = model.forward_features(img)      # (B, J + 196, d)
        e   = cat([z[:, :J].flatten(1), z[:, J:].mean(dim=1)], dim=1)
        e   = F.normalize(e, p=2, dim=1)       # (B, (J + 1) * d)

    Parameters
    ----------
    model:
        Clasificador :class:`src.models.Jumbo` ya cargado.
    loader:
        ``DataLoader`` **secuencial** (``shuffle=False``).
    device:
        Dispositivo de cómputo (``None`` = el del modelo).
    collect_logits:
        Si es ``True`` devuelve también los *logits* del clasificador. Se
        obtienen con ``model.forward_head(z)`` sobre las mismas características,
        es decir, sin un segundo pase por el backbone (equivale a ``model(x)``
        en modo ``eval``).

    Returns
    -------
    tuple
        ``(E, y)``, o ``(E, y, logits)`` con ``collect_logits=True``; los
        tensores son ``float32``/``int64`` y viven en CPU.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    jumbo_tokens = int(model.J)

    embeddings: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    logits_list: List[torch.Tensor] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        z = model.forward_features(images)
        features = torch.cat(
            [z[:, :jumbo_tokens].flatten(1), z[:, jumbo_tokens:].mean(dim=1)], dim=1
        )
        embeddings.append(F.normalize(features, p=2, dim=1).float().cpu())
        labels.append(targets.reshape(-1).long().cpu())
        if collect_logits:
            logits_list.append(model.forward_head(z).float().cpu())

    E = torch.cat(embeddings, dim=0)
    y = torch.cat(labels, dim=0)
    if not collect_logits:
        return E, y
    return E, y, torch.cat(logits_list, dim=0)


@torch.no_grad()
def classifier_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """*Logits* de ``C`` para todo un split, con forma ``(N, num_classes)``."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    outputs: List[torch.Tensor] = []
    for images, _ in loader:
        outputs.append(model(images.to(device, non_blocking=True)).float().cpu())
    return torch.cat(outputs, dim=0)


def save_embeddings_cache(
    path: Union[str, Path],
    E_train: torch.Tensor,
    y_train: torch.Tensor,
    E_test: torch.Tensor,
    y_test: torch.Tensor,
) -> Path:
    """Guarda ``E_train, y_train, E_test, y_test`` en un ``.npz`` (plan, 2.3)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        E_train=E_train.detach().cpu().numpy(),
        y_train=y_train.detach().cpu().numpy(),
        E_test=E_test.detach().cpu().numpy(),
        y_test=y_test.detach().cpu().numpy(),
    )
    LOGGER.info(
        "Embeddings guardados: %s | E_train=%s | E_test=%s",
        target,
        tuple(E_train.shape),
        tuple(E_test.shape),
    )
    return target


def load_embeddings_cache(
    path: Union[str, Path],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carga un ``embeddings.npz`` previo como tensores de PyTorch.

    Returns
    -------
    tuple
        ``(E_train, y_train, E_test, y_test)``.

    Raises
    ------
    FileNotFoundError
        Si ``path`` no existe.
    KeyError
        Si falta alguna de :data:`EMBEDDING_KEYS`.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el cache de embeddings: '{source}'.")
    data = np.load(source)
    missing = [key for key in EMBEDDING_KEYS if key not in data.files]
    if missing:
        raise KeyError(
            f"El cache '{source}' no tiene las claves {missing}; "
            f"disponibles={sorted(data.files)}."
        )

    def _floats(key: str) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(data[key], dtype=np.float32))

    def _labels(key: str) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(data[key])).long().reshape(-1)

    E_train = _floats("E_train")
    y_train = _labels("y_train")
    E_test = _floats("E_test")
    y_test = _labels("y_test")
    LOGGER.info(
        "Embeddings cargados: %s | E_train=%s | E_test=%s",
        source,
        tuple(E_train.shape),
        tuple(E_test.shape),
    )
    return E_train, y_train, E_test, y_test


# --------------------------------------------------------------------------- #
# 6. Búsqueda k-NN (plan, sección 3)
# --------------------------------------------------------------------------- #
def pairwise_scores(
    E_test: torch.Tensor,
    E_train: torch.Tensor,
    metric: str = "cosine",
) -> torch.Tensor:
    """Matriz de similitud ``(N_test, N_train)``; **mayor = más cercano**.

    ``cosine`` (por defecto) explota que los embeddings ya están normalizados en
    L2, así que el coseno es un producto punto::

        S = E_test @ E_train.T

    ``l2`` calcula la distancia cuadrática ``|e_t|^2 - 2 E_test E_train^T +
    |e_n|^2`` y devuelve ``-D2`` para poder ordenar siempre de forma descendente.

    Parameters
    ----------
    E_test, E_train:
        Embeddings ``(N_test, D)`` y ``(N_train, D)`` (``float32``).
    metric:
        ``"cosine"`` o ``"l2"``.

    Returns
    -------
    torch.Tensor
        ``(N_test, N_train)`` en ``float32``.

    Raises
    ------
    ValueError
        Si ``metric`` no es válida o las dimensiones no coinciden.
    """
    if metric not in VALID_METRICS:
        raise ValueError(
            f"Métrica desconocida: {metric!r}; use una de {list(VALID_METRICS)}."
        )
    if E_test.dim() != 2 or E_train.dim() != 2:
        raise ValueError(
            f"Se esperaban matrices 2-D; E_test={tuple(E_test.shape)}, "
            f"E_train={tuple(E_train.shape)}."
        )
    if E_test.size(1) != E_train.size(1):
        raise ValueError(
            f"Dimensión de embedding inconsistente: {E_test.size(1)} vs "
            f"{E_train.size(1)}."
        )

    E_test = E_test.float()
    E_train = E_train.float()
    if metric == "cosine":
        return E_test @ E_train.t()

    # Distancia L2 cuadrática: monótona respecto de la euclídea.
    d2 = (
        E_test.pow(2).sum(dim=1, keepdim=True)
        - 2.0 * (E_test @ E_train.t())
        + E_train.pow(2).sum(dim=1).unsqueeze(0)
    )
    # ``-D2``: mayor puntuación = vecino más cercano (coherente con el coseno).
    return -d2.clamp_min(0.0)


def blockwise_scores(
    E_test: torch.Tensor,
    E_train: torch.Tensor,
    metric: str = "cosine",
    block_size: int = DEFAULT_SCORE_BLOCK_SIZE,
) -> torch.Tensor:
    """Calcula :func:`pairwise_scores` por bloques de consultas.

    Para ``N_test`` y ``N_train`` grandes la matriz completa no cabe en RAM
    (``N_test * N_train * 4`` bytes); procesar ``block_size`` consultas por vez
    mantiene el pico de memoria acotado y el resultado es idéntico.

    Parameters
    ----------
    E_test, E_train:
        Embeddings ``(N_test, D)`` y ``(N_train, D)``.
    metric:
        ``"cosine"`` o ``"l2"``.
    block_size:
        Consultas por bloque (``<= 0`` desactiva el troceado).

    Returns
    -------
    torch.Tensor
        ``(N_test, N_train)`` con la misma semántica que
        :func:`pairwise_scores` (mayor = más cercano).

    Examples
    --------
    >>> E = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    >>> blockwise_scores(E, E, block_size=1).shape
    torch.Size([2, 2])
    """
    block_size = int(block_size)
    n_test = int(E_test.size(0))
    if block_size <= 0 or n_test <= block_size:
        return pairwise_scores(E_test, E_train, metric=metric)
    chunks = [
        pairwise_scores(E_test[start : start + block_size], E_train, metric=metric)
        for start in range(0, n_test, block_size)
    ]
    return torch.cat(chunks, dim=0)



def rank_neighbors(scores: torch.Tensor, n: int) -> torch.Tensor:
    """Índices de los ``n`` vecinos más similares de cada fila, ordenados.

    Parameters
    ----------
    scores:
        Matriz ``(N_test, N_train)`` de :func:`pairwise_scores`.
    n:
        Número de vecinos a recuperar (se recorta a ``N_train``).

    Returns
    -------
    torch.Tensor
        ``(N_test, n)`` en ``int64``; la columna 0 es el vecino más cercano.
    """
    n = max(1, min(int(n), int(scores.size(1))))
    # ``argsort`` estable: ante empates gana el índice menor, así que la
    # búsqueda es determinista para una misma matriz de similitud.
    order = torch.argsort(scores, dim=1, descending=True, stable=True)
    return order[:, :n].long()


def knn_predict(
    neighbors: torch.Tensor,
    y_train: torch.Tensor,
    k: int,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Voto mayoritario de los ``k`` primeros vecinos de cada muestra de test.

    Los vecinos deben venir **ya ordenados** por similitud (salida de
    :func:`rank_neighbors`). El desempate es determinista: ``argmax`` devuelve la
    clase de índice menor (``af``).

    Parameters
    ----------
    neighbors:
        ``(N_test, N)`` índices de vecinos en el conjunto de entrenamiento.
    y_train:
        ``(N_train,)`` etiquetas del conjunto de entrenamiento.
    k:
        Número de vecinos que votan (se recorta a ``N``).
    num_classes:
        Clases posibles (``2``).

    Returns
    -------
    torch.Tensor
        ``(N_test,)`` predicciones ``int64``.
    """
    k = max(1, min(int(k), int(neighbors.size(1))))
    selected = neighbors[:, :k]
    votes = torch.zeros(
        neighbors.size(0), int(num_classes), dtype=torch.float32
    )
    votes.scatter_add_(
        1, y_train[selected].long(), torch.ones_like(selected, dtype=torch.float32)
    )
    return votes.argmax(dim=1)


def compute_knn_accuracy(
    neighbors: torch.Tensor,
    y_train: torch.Tensor,
    y_test: torch.Tensor,
    k_values: Sequence[int],
    num_classes: int = NUM_CLASSES,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Dict[str, Optional[float]]]]:
    """Acc1 (``%``) por cada ``K`` y *recall* ``af``/``cc`` de cada ``K``.

    Returns
    -------
    tuple
        ``(overall, per_class)`` con ``overall = {"K1": acc1, ...}`` y
        ``per_class = {"K1": {"acc_af": ..., "acc_cc": ...}, ...}``.
    """
    overall: Dict[str, Optional[float]] = {}
    per_class: Dict[str, Dict[str, Optional[float]]] = {}
    for k in k_values:
        predictions = knn_predict(neighbors, y_train, k, num_classes=num_classes)
        report = classification_metrics(predictions, y_test)
        key = f"K{int(k)}"
        overall[key] = report["acc1"]
        per_class[key] = _accuracy_by_class(report)
        LOGGER.info(
            "k-NN %s: acc1=%s | acc_af=%s | acc_cc=%s",
            key,
            _fmt_pct(report["acc1"]),
            _fmt_pct(report.get("acc_af")),
            _fmt_pct(report.get("acc_cc")),
        )
    return overall, per_class


# --------------------------------------------------------------------------- #
# 7. Red comparadora S y re-ranking (plan, sección 4)
# --------------------------------------------------------------------------- #
def load_comparator_checkpoint(
    path: Union[str, Path],
    comparator: torch.nn.Module,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Carga el checkpoint de ``S`` (formato de la sección 6 del plan).

    Acepta tanto el diccionario de entrenamiento ``{"epoch",
    "model_state_dict", "best_metric", "monitor", "config", "history"}`` como un
    ``state_dict`` crudo.

    Parameters
    ----------
    path:
        Fichero ``.pt`` con los pesos de :class:`src.comparator.CrossViTComparator`.
    comparator:
        Instancia destino (se carga en sitio).
    device:
        Dispositivo para ``map_location`` (``None`` = CPU).

    Returns
    -------
    dict
        ``{"path", "epoch", "best_metric", "monitor", "config"}``.

    Raises
    ------
    FileNotFoundError
        Si ``path`` no existe.
    KeyError
        Si el fichero no contiene un ``state_dict`` compatible con ``S``.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el checkpoint de S: '{source}'.")

    map_location: Union[str, torch.device] = (
        "cpu" if device is None else torch.device(device)
    )
    payload = torch.load(source, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise KeyError(
            f"'{source}' no contiene un diccionario de pesos "
            f"(tipo={type(payload).__name__})."
        )

    metadata: Dict[str, Any] = {
        "path": str(source),
        "epoch": None,
        "best_metric": None,
        "monitor": None,
        "config": {},
    }
    if "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        metadata.update(
            {
                "epoch": payload.get("epoch"),
                "best_metric": payload.get("best_metric"),
                "monitor": payload.get("monitor"),
                "config": payload.get("config") or {},
            }
        )
    else:
        state_dict = payload

    try:
        comparator.load_state_dict(state_dict)
    except (RuntimeError, TypeError) as exc:
        raise KeyError(
            f"Los pesos de '{source}' no encajan en la red S construida: {exc}. "
            "Revise --size, --comparator-hidden, --cross-attn-depth, "
            "--cross-attn-heads y --cross-attn-dim-head."
        ) from exc

    LOGGER.info(
        "Checkpoint de S cargado: %s | epoch=%s | best %s=%s",
        source,
        metadata["epoch"],
        metadata["monitor"] or "n/a",
        "n/a"
        if metadata["best_metric"] is None
        else f"{float(metadata['best_metric']):.4f}",
    )
    return metadata


@torch.no_grad()
def pairwise_affinity(
    comparator: torch.nn.Module,
    x1: torch.Tensor,
    x2: torch.Tensor,
    symmetric: bool = False,
) -> torch.Tensor:
    """Afinidad ``P(misma clase)`` de los pares alineados ``(x1[k], x2[k])``.

    Parameters
    ----------
    comparator:
        Red ``S`` en modo ``eval``.
    x1:
        Imágenes de consulta ``(n, 3, H, W)``.
    x2:
        Imágenes vecinas ``(n, 3, H, W)``.
    symmetric:
        Si es ``True`` promedia ``affinity(x1, x2)`` y ``affinity(x2, x1)``: la
        cabeza concatena ``[v1, v2]`` en orden fijo y no es simétrica
        (plan Fase 3, sección 4).

    Returns
    -------
    torch.Tensor
        ``(n,)`` en ``float32`` (CPU) dentro de ``[0, 1]``.
    """
    affinity = comparator.affinity(x1, x2)
    if symmetric:
        affinity = 0.5 * (affinity + comparator.affinity(x2, x1))
    return affinity.float().cpu()


@torch.no_grad()
def score_candidates(
    comparator: torch.nn.Module,
    test_dataset: TephritidaeDataset,
    train_dataset: TephritidaeDataset,
    neighbors: torch.Tensor,
    device: Optional[Union[str, torch.device]] = None,
    pair_batch_size: int = 64,
    symmetric: bool = False,
    log_every: int = 0,
) -> torch.Tensor:
    """Evalúa con ``S`` los pares ``(imagen de test i, vecino top-N j)``.

    Sólo se puntúan los ``N`` vecinos recuperados por el backbone (no los
    ``198 x 680`` pares exhaustivos). Las imágenes se materializan indexando los
    datasets: ``test_dataset[i][0]`` y ``train_dataset[j][0]``.

    Parameters
    ----------
    comparator:
        Red ``S`` (Fase 3).
    test_dataset, train_dataset:
        ``TephritidaeDataset`` con el preproceso de test (determinista).
    neighbors:
        ``(N_test, N)`` índices de vecinos de :func:`rank_neighbors`.
    device:
        Dispositivo de cómputo (``None`` = el del comparador).
    pair_batch_size:
        Pares por mini-batch de ``S``.
    symmetric:
        Promedia ``affinity(x1, x2)`` y ``affinity(x2, x1)``.
    log_every:
        Cada cuántas consultas se registra el progreso (``0`` = automático).

    Returns
    -------
    torch.Tensor
        ``(N_test, N)`` afinidades en ``[0, 1]`` (CPU).
    """
    comparator.eval()
    if device is None:
        device = next(comparator.parameters()).device
    device = torch.device(device)

    n_test, n_candidates = int(neighbors.size(0)), int(neighbors.size(1))
    pair_batch_size = max(1, int(pair_batch_size))
    if log_every <= 0:
        log_every = max(1, n_test // 10)

    affinities = torch.zeros(n_test, n_candidates, dtype=torch.float32)
    for index in range(n_test):
        query, _ = test_dataset[index]
        x1 = query.unsqueeze(0).to(device)
        row_ids = [int(j) for j in neighbors[index].tolist()]

        row_scores: List[torch.Tensor] = []
        for start in range(0, n_candidates, pair_batch_size):
            chunk = row_ids[start : start + pair_batch_size]
            x2 = torch.stack([train_dataset[j][0] for j in chunk]).to(device)
            x1_batch = x1.repeat(len(chunk), 1, 1, 1)
            row_scores.append(pairwise_affinity(comparator, x1_batch, x2, symmetric))
        affinities[index] = torch.cat(row_scores, dim=0)

        if (index + 1) % log_every == 0 or index + 1 == n_test:
            LOGGER.info("  S: %d/%d consultas puntuadas", index + 1, n_test)
    return affinities


def rerank_sknn(
    neighbors: torch.Tensor,
    affinities: torch.Tensor,
    y_train: torch.Tensor,
    k: int,
    num_classes: int = NUM_CLASSES,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Re-ordena los vecinos por afinidad y vota entre los ``k`` mejores.

    Equivale a (plan, sección 4.3)::

        order = argsort(-affinity)[:k]
        pred  = argmax(bincount(y_train[topN[order]]))

    Returns
    -------
    tuple
        ``(pred, conf)``: predicción ``(N_test,)`` y confianza en ``[0, 1]``,
        definida como la fracción de votos de la clase ganadora entre los ``k``
        vecinos re-ordenados.
    """
    k = max(1, min(int(k), int(neighbors.size(1))))
    order = torch.argsort(affinities, dim=1, descending=True, stable=True)[:, :k]
    reranked = neighbors.gather(1, order)

    votes = torch.zeros(neighbors.size(0), int(num_classes), dtype=torch.float32)
    votes.scatter_add_(
        1, y_train[reranked].long(), torch.ones_like(reranked, dtype=torch.float32)
    )
    predictions = votes.argmax(dim=1)
    winning = votes.gather(1, predictions.unsqueeze(1)).squeeze(1)
    confidence = winning / votes.sum(dim=1).clamp(min=1.0)
    return predictions, confidence


def rerank_poe(
    probabilities: torch.Tensor,
    neighbors: torch.Tensor,
    affinities: torch.Tensor,
    y_train: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    neutral_affinity: float = NEUTRAL_AFFINITY,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """**Producto de Expertos**: confianza de ``C`` x evidencia de los vecinos.

    Para cada muestra de test y cada clase ``c`` (plan, sección 4.3)::

        a_c  = media(affinity[j] para j en topN con y_train[j] == c)  # 0.5 si vacío
        s_c  = P_C(c) * a_c
        pred = argmax_c s_c ;  conf = s_pred / sum_c s_c

    Parameters
    ----------
    probabilities:
        ``(N_test, num_classes)`` softmax del clasificador ``C``.
    neighbors:
        ``(N_test, N)`` índices de vecinos.
    affinities:
        ``(N_test, N)`` afinidades de ``S`` en ``[0, 1]``.
    y_train:
        ``(N_train,)`` etiquetas del conjunto de entrenamiento.
    num_classes:
        Número de clases (``2``).
    neutral_affinity:
        Afinidad agregada cuando la clase no tiene vecinos en el top-N.

    Returns
    -------
    tuple
        ``(pred, conf)`` con forma ``(N_test,)``; ``conf`` en ``[0, 1]``
        (``0.0`` si todos los ``s_c`` son cero).
    """
    y_candidates = y_train[neighbors.long()]  # (N_test, N)
    one_hot = F.one_hot(y_candidates, int(num_classes)).float()  # (N_test, N, C)
    counts = one_hot.sum(dim=1)  # (N_test, C)
    affinity_sum = (one_hot * affinities.unsqueeze(-1)).sum(dim=1)  # (N_test, C)
    aggregated = torch.where(
        counts > 0,
        affinity_sum / counts.clamp(min=1.0),
        torch.full_like(affinity_sum, float(neutral_affinity)),
    )

    scores = probabilities.float() * aggregated  # (N_test, C)
    predictions = scores.argmax(dim=1)
    total = scores.sum(dim=1)
    winning = scores.gather(1, predictions.unsqueeze(1)).squeeze(1)
    confidence = torch.where(
        total > 0, winning / total.clamp(min=1e-12), torch.zeros_like(winning)
    )
    return predictions, confidence


# --------------------------------------------------------------------------- #
# 8. Motor de similitud y protocolo PCNN (plan Fase 12, secciones 0-3)
# --------------------------------------------------------------------------- #
class ClassKnnIndex:
    """Vecinos más cercanos **dentro de una clase** (protocolo PCNN).

    Interfaz común de los backends ``exact`` (producto matricial de ``torch``) y
    ``faiss`` (``IndexFlatIP``/``IndexFlatL2`` por clase) seleccionables con
    ``--knn-backend``. Cada clase se indexa por separado porque PCNN busca los
    ``n`` vecinos *de la clase candidata*, no de la galería completa.

    Attributes
    ----------
    backend: str
        ``"exact"`` o ``"faiss"``.
    metric: str
        ``"cosine"`` o ``"l2"`` (en el espacio de embeddings).
    classes: tuple[int, ...]
        Clases presentes en el conjunto de entrenamiento, ordenadas.
    embedding_dim: int
        Dimensión ``D`` de los embeddings indexados.

    Examples
    --------
    >>> E = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    >>> index = ExactClassKnnIndex(E, torch.tensor([0, 0, 1]), metric="cosine")
    >>> ids, scores = index.search(torch.tensor([[1.0, 0.0]]), 0, 1)
    >>> int(ids[0, 0]), round(float(scores[0, 0]), 3)
    (0, 1.0)
    """

    #: Identificador del backend (lo sobreescriben las subclases).
    backend = "exact"

    def __init__(
        self,
        E_train: torch.Tensor,
        y_train: torch.Tensor,
        metric: str = "cosine",
    ) -> None:
        if metric not in VALID_METRICS:
            raise ValueError(
                f"Métrica desconocida: {metric!r}; use una de {list(VALID_METRICS)}."
            )
        train = torch.as_tensor(E_train).detach().float().cpu()
        labels = torch.as_tensor(y_train).detach().reshape(-1).long().cpu()
        if train.dim() != 2:
            raise ValueError(
                "Se esperaba una matriz 2-D de embeddings; se recibió "
                f"{tuple(train.shape)}."
            )
        if train.size(0) != labels.numel():
            raise ValueError(
                f"Desajuste: {train.size(0)} embeddings frente a "
                f"{labels.numel()} etiquetas."
            )

        self.metric: str = str(metric)
        self.embedding_dim: int = int(train.size(1))
        self.classes: Tuple[int, ...] = tuple(
            sorted({int(value) for value in labels.tolist()})
        )
        self._global_ids: Dict[int, torch.Tensor] = {}
        self._matrices: Dict[int, torch.Tensor] = {}
        for class_id in self.classes:
            mask = labels == class_id
            matrix = train[mask]
            if self.metric == "cosine":
                # ``extract_embeddings`` ya normaliza; se repite por robustez
                # (normalizar dos veces es idempotente y aquí ocurre una vez).
                matrix = F.normalize(matrix, p=2, dim=1)
            self._matrices[class_id] = matrix
            self._global_ids[class_id] = torch.nonzero(
                mask, as_tuple=False
            ).reshape(-1).long()

    # -- información del índice ------------------------------------------- #
    def class_counts(self) -> Dict[int, int]:
        """``{clase: nº de muestras de train}`` de la galería indexada."""
        return {
            int(class_id): int(matrix.size(0))
            for class_id, matrix in self._matrices.items()
        }

    @property
    def min_class_size(self) -> int:
        """Tamaño de la clase menos poblada (cota de ``--pcnn-n``)."""
        counts = self.class_counts()
        return min(counts.values()) if counts else 0

    def __len__(self) -> int:
        return int(sum(self.class_counts().values()))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(backend={self.backend!r}, "
            f"metric={self.metric!r}, classes={list(self.classes)}, "
            f"counts={self.class_counts()})"
        )

    # -- búsqueda ---------------------------------------------------------- #
    def _scores(self, queries: torch.Tensor, class_id: int) -> torch.Tensor:
        """Similitud ``(N_queries, N_clase)`` con la clase (mayor = mejor)."""
        queries = torch.as_tensor(queries).detach().float().cpu()
        if queries.dim() != 2 or queries.size(1) != self.embedding_dim:
            raise ValueError(
                f"Consultas con forma {tuple(queries.shape)}; se esperaba "
                f"(N, {self.embedding_dim})."
            )
        if class_id not in self._matrices:
            raise KeyError(
                f"La clase {class_id} no está en el índice "
                f"(clases: {list(self.classes)})."
            )
        matrix = self._matrices[class_id]
        if self.metric == "cosine":
            return F.normalize(queries, p=2, dim=1) @ matrix.t()
        d2 = (
            queries.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * (queries @ matrix.t())
            + matrix.pow(2).sum(dim=1).unsqueeze(0)
        )
        return -d2.clamp_min(0.0)

    def search(
        self,
        queries: torch.Tensor,
        class_id: int,
        n: int = DEFAULT_PCNN_N,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Los ``n`` vecinos de ``class_id`` más parecidos a cada consulta.

        Parameters
        ----------
        queries:
            Embeddings de consulta ``(N, D)`` (``(D,)`` cuenta como 1 consulta).
        class_id:
            Clase candidata cuyas muestras compiten.
        n:
            Vecinos por consulta (se recorta al tamaño de la clase).

        Returns
        -------
        tuple
            ``(ids, scores)`` con forma ``(N, n_eff)``; ``ids`` son índices
            **globales** en el conjunto de entrenamiento (``int64``) y
            ``scores`` la similitud (``float32``, mayor = más cercano).
        """
        queries = torch.as_tensor(queries).detach().float().cpu()
        if queries.dim() == 1:
            queries = queries.unsqueeze(0)
        scores = self._scores(queries, int(class_id))
        n_effective = max(1, min(int(n), int(scores.size(1))))
        values, positions = torch.topk(
            scores, n_effective, dim=1, largest=True, sorted=True
        )
        return self._global_ids[int(class_id)][positions.long()], values.float()


class ExactClassKnnIndex(ClassKnnIndex):
    """Backend ``exact``: fuerza bruta con ``matmul`` de ``torch`` (sin faiss)."""

    backend = "exact"


class FaissClassKnnIndex(ClassKnnIndex):
    """Backend ``faiss``: un ``IndexFlat`` por clase (dependencia opcional).

    Con ``cosine`` se usa ``IndexFlatIP`` sobre vectores normalizados (producto
    interno = coseno) y con ``l2`` ``IndexFlatL2`` (las distancias se devuelven
    negadas para mantener "mayor = más cercano").

    Raises
    ------
    ImportError
        Si ``faiss`` no está instalado (lo captura :func:`build_class_index`).
    """

    backend = "faiss"

    def __init__(
        self,
        E_train: torch.Tensor,
        y_train: torch.Tensor,
        metric: str = "cosine",
    ) -> None:
        super().__init__(E_train, y_train, metric=metric)
        import faiss  # import perezoso: dependencia opcional (faiss-cpu)

        self._faiss = faiss
        index_class = (
            faiss.IndexFlatIP if self.metric == "cosine" else faiss.IndexFlatL2
        )
        self._indexes: Dict[int, Any] = {}
        for class_id, matrix in self._matrices.items():
            index = index_class(self.embedding_dim)
            index.add(np.ascontiguousarray(matrix.numpy(), dtype=np.float32))
            self._indexes[class_id] = index

    def search(
        self,
        queries: torch.Tensor,
        class_id: int,
        n: int = DEFAULT_PCNN_N,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Igual que :meth:`ClassKnnIndex.search` pero con el índice de faiss."""
        queries = torch.as_tensor(queries).detach().float().cpu()
        if queries.dim() == 1:
            queries = queries.unsqueeze(0)
        class_id = int(class_id)
        if class_id not in self._indexes:
            raise KeyError(
                f"La clase {class_id} no está en el índice "
                f"(clases: {list(self.classes)})."
            )
        payload = np.ascontiguousarray(queries.numpy(), dtype=np.float32)
        if self.metric == "cosine":
            norms = np.linalg.norm(payload, axis=1, keepdims=True)
            payload = payload / np.clip(norms, 1e-12, None)
        n_effective = max(1, min(int(n), int(self._indexes[class_id].ntotal)))
        distances, positions = self._indexes[class_id].search(payload, n_effective)
        values = torch.from_numpy(np.asarray(distances, dtype=np.float32))
        ids = torch.from_numpy(np.asarray(positions, dtype=np.int64))
        if self.metric == "l2":
            values = -values
        return self._global_ids[class_id][ids], values


def build_class_index(
    backend: str = "auto",
    E_train: Optional[torch.Tensor] = None,
    y_train: Optional[torch.Tensor] = None,
    metric: str = "cosine",
) -> ClassKnnIndex:
    """Crea el índice de vecinos por clase según ``--knn-backend``.

    Parameters
    ----------
    backend:
        ``"auto"`` (faiss si está instalado, si no ``exact``), ``"exact"`` o
        ``"faiss"``.
    E_train, y_train:
        Embeddings ``(N_train, D)`` y etiquetas ``(N_train,)`` de entrenamiento.
    metric:
        ``"cosine"`` o ``"l2"``.

    Returns
    -------
    ClassKnnIndex
        Instancia de :class:`ExactClassKnnIndex` o :class:`FaissClassKnnIndex`.

    Raises
    ------
    ValueError
        Si ``backend``/``metric`` no son válidos.
    SystemExit
        Si se pidió ``faiss`` explícitamente y el paquete no está instalado.

    Examples
    --------
    >>> E = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    >>> build_class_index("exact", E, torch.tensor([0, 1])).backend
    'exact'
    """
    if E_train is None or y_train is None:
        raise ValueError("build_class_index necesita E_train e y_train.")
    key = str(backend).strip().lower()
    if key not in VALID_KNN_BACKENDS:
        raise ValueError(
            f"Backend desconocido: {backend!r}; use {list(VALID_KNN_BACKENDS)}."
        )
    if key == "exact":
        return ExactClassKnnIndex(E_train, y_train, metric=metric)
    if key == "faiss":
        try:
            return FaissClassKnnIndex(E_train, y_train, metric=metric)
        except ImportError as exc:
            raise SystemExit(
                "[error] --knn-backend faiss requiere 'faiss-cpu' "
                "(env/bin/pip install faiss-cpu). Use 'auto' o 'exact', que no "
                "necesitan dependencias extra."
            ) from exc
    try:
        return FaissClassKnnIndex(E_train, y_train, metric=metric)
    except ImportError:
        LOGGER.info(
            "faiss no está instalado: --knn-backend auto usa la búsqueda "
            "exacta de torch."
        )
        return ExactClassKnnIndex(E_train, y_train, metric=metric)


def calibration_pairs_knn(
    index: ClassKnnIndex,
    E_train: torch.Tensor,
    y_train: torch.Tensor,
    n_neighbors: int = DEFAULT_PCNN_N,
    max_samples: int = DEFAULT_CALIBRATE_SAMPLES,
    seed: int = 0,
) -> List[Tuple[int, int]]:
    """Pares ``(consulta, vecino)`` **reales** del régimen local (Fase 14).

    Para ``--calibrate-tau knn``: se muestrean ``max_samples`` muestras de
    *train*, se buscan sus ``n_neighbors`` vecinos más cercanos **dentro de su
    propia clase** en el índice de :func:`build_class_index` (el mismo que usa
    el protocolo PCNN, así que el régimen es idéntico) y se devuelven los pares
    ``(índice de la consulta, índice del vecino)``. La propia consulta se
    excluye de la lista de vecinos: calibrar contra uno mismo mediría
    ``ncd(x, x)``, que no vale ``0`` y sesgaría ``d_ref``.

    Parameters
    ----------
    index:
        Índice por clase (:class:`ExactClassKnnIndex` o
        :class:`FaissClassKnnIndex`).
    E_train, y_train:
        Embeddings ``(N_train, D)`` y etiquetas ``(N_train,)`` de *train*.
    n_neighbors:
        Vecinos por consulta (``>= 1``); se pide uno más al índice para poder
        descartar la propia consulta.
    max_samples:
        Consultas muestreadas (``>= 1``).
    seed:
        Semilla del muestreo (determinista).

    Returns
    -------
    list[tuple[int, int]]
        Pares ``(consulta, vecino)`` en índices **globales** de *train*,
        ordenados y sin repetir.

    Examples
    --------
    >>> E = torch.nn.functional.normalize(
    ...     torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]), dim=1
    ... )
    >>> y = torch.tensor([0, 0, 1, 1])
    >>> pairs = calibration_pairs_knn(
    ...     build_class_index("exact", E, y), E, y, n_neighbors=1, max_samples=4
    ... )
    >>> len(pairs), all(left != right for left, right in pairs)
    (4, True)
    """
    labels = torch.as_tensor(y_train).detach().reshape(-1).long().cpu()
    total = int(labels.numel())
    if total == 0 or index.min_class_size == 0:
        return []
    take = max(1, min(int(max_samples), total))
    rng = np.random.default_rng(int(seed))
    sampled = np.sort(rng.choice(total, size=take, replace=False))
    wanted = max(1, min(int(n_neighbors) + 1, index.min_class_size))
    features = torch.as_tensor(E_train, dtype=torch.float32).cpu()

    found: List[Tuple[int, int]] = []
    for class_id in sorted({int(labels[int(position)]) for position in sampled}):
        members = sampled[labels[sampled].numpy() == int(class_id)]
        if members.size == 0:
            continue
        queries = features[torch.as_tensor(members, dtype=torch.long)]
        ids, _ = index.search(queries, int(class_id), wanted)
        for row, query_id in enumerate(members.tolist()):
            neighbors = [
                int(value)
                for value in ids[row].tolist()
                if int(value) != int(query_id)
            ][: max(1, int(n_neighbors))]
            found.extend((int(query_id), neighbor) for neighbor in neighbors)
    return sorted(dict.fromkeys(found))


def calibrate_compression_tau(
    args: argparse.Namespace,
    scorer: CompressionScorer,
    E_train: torch.Tensor,
    y_train: torch.Tensor,
    knn_metric: str = "cosine",
) -> Optional[Dict[str, Any]]:
    """Ajusta ``tau`` según ``--calibrate-tau`` antes de evaluar (Fase 14).

    Implementa la sección 3 de ``cline_docs/plan_fase14.md``:

    ``none``
        No toca nada (por defecto): ``tau`` queda en ``--affinity-tau``.
    ``random``
        :meth:`CompressionScorer.calibrate_tau` sobre las cadenas de *train*
        (pares aleatorios, el protocolo de la Fase 13).
    ``knn``
        :meth:`CompressionScorer.calibrate_tau_from_pairs` sobre los pares
        ``(consulta, vecino de su clase)`` de :func:`calibration_pairs_knn`:
        calibra en el régimen **local** que realmente evalúa el PCNN.

    Parameters
    ----------
    args:
        ``argparse.Namespace`` con ``calibrate_tau``, ``calibrate_percentile``,
        ``calibrate_target``, ``calibrate_samples``, ``calibrate_neighbors``
        (``None`` = ``--pcnn-n``), ``knn_backend``, ``pcnn_n`` y ``seed``.
    scorer:
        Motor de compresión con el categorizador **ya ajustado**.
    E_train, y_train:
        Embeddings y etiquetas de *train* (base de la calibración).
    knn_metric:
        Similitud del índice de vecinos (``cosine``/``l2``).

    Returns
    -------
    dict | None
        Registro de la calibración (``tau_calibration`` + ``mode``) o ``None``
        con ``--calibrate-tau none``.

    Raises
    ------
    ValueError
        Si el modo no está en :data:`VALID_CALIBRATION_MODES`.
    RuntimeError
        Si el categorizador del motor no está ajustado (no se pueden
        discretizar los embeddings).

    Examples
    --------
    >>> scorer = CompressionScorer("zstd", "ncd")
    >>> args = argparse.Namespace(calibrate_tau="none")
    >>> calibrate_compression_tau(
    ...     args, scorer, torch.randn(4, 8), torch.tensor([0, 0, 1, 1])
    ... ) is None
    True
    """
    mode = str(getattr(args, "calibrate_tau", "none") or "none").strip().lower()
    if mode not in VALID_CALIBRATION_MODES:
        raise ValueError(
            f"--calibrate-tau desconocido: {mode!r}; use "
            f"{list(VALID_CALIBRATION_MODES)}."
        )
    if mode == "none":
        return None
    if not scorer.categorizer.fitted:
        raise RuntimeError(
            "El categorizador del motor no está ajustado: no se pueden "
            "discretizar los embeddings de train para calibrar tau."
        )

    percentile = float(
        getattr(args, "calibrate_percentile", DEFAULT_CALIBRATE_PERCENTILE)
    )
    target = float(getattr(args, "calibrate_target", DEFAULT_CALIBRATE_TARGET))
    max_samples = int(getattr(args, "calibrate_samples", DEFAULT_CALIBRATE_SAMPLES))
    seed = int(getattr(args, "seed", 0))
    strings = scorer.encode(E_train)

    if mode == "random":
        scorer.calibrate_tau(
            strings,
            percentile=percentile,
            max_samples=max_samples,
            target_affinity=target,
            seed=seed,
        )
    else:
        neighbors = getattr(args, "calibrate_neighbors", None)
        neighbors = int(args.pcnn_n) if neighbors is None else int(neighbors)
        index = build_class_index(
            str(getattr(args, "knn_backend", "auto")),
            E_train,
            y_train,
            metric=knn_metric,
        )
        pairs = calibration_pairs_knn(
            index,
            E_train,
            y_train,
            n_neighbors=max(1, neighbors),
            max_samples=max_samples,
            seed=seed,
        )
        scorer.calibrate_tau_from_pairs(
            [(strings[left], strings[right]) for left, right in pairs],
            percentile=percentile,
            target_affinity=target,
            source="knn",
        )
        LOGGER.info(
            "Calibración knn: %d pares (consulta, vecino de su clase) de %d "
            "consultas de train | backend=%s",
            len(pairs),
            min(max_samples, int(torch.as_tensor(y_train).numel())),
            index.backend,
        )

    record = dict(scorer.tau_calibration or {})
    record["mode"] = mode
    reference = record.get("distance_reference")
    LOGGER.info(
        "tau calibrado (%s): %.4f -> %.4f | d_ref=%s | afinidad objetivo=%.3f",
        mode,
        float(record.get("previous_tau", scorer.tau)),
        float(scorer.tau),
        "n/a" if reference is None else f"{float(reference):.4f}",
        target,
    )
    return record


def compression_payload(
    scorer: CompressionScorer,
    args: argparse.Namespace,
    similarity_engine: str,
    rerank_mode: str,
    pcnn_section: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Contenido de ``compression.json`` con el **mapeo de afinidad** explícito.

    Documenta la Fase 14 en el artefacto: ``affinity_mapping``, ``tau`` efectivo
    y el bloque ``calibration`` (modo, percentil, afinidad objetivo, muestras y
    vecinos usados) junto al diagnóstico crudo de
    :attr:`CompressionScorer.tau_calibration`.
    ``scripts/evaluate_experiments.py`` lee ``affinity_mapping`` y
    ``tau_calibration`` de este mismo fichero.

    Parameters
    ----------
    scorer:
        Motor de compresión ya usado en la evaluación.
    args:
        ``argparse.Namespace`` con los flags ``--calibrate-*``.
    similarity_engine, rerank_mode:
        Motor y modo de re-ranking efectivos.
    pcnn_section:
        Bloque de trazabilidad del PCNN (``metrics.json``), si lo hay.

    Returns
    -------
    dict
        Diccionario listo para ``json.dumps`` (sin ``NaN``/``inf``).

    Examples
    --------
    >>> scorer = CompressionScorer("zstd", "ncd", affinity_mapping="linear")
    >>> args = argparse.Namespace(calibrate_tau="none")
    >>> payload = compression_payload(scorer, args, "compression", "pcnn")
    >>> payload["affinity_mapping"], payload["calibration"]["mode"]
    ('linear', 'none')
    """
    calibration = dict(scorer.tau_calibration or {})
    mode = str(getattr(args, "calibrate_tau", "none"))
    neighbors = getattr(args, "calibrate_neighbors", None)
    if neighbors is None and mode == "knn":
        # ``--calibrate-neighbors`` vacío toma el valor de ``--pcnn-n``.
        neighbors = getattr(args, "pcnn_n", None)
    return {
        "phase": 14,
        "similarity_engine": str(similarity_engine),
        "rerank_mode": str(rerank_mode),
        "compressor": scorer.compressor_name,
        "metric": scorer.metric,
        "affinity_mapping": scorer.affinity_mapping,
        "tau": float(scorer.tau),
        "tau_calibration": calibration or {"applied": False, "source": "none"},
        "calibration": {
            "mode": mode,
            "applied": bool(calibration.get("applied")),
            "source": calibration.get("source", "none"),
            "percentile": float(
                getattr(args, "calibrate_percentile", DEFAULT_CALIBRATE_PERCENTILE)
            ),
            "target_affinity": float(
                getattr(args, "calibrate_target", DEFAULT_CALIBRATE_TARGET)
            ),
            "max_samples": int(
                getattr(args, "calibrate_samples", DEFAULT_CALIBRATE_SAMPLES)
            ),
            "n_neighbors": None if neighbors is None else int(neighbors),
        },
        "scorer": scorer.to_dict(include_train_lengths=True),
        "cache": scorer.cache_stats(),
        "categorizer": scorer.categorizer.to_dict(),
        "pcnn": pcnn_section or {},
    }


def pcnn_candidate_classes(
    probabilities: torch.Tensor,
    k: int = DEFAULT_PCNN_K,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-``k`` clases de ``C`` y sus probabilidades (plan Fase 12, sección 3).

    Parameters
    ----------
    probabilities:
        ``(N_test, num_classes)`` softmax del clasificador.
    k:
        Clases candidatas por muestra (se recorta a ``num_classes``).

    Returns
    -------
    tuple
        ``(class_ids, class_probabilities)``, ambas ``(N_test, k)``, ordenadas de
        mayor a menor probabilidad.

    Examples
    --------
    >>> probs = torch.tensor([[0.7, 0.3], [0.2, 0.8]])
    >>> classes, top = pcnn_candidate_classes(probs, 1)
    >>> classes.reshape(-1).tolist(), [round(v, 1) for v in top.reshape(-1).tolist()]
    ([0, 1], [0.7, 0.8])
    """
    probabilities = torch.as_tensor(probabilities).detach().float().cpu()
    if probabilities.dim() != 2:
        raise ValueError(
            f"Se esperaba (N, num_classes); se recibió "
            f"{tuple(probabilities.shape)}."
        )
    k = max(1, min(int(k), int(probabilities.size(1))))
    top = torch.topk(probabilities, k, dim=1, largest=True, sorted=True)
    return top.indices.long(), top.values.float()






def pcnn_neighbors(
    index: ClassKnnIndex,
    E_test: torch.Tensor,
    class_ids: torch.Tensor,
    n: int = DEFAULT_PCNN_N,
    log_every: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Recupera ``n`` vecinos **de cada clase candidata** (plan Fase 12, §3).

    Para cada imagen de test y cada una de las ``K`` clases candidatas se buscan
    sus ``n`` muestras de entrenamiento más cercanas en el espacio de
    *embeddings*, restringiendo la comparación a esa clase (máscara por
    etiqueta). ``n`` se recorta al tamaño de la clase menos poblada.

    Parameters
    ----------
    index:
        Índice devuelto por :func:`build_class_index`.
    E_test:
        Embeddings de consulta ``(N_test, D)``.
    class_ids:
        ``(N_test, K)`` clases candidatas de :func:`pcnn_candidate_classes`.
    n:
        Vecinos por clase.
    log_every:
        Cada cuántas clases se registra el progreso (``0`` = automático).

    Returns
    -------
    tuple
        ``(neighbors, scores)`` con forma ``(N_test, K, n)``: índices globales en
        train (``int64``) y similitudes (``float32``).

    Raises
    ------
    ValueError
        Si las formas no encajan o ``class_ids`` está vacío.
    """
    E_test = torch.as_tensor(E_test).detach().float().cpu()
    class_ids = torch.as_tensor(class_ids).detach().long().cpu()
    if class_ids.dim() != 2:
        raise ValueError(
            f"class_ids debe ser (N_test, K); se recibió {tuple(class_ids.shape)}."
        )
    if E_test.dim() != 2 or E_test.size(0) != class_ids.size(0):
        raise ValueError(
            f"E_test {tuple(E_test.shape)} no encaja con class_ids "
            f"{tuple(class_ids.shape)}."
        )

    n_test, k_classes = int(class_ids.size(0)), int(class_ids.size(1))
    n_effective = max(1, min(int(n), int(index.min_class_size)))
    if n_effective < int(n):
        LOGGER.warning(
            "--pcnn-n=%d recortado a %d (la clase menor tiene %d muestras).",
            int(n),
            n_effective,
            int(index.min_class_size),
        )
    if log_every <= 0:
        log_every = max(1, k_classes)

    neighbors = torch.zeros(n_test, k_classes, n_effective, dtype=torch.int64)
    scores = torch.zeros(n_test, k_classes, n_effective, dtype=torch.float32)
    for slot in range(k_classes):
        column = class_ids[:, slot]
        for class_id in torch.unique(column).tolist():
            rows = torch.nonzero(column == int(class_id), as_tuple=False).reshape(-1)
            ids, values = index.search(E_test[rows], int(class_id), n_effective)
            neighbors[rows, slot, : ids.size(1)] = ids
            scores[rows, slot, : values.size(1)] = values
        if (slot + 1) % log_every == 0 or slot + 1 == k_classes:
            LOGGER.info(
                "  PCNN: clase candidata %d/%d indexada (%d consultas)",
                slot + 1,
                k_classes,
                n_test,
            )
    return neighbors, scores



# --------------------------------------------------------------------------- #
# 9. Artefactos: config.json / metrics.json / predictions.json (plan, §7)
# --------------------------------------------------------------------------- #
def build_predictions_payload(
    test_dataset: TephritidaeDataset,
    y_test: torch.Tensor,
    pred_classifier: torch.Tensor,
    conf_classifier: torch.Tensor,
    neighbors: torch.Tensor,
    affinities: Optional[torch.Tensor] = None,
    pred_rerank: Optional[torch.Tensor] = None,
    conf_rerank: Optional[torch.Tensor] = None,
    y_train: Optional[torch.Tensor] = None,
    pcnn: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Construye el contenido de ``predictions.json`` (una entrada por muestra).

    Cada entrada lleva ``index``, ``path``, ``gt``, ``pred_C``, ``conf_C``,
    ``topN_indices``, ``affinities``, ``pred_rerank`` y ``conf_rerank``; con
    ``y_train`` se añade además ``topN_labels`` (clase de cada vecino) para
    auditar aciertos y errores sin volver a abrir las imágenes.

    Con ``pcnn`` (Fase 12) cada muestra incorpora el bloque homónimo con las
    clases candidatas, sus probabilidades ``P_C``, los ``n`` vecinos por clase,
    las afinidades del motor y el vector de scores final.

    Parameters
    ----------
    pcnn:
        Diccionario con ``class_ids``, ``class_probabilities``, ``neighbors`` y
        ``affinities`` (``(N, K)``/``(N, K, n)``) y, opcionalmente, ``scores``
        (``(N, num_classes)``). Se serializa por muestra.
    """
    neighbors_list = neighbors.tolist()
    affinity_list = None if affinities is None else affinities.tolist()
    label_list = (
        None if y_train is None else y_train[neighbors.long()].tolist()
    )
    pcnn_blocks: Optional[Dict[str, Any]] = None
    if pcnn:
        pcnn_blocks = {
            key: value.tolist() if isinstance(value, torch.Tensor) else value
            for key, value in pcnn.items()
        }

    entries: List[Dict[str, Any]] = []
    for index in range(int(y_test.numel())):
        entry: Dict[str, Any] = {
            "index": index,
            "path": str(test_dataset.samples[index][0]),
            "gt": int(y_test[index]),
            "gt_name": CLASS_NAMES[int(y_test[index])],
            "pred_C": int(pred_classifier[index]),
            "pred_C_name": CLASS_NAMES[int(pred_classifier[index])],
            "conf_C": round(float(conf_classifier[index]), 6),
            "topN_indices": [int(j) for j in neighbors_list[index]],
            "affinities": (
                []
                if affinity_list is None
                else [round(float(a), 6) for a in affinity_list[index]]
            ),
            "pred_rerank": None if pred_rerank is None else int(pred_rerank[index]),
            "conf_rerank": (
                None if conf_rerank is None else round(float(conf_rerank[index]), 6)
            ),
        }
        if pred_rerank is not None:
            entry["pred_rerank_name"] = CLASS_NAMES[int(pred_rerank[index])]
        if label_list is not None:
            entry["topN_labels"] = [int(v) for v in label_list[index]]
        if pcnn_blocks is not None:
            entry["pcnn"] = _pcnn_entry(pcnn_blocks, index)
        entries.append(entry)

    payload: Dict[str, Any] = {
        "n_test": int(y_test.numel()),
        "class_names": list(CLASS_NAMES),
        "samples": entries,
    }
    if pcnn_blocks is not None:
        payload["pcnn_protocol"] = {
            key: value
            for key, value in pcnn_blocks.items()
            if key.startswith("meta_")
        }
    return payload


def _pcnn_entry(pcnn_blocks: Dict[str, Any], index: int) -> Dict[str, Any]:
    """Extrae el bloque ``pcnn`` de la muestra ``index`` (auxiliar de arriba)."""
    entry: Dict[str, Any] = {
        "classes": [int(v) for v in pcnn_blocks["class_ids"][index]],
        "class_names": [CLASS_NAMES[int(v)] for v in pcnn_blocks["class_ids"][index]],
        "class_probabilities": [
            round(float(v), 6) for v in pcnn_blocks["class_probabilities"][index]
        ],
        "neighbors": [
            [int(j) for j in row] for row in pcnn_blocks["neighbors"][index]
        ],
        "affinities": [
            [round(float(a), 6) for a in row]
            for row in pcnn_blocks["affinities"][index]
        ],
    }
    if "scores" in pcnn_blocks:
        entry["scores"] = {
            name: round(float(pcnn_blocks["scores"][index][position]), 6)
            for position, name in enumerate(CLASS_NAMES)
        }
    return entry


@torch.no_grad()
def pcnn_affinities_comparator(
    comparator: torch.nn.Module,
    test_dataset: TephritidaeDataset,
    train_dataset: TephritidaeDataset,
    neighbors: torch.Tensor,
    device: Optional[Union[str, torch.device]] = None,
    pair_batch_size: int = 64,
    symmetric: bool = False,
    log_every: int = 0,
) -> torch.Tensor:
    """Afinidades de ``S`` para la rejilla PCNN ``(N_test, K, n)``.

    Materializa las imágenes con ``test_dataset[i][0]``/``train_dataset[j][0]``
    (preproceso determinista) y evalúa ``S`` en mini-batches de
    ``pair_batch_size`` pares, igual que :func:`score_candidates`.

    Parameters
    ----------
    comparator:
        Red ``S`` (Fase 3) en modo ``eval``.
    test_dataset, train_dataset:
        Datasets de inferencia (``shuffle=False``: el índice es la fila).
    neighbors:
        ``(N_test, K, n)`` índices globales de train.
    device:
        Dispositivo de cómputo (``None`` = el del comparador).
    pair_batch_size:
        Pares por mini-batch de ``S``.
    symmetric:
        Promedia ``affinity(x1, x2)`` y ``affinity(x2, x1)``.
    log_every:
        Cada cuántas consultas se registra el progreso (``0`` = automático).

    Returns
    -------
    torch.Tensor
        ``(N_test, K, n)`` afinidades en ``[0, 1]`` (CPU, ``float32``).
    """
    comparator.eval()
    if device is None:
        device = next(comparator.parameters()).device
    device = torch.device(device)

    neighbors = torch.as_tensor(neighbors).detach().long().cpu()
    n_test, k_classes, n_neighbors = (
        int(neighbors.size(0)),
        int(neighbors.size(1)),
        int(neighbors.size(2)),
    )
    pair_batch_size = max(1, int(pair_batch_size))
    if log_every <= 0:
        log_every = max(1, n_test // 10)

    affinities = torch.zeros(n_test, k_classes, n_neighbors, dtype=torch.float32)
    flat = neighbors.reshape(n_test, -1)
    for index in range(n_test):
        query, _ = test_dataset[index]
        query = query.unsqueeze(0).to(device)
        row_ids = [int(j) for j in flat[index].tolist()]

        row_scores: List[torch.Tensor] = []
        for start in range(0, len(row_ids), pair_batch_size):
            chunk = row_ids[start : start + pair_batch_size]
            x2 = torch.stack([train_dataset[j][0] for j in chunk]).to(device)
            x1 = query.expand(len(chunk), *query.shape[1:])
            row_scores.append(pairwise_affinity(comparator, x1, x2, symmetric))
        flat_scores = torch.cat(row_scores, dim=0)
        affinities[index] = flat_scores.reshape(k_classes, n_neighbors)

        if (index + 1) % log_every == 0 or index + 1 == n_test:
            LOGGER.info("  S (PCNN): %d/%d consultas puntuadas", index + 1, n_test)
    return affinities


def compression_affinities(
    scorer: CompressionScorer,
    E_test: torch.Tensor,
    E_train: torch.Tensor,
    neighbors: torch.Tensor,
    log_every: int = 0,
) -> torch.Tensor:
    """Afinidades informacionales (NCD/CDM/CLM) para una rejilla de vecinos.

    Los *embeddings* se discretizan con el
    :class:`~src.categorizer.DeepEmbeddingCategorizer` del motor (ajustado sobre
    train) y ``C(y)`` de **toda** la galería se pre-calcula una sola vez con
    :meth:`CompressionScorer.precompute_train_lengths`; después cada par
    consulta-vecino cuesta sólo ``C(x)`` y ``C(xy)``.

    Parameters
    ----------
    scorer:
        Motor de compresión con el categorizador ya ajustado.
    E_test, E_train:
        Embeddings ``(N_test, D)`` y ``(N_train, D)``.
    neighbors:
        Índices de train con forma ``(N_test, ...)`` (p. ej. ``(N, K, n)`` de
        :func:`pcnn_neighbors` o ``(N, N_candidates)`` de
        :func:`rank_neighbors`).
    log_every:
        Cada cuántas consultas se registra el progreso (``0`` = automático).

    Returns
    -------
    torch.Tensor
        Afinidades con la misma forma que ``neighbors`` (``float32``, ``[0, 1]``);
        los pares no medibles quedan en ``0.0`` (nunca ``NaN``).

    Raises
    ------
    RuntimeError
        Si el categorizador del motor no está ajustado.
    """
    if not scorer.categorizer.fitted:
        raise RuntimeError(
            "El categorizador del motor de compresión no está ajustado; "
            "llame antes a scorer.categorizer.fit(E_train)."
        )
    neighbors = torch.as_tensor(neighbors).detach().long().cpu()
    shape = tuple(int(value) for value in neighbors.shape)
    flat = neighbors.reshape(shape[0], -1)

    started = time.perf_counter()
    train_strings = scorer.encode(E_train)
    train_lengths = scorer.precompute_train_lengths(train_strings)
    query_strings = scorer.encode(E_test)
    LOGGER.info(
        "Motor de compresión: %d cadenas de train (C(y): min=%.0f media=%.0f "
        "max=%.0f) y %d de test en %.1fs",
        len(train_strings),
        float(np.nanmin(train_lengths)),
        float(np.nanmean(train_lengths)),
        float(np.nanmax(train_lengths)),
        len(query_strings),
        time.perf_counter() - started,
    )

    if log_every <= 0:
        log_every = max(1, shape[0] // 10)

    matrix = torch.zeros(flat.shape, dtype=torch.float32)
    for index in range(flat.size(0)):
        row_ids = [int(j) for j in flat[index].tolist()]
        candidates = [train_strings[j] for j in row_ids]
        affinities = scorer.compute_affinities(
            query_strings[index],
            candidates,
            candidate_lengths=train_lengths[np.asarray(row_ids, dtype=np.intp)],
        )
        matrix[index] = torch.from_numpy(np.asarray(affinities, dtype=np.float32))

        if (index + 1) % log_every == 0 or index + 1 == flat.size(0):
            LOGGER.info(
                "  compresión: %d/%d consultas (%s)",
                index + 1,
                int(flat.size(0)),
                scorer.cache_stats(),
            )
    return matrix.reshape(shape)



def rerank_pcnn(
    class_ids: torch.Tensor,
    class_probabilities: torch.Tensor,
    affinities: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    n_neighbors: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-ranking **PCNN**: probabilidad de ``C`` x afinidad media por clase.

    Implementa la regla de la sección 3 del plan Fase 12::

        Score(c_k) = P_C(c_k | x) * mean_{m=1..n} Affinity(x, nn_{c_k, m})
        pred       = argmax_k Score(c_k)
        conf       = Score(pred) / sum_k Score(c_k)

    Las clases fuera del Top-``K`` quedan con score ``0`` (la predicción se
    restringe a las ``K`` clases evaluadas, como en el protocolo original).

    Parameters
    ----------
    class_ids:
        ``(N_test, K)`` clases candidatas (índices de clase).
    class_probabilities:
        ``(N_test, K)`` ``P_C`` de esas clases.
    affinities:
        ``(N_test, K, n)`` afinidades consulta-vecino en ``[0, 1]``.
    num_classes:
        Clases totales del clasificador (ancho del vector de scores).
    n_neighbors:
        Vecinos promediados (``None`` = todos los de ``affinities``).

    Returns
    -------
    tuple
        ``(pred, conf, scores)``: predicciones ``(N_test,)``, confianza ``[0, 1]``
        y matriz de scores ``(N_test, num_classes)``.

    Examples
    --------
    >>> class_ids = torch.tensor([[0, 1]])
    >>> probs = torch.tensor([[0.6, 0.4]])
    >>> affinities = torch.tensor([[[0.9], [0.5]]])
    >>> pred, conf, _ = rerank_pcnn(class_ids, probs, affinities, num_classes=2)
    >>> int(pred[0]), round(float(conf[0]), 4)
    (0, 0.7297)
    """
    class_ids = torch.as_tensor(class_ids).detach().long().cpu()
    class_probabilities = torch.as_tensor(class_probabilities).detach().float().cpu()
    affinities = torch.as_tensor(affinities).detach().float().cpu()
    if class_ids.dim() != 2 or class_probabilities.shape != class_ids.shape:
        raise ValueError(
            f"class_ids {tuple(class_ids.shape)} y class_probabilities "
            f"{tuple(class_probabilities.shape)} deben coincidir en forma (N, K)."
        )
    if affinities.dim() != 3 or affinities.shape[:2] != class_ids.shape:
        raise ValueError(
            f"affinities {tuple(affinities.shape)} debe ser (N, K, n) coherente "
            f"con class_ids {tuple(class_ids.shape)}."
        )

    used = affinities.size(2) if n_neighbors is None else int(n_neighbors)
    used = max(1, min(int(used), int(affinities.size(2))))
    aggregated = affinities[:, :, :used].mean(dim=2)  # (N, K)
    weighted = class_probabilities * aggregated  # (N, K)

    scores = torch.zeros(int(class_ids.size(0)), int(num_classes), dtype=torch.float32)
    scores.scatter_(1, class_ids, weighted)
    predictions = scores.argmax(dim=1)
    total = scores.sum(dim=1)
    winning = scores.gather(1, predictions.unsqueeze(1)).squeeze(1)
    confidence = torch.where(
        total > 0, winning / total.clamp(min=1e-12), torch.zeros_like(winning)
    )
    return predictions, confidence, scores


def build_compression_scorer(
    compressor: str = "zstd",
    metric: str = "ncd",
    categorizer: Optional[DeepEmbeddingCategorizer] = None,
    method: str = "sax",
    n_bins: int = 16,
    affinity_mapping: str = "linear",
    tau: float = DEFAULT_AFFINITY_TAU,
    train_features: Optional[torch.Tensor] = None,
    aggregation: str = "space",
) -> CompressionScorer:
    """Construye el motor de compresión y **lo ajusta sobre train**.

    El :class:`~src.categorizer.DeepEmbeddingCategorizer` se ajusta con los
    *embeddings* de **entrenamiento** (media/desviación y umbrales de los bins) y
    se reutiliza para test (sin fuga de información).

    Parameters
    ----------
    compressor:
        Nombre de cualquiera de los 17 compresores de :mod:`src.cbnn`.
    metric:
        ``"ncd"``, ``"cdm"`` o ``"clm"``.
    categorizer:
        Discretizador ya construido (opcional); si se omite se crea uno con
        ``method``/``n_bins``.
    method:
        ``sax``/``uniform``/``ternary`` (sólo si ``categorizer`` es ``None``).
    n_bins:
        Símbolos del alfabeto (sólo si ``categorizer`` es ``None``).
    affinity_mapping, tau:
        Mapeo distancia -> afinidad del motor.
    train_features:
        Embeddings de entrenamiento para ajustar el categorizador (``None`` deja
        el motor sin ajustar: sólo útil para pruebas).
    aggregation:
        Emparejamiento consulta/candidato (``space``/``concat``/``interleave``).

    Returns
    -------
    CompressionScorer
        Motor listo para :func:`compression_affinities`.

    Examples
    --------
    >>> E = torch.randn(32, 8)
    >>> scorer = build_compression_scorer("zstd", "ncd", train_features=E)
    >>> scorer.categorizer.fitted, len(scorer.encode(E[:2])[0])
    (True, 8)
    """
    discretizer = categorizer
    if not isinstance(discretizer, DeepEmbeddingCategorizer):
        discretizer = DeepEmbeddingCategorizer(method=method, n_bins=int(n_bins))
    scorer = CompressionScorer(
        compressor_name=compressor,
        metric=metric,
        aggregation=aggregation,
        affinity_mapping=affinity_mapping,
        tau=float(tau),
        categorizer=discretizer,
    )
    if train_features is not None and not scorer.categorizer.fitted:
        started = time.perf_counter()
        scorer.categorizer.fit(train_features)
        LOGGER.info(
            "Categorizador ajustado sobre train: método=%s | bins=%d | "
            "media=%.4f | std=%.4f | %.1fs",
            scorer.categorizer.method,
            int(scorer.categorizer.n_bins),
            float(scorer.categorizer.mean),
            float(scorer.categorizer.std),
            time.perf_counter() - started,
        )
    return scorer


def pcnn_settings(
    similarity_engine: str,
    pcnn_k: int,
    pcnn_n: int,
    knn_backend: str,
    knn_metric: str,
    n_candidates: int,
    scorer: Optional[CompressionScorer] = None,
) -> Dict[str, Any]:
    """Bloque de trazabilidad del protocolo PCNN (``metrics.json``, Fase 12).

    Parameters
    ----------
    similarity_engine:
        ``"comparator_s"`` o ``"compression"``.
    pcnn_k, pcnn_n:
        Clases candidatas y vecinos por clase usados.
    knn_backend, knn_metric:
        Backend y similitud de la búsqueda de vecinos.
    n_candidates:
        ``--n-candidates`` (vecinos del camino k-NN clásico).
    scorer:
        Motor de compresión (se incluye su registro si el motor es informacional).

    Returns
    -------
    dict
        Diccionario listo para ``json.dumps``.
    """
    payload: Dict[str, Any] = {
        "protocol": "pcnn",
        "similarity_engine": str(similarity_engine),
        "k_classes": int(pcnn_k),
        "n_neighbors": int(pcnn_n),
        "knn_backend": str(knn_backend),
        "knn_metric": str(knn_metric),
        "n_candidates": int(n_candidates),
    }
    if scorer is not None:
        payload["compression"] = scorer.to_dict(include_train_lengths=True)
    return payload


def write_artifacts(
    output_dir: Path,
    config_payload: Dict[str, Any],
    metrics_payload: Dict[str, Any],
    predictions_payload: Optional[Dict[str, Any]] = None,
    save_predictions: bool = True,
    extra_payloads: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Escribe ``config.json``, ``metrics.json`` y, opcionalmente,
    ``predictions.json`` (más los ``extra_payloads`` de la Fase 12).

    Se usa ``allow_nan=False`` a propósito: cualquier ``NaN``/``inf`` que se
    colase rompería el JSON y debe detectarse aquí (las métricas indefinidas se
    representan con ``None``).

    Parameters
    ----------
    extra_payloads:
        Diccionario ``{nombre: payload}`` con artefactos adicionales; cada clave
        produce ``<nombre>.json`` (p. ej. ``{"compression": {...}}``).

    Returns
    -------
    dict
        Rutas escritas con claves ``"config"``, ``"metrics"``, ``"predictions"``
        (si aplica) y las de ``extra_payloads``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads: Dict[str, Any] = {
        "config": config_payload,
        "metrics": metrics_payload,
    }
    if save_predictions and predictions_payload is not None:
        payloads["predictions"] = predictions_payload
    if extra_payloads:
        payloads.update(extra_payloads)

    paths: Dict[str, Path] = {}
    for key, payload in payloads.items():
        path = output_dir / f"{key}.json"
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        paths[key] = path
        LOGGER.info("Artefacto escrito: %s", path)
    return paths


def _round_optional(value: Optional[float], ndigits: int = 4) -> Optional[float]:
    """Redondea un porcentaje sin convertir ``None`` en ``NaN``."""
    return None if value is None else round(float(value), int(ndigits))


def build_metrics_payload(
    classifier_report: Dict[str, Optional[float]],
    knn_overall: Dict[str, Optional[float]],
    knn_per_class: Dict[str, Dict[str, Optional[float]]],
    rerank_mode: str,
    rerank_report: Optional[Dict[str, Optional[float]]] = None,
    metric: str = "cosine",
    n_candidates: int = 20,
    k: int = 5,
    similarity_engine: str = "comparator_s",
    info_metric: Optional[str] = None,
    pcnn_section: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ensambla ``metrics.json`` (plan, sección 7).

    Estructura::

        {
          "classifier": {"acc1", "acc_af", "acc_cc", "support_af", "support_cc"},
          "knn": {"K1": acc1, "K3": acc1, ...},
          "knn_per_class": {"K1": {"acc_af", "acc_cc"}, ...},
          "rerank": {} | {"poe": {"acc1", "acc_af", "acc_cc",
                                  "delta_vs_classifier", "delta_vs_knn"}},
          "pcnn": {} | {"k_classes", "n_neighbors", "knn_backend", ...},
          "settings": {"metric", "n_candidates", "rerank", "k",
                       "similarity_engine", "info_metric"}
        }

    ``delta_vs_classifier``/``delta_vs_knn`` son diferencias en **puntos
    porcentuales** frente a ``C`` y frente al mejor k-NN de ``knn`` (> 0 = el
    re-ranking mejora). Todas las exactitudes quedan en ``[0, 100]``.

    Parameters
    ----------
    similarity_engine:
        ``"comparator_s"`` o ``"compression"`` (Fase 12).
    info_metric:
        Métrica informacional efectiva (``ncd``/``cdm``/``clm``) o ``None``.
    pcnn_section:
        Bloque de trazabilidad del protocolo PCNN (ver :func:`pcnn_settings`);
        se copia tal cual bajo la clave ``"pcnn"``.
    """
    knn_best = {
        key: value for key, value in knn_overall.items() if value is not None
    }
    best_knn_acc = max(knn_best.values()) if knn_best else None
    best_knn_key = (
        max(knn_best, key=lambda name: knn_best[name]) if knn_best else None
    )

    rerank_section: Dict[str, Any] = {}
    if rerank_mode != "none" and rerank_report is not None:
        acc1 = rerank_report.get("acc1")
        rerank_section[rerank_mode] = {
            "acc1": _round_optional(acc1),
            "acc_af": _round_optional(rerank_report.get("acc_af")),
            "acc_cc": _round_optional(rerank_report.get("acc_cc")),
            "correct": rerank_report.get("correct"),
            "total": rerank_report.get("total"),
            "delta_vs_classifier": (
                None
                if acc1 is None or classifier_report.get("acc1") is None
                else round(float(acc1) - float(classifier_report["acc1"]), 4)
            ),
            "delta_vs_knn": (
                None if acc1 is None or best_knn_acc is None
                else round(float(acc1) - float(best_knn_acc), 4)
            ),
            "best_knn": best_knn_key,
        }

    return {
        "classifier": {
            "acc1": _round_optional(classifier_report.get("acc1")),
            "acc_af": _round_optional(classifier_report.get("acc_af")),
            "acc_cc": _round_optional(classifier_report.get("acc_cc")),
            "correct": classifier_report.get("correct"),
            "total": classifier_report.get("total"),
            "support_af": classifier_report.get("support_af"),
            "support_cc": classifier_report.get("support_cc"),
        },
        "knn": {key: _round_optional(value) for key, value in knn_overall.items()},
        "knn_per_class": {
            key: {
                name: _round_optional(value)
                for name, value in report.items()
            }
            for key, report in knn_per_class.items()
        },
        "rerank": rerank_section,
        "pcnn": dict(pcnn_section or {}),
        "settings": {
            "metric": metric,
            "n_candidates": int(n_candidates),
            "rerank": rerank_mode,
            "k": int(k),
            "similarity_engine": str(similarity_engine),
            "info_metric": info_metric,
        },
    }


# --------------------------------------------------------------------------- #
# 10. Orquestación (plan, sección 8)
# --------------------------------------------------------------------------- #
def load_classifier_model(
    classifier_ckpt: Union[str, Path],
    arch: str,
    size: str,
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Instancia el clasificador ``C`` y carga el checkpoint de la Fase 4.

    Returns
    -------
    tuple
        ``(model, metadata)`` con los metadatos de
        :func:`src.trainer.load_checkpoint` (``epoch``, ``best_metric``, ...).

    Raises
    ------
    SystemExit
        Si el checkpoint no se puede cargar o no encaja en ``size`` (el error de
        ``torch`` se re-emite con la pista de que ``--size`` debe coincidir con
        el entrenamiento.
    """
    model = build_model(arch=arch, num_classes=NUM_CLASSES, size=size, device=device)
    try:
        metadata = load_checkpoint(classifier_ckpt, model, device=device)
    except (FileNotFoundError, KeyError, RuntimeError) as exc:
        raise SystemExit(
            f"[error] No se pudo cargar el clasificador '{classifier_ckpt}': {exc} "
            "Compruebe que --size coincide con el tamaño usado en la Fase 4."
        ) from exc

    model.to(device)
    model.eval()
    LOGGER.info(
        "Clasificador C cargado: %s | epoch=%s | best %s=%s | D=%d",
        classifier_ckpt,
        metadata.get("epoch"),
        metadata.get("monitor") or "n/a",
        "n/a"
        if metadata.get("best_metric") is None
        else f"{float(metadata['best_metric']):.4f}",
        embedding_dim(model),
    )
    return model, metadata


def compute_embeddings(
    model: torch.nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extrae ``E``/``y`` de train y test y los *logits* de test en un solo pase.

    Los *logits* se obtienen junto a los embeddings de test (``collect_logits``),
    de modo que ``C`` no procesa el test dos veces.

    Returns
    -------
    tuple
        ``(E_train, y_train, E_test, y_test, logits_test)``.
    """
    started = time.perf_counter()
    E_train, y_train = extract_embeddings(model, train_loader, device=device)
    E_test, y_test, logits_test = extract_embeddings(
        model, test_loader, device=device, collect_logits=True
    )
    LOGGER.info(
        "Embeddings extraídos en %.1fs | E_train=%s | E_test=%s | D=%d",
        time.perf_counter() - started,
        tuple(E_train.shape),
        tuple(E_test.shape),
        int(E_train.size(1)),
    )
    return E_train, y_train, E_test, y_test, logits_test

def build_comparator_model(
    args: argparse.Namespace, device: torch.device
) -> Tuple[torch.nn.Module, Optional[Dict[str, Any]]]:
    """Instancia la red comparadora ``S`` y carga su checkpoint (si procede).

    Centraliza la construcción usada por los modos ``poe``/``sknn`` y por el
    protocolo PCNN con ``--similarity-engine comparator_s``.

    Returns
    -------
    tuple
        ``(comparator, metadata)``; ``metadata`` es ``None`` con ``--smoke``
        (``S`` se queda con la inicialización aleatoria).
    """
    comparator = build_comparator(
        size=args.size,
        hidden=args.comparator_hidden,
        cross_attn_depth=args.cross_attn_depth,
        cross_attn_heads=args.cross_attn_heads,
        cross_attn_dim_head=args.cross_attn_dim_head,
        head_dropout=args.head_dropout,
        freeze_backbone=True,
    )
    comparator.to(device)
    comparator.eval()

    if args.smoke:
        LOGGER.warning(
            "--smoke: S se usa SIN pesos (inicialización aleatoria con "
            "seed=%d); las afinidades no son interpretables.",
            int(args.seed),
        )
        return comparator, None
    metadata = load_comparator_checkpoint(
        args.comparator_ckpt, comparator, device=device
    )
    return comparator, metadata


def _log_affinity_stats(
    affinities: torch.Tensor, label: str = "Afinidades"
) -> None:
    """Registra ``min``/``media``/``max`` de una matriz de afinidades.

    Avisa si algún valor se sale de ``[0, 1]`` (la cabeza de ``S`` es un softmax,
    pero una métrica mal mapeada sí podría salirse).
    """
    if not affinities.numel():
        return
    if bool((affinities < 0).any()) or bool((affinities > 1).any()):
        LOGGER.warning(
            "%s fuera de [0, 1]: min=%.4f max=%.4f",
            label,
            float(affinities.min()),
            float(affinities.max()),
        )
    LOGGER.info(
        "%s: min=%.4f | media=%.4f | max=%.4f",
        label,
        float(affinities.min()),
        float(affinities.mean()),
        float(affinities.max()),
    )




def _classic_affinities(
    engine: str,
    scorer: Optional[CompressionScorer],
    comparator: Optional[torch.nn.Module],
    test_ds: TephritidaeDataset,
    train_ds: TephritidaeDataset,
    E_test: torch.Tensor,
    E_train: torch.Tensor,
    neighbors: torch.Tensor,
    device: Optional[torch.device],
    args: argparse.Namespace,
) -> torch.Tensor:
    """Afinidades de los ``--n-candidates`` vecinos con el motor elegido.

    Camino clásico (``--rerank poe``/``sknn``) con cualquiera de los dos motores:
    red ``S`` sobre las imágenes o compresión sobre los *embeddings*
    categorizados.
    """
    if engine == "compression":
        if scorer is None:
            raise SystemExit("[error] Falta el motor de compresión.")
        return compression_affinities(scorer, E_test, E_train, neighbors)
    if comparator is None:
        raise SystemExit("[error] Falta la red comparadora S.")
    return score_candidates(
        comparator,
        test_ds,
        train_ds,
        neighbors,
        device=device,
        pair_batch_size=int(args.pair_batch_size),
        symmetric=bool(args.symmetric),
    )


def _run_pcnn(
    args: argparse.Namespace,
    engine: str,
    E_train: torch.Tensor,
    E_test: torch.Tensor,
    y_train: torch.Tensor,
    y_test: torch.Tensor,
    probabilities: torch.Tensor,
    knn_metric: str,
    scorer: Optional[CompressionScorer] = None,
    comparator: Optional[torch.nn.Module] = None,
    test_ds: Optional[TephritidaeDataset] = None,
    train_ds: Optional[TephritidaeDataset] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Ejecuta el protocolo PCNN de principio a fin (plan Fase 12, sección 3).

    Pasos: Top-``K`` clases de ``C`` -> ``n`` vecinos por clase en el espacio de
    *embeddings* -> afinidades del motor elegido -> regla
    ``Score(c_k) = P_C(c_k) * mean_m Affinity(x, nn_{c_k,m})``.

    Returns
    -------
    dict
        ``{"predictions", "confidence", "report", "blocks", "section"}``; los
        ``blocks`` alimentan el bloque ``pcnn`` de ``predictions.json`` y la
        ``section`` el de ``metrics.json``.
    """
    started = time.perf_counter()
    class_ids, class_probabilities = pcnn_candidate_classes(
        probabilities, int(args.pcnn_k)
    )
    index = build_class_index(
        args.knn_backend, E_train, y_train, metric=knn_metric
    )
    LOGGER.info(
        "PCNN: K=%d clases | n=%d vecinos | backend=%s | k-NN=%s",
        int(class_ids.size(1)),
        int(args.pcnn_n),
        index.backend,
        knn_metric,
    )
    LOGGER.info("PCNN: índice por clase %s", index)
    grid, _ = pcnn_neighbors(index, E_test, class_ids, int(args.pcnn_n))

    if scorer is not None:
        affinities = compression_affinities(scorer, E_test, E_train, grid)
    else:
        if comparator is None or test_ds is None or train_ds is None:
            raise SystemExit(
                "[error] --similarity-engine comparator_s en modo PCNN necesita "
                "la red S y los datasets de imágenes."
            )
        affinities = pcnn_affinities_comparator(
            comparator,
            test_ds,
            train_ds,
            grid,
            device=device,
            pair_batch_size=int(args.pair_batch_size),
            symmetric=bool(args.symmetric),
        )
    _log_affinity_stats(affinities, label=f"Afinidades PCNN ({engine})")

    predictions, confidence, scores = rerank_pcnn(
        class_ids,
        class_probabilities,
        affinities,
        num_classes=int(probabilities.size(1)),
        n_neighbors=int(args.pcnn_n),
    )
    report = classification_metrics(predictions, y_test)

    covered = (class_ids == y_test.reshape(-1, 1)).any(dim=1)
    agreement = predictions == probabilities.argmax(dim=1)
    section = pcnn_settings(
        similarity_engine=engine,
        pcnn_k=int(class_ids.size(1)),
        pcnn_n=int(grid.size(2)),
        knn_backend=index.backend,
        knn_metric=knn_metric,
        n_candidates=int(args.n_candidates),
        scorer=scorer,
    )
    section["seconds"] = round(time.perf_counter() - started, 2)
    section["class_counts"] = {
        str(class_id): count for class_id, count in index.class_counts().items()
    }
    section["accuracy"] = {
        "acc1": _round_optional(report.get("acc1")),
        "acc_af": _round_optional(report.get("acc_af")),
        "acc_cc": _round_optional(report.get("acc_cc")),
        "correct": report.get("correct"),
        "total": report.get("total"),
        "gt_in_candidates": _round_optional(100.0 * float(covered.float().mean())),
        "agreement_with_C": _round_optional(100.0 * float(agreement.float().mean())),
        "mean_affinity": round(float(affinities.mean()), 6),
        "mean_class_probability": round(float(class_probabilities.mean()), 6),
    }
    LOGGER.info(
        "PCNN: gt entre las K candidatas=%s | acuerdo con C=%s",
        _fmt_pct(section["accuracy"]["gt_in_candidates"]),
        _fmt_pct(section["accuracy"]["agreement_with_C"]),
    )

    return {
        "predictions": predictions,
        "confidence": confidence,
        "report": report,
        "blocks": {
            "class_ids": class_ids,
            "class_probabilities": class_probabilities,
            "neighbors": grid,
            "affinities": affinities,
            "scores": scores,
        },
        "section": section,
    }



def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta las Fases 5/12 de principio a fin y devuelve el código de salida."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # --- resolución de métricas y motor (Fase 12) -------------------------- #
    try:
        knn_metric, info_metric = resolve_cli_metrics(args.metric, args.knn_metric)
        rerank_mode = resolve_rerank_mode(args.rerank, args.similarity_engine)
    except ValueError as exc:
        parser.error(str(exc))
    engine = str(args.similarity_engine).strip().lower()
    if engine == "compression" and info_metric is None:
        info_metric = "ncd"

    # --- validación de argumentos interdependientes ------------------------ #
    if rerank_mode != "none" and engine == "comparator_s":
        if args.comparator_ckpt is None and not args.smoke:
            parser.error(
                "--comparator-ckpt es obligatorio con --similarity-engine "
                "comparator_s salvo con --rerank none o --smoke (el motor de "
                "compresión no lo necesita)."
            )
    k_values = sorted({int(k) for k in args.k_values})
    if max(k_values) > int(args.n_candidates):
        parser.error("--n-candidates debe ser >= max(--k-values).")
    if rerank_mode == "sknn" and int(args.k) > int(args.n_candidates):
        parser.error("--k (voto de sknn) no puede superar --n-candidates.")
    if rerank_mode == "pcnn":
        if not 1 <= int(args.pcnn_k) <= int(NUM_CLASSES):
            parser.error(f"--pcnn-k debe estar en [1, {NUM_CLASSES}].")
        if int(args.pcnn_n) < 1:
            parser.error("--pcnn-n debe ser >= 1.")
    if str(args.categorizer).strip().lower() != "ternary":
        if not 2 <= int(args.n_bins) <= int(MAX_SYMBOLS):
            parser.error(f"--n-bins debe estar en [2, {MAX_SYMBOLS}].")
    calibrate_mode = str(args.calibrate_tau).strip().lower()
    if calibrate_mode != "none":
        if engine != "compression":
            parser.error(
                "--calibrate-tau sólo aplica a --similarity-engine compression "
                "(la red S no usa el mapeo distancia -> afinidad)."
            )
        if rerank_mode == "none":
            parser.error(
                "--calibrate-tau necesita un re-ranking activo (--rerank pcnn/"
                "poe/sknn)."
            )
        if not 0.0 < float(args.calibrate_percentile) <= 100.0:
            parser.error("--calibrate-percentile debe estar en (0, 100].")
        if not 0.0 < float(args.calibrate_target) < 1.0:
            parser.error("--calibrate-target debe estar en (0, 1).")
        if int(args.calibrate_samples) < 2:
            parser.error("--calibrate-samples debe ser >= 2.")
        if args.calibrate_neighbors is not None and int(args.calibrate_neighbors) < 1:
            parser.error("--calibrate-neighbors debe ser >= 1.")

    output_dir = resolve_output_dir(args.output_dir)
    log_file = setup_logging(output_dir)
    LOGGER.info("src v%s | salida=%s | log=%s", __version__, output_dir, log_file)
    LOGGER.info("Argumentos: %s", vars(args))
    LOGGER.info(
        "Motor de similitud: %s | re-ranking: %s | k-NN: %s (%s)",
        engine,
        rerank_mode,
        knn_metric,
        args.knn_backend,
    )
    if engine == "compression":
        LOGGER.info(
            "Compresión: %s | métrica=%s | categorizador=%s (%d bins) | "
            "afinidad=%s (tau=%.2f) | calibración=%s",
            args.compressor,
            info_metric,
            args.categorizer,
            int(args.n_bins),
            args.affinity_mapping,
            float(args.affinity_tau),
            calibrate_mode,
        )
    elif info_metric is not None:
        LOGGER.warning(
            "--metric %s se ignora con --similarity-engine comparator_s "
            "(use --similarity-engine compression).",
            info_metric,
        )

    set_seed(args.seed)
    if int(args.cpu_threads) > 0:
        torch.set_num_threads(int(args.cpu_threads))
        LOGGER.info("torch.set_num_threads(%d)", int(args.cpu_threads))
    device = resolve_device(
        None if str(args.device).lower() == "auto" else args.device
    )

    train_ds, test_ds, train_loader, test_loader = build_inference_datasets(
        args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )

    model, classifier_meta = load_classifier_model(
        args.classifier_ckpt, args.arch, args.size, device
    )
    dim = embedding_dim(model)

    # --- embeddings (extracción o cache) ----------------------------------- #
    if args.load_embeddings:
        E_train, y_train, E_test, y_test = load_embeddings_cache(args.load_embeddings)
        if int(E_train.size(1)) != dim:
            raise SystemExit(
                f"[error] El cache tiene D={int(E_train.size(1))} pero --size "
                f"{args.size} produce D={dim}."
            )
        # Los logits de C no se guardan en el .npz: se recalculan (un pase).
        logits_test = classifier_logits(model, test_loader, device=device)
    else:
        E_train, y_train, E_test, y_test, logits_test = compute_embeddings(
            model, train_loader, test_loader, device
        )

    for name, expected, observed in (
        ("train", len(train_ds), int(E_train.size(0))),
        ("test", len(test_ds), int(E_test.size(0))),
    ):
        if expected != observed:
            raise SystemExit(
                f"[error] {name}: {observed} embeddings frente a {expected} "
                "muestras; la fila i debe coincidir con dataset.samples[i]."
            )

    if args.save_embeddings:
        save_embeddings_cache(
            output_dir / "embeddings.npz", E_train, y_train, E_test, y_test
        )

    # --- clasificador base C ---------------------------------------------- #
    probabilities = torch.softmax(logits_test.float(), dim=1)
    conf_classifier, pred_classifier = probabilities.max(dim=1)
    classifier_report = classification_metrics(pred_classifier, y_test)
    LOGGER.info(
        "Clasificador C: acc1=%s | acc_af=%s | acc_cc=%s (n=%d)",
        _fmt_pct(classifier_report.get("acc1")),
        _fmt_pct(classifier_report.get("acc_af")),
        _fmt_pct(classifier_report.get("acc_cc")),
        classifier_report["total"],
    )

    # --- búsqueda k-NN (plan, sección 3) ----------------------------------- #
    scores = blockwise_scores(
        E_test,
        E_train,
        metric=knn_metric,
        block_size=int(args.score_block_size),
    )
    neighbors = rank_neighbors(scores, int(args.n_candidates))
    LOGGER.info(
        "k-NN: similitud=%s | pares=%d | top-N=%d (menor índice = más cercano)",
        knn_metric,
        scores.numel(),
        neighbors.size(1),
    )
    knn_overall, knn_per_class = compute_knn_accuracy(
        neighbors, y_train, y_test, k_values
    )

    # --- re-ranking: PCNN (Fase 12) o modos clásicos (plan Fase 5, §4) ----- #
    affinities: Optional[torch.Tensor] = None
    pred_rerank: Optional[torch.Tensor] = None
    conf_rerank: Optional[torch.Tensor] = None
    rerank_report: Optional[Dict[str, Optional[float]]] = None
    comparator_meta: Optional[Dict[str, Any]] = None
    scorer: Optional[CompressionScorer] = None
    pcnn_blocks: Optional[Dict[str, Any]] = None
    pcnn_section: Optional[Dict[str, Any]] = None
    tau_calibration: Optional[Dict[str, Any]] = None

    if engine == "compression" and rerank_mode != "none":
        scorer = build_compression_scorer(
            compressor=args.compressor,
            metric=str(info_metric),
            method=args.categorizer,
            n_bins=int(args.n_bins),
            affinity_mapping=args.affinity_mapping,
            tau=float(args.affinity_tau),
            train_features=E_train,
        )
        # Fase 14: calibración dinámica de tau ANTES de medir afinidades.
        tau_calibration = calibrate_compression_tau(
            args, scorer, E_train, y_train, knn_metric=knn_metric
        )

    comparator: Optional[torch.nn.Module] = None
    if rerank_mode != "none" and engine == "comparator_s":
        comparator, comparator_meta = build_comparator_model(args, device)

    if rerank_mode == "none":
        LOGGER.info("Re-ranking desactivado (--rerank none).")
    elif rerank_mode == "pcnn":
        pcnn_payload = _run_pcnn(
            args=args,
            engine=engine,
            E_train=E_train,
            E_test=E_test,
            y_train=y_train,
            y_test=y_test,
            probabilities=probabilities,
            knn_metric=knn_metric,
            scorer=scorer,
            comparator=comparator,
            test_ds=test_ds,
            train_ds=train_ds,
            device=device,
        )
        pred_rerank = pcnn_payload["predictions"]
        conf_rerank = pcnn_payload["confidence"]
        rerank_report = pcnn_payload["report"]
        pcnn_blocks = pcnn_payload["blocks"]
        pcnn_section = pcnn_payload["section"]
    else:
        affinities = _classic_affinities(
            engine=engine,
            scorer=scorer,
            comparator=comparator,
            test_ds=test_ds,
            train_ds=train_ds,
            E_test=E_test,
            E_train=E_train,
            neighbors=neighbors,
            device=device,
            args=args,
        )
        _log_affinity_stats(affinities, label=f"Afinidades ({engine})")

        if rerank_mode == "poe":
            pred_rerank, conf_rerank = rerank_poe(
                probabilities, neighbors, affinities, y_train
            )
        else:  # "sknn"
            pred_rerank, conf_rerank = rerank_sknn(
                neighbors, affinities, y_train, int(args.k)
            )
        rerank_report = classification_metrics(pred_rerank, y_test)

    if rerank_report is not None:
        LOGGER.info(
            "Re-ranking %s: acc1=%s | acc_af=%s | acc_cc=%s | conf media=%.3f",
            rerank_mode,
            _fmt_pct(rerank_report.get("acc1")),
            _fmt_pct(rerank_report.get("acc_af")),
            _fmt_pct(rerank_report.get("acc_cc")),
            float(conf_rerank.mean()),
        )

    # --- artefactos (plan, sección 7) -------------------------------------- #
    def _checkpoint_info(meta: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if meta is None:
            return None
        return {
            "path": meta.get("path"),
            "epoch": meta.get("epoch"),
            "best_metric": meta.get("best_metric"),
            "monitor": meta.get("monitor"),
        }

    config_payload: Dict[str, Any] = {
        "version": __version__,
        "phase": 14,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "output_dir": str(output_dir),
        "log_file": str(log_file),
        "device": str(device),
        "smoke": bool(args.smoke),
        "embedding_dim": int(dim),
        "n_train": int(E_train.size(0)),
        "n_test": int(E_test.size(0)),
        "class_names": list(CLASS_NAMES),
        "classifier_checkpoint": _checkpoint_info(classifier_meta),
        "comparator_checkpoint": _checkpoint_info(comparator_meta),
        "k_values": list(k_values),
        "similarity_engine": engine,
        "rerank_mode": rerank_mode,
        "knn_metric": knn_metric,
        "info_metric": info_metric,
        "compressor": args.compressor if engine == "compression" else None,
        "affinity_mapping": (
            args.affinity_mapping if engine == "compression" else None
        ),
        "affinity_tau": (
            float(scorer.tau) if scorer is not None else None
        ),
        "calibrate_tau": calibrate_mode,
        "calibrate_percentile": float(args.calibrate_percentile),
        "calibrate_target": float(args.calibrate_target),
        "calibrate_samples": int(args.calibrate_samples),
        "calibrate_neighbors": args.calibrate_neighbors,
        "tau_calibration": tau_calibration,
        "args": {key: value for key, value in vars(args).items()},
    }

    metrics_payload = build_metrics_payload(
        classifier_report,
        knn_overall,
        knn_per_class,
        rerank_mode=rerank_mode,
        rerank_report=rerank_report,
        metric=knn_metric,
        n_candidates=args.n_candidates,
        k=args.k,
        similarity_engine=engine,
        info_metric=info_metric,
        pcnn_section=pcnn_section,
    )
    predictions_payload = build_predictions_payload(
        test_ds,
        y_test,
        pred_classifier,
        conf_classifier,
        neighbors,
        affinities=affinities,
        pred_rerank=pred_rerank,
        conf_rerank=conf_rerank,
        y_train=y_train,
        pcnn=pcnn_blocks,
    )

    extra_payloads: Dict[str, Any] = {}
    if scorer is not None:
        extra_payloads["compression"] = compression_payload(
            scorer, args, engine, rerank_mode, pcnn_section
        )

    paths = write_artifacts(
        output_dir,
        config_payload,
        metrics_payload,
        predictions_payload,
        extra_payloads=extra_payloads,
    )

    # --- resumen final ----------------------------------------------------- #
    LOGGER.info("Resumen (n_test=%d, D=%d):", int(y_test.numel()), int(dim))
    LOGGER.info(
        "  C       : acc1=%s | acc_af=%s | acc_cc=%s",
        _fmt_pct(classifier_report.get("acc1")),
        _fmt_pct(classifier_report.get("acc_af")),
        _fmt_pct(classifier_report.get("acc_cc")),
    )
    for key in [f"K{int(k)}" for k in k_values]:
        LOGGER.info(
            "  k-NN %-3s: acc1=%s | acc_af=%s | acc_cc=%s",
            key,
            _fmt_pct(knn_overall.get(key)),
            _fmt_pct(knn_per_class.get(key, {}).get("acc_af")),
            _fmt_pct(knn_per_class.get(key, {}).get("acc_cc")),
        )
    if rerank_report is not None:
        delta = None
        if (
            rerank_report.get("acc1") is not None
            and classifier_report.get("acc1") is not None
        ):
            delta = float(rerank_report["acc1"]) - float(classifier_report["acc1"])
        LOGGER.info(
            "  %-7s : acc1=%s | acc_af=%s | acc_cc=%s | Δ vs C=%s",
            rerank_mode.upper(),
            _fmt_pct(rerank_report.get("acc1")),
            _fmt_pct(rerank_report.get("acc_af")),
            _fmt_pct(rerank_report.get("acc_cc")),
            "n/a" if delta is None else f"{delta:+.2f} pp",
        )
    if scorer is not None:
        LOGGER.info(
            "  motor   : %s (%s/%s) | afinidad=%s tau=%.4f | caché=%s",
            engine,
            scorer.compressor_name,
            scorer.metric,
            scorer.affinity_mapping,
            float(scorer.tau),
            scorer.cache_stats(),
        )
        if tau_calibration:
            LOGGER.info(
                "  calibración: modo=%s | d_ref=%.4f (p%.0f) | tau %.4f -> %.4f",
                tau_calibration.get("mode"),
                float(tau_calibration.get("distance_reference") or 0.0),
                float(tau_calibration.get("percentile") or 0.0),
                float(tau_calibration.get("previous_tau") or 0.0),
                float(scorer.tau),
            )
    LOGGER.info(
        "Artefactos en %s: %s", output_dir, ", ".join(p.name for p in paths.values())
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
