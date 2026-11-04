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

Estructura de salida (siempre fuera de ``/home``)::

    <output-dir>/
    ├── config.json        # args + version + device + D + tamaños (N_train, N_test)
    ├── metrics.json       # {"classifier": {...}, "knn": {...}, "rerank": {...}}
    ├── predictions.json   # por muestra: path, gt, pred_C, conf_C,
    │                      #             topN_indices, affinities, pred_rerank, conf_rerank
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
  pipeline completo sin checkpoint de la Fase 3.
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
from src.comparator import build_comparator  # noqa: E402
from src.dataset import TephritidaeDataset, build_transforms  # noqa: E402
from src.models import (  # noqa: E402
    CLASS_NAMES,
    JUMBO_CONFIGS,
    NUM_CLASSES,
    build_jumbo,
)
from src.trainer import load_checkpoint, resolve_device, set_seed  # noqa: E402

LOGGER = logging.getLogger("run_reranking")

# --------------------------------------------------------------------------- #
# 1. Constantes
# --------------------------------------------------------------------------- #
#: Plantilla del ``--output-dir`` por defecto (misma política que la Fase 4).
DEFAULT_OUTPUT_TEMPLATE = "outputs/rerank/{stamp}"

#: Métricas de similitud soportadas (plan, sección 3.1).
VALID_METRICS: Tuple[str, str] = ("cosine", "l2")

#: Modos de re-ranking (plan, sección 4.3).
VALID_RERANK_MODES: Tuple[str, str, str] = ("none", "sknn", "poe")

#: Valores de K reportados por defecto (plan, sección 5.1).
DEFAULT_K_VALUES: Tuple[int, ...] = (1, 3, 5, 10)

#: Afinidad agregada de una clase sin vecinos en el top-N (``poe``).
NEUTRAL_AFFINITY: float = 0.5

#: Claves mínimas que debe contener un ``embeddings.npz`` reutilizable.
EMBEDDING_KEYS: Tuple[str, str, str, str] = ("E_train", "y_train", "E_test", "y_test")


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
            "Fase 5: extrae embeddings del clasificador Jumbo, busca k-NN por "
            "coseno/L2 y re-rankea con la red comparadora S (Producto de "
            "Expertos). Escribe metrics.json, predictions.json y config.json "
            "en --output-dir."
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
            "Obligatorio salvo con --rerank none o --smoke."
        ),
    )

    architecture = parser.add_argument_group("arquitectura")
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
        default="cosine",
        choices=list(VALID_METRICS),
        help="Similitud entre embeddings.",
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

    rerank = parser.add_argument_group("re-ranking")
    rerank.add_argument(
        "--rerank",
        default="poe",
        choices=list(VALID_RERANK_MODES),
        help="none: sólo clasificador y k-NN; sknn: voto re-ordenado; poe: producto de expertos.",
    )
    rerank.add_argument(
        "--k",
        type=int,
        default=5,
        help="Voto final tras re-ranking (modo sknn).",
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
# 8. Artefactos: config.json / metrics.json / predictions.json (plan, §7)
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
) -> Dict[str, Any]:
    """Construye el contenido de ``predictions.json`` (una entrada por muestra).

    Cada entrada lleva ``index``, ``path``, ``gt``, ``pred_C``, ``conf_C``,
    ``topN_indices``, ``affinities``, ``pred_rerank`` y ``conf_rerank``; con
    ``y_train`` se añade además ``topN_labels`` (clase de cada vecino) para
    auditar aciertos y errores sin volver a abrir las imágenes.
    """
    neighbors_list = neighbors.tolist()
    affinity_list = None if affinities is None else affinities.tolist()
    label_list = (
        None if y_train is None else y_train[neighbors.long()].tolist()
    )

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
        entries.append(entry)

    return {
        "n_test": int(y_test.numel()),
        "class_names": list(CLASS_NAMES),
        "samples": entries,
    }


def write_artifacts(
    output_dir: Path,
    config_payload: Dict[str, Any],
    metrics_payload: Dict[str, Any],
    predictions_payload: Optional[Dict[str, Any]] = None,
    save_predictions: bool = True,
) -> Dict[str, Path]:
    """Escribe ``config.json``, ``metrics.json`` y, opcionalmente,
    ``predictions.json``.

    Se usa ``allow_nan=False`` a propósito: cualquier ``NaN``/``inf`` que se
    colase rompería el JSON y debe detectarse aquí (las métricas indefinidas se
    representan con ``None``).

    Returns
    -------
    dict
        Rutas escritas con claves ``"config"``, ``"metrics"`` y, si aplica,
        ``"predictions"``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads: Dict[str, Any] = {
        "config": config_payload,
        "metrics": metrics_payload,
    }
    if save_predictions and predictions_payload is not None:
        payloads["predictions"] = predictions_payload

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
) -> Dict[str, Any]:
    """Ensambla ``metrics.json`` (plan, sección 7).

    Estructura::

        {
          "classifier": {"acc1", "acc_af", "acc_cc", "support_af", "support_cc"},
          "knn": {"K1": acc1, "K3": acc1, ...},
          "knn_per_class": {"K1": {"acc_af", "acc_cc"}, ...},
          "rerank": {} | {"poe": {"acc1", "acc_af", "acc_cc",
                                  "delta_vs_classifier", "delta_vs_knn"}},
          "settings": {"metric", "n_candidates", "rerank", "k"}
        }

    ``delta_vs_classifier``/``delta_vs_knn`` son diferencias en **puntos
    porcentuales** frente a ``C`` y frente al mejor k-NN de ``knn`` (> 0 = el
    re-ranking mejora). Todas las exactitudes quedan en ``[0, 100]``.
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
        "settings": {
            "metric": metric,
            "n_candidates": int(n_candidates),
            "rerank": rerank_mode,
            "k": int(k),
        },
    }


# --------------------------------------------------------------------------- #
# 9. Orquestación (plan, sección 8)
# --------------------------------------------------------------------------- #
def load_classifier_model(
    classifier_ckpt: Union[str, Path],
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
    model = build_jumbo(size=size, num_classes=NUM_CLASSES, device=device)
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta la Fase 5 de principio a fin y devuelve el código de salida."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # --- validación de argumentos interdependientes ------------------------ #
    if args.rerank != "none" and args.comparator_ckpt is None and not args.smoke:
        parser.error(
            "--comparator-ckpt es obligatorio salvo con --rerank none o --smoke."
        )
    k_values = sorted({int(k) for k in args.k_values})
    if max(k_values) > int(args.n_candidates):
        parser.error("--n-candidates debe ser >= max(--k-values).")
    if args.rerank == "sknn" and int(args.k) > int(args.n_candidates):
        parser.error("--k (voto de sknn) no puede superar --n-candidates.")

    output_dir = resolve_output_dir(args.output_dir)
    log_file = setup_logging(output_dir)
    LOGGER.info("src v%s | salida=%s | log=%s", __version__, output_dir, log_file)
    LOGGER.info("Argumentos: %s", vars(args))

    set_seed(args.seed)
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
        args.classifier_ckpt, args.size, device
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
    scores = pairwise_scores(E_test, E_train, metric=args.metric)
    neighbors = rank_neighbors(scores, int(args.n_candidates))
    LOGGER.info(
        "k-NN: similitud=%s | pares=%d | top-N=%d (menor índice = más cercano)",
        args.metric,
        scores.numel(),
        neighbors.size(1),
    )
    knn_overall, knn_per_class = compute_knn_accuracy(
        neighbors, y_train, y_test, k_values
    )

    # --- re-ranking con la red comparadora S (plan, sección 4) ------------ #
    affinities: Optional[torch.Tensor] = None
    pred_rerank: Optional[torch.Tensor] = None
    conf_rerank: Optional[torch.Tensor] = None
    rerank_report: Optional[Dict[str, Optional[float]]] = None
    comparator_meta: Optional[Dict[str, Any]] = None

    if args.rerank == "none":
        LOGGER.info("Re-ranking desactivado (--rerank none).")
    else:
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
        else:
            comparator_meta = load_comparator_checkpoint(
                args.comparator_ckpt, comparator, device=device
            )

        affinities = score_candidates(
            comparator,
            test_ds,
            train_ds,
            neighbors,
            device=device,
            pair_batch_size=args.pair_batch_size,
            symmetric=bool(args.symmetric),
        )
        if affinities.numel():
            if bool((affinities < 0).any()) or bool((affinities > 1).any()):
                LOGGER.warning(
                    "Afinidades fuera de [0, 1]: min=%.4f max=%.4f",
                    float(affinities.min()),
                    float(affinities.max()),
                )
        # ``affinity`` es softmax(logits)[:, 0]; con S aleatoria ~0.5.
        LOGGER.info(
            "Afinidades de S: min=%.4f | media=%.4f | max=%.4f | simétrica=%s",
            float(affinities.min()),
            float(affinities.mean()),
            float(affinities.max()),
            bool(args.symmetric),
        )

        if args.rerank == "poe":
            pred_rerank, conf_rerank = rerank_poe(
                probabilities, neighbors, affinities, y_train
            )
        else:  # "sknn"
            pred_rerank, conf_rerank = rerank_sknn(
                neighbors, affinities, y_train, int(args.k)
            )

        rerank_report = classification_metrics(pred_rerank, y_test)
        LOGGER.info(
            "Re-ranking %s: acc1=%s | acc_af=%s | acc_cc=%s | conf media=%.3f",
            args.rerank,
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
        "phase": 5,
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
        "args": {key: value for key, value in vars(args).items()},
    }

    metrics_payload = build_metrics_payload(
        classifier_report,
        knn_overall,
        knn_per_class,
        rerank_mode=args.rerank,
        rerank_report=rerank_report,
        metric=args.metric,
        n_candidates=args.n_candidates,
        k=args.k,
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
    )

    paths = write_artifacts(
        output_dir, config_payload, metrics_payload, predictions_payload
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
            args.rerank.upper(),
            _fmt_pct(rerank_report.get("acc1")),
            _fmt_pct(rerank_report.get("acc_af")),
            _fmt_pct(rerank_report.get("acc_cc")),
            "n/a" if delta is None else f"{delta:+.2f} pp",
        )
    LOGGER.info(
        "Artefactos en %s: %s", output_dir, ", ".join(p.name for p in paths.values())
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
