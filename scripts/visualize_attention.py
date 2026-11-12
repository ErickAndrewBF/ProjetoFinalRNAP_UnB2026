#!/usr/bin/env python3
"""Visualización XAI de la atención cruzada de ``S`` (Fase 8).

Implementa ``cline_docs/plan_fase8.md``: dado un ``best.pt`` de la red
comparadora ``S`` (Fase 6), evalúa un par de imágenes —una de *test* y su
vecino más cercano del split de *train*— pidiendo ``return_attn=True`` y
compone una figura ``2 x 2`` con:

* ``(0, 0)`` la imagen de test;
* ``(0, 1)`` la imagen vecina de train;
* ``(1, 0)`` la imagen de test con el heatmap de atención ``img2 -> img1``
  (dónde miran los *jumbo tokens* de la imagen 2 sobre los parches de la 1);
* ``(1, 1)`` la imagen vecina con el heatmap ``img1 -> img2``.

Idea central
------------
1. ``S`` se reconstruye con la **arquitectura exacta** del run de la Fase 6
   (``--size``, ``--comparator-hidden``, ``--cross-attn-*``, ``--head-dropout``,
   ``--attn-dropout``) y sus pesos se cargan de forma estricta con
   :func:`src.trainer.load_checkpoint` (``model_state_dict`` ya contiene
   backbone + cross-attention + cabeza, así que basta ``--comparator-ckpt``).
2. El vecino se busca por **similitud coseno** sobre el embedding global de la
   Fase 5 (:meth:`src.models.Jumbo.forward_features` + ``cat([jumbo, media de
   parches])`` normalizado L2), la misma métrica del re-ranking, o se fija a
   mano con ``--neighbor-index`` (sin k-NN).
3. Cada mapa de atención devuelto por ``S`` tiene forma
   ``(1, heads, J, J + num_patches)``; se recortan las ``J`` columnas propias
   (``kv_include_self=True``), se promedian cabezas, tokens jumbo *query* y
   rondas de cross-attention, se re-normaliza a ``[0, 1]`` y se interpola
   bilinealmente de la rejilla ``14 x 14`` a ``224 x 224``.
4. La composición usa ``matplotlib`` (colormap JET, figura 2x2, colorbar
   único) y ``PIL`` (``Image.blend`` para el *blend* lineal ``alpha``). No se
   usa OpenCV.

Estructura de salida (siempre fuera de ``/home``)::

    <output-dir>/
    ├── pair_test0000_nn0012.png   # una figura compuesta por par
    ├── config.json                # args + metadatos del checkpoint + pares
    └── logs/
        └── run.log                # eco de la consola (patrón de Fases 4-6)

Uso
---
::

    # ayuda completa (grupos: modelos, arquitectura, datos, selección del par,
    # visualización, salida / logging)
    env/bin/python scripts/visualize_attention.py --help

    # par por defecto: test[0] + su vecino k-NN de train
    env/bin/python scripts/visualize_attention.py \\
        --comparator-ckpt outputs/train_comparator/<run>/checkpoints/best.pt \\
        --size pico --output-dir outputs/visualize_attention/<run>

    # vecino concreto (se salta el k-NN) y otros ajustes de figura
    env/bin/python scripts/visualize_attention.py \\
        --comparator-ckpt outputs/train_comparator/<run>/checkpoints/best.pt \\
        --test-index 3 --neighbor-index 12 --alpha 0.6 --dpi 200 --no-colorbar

    # varios pares aleatorios
    env/bin/python scripts/visualize_attention.py \\
        --comparator-ckpt outputs/train_comparator/<run>/checkpoints/best.pt \\
        --random --num-pairs 5 --seed 0

Notas de implementación
-----------------------
* El modelo se mantiene **siempre** en ``eval()`` y bajo ``torch.no_grad()``:
  el *stochastic depth* del backbone (``drop_path_rate=0.1``) y los *dropouts*
  no deben inyectar ruido en una visualización interpretativa.
* ``--size`` y los hiperparámetros de arquitectura **deben** coincidir con el
  entrenamiento de la Fase 6; en caso contrario ``load_state_dict`` es
  estricto y el script falla con una pista explícita.
* ``--batch-size``/``--num-workers``/``--pin-memory`` sólo afectan al pase
  único de extracción de embeddings de *train* para el k-NN; con
  ``--neighbor-index`` el ``DataLoader`` ni se construye.
* Se usa la API actual de matplotlib (``matplotlib.colormaps[...]``); no se
  llama a ``plt.cm.get_cmap`` (deprecado).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

# Backend sin pantalla: imprescindible para escribir PNG en un servidor
# remoto/NAS donde no hay DISPLAY (debe fijarse antes de importar pyplot).
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from einops import rearrange  # noqa: E402
from matplotlib import cm as mpl_cm  # noqa: E402
from matplotlib import colors as mpl_colors  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

# ``python scripts/visualize_attention.py`` añade ``scripts/`` a ``sys.path``:
# se inserta la raíz del repo para poder importar el paquete ``src``.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import __version__  # noqa: E402
from src.comparator import (  # noqa: E402
    DEFAULT_CROSS_ATTN_DEPTH,
    DEFAULT_CROSS_ATTN_DIM_HEAD,
    DEFAULT_CROSS_ATTN_HEADS,
    DEFAULT_HEAD_DROPOUT,
    DEFAULT_HEAD_HIDDEN,
    PAIR_CLASSES,
    SAME_INDEX,
    build_comparator,
)
from src.dataset import (  # noqa: E402
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TephritidaeDataset,
    build_transforms,
)
from src.models import CLASS_NAMES, JUMBO_CONFIGS  # noqa: E402
from src.trainer import load_checkpoint, resolve_device, set_seed  # noqa: E402

LOGGER = logging.getLogger("visualize_attention")

# --------------------------------------------------------------------------- #
# 1. Constantes
# --------------------------------------------------------------------------- #
#: Plantilla del ``--output-dir`` por defecto (misma política que Fases 4-6).
DEFAULT_OUTPUT_TEMPLATE = "outputs/visualize_attention/{stamp}"

#: Colormap por defecto de los heatmaps (plan, sección 6).
DEFAULT_CMAP: str = "jet"

#: Peso del heatmap en el *blend* lineal (``0`` = sólo imagen, ``1`` = sólo mapa).
DEFAULT_ALPHA: float = 0.5

#: Resolución de guardado de la figura compuesta.
DEFAULT_DPI: int = 150

#: ``eps`` de la normalización min-max de cada mapa de atención.
NORMALIZE_EPS: float = 1e-8

#: Etiquetas de la decisión de ``S`` en el orden de los logits (``same``=0).
PAIR_LABELS: Tuple[str, str] = tuple(PAIR_CLASSES)  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# 2. Utilidades del script (patrón de las Fases 4-6)
# --------------------------------------------------------------------------- #
def resolve_output_dir(
    output_dir: Optional[str], stamp: Optional[str] = None
) -> Path:
    """Resuelve ``--output-dir`` (relativo a la raíz del repo) y avisa de ``/home``.

    Parameters
    ----------
    output_dir:
        Ruta pedida por el usuario o ``None`` para usar la plantilla por defecto
        (``outputs/visualize_attention/<YYYYmmdd-HHMMSS>``).
    stamp:
        Marca temporal a usar en la plantilla (``None`` = la actual).

    Returns
    -------
    pathlib.Path
        Ruta absoluta y resuelta del directorio de salida.
    """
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
    """Configura ``logging`` (consola + ``logs/run.log``); devuelve el fichero."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"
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


def resolve_data_root(data_root: str) -> Path:
    """Resuelve ``--data-root`` y comprueba que existan ``train/`` y ``test/``.

    Raises
    ------
    FileNotFoundError
        Si la ruta no contiene alguno de los splits ``train``/``test``.
    """
    path = Path(data_root).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    for split in ("train", "test"):
        if not (path / split).is_dir():
            raise FileNotFoundError(
                f"No existe el split '{split}' dentro de '{path}'. "
                "Revisa --data-root (por defecto data/processed)."
            )
    return path


def resolve_colormap(name: str):
    """Devuelve el colormap de matplotlib pedido (API actual, sin ``get_cmap``).

    Parameters
    ----------
    name:
        Nombre registrado en ``matplotlib.colormaps`` (``"jet"`` por defecto).

    Returns
    -------
    matplotlib.colors.Colormap
        Colormap listo para mapear ``[0, 1]`` -> RGBA.

    Raises
    ------
    ValueError
        Si el nombre no está registrado en matplotlib.
    """
    try:
        return matplotlib.colormaps[name]
    except KeyError:
        raise ValueError(
            f"Colormap desconocido: {name!r}. Opciones habituales: "
            "jet, viridis, magma, inferno, plasma, turbo."
        ) from None


def parameter_counts(model: torch.nn.Module) -> Tuple[int, int]:
    """``(total, entrenables)`` parámetros del modelo.

    En XAI la red se usa en ``eval()`` + ``torch.no_grad()``, pero ``S`` conserva
    por diseño ``cross_attn`` y ``head`` con ``requires_grad=True``: lo que debe
    estar a ``0`` es el **backbone** (``comparator.freeze()``), no el total.
    """
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    return int(total), int(trainable)


def _fmt_optional(value: Optional[float], digits: int = 4) -> str:
    """Formatea un ``float`` opcional para el log (``None`` -> ``"n/a"``)."""
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_similarity(value: Optional[float], digits: int = 4) -> str:
    """Formatea una similitud coseno con signo explícito (``None`` -> "n/a")."""
    if value is None:
        return "n/a"
    return f"{float(value):+.{digits}f}"


# --------------------------------------------------------------------------- #
# 3. Modelo: reconstrucción de S y carga estricta del checkpoint (plan §2)
# --------------------------------------------------------------------------- #
def _architecture_hint(args: argparse.Namespace) -> str:
    """Resumen de la arquitectura pedida, para los mensajes de error."""
    return (
        f"--size={args.size}, --comparator-hidden={args.comparator_hidden}, "
        f"--cross-attn-depth={args.cross_attn_depth}, "
        f"--cross-attn-heads={args.cross_attn_heads}, "
        f"--cross-attn-dim-head={args.cross_attn_dim_head}, "
        f"--head-dropout={args.head_dropout}, --attn-dropout={args.attn_dropout}"
    )


def build_comparator_model(
    args: argparse.Namespace, device: torch.device
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Construye ``S`` con la arquitectura de la Fase 6 y carga el ``best.pt``.

    Parameters
    ----------
    args:
        Argumentos del CLI (``--comparator-ckpt``, ``--size`` y arquitectura).
    device:
        Dispositivo de cómputo (el modelo se mueve antes de cargar los pesos).

    Returns
    -------
    tuple
        ``(comparator, metadata)`` con ``comparator`` en ``eval()`` y todo
        congelado, y ``metadata`` tal cual lo devuelve
        :func:`src.trainer.load_checkpoint` (``epoch``, ``best_metric``,
        ``monitor``, ``config``, ``history``, ``path``).

    Raises
    ------
    SystemExit
        Si el ``state_dict`` no encaja con la arquitectura pedida (el error se
        re-emite con la pista de qué banderas revisar).
    """
    comparator = build_comparator(
        arch=args.arch,
        size=args.size,
        hidden=args.comparator_hidden,
        cross_attn_depth=args.cross_attn_depth,
        cross_attn_heads=args.cross_attn_heads,
        cross_attn_dim_head=args.cross_attn_dim_head,
        dropout=args.attn_dropout,
        head_dropout=args.head_dropout,
        freeze_backbone=True,  # el backbone ya queda requires_grad=False
        device=device,
    )

    try:
        metadata = load_checkpoint(args.comparator_ckpt, comparator, device=device)
    except RuntimeError as exc:
        raise SystemExit(
            f"[error] Los pesos de '{args.comparator_ckpt}' no encajan en la red "
            f"S construida ({_architecture_hint(args)}):\n{exc}\n"
            "Revise --size y los hiperparámetros de --arquitectura: deben "
            "coincidir exactamente con el run de la Fase 6 que produjo el "
            "checkpoint."
        ) from exc

    # ``load_state_dict`` no restaura ``requires_grad``: ``freeze_backbone=True``
    # ya congeló el extractor, pero se refuerza de forma idempotente.
    comparator.freeze()
    comparator.eval()

    total, trainable = parameter_counts(comparator)
    backbone_total, backbone_trainable = parameter_counts(comparator.backbone)
    LOGGER.info(
        "S cargada: %s | epoch=%s | best %s=%s | parámetros=%s "
        "(backbone=%s congelado, cross-attn+cabeza=%s)",
        metadata.get("path"),
        metadata.get("epoch"),
        metadata.get("monitor") or "n/a",
        _fmt_optional(metadata.get("best_metric")),
        f"{total:,}",
        f"{backbone_total:,}",
        f"{trainable:,}",
    )
    if backbone_trainable != 0:
        LOGGER.warning(
            "El backbone de S conserva %s parámetros entrenables; se esperaba 0 "
            "para XAI. Se fuerza freeze() + eval() + torch.no_grad().",
            f"{backbone_trainable:,}",
        )
    return comparator, metadata


# --------------------------------------------------------------------------- #
# 4. Datos: datasets deterministas y k-NN por coseno (plan §3)
# --------------------------------------------------------------------------- #
def build_datasets(data_root: Path) -> Tuple[TephritidaeDataset, TephritidaeDataset]:
    """Crea ``train``/``test`` con el preproceso determinista (ToTensor+Normalize).

    Raises
    ------
    ValueError
        Si el orden de clases de algún split difiere de ``CLASS_NAMES``
        (``af``=0, ``cc``=1): los índices deben ser los del entrenamiento.
    """
    transform = build_transforms(train=False)
    train_ds = TephritidaeDataset(str(data_root / "train"), transform=transform)
    test_ds = TephritidaeDataset(str(data_root / "test"), transform=transform)

    for name, dataset in (("train", train_ds), ("test", test_ds)):
        if tuple(dataset.classes) != tuple(CLASS_NAMES):
            raise ValueError(
                f"El split {name} tiene clases {list(dataset.classes)}; se "
                f"esperaba {list(CLASS_NAMES)} (af=0, cc=1) para que los "
                "índices coincidan con el clasificador entrenado."
            )

    def _counts(dataset: TephritidaeDataset) -> Dict[str, int]:
        return {
            name: int((dataset.class_array == index).sum())
            for index, name in enumerate(CLASS_NAMES)
        }

    LOGGER.info(
        "Datos: train=%d %s | test=%d %s",
        len(train_ds),
        _counts(train_ds),
        len(test_ds),
        _counts(test_ds),
    )
    return train_ds, test_ds


def build_train_loader(
    train_ds: TephritidaeDataset, args: argparse.Namespace
) -> DataLoader:
    """``DataLoader`` **secuencial** de train (``shuffle=False``) para el k-NN.

    Sin mezclar, la fila ``i`` de la matriz de embeddings coincide con
    ``train_ds.samples[i]``: es lo que permite recuperar la imagen del vecino
    ``j`` con ``train_ds[j]`` y pasarla a la comparadora ``S``.
    """
    return DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=bool(args.pin_memory),
    )


def global_embedding(z: torch.Tensor, jumbo_tokens: int) -> torch.Tensor:
    """Embedding global de la Fase 5 a partir de ``forward_features``.

    Reproduce la entrada de ``Jumbo.forward_head`` (misma definición que el
    re-ranking, ``scripts/run_reranking.py`` §5)::

        e = normalize(cat([z[:, :J].flatten(1), z[:, J:].mean(1)]), p=2, dim=1)

    Parameters
    ----------
    z:
        Salida de ``backbone.forward_features`` ``(B, J + num_patches, d)``.
    jumbo_tokens:
        ``J`` (número de tokens jumbo del backbone).

    Returns
    -------
    torch.Tensor
        ``(B, (J + 1) * d)`` normalizado L2 (en ``float32``).

    Raises
    ------
    ValueError
        Si ``z`` no es tridimensional o ``jumbo_tokens`` no está en ``[1, T)``.
    """
    if z.dim() != 3:
        raise ValueError(
            f"forward_features debe devolver (B, T, d); se recibió {tuple(z.shape)}."
        )
    if not 0 < int(jumbo_tokens) < int(z.size(1)):
        raise ValueError(
            f"jumbo_tokens={jumbo_tokens} fuera de rango para T={int(z.size(1))}."
        )
    features = torch.cat(
        [z[:, : int(jumbo_tokens)].flatten(1), z[:, int(jumbo_tokens) :].mean(dim=1)],
        dim=1,
    )
    return F.normalize(features, p=2, dim=1)


@torch.no_grad()
def extract_train_embeddings(
    comparator: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    """Embeddings normalizados de todo el split de train, en un solo pase.

    Se usa el backbone **congelado** de ``S`` (``comparator.backbone``), que es
    el mismo extractor que consume la cabeza del clasificador ``C``: así el
    vecino es consistente con el pipeline de re-ranking de la Fase 5.

    Returns
    -------
    torch.Tensor
        ``(N_train, D)`` con ``D = (J + 1) * embed_dim`` en CPU.
    """
    comparator.eval()
    jumbo_tokens = int(comparator.J)
    chunks: List[torch.Tensor] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        z = comparator.backbone.forward_features(images)
        chunks.append(global_embedding(z, jumbo_tokens).float().cpu())
    if not chunks:
        raise ValueError("El DataLoader de train no devolvió ningún lote.")
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def image_embedding(
    comparator: torch.nn.Module, image: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Embedding global normalizado de una imagen ``(3, H, W)`` -> ``(D,)``."""
    z = comparator.backbone.forward_features(image.unsqueeze(0).to(device))
    return global_embedding(z, int(comparator.J)).float().cpu().squeeze(0)


def nearest_neighbor(
    E_train: torch.Tensor, e_test: torch.Tensor
) -> Tuple[int, float]:
    """Vecino de train con mayor similitud coseno (producto punto).

    ``E_train`` y ``e_test`` ya están normalizados L2, así que el producto
    punto **es** el coseno (misma métrica que el re-ranking de la Fase 5).

    Returns
    -------
    tuple
        ``(idx_nn, similitud)``; en empates gana el índice menor
        (``argmax`` de PyTorch).
    """
    if E_train.dim() != 2 or e_test.dim() != 1:
        raise ValueError(
            "Formas inesperadas en el k-NN: "
            f"E_train={tuple(E_train.shape)}, e_test={tuple(e_test.shape)}."
        )
    if E_train.size(1) != e_test.size(0):
        raise ValueError(
            f"Dimensión incompatible: E_train D={int(E_train.size(1))} frente a "
            f"e_test D={int(e_test.size(0))}."
        )
    similarities = E_train @ e_test
    idx_nn = int(torch.argmax(similarities).item())
    return idx_nn, float(similarities[idx_nn].item())


def select_test_indices(
    args: argparse.Namespace, test_ds: TephritidaeDataset
) -> List[int]:
    """Índices de test a visualizar (``--test-index``/``--random``/``--num-pairs``).

    Returns
    -------
    list[int]
        ``--num-pairs`` índices válidos; con ``--random`` son una muestra sin
        reemplazo (``random.Random(--seed)``), en otro caso consecutivos desde
        ``--test-index``.

    Raises
    ------
    SystemExit
        Si algún índice cae fuera de ``[0, len(test_ds))`` o se piden más pares
        que imágenes hay.
    """
    total = len(test_ds)
    num_pairs = int(args.num_pairs)
    if num_pairs > total:
        raise SystemExit(
            f"[error] --num-pairs={num_pairs} supera el tamaño del split de test "
            f"({total})."
        )

    if args.random:
        if int(args.test_index) != 0:
            LOGGER.warning(
                "--random ignora --test-index=%d: los índices se muestrean con "
                "random.Random(--seed=%d).",
                int(args.test_index),
                int(args.seed),
            )
        rng = random.Random(int(args.seed))
        indices = rng.sample(range(total), num_pairs)
        LOGGER.info(
            "Índices de test muestreados (seed=%d): %s", int(args.seed), indices
        )
        return indices

    start = int(args.test_index)
    if not 0 <= start < total:
        raise SystemExit(
            f"[error] --test-index={start} fuera de rango: el split de test tiene "
            f"{total} imágenes (índices 0..{total - 1})."
        )
    indices = [start + offset for offset in range(num_pairs)]
    if indices[-1] >= total:
        raise SystemExit(
            f"[error] --num-pairs={num_pairs} desde --test-index={start} excede "
            f"el split de test ({total} imágenes)."
        )
    return indices


def pair_filename(
    idx_test: int,
    idx_nn: int,
    random_pick: bool = False,
    used: Optional[set] = None,
) -> str:
    """Nombre del PNG de un par: ``pair_test0000_nn0012.png`` (+ sufijos).

    Parameters
    ----------
    idx_test, idx_nn:
        Índices del par (se rellenan con ceros a 4 dígitos).
    random_pick:
        Si es ``True`` añade el sufijo ``_rnd`` (el par salió de ``--random``).
    used:
        Conjunto mutable con los nombres ya emitidos; si el nombre choca se
        añade ``_2``, ``_3``, ...

    Returns
    -------
    str
        Nombre de fichero (sin directorio) terminado en ``.png``.
    """
    stem = f"pair_test{int(idx_test):04d}_nn{int(idx_nn):04d}"
    if random_pick:
        stem = f"{stem}_rnd"
    candidate = f"{stem}.png"
    if used is not None:
        counter = 2
        while candidate in used:
            candidate = f"{stem}_{counter}.png"
            counter += 1
        used.add(candidate)
    return candidate


# --------------------------------------------------------------------------- #
# 5. Atención cruzada: forward, reducción e interpolación (plan §4)
# --------------------------------------------------------------------------- #
def validate_attention_maps(
    attn_maps: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    comparator: torch.nn.Module,
    batch_size: int = 1,
) -> None:
    """Comprueba el contrato de ``forward(..., return_attn=True)``.

    Se espera una lista de ``cross_attn_depth`` tuplas ``(attn_1_2, attn_2_1)``
    y, en cada mapa, ``(B, heads, J, J + num_patches)`` (o
    ``(B, heads, J, num_patches)`` si el checkpoint se entrenó con
    ``kv_include_self=False``).

    Raises
    ------
    ValueError
        Si la longitud de la lista o las formas no encajan con ``S``.
    """
    depth = int(comparator.cross_attn_depth)
    jumbo_tokens = int(comparator.J)
    num_patches = int(comparator.num_patches)
    if len(attn_maps) != depth:
        raise ValueError(
            f"attn_maps tiene longitud {len(attn_maps)}; se esperaban "
            f"{depth} rondas (cross_attn_depth)."
        )

    for index, pair in enumerate(attn_maps):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"attn_maps[{index}] debe ser (attn_1_2, attn_2_1); se recibió "
                f"{type(pair).__name__}."
            )
        for name, attn in zip(("attn_1_2", "attn_2_1"), pair):
            if attn is None or attn.dim() != 4:
                raise ValueError(
                    f"attn_maps[{index}].{name} debe ser un tensor 4-D "
                    f"(B, heads, J, claves); se recibió "
                    f"{None if attn is None else tuple(attn.shape)}."
                )
            if int(attn.size(0)) != int(batch_size):
                raise ValueError(
                    f"attn_maps[{index}].{name} tiene batch={int(attn.size(0))}; "
                    f"se esperaba {batch_size}."
                )
            if int(attn.size(2)) != jumbo_tokens:
                raise ValueError(
                    f"attn_maps[{index}].{name} tiene {int(attn.size(2))} queries; "
                    f"se esperaban J={jumbo_tokens} tokens jumbo."
                )
            keys = int(attn.size(-1))
            if keys not in (num_patches, jumbo_tokens + num_patches):
                raise ValueError(
                    f"attn_maps[{index}].{name} tiene {keys} claves; se esperaba "
                    f"{num_patches} (kv_include_self=False) o "
                    f"{jumbo_tokens + num_patches} (kv_include_self=True)."
                )


@torch.no_grad()
def run_pair_forward(
    comparator: torch.nn.Module,
    x1: torch.Tensor,
    x2: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """``S(x1, x2, return_attn=True)`` en ``eval()`` y ``no_grad()``.

    Returns
    -------
    tuple
        ``(logits, attn_maps)`` con ``logits`` ``(1, 2)`` (``[same,
        different]``) y ``attn_maps`` ya validados.
    """
    comparator.eval()
    x1b = x1.unsqueeze(0).to(device)
    x2b = x2.unsqueeze(0).to(device)
    logits, attn_maps = comparator(x1b, x2b, return_attn=True)
    attn_maps = list(attn_maps or [])
    validate_attention_maps(attn_maps, comparator, batch_size=1)
    return logits, attn_maps


def reduce_attention_map(
    attn: torch.Tensor,
    jumbo_tokens: int,
    grid: Tuple[int, int],
) -> torch.Tensor:
    """Reduce un mapa ``(1, heads, J, claves)`` a una rejilla ``(h, w)``.

    Pasos (plan, sección 4):

    1. recortar las ``jumbo_tokens`` columnas propias (las claves son ``[jumbo
       propios | parches de la otra imagen]``), quedándose con los parches;
    2. promediar cabezas y tokens jumbo *query* -> ``(1, num_patches)``;
    3. reconstruir la rejilla con ``rearrange(..., "b (h w) -> b h w")``;
    4. normalizar a ``[0, 1]`` (min-max con ``eps``).

    Returns
    -------
    torch.Tensor
        ``(h, w)`` en ``float32`` dentro de ``[0, 1]``, sin ``NaN``.

    Raises
    ------
    ValueError
        Si las dimensiones no encajan con ``jumbo_tokens``/``grid``.
    """
    if attn.dim() != 4:
        raise ValueError(
            "Cada mapa de atención debe ser (B, heads, J, claves); se recibió "
            f"{tuple(attn.shape)}."
        )
    num_patches = int(grid[0]) * int(grid[1])
    keys = int(attn.size(-1))
    if keys == int(jumbo_tokens) + num_patches:
        attn = attn[..., int(jumbo_tokens) :]
    elif keys != num_patches:
        raise ValueError(
            f"Número de claves inesperado: {keys} (J={jumbo_tokens}, "
            f"num_patches={num_patches})."
        )

    # (1, heads, J, num_patches) -> medias sobre cabezas y queries jumbo.
    pooled = attn.float().mean(dim=1).mean(dim=1)  # (1, num_patches)
    if int(pooled.size(0)) != 1:
        raise ValueError(
            "Se esperaba batch=1 para el mapa reducido; se recibió "
            f"{int(pooled.size(0))}."
        )

    heatmap = rearrange(
        pooled, "b (h w) -> b h w", h=int(grid[0]), w=int(grid[1])
    ).squeeze(0)
    minimum = float(heatmap.min().item())
    maximum = float(heatmap.max().item())
    return (heatmap - minimum) / (maximum - minimum + NORMALIZE_EPS)


def cross_attention_heatmaps(
    attn_maps: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    jumbo_tokens: int,
    grid: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mapas ``img1 -> img2`` y ``img2 -> img1`` promediados sobre las rondas.

    ``map_12 = attn_1_2[..., J:]`` (los jumbo de img1 atendiendo a los parches
    de img2) y ``map_21 = attn_2_1[..., J:]`` (al revés). El mapa final de cada
    dirección es la media de los mapas reducidos de las ``cross_attn_depth``
    rondas: un único mapa interpretable por dirección.

    Returns
    -------
    tuple
        ``(H12, H21)``, cada uno ``(h, w)`` en ``[0, 1]``.
    """
    if not attn_maps:
        raise ValueError("attn_maps está vacío: no hay mapas de atención que reducir.")
    maps_12: List[torch.Tensor] = []
    maps_21: List[torch.Tensor] = []
    for attn_1_2, attn_2_1 in attn_maps:
        maps_12.append(reduce_attention_map(attn_1_2, jumbo_tokens, grid))
        maps_21.append(reduce_attention_map(attn_2_1, jumbo_tokens, grid))
    H12 = torch.stack(maps_12, dim=0).mean(dim=0)
    H21 = torch.stack(maps_21, dim=0).mean(dim=0)
    return H12, H21


def upsample_heatmap(
    heatmap: torch.Tensor, size: Optional[int] = None
) -> torch.Tensor:
    """Interpola bilinealmente un mapa ``(h, w)`` a ``size x size`` (224).

    ``size`` por defecto es :data:`src.dataset.IMAGE_SIZE`, el tamaño de las
    imágenes preprocesadas, para poder superponer el heatmap 1:1 sobre la foto.

    Returns
    -------
    torch.Tensor
        ``(size, size)`` en ``[0, 1]`` (se recorta con ``clamp`` para blindar
        los bordes del *bilinear*).
    """
    target = int(size if size is not None else IMAGE_SIZE)
    resized = F.interpolate(
        heatmap.float().unsqueeze(0).unsqueeze(0),
        size=(target, target),
        mode="bilinear",
        align_corners=False,
    )
    return resized.squeeze(0).squeeze(0).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
# 6. Visualización con matplotlib + PIL (plan §5)
# --------------------------------------------------------------------------- #
def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Invierte ``Normalize(IMAGENET_MEAN, IMAGENET_STD)`` -> ``uint8 (H, W, 3)``.

    El preproceso de test es exactamente ``ToTensor + Normalize``, así que la
    inversa es ``x = x * std + mean`` canal a canal (sin pérdida apreciable).

    Parameters
    ----------
    tensor:
        Imagen normalizada ``(3, H, W)`` tal como sale del dataset.

    Returns
    -------
    numpy.ndarray
        Imagen RGB ``(H, W, 3)`` en ``uint8``, lista para ``imshow``/PIL.

    Raises
    ------
    ValueError
        Si el tensor no es ``(3, H, W)``.
    """
    if tensor.dim() != 3 or int(tensor.size(0)) != 3:
        raise ValueError(
            f"Se esperaba una imagen (3, H, W); se recibió {tuple(tensor.shape)}."
        )
    image = tensor.detach().cpu().clone()
    for channel, (mean, std) in enumerate(zip(IMAGENET_MEAN, IMAGENET_STD)):
        image[channel] = image[channel] * float(std) + float(mean)
    image = image.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (image * 255.0).round().astype(np.uint8)


def heat_to_rgb(heatmap: np.ndarray, cmap) -> np.ndarray:
    """Aplica el colormap a un mapa ``(H, W)`` en ``[0, 1]`` -> ``uint8 (H, W, 3)``."""
    rgba = cmap(np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0))
    return (rgba[..., :3] * 255.0).round().astype(np.uint8)


def blend_overlay(image: np.ndarray, heat_rgb: np.ndarray, alpha: float) -> np.ndarray:
    """*Blend* lineal ``alpha * heat + (1 - alpha) * image`` usando PIL.

    ``PIL.Image.blend(im1, im2, alpha)`` devuelve ``im1 * (1 - alpha) + im2 *
    alpha``, exactamente el peso pedido por ``--alpha`` sin necesidad de OpenCV.

    Parameters
    ----------
    image:
        Imagen RGB ``(H, W, 3)`` en ``uint8``.
    heat_rgb:
        Heatmap coloreado ``(H, W, 3)`` en ``uint8`` (mismo tamaño que ``image``).
    alpha:
        Peso del heatmap en ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Superposición ``(H, W, 3)`` en ``uint8``.

    Raises
    ------
    ValueError
        Si las formas no coinciden o ``alpha`` está fuera de ``[0, 1]``.
    """
    if image.shape != heat_rgb.shape:
        raise ValueError(
            f"El heatmap {heat_rgb.shape} y la imagen {image.shape} deben "
            "coincidir en tamaño."
        )
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha debe estar en [0, 1]; se recibió {alpha}.")
    # ``fromarray`` infiere el modo del ndarray ``uint8 (H, W, 3)`` (= "RGB");
    # no se pasa ``mode=`` porque Pillow >= 11.3 lo tiene deprecado.
    base = Image.fromarray(np.ascontiguousarray(image))
    overlay = Image.fromarray(np.ascontiguousarray(heat_rgb))
    return np.array(Image.blend(base, overlay, alpha), dtype=np.uint8)


def render_pair_figure(
    *,
    image1: np.ndarray,
    image2: np.ndarray,
    heat_12: np.ndarray,
    heat_21: np.ndarray,
    title_image1: str,
    title_image2: str,
    title_dir_2_1: str,
    title_dir_1_2: str,
    suptitle: str,
    cmap,
    alpha: float,
    dpi: int,
    show_colorbar: bool,
    output_path: Path,
) -> Path:
    """Compone y guarda la figura ``2 x 2`` del par (plan, sección 5).

    Distribución de paneles::

        (0,0) imagen 1 (test)        (0,1) imagen 2 (train)
        (1,0) imagen 1 + H21         (1,1) imagen 2 + H12

    Parameters
    ----------
    image1, image2:
        Imágenes RGB ``(224, 224, 3)`` en ``uint8`` (ya desnormalizadas).
    heat_12, heat_21:
        Mapas interpolados ``(224, 224)`` en ``[0, 1]``; ``heat_12`` es la
        atención de img1 sobre los parches de img2 y ``heat_21`` la inversa.
    title_image1, title_image2:
        Títulos de las dos imágenes originales.
    title_dir_2_1, title_dir_1_2:
        Títulos de los dos paneles con heatmap (dirección de la atención).
    suptitle:
        Texto superior con afinidad, logits, predicción y etiqueta real.
    cmap:
        Colormap de matplotlib (``jet`` por defecto).
    alpha:
        Peso del heatmap en el *blend* con PIL.
    dpi:
        Resolución de guardado.
    show_colorbar:
        Si es ``True`` añade un único colorbar a la derecha de la figura.
    output_path:
        Ruta del PNG a escribir.

    Returns
    -------
    pathlib.Path
        El mismo ``output_path`` (ya escrito).
    """
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 11.5), squeeze=False)

    panels = (
        (axes[0][0], image1, title_image1),
        (axes[0][1], image2, title_image2),
        (
            axes[1][0],
            blend_overlay(image1, heat_to_rgb(heat_21, cmap), alpha),
            title_dir_2_1,
        ),
        (
            axes[1][1],
            blend_overlay(image2, heat_to_rgb(heat_12, cmap), alpha),
            title_dir_1_2,
        ),
    )
    for axis, picture, title in panels:
        axis.imshow(picture, interpolation="nearest")
        axis.set_title(title, fontsize=9.5)
        axis.axis("off")

    if show_colorbar:
        scalar = mpl_cm.ScalarMappable(
            norm=mpl_colors.Normalize(vmin=0.0, vmax=1.0), cmap=cmap
        )
        scalar.set_array(np.concatenate([heat_12.ravel(), heat_21.ravel()]))
        # ``ax=<todas las hachas>`` hace que el colorbar abarque las dos filas;
        # ``aspect`` alto lo deja fino y alineado con la figura.
        bar = figure.colorbar(
            scalar, ax=axes.ravel().tolist(), aspect=40, pad=0.02
        )
        bar.set_label("atención cruzada normalizada [0, 1]", fontsize=9)
        bar.ax.tick_params(labelsize=8)

    figure.suptitle(suptitle, fontsize=10.5)
    figure.savefig(output_path, dpi=int(dpi), bbox_inches="tight")
    plt.close(figure)
    return output_path


def describe_png(path: Path) -> Dict[str, Any]:
    """Reabre el PNG con PIL y devuelve ``{"size", "mode", "bytes"}``.

    Es la comprobación barata de que el artefacto existe y es una imagen legible
    (matplotlib escribe PNG en RGBA); la usa el log final de cada par.
    """
    with Image.open(path) as handle:
        handle.load()
        payload: Dict[str, Any] = {
            "size": [int(handle.width), int(handle.height)],
            "mode": str(handle.mode),
            "bytes": int(path.stat().st_size),
        }
    return payload


# --------------------------------------------------------------------------- #
# 7. Argumentos (plan, sección 6)
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el ``argparse`` agrupado del script (plan, sección 6)."""
    parser = argparse.ArgumentParser(
        description=(
            "Fase 8 (XAI): visualiza la atención cruzada de la red comparadora "
            "S sobre un par (imagen de test + su vecino k-NN de train) y "
            "escribe una figura 2x2 por par en --output-dir."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--arch", default="jumbo", help="Arquitectura del modelo")

    models = parser.add_argument_group("modelos")
    models.add_argument(
        "--comparator-ckpt",
        required=True,
        help=(
            "Checkpoint best.pt de la Fase 6 (formato save_checkpoint). Su "
            "model_state_dict ya incluye backbone + cross-attention + cabeza."
        ),
    )

    architecture = parser.add_argument_group(
        "arquitectura",
        "Deben coincidir con el run de la Fase 6 o load_state_dict falla.",
    )
    architecture.add_argument(
        "--size",
        default="pico",
        choices=sorted(JUMBO_CONFIGS),
        help="Tamaño Jumbo del backbone de S.",
    )
    architecture.add_argument(
        "--comparator-hidden",
        type=int,
        default=DEFAULT_HEAD_HIDDEN,
        help="Neuronas ocultas de la cabeza de S.",
    )
    architecture.add_argument(
        "--cross-attn-depth",
        type=int,
        default=DEFAULT_CROSS_ATTN_DEPTH,
        help="Rondas de cross-attention de S.",
    )
    architecture.add_argument(
        "--cross-attn-heads",
        type=int,
        default=DEFAULT_CROSS_ATTN_HEADS,
        help="Cabezas de la cross-attention de S.",
    )
    architecture.add_argument(
        "--cross-attn-dim-head",
        type=int,
        default=DEFAULT_CROSS_ATTN_DIM_HEAD,
        help="Dimensión por cabeza de la cross-attention de S.",
    )
    architecture.add_argument(
        "--head-dropout",
        type=float,
        default=DEFAULT_HEAD_DROPOUT,
        help="Dropout de la cabeza de decisión de S.",
    )
    architecture.add_argument(
        "--attn-dropout",
        type=float,
        default=0.0,
        help="Dropout de las probabilidades de atención cruzada.",
    )

    data = parser.add_argument_group("datos")
    data.add_argument(
        "--data-root",
        default="data/processed",
        help="Raíz con los splits train/ y test/ (relativa a la raíz del repo).",
    )
    data.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch del pase único de embeddings de train (k-NN).",
    )
    data.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Workers del DataLoader de train (0 al depurar).",
    )
    data.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pin_memory del DataLoader (desactivar con --no-pin-memory).",
    )

    pair = parser.add_argument_group("selección del par")
    pair.add_argument(
        "--test-index",
        type=int,
        default=0,
        help="Índice de la imagen de test a visualizar (0-based).",
    )
    pair.add_argument(
        "--neighbor-index",
        type=int,
        default=None,
        help=(
            "Índice fijo del vecino en train; si se omite se busca el vecino "
            "de mayor similitud coseno (misma métrica que la Fase 5)."
        ),
    )
    pair.add_argument(
        "--random",
        action="store_true",
        help=(
            "Muestrea los índices de test con random.Random(--seed) en vez de "
            "usar --test-index."
        ),
    )
    pair.add_argument(
        "--num-pairs",
        type=int,
        default=1,
        help="Número de pares (y por tanto de PNG) a generar.",
    )
    pair.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla global y del muestreo --random.",
    )

    visualization = parser.add_argument_group("visualización")
    visualization.add_argument(
        "--cmap",
        default=DEFAULT_CMAP,
        help="Colormap de matplotlib para los heatmaps (jet, viridis, turbo...).",
    )
    visualization.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=(
            "Peso del heatmap en el blend con la imagen (0 = sólo foto, "
            "1 = sólo mapa)."
        ),
    )
    visualization.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="Resolución de guardado de la figura compuesta.",
    )
    visualization.add_argument(
        "--no-colorbar",
        action="store_true",
        help="Omite el colorbar único de la figura.",
    )

    output = parser.add_argument_group("salida / logging")
    output.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directorio de artefactos (por defecto "
            f"{DEFAULT_OUTPUT_TEMPLATE.format(stamp='<YYYYmmdd-HHMMSS>')})."
        ),
    )
    output.add_argument(
        "--device",
        default="auto",
        help="Dispositivo: auto (cuda -> mps -> cpu), cuda, mps o cpu.",
    )
    return parser


# --------------------------------------------------------------------------- #
# 8. Un par: k-NN (o índice fijo), forward con atención y figura (plan §4-§5)
# --------------------------------------------------------------------------- #
def _class_name(index: int) -> str:
    """Nombre de clase para ``CLASS_NAMES`` (``af``/``cc``), con respaldo."""
    index = int(index)
    if 0 <= index < len(CLASS_NAMES):
        return CLASS_NAMES[index]
    return f"clase{index}"


def visualize_pair(
    *,
    comparator: torch.nn.Module,
    test_ds: TephritidaeDataset,
    train_ds: TephritidaeDataset,
    args: argparse.Namespace,
    device: torch.device,
    cmap,
    output_dir: Path,
    idx_test: int,
    E_train: Optional[torch.Tensor],
    used_names: Optional[set] = None,
) -> Dict[str, Any]:
    """Genera el PNG de un par y devuelve su registro para ``config.json``.

    Flujo: imagen de test -> (vecino fijo o k-NN coseno) -> ``S(x1, x2,
    return_attn=True)`` -> mapas reducidos ``H12``/``H21`` -> interpolación a
    ``224 x 224`` -> figura ``2 x 2`` con *blend* PIL.

    Parameters
    ----------
    comparator:
        Red ``S`` en ``eval()`` con el backbone congelado.
    test_ds, train_ds:
        Datasets con el preproceso determinista de test.
    args:
        Argumentos del CLI (``neighbor_index``, ``alpha``, ``dpi``...).
    device:
        Dispositivo de cómputo.
    cmap:
        Colormap de matplotlib ya resuelto.
    output_dir:
        Directorio donde se escribe el PNG.
    idx_test:
        Índice de la imagen de test.
    E_train:
        ``(N_train, D)`` embeddings de train normalizados; obligatorio salvo con
        ``--neighbor-index``.
    used_names:
        Conjunto mutable con los nombres de fichero ya usados (evita colisiones).

    Returns
    -------
    dict
        Registro serializable: índices/rutas/clases del par, similitud coseno,
        logits, afinidad, predicción, etiqueta real y metadatos del PNG.

    Raises
    ------
    SystemExit
        Si ``--neighbor-index`` cae fuera del split de train o falta ``E_train``.
    """
    image1, label1 = test_ds[int(idx_test)]
    label1 = int(label1)

    if args.neighbor_index is None:
        if E_train is None:
            raise SystemExit(
                "[error] Sin --neighbor-index se necesita la matriz de embeddings "
                "de train para el k-NN, y no se calculó (revise --data-root)."
            )
        e_test = image_embedding(comparator, image1, device)
        idx_nn, similarity = nearest_neighbor(E_train, e_test)
        neighbor_source = "k-NN coseno"
    else:
        idx_nn = int(args.neighbor_index)
        if not 0 <= idx_nn < len(train_ds):
            raise SystemExit(
                f"[error] --neighbor-index={idx_nn} fuera de rango: el split de "
                f"train tiene {len(train_ds)} imágenes (0..{len(train_ds) - 1})."
            )
        similarity = None
        neighbor_source = "--neighbor-index"

    image2, label2 = train_ds[idx_nn]
    label2 = int(label2)

    logits, attn_maps = run_pair_forward(comparator, image1, image2, device)
    probabilities = torch.softmax(logits.detach().float(), dim=-1)[0]
    affinity = float(probabilities[SAME_INDEX].item())
    pred_index = int(torch.argmax(probabilities).item())
    same_class = bool(label1 == label2)
    target_index = SAME_INDEX if same_class else 1
    label_pair = PAIR_LABELS[target_index]

    jumbo_tokens = int(comparator.J)
    grid = (
        int(comparator.backbone.grid_size[0]),
        int(comparator.backbone.grid_size[1]),
    )
    H12, H21 = cross_attention_heatmaps(attn_maps, jumbo_tokens, grid)
    heat_12 = upsample_heatmap(H12).cpu().numpy()
    heat_21 = upsample_heatmap(H21).cpu().numpy()

    display1 = denormalize_image(image1)
    display2 = denormalize_image(image2)

    sim_text = _fmt_similarity(similarity)
    suptitle = (
        f"affinity={affinity:.4f} (P same) | "
        f"logits=[{float(logits[0, 0]):+.3f}, {float(logits[0, 1]):+.3f}] | "
        f"pred={PAIR_LABELS[pred_index]} | etiqueta={label_pair} | cos={sim_text}"
    )

    filename = pair_filename(
        idx_test, idx_nn, random_pick=bool(args.random), used=used_names
    )
    output_path = render_pair_figure(
        image1=display1,
        image2=display2,
        heat_12=heat_12,
        heat_21=heat_21,
        title_image1=f"img1 (test #{int(idx_test)}) · {_class_name(label1)}",
        title_image2=(
            f"img2 (train #{idx_nn}, {neighbor_source}) · {_class_name(label2)}"
        ),
        title_dir_2_1="img2 → img1 (atención de img2 sobre img1)",
        title_dir_1_2="img1 → img2 (atención de img1 sobre img2)",
        suptitle=suptitle,
        cmap=cmap,
        alpha=float(args.alpha),
        dpi=int(args.dpi),
        show_colorbar=not bool(args.no_colorbar),
        output_path=output_dir / filename,
    )
    png = describe_png(output_path)

    LOGGER.info(
        "Par test#%d(%s) -> train#%d(%s) | cos=%s | affinity=%.4f | pred=%s | "
        "etiqueta=%s | %s %dx%d (%s, %.1f KiB)",
        int(idx_test),
        _class_name(label1),
        idx_nn,
        _class_name(label2),
        sim_text,
        affinity,
        PAIR_LABELS[pred_index],
        label_pair,
        filename,
        png["size"][0],
        png["size"][1],
        png["mode"],
        png["bytes"] / 1024.0,
    )
    if pred_index != target_index:
        LOGGER.warning(
            "  ↳ S se equivoca en este par: pred=%s pero la etiqueta es %s.",
            PAIR_LABELS[pred_index],
            label_pair,
        )

    return {
        "test_index": int(idx_test),
        "test_path": str(test_ds.samples[int(idx_test)][0]),
        "test_class": _class_name(label1),
        "test_label": label1,
        "neighbor_index": idx_nn,
        "neighbor_source": neighbor_source,
        "neighbor_path": str(train_ds.samples[idx_nn][0]),
        "neighbor_class": _class_name(label2),
        "neighbor_label": label2,
        "neighbor_similarity": similarity,
        "same_class": same_class,
        "label": label_pair,
        "logits": {
            PAIR_LABELS[0]: float(logits[0, 0]),
            PAIR_LABELS[1]: float(logits[0, 1]),
        },
        "affinity": affinity,
        "prediction": PAIR_LABELS[pred_index],
        "attn_rounds": int(len(attn_maps)),
        "attn_heads": int(attn_maps[0][0].size(1)) if attn_maps else 0,
        "heatmap_grid": [int(grid[0]), int(grid[1])],
        "heatmap_size": [int(heat_12.shape[0]), int(heat_12.shape[1])],
        "output": filename,
        "png": png,
    }


# --------------------------------------------------------------------------- #
# 9. config.json y orquestación (plan, secciones 7-8)
# --------------------------------------------------------------------------- #
def build_config_payload(
    *,
    args: argparse.Namespace,
    metadata: Dict[str, Any],
    device: torch.device,
    comparator: torch.nn.Module,
    data_root: Path,
    train_size: int,
    test_size: int,
    cmap_name: str,
    log_file: Path,
    pairs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Payload de ``config.json``: args + metadatos de ``S`` + pares elegidos.

    Returns
    -------
    dict
        Serializable con ``json.dump`` (todo ``str``/``int``/``float``/``bool``
        o contenedores de éstos).
    """
    grid = (
        int(comparator.backbone.grid_size[0]),
        int(comparator.backbone.grid_size[1]),
    )
    return {
        "script": "scripts/visualize_attention.py",
        "version": __version__,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "argv": list(sys.argv),
        "args": {key: value for key, value in vars(args).items()},
        "device": str(device),
        "log_file": str(log_file),
        "checkpoint": {
            "path": str(metadata.get("path") or args.comparator_ckpt),
            "epoch": metadata.get("epoch"),
            "best_metric": metadata.get("best_metric"),
            "monitor": metadata.get("monitor"),
            "config": metadata.get("config"),
        },
        "jumbo": {
            "size": str(args.size),
            "embed_dim": int(comparator.embed_dim),
            "J": int(comparator.J),
            "num_patches": int(comparator.num_patches),
            "feature_dim": int(comparator.feature_dim),
            "grid": [grid[0], grid[1]],
            "cross_attn_depth": int(comparator.cross_attn_depth),
            "cross_attn_heads": int(comparator.cross_attn_heads),
            "cross_attn_dim_head": int(comparator.cross_attn_dim_head),
        },
        "data": {
            "root": str(data_root),
            "n_train": int(train_size),
            "n_test": int(test_size),
            "classes": list(CLASS_NAMES),
        },
        "visualization": {
            "cmap": cmap_name,
            "alpha": float(args.alpha),
            "dpi": int(args.dpi),
            "colorbar": not bool(args.no_colorbar),
            "image_size": int(IMAGE_SIZE),
        },
        "pairs": list(pairs),
    }


def _validate_args(args: argparse.Namespace) -> None:
    """Valida los rangos del CLI antes de cargar el checkpoint.

    Raises
    ------
    SystemExit
        Si ``--num-pairs``/``--batch-size``/``--dpi`` no son positivos, si
        ``--alpha`` sale de ``[0, 1]`` o si ``--seed``/``--num-workers`` son
        negativos.
    """
    if int(args.num_pairs) < 1:
        raise SystemExit(
            f"[error] --num-pairs debe ser >= 1 (se pidió {args.num_pairs})."
        )
    if int(args.batch_size) < 1:
        raise SystemExit(
            f"[error] --batch-size debe ser >= 1 (se pidió {args.batch_size})."
        )
    if int(args.num_workers) < 0:
        raise SystemExit(
            f"[error] --num-workers debe ser >= 0 (se pidió {args.num_workers})."
        )
    if int(args.dpi) < 1:
        raise SystemExit(f"[error] --dpi debe ser >= 1 (se pidió {args.dpi}).")
    if not 0.0 <= float(args.alpha) <= 1.0:
        raise SystemExit(
            f"[error] --alpha debe estar en [0, 1] (se pidió {args.alpha})."
        )
    if int(args.seed) < 0:
        raise SystemExit(f"[error] --seed debe ser >= 0 (se pidió {args.seed}).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada del script (plan, secciones 7-8).

    Orquesta: argumentos -> directorio/log -> modelo -> datos -> (k-NN de train)
    -> una figura por par -> ``config.json``; devuelve ``0`` si todo fue bien.
    """
    args = build_arg_parser().parse_args(argv)
    _validate_args(args)

    output_dir = resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = setup_logging(output_dir)

    LOGGER.info("=" * 78)
    LOGGER.info("Fase 8 (XAI) | atención cruzada de S | src %s", __version__)
    LOGGER.info("=" * 78)
    LOGGER.info("Argumentos: %s", vars(args))
    LOGGER.info("Salida: %s (log en %s)", output_dir, log_file)

    set_seed(int(args.seed))
    device = resolve_device(None if str(args.device).lower() == "auto" else args.device)
    cmap = resolve_colormap(args.cmap)

    comparator, metadata = build_comparator_model(args, device)
    grid = (
        int(comparator.backbone.grid_size[0]),
        int(comparator.backbone.grid_size[1]),
    )
    LOGGER.info("S: %s", comparator.extra_repr())
    LOGGER.info(
        "Atención: %d rondas x %d cabezas x %d dim/cabeza | rejilla de parches "
        "%dx%d | J=%d tokens jumbo",
        int(comparator.cross_attn_depth),
        int(comparator.cross_attn_heads),
        int(comparator.cross_attn_dim_head),
        grid[0],
        grid[1],
        int(comparator.J),
    )
    # Coherencia interna de S: la cabeza consume cat([v1, v2]) con
    # v = flatten(J tokens x embed_dim) de cada imagen.
    head_input = int(comparator.head[0].normalized_shape[0])
    expected_input = 2 * int(comparator.J) * int(comparator.embed_dim)
    if head_input != expected_input or head_input != int(comparator.feature_dim):
        raise SystemExit(
            "[error] Metadatos incoherentes en S: la cabeza espera "
            f"{head_input} entradas, feature_dim={int(comparator.feature_dim)} y "
            f"2*J*embed_dim={expected_input}. Revise --size y la arquitectura."
        )

    data_root = resolve_data_root(args.data_root)
    train_ds, test_ds = build_datasets(data_root)
    indices = select_test_indices(args, test_ds)

    E_train: Optional[torch.Tensor] = None
    if args.neighbor_index is None:
        loader = build_train_loader(train_ds, args)
        LOGGER.info(
            "Extrayendo embeddings de train para el k-NN (N=%d, batch=%d, "
            "workers=%d)...",
            len(train_ds),
            int(args.batch_size),
            int(args.num_workers),
        )
        E_train = extract_train_embeddings(comparator, loader, device)
        LOGGER.info(
            "Embeddings de train listos: %s (float32, L2-normalizados)",
            tuple(E_train.shape),
        )
    else:
        neighbor = int(args.neighbor_index)
        if not 0 <= neighbor < len(train_ds):
            raise SystemExit(
                f"[error] --neighbor-index={neighbor} fuera de rango: el split "
                f"de train tiene {len(train_ds)} imágenes "
                f"(índices 0..{len(train_ds) - 1})."
            )
        if int(args.num_pairs) > 1:
            LOGGER.warning(
                "Con --neighbor-index=%d todos los pares usan el mismo vecino "
                "de train; sólo cambia la imagen de test.",
                neighbor,
            )
        LOGGER.info(
            "Vecino fijo --neighbor-index=%d: se omite el k-NN y el pase de "
            "embeddings de train.",
            neighbor,
        )

    used_names: set = set()
    pairs: List[Dict[str, Any]] = []
    for idx_test in indices:
        pairs.append(
            visualize_pair(
                comparator=comparator,
                test_ds=test_ds,
                train_ds=train_ds,
                args=args,
                device=device,
                cmap=cmap,
                output_dir=output_dir,
                idx_test=idx_test,
                E_train=E_train,
                used_names=used_names,
            )
        )

    config_payload = build_config_payload(
        args=args,
        metadata=metadata,
        device=device,
        comparator=comparator,
        data_root=data_root,
        train_size=len(train_ds),
        test_size=len(test_ds),
        cmap_name=str(args.cmap),
        log_file=log_file,
        pairs=pairs,
    )
    config_path = output_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    LOGGER.info("-" * 78)
    for record in pairs:
        LOGGER.info(
            "  %s | test#%d(%s) + train#%d(%s) | pred=%s | etiqueta=%s | "
            "affinity=%.4f | cos=%s",
            record["output"],
            record["test_index"],
            record["test_class"],
            record["neighbor_index"],
            record["neighbor_class"],
            record["prediction"],
            record["label"],
            record["affinity"],
            _fmt_similarity(record["neighbor_similarity"]),
        )
    LOGGER.info(
        "Artefactos en %s: config.json + %d PNG (rejilla %dx%d -> %dpx, cmap=%s, "
        "alpha=%.2f)",
        output_dir,
        len(pairs),
        grid[0],
        grid[1],
        int(IMAGE_SIZE),
        args.cmap,
        float(args.alpha),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
