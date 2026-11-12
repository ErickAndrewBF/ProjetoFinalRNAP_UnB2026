"""Entrenamiento de la red comparadora ``S`` (Fase 6).

Implementa la sección 6 de ``cline_docs/plan_fase6.md``: entrena
:class:`src.comparator.CrossViTComparator` (Fase 3) **congelando** el
clasificador base ``C`` (Jumbo, Fases 2 y 4) y manteniendo entrenables
únicamente los módulos ``cross_attn`` y ``head`` de ``S`` (patrón PCNN).

Idea central
------------
1. ``--classifier-ckpt`` se carga **dentro del backbone compartido** de ``S``
   (``comparator.backbone``) con :func:`src.trainer.load_checkpoint` y se vuelve
   a congelar con ``comparator.freeze()`` (idempotente).
2. Los pares de imágenes se generan **al vuelo** (:class:`PairDataset`): nunca
   se materializa la matriz ``O(N^2)`` de pares, sólo ``O(N)`` índices por
   clase. Cada época contiene exactamente 50 % ``same`` / 50 % ``different``
   (polaridad determinista por paridad del índice) y admite el aumento de
   orden ``(x1, x2) -> (x2, x1)``.
3. La pérdida es ``nn.BCEWithLogitsLoss()`` sobre los **dos** logits
   ``[same, different]`` contra el objetivo *one-hot* de la etiqueta
   ``y in {0: same, 1: different}``. Entrenar ambos logits es necesario porque
   en inferencia ``affinity = softmax(logits)[:, 0]`` depende de los dos.
4. El ciclo de épocas/checkpoints se hereda de :class:`src.trainer.Trainer` a
   través de la subclase local :class:`ComparatorTrainer`, que sólo reemplaza
   el desempaquetado del batch (``(x1, x2, y)``), el *forward* siamés con BCE y
   el cálculo de métricas (``acc_same``/``acc_different``).

Estructura de salida (siempre fuera de ``/home``)::

    <output-dir>/
    ├── checkpoints/
    │   ├── best.pt           # mejor monitor (val_loss por defecto)
    │   ├── last.pt           # última época
    │   └── epoch_000N.pt     # sólo con --save-freq > 0
    ├── logs/
    │   └── train.log         # eco de la consola
    ├── tb/                   # sólo con --tensorboard (si está instalado)
    ├── metrics.json          # historial por época
    └── config.json           # argumentos + device + arquitectura + versión

El ``best.pt``/``last.pt`` de ``S`` sigue el formato de
:func:`src.trainer.save_checkpoint` (``{"epoch", "model_state_dict",
"optimizer_state_dict", "scheduler_state_dict", "best_metric", "monitor",
"config", "history"}``), que es un superconjunto del contrato mínimo de
``plan_fase5.md`` §6: ``scripts/run_reranking.py --comparator-ckpt`` lo consume
directamente (``load_comparator_checkpoint`` ignora las claves extra).

Uso
---
::

    # ayuda completa
    env/bin/python scripts/train_comparator.py --help

    # smoke-test corto en CPU (sección 7 del plan)
    env/bin/python scripts/train_comparator.py \\
        --size pico --epochs 1 --batch-size 8 --num-workers 0 \\
        --pairs-per-epoch 16 --val-pairs 16 \\
        --classifier-ckpt outputs/train_classifier/resume_fase4d/checkpoints/best.pt \\
        --output-dir outputs/train_comparator/smoke

    # reanudar desde un checkpoint de S
    env/bin/python scripts/train_comparator.py --epochs 10 \\
        --classifier-ckpt <C>/checkpoints/best.pt \\
        --resume outputs/train_comparator/<run>/checkpoints/last.pt

Con ``--resume``, ``--epochs`` cuenta épocas **nuevas** (se suman a las ya
completadas) y el coseno se reconstruye para cubrir el total del run.

Notas de implementación
-----------------------
* ``--size`` **debe** coincidir con el tamaño del checkpoint del clasificador
  (``config.json`` de la Fase 4): el *state_dict* se carga de forma estricta.
* No se usa ``tqdm`` ni ``faiss`` (no están en ``requirements.txt``); el
  progreso intra-época se registra con :mod:`logging`.
* El backbone congelado se mantiene en ``eval()`` durante el entrenamiento
  (``ComparatorTrainer.train_one_epoch``), para que su *stochastic depth*
  (``drop_path_rate=0.1`` de :class:`src.models.Jumbo`) no inyecte ruido en unas
  características que ya no se entrenan y para que ``train``/``val`` vean la
  misma función de extracción.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ``python scripts/train_comparator.py`` añade ``scripts/`` a ``sys.path``: se
# inserta la raíz del repo para poder importar el paquete ``src``.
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
    NUM_DECISIONS,
    PAIR_CLASSES,
    SAME_INDEX,
    build_comparator,
)
from src.dataset import TephritidaeDataset, build_transforms  # noqa: E402
from src.models import JUMBO_CONFIGS  # noqa: E402
from src.trainer import (  # noqa: E402
    VALID_MONITOR_MODES,
    VALID_SCHEDULERS,
    AverageMeter,
    TrainConfig,
    Trainer,
    build_optimizer,
    build_scheduler,
    compute_metrics,
    load_checkpoint,
    monitor_key,
    resolve_device,
    set_seed,
)

LOGGER = logging.getLogger("train_comparator")

#: Marca de tiempo usada en el ``--output-dir`` por defecto.
DEFAULT_OUTPUT_TEMPLATE = "outputs/train_comparator/{stamp}"

#: Proporción de pares ``same`` por defecto (``0.5`` = 50/50 exacto por paridad).
DEFAULT_POSITIVE_RATIO: float = 0.5


# --------------------------------------------------------------------------- #
# 1. Dataset dinámico de pares (plan §2.1 y §2.2)
# --------------------------------------------------------------------------- #
class PairDataset(Dataset):
    """Dataset *map-style* que genera pares de imágenes al vuelo (plan §2.1).

    Encapsula un :class:`src.dataset.TephritidaeDataset` y precalcula **una sola
    vez** los índices por clase (``O(N)`` en memoria, nunca ``O(N^2)``): las
    imágenes se cargan de disco bajo demanda en :meth:`__getitem__`.

    La polaridad del par ``k`` es determinista y balanceada:
    ``positive = (k % 2 == 0)``; por tanto una época completa tiene exactamente
    50 % ``same`` y 50 % ``different``. Dentro de cada batch el balance es
    estadístico (estándar en redes siamesas; ``drop_last=True`` y un
    ``batch_size`` par lo favorecen).

    Parameters
    ----------
    dataset:
        ``TephritidaeDataset`` de ``train`` o ``val`` (aporta ``class_array`` y
        ``n_classes``). Su ``transform`` decide el aumento de cada imagen.
    pairs_per_epoch:
        Número fijo de pares devuelto por ``len(self)``; ``None`` =
        ``len(dataset)`` (un par por muestra del split).
    seed:
        Semilla del generador de índices (:class:`random.Random`).
    swap:
        Si es ``True``, con probabilidad ``0.5`` devuelve ``(x2, x1, y)``
        (aumento de orden: la cabeza concatena ``[v1, v2]`` en orden fijo y el
        par *same/different* es simétrico).
    positive_ratio:
        Proporción de pares ``same``. Con ``0.5`` se usa la paridad exacta del
        índice; con otro valor se muestrea con ``rng.random()``.
    deterministic:
        Si es ``True`` cada índice usa su **propio** ``random.Random(seed, k)``,
        de modo que el par ``k`` es idéntico en todas las épocas. Es lo que usa
        la validación (plan §2.2) para que ``val_loss`` sea comparable entre
        épocas; en ``train`` debe quedarse en ``False`` (muestreo variado).

    Attributes
    ----------
    labels : numpy.ndarray, shape (pairs_per_epoch,)
        Polaridad esperada (``0`` = ``same``, ``1`` = ``different``) de cada
        par; sirve para verificar el balance 50/50 de la época.

    Examples
    --------
    >>> from src.dataset import TephritidaeDataset, build_transforms
    >>> ds = TephritidaeDataset("data/processed/val", transform=build_transforms(False))
    >>> pairs = PairDataset(ds, pairs_per_epoch=4, seed=0, swap=False)
    >>> x1, x2, y = pairs[0]
    >>> tuple(x1.shape), tuple(x2.shape), tuple(y.shape), float(y)
    ((3, 224, 224), (3, 224, 224), (1,), 0.0)
    """

    #: Etiqueta de un par de la **misma** clase (índice ``SAME_INDEX``).
    SAME_LABEL: float = 0.0

    #: Etiqueta de un par de clases **distintas** (índice ``1``).
    DIFFERENT_LABEL: float = 1.0

    def __init__(
        self,
        dataset: TephritidaeDataset,
        pairs_per_epoch: Optional[int] = None,
        seed: int = 0,
        swap: bool = True,
        positive_ratio: float = DEFAULT_POSITIVE_RATIO,
        deterministic: bool = False,
    ) -> None:
        super().__init__()

        ratio = float(positive_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(
                f"positive_ratio debe estar en [0, 1], se recibió {positive_ratio!r}."
            )

        self.dataset = dataset
        self.seed = int(seed)
        self.swap = bool(swap)
        self.positive_ratio = ratio
        self.deterministic = bool(deterministic)
        self.pairs_per_epoch = int(
            pairs_per_epoch if pairs_per_epoch is not None else len(dataset)
        )
        if self.pairs_per_epoch <= 0:
            raise ValueError(
                "pairs_per_epoch debe ser positivo, "
                f"se recibió {self.pairs_per_epoch}."
            )

        self.n_classes = int(dataset.n_classes)
        # Índice por clase: O(N) enteros; base de todo el muestreo (plan §2.1).
        self._indices_by_class: Dict[int, np.ndarray] = {
            class_index: np.flatnonzero(dataset.class_array == class_index)
            for class_index in range(self.n_classes)
        }
        self._classes: List[int] = [
            class_index
            for class_index in range(self.n_classes)
            if self._indices_by_class[class_index].size > 0
        ]
        self._classes_with_pairs: List[int] = [
            class_index
            for class_index in self._classes
            if self._indices_by_class[class_index].size >= 2
        ]
        if len(self._classes) < 2:
            raise ValueError(
                "PairDataset necesita al menos dos clases con muestras para "
                f"generar pares 'different'; se encontraron {self._classes}."
            )
        if not self._classes_with_pairs:
            raise ValueError(
                "Ninguna clase tiene >= 2 muestras: imposible generar pares 'same'."
            )

        self._rng = random.Random(self.seed)
        self._epoch = 0
        self._parity_balance = abs(self.positive_ratio - DEFAULT_POSITIVE_RATIO) < 1e-9
        self.labels = self._expected_labels()

    # ------------------------------------------------------------------ #
    # Utilidades internas
    # ------------------------------------------------------------------ #
    def _expected_labels(self) -> np.ndarray:
        """Polaridad esperada de cada par de la época (``0.0`` / ``1.0``).

        Con ``positive_ratio == 0.5`` la polaridad es exacta por paridad; con
        otro valor se devuelve la media esperada (:math:`1 - p`) como
        referencia, sin consumir ``self._rng``.
        """
        if self._parity_balance:
            return np.asarray(
                [
                    self.SAME_LABEL if index % 2 == 0 else self.DIFFERENT_LABEL
                    for index in range(self.pairs_per_epoch)
                ],
                dtype=np.float32,
            )
        return np.full(
            self.pairs_per_epoch,
            self.DIFFERENT_LABEL - self.positive_ratio,
            dtype=np.float32,
        )

    def _rng_for(self, index: int) -> random.Random:
        """Generador propio del índice (``deterministic``) o el compartido."""
        if self.deterministic:
            # Semilla estable por par: mismo (i, j, swap) en cada época.
            return random.Random(self.seed * 1_000_003 + int(index))
        return self._rng

    def _is_positive(self, index: int, rng: random.Random) -> bool:
        """Decide la polaridad del par ``index`` (``True`` = misma clase)."""
        if self._parity_balance:
            return index % 2 == 0
        return rng.random() < self.positive_ratio

    def _sample_pair(self, positive: bool, rng: random.Random) -> Tuple[int, int]:
        """Devuelve los índices ``(i, j)`` del dataset base para el par."""
        if positive:
            class_index = rng.choice(self._classes_with_pairs)
            pool = self._indices_by_class[class_index]
            first, second = rng.sample(range(int(pool.size)), 2)
            return int(pool[first]), int(pool[second])

        class_a, class_b = rng.sample(self._classes, 2)
        pool_a = self._indices_by_class[class_a]
        pool_b = self._indices_by_class[class_b]
        return (
            int(pool_a[rng.randrange(int(pool_a.size))]),
            int(pool_b[rng.randrange(int(pool_b.size))]),
        )

    def start_epoch(self) -> int:
        """Avanza el contador de época y resiembra el muestreo de ``train``.

        Con ``num_workers > 0`` el ``DataLoader`` recrea los *workers* en cada
        época y heredan la misma semilla: sin este refresco se verían **los
        mismos** pares en todas las épocas. :class:`PairEpochLoader` lo llama al
        inicio de cada iteración.

        Returns
        -------
        int
            Número de época acumulado (empieza en ``1``).

        Notes
        -----
        Con ``deterministic=True`` (validación) sólo incrementa el contador: los
        pares deben ser idénticos entre épocas para que ``val_loss`` sea
        comparable.
        """
        self._epoch += 1
        if not self.deterministic:
            self._rng = random.Random(self.seed * 1_000_003 + self._epoch * 7919)
        return self._epoch


    # ------------------------------------------------------------------ #
    # Protocolo de Dataset
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        """Número de pares por época (``pairs_per_epoch``, fijo)."""
        return self.pairs_per_epoch

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Genera el par ``index``: ``(x1, x2, y)`` con ``y`` de forma ``(1,)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``x1``, ``x2`` con forma ``(3, 224, 224)`` (transformados) e ``y``
            con forma ``(1,)`` en ``{0.0: same, 1.0: different}``.
        """
        if index < 0:
            index += self.pairs_per_epoch
        if not 0 <= index < self.pairs_per_epoch:
            raise IndexError(
                f"Índice {index} fuera de rango para {self.pairs_per_epoch} pares."
            )

        rng = self._rng_for(index)
        positive = self._is_positive(index, rng)
        first, second = self._sample_pair(positive, rng)

        # Cada imagen aplica su propio transform (aumento independiente).
        image_1, _ = self.dataset[first]
        image_2, _ = self.dataset[second]

        label = self.SAME_LABEL if positive else self.DIFFERENT_LABEL
        target = torch.tensor([label], dtype=torch.float32)

        if self.swap and rng.random() < 0.5:
            return image_2, image_1, target
        return image_1, image_2, target

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(pairs_per_epoch={self.pairs_per_epoch}, "
            f"n_classes={self.n_classes}, swap={self.swap}, "
            f"positive_ratio={self.positive_ratio}, "
            f"deterministic={self.deterministic}, seed={self.seed})"
        )


def worker_init_fn(worker_id: int, seed: int = 0) -> None:
    """Siembra ``random``/``numpy``/``torch`` de cada *worker* (plan §2.3).

    Parameters
    ----------
    worker_id:
        Identificador del *worker* que inyecta el ``DataLoader``.
    seed:
        Semilla base; se le suma ``worker_id`` para que cada *worker* tenga una
        secuencia distinta pero reproducible.

    Notes
    -----
    Se inyecta con :func:`functools.partial` (``partial(worker_init_fn,
    seed=...)``), que es *picklable* tanto en ``fork`` como en ``spawn``.
    """
    base = int(seed) + int(worker_id)
    random.seed(base)
    np.random.seed(base)
    torch.manual_seed(base)
    LOGGER.debug("worker_init_fn: worker=%d seed=%d", int(worker_id), base)


class PairEpochLoader:
    """Envoltorio de ``DataLoader`` que resiembra :class:`PairDataset` por época.

    ``Trainer.fit`` pasa el mismo objeto *loader* a ``train_one_epoch`` en cada
    época y no ofrece *hooks*; este envoltorio aprovecha ``__iter__`` para llamar
    a :meth:`PairDataset.start_epoch` justo antes de crear el iterador. Así los
    *workers* reciben el estado del ``random.Random`` ya refrescado y cada época
    ve pares distintos sin tocar ``src/trainer.py``.

    Parameters
    ----------
    loader:
        ``DataLoader`` real (``shuffle=False``; el orden lo fija la paridad).
    dataset:
        :class:`PairDataset` que lo alimenta.

    Examples
    --------
    >>> from torch.utils.data import DataLoader
    >>> loader = DataLoader(pairs, batch_size=8, drop_last=True)
    >>> epoch_loader = PairEpochLoader(loader, pairs)   # doctest: +SKIP
    """

    def __init__(self, loader: DataLoader, dataset: PairDataset) -> None:
        self.loader = loader
        self.dataset = dataset

    def __iter__(self) -> Any:
        """Refresca la semilla del dataset y delega en el ``DataLoader``."""
        self.dataset.start_epoch()
        return iter(self.loader)

    def __len__(self) -> int:
        """Número de batches por época."""
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        """Delega el resto de la API (``dataset``, ``batch_size``...) al loader."""
        return getattr(self.loader, name)


# --------------------------------------------------------------------------- #
# 2. Datos y TensorBoard (plan §2 y §5.2)
# --------------------------------------------------------------------------- #
def build_summary_writer(enabled: bool, tb_dir: Path) -> Optional[Any]:
    """Crea el ``SummaryWriter`` de TensorBoard si está pedido e instalado.

    ``tensorboard`` no figura en ``requirements.txt``: si ``--tensorboard`` se
    pasa sin el paquete instalado se avisa y se continúa sin él (el log a
    fichero y ``metrics.json`` siguen siendo la fuente de verdad).

    Parameters
    ----------
    enabled:
        Valor de ``args.tensorboard``.
    tb_dir:
        Directorio destino (``<output-dir>/tb``).

    Returns
    -------
    SummaryWriter or None
        Escritor listo para :meth:`Trainer._log_tensorboard`, o ``None``.
    """
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:  # pragma: no cover - depende del entorno
        LOGGER.warning(
            "Se pidió --tensorboard pero 'tensorboard' no está instalado; "
            "se continúa sólo con logs/ y metrics.json."
        )
        return None
    tb_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("TensorBoard activado: %s", tb_dir)
    return SummaryWriter(log_dir=str(tb_dir))


def build_pair_datasets(args: argparse.Namespace) -> Tuple[PairDataset, PairDataset]:
    """Construye los :class:`PairDataset` de ``train`` (dinámico) y ``val`` (fijo).

    ``train`` usa ``swap=True`` salvo ``--no-pair-swap`` y muestreo **no**
    determinista (pares distintos cada época). ``val`` desactiva el aumento de
    orden y activa ``deterministic=True`` para que ``val_loss`` sea comparable
    entre épocas (plan §2.2).

    Parameters
    ----------
    args:
        Namespace de :func:`build_arg_parser` ya validado.

    Returns
    -------
    tuple[PairDataset, PairDataset]
        ``(train_pairs, val_pairs)``.

    Raises
    ------
    ValueError
        Si ``train`` y ``val`` no comparten el mismo número de clases.
    FileNotFoundError
        Si ``--data-root`` no contiene ``train/``.
    """
    data_root = resolve_data_root(args.data_root)
    train_dataset = TephritidaeDataset(
        root=str(data_root / "train"), transform=build_transforms(train=True)
    )
    val_dataset = TephritidaeDataset(
        root=str(data_root / "val"), transform=build_transforms(train=False)
    )
    if int(train_dataset.n_classes) != int(val_dataset.n_classes):
        raise ValueError(
            "train y val tienen distinto número de clases "
            f"({train_dataset.n_classes} vs {val_dataset.n_classes})."
        )
    LOGGER.info(
        "Datos: %s | train=%d muestras | val=%d muestras | %d clases",
        data_root,
        len(train_dataset),
        len(val_dataset),
        train_dataset.n_classes,
    )

    train_pairs = PairDataset(
        train_dataset,
        pairs_per_epoch=args.pairs_per_epoch,
        seed=args.seed,
        swap=not args.no_pair_swap,
        deterministic=False,
    )
    val_pairs = PairDataset(
        val_dataset,
        pairs_per_epoch=args.val_pairs if args.val_pairs else 2 * len(val_dataset),
        seed=args.seed + 1,
        swap=False,
        deterministic=True,
    )
    LOGGER.info("Pares: train=%s | val=%s", train_pairs, val_pairs)
    return train_pairs, val_pairs


def build_pair_loaders(
    args: argparse.Namespace,
    train_pairs: PairDataset,
    val_pairs: PairDataset,
) -> Tuple[PairEpochLoader, PairEpochLoader]:
    """Crea los ``DataLoader`` de pares envueltos en :class:`PairEpochLoader`.

    ``shuffle=False`` a propósito: como la polaridad se decide por la paridad
    del índice, un batch de tamaño **par** contiene exactamente 50 % ``same`` y
    50 % ``different`` (balance intra-batch perfecto); la variedad entre épocas
    la aporta :meth:`PairDataset.start_epoch`. ``drop_last=True`` en ``train``
    mantiene ese balance y evita batches de tamaño 1 con ``BatchNorm``.

    Parameters
    ----------
    args:
        Namespace con ``batch_size``, ``num_workers``, ``pin_memory`` y ``seed``.
    train_pairs, val_pairs:
        Datasets de :func:`build_pair_datasets`.

    Returns
    -------
    tuple[PairEpochLoader, PairEpochLoader]
        ``(train_loader, val_loader)`` con ``len()`` en batches.

    Raises
    ------
    ValueError
        Si ``--batch-size`` o ``--pairs-per-epoch`` dejan ``train`` sin batches.
    """
    if args.batch_size % 2 != 0:
        LOGGER.warning(
            "batch_size=%d es impar: el balance same/different por batch deja de "
            "ser exacto (se recomienda un valor par).",
            args.batch_size,
        )
    train_batches = len(train_pairs) // args.batch_size
    if train_batches == 0:
        raise ValueError(
            f"Con pairs_per_epoch={len(train_pairs)} y batch_size={args.batch_size} "
            "no sale ningún batch de train (drop_last=True): sube "
            "--pairs-per-epoch o baja --batch-size."
        )

    common: Dict[str, Any] = {
        "num_workers": int(args.num_workers),
        "pin_memory": bool(args.pin_memory),
        # Sin ``persistent_workers``: los workers se recrean cada época y reciben
        # el ``random.Random`` ya refrescado por ``PairDataset.start_epoch``.
        "worker_init_fn": partial(worker_init_fn, seed=int(args.seed)),
    }
    train_loader = DataLoader(
        train_pairs,
        batch_size=int(args.batch_size),
        shuffle=False,
        drop_last=True,
        **common,
    )
    val_loader = DataLoader(
        val_pairs,
        batch_size=int(args.batch_size),
        shuffle=False,
        drop_last=False,
        **common,
    )
    LOGGER.info(
        "DataLoaders: train=%d batches (%d pares, drop_last=True) | "
        "val=%d batches (%d pares fijos) | workers=%d",
        len(train_loader),
        len(train_pairs),
        len(val_loader),
        len(val_pairs),
        args.num_workers,
    )
    return (
        PairEpochLoader(train_loader, train_pairs),
        PairEpochLoader(val_loader, val_pairs),
    )


# --------------------------------------------------------------------------- #
# 3. Argumentos (plan §5.1)
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el ``argparse`` agrupado del script (plan §5.1).

    Returns
    -------
    argparse.ArgumentParser
        Parser con los grupos ``modelos``, ``arquitectura``, ``datos``,
        ``optimización``, ``checkpointing`` y ``salida / logging``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Entrena la red comparadora S (CrossViT, Fase 3) con el backbone "
            "Jumbo congelado, generando pares de imágenes al vuelo "
            "(cline_docs/plan_fase6.md)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--arch", default="jumbo", help="Arquitectura del modelo")

    model = parser.add_argument_group("modelos")
    model.add_argument(
        "--classifier-ckpt",
        required=True,
        help=(
            "Checkpoint del clasificador C (Fase 4, formato save_checkpoint). "
            "Se carga dentro del backbone compartido de S y se congela."
        ),
    )
    model.add_argument(
        "--size",
        default="pico",
        choices=list(JUMBO_CONFIGS),
        help="Tamaño Jumbo del backbone (debe coincidir con --classifier-ckpt).",
    )
    model.add_argument(
        "--device",
        default=None,
        help="Dispositivo (por defecto autodetección cuda -> mps -> cpu).",
    )

    architecture = parser.add_argument_group("arquitectura")
    architecture.add_argument(
        "--comparator-hidden",
        type=int,
        default=DEFAULT_HEAD_HIDDEN,
        help="Neuronas ocultas de la cabeza de decisión de S.",
    )
    architecture.add_argument(
        "--cross-attn-depth",
        type=int,
        default=DEFAULT_CROSS_ATTN_DEPTH,
        help="Rondas de cross-attention bidireccional.",
    )
    architecture.add_argument(
        "--cross-attn-heads",
        type=int,
        default=DEFAULT_CROSS_ATTN_HEADS,
        help="Cabezas de la cross-attention.",
    )
    architecture.add_argument(
        "--cross-attn-dim-head",
        type=int,
        default=DEFAULT_CROSS_ATTN_DIM_HEAD,
        help="Dimensión por cabeza de la cross-attention.",
    )
    architecture.add_argument(
        "--head-dropout",
        type=float,
        default=DEFAULT_HEAD_DROPOUT,
        help="Dropout de la cabeza de decisión.",
    )
    architecture.add_argument(
        "--attn-dropout",
        type=float,
        default=0.0,
        help="Dropout de las probabilidades de cross-attention.",
    )

    data = parser.add_argument_group("datos")
    data.add_argument(
        "--data-root",
        default="data/processed",
        help="Raíz con los splits train/val/test (relativa a la raíz del repo).",
    )
    data.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Pares por batch (par: favorece el balance intra-batch).",
    )
    data.add_argument(
        "--num-workers", type=int, default=4, help="Workers del DataLoader."
    )
    data.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pin_memory de los DataLoader.",
    )
    data.add_argument(
        "--pairs-per-epoch",
        type=int,
        default=None,
        help="Pares generados por época en train (por defecto len(train_ds)).",
    )
    data.add_argument(
        "--val-pairs",
        type=int,
        default=None,
        help="Pares fijos de validación (por defecto 2 * len(val_ds)).",
    )
    data.add_argument(
        "--no-pair-swap",
        action="store_true",
        help="Desactiva el aumento de orden (x1, x2) -> (x2, x1).",
    )

    optimization = parser.add_argument_group("optimización")
    optimization.add_argument(
        "--epochs",
        type=int,
        default=30,
        help=(
            "Épocas a entrenar; con --resume se suman a las ya completadas "
            "(el coseno cubre completadas + nuevas)."
        ),
    )
    optimization.add_argument("--lr", type=float, default=3e-4)
    optimization.add_argument("--weight-decay", type=float, default=0.05)
    optimization.add_argument("--warmup-epochs", type=int, default=5)
    optimization.add_argument("--min-lr", type=float, default=0.0)
    optimization.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
        help="Recorte de norma de gradiente (<= 0 lo desactiva).",
    )
    optimization.add_argument(
        "--scheduler",
        default="cosine",
        choices=list(VALID_SCHEDULERS),
        help="Programación del LR (paso por época).",
    )
    optimization.add_argument(
        "--amp",
        action="store_true",
        help="Mixed precision (torch.amp); sólo se activa en CUDA.",
    )

    checkpointing = parser.add_argument_group("checkpointing")
    checkpointing.add_argument(
        "--monitor",
        default="val_loss",
        choices=("val_loss", "val_acc"),
        help="Métrica que decide el mejor modelo de S.",
    )
    checkpointing.add_argument(
        "--monitor-mode",
        default=None,
        choices=list(VALID_MONITOR_MODES),
        help="Sentido de comparación (por defecto se infiere del monitor).",
    )
    checkpointing.add_argument(
        "--save-freq",
        type=int,
        default=0,
        help="Cada N épocas guarda epoch_000N.pt (0 = nunca).",
    )
    checkpointing.add_argument(
        "--resume",
        default=None,
        help="Checkpoint de S desde el que reanudar (modelo/optimizador/scheduler).",
    )

    output = parser.add_argument_group("salida / logging")
    output.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directorio de salida (por defecto "
            f"{DEFAULT_OUTPUT_TEMPLATE.format(stamp='<YYYYmmdd-HHMMSS>')})."
        ),
    )
    output.add_argument(
        "--tensorboard",
        action="store_true",
        help="Registra escalares en <output-dir>/tb (requiere tensorboard).",
    )
    output.add_argument("--seed", type=int, default=0)
    return parser


# --------------------------------------------------------------------------- #
# 4. Utilidades del script
# --------------------------------------------------------------------------- #
def setup_logging(output_dir: Path) -> Path:
    """Configura ``logging`` (consola + ``logs/train.log``); devuelve el fichero."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "train.log"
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


def resolve_data_root(data_root: str) -> Path:
    """Resuelve ``--data-root`` y comprueba que existe ``train/``.

    Raises
    ------
    FileNotFoundError
        Si la ruta no contiene el split ``train``.
    """
    path = Path(data_root).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if not (path / "train").is_dir():
        raise FileNotFoundError(
            f"No existe el split 'train' dentro de '{path}'. "
            "Revisa --data-root (por defecto data/processed)."
        )
    return path


def best_epoch(
    history: Sequence[Dict[str, Any]], key: str, mode: str
) -> Optional[Dict[str, Any]]:
    """Devuelve la entrada del historial con el mejor valor de ``key``."""
    candidates = [record for record in history if key in record]
    if not candidates:
        return None
    chooser = min if mode == "min" else max
    return chooser(candidates, key=lambda record: record[key])


def completed_epochs_from_checkpoint(path: str) -> int:
    """Lee sólo las claves de metadatos del checkpoint y devuelve su ``epoch``.

    Se usa **antes** de construir el scheduler para que el coseno cubra el total
    del run (épocas completadas + épocas nuevas) y el LR reanudado tenga
    sentido; :func:`src.trainer.load_checkpoint` vuelve a leer el fichero para
    restaurar pesos y estados.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: '{source}'.")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    return int(payload.get("epoch", 0))


# --------------------------------------------------------------------------- #
# 5. Trainer de pares (plan §4.3)
# --------------------------------------------------------------------------- #
class ComparatorTrainer(Trainer):
    """Subclase fina de :class:`src.trainer.Trainer` para pares ``(x1, x2, y)``.

    El ``Trainer`` de la Fase 4 está acoplado a un único tensor de imagen
    (``self.model(images)``) y a ``CrossEntropyLoss`` con etiquetas enteras; no
    entiende pares. En lugar de refactorizar ``src/trainer.py``, aquí se
    sobrescriben sólo las piezas que dependen del batch:

    * :meth:`_move_batch` desempaqueta ``(x1, x2, y)`` y aplana ``y`` a ``(B,)``;
    * :meth:`_forward_and_loss` hace el *forward* siamés y la BCE sobre el
      objetivo *one-hot* ``[t_same, t_diff]``;
    * :meth:`train_one_epoch` y :meth:`validate` replican la estructura del
      padre (``AverageMeter``, ``autocast``, ``GradScaler``,
      ``clip_grad_norm_``, ``zero_grad(set_to_none=True)``,
      ``optimizer.step()``) con ``compute_metrics(logits, y, loss)``.

    Se heredan sin cambios ``fit`` (bucle de épocas, scheduler, selección por
    monitor y guardado de ``best.pt``/``last.pt``/``epoch_NNNN.pt``),
    ``_is_better``, ``_log_epoch``, ``_log_tensorboard``, ``_save_checkpoint``,
    ``current_lr`` y ``_autocast``.

    Notes
    -----
    * ``num_classes``/``class_names`` se fijan a ``NUM_DECISIONS`` (2) y
      ``PAIR_CLASSES`` (``("same", "different")``), de modo que las métricas por
      clase se reportan como ``acc_same``/``acc_different``.
    * El backbone congelado se pasa a ``eval()`` en cada época de entrenamiento:
      así su *stochastic depth* no altera unas características que ya no se
      entrenan y ``train`` ve la misma función de extracción que ``val``.

    Examples
    --------
    >>> trainer = ComparatorTrainer(comparator, "cpu", criterion, optimizer,
    ...                             scheduler, config=TrainConfig(epochs=1))
    >>> history, best = trainer.fit(train_pairs, val_pairs, output_dir="outputs/f6")
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # El ``__init__`` heredado registra las clases del *clasificador*
        # (``CLASS_NAMES[:2]``); aquí se sustituyen por las decisiones del par.
        self.num_classes = NUM_DECISIONS
        self.class_names = PAIR_CLASSES
        LOGGER.info(
            "ComparatorTrainer: decisión=%s (same_index=%d) | clases=%d %s "
            "(las clases del log 'Trainer:' son las del clasificador y no "
            "aplican)",
            list(PAIR_CLASSES),
            SAME_INDEX,
            self.num_classes,
            list(self.class_names),
        )

    # -- batch / pérdida ---------------------------------------------------- #
    @staticmethod
    def _move_batch(
        batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mueve ``(x1, x2, y)`` al dispositivo y aplana ``y`` a ``(B,)``."""
        image_1, image_2, target = batch[0], batch[1], batch[2]
        return (
            image_1.to(device, non_blocking=True),
            image_2.to(device, non_blocking=True),
            target.to(device, non_blocking=True).long().reshape(-1),
        )

    def _forward_and_loss(
        self,
        image_1: torch.Tensor,
        image_2: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward siamés ``S(x1, x2) -> (B, 2)`` y BCE contra el *one-hot*.

        Parameters
        ----------
        image_1, image_2:
            Lotes ``(B, 3, 224, 224)`` ya en el dispositivo.
        target:
            Etiquetas enteras ``(B,)`` en ``{0: same, 1: different}``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``logits`` ``(B, 2)``, ``target`` ``(B,)`` y la pérdida escalar.
        """
        logits = self.model(image_1, image_2)  # (B, 2) = [same, different]
        targets = F.one_hot(target, num_classes=self.num_classes).float()  # (B, 2)
        loss = self.criterion(logits, targets)  # BCEWithLogitsLoss
        return logits, target, loss

    # -- una época de entrenamiento ----------------------------------------- #
    def train_one_epoch(self, loader: Any, epoch: int) -> Dict[str, float]:
        """Entrena una época sobre pares y devuelve ``{"loss", "acc1", ...}``.

        Por batch: mover ``(x1, x2, y)`` a ``device``, *forward* siamés + BCE,
        recorte de gradiente (si ``config.grad_clip_norm > 0``),
        ``optimizer.step()`` y ``zero_grad(set_to_none=True)``. El progreso se
        registra cada ``log_every`` batches (mismo formato que la Fase 4).

        Parameters
        ----------
        loader:
            ``DataLoader`` de :class:`PairDataset` (train, ``shuffle=True``).
        epoch:
            Número de época (sólo para el logging).

        Returns
        -------
        dict[str, float]
            ``{"loss", "acc1", "correct", "total"}`` con ``acc1`` en ``%``.

        Raises
        ------
        ValueError
            Si el ``DataLoader`` está vacío.
        """
        num_batches = len(loader)
        if num_batches == 0:
            raise ValueError(
                "El DataLoader de pares (train) está vacío: revisa "
                "--pairs-per-epoch, --batch-size y drop_last."
            )

        self.model.train()
        # El extractor está congelado: se deja en eval() para desactivar su
        # stochastic depth (DropPath) y mantener train/val consistentes.
        backbone = getattr(self.model, "backbone", None)
        if backbone is not None and getattr(self.model, "freeze_backbone", False):
            backbone.eval()

        loss_meter = AverageMeter("train_loss")
        acc_meter = AverageMeter("train_acc1")
        correct = 0.0
        total = 0.0
        lr = self.current_lr
        grad_clip = float(self.config.grad_clip_norm)

        for step, batch in enumerate(loader, start=1):
            image_1, image_2, target = self._move_batch(batch, self.device)

            with self._autocast():
                logits, targets, loss = self._forward_and_loss(
                    image_1, image_2, target
                )

            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), grad_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), grad_clip
                    )
                self.optimizer.step()

            batch_metrics = compute_metrics(logits.detach(), targets, loss.detach())
            batch_size = int(batch_metrics["total"])
            loss_meter.update(batch_metrics["loss"], batch_size)
            acc_meter.update(batch_metrics["acc1"], batch_size)
            correct += batch_metrics["correct"]
            total += batch_metrics["total"]

            should_log = self.log_every > 0 and (
                step % self.log_every == 0 or step == num_batches
            )
            if should_log:
                LOGGER.info(
                    "[TRAIN] epoch=%d | step=%d/%d | loss=%.4f | acc1=%.1f%% | lr=%.2e",
                    epoch,
                    step,
                    num_batches,
                    loss_meter.avg,
                    acc_meter.avg,
                    lr,
                )

        return {
            "loss": loss_meter.avg,
            "acc1": acc_meter.avg,
            "correct": correct,
            "total": total,
        }

    # -- validación --------------------------------------------------------- #
    def validate(self, loader: Any) -> Dict[str, float]:
        """Evalúa ``S`` y devuelve pérdida, exactitud y acierto por decisión.

        Usa ``model.eval()`` + ``torch.no_grad()`` y acumula aciertos por
        decisión con ``torch.bincount(..., minlength=num_classes)`` para
        reportar ``acc_same`` y ``acc_different`` (vigila si ``S`` se sesga
        hacia una de las dos decisiones).

        Parameters
        ----------
        loader:
            ``DataLoader`` de validación (``shuffle=False``, pares fijos).

        Returns
        -------
        dict[str, float]
            ``{"loss", "acc1", "acc_same", "acc_different", "correct",
            "total"}``, con los aciertos por decisión en porcentaje.

        Raises
        ------
        ValueError
            Si el ``DataLoader`` está vacío.
        """
        num_batches = len(loader)
        if num_batches == 0:
            raise ValueError(
                "El DataLoader de pares (val) está vacío: revisa --val-pairs."
            )

        self.model.eval()
        loss_meter = AverageMeter("val_loss")
        correct = 0.0
        total = 0.0
        class_correct = torch.zeros(
            self.num_classes, dtype=torch.long, device=self.device
        )
        class_total = torch.zeros_like(class_correct)

        with torch.no_grad():
            for batch in loader:
                image_1, image_2, target = self._move_batch(batch, self.device)
                with self._autocast():
                    logits, targets, loss = self._forward_and_loss(
                        image_1, image_2, target
                    )

                batch_metrics = compute_metrics(logits, targets, loss)
                batch_size = int(batch_metrics["total"])
                loss_meter.update(batch_metrics["loss"], batch_size)
                correct += batch_metrics["correct"]
                total += batch_metrics["total"]

                predictions = logits.argmax(dim=-1)
                class_total += torch.bincount(targets, minlength=self.num_classes)
                class_correct += torch.bincount(
                    targets[predictions == targets], minlength=self.num_classes
                )

        metrics: Dict[str, float] = {
            "loss": loss_meter.avg,
            "acc1": 100.0 * correct / total if total else 0.0,
            "correct": correct,
            "total": total,
        }
        per_class = (
            class_correct.double() / class_total.clamp(min=1).double() * 100.0
        )
        for index, name in enumerate(self.class_names):
            metrics[f"acc_{name}"] = float(per_class[index])
        return metrics


# --------------------------------------------------------------------------- #
# 6. Modelo, configuración y artefactos
# --------------------------------------------------------------------------- #
def build_comparator_model(
    args: argparse.Namespace, device: torch.device
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Crea ``S``, carga el clasificador de la Fase 4 en su backbone y lo congela.

    Parameters
    ----------
    args:
        Namespace con ``size``, hiperparámetros de arquitectura y
        ``classifier_ckpt``.
    device:
        Dispositivo de entrenamiento.

    Returns
    -------
    tuple[nn.Module, dict]
        ``(comparator, metadata)`` donde ``metadata`` son los metadatos que
        devuelve :func:`src.trainer.load_checkpoint` para el checkpoint de ``C``
        (época, ``best_metric``, ``config``...).

    Raises
    ------
    FileNotFoundError
        Si ``--classifier-ckpt`` no existe.
    RuntimeError
        Si el ``state_dict`` del clasificador no encaja en ``comparator.backbone``
        (típicamente por un ``--size`` distinto al de la Fase 4).
    """
    comparator = build_comparator(
        arch=args.arch,
        size=args.size,
        hidden=int(args.comparator_hidden),
        cross_attn_depth=int(args.cross_attn_depth),
        cross_attn_heads=int(args.cross_attn_heads),
        cross_attn_dim_head=int(args.cross_attn_dim_head),
        dropout=float(args.attn_dropout),
        head_dropout=float(args.head_dropout),
        freeze_backbone=True,
        device=device,
    )

    checkpoint_path = Path(args.classifier_ckpt).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = REPO_ROOT / checkpoint_path
    try:
        metadata = load_checkpoint(
            checkpoint_path, comparator.backbone, device=device
        )
    except RuntimeError as error:  # state_dict incompatible
        raise RuntimeError(
            "No se pudo cargar el clasificador en el backbone de S "
            f"({checkpoint_path}): {error}. Comprueba que --size='{args.size}' "
            "coincida con el tamaño usado en la Fase 4."
        ) from error

    # ``freeze()`` es idempotente: refuerza requires_grad=False tras la carga.
    comparator.freeze()

    total = sum(param.numel() for param in comparator.parameters())
    trainable = sum(
        param.numel() for param in comparator.parameters() if param.requires_grad
    )
    LOGGER.info(
        "Comparador: size=%s | backbone=%s | paráms totales=%s | "
        "entrenables=%s (%.1f%%)",
        args.size,
        type(comparator.backbone).__name__,
        f"{total:,}",
        f"{trainable:,}",
        100.0 * trainable / max(total, 1),
    )
    frozen_config = metadata.get("config") or {}
    if frozen_config.get("size") not in (None, args.size):
        LOGGER.warning(
            "El checkpoint del clasificador declara size=%r y se pidió --size=%r.",
            frozen_config.get("size"),
            args.size,
        )
    return comparator, metadata


def build_train_config(args: argparse.Namespace, data_root: Path) -> TrainConfig:
    """Traduce ``args`` a :class:`src.trainer.TrainConfig` (plan §5.3).

    ``sampler_mode`` se marca como ``"pairs"``: el balance FG-CCDB de la Fase 4
    no aplica porque los batches los forma :class:`PairDataset`.

    Parameters
    ----------
    args:
        Namespace de :func:`build_arg_parser`.
    data_root:
        Raíz de datos ya resuelta (sólo informativa aquí).

    Returns
    -------
    TrainConfig
        Configuración validada por ``__post_init__``.
    """
    return TrainConfig(
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        sampler_mode="pairs",
        pin_memory=bool(args.pin_memory),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        warmup_epochs=int(args.warmup_epochs),
        min_lr=float(args.min_lr),
        label_smoothing=0.0,  # BCE con objetivo one-hot: sin suavizado
        grad_clip_norm=float(args.grad_clip_norm),
        scheduler=args.scheduler,
        monitor=args.monitor,
        monitor_mode=args.monitor_mode or "auto",
        save_freq=int(args.save_freq),
        seed=int(args.seed),
        device=str(args.device) if args.device else None,
        tensorboard=bool(args.tensorboard),
        amp=bool(args.amp),
    )


def save_run_artifacts(
    output_dir: Path,
    args: argparse.Namespace,
    config: TrainConfig,
    history: Sequence[Dict[str, Any]],
    best_metric: float,
    device: torch.device,
    classifier_metadata: Dict[str, Any],
    pair_counts: Tuple[int, int],
) -> Tuple[Path, Path]:
    """Escribe ``metrics.json`` y ``config.json`` del run.

    Parameters
    ----------
    output_dir:
        Directorio del run.
    args, config:
        Argumentos de consola y configuración efectiva del ``Trainer``.
    history:
        Historial por época devuelto por :meth:`Trainer.fit`.
    best_metric:
        Mejor valor del monitor (``nan`` si ninguna época fue válida).
    device:
        Dispositivo usado.
    classifier_metadata:
        Metadatos del checkpoint de ``C`` cargado en el backbone.
    pair_counts:
        ``(pares_train, pares_val)`` por época.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        ``(metrics_path, config_path)``.
    """
    monitor = monitor_key(config.monitor)
    best_record = best_epoch(history, monitor, config.monitor_mode)

    metrics_path = output_dir / "metrics.json"
    metrics_payload: Dict[str, Any] = {
        "run": {
            "monitor": config.monitor,
            "monitor_mode": config.monitor_mode,
            "epochs": len(history),
            "best_metric": best_metric,
            "best_epoch": None if best_record is None else best_record["epoch"],
        },
        "pairs": {"train_per_epoch": int(pair_counts[0]), "val": int(pair_counts[1])},
        "history": list(history),
    }
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    config_path = output_dir / "config.json"
    config_payload: Dict[str, Any] = {
        "script": "scripts/train_comparator.py",
        "src_version": __version__,
        "device": str(device),
        "args": {key: value for key, value in vars(args).items()},
        "train_config": config.to_dict(),
        "classifier_checkpoint": {
            "path": classifier_metadata.get("path"),
            "epoch": classifier_metadata.get("epoch"),
            "best_metric": classifier_metadata.get("best_metric"),
            "monitor": classifier_metadata.get("monitor"),
        },
        "decisions": list(PAIR_CLASSES),
        "same_index": int(SAME_INDEX),
    }
    config_path.write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info("Artefactos guardados: %s | %s", metrics_path, config_path)
    return metrics_path, config_path


# --------------------------------------------------------------------------- #
# 7. Punto de entrada (plan §5 y §7)
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Orquesta el entrenamiento de ``S`` de principio a fin (plan §6).

    Pasos: parsear ``argv`` -> resolver ``--output-dir`` (fuera de ``/home``) ->
    configurar ``logging`` -> sembrar -> resolver dispositivo -> leer las épocas
    ya completadas (si ``--resume``) -> construir datos, modelo (con ``C``
    cargado y congelado), optimizador, scheduler y ``Trainer`` -> ``fit`` ->
    ``metrics.json``/``config.json``.

    Parameters
    ----------
    argv:
        Lista de argumentos (``None`` = ``sys.argv[1:]``).

    Returns
    -------
    int
        ``0`` si el entrenamiento termina, ``130`` si se interrumpe con Ctrl+C.
    """
    args = build_arg_parser().parse_args(argv)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = resolve_output_dir(args.output_dir, stamp=stamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = setup_logging(output_dir)

    LOGGER.info("=" * 78)
    LOGGER.info(
        "train_comparator.py | src=%s | inicio=%s", __version__, stamp
    )
    LOGGER.info("Salida: %s | log: %s", output_dir, log_file)
    LOGGER.info("=" * 78)

    set_seed(int(args.seed))
    device = resolve_device(args.device)
    data_root = resolve_data_root(args.data_root)

    # Épocas ya completadas (sólo metadatos) para que el coseno cubra el run.
    completed_epochs = (
        completed_epochs_from_checkpoint(args.resume) if args.resume else 0
    )
    start_epoch = completed_epochs + 1
    total_epochs = completed_epochs + int(args.epochs)
    if args.resume:
        LOGGER.info(
            "Reanudando desde %s: %d épocas completadas -> épocas %d..%d",
            args.resume,
            completed_epochs,
            start_epoch,
            total_epochs,
        )

    config = build_train_config(args, data_root)
    comparator, classifier_metadata = build_comparator_model(args, device)

    train_pairs, val_pairs = build_pair_datasets(args)
    train_loader, val_loader = build_pair_loaders(args, train_pairs, val_pairs)

    optimizer = build_optimizer(
        comparator, lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    scheduler = build_scheduler(
        optimizer,
        total_epochs=total_epochs,
        warmup_epochs=int(args.warmup_epochs),
        min_lr=float(args.min_lr),
        name=args.scheduler,
    )
    # BCE sobre los dos logits [same, different] contra el objetivo one-hot.
    criterion = nn.BCEWithLogitsLoss()

    writer = build_summary_writer(bool(args.tensorboard), output_dir / "tb")
    trainer = ComparatorTrainer(
        comparator,
        device,
        criterion,
        optimizer,
        scheduler,
        config=config,
        writer=writer,
    )
    trainer.start_epoch = start_epoch

    resumed_history: List[Dict[str, Any]] = []
    if args.resume:
        metadata = load_checkpoint(
            args.resume, comparator, optimizer, scheduler, device=device
        )
        trainer.best_metric = metadata["best_metric"]
        trainer.start_epoch = int(metadata["epoch"]) + 1
        resumed_history = list(metadata.get("history") or [])
        LOGGER.info(
            "Estado de S restaurado: epoch=%d | best %s=%s | historia previa=%d",
            int(metadata["epoch"]),
            metadata["monitor"],
            metadata["best_metric"],
            len(resumed_history),
        )

    try:
        history, best_metric = trainer.fit(train_loader, val_loader, output_dir)
    except KeyboardInterrupt:
        LOGGER.warning(
            "Entrenamiento interrumpido por el usuario; revisa "
            "%s/checkpoints/last.pt",
            output_dir,
        )
        return 130

    # ``fit`` devuelve sólo las épocas de esta invocación; en un ``--resume`` se
    # antepone el historial del checkpoint para que ``metrics.json`` (y el
    # resumen) cubran el run completo. Los ``.pt`` guardados por ``fit``
    # contienen, por diseño de ``Trainer``, el historial de esta invocación.
    full_history: List[Dict[str, Any]] = resumed_history + list(history)

    save_run_artifacts(
        output_dir=output_dir,
        args=args,
        config=config,
        history=full_history,
        best_metric=best_metric,
        device=device,
        classifier_metadata=classifier_metadata,
        pair_counts=(len(train_pairs), len(val_pairs)),
    )

    monitor = monitor_key(config.monitor)
    best_record = best_epoch(full_history, monitor, config.monitor_mode)
    if best_record is not None:
        LOGGER.info(
            "Resumen: mejor %s=%.4f en epoch=%d | val_acc_same=%.1f%% | "
            "val_acc_different=%.1f%%",
            config.monitor,
            float(best_record[monitor]),
            int(best_record["epoch"]),
            float(best_record.get("val_acc_same", 0.0)),
            float(best_record.get("val_acc_different", 0.0)),
        )
    LOGGER.info(
        "Listo. Checkpoints en %s/checkpoints (best.pt, last.pt).", output_dir
    )
    if writer is not None:
        writer.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
