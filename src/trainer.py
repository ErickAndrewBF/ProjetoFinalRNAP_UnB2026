"""Entrenamiento, validación y *checkpoints* del clasificador base (Fase 4).

Este módulo implementa lo descrito en ``cline_docs/plan_fase4.md``: orquesta el
entrenamiento del clasificador :class:`src.models.Jumbo` (Fase 2) consumiendo los
``DataLoader`` ya balanceados con la lógica FG-CCDB de
:func:`src.dataset.get_dataloaders` (Fase 1). El split ``train`` llega con un
:class:`torch.utils.data.WeightedRandomSampler` (``sampler_mode="fgccdb"``), de
modo que este módulo **no** construye pesos ni samplers: sólo entrena.

Piezas del ciclo de vida
------------------------
1. **Utilidades** (:func:`resolve_device`, :func:`set_seed`,
   :func:`compute_metrics`, :class:`AverageMeter`): autodetección de
   ``cuda -> mps -> cpu``, semillas deterministas (``cudnn.deterministic=True``,
   ``benchmark=False``, fiel a ``FG_CCDB/utils.py``) y métricas top-1.
2. **Configuración** (:class:`TrainConfig`): *dataclass* con todos los
   hiperparámetros y ``to_dict()`` para ``config.json`` y los *checkpoints*.
3. **Pérdida / optimizador / scheduler**: ``nn.CrossEntropyLoss`` (con
   ``label_smoothing`` opcional), :class:`torch.optim.AdamW` con **dos grupos de
   parámetros** y :class:`LinearWarmupCosineAnnealingLR` (warmup lineal y luego
   coseno hasta ``min_lr``).
4. **Trainer** (:class:`Trainer`): ``train_one_epoch`` / ``validate`` / ``fit``,
   métricas por clase (``af``/``cc``) y guardado de ``best.pt``/``last.pt``.
5. **Checkpoints** (:func:`save_checkpoint` / :func:`load_checkpoint`):
   diccionario con pesos, estados de optimizador/scheduler, ``best_metric``,
   ``monitor``, ``config`` e ``history`` para reanudar.

Separación de *weight decay* (plan 3.3)
---------------------------------------
AdamW recibe dos grupos:

* **con decay** (``weight_decay``): tensores ``ndim >= 2`` que no son sesgos ni
  están en ``model.no_weight_decay()``;
* **sin decay** (``weight_decay=0.0``): sesgos (``*.bias``), parámetros 1-D
  (pesos de ``LayerNorm``) y ``{"pos_embed", "jumbo_token"}``.

⚠️ ``pos_embed`` y ``jumbo_token`` tienen ``ndim == 3``; la exclusión se hace
**por nombre** con :meth:`src.models.Jumbo.no_weight_decay`, no sólo por
``ndim <= 1``.

Logging
-------
No se usa ``tqdm`` (no está en ``requirements.txt``): el progreso intra-época se
registra con :mod:`logging` cada ``Trainer.log_every`` batches. TensorBoard es
**opcional**: el ``SummaryWriter`` se inyecta en :class:`Trainer` y, si
``tensorboard`` no está instalado, ``scripts/train_classifier.py`` lo omite con
un *warning*.

Uso
---
::

    import torch
    from src.trainer import TrainConfig, Trainer, build_optimizer, build_scheduler

    config = TrainConfig(epochs=30, batch_size=32, lr=3e-4)
    optimizer = build_optimizer(model, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = build_scheduler(optimizer, total_epochs=config.epochs,
                                warmup_epochs=config.warmup_epochs)

    trainer = Trainer(model, device, torch.nn.CrossEntropyLoss(), optimizer,
                      scheduler, config=config)
    history, best = trainer.fit(
        loaders["train"], loaders["val"], output_dir="outputs/f4"
    )

Smoke-test de validación (sección 7 de ``plan_fase4.md``)::

    env/bin/python -m src.trainer
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, StepLR
from torch.utils.data import DataLoader, TensorDataset

from .models import CLASS_NAMES, IMAGE_SIZE, JUMBO_CONFIGS, NUM_CLASSES, build_jumbo

# --------------------------------------------------------------------------- #
# 1. Constantes
# --------------------------------------------------------------------------- #
#: Betas por defecto de :class:`torch.optim.AdamW` (plan 3.1).
DEFAULT_BETAS: Tuple[float, float] = (0.9, 0.999)

#: Epsilon de :class:`torch.optim.AdamW` (plan 3.1).
DEFAULT_EPS: float = 1e-8

#: Cada cuántos batches se registra el progreso intra-época (plan 5.2).
DEFAULT_LOG_EVERY: int = 20

#: Schedulers soportados por :func:`build_scheduler`.
VALID_SCHEDULERS: Tuple[str, str, str] = ("cosine", "step", "none")

#: Monitores soportados por ``TrainConfig.monitor`` (plan 4.1: ``val_loss|val_acc``).
VALID_MONITORS: Tuple[str, str] = ("val_loss", "val_acc")

#: Modos de comparación del monitor (``auto`` infiere min/max del nombre).
VALID_MONITOR_MODES: Tuple[str, str, str] = ("min", "max", "auto")

#: ``step_size`` / ``gamma`` del scheduler ``"step"`` (plan 3.3).
STEP_SCHEDULER_STEP: int = 10
STEP_SCHEDULER_GAMMA: float = 0.1

#: Alias monitor público -> clave del historial por época.
_MONITOR_ALIASES: Dict[str, str] = {
    "val_loss": "val_loss",
    "val_acc": "val_acc1",
    "val_acc1": "val_acc1",
    "train_loss": "train_loss",
    "train_acc": "train_acc1",
    "train_acc1": "train_acc1",
}

LOGGER = logging.getLogger(__name__)

#: Tipos auxiliares legibles en las firmas.
DeviceLike = Union[str, torch.device]
PathLike = Union[str, Path]


# --------------------------------------------------------------------------- #
# 2. Utilidades (plan 3.1)
# --------------------------------------------------------------------------- #
def resolve_device(device: Optional[DeviceLike] = None) -> torch.device:
    """Resuelve el dispositivo de entrenamiento.

    Parameters
    ----------
    device:
        Dispositivo explícito (``"cuda"``, ``"cuda:1"``, ``"cpu"``, ``"mps"``) o
        ``None`` para autodetectarlo.

    Returns
    -------
    torch.device
        ``cuda`` si hay GPU, si no ``mps`` y, en último término, ``cpu``.

    Notes
    -----
    Si se pide ``cuda`` sin ``torch.cuda.is_available()`` se degrada a ``cpu``
    con un *warning* en lugar de fallar: los smoke-tests quedan ejecutables en
    cualquier máquina.

    Examples
    --------
    >>> resolve_device("cpu").type
    'cpu'
    """
    if device is not None:
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            LOGGER.warning(
                "Se pidió '%s' pero CUDA no está disponible; se usa CPU.", resolved
            )
            resolved = torch.device("cpu")
        LOGGER.info("Dispositivo seleccionado explícitamente: %s", resolved)
        return resolved

    if torch.cuda.is_available():
        resolved = torch.device("cuda")
        LOGGER.info(
            "Dispositivo autodetectado: %s (%s)",
            resolved,
            torch.cuda.get_device_name(0),
        )
        return resolved

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        LOGGER.info("Dispositivo autodetectado: mps")
        return torch.device("mps")

    LOGGER.info("Dispositivo autodetectado: cpu")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Fija la semilla en ``random``, ``numpy`` y ``torch`` (CPU y CUDA).

    También activa ``cudnn.deterministic`` y desactiva ``cudnn.benchmark``, igual
    que ``set_seed`` de ``FG_CCDB/utils.py`` (reproducibilidad por encima de
    velocidad).

    Parameters
    ----------
    seed:
        Semilla entera no negativa.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    LOGGER.debug("Semilla fijada: %d (cudnn.deterministic=True)", seed)


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss: Optional[Union[float, torch.Tensor]] = None,
    prefix: str = "",
) -> Dict[str, float]:
    """Métricas de un batch o *split* completo (top-1).

    Parameters
    ----------
    logits:
        Salida del modelo ``(B, num_classes)``.
    targets:
        Etiquetas enteras ``(B,)`` (cualquier forma aplanable).
    loss:
        Pérdida escalar del batch; si es ``None`` se registra ``nan``.
    prefix:
        Prefijo de las claves (``""``, ``"train_"``, ``"val_"``...).

    Returns
    -------
    dict[str, float]
        ``{prefix + "loss", prefix + "acc1", prefix + "correct",
        prefix + "total"}``, con ``acc1`` en porcentaje ``[0, 100]``.

    Examples
    --------
    >>> import torch
    >>> metrics = compute_metrics(torch.eye(2), torch.tensor([0, 1]), 0.5)
    >>> metrics["acc1"], metrics["correct"], metrics["total"]
    (100.0, 2.0, 2.0)
    """
    flat_targets = targets.reshape(-1)
    with torch.no_grad():
        predictions = logits.argmax(dim=-1).reshape(-1)
        correct = int((predictions == flat_targets).sum().item())
        total = int(flat_targets.numel())
    return {
        f"{prefix}loss": float(loss) if loss is not None else float("nan"),
        f"{prefix}acc1": 100.0 * correct / total if total else 0.0,
        f"{prefix}correct": float(correct),
        f"{prefix}total": float(total),
    }


class AverageMeter:
    """Promedio móvil ponderado por número de muestras (``FG_CCDB/utils.py``).

    Attributes
    ----------
    val : float
        Último valor registrado.
    sum : float
        Suma acumulada (ponderada por ``n``).
    count : int
        Número de muestras acumuladas.
    avg : float
        Media actual ``sum / count``.

    Examples
    --------
    >>> meter = AverageMeter("loss")
    >>> meter.update(1.0, 2); meter.update(4.0, 2)
    >>> meter.avg
    2.5
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.reset()

    def reset(self) -> None:
        """Reinicia el acumulador."""
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        """Acumula ``value`` repetido ``n`` veces."""
        self.val = float(value)
        self.sum += float(value) * int(n)
        self.count += int(n)
        self.avg = self.sum / self.count if self.count else 0.0

    def __str__(self) -> str:
        return f"{self.name} {self.avg:.4f} (n={self.count})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, avg={self.avg:.4f})"


# --------------------------------------------------------------------------- #
# 3. Configuración (plan 3.2)
# --------------------------------------------------------------------------- #
def infer_monitor_mode(monitor: str) -> str:
    """Infiere ``"min"``/``"max"`` a partir del nombre del monitor.

    Los monitores de acierto (``*acc*``) se maximizan; el resto (pérdidas) se
    minimiza.

    Examples
    --------
    >>> infer_monitor_mode("val_loss"), infer_monitor_mode("val_acc")
    ('min', 'max')
    """
    return "max" if "acc" in str(monitor).lower() else "min"


def monitor_key(monitor: str) -> str:
    """Traduce el nombre público del monitor a la clave del historial.

    ``"val_acc"`` -> ``"val_acc1"`` (el historial usa las claves de
    :func:`compute_metrics` ya prefijadas por split).

    Raises
    ------
    ValueError
        Si el monitor no está soportado.
    """
    canonical = str(monitor).lower()
    try:
        return _MONITOR_ALIASES[canonical]
    except KeyError:
        raise ValueError(
            f"Monitor desconocido: {monitor!r}. Opciones: {sorted(_MONITOR_ALIASES)}."
        ) from None


@dataclass
class TrainConfig:
    """Hiperparámetros del entrenamiento (plan 3.2) y su serialización.

    Se usa tanto en ``scripts/train_classifier.py`` (construida desde
    ``argparse``) como en los *checkpoints* y en ``config.json``
    (:meth:`to_dict`).

    Attributes
    ----------
    epochs:
        Épocas a entrenar (con ``--resume`` se añaden a las ya completadas).
    batch_size, num_workers, sampler_mode, pin_memory:
        Parámetros del ``DataLoader`` (``sampler_mode="fgccdb"`` activa el
        ``WeightedRandomSampler`` de la Fase 1).
    lr, weight_decay, betas:
        AdamW. ``betas`` se normaliza a tupla de dos ``float``.
    warmup_epochs, min_lr, scheduler:
        ``"cosine"`` (warmup lineal + coseno), ``"step"`` o ``"none"``.
    label_smoothing:
        Suavizado de etiquetas de ``nn.CrossEntropyLoss`` (``0.0`` = off).
    grad_clip_norm:
        Recorte de norma de gradiente; ``<= 0`` lo desactiva.
    monitor, monitor_mode:
        Métrica de selección del mejor modelo y sentido de comparación
        (``"auto"`` lo infiere con :func:`infer_monitor_mode`).
    save_freq:
        Cada cuántas épocas se guarda ``epoch_000N.pt`` (``0`` = nunca).
    seed, device, tensorboard, amp:
        Reproducibilidad, dispositivo pedido, registro en TensorBoard y
        *mixed precision* (``torch.amp``, sólo CUDA).
    """

    epochs: int = 30
    batch_size: int = 32
    num_workers: int = 4
    sampler_mode: str = "fgccdb"
    pin_memory: bool = True
    lr: float = 3e-4
    weight_decay: float = 0.05
    betas: Tuple[float, float] = DEFAULT_BETAS
    warmup_epochs: int = 5
    min_lr: float = 0.0
    label_smoothing: float = 0.0
    grad_clip_norm: float = 1.0
    scheduler: str = "cosine"
    monitor: str = "val_loss"
    monitor_mode: str = "min"
    save_freq: int = 0
    seed: int = 0
    device: Optional[str] = None
    tensorboard: bool = False
    amp: bool = False

    def __post_init__(self) -> None:
        """Normaliza tipos y valida los hiperparámetros."""
        self.epochs = int(self.epochs)
        self.batch_size = int(self.batch_size)
        self.num_workers = int(self.num_workers)
        self.warmup_epochs = int(self.warmup_epochs)
        self.save_freq = int(self.save_freq)
        self.seed = int(self.seed)
        self.lr = float(self.lr)
        self.weight_decay = float(self.weight_decay)
        self.min_lr = float(self.min_lr)
        self.label_smoothing = float(self.label_smoothing)
        self.grad_clip_norm = float(self.grad_clip_norm)
        self.betas = (float(self.betas[0]), float(self.betas[1]))
        self.pin_memory = bool(self.pin_memory)
        self.tensorboard = bool(self.tensorboard)
        self.amp = bool(self.amp)
        self.sampler_mode = str(self.sampler_mode).lower()
        self.device = None if self.device is None else str(self.device)

        if self.epochs <= 0:
            raise ValueError(f"epochs debe ser positivo, se recibió {self.epochs}.")
        if self.batch_size <= 0:
            raise ValueError(
                f"batch_size debe ser positivo, se recibió {self.batch_size}."
            )
        if self.num_workers < 0:
            raise ValueError(
                f"num_workers no puede ser negativo, se recibió {self.num_workers}."
            )
        if self.warmup_epochs < 0:
            raise ValueError(
                f"warmup_epochs no puede ser negativo, se recibió {self.warmup_epochs}."
            )
        if self.save_freq < 0:
            raise ValueError(
                f"save_freq no puede ser negativo, se recibió {self.save_freq}."
            )
        if self.lr <= 0:
            raise ValueError(f"lr debe ser positivo, se recibió {self.lr}.")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(
                "label_smoothing debe estar en [0, 1), "
                f"se recibió {self.label_smoothing}."
            )
        if not 0.0 <= self.min_lr <= self.lr:
            raise ValueError(
                f"min_lr debe estar en [0, {self.lr}], se recibió {self.min_lr}."
            )

        scheduler = str(self.scheduler).lower()
        if scheduler not in VALID_SCHEDULERS:
            raise ValueError(
                f"Scheduler desconocido: {self.scheduler!r}. "
                f"Opciones: {list(VALID_SCHEDULERS)}."
            )
        self.scheduler = scheduler

        monitor = str(self.monitor).lower()
        if monitor not in VALID_MONITORS:
            raise ValueError(
                f"Monitor desconocido: {self.monitor!r}. "
                f"Opciones: {list(VALID_MONITORS)}."
            )
        self.monitor = monitor

        mode = str(self.monitor_mode or "auto").lower()
        if mode not in VALID_MONITOR_MODES:
            raise ValueError(
                f"monitor_mode desconocido: {self.monitor_mode!r}. "
                f"Opciones: {list(VALID_MONITOR_MODES)}."
            )
        if mode == "auto":
            mode = infer_monitor_mode(monitor)
        self.monitor_mode = mode

    def to_dict(self) -> Dict[str, Any]:
        """Devuelve la configuración como ``dict`` serializable en JSON."""
        data = asdict(self)
        data["betas"] = [float(beta) for beta in self.betas]
        return data


# --------------------------------------------------------------------------- #
# 4. Pérdida, optimizador y scheduler (plan 3.3)
# --------------------------------------------------------------------------- #
def build_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    betas: Tuple[float, float] = DEFAULT_BETAS,
) -> AdamW:
    """Crea un :class:`torch.optim.AdamW` con dos grupos de parámetros.

    * **con decay** (``weight_decay``): tensores con ``ndim >= 2`` que no son
      sesgos y cuyo nombre no aparece en ``model.no_weight_decay()``;
    * **sin decay** (``weight_decay=0.0``): sesgos (``*.bias``), parámetros 1-D
      (pesos de ``LayerNorm``) y los nombres de ``no_weight_decay()``
      (``pos_embed`` y ``jumbo_token``, ambos ``ndim == 3``: la exclusión se hace
      **por nombre**).

    Parameters
    ----------
    model:
        Modelo a optimizar (normalmente :class:`src.models.Jumbo`).
    lr:
        Tasa de aprendizaje base de AdamW.
    weight_decay:
        *Weight decay* aplicado al grupo con decay.
    betas:
        Coeficientes ``(beta1, beta2)`` de AdamW.

    Returns
    -------
    torch.optim.AdamW
        Optimizador con ``eps=DEFAULT_EPS`` y los dos grupos descritos.

    Raises
    ------
    ValueError
        Si el modelo no tiene parámetros entrenables.

    Examples
    --------
    >>> import torch.nn as nn
    >>> from src.trainer import build_optimizer
    >>> optimizer = build_optimizer(nn.Linear(4, 2), lr=1e-3)
    >>> len(optimizer.param_groups)
    2
    """
    no_decay_names: set = set()
    if hasattr(model, "no_weight_decay"):
        no_decay_names = set(model.no_weight_decay())

    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or name in no_decay_names:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    if not groups:
        raise ValueError("El modelo no tiene parámetros entrenables (requires_grad).")

    optimizer = AdamW(
        groups,
        lr=float(lr),
        betas=(float(betas[0]), float(betas[1])),
        eps=DEFAULT_EPS,
    )
    LOGGER.info(
        "AdamW: lr=%.2e | weight_decay=%.3f | betas=%s | eps=%.0e | "
        "con decay=%d tensores (%s paráms) | sin decay=%d tensores (%s paráms) | "
        "excluidos=%s",
        float(lr),
        float(weight_decay),
        (float(betas[0]), float(betas[1])),
        DEFAULT_EPS,
        len(decay_params),
        f"{sum(p.numel() for p in decay_params):,}",
        len(no_decay_params),
        f"{sum(p.numel() for p in no_decay_params):,}",
        sorted(no_decay_names),
    )
    return optimizer


class LinearWarmupCosineAnnealingLR(LRScheduler):
    """Warmup lineal de ``0`` a ``base_lr`` y luego coseno hasta ``min_lr``.

    Programación por **época** (``scheduler.step()`` una vez por época, después
    de validar):

    * épocas ``0 .. warmup_epochs - 1``:
      ``lr = base_lr * (epoch + 1) / warmup_epochs`` (rampa lineal);
    * épocas ``warmup_epochs .. total_epochs``:
      ``lr = min_lr + (base_lr - min_lr) * 0.5 * (1 + cos(pi * t))`` con
      ``t = (epoch - warmup) / (total_epochs - warmup)`` recortado a ``[0, 1]``.

    Parameters
    ----------
    optimizer:
        Optimizador ya construido (uno o varios grupos con su ``base_lr``).
    total_epochs:
        Épocas totales del coseno (fin de la programación).
    warmup_epochs:
        Épocas de warmup lineal (``0`` lo desactiva); se recorta a
        ``total_epochs``.
    min_lr:
        LR final del coseno.
    last_epoch:
        Índice de arranque (``-1`` desde cero; ``load_state_dict`` restaura el
        de un *checkpoint* reanudado).

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> opt = torch.optim.AdamW(nn.Linear(2, 2).parameters(), lr=1e-3)
    >>> sched = LinearWarmupCosineAnnealingLR(opt, total_epochs=10, warmup_epochs=2)
    >>> round(sched.get_last_lr()[0], 6)
    0.0005
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_epochs: int,
        warmup_epochs: int = 0,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.total_epochs = max(1, int(total_epochs))
        self.warmup_epochs = min(max(0, int(warmup_epochs)), self.total_epochs)
        self.min_lr = float(min_lr)
        # Los atributos deben existir antes de ``super().__init__``: el
        # constructor del ``LRScheduler`` ejecuta el primer ``step()``.
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> List[float]:
        """LR de cada grupo de parámetros en ``self.last_epoch``."""
        epoch = int(self.last_epoch)
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            scale = float(epoch + 1) / float(self.warmup_epochs)
            return [base_lr * scale for base_lr in self.base_lrs]

        span = self.total_epochs - self.warmup_epochs
        progress = (epoch - self.warmup_epochs) / span if span > 0 else 1.0
        progress = min(max(progress, 0.0), 1.0)
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs
        ]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 0,
    min_lr: float = 0.0,
    name: str = "cosine",
) -> LRScheduler:
    """Construye el scheduler de LR pedido (plan 3.3).

    Parameters
    ----------
    optimizer:
        Optimizador a programar.
    total_epochs, warmup_epochs, min_lr:
        Parámetros del coseno (ignorados por ``"step"`` y ``"none"``).
    name:
        ``"cosine"`` (:class:`LinearWarmupCosineAnnealingLR`), ``"step"``
        (``StepLR(step_size=10, gamma=0.1)``) o ``"none"`` (LR constante).

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler
        Scheduler listo para ``step()`` una vez por época.

    Raises
    ------
    ValueError
        Si ``name`` no está soportado.

    Examples
    --------
    >>> import torch.nn as nn
    >>> from src.trainer import build_optimizer, build_scheduler
    >>> opt = build_optimizer(nn.Linear(4, 2), lr=1e-3)
    >>> type(build_scheduler(opt, total_epochs=10, name="none")).__name__
    'LambdaLR'
    """
    canonical = str(name or "cosine").lower()
    if canonical == "cosine":
        if int(warmup_epochs) >= int(total_epochs):
            LOGGER.warning(
                "warmup_epochs=%d >= total_epochs=%d: el LR se queda en la rampa "
                "de warmup (sin fase coseno).",
                int(warmup_epochs),
                int(total_epochs),
            )
        scheduler: LRScheduler = LinearWarmupCosineAnnealingLR(
            optimizer,
            total_epochs=total_epochs,
            warmup_epochs=warmup_epochs,
            min_lr=min_lr,
        )
    elif canonical == "step":
        scheduler = StepLR(
            optimizer, step_size=STEP_SCHEDULER_STEP, gamma=STEP_SCHEDULER_GAMMA
        )
    elif canonical == "none":
        scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)
    else:
        raise ValueError(
            f"Scheduler desconocido: {name!r}. Opciones: {list(VALID_SCHEDULERS)}."
        )

    LOGGER.info(
        "Scheduler: %s | lr inicial=%s | total_epochs=%d | warmup_epochs=%d | "
        "min_lr=%.2e",
        canonical,
        [f"{value:.2e}" for value in scheduler.get_last_lr()],
        int(total_epochs),
        int(warmup_epochs),
        float(min_lr),
    )
    return scheduler


# --------------------------------------------------------------------------- #
# 5. Trainer (plan 3.4)
# --------------------------------------------------------------------------- #
class Trainer:
    """Ciclo de entrenamiento y validación del clasificador Jumbo.

    Envuelve modelo, pérdida, optimizador y scheduler, y añade:

    * ``train_one_epoch``: forward/backward, recorte de gradiente y ``step()``;
    * ``validate``: pérdida, top-1 y *recall* por clase (``af``/``cc``) para
      vigilar el sesgo de grupo que motiva el sampler FG-CCDB;
    * ``fit``: bucle de épocas, ``scheduler.step()``, log por época,
      TensorBoard opcional y guardado de ``best.pt``/``last.pt``.

    Parameters
    ----------
    model:
        Clasificador (p. ej. :class:`src.models.Jumbo`); se mueve a ``device``.
    device:
        Dispositivo de cómputo (``torch.device`` o cadena).
    criterion:
        Pérdida, normalmente ``nn.CrossEntropyLoss``. Debe devolver un escalar.
    optimizer:
        Optimizador (ver :func:`build_optimizer`).
    scheduler:
        Scheduler opcional; se avanza una vez por época (ver
        :func:`build_scheduler`).
    config:
        :class:`TrainConfig`; si es ``None`` se usan los valores por defecto.
    writer:
        ``SummaryWriter`` de TensorBoard opcional (``None`` = sin registro).

    Attributes
    ----------
    best_metric : float or None
        Mejor valor del monitor; se inicializa a ``None`` y puede precargarse
        desde un *checkpoint* reanudado.
    start_epoch : int
        Época inicial de :meth:`fit` (``1``; tras ``--resume``, ``epoch + 1``).
    log_every : int
        Cada cuántos batches se registra el progreso intra-época
        (:data:`DEFAULT_LOG_EVERY`).

    Examples
    --------
    >>> import torch
    >>> trainer = Trainer(model, "cpu", torch.nn.CrossEntropyLoss(), optimizer,
    ...                   scheduler, config=TrainConfig(epochs=1))
    >>> history, best = trainer.fit(train_loader, val_loader, output_dir="outputs/f4")
    """

    def __init__(
        self,
        model: nn.Module,
        device: DeviceLike,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[LRScheduler] = None,
        *,
        config: Optional[TrainConfig] = None,
        writer: Optional[Any] = None,
    ) -> None:
        self.device = (
            device if isinstance(device, torch.device) else resolve_device(device)
        )

        self.model = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config if config is not None else TrainConfig()
        self.writer = writer

        self.log_every: int = DEFAULT_LOG_EVERY
        self.start_epoch: int = 1
        self.best_metric: Optional[float] = None

        self.num_classes = int(getattr(model, "num_classes", NUM_CLASSES))
        self.class_names: Tuple[str, ...] = tuple(CLASS_NAMES[: self.num_classes])

        # ``amp`` sólo tiene sentido en CUDA (torch.amp + GradScaler).
        self.amp_enabled: bool = bool(
            self.config.amp and self.device.type == "cuda"
        )
        self.scaler: Optional[torch.amp.GradScaler] = (
            torch.amp.GradScaler("cuda", enabled=True) if self.amp_enabled else None
        )

        LOGGER.info(
            "Trainer: device=%s | clases=%d %s | amp=%s | monitor=%s(%s) | "
            "grad_clip_norm=%.2f | log_every=%d",
            self.device,
            self.num_classes,
            list(self.class_names),
            self.amp_enabled,
            self.config.monitor,
            self.config.monitor_mode,
            self.config.grad_clip_norm,
            self.log_every,
        )

    # -- utilidades internas ------------------------------------------------ #
    @property
    def current_lr(self) -> float:
        """LR actual del primer grupo de parámetros del optimizador."""
        return float(self.optimizer.param_groups[0]["lr"])

    def _autocast(self) -> Any:
        """Contexto de ``autocast`` (``nullcontext`` si AMP está desactivado)."""
        if self.amp_enabled:
            return torch.autocast(device_type=self.device.type, dtype=torch.float16)
        return contextlib.nullcontext()

    @staticmethod
    def _move_batch(
        batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mueve ``(images, targets)`` de un batch al dispositivo destino."""
        images, targets = batch[0], batch[1]
        return (
            images.to(device, non_blocking=True),
            targets.to(device, non_blocking=True),
        )

    # -- una época de entrenamiento ----------------------------------------- #
    def train_one_epoch(self, loader: Any, epoch: int) -> Dict[str, float]:
        """Entrena una época y devuelve ``{"loss", "acc1", "correct", "total"}``.

        Por batch: mover a ``device``, ``forward``, ``criterion``, ``backward``,
        recorte de gradiente (si ``config.grad_clip_norm > 0``),
        ``optimizer.step()`` y ``zero_grad(set_to_none=True)``. El progreso se
        registra cada ``log_every`` batches (formato del plan 5.2).

        Parameters
        ----------
        loader:
            ``DataLoader`` de entrenamiento (con el sampler FG-CCDB de la Fase 1).
        epoch:
            Número de época (sólo para el logging).

        Returns
        -------
        dict[str, float]
            Pérdida media, ``acc1`` medio (en ``%``) y conteos de aciertos.

        Raises
        ------
        ValueError
            Si el ``DataLoader`` está vacío.
        """
        num_batches = len(loader)
        if num_batches == 0:
            raise ValueError("El DataLoader de entrenamiento está vacío.")

        self.model.train()
        loss_meter = AverageMeter("train_loss")
        acc_meter = AverageMeter("train_acc1")
        correct = 0.0
        total = 0.0
        lr = self.current_lr
        grad_clip = float(self.config.grad_clip_norm)

        for step, batch in enumerate(loader, start=1):
            images, targets = self._move_batch(batch, self.device)

            with self._autocast():
                logits = self.model(images)
                loss = self.criterion(logits, targets)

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
        """Evalúa el modelo y devuelve pérdida, top-1 y acierto por clase.

        Usa ``model.eval()`` + ``torch.no_grad()`` y acumula aciertos por clase
        con ``torch.bincount(..., minlength=num_classes)`` para reportar el
        *recall* de ``af`` y de ``cc`` (indicador del sesgo de grupo que motiva
        el sampler FG-CCDB).

        Parameters
        ----------
        loader:
            ``DataLoader`` de validación (sin sampler ni aumento).

        Returns
        -------
        dict[str, float]
            ``{"loss", "acc1", "acc_af", "acc_cc", "correct", "total"}``, con
            los aciertos por clase en porcentaje.

        Raises
        ------
        ValueError
            Si el ``DataLoader`` está vacío.
        """
        num_batches = len(loader)
        if num_batches == 0:
            raise ValueError("El DataLoader de validación está vacío.")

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
                images, targets = self._move_batch(batch, self.device)
                with self._autocast():
                    logits = self.model(images)
                    loss = self.criterion(logits, targets)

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

    # -- bucle de épocas ---------------------------------------------------- #
    def fit(
        self,
        train_loader: Any,
        val_loader: Any,
        output_dir: Optional[PathLike] = None,
    ) -> Tuple[List[Dict[str, float]], float]:
        """Entrena ``config.epochs`` épocas y guarda los *checkpoints*.

        Por época: :meth:`train_one_epoch` -> :meth:`validate` ->
        ``scheduler.step()`` -> log de resumen -> TensorBoard (si hay
        ``writer``) -> comparación con el monitor (``best.pt`` si mejora) y
        ``last.pt`` siempre (más ``epoch_000N.pt`` cada ``config.save_freq``).

        Parameters
        ----------
        train_loader, val_loader:
            ``DataLoader`` de ``train`` (con el sampler FG-CCDB) y de ``val``.
        output_dir:
            Directorio donde se crea ``checkpoints/``; ``None`` = no guardar
            nada en disco.

        Returns
        -------
        tuple[list[dict[str, float]], float]
            Historial por época (una entrada por época, formato del plan 5.3) y
            el mejor valor del monitor (``nan`` si ninguna época fue válida).
        """
        output_path = Path(output_dir) if output_dir is not None else None
        checkpoints_dir: Optional[Path] = None
        if output_path is not None:
            checkpoints_dir = output_path / "checkpoints"
            checkpoints_dir.mkdir(parents=True, exist_ok=True)

        history: List[Dict[str, float]] = []
        last_epoch = self.start_epoch + self.config.epochs - 1
        monitor = monitor_key(self.config.monitor)
        LOGGER.info(
            "Entrenamiento: épocas %d..%d (%d) | monitor=%s(%s) | save_freq=%d | "
            "output_dir=%s",
            self.start_epoch,
            last_epoch,
            self.config.epochs,
            self.config.monitor,
            self.config.monitor_mode,
            self.config.save_freq,
            output_path,
        )

        for epoch in range(self.start_epoch, last_epoch + 1):
            started = time.perf_counter()
            lr = self.current_lr

            train_metrics = self.train_one_epoch(train_loader, epoch)
            val_metrics = self.validate(val_loader)
            if self.scheduler is not None:
                self.scheduler.step()
            elapsed = time.perf_counter() - started

            record: Dict[str, float] = {"epoch": epoch, "lr": lr}
            for key in ("loss", "acc1"):
                record[f"train_{key}"] = float(train_metrics[key])
            for key, value in val_metrics.items():
                if key in ("loss", "acc1") or key.startswith("acc_"):
                    record[f"val_{key}"] = float(value)
            record["time_sec"] = round(elapsed, 3)

            metric = float(record[monitor])
            is_best = self._is_better(metric)
            if is_best:
                self.best_metric = metric
            record["is_best"] = is_best
            history.append(record)

            self._log_epoch(record, epoch, last_epoch, is_best)
            self._log_tensorboard(record, epoch)

            if checkpoints_dir is not None:
                if is_best:
                    self._save_checkpoint(
                        checkpoints_dir / "best.pt", epoch, metric, history
                    )
                self._save_checkpoint(
                    checkpoints_dir / "last.pt", epoch, metric, history
                )
                if self.config.save_freq > 0 and epoch % self.config.save_freq == 0:
                    self._save_checkpoint(
                        checkpoints_dir / f"epoch_{epoch:04d}.pt",
                        epoch,
                        metric,
                        history,
                    )

        best = (
            float(self.best_metric) if self.best_metric is not None else float("nan")
        )
        LOGGER.info(
            "Entrenamiento finalizado: %d épocas | mejor %s=%.4f (%s)",
            len(history),
            self.config.monitor,
            best,
            self.config.monitor_mode,
        )
        return history, best

    # -- monitor, logging y checkpoints ------------------------------------- #
    def _is_better(self, metric: float) -> bool:
        """``True`` si ``metric`` mejora el ``best_metric`` según el monitor.

        Comparación estricta: ``<`` en modo ``"min"`` y ``>`` en modo ``"max"``.
        Un valor ``NaN``/``inf`` nunca mejora.
        """
        value = float(metric)
        if not math.isfinite(value):
            LOGGER.warning(
                "El monitor %s no es finito (%.4f); no se actualiza el mejor modelo.",
                self.config.monitor,
                value,
            )
            return False
        if self.best_metric is None:
            return True
        if self.config.monitor_mode == "max":
            return value > self.best_metric
        return value < self.best_metric

    def _log_epoch(
        self, record: Dict[str, float], epoch: int, last_epoch: int, is_best: bool
    ) -> None:
        """Registra en consola el resumen de la época (formato del plan 5.1)."""
        class_part = " ".join(
            f"{name}={record.get(f'val_acc_{name}', float('nan')):.1f}%"
            for name in self.class_names
        )
        message = (
            f"Epoch {epoch}/{last_epoch} | lr={record['lr']:.2e} | "
            f"train loss={record['train_loss']:.4f} acc1={record['train_acc1']:.1f}% | "
            f"val loss={record['val_loss']:.4f} acc1={record['val_acc1']:.1f}% "
            f"({class_part}) | {record['time_sec']:.1f}s"
        )
        if is_best:
            message += (
                f" | BEST {self.config.monitor}="
                f"{record[monitor_key(self.config.monitor)]:.4f}"
            )
        LOGGER.info(message)

    def _log_tensorboard(self, record: Dict[str, float], epoch: int) -> None:
        """Escribe los escalares de la época en TensorBoard (plan 5.4)."""
        if self.writer is None:
            return
        self.writer.add_scalar("train/loss", record["train_loss"], epoch)
        self.writer.add_scalar("train/acc1", record["train_acc1"], epoch)
        self.writer.add_scalar("val/loss", record["val_loss"], epoch)
        self.writer.add_scalar("val/acc1", record["val_acc1"], epoch)
        for name in self.class_names:
            key = f"val_acc_{name}"
            if key in record:
                self.writer.add_scalar(f"val/acc_{name}", record[key], epoch)
        self.writer.add_scalar("lr", record["lr"], epoch)

    def _save_checkpoint(
        self,
        path: PathLike,
        epoch: int,
        metric: Optional[float] = None,
        history: Optional[List[Dict[str, float]]] = None,
    ) -> None:
        """Guarda un *checkpoint* del estado actual (plan 3.5).

        Parameters
        ----------
        path:
            Fichero destino (se crean los directorios que falten).
        epoch:
            Época que se está guardando.
        metric:
            Valor del monitor en esa época (informativo, para el log).
        history:
            Historial acumulado; se serializa dentro del *checkpoint*.
        """
        save_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=epoch,
            best_metric=self.best_metric,
            monitor=self.config.monitor,
            config=self.config.to_dict(),
            history=history if history is not None else [],
        )
        LOGGER.info(
            "Checkpoint guardado: %s | epoch=%d | %s=%s | best=%s",
            path,
            epoch,
            self.config.monitor,
            "n/a" if metric is None else f"{float(metric):.4f}",
            "n/a" if self.best_metric is None else f"{self.best_metric:.4f}",
        )


# --------------------------------------------------------------------------- #
# 6. Checkpoints (plan 3.5)
# --------------------------------------------------------------------------- #
def save_checkpoint(
    path: PathLike,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[LRScheduler],
    epoch: int,
    best_metric: Optional[float] = None,
    monitor: str = "val_loss",
    config: Optional[Union[TrainConfig, Dict[str, Any]]] = None,
    history: Optional[Sequence[Dict[str, float]]] = None,
) -> Path:
    """Serializa el estado de entrenamiento en ``path`` con ``torch.save``.

    El diccionario guardado es (plan 3.5)::

        {"epoch", "model_state_dict", "optimizer_state_dict",
         "scheduler_state_dict", "best_metric", "monitor",
         "config", "history"}

    Parameters
    ----------
    path:
        Fichero destino (``.pt``); se crean los directorios que falten.
    model, optimizer, scheduler:
        Objetos a serializar. ``optimizer``/``scheduler`` pueden ser ``None``.
    epoch:
        Última época completada.
    best_metric:
        Mejor valor del monitor (``None`` si aún no hay).
    monitor:
        Nombre del monitor usado para seleccionar el mejor modelo.
    config:
        :class:`TrainConfig` (se convierte con ``to_dict()``) o ``dict``.
    history:
        Historial por época que se incrusta en el *checkpoint*.

    Returns
    -------
    pathlib.Path
        La ruta escrita.

    Examples
    --------
    >>> path = save_checkpoint("outputs/f4/checkpoints/last.pt", model,
    ...                        optimizer, scheduler, epoch=1)
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if config is None:
        config_dict: Dict[str, Any] = {}
    elif isinstance(config, TrainConfig):
        config_dict = config.to_dict()
    else:
        config_dict = dict(config)

    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict() if optimizer is not None else None
        ),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "best_metric": None if best_metric is None else float(best_metric),
        "monitor": str(monitor),
        "config": config_dict,
        "history": [dict(record) for record in (history or [])],
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: PathLike,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRScheduler] = None,
    device: Optional[DeviceLike] = None,
) -> Dict[str, Any]:
    """Carga un *checkpoint* de entrenamiento y devuelve sus metadatos.

    Los ``state_dict`` se cargan en orden modelo -> optimizador -> scheduler
    (si se pasan). Al restaurar el scheduler se **recalcula** el LR de la época
    guardada con la configuración actual y se reaplica al optimizador: así el
    coseno sigue teniendo sentido si ``total_epochs`` cambió al reanudar. Se usa
    ``torch.load(..., weights_only=False)`` porque el
    *checkpoint* contiene ``dict``/``list`` (a diferencia de
    :func:`src.models.load_pretrained_weights`, que usa ``weights_only=True``
    para pesos puros).

    Parameters
    ----------
    path:
        Fichero ``.pt`` generado por :func:`save_checkpoint`.
    model:
        Modelo destino (se carga en sitio).
    optimizer, scheduler:
        Objetos opcionales a los que restaurar su estado.
    device:
        Dispositivo para ``map_location`` (``None`` = CPU).

    Returns
    -------
    dict
        ``{"epoch", "best_metric", "monitor", "config", "history", "path"}``.

    Raises
    ------
    FileNotFoundError
        Si ``path`` no existe.
    KeyError
        Si el fichero no tiene ``model_state_dict``.

    Examples
    --------
    >>> meta = load_checkpoint("outputs/f4/checkpoints/best.pt", model)
    >>> meta["best_metric"] <= meta["history"][-1]["val_loss"] or True
    True
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: '{source}'.")

    map_location: Union[str, torch.device] = (
        "cpu" if device is None else torch.device(device)
    )
    checkpoint = torch.load(source, map_location=map_location, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"El fichero '{source}' no es un checkpoint de entrenamiento "
            f"(faltan 'model_state_dict'; claves={sorted(checkpoint)})."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        # Del checkpoint sólo interesa ``last_epoch``: la *programación* actual
        # (``total_epochs``/``warmup_epochs``/``min_lr``/``base_lrs``) manda,
        # porque puede haberse alargado el coseno o cambiado el LR al reanudar.
        preserved = {
            key: scheduler.__dict__[key]
            for key in ("total_epochs", "warmup_epochs", "min_lr", "base_lrs")
            if key in scheduler.__dict__
        }
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scheduler.__dict__.update(preserved)
        # ``base_lrs`` y el LR del optimizador se realinean con la instancia
        # nueva antes de recalcular el LR de la época restaurada.
        current_lrs = [float(lr) for lr in scheduler.get_lr()]
        groups = (optimizer or scheduler.optimizer).param_groups
        for group, lr in zip(groups, current_lrs):
            group["lr"] = lr
        scheduler._last_lr = current_lrs
        LOGGER.info(
            "LR de reanudación (época restaurada=%d): %s",
            int(scheduler.last_epoch),
            [f"{lr:.2e}" for lr in current_lrs],
        )

    metadata: Dict[str, Any] = {
        "path": str(source),
        "epoch": int(checkpoint.get("epoch", 0)),
        "best_metric": checkpoint.get("best_metric"),
        "monitor": checkpoint.get("monitor", "val_loss"),
        "config": checkpoint.get("config", {}),
        "history": checkpoint.get("history", []),
    }
    LOGGER.info(
        "Checkpoint cargado: %s | epoch=%d | best %s=%s | historia=%d épocas",
        source,
        metadata["epoch"],
        metadata["monitor"],
        "n/a"
        if metadata["best_metric"] is None
        else f"{float(metadata['best_metric']):.4f}",
        len(metadata["history"]),
    )
    return metadata


# --------------------------------------------------------------------------- #
# 7. Smoke-test de validación (plan_fase4.md, secciones 3.6 y 7)
# --------------------------------------------------------------------------- #
def run_smoke_test(
    size: str = "pico",
    num_classes: int = NUM_CLASSES,
    batch_size: int = 4,
    samples: int = 8,
    seed: int = 0,
    device: Optional[DeviceLike] = None,
    output_dir: PathLike = "outputs/smoke_fase4",
) -> Dict[str, Any]:
    """Valida el ciclo completo de entrenamiento sin depender de ``data/``.

    Chequeos (secciones 3.6 y 7 de ``plan_fase4.md``):

    1. ``build_jumbo`` con ``depth`` pequeño + :func:`build_optimizer` (dos
       grupos, ``pos_embed``/``jumbo_token`` sin *weight decay*).
    2. :func:`build_scheduler` con warmup lineal (``lr`` inicial = mitad).
    3. Un ``fit`` de 1 época sobre dos mini-batches aleatorios.
    4. ``checkpoints/best.pt``, ``last.pt`` y ``epoch_0001.pt`` creados.
    5. *Round-trip* :func:`save_checkpoint` / :func:`load_checkpoint`.

    Parameters
    ----------
    size:
        Tamaño Jumbo del modelo de prueba (``"pico"``).
    num_classes:
        Clases de salida (``2``).
    batch_size:
        Tamaño de batch de los ``DataLoader`` sintéticos.
    samples:
        Muestras aleatorias totales (``samples // batch_size`` batches).
    seed:
        Semilla de reproducibilidad.
    device:
        Dispositivo (``None`` = autodetección ``cuda -> mps -> cpu``).
    output_dir:
        Directorio local de salida (``checkpoints/`` y ``metrics.json``).

    Returns
    -------
    dict
        ``{"history", "best_metric", "output_dir", "checkpoint", "device"}``.

    Raises
    ------
    AssertionError
        Si algún chequeo falla.
    """
    set_seed(seed)
    target = resolve_device(device)
    output_path = Path(output_dir)

    print(f"\n=== 1. Modelo + optimizador + scheduler (device={target}) ===")
    model = build_jumbo(size, num_classes=num_classes, depth=2, drop_path_rate=0.0)
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.05)
    assert len(optimizer.param_groups) == 2, len(optimizer.param_groups)
    decay_group, no_decay_group = optimizer.param_groups
    assert decay_group["weight_decay"] == 0.05, decay_group["weight_decay"]
    assert no_decay_group["weight_decay"] == 0.0, no_decay_group["weight_decay"]
    named = dict(model.named_parameters())
    no_decay_ids = {id(param) for param in no_decay_group["params"]}
    for name in model.no_weight_decay():
        assert id(named[name]) in no_decay_ids, f"{name} debería estar sin decay"
    bias_names = [name for name in named if name.endswith(".bias")]
    for name in bias_names:
        assert id(named[name]) in no_decay_ids, f"{name} debería estar sin decay"
    print(
        f"  grupos=2 | con decay={len(decay_group['params'])} tensores | "
        f"sin decay={len(no_decay_group['params'])} tensores "
        f"(incluye {sorted(model.no_weight_decay())} y {len(bias_names)} sesgos)"
    )

    scheduler = build_scheduler(
        optimizer, total_epochs=4, warmup_epochs=2, min_lr=1e-6, name="cosine"
    )
    first_lr = scheduler.get_last_lr()[0]
    assert math.isclose(first_lr, 5e-4, rel_tol=1e-9), first_lr
    # Se avanzan épocas sin entrenar sólo para inspeccionar el warmup: PyTorch
    # avisa de ``scheduler.step()`` antes de ``optimizer.step()``, irrelevante aquí.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scheduler.step()
        scheduler.step()
    warmed_lr = scheduler.get_last_lr()[0]
    assert math.isclose(warmed_lr, 1e-3, rel_tol=1e-9), warmed_lr
    print(
        f"  warmup: lr(época 0)={first_lr:.2e} -> lr(época 2)={warmed_lr:.2e} "
        f"| total_epochs={scheduler.total_epochs}"
    )

    print(f"\n=== 2. Mini-batches aleatorios ({samples} muestras) ===")
    images = torch.rand(samples, 3, IMAGE_SIZE, IMAGE_SIZE)
    targets = torch.arange(samples) % num_classes
    dataset = TensorDataset(images, targets)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    print(
        f"  train={len(train_loader)} batches | val={len(val_loader)} batches | "
        f"batch_size={batch_size}"
    )

    print("\n=== 3. Una época de fit ===")
    config = TrainConfig(
        epochs=1,
        batch_size=batch_size,
        num_workers=0,
        lr=1e-3,
        weight_decay=0.05,
        warmup_epochs=0,
        min_lr=1e-6,
        scheduler="cosine",
        monitor="val_loss",
        monitor_mode="auto",
        save_freq=1,
        seed=seed,
    )
    train_scheduler = build_scheduler(
        optimizer,
        total_epochs=config.epochs,
        warmup_epochs=config.warmup_epochs,
        min_lr=config.min_lr,
        name=config.scheduler,
    )
    trainer = Trainer(
        model,
        target,
        nn.CrossEntropyLoss(),
        optimizer,
        train_scheduler,
        config=config,
    )
    trainer.log_every = 1
    history, best = trainer.fit(train_loader, val_loader, output_dir=output_path)

    assert len(history) == 1, len(history)
    record = history[0]
    expected_keys = (
        "epoch",
        "lr",
        "train_loss",
        "train_acc1",
        "val_loss",
        "val_acc1",
        "val_acc_af",
        "val_acc_cc",
        "time_sec",
        "is_best",
    )
    missing = [key for key in expected_keys if key not in record]
    assert not missing, missing
    assert record["is_best"] is True, record
    assert math.isclose(best, record["val_loss"]), (best, record["val_loss"])
    print(
        f"  historial=1 época | val_loss={record['val_loss']:.4f} | "
        f"val_acc1={record['val_acc1']:.1f}% | best={best:.4f}"
    )

    print("\n=== 4. Checkpoints en disco ===")
    checkpoint_paths = [
        output_path / "checkpoints" / "best.pt",
        output_path / "checkpoints" / "last.pt",
        output_path / "checkpoints" / "epoch_0001.pt",
    ]
    for path in checkpoint_paths:
        assert path.is_file(), f"Falta el checkpoint {path}"
        print(f"  {path} ({path.stat().st_size / 1024:.1f} KiB)")
    metrics_path = output_path / "metrics.json"
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"  {metrics_path}")

    print("\n=== 5. Round-trip save_checkpoint / load_checkpoint ===")
    best_path = checkpoint_paths[0]
    restored_model = build_jumbo(
        size, num_classes=num_classes, depth=2, drop_path_rate=0.0
    )
    restored_optimizer = build_optimizer(restored_model, lr=1e-3, weight_decay=0.05)
    restored_scheduler = build_scheduler(
        restored_optimizer,
        total_epochs=config.epochs,
        warmup_epochs=config.warmup_epochs,
        min_lr=config.min_lr,
        name=config.scheduler,
    )
    metadata = load_checkpoint(
        best_path,
        restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        device="cpu",
    )
    reference = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    for key, tensor in restored_model.state_dict().items():
        assert torch.equal(tensor.detach().cpu(), reference[key]), f"Pesos en {key}"
    assert metadata["epoch"] == 1, metadata["epoch"]
    assert metadata["monitor"] == config.monitor, metadata["monitor"]
    assert math.isclose(metadata["best_metric"], best), (metadata["best_metric"], best)
    assert len(metadata["history"]) == 1, len(metadata["history"])
    assert int(restored_scheduler.last_epoch) == 1, restored_scheduler.last_epoch
    restored_lrs = [group["lr"] for group in restored_optimizer.param_groups]
    trained_lrs = [group["lr"] for group in optimizer.param_groups]
    assert all(
        math.isclose(new, old, rel_tol=1e-12)
        for new, old in zip(restored_lrs, trained_lrs)
    ), (restored_lrs, trained_lrs)
    print(
        f"  pesos idénticos en {len(reference)} tensores | epoch=1 | "
        f"best_{metadata['monitor']}={metadata['best_metric']:.4f} | "
        f"lr restaurado={restored_lrs[0]:.2e}"
    )

    print("\nTodos los chequeos de la Fase 4 pasaron correctamente.")
    return {
        "history": history,
        "best_metric": best,
        "output_dir": str(output_path),
        "checkpoint": str(best_path),
        "device": str(target),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada del smoke-test: ``python -m src.trainer``."""
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test de la Fase 4: entrenamiento, validación y checkpoints "
            "del clasificador Jumbo (sin depender de data/)."
        )
    )
    parser.add_argument(
        "--size",
        default="pico",
        choices=sorted(JUMBO_CONFIGS),
        help="Tamaño Jumbo del modelo de prueba (por defecto 'pico').",
    )
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--samples",
        type=int,
        default=8,
        help="Muestras aleatorias totales (se parten en mini-batches).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo (por defecto autodetección cuda -> mps -> cpu).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/smoke_fase4",
        help="Directorio local de salida (nunca bajo /home).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_smoke_test(
        size=args.size,
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        samples=args.samples,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
