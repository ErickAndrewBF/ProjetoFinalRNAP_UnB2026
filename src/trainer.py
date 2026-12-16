from __future__ import annotations

import contextlib
import json
import logging
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, StepLR

from .models import CLASS_NAMES, NUM_CLASSES

DEFAULT_BETAS: Tuple[float, float] = (0.9, 0.999)
DEFAULT_EPS: float = 1e-8
DEFAULT_LOG_EVERY: int = 20
VALID_SCHEDULERS: Tuple[str, str, str] = ("cosine", "step", "none")
VALID_MONITORS: Tuple[str, ...] = ("val_loss", "val_acc", "train_loss", "train_acc")
VALID_MONITOR_MODES: Tuple[str, str, str] = ("min", "max", "auto")
STEP_SCHEDULER_STEP: int = 10
STEP_SCHEDULER_GAMMA: float = 0.1

_MONITOR_ALIASES: Dict[str, str] = {
    "val_loss": "val_loss",
    "val_acc": "val_acc1",
    "val_acc1": "val_acc1",
    "train_loss": "train_loss",
    "train_acc": "train_acc1",
    "train_acc1": "train_acc1",
}

LOGGER = logging.getLogger(__name__)
DeviceLike = Union[str, torch.device]
PathLike = Union[str, Path]


def setup_logging(output_dir: Path, filename: str = "train.log") -> Path:
    """Configuración centralizada de logging para todos los scripts."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / filename
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.INFO)
    for handler in (
        logging.StreamHandler(stream=sys.stdout),
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        root.addHandler(handler)
    return log_file


def resolve_output_dir(
    output_dir: Optional[str], repo_root: Path, default_template: str
) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if output_dir is None:
        path = repo_root / default_template.format(stamp=stamp)
    else:
        path = Path(output_dir).expanduser()
        if not path.is_absolute():
            path = repo_root / path
    return path.resolve()


def resolve_device(device: Optional[DeviceLike] = None) -> torch.device:
    if device is not None and str(device).lower() != "auto":
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            resolved = torch.device("cpu")
        return resolved
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss: Optional[Union[float, torch.Tensor]] = None,
    prefix: str = "",
) -> Dict[str, float]:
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
    def __init__(self, name: str = "") -> None:
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = self.avg = self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.val = float(value)
        self.sum += float(value) * int(n)
        self.count += int(n)
        self.avg = self.sum / self.count if self.count else 0.0


def infer_monitor_mode(monitor: str) -> str:
    return "max" if "acc" in str(monitor).lower() else "min"


def monitor_key(monitor: str) -> str:
    canonical = str(monitor).lower()
    if canonical not in _MONITOR_ALIASES:
        raise ValueError(f"Monitor desconocido: {monitor!r}.")
    return _MONITOR_ALIASES[canonical]


def best_epoch(
    history: Sequence[Dict[str, Any]], key: str, mode: str
) -> Optional[Dict[str, Any]]:
    candidates = [r for r in history if key in r and r[key] is not None]
    if not candidates:
        return None
    chooser = min if mode == "min" else max
    return chooser(candidates, key=lambda r: r[key])


@dataclass
class TrainConfig:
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
    save_last: bool = False
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    seed: int = 0
    device: Optional[str] = None
    tensorboard: bool = False
    amp: bool = False

    def __post_init__(self) -> None:
        self.epochs = int(self.epochs)
        self.batch_size = int(self.batch_size)
        self.num_workers = int(self.num_workers)
        self.warmup_epochs = int(self.warmup_epochs)
        self.save_freq = int(self.save_freq)
        self.save_last = bool(self.save_last)
        self.early_stopping_patience = max(0, int(self.early_stopping_patience))
        self.early_stopping_min_delta = max(0.0, float(self.early_stopping_min_delta))
        self.seed = int(self.seed)
        self.lr = float(self.lr)
        self.weight_decay = float(self.weight_decay)
        self.min_lr = float(self.min_lr)
        self.label_smoothing = float(self.label_smoothing)
        self.grad_clip_norm = float(self.grad_clip_norm)
        self.betas = (float(self.betas[0]), float(self.betas[1]))
        self.scheduler = str(self.scheduler).lower()
        self.monitor = str(self.monitor).lower()
        mode = str(self.monitor_mode or "auto").lower()
        self.monitor_mode = infer_monitor_mode(self.monitor) if mode == "auto" else mode

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["betas"] = [float(b) for b in self.betas]
        return data


def build_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    betas: Tuple[float, float] = DEFAULT_BETAS,
) -> AdamW:
    no_decay = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or name in no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return AdamW(groups, lr=float(lr), betas=betas, eps=DEFAULT_EPS)


class LinearWarmupCosineAnnealingLR(LRScheduler):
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
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> List[float]:
        epoch = int(self.last_epoch)
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            scale = float(epoch + 1) / float(self.warmup_epochs)
            return [base_lr * scale for base_lr in self.base_lrs]
        span = self.total_epochs - self.warmup_epochs
        progress = min(max((epoch - self.warmup_epochs) / span if span > 0 else 1.0, 0.0), 1.0)
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 0,
    min_lr: float = 0.0,
    name: str = "cosine",
) -> LRScheduler:
    canonical = str(name or "cosine").lower()
    if canonical == "cosine":
        return LinearWarmupCosineAnnealingLR(
            optimizer, total_epochs=total_epochs, warmup_epochs=warmup_epochs, min_lr=min_lr
        )
    if canonical == "step":
        return StepLR(optimizer, step_size=STEP_SCHEDULER_STEP, gamma=STEP_SCHEDULER_GAMMA)
    return LambdaLR(optimizer, lr_lambda=lambda _: 1.0)


class Trainer:
    """Trainer universal: soporta clasificación simple, pares (red S) y ejecución con o sin validación."""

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
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.device = device if isinstance(device, torch.device) else resolve_device(device)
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
        if class_names is not None:
            self.class_names = tuple(class_names)
        elif self.num_classes == len(CLASS_NAMES):
            self.class_names = tuple(CLASS_NAMES)
        else:
            self.class_names = ()

        self.amp_enabled: bool = bool(self.config.amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=True) if self.amp_enabled else None

    @property
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _autocast(self) -> Any:
        if self.amp_enabled:
            return torch.autocast(device_type=self.device.type, dtype=torch.float16)
        return contextlib.nullcontext()

    def _forward_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images, targets = (
            batch[0].to(self.device, non_blocking=True),
            batch[1].to(self.device, non_blocking=True),
        )
        logits = self.model(images)
        loss = self.criterion(logits, targets)
        return logits, targets, loss

    def train_one_epoch(self, loader: Any, epoch: int) -> Dict[str, float]:
        self.model.train()
        backbone = getattr(self.model, "backbone", None)
        if backbone is not None and getattr(self.model, "freeze_backbone", False):
            backbone.eval()

        loss_meter, acc_meter = AverageMeter("train_loss"), AverageMeter("train_acc1")
        correct = total = 0.0
        grad_clip = float(self.config.grad_clip_norm)
        num_batches = len(loader)

        for step, batch in enumerate(loader, start=1):
            with self._autocast():
                logits, targets, loss = self._forward_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()

            bm = compute_metrics(logits.detach(), targets, loss.detach())
            bs = int(bm["total"])
            loss_meter.update(bm["loss"], bs)
            acc_meter.update(bm["acc1"], bs)
            correct += bm["correct"]
            total += bm["total"]

            if self.log_every > 0 and (step % self.log_every == 0 or step == num_batches):
                LOGGER.info(
                    "[TRAIN] epoch=%d | step=%d/%d | loss=%.4f | acc1=%.1f%% | lr=%.2e",
                    epoch, step, num_batches, loss_meter.avg, acc_meter.avg, self.current_lr,
                )

        return {"loss": loss_meter.avg, "acc1": acc_meter.avg, "correct": correct, "total": total}

    def validate(self, loader: Any) -> Dict[str, float]:
        self.model.eval()
        loss_meter = AverageMeter("val_loss")
        correct = total = 0.0
        class_correct = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        class_total = torch.zeros_like(class_correct)

        with torch.no_grad():
            for batch in loader:
                with self._autocast():
                    logits, targets, loss = self._forward_batch(batch)
                bm = compute_metrics(logits, targets, loss)
                loss_meter.update(bm["loss"], int(bm["total"]))
                correct += bm["correct"]
                total += bm["total"]
                preds = logits.argmax(dim=-1)
                class_total += torch.bincount(targets, minlength=self.num_classes)
                class_correct += torch.bincount(
                    targets[preds == targets], minlength=self.num_classes
                )

        metrics: Dict[str, float] = {
            "loss": loss_meter.avg,
            "acc1": 100.0 * correct / total if total else 0.0,
            "correct": correct,
            "total": total,
        }
        if self.class_names and len(self.class_names) <= 10:
            per_class = class_correct.double() / class_total.clamp(min=1).double() * 100.0
            for idx, name in enumerate(self.class_names):
                metrics[f"acc_{name}"] = float(per_class[idx])
        return metrics

    def fit(
        self,
        train_loader: Any,
        val_loader: Optional[Any] = None,
        output_dir: Optional[PathLike] = None,
    ) -> Tuple[List[Dict[str, float]], float]:
        output_path = Path(output_dir) if output_dir is not None else None
        checkpoints_dir = (output_path / "checkpoints") if output_path else None
        if checkpoints_dir:
            checkpoints_dir.mkdir(parents=True, exist_ok=True)

        # Si no hay val_loader, redirigimos automáticamente el monitor a train_loss / train_acc
        if val_loader is None and self.config.monitor.startswith("val_"):
            fallback = self.config.monitor.replace("val_", "train_")
            LOGGER.info(
                "Sin split de validación: el monitor cambia automáticamente de %s a %s.",
                self.config.monitor, fallback,
            )
            self.config.monitor = fallback
            self.config.monitor_mode = infer_monitor_mode(fallback)

        history: List[Dict[str, Any]] = []
        last_epoch = self.start_epoch + self.config.epochs - 1
        monitor = monitor_key(self.config.monitor)

        no_improve_epochs = 0
        max_no_improve_epochs = 0
        stopped_early = False
        stopped_epoch: Optional[int] = None
        can_early_stop = (
            self.config.early_stopping_patience > 0 and val_loader is not None
        )
        if self.config.early_stopping_patience > 0 and val_loader is None:
            LOGGER.warning(
                "early_stopping_patience=%d ignorado porque no hay split 'val'.",
                self.config.early_stopping_patience,
            )

        for epoch in range(self.start_epoch, last_epoch + 1):
            started = time.perf_counter()
            lr = self.current_lr
            train_metrics = self.train_one_epoch(train_loader, epoch)
            val_metrics = self.validate(val_loader) if val_loader is not None else None
            if self.scheduler is not None:
                self.scheduler.step()
            elapsed = time.perf_counter() - started

            record: Dict[str, Any] = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": float(train_metrics["loss"]),
                "train_acc1": float(train_metrics["acc1"]),
                "time_sec": round(elapsed, 3),
            }
            if val_metrics is not None:
                for k, v in val_metrics.items():
                    if k in ("loss", "acc1") or k.startswith("acc_"):
                        record[f"val_{k}"] = float(v)

            metric = float(record[monitor])
            is_best = self._is_better(metric)
            if is_best:
                self.best_metric = metric
                no_improve_epochs = 0
            elif math.isfinite(metric):
                no_improve_epochs += 1
                if no_improve_epochs > max_no_improve_epochs:
                    max_no_improve_epochs = no_improve_epochs

            record["is_best"] = is_best
            record["no_improve_epochs"] = no_improve_epochs
            history.append(record)

            self._log_epoch(record, epoch, last_epoch, is_best)
            if checkpoints_dir is not None:
                if is_best:
                    self._save_checkpoint(checkpoints_dir / "best.pt", epoch, metric, history)
                if self.config.save_last:
                    self._save_checkpoint(checkpoints_dir / "last.pt", epoch, metric, history)

            if can_early_stop and no_improve_epochs >= self.config.early_stopping_patience:
                stopped_early = True
                stopped_epoch = epoch
                LOGGER.info(
                    "Early stopping activado en época %d (sin mejora en %s durante %d épocas).",
                    epoch, self.config.monitor, no_improve_epochs,
                )
                break

        self.training_summary = {
            "max_no_improve_epochs": max_no_improve_epochs,
            "final_no_improve_epochs": no_improve_epochs,
            "stopped_early": stopped_early,
            "stopped_epoch": stopped_epoch,
            "epochs_ran": len(history),
        }
        best = float(self.best_metric) if self.best_metric is not None else float("nan")
        return history, best

    def _is_better(self, metric: float) -> bool:
        if not math.isfinite(metric):
            return False
        if self.best_metric is None:
            return True
        delta = float(self.config.early_stopping_min_delta)
        if self.config.monitor_mode == "max":
            return metric > (self.best_metric + delta)
        return metric < (self.best_metric - delta)

    def _log_epoch(
        self, record: Dict[str, float], epoch: int, last_epoch: int, is_best: bool
    ) -> None:
        msg = (
            f"Epoch {epoch}/{last_epoch} | lr={record['lr']:.2e} | "
            f"train loss={record['train_loss']:.4f} acc1={record['train_acc1']:.1f}%"
        )
        if "val_loss" in record:
            msg += f" | val loss={record['val_loss']:.4f} acc1={record['val_acc1']:.1f}%"
        msg += f" | {record['time_sec']:.1f}s"
        if is_best:
            msg += f" | BEST {self.config.monitor}={record[monitor_key(self.config.monitor)]:.4f}"
        LOGGER.info(msg)

    def _save_checkpoint(
        self,
        path: PathLike,
        epoch: int,
        metric: Optional[float] = None,
        history: Optional[List[Dict[str, float]]] = None,
    ) -> None:
        save_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=epoch,
            best_metric=self.best_metric,
            monitor=self.config.monitor,
            config=self.config.to_dict(),
            history=history or [],
        )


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
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = config.to_dict() if isinstance(config, TrainConfig) else dict(config or {})
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_metric": None if best_metric is None else float(best_metric),
        "monitor": str(monitor),
        "config": cfg_dict,
        "history": [dict(r) for r in (history or [])],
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
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: '{source}'.")
    map_loc = "cpu" if device is None else torch.device(device)
    ckpt = torch.load(source, map_location=map_loc, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    if optimizer is not None and ckpt.get("optimizer_state_dict"):
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return {
        "path": str(source),
        "epoch": int(ckpt.get("epoch", 0)),
        "best_metric": ckpt.get("best_metric"),
        "monitor": ckpt.get("monitor", "val_loss"),
        "config": ckpt.get("config", {}),
        "history": ckpt.get("history", []),
    }