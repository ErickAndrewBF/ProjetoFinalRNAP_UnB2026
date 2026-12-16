from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import __version__
from src.dataset import VALID_MODES, get_dataloaders
from src.models import JUMBO_CONFIGS, NUM_CLASSES, VALID_ARCHS, build_model
from src.trainer import (
    VALID_MONITOR_MODES,
    VALID_MONITORS,
    VALID_SCHEDULERS,
    TrainConfig,
    Trainer,
    best_epoch,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    monitor_key,
    resolve_device,
    resolve_output_dir,
    set_seed,
    setup_logging,
)

LOGGER = logging.getLogger("train_classifier")
DEFAULT_OUTPUT_TEMPLATE = "outputs/train_classifier/{stamp}"


def build_summary_writer(enabled: bool, log_dir: Path) -> Optional[Any]:
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter

        log_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(log_dir))
    except ImportError:
        LOGGER.warning("--tensorboard ignorado: 'tensorboard' no está instalado.")
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entrena el clasificador C (Jumbo, ViT o CNN) con o sin split de validación.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    data = parser.add_argument_group("datos")
    data.add_argument("--data-root", default="data/processed", help="Raíz con train/ [val/] test/.")
    data.add_argument("--batch-size", type=int, default=32)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument("--sampler-mode", default="fgccdb", choices=list(VALID_MODES) + ["fgccdb_session"])
    data.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    data.add_argument(
        "--use-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Usar split 'val' (--no-use-val entrena sin validación).",
    )
    data.add_argument(
        "--val-fallback-to-test",
        action="store_true",
        help="Si falta 'val/', usa 'test/' como validación (estándar en CUB-200).",
    )

    model = parser.add_argument_group("modelo")
    model.add_argument("--arch", default="jumbo", choices=list(VALID_ARCHS))
    model.add_argument("--size", default="base", choices=sorted(JUMBO_CONFIGS))
    model.add_argument(
        "--num-classes", type=int, default=None, help="Clases de salida (None = autodetectar del dataset)."
    )
    model.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=False)
    model.add_argument("--pretrained-path", default=None)
    model.add_argument("--device", default=None)

    opt = parser.add_argument_group("optimización")
    opt.add_argument("--epochs", type=int, default=30)
    opt.add_argument("--lr", type=float, default=3e-4)
    opt.add_argument("--weight-decay", type=float, default=0.05)
    opt.add_argument("--warmup-epochs", type=int, default=5)
    opt.add_argument("--min-lr", type=float, default=0.0)
    opt.add_argument("--label-smoothing", type=float, default=0.0)
    opt.add_argument("--grad-clip-norm", type=float, default=1.0)
    opt.add_argument("--scheduler", default="cosine", choices=list(VALID_SCHEDULERS))
    opt.add_argument("--amp", action="store_true")

    ckpt = parser.add_argument_group("checkpointing")
    ckpt.add_argument("--monitor", default="val_loss", choices=list(VALID_MONITORS))
    ckpt.add_argument("--monitor-mode", default=None, choices=list(VALID_MONITOR_MODES))
    ckpt.add_argument("--save-freq", type=int, default=0)
    ckpt.add_argument("--save-last", action="store_true", help="Guarda también last.pt además de best.pt.")
    ckpt.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Épocas sin mejora en 'val' para detener (0 = no detener, solo mide racha).",
    )
    ckpt.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Mejora mínima requerida en la métrica monitoreada.",
    )
    ckpt.add_argument("--resume", default=None)

    out = parser.add_argument_group("salida")
    out.add_argument("--output-dir", default=None)
    out.add_argument("--tensorboard", action="store_true")
    out.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_dir = resolve_output_dir(args.output_dir, REPO_ROOT, DEFAULT_OUTPUT_TEMPLATE)
    log_file = setup_logging(output_dir, "train.log")
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = resolve_device(args.device)

    loaders = get_dataloaders(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler_mode=args.sampler_mode,
        pin_memory=args.pin_memory,
        use_val=args.use_val,
        val_fallback_to_test=args.val_fallback_to_test,
        seed=args.seed,
        verbose=True,
    )
    train_ds = loaders["train"].dataset
    inferred_classes = int(train_ds.n_classes)
    num_classes = int(args.num_classes) if args.num_classes is not None else inferred_classes
    if num_classes != inferred_classes:
        LOGGER.warning(
            "--num-classes=%d difiere de las carpetas del dataset (%d); se usará %d.",
            num_classes,
            inferred_classes,
            inferred_classes,
        )
        num_classes = inferred_classes

    arch = str(args.arch).lower()
    model = build_model(
        arch=arch,
        num_classes=num_classes,
        size=args.size,
        pretrained=args.pretrained,
        pretrained_path=args.pretrained_path if arch == "jumbo" else None,
        device=device,
    )
    LOGGER.info(
        "Modelo C: arch=%s | size=%s | clases=%d | J=%s | embed_dim=%s | grid=%s",
        arch,
        args.size,
        num_classes,
        getattr(model, "J", 1),
        getattr(model, "embed_dim", "?"),
        getattr(model, "grid_size", "?"),
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    resumed_history: List[Dict[str, Any]] = []
    done_epochs = 0
    if args.resume:
        meta = load_checkpoint(args.resume, model, optimizer, None, device=device)
        done_epochs = int(meta.get("epoch", 0))
        resumed_history = list(meta.get("history") or [])

    scheduler_epochs = done_epochs + int(args.epochs)
    scheduler = build_scheduler(
        optimizer,
        total_epochs=scheduler_epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
        name=args.scheduler,
    )

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler_mode=args.sampler_mode,
        pin_memory=args.pin_memory,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
        label_smoothing=args.label_smoothing,
        grad_clip_norm=args.grad_clip_norm,
        scheduler=args.scheduler,
        monitor=args.monitor,
        monitor_mode=args.monitor_mode or "auto",
        save_freq=args.save_freq,
        save_last=args.save_last,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        seed=args.seed,
        device=str(device),
        tensorboard=args.tensorboard,
        amp=args.amp,
    )

    writer = build_summary_writer(args.tensorboard, output_dir / "tb")
    trainer = Trainer(
        model,
        device,
        criterion,
        optimizer,
        scheduler,
        config=config,
        writer=writer,
        class_names=train_ds.classes,
    )
    if args.resume:
        trainer.start_epoch = done_epochs + 1

    history, best = trainer.fit(loaders["train"], loaders["val"], output_dir=output_dir)
    all_history = resumed_history + history
    training_summary = getattr(trainer, "training_summary", {})

    (output_dir / "metrics.json").write_text(
        json.dumps(all_history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    config_payload = {
        **vars(args),
        "num_classes": num_classes,
        "class_names": list(train_ds.classes),
        "device": str(device),
        "version": __version__,
        "train_config": config.to_dict(),
        "scheduler_total_epochs": scheduler_epochs,
        "best_metric": best,
        "monitor": config.monitor,
        "monitor_mode": config.monitor_mode,
        "training_summary": training_summary,
        "best_checkpoint": str(output_dir / "checkpoints" / "best.pt"),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    key = monitor_key(config.monitor)
    best_rec = best_epoch(all_history, key, config.monitor_mode)
    if best_rec:
        LOGGER.info(
            "Resumen C: mejor época=%d | %s=%.4f | max_sin_mejora=%d",
            int(best_rec["epoch"]),
            key,
            float(best_rec[key]),
            int(training_summary.get("max_no_improve_epochs", 0)),
        )
    if writer:
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())