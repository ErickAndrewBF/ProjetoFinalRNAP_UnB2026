"""Entrenamiento del clasificador (Fase 4) con backbones alternativos (Fase 9).

Orquesta el ciclo completo descrito en ``cline_docs/plan_fase4.md`` (sección 4):
carga los ``DataLoader`` con el muestreo FG-CCDB de la Fase 1, construye el
modelo de la Fase 2, entrena con el :class:`src.trainer.Trainer` y escribe en
``--output-dir`` los *checkpoints*, el historial (``metrics.json``) y los
argumentos usados (``config.json``).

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
    └── config.json           # argumentos + device + versión

Uso
---
::

    # ayuda completa
    env/bin/python scripts/train_classifier.py --help

    # entrenamiento real corto (1 época)
    env/bin/python scripts/train_classifier.py --epochs 1 --size pico \\
        --batch-size 8 --num-workers 0 --output-dir outputs/train_classifier/smoke

    # reanudar desde un checkpoint
    env/bin/python scripts/train_classifier.py --epochs 10 \\
        --resume outputs/train_classifier/<run>/checkpoints/last.pt

    # backbone timm preentrenado en ImageNet (Fase 9)
    env/bin/python scripts/train_classifier.py --arch vit_tiny --pretrained \\
        --lr 1e-4 --sampler-mode class --output-dir outputs/vit_tiny

Con ``--resume``, ``--epochs`` cuenta épocas **nuevas** (se suman a las ya
completadas) y el coseno se reconstruye para cubrir el total del run.

Backbones alternativos (Fase 9)
-------------------------------
``--arch`` acepta ``jumbo`` (por defecto, :class:`src.models.Jumbo`) o cualquier
alias de :data:`src.models.VALID_ARCHS` (``vit_tiny``, ``vit_small``,
``vit_base``): estos se envuelven en :class:`src.models.TimmViTWrapper`, que
expone la misma API estructural (``.J == 1``, ``.embed_dim``, ``.grid_size``,
``forward_features``) y por tanto funciona con el mismo :class:`src.trainer.Trainer`.
Con ``--pretrained`` se cargan los pesos ImageNet-1k del Hub; ``--size`` y
``--pretrained-path`` sólo aplican a ``--arch jumbo``.



TensorBoard es **opcional**: con ``--tensorboard`` y el paquete ``tensorboard``
instalado se registran los escalares del plan 5.4; si falta, se avisa y se
continúa sin él. ``tqdm`` no se usa (no está en ``requirements.txt``): el
progreso intra-época lo registra :class:`src.trainer.Trainer` con ``logging``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

# ``python scripts/train_classifier.py`` añade ``scripts/`` a ``sys.path``: se
# inserta la raíz del repo para poder importar el paquete ``src``.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import __version__  # noqa: E402
from src.dataset import get_dataloaders  # noqa: E402
from src.models import (  # noqa: E402
    JUMBO_CONFIGS,
    NUM_CLASSES,
    VALID_ARCHS,
    build_model,
)
from src.trainer import (  # noqa: E402
    VALID_MONITOR_MODES,
    VALID_SCHEDULERS,
    TrainConfig,
    Trainer,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    monitor_key,
    resolve_device,
    set_seed,
)

LOGGER = logging.getLogger("train_classifier")

#: Marca de tiempo usada en el ``--output-dir`` por defecto.
DEFAULT_OUTPUT_TEMPLATE = "outputs/train_classifier/{stamp}"


# --------------------------------------------------------------------------- #
# 1. Argumentos (plan 4.1)
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el ``argparse`` agrupado del script (plan 4.1)."""
    parser = argparse.ArgumentParser(
        description=(
            "Entrena el clasificador Jumbo (af/cc) con el muestreo FG-CCDB y "
            "guarda checkpoints/metrics.json/config.json en --output-dir."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    data = parser.add_argument_group("datos")
    data.add_argument(
        "--data-root",
        default="data/processed",
        help="Directorio con los splits train/val/test.",
    )
    data.add_argument("--batch-size", type=int, default=32)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument(
        "--sampler-mode",
        default="fgccdb",
        choices=("none", "class", "group", "fgccdb", "fgccdb_session", "mst"),
        help=(
            "Estrategia de muestreo del split de entrenamiento ('fgccdb' / "
            "'fgccdb_session' = FG-CCDB por sesión; 'mst' = FG-CCDB sobre modos "
            "descubiertos, agnóstico al dominio)."
        ),
    )
    data.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pin_memory de los DataLoader (desactivar con --no-pin-memory).",
    )

    model = parser.add_argument_group("modelo")
    model.add_argument(
        "--arch",
        default="jumbo",
        choices=list(VALID_ARCHS),
        help=(
            "Arquitectura: 'jumbo' (ViT con Jumbo Tokens) o un backbone de timm "
            "('vit_tiny', 'vit_small', 'vit_base')."
        ),
    )
    model.add_argument(
        "--size",
        default="base",
        choices=sorted(JUMBO_CONFIGS),
        help="Tamaño Jumbo a entrenar (se ignora con backbones timm).",
    )
    model.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    model.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Backbones timm: carga los pesos ImageNet-1k del Hub "
            "(desactivar con --no-pretrained)."
        ),
    )
    model.add_argument(
        "--pretrained-path",
        default=None,
        help=(
            "Sólo --arch jumbo: checkpoint ImageNet opcional (se carga todo "
            "menos la cabeza)."
        ),
    )
    model.add_argument(
        "--device",
        default=None,
        help="Dispositivo (por defecto autodetección cuda -> mps -> cpu).",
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
    optimization.add_argument("--label-smoothing", type=float, default=0.0)
    optimization.add_argument("--grad-clip-norm", type=float, default=1.0)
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
        help="Métrica que decide el mejor modelo.",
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
        help="Checkpoint desde el que reanudar (modelo/optimizador/scheduler).",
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
# 2. Utilidades del script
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


def build_summary_writer(enabled: bool, log_dir: Path) -> Optional[Any]:
    """Crea el ``SummaryWriter`` sólo si ``enabled`` y ``tensorboard`` existe."""
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        LOGGER.warning(
            "--tensorboard ignorado: el paquete 'tensorboard' no está instalado "
            "(env/bin/pip install tensorboard)."
        )
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("TensorBoard activado: %s", log_dir)
    return SummaryWriter(log_dir=str(log_dir))


def resolve_output_dir(
    output_dir: Optional[str], stamp: Optional[str] = None
) -> Path:
    """Resuelve ``--output-dir`` (relativo a la raíz del repo) y avisa de /home."""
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
    sentido; ``load_checkpoint`` vuelve a leer el fichero para restaurar pesos y
    estados.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: '{source}'.")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    return int(payload.get("epoch", 0))


# --------------------------------------------------------------------------- #
# 3. Flujo principal (plan 4.2)
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entrena el clasificador y escribe los artefactos de la Fase 4."""
    args = build_arg_parser().parse_args(argv)

    output_dir = resolve_output_dir(args.output_dir)
    log_file = setup_logging(output_dir)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    LOGGER.info("src v%s | salida=%s | log=%s", __version__, output_dir, log_file)
    LOGGER.info("Argumentos: %s", vars(args))

    set_seed(args.seed)
    device = resolve_device(args.device)

    loaders = get_dataloaders(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler_mode=args.sampler_mode,
        pin_memory=args.pin_memory,
        seed=args.seed,
        verbose=True,
    )

    arch = str(args.arch).lower()
    if arch != "jumbo" and args.pretrained_path is not None:
        LOGGER.error(
            "--pretrained-path sólo se admite con --arch jumbo (checkpoints "
            "Jumbo); para backbones timm use --pretrained."
        )
        return 2
    if arch != "jumbo" and args.size != "base":
        LOGGER.warning(
            "--size %s ignorado: sólo aplica a --arch jumbo (se entrena '%s').",
            args.size,
            arch,
        )

    model = build_model(
        arch=arch,
        num_classes=args.num_classes,
        size=args.size,
        pretrained=args.pretrained,
        pretrained_path=args.pretrained_path,
        device=device,
    )
    LOGGER.info(
        "Modelo: arch=%s | clase=%s | J=%s | embed_dim=%s | grid_size=%s | %d "
        "parámetros entrenables",
        arch,
        type(model).__name__,
        getattr(model, "J", "?"),
        getattr(model, "embed_dim", "?"),
        getattr(model, "grid_size", "?"),
        sum(param.numel() for param in model.parameters() if param.requires_grad),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    # Con --resume, ``epochs`` son épocas *nuevas*: el coseno debe abarcar el
    # total del run (completadas + nuevas) para no saltar a ``min_lr`` al
    # reanudar.
    done_epochs = (
        completed_epochs_from_checkpoint(args.resume) if args.resume else 0
    )
    scheduler_epochs = done_epochs + args.epochs if args.resume else args.epochs
    if args.resume:
        LOGGER.info(
            "Scheduler: el coseno cubrirá %d épocas totales (%d completadas + "
            "%d nuevas).",
            scheduler_epochs,
            done_epochs,
            args.epochs,
        )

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
    )

    resumed_history: List[Dict[str, Any]] = []
    if args.resume:
        metadata = load_checkpoint(
            args.resume, model, optimizer, scheduler, device=device
        )
        resumed_history = list(metadata.get("history") or [])
        stored_monitor = metadata.get("monitor")
        if stored_monitor not in (None, config.monitor):
            LOGGER.warning(
                "El checkpoint se guardó con monitor=%s y ahora se usa %s: "
                "se reinicia best_metric.",
                stored_monitor,
                config.monitor,
            )
        elif metadata.get("best_metric") is not None:
            trainer.best_metric = float(metadata["best_metric"])
        trainer.start_epoch = int(metadata["epoch"]) + 1
        LOGGER.info(
            "Reanudando desde %s: época completada=%d -> se entrenan %d épocas "
            "(%d..%d).",
            metadata["path"],
            metadata["epoch"],
            config.epochs,
            trainer.start_epoch,
            trainer.start_epoch + config.epochs - 1,
        )

    history, best = trainer.fit(
        loaders["train"], loaders["val"], output_dir=output_dir
    )

    all_history = resumed_history + history
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(all_history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    config_payload: Dict[str, Any] = dict(vars(args))
    config_payload.update(
        {
            "device": str(device),
            "version": __version__,
            "train_config": config.to_dict(),
            "scheduler_total_epochs": scheduler_epochs,
            "best_metric": best,
            "monitor": config.monitor,
            "monitor_mode": config.monitor_mode,
            "best_checkpoint": str(output_dir / "checkpoints" / "best.pt"),
            "resumed_from": None if not args.resume else str(args.resume),
        }
    )
    config_path = output_dir / "config.json"
    config_path.write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info(
        "Artefactos escritos: %s (%d épocas) | %s",
        metrics_path,
        len(all_history),
        config_path,
    )

    key = monitor_key(config.monitor)
    best_record = best_epoch(all_history, key, config.monitor_mode)
    if best_record is not None:
        LOGGER.info(
            "Resumen: mejor época=%d | %s=%.4f (%s) | val_acc1=%.1f%% | "
            "checkpoints/best.pt",
            int(best_record.get("epoch", -1)),
            key,
            float(best_record[key]),
            config.monitor_mode,
            float(best_record.get("val_acc1", float("nan"))),
        )
    else:
        LOGGER.warning("El historial no contiene la métrica %s.", key)

    if writer is not None:
        writer.flush()
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
