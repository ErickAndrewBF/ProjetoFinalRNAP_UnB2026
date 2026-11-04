"""Paquete ``src`` del proyecto Tephritidae (Proyecto Final RNAP - UnB 2026).

Fase 1: implementada en :mod:`src.dataset` (carga con ``ImageFolder``, aumento de
datos, extracción de frecuencias de clase/grupo y ``WeightedRandomSampler`` con la
lógica FG-CCDB). Ver ``cline_docs/plan_fase1.md``.

Fase 2: implementada en :mod:`src.models` (Vision Transformer ``base/16`` con
*Jumbo Tokens* y cabeza de 2 clases ``af``/``cc``). Ver ``cline_docs/plan_fase2.md``.

Fase 3: implementada en :mod:`src.comparator` (red comparadora ``S`` CrossViT:
backbone Jumbo compartido y congelado + cross-attention bidireccional + cabeza
``same``/``different``). Ver ``cline_docs/plan_fase3.md``.

Fase 4: implementada en :mod:`src.trainer` (pérdida, AdamW con dos grupos,
warmup + coseno, ``Trainer`` con métricas por clase ``af``/``cc`` y
checkpoints ``best.pt``/``last.pt``). Ver ``cline_docs/plan_fase4.md``.

Los nombres de :mod:`src.dataset`, :mod:`src.models`, :mod:`src.comparator` y
:mod:`src.trainer` se re-exportan de forma perezosa (PEP 562) para que importar
``src`` no arrastre ``torch`` (útil para utilidades ligeras) y para que
``python -m src.dataset`` / ``python -m src.models`` /
``python -m src.comparator`` / ``python -m src.trainer`` no re-importen el módulo.
"""

from importlib import import_module
from typing import Any, Dict, List, Tuple

__version__ = "0.4.0"

#: Nombres públicos re-exportados desde :mod:`src.dataset`.
_DATASET_API = (
    "IMAGE_SIZE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "SPLITS",
    "TephritidaeDataset",
    "build_sampler",
    "build_transforms",
    "class_weights",
    "fgccdb_group_matrix",
    "fgccdb_group_weight_matrix",
    "fgccdb_weights",
    "get_dataloaders",
    "get_sample_weights",
    "group_weight_report",
    "group_weights",
    "parse_session",
)

#: Nombres públicos re-exportados desde :mod:`src.models`.
_MODEL_API: Tuple[str, ...] = (
    "Attention",
    "Block",
    "CLASS_NAMES",
    "JUMBO_CONFIGS",
    "Jumbo",
    "JumboBlock",
    "LayerScale",
    "NUM_CLASSES",
    "VisionTransformer",
    "build_jumbo",
    "get_jumbo_config",
    "load_pretrained_weights",
    "resample_abs_pos_embed",
)

#: Nombres públicos re-exportados desde :mod:`src.comparator`.
_COMPARATOR_API: Tuple[str, ...] = (
    "CrossAttention",
    "CrossAttentionBlock",
    "CrossViTComparator",
    "PAIR_CLASSES",
    "PreNorm",
    "build_comparator",
)

#: Nombres públicos re-exportados desde :mod:`src.trainer`.
_TRAINER_API: Tuple[str, ...] = (
    "AverageMeter",
    "LinearWarmupCosineAnnealingLR",
    "TrainConfig",
    "Trainer",
    "build_optimizer",
    "build_scheduler",
    "compute_metrics",
    "infer_monitor_mode",
    "load_checkpoint",
    "monitor_key",
    "resolve_device",
    "save_checkpoint",
    "set_seed",
)

#: Mapa ``módulo -> nombres`` usado por :func:`__getattr__`.
_LAZY_API: Dict[str, Tuple[str, ...]] = {
    "dataset": _DATASET_API,
    "models": _MODEL_API,
    "comparator": _COMPARATOR_API,
    "trainer": _TRAINER_API,
}

__all__ = [
    *_DATASET_API,
    *_MODEL_API,
    *_COMPARATOR_API,
    *_TRAINER_API,
    "__version__",
]


def __getattr__(name: str) -> Any:
    """Resuelve ``src.<nombre>`` importando el módulo correspondiente bajo demanda."""
    for module_name, api in _LAZY_API.items():
        if name in api:
            return getattr(import_module(f".{module_name}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(__all__)

