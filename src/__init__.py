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

Fase 9: generalización a otros datasets en :mod:`src.dataset` (parseo tolerante
de sesiones y muestreo ``"mst"``/``"fgccdb_mst"``) y :class:`src.models.TimmViTWrapper`
(backbones de :mod:`timm` con la API estructural de ``Jumbo``, ``J = 1``) más la
factoría :func:`src.models.build_model`. Ver ``cline_docs/plan_fase9.md``.

Fase 10: integración de los 17 compresores en :mod:`src.cbnn`
(registro :data:`src.cbnn.COMPRESSOR_REGISTRY`, :func:`src.cbnn.create_compressor`
y :func:`src.cbnn.compute_compression_distances` con ``ncd``/``cdm``/``clm``) y
motor de discretización :class:`src.categorizer.DeepEmbeddingCategorizer`
(``sax``/``uniform``/``ternary``) que convierte *embeddings* continuos en las
cadenas que consumen esos compresores. Ver ``cline_docs/plan_fase10.md``.

Fase 11: motor de compresión informacional
:class:`src.compression_scorer.CompressionScorer` (distancias ``ncd``/``cdm``/
``clm`` vectorizadas, caché de pre-cómputo de ``C(y)``, afinidades en ``[0, 1]``
y registro JSON) junto con los ayudantes
:func:`src.compression_scorer.distances_from_lengths` y
:func:`src.compression_scorer.to_affinity`. Ver ``cline_docs/plan_fase11.md``.

Fase 13: limpieza y calibración de la afinidad en :mod:`src.compression_scorer`
(el smoke-test pasa a llamarse :func:`src.compression_scorer.smoke_test_scorer`
para no colisionar con los ``run_smoke_test`` de los demás módulos y
:meth:`src.compression_scorer.CompressionScorer.calibrate_tau` estima ``tau`` a
partir de la dispersión real de distancias) más la consolidación de resultados
en ``scripts/evaluate_experiments.py`` y ``scripts/plot_comparison.py``. Ver
``cline_docs/plan_fase13.md``.

Fase 14: calibración dinámica conectada a la CLI. ``scripts/run_reranking.py``
acepta ``--calibrate-tau {none,random,knn}`` con ``--calibrate-percentile`` /
``--calibrate-target``; el modo ``knn`` usa
:meth:`src.compression_scorer.CompressionScorer.calibrate_tau_from_pairs`
sobre los pares ``(consulta, vecino de su clase)`` del índice por clase (el
régimen local del PCNN) y el mapeo queda documentado en ``compression.json``.
Los scripts de evaluación pasan a usar ``pandas`` y la suite vive en
``tests/``. Ver ``cline_docs/plan_fase14.md``.

Los nombres de :mod:`src.dataset`, :mod:`src.models`, :mod:`src.comparator`,
:mod:`src.trainer`, :mod:`src.categorizer`, :mod:`src.cbnn` y
:mod:`src.compression_scorer` se re-exportan de forma perezosa (PEP 562) para que
importar ``src`` no arrastre ``torch`` (útil para utilidades ligeras) ni las
extensiones Cython de los compresores, y para que ``python -m src.dataset`` /
``python -m src.models`` / ``python -m src.comparator`` /
``python -m src.trainer`` / ``python -m src.categorizer`` /
``python -m src.cbnn`` / ``python -m src.compression_scorer`` no re-importen el
módulo.
"""

from importlib import import_module
from typing import Any, Dict, List, Tuple

__version__ = "0.8.0"

#: Nombres públicos re-exportados desde :mod:`src.dataset`.
_DATASET_API = (
    "IMAGE_SIZE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "SPLITS",
    "TephritidaeDataset",
    "VALID_MODES",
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
    "mst_group_matrix",
    "mst_weights",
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
    "TIMM_ARCH_ALIASES",
    "TimmViTWrapper",
    "VALID_ARCHS",
    "VisionTransformer",
    "build_jumbo",
    "build_model",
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

#: Nombres públicos re-exportados desde :mod:`src.categorizer` (Fase 10).
_CATEGORIZER_API: Tuple[str, ...] = (
    "CategorizerType",
    "DeepEmbeddingCategorizer",
    "FeatureLike",
    "MAX_SYMBOLS",
    "VALID_METHODS",
    "run_smoke_test",
)

#: Nombres públicos re-exportados desde :mod:`src.cbnn` (Fase 10):
#: registro de los 17 compresores, factores y métricas informacionales.
_CBNN_API: Tuple[str, ...] = (
    "AVAILABLE_COMPRESSORS",
    "AVAILABLE_METRICS",
    "COMPRESSOR_REGISTRY",
    "EXPECTED_COMPRESSORS",
    "VALID_AGGREGATIONS",
    "BaseCompressor",
    "BrotliCompressor",
    "Bz2Compressor",
    "Distance",
    "FSECompressor",
    "FsstCompressor",
    "GzipCompressor",
    "Huff0Compressor",
    "Lz4Compressor",
    "LzavCompressor",
    "LzfCompressor",
    "LzmaCompressor",
    "OnlineRLBWTCompressor",
    "QuicklzCompressor",
    "ShocoCompressor",
    "SmazCompressor",
    "SnappyCompressor",
    "ZlibCompressor",
    "ZstdCompressor",
    "aggregate_strings",
    "compute_compression_distances",
    "concatenate_with_space",
    "create_compressor",
    "AVAILABLE_BKTREES",
    "AVAILABLE_SEQUENTIALS",
    "BKTREE_REGISTRY",
    "BKTreeWrapper",
    "SEQUENTIAL_REGISTRY",
    "VALID_BKTREE_METRICS",
    "create_bktree",
)

#: Nombres públicos re-exportados desde :mod:`src.compression_scorer`
#: (Fases 11 y 13): motor de distancias informacionales con caché, sus ayudantes
#: numéricos y su smoke-test. ``run_smoke_test`` no se incluye aquí porque ya lo
#: exponen :mod:`src.categorizer` y :mod:`src.cbnn` (se resuelve al primero del
#: mapa); el de este módulo se llama :func:`smoke_test_scorer` desde la Fase 13.
_SCORER_API: Tuple[str, ...] = (
    "CompressedLike",
    "CompressionScorer",
    "CompressorLike",
    "DEFAULT_AFFINITY_TAU",
    "MAX_DISTANCE",
    "VALID_AFFINITY_MAPPINGS",
    "distances_from_lengths",
    "smoke_test_scorer",
    "to_affinity",
)


#: Mapa ``módulo -> nombres`` usado por :func:`__getattr__`.
_LAZY_API: Dict[str, Tuple[str, ...]] = {
    "dataset": _DATASET_API,
    "models": _MODEL_API,
    "comparator": _COMPARATOR_API,
    "trainer": _TRAINER_API,
    "categorizer": _CATEGORIZER_API,
    "cbnn": _CBNN_API,
    "compression_scorer": _SCORER_API,
}

__all__ = [
    *_DATASET_API,
    *_MODEL_API,
    *_COMPARATOR_API,
    *_TRAINER_API,
    *_CATEGORIZER_API,
    *_CBNN_API,
    *_SCORER_API,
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

