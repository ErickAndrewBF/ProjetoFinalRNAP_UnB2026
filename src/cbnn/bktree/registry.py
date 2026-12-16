from __future__ import annotations

from typing import Dict, Tuple

from .abstract_bktree import BKTreeWrapper

_SERIAL_PREFIX = "src.cbnn.extensions.bk_tree.bktree_"
_PARALLEL_PREFIX = "src.cbnn.extensions.bk_tree_parallel.parallel_bktree_"

#: Los 16 compresores con extensión C++ de BK-Tree (serial y paralelo).
BKTREE_COMPRESSORS: Tuple[str, ...] = (
    "brotli",
    "fse",
    "fsst",
    "gzip",
    "huff0",
    "lz4",
    "lzav",
    "lzf",
    "lzma",
    "onlinerlbwt",
    "quicklz",
    "shoco",
    "smaz",
    "snappy",
    "zlib",
    "zstd",
)

BKTREE_REGISTRY: Dict[str, Dict[str, str]] = {
    name: {
        "serial": f"{_SERIAL_PREFIX}{name}",
        "parallel": f"{_PARALLEL_PREFIX}{name}",
    }
    for name in BKTREE_COMPRESSORS
}

AVAILABLE_BKTREES: Tuple[str, ...] = BKTREE_COMPRESSORS


def create_bktree(
    name: str,
    distance_metric: str = "ncd",
    top_k: int = 1,
    num_threads: int = 1,
) -> BKTreeWrapper:
    """Instancia un BK-Tree C++ (serial si ``num_threads <= 1``, paralelo si ``> 1``)."""
    key = str(name).strip().lower()
    if key not in BKTREE_REGISTRY:
        raise ValueError(
            f"BK-Tree desconocido: {name!r}. Opciones: {list(AVAILABLE_BKTREES)}"
        )

    use_parallel = int(num_threads) > 1
    mode = "parallel" if use_parallel else "serial"
    module_path = BKTREE_REGISTRY[key][mode]

    return BKTreeWrapper(
        module_path=module_path,
        distance_metric=distance_metric,
        top_k=top_k,
        num_threads=num_threads,
        parallel=use_parallel,
    )