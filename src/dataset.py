from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGE_SIZE: int = 224

SPLITS: Tuple[str, str, str] = ("train", "val", "test")
SESSION_PATTERN = re.compile(r"_s(\d+)_")
WEIGHT_EPS: float = 1e-5

LOGGER = logging.getLogger(__name__)


def build_transforms(train: bool, image_size: int = IMAGE_SIZE) -> transforms.Compose:
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    resizeOp = [transforms.Resize((image_size, image_size))]
    if train:
        return transforms.Compose(
            resizeOp
            + [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02
                ),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(resizeOp + [transforms.ToTensor(), normalize])


def parse_session(path: str, default: int = 1) -> int:
    match = SESSION_PATTERN.search(Path(path).name)
    return int(default) if match is None else int(match.group(1))


class TephritidaeDataset(ImageFolder):
    """Dataset universal basado en ImageFolder con soporte para metadatos de sesión (FG-CCDB)."""

    def __init__(self, root: str, transform=None, target_transform=None, **kwargs):
        super().__init__(
            root=root, transform=transform, target_transform=target_transform, **kwargs
        )
        self._build_metadata()

    def _build_metadata(self) -> None:
        file_names = [Path(sample_path).name for sample_path, _ in self.samples]
        self.class_array = np.asarray(self.targets, dtype=np.int64)
        self.session_array = np.asarray(
            [parse_session(fn) for fn in file_names], dtype=np.int64
        )

        self.sessions = np.unique(self.session_array).astype(np.int64)
        self.session_to_idx = {
            int(s): idx for idx, s in enumerate(self.sessions)
        }
        self.session_idx_array = np.fromiter(
            (self.session_to_idx[int(s)] for s in self.session_array),
            dtype=np.int64,
            count=self.session_array.size,
        )

        self.n_classes = len(self.classes)
        self.n_sessions = int(self.sessions.size)
        self.n_groups = self.n_sessions * self.n_classes
        self.group_array = self.session_idx_array * self.n_classes + self.class_array

        self.class_counts = np.bincount(self.class_array, minlength=self.n_classes)
        self.group_counts = np.bincount(self.group_array, minlength=self.n_groups)
        self.group_matrix = self.group_counts.reshape(
            self.n_sessions, self.n_classes
        ).astype(np.int64)

    @property
    def n_samples(self) -> int:
        return len(self.targets)

    @property
    def group_names(self) -> List[str]:
        return [
            f"{class_name}_s{int(session)}"
            for session in self.sessions
            for class_name in self.classes
        ]

    def get_group_name(self, index: int) -> str:
        return self.group_names[int(self.group_array[index])]

    def describe(self) -> str:
        split_name = Path(self.root).name
        if self.n_classes <= 10:
            class_part = ", ".join(
                f"{n}={int(c)}" for n, c in zip(self.classes, self.class_counts)
            )
        else:
            class_part = (
                f"{self.n_classes} clases (min={int(self.class_counts.min())}, "
                f"max={int(self.class_counts.max())})"
            )
        return (
            f"{split_name}: N={self.n_samples} | clases: {class_part} | "
            f"sesiones: {self.sessions.tolist()}"
        )


def _inverse_frequency(counts: np.ndarray, total: int, label: str) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    return np.where(counts > 0, total / np.maximum(counts, 1.0), 0.0)


def class_weights(ds: TephritidaeDataset) -> np.ndarray:
    return _inverse_frequency(ds.class_counts, ds.n_samples, "clase")[ds.class_array]


def group_weights(ds: TephritidaeDataset) -> np.ndarray:
    return _inverse_frequency(ds.group_counts, ds.n_samples, "grupo")[ds.group_array]


def fgccdb_group_matrix(ds: TephritidaeDataset) -> np.ndarray:
    return ds.group_matrix.astype(np.float64)


def _fgccdb_weight_matrix(group: np.ndarray, max_ratio: float = 15.0) -> np.ndarray:
    """Implementa exactamente las Ecuaciones (2), (3) y (4) de FG-CCDB (Zhao & Zhang, ICLR 2026):
    - J = M / N
    - P_{:,j} = J_{:,j} / sum_i(J_{i,j})   (distribución condicional por clase, Ec. 2)
    - q_i = sum_j(J_{i,j})                 (distribución marginal del sesgo, Ec. 2)
    - W_{i,j} = q_i / P_{i,j}              (peso del modo, Ec. 3)
    - w_{i,j} = W_{i,j} / M_{i,j}          (peso por muestra, Ec. 4)
    Con amortiguación de ratio máximo (max_ratio) para evitar inanición de la clase mayoritaria en Scratch.
    """
    M = np.asarray(group, dtype=np.float64)
    active = M > 0
    total = float(M.sum())
    if total <= 0:
        return np.ones_like(M, dtype=np.float64)

    # Ec. (2): Matriz conjunta J, condicional por columna P y marginal por fila q
    J = M / total
    col_sums = J.sum(axis=0, keepdims=True)
    P = np.where(active, J / np.maximum(col_sums, WEIGHT_EPS), 0.0)
    q = J.sum(axis=1, keepdims=True)

    # Ec. (3) y (4): W_{i,j} = q_i / P_{i,j}  ;  w_{i,j} = W_{i,j} / M_{i,j}
    W_mode = np.where(active, q / np.maximum(P, WEIGHT_EPS), 0.0)
    w_sample = np.where(active, W_mode / np.maximum(M, 1.0), 0.0)

    # Normalizar para que el peso mínimo activo sea 1.0 y acotar ratios extremos en entrenamiento Scratch
    valid_w = w_sample[active]
    if valid_w.size > 0:
        min_w = float(valid_w.min())
        if min_w > 0:
            w_sample = np.where(active, w_sample / min_w, 0.0)
        if max_ratio is not None and float(max_ratio) > 1.0:
            w_sample = np.where(active, np.minimum(w_sample, float(max_ratio)), 0.0)
    return w_sample

def fgccdb_group_weight_matrix(ds: TephritidaeDataset) -> np.ndarray:
    return _fgccdb_weight_matrix(fgccdb_group_matrix(ds))


def fgccdb_weights(ds: TephritidaeDataset) -> np.ndarray:
    weight = fgccdb_group_weight_matrix(ds)
    return weight[ds.session_idx_array, ds.class_array]


def _mst_mode_codes(
    ds: TephritidaeDataset, mode_assignment: Optional[np.ndarray] = None
) -> np.ndarray:
    if mode_assignment is None:
        # Si no se pasa una asignación externa, usa las sesiones reales del dataset
        # (si hay >=2 sesiones) en lugar de colapsar a una matriz diagonal por clase.
        if int(ds.n_sessions) >= 2:
            return ds.session_idx_array.astype(np.int64, copy=True)
        return ds.class_array.astype(np.int64, copy=True)
    codes = np.asarray(mode_assignment, dtype=np.int64).reshape(-1)
    if codes.size != ds.n_samples or np.any(codes < 0):
        raise ValueError("mode_assignment inválido.")
    return codes


def mst_group_matrix(
    ds: TephritidaeDataset, mode_assignment: Optional[np.ndarray] = None
) -> np.ndarray:
    codes = _mst_mode_codes(ds, mode_assignment)
    n_modes = int(codes.max()) + 1 if codes.size else int(ds.n_classes)
    matrix = np.zeros((n_modes, int(ds.n_classes)), dtype=np.int64)
    np.add.at(matrix, (codes, ds.class_array), 1)
    return matrix


def mst_weights(
    ds: TephritidaeDataset, mode_assignment: Optional[np.ndarray] = None
) -> np.ndarray:
    codes = _mst_mode_codes(ds, mode_assignment)
    weight = _fgccdb_weight_matrix(mst_group_matrix(ds, codes))
    return weight[codes, ds.class_array]


_MODE_ALIASES: Dict[str, str] = {
    "none": "none", "null": "none", "off": "none",
    "class": "class", "classes": "class", "cbalance": "class",
    "group": "group", "groups": "group", "gbalance": "group",
    "fgccdb": "fgccdb", "fg-ccdb": "fgccdb", "fgccdb_session": "fgccdb", "session": "fgccdb",
    "mst": "mst", "fgccdb_mst": "mst",
}
VALID_MODES: Tuple[str, ...] = ("none", "class", "group", "fgccdb", "mst")


def _canonical_mode(mode: str) -> str:
    key = str(mode).strip().lower()
    if key not in _MODE_ALIASES:
        raise ValueError(f"Modo desconocido: {mode!r}. Válidos: {list(VALID_MODES)}")
    return _MODE_ALIASES[key]


def get_sample_weights(
    ds: TephritidaeDataset,
    mode: str = "fgccdb",
    mode_assignment: Optional[np.ndarray] = None,
) -> np.ndarray:
    canonical = _canonical_mode(mode)
    if canonical == "none":
        return np.ones(ds.n_samples, dtype=np.float64)
    if canonical == "class":
        return class_weights(ds)
    if canonical == "group":
        return group_weights(ds)
    if canonical == "mst":
        return mst_weights(ds, mode_assignment=mode_assignment)
    return fgccdb_weights(ds)


def group_weight_report(
    ds: TephritidaeDataset,
    mode: str = "fgccdb",
    mode_assignment: Optional[np.ndarray] = None,
) -> List[Tuple[str, int, float]]:
    sample_w = get_sample_weights(ds, mode, mode_assignment=mode_assignment)
    return [
        (
            name,
            int(count),
            float(sample_w[ds.group_array == g].mean())
            if np.any(ds.group_array == g)
            else 0.0,
        )
        for g, (name, count) in enumerate(zip(ds.group_names, ds.group_counts))
    ]


def build_sampler(
    ds: TephritidaeDataset,
    mode: str = "fgccdb",
    num_samples: Optional[int] = None,
    replacement: bool = True,
    mode_assignment: Optional[np.ndarray] = None,
) -> Optional[WeightedRandomSampler]:
    canonical = _canonical_mode(mode)
    if canonical == "none":
        return None
    weights = get_sample_weights(ds, canonical, mode_assignment=mode_assignment)
    n_draws = ds.n_samples if num_samples is None else int(num_samples)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=n_draws,
        replacement=replacement,
    )


def get_dataloaders(
    root: Union[str, Path] = "data/processed",
    batch_size: int = 32,
    num_workers: int = 4,
    sampler_mode: str = "fgccdb",
    pin_memory: bool = True,
    drop_last: bool = False,
    splits: Optional[Sequence[str]] = None,
    use_val: bool = True,
    val_fallback_to_test: bool = False,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Optional[DataLoader]]:
    """Construye DataLoaders soportando datasets con o sin carpeta 'val'."""
    canonical = _canonical_mode(sampler_mode)
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"No existe el directorio raíz de datos: '{root_path}'.")

    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(int(seed))

    requested_splits = list(splits) if splits is not None else ["train", "val", "test"]
    if not use_val and "val" in requested_splits:
        requested_splits.remove("val")

    loaders: Dict[str, Optional[DataLoader]] = {"train": None, "val": None, "test": None}
    for split in requested_splits:
        split_dir = root_path / split
        if not split_dir.is_dir():
            if split == "val":
                if val_fallback_to_test and (root_path / "test").is_dir():
                    LOGGER.warning(
                        "No existe '%s/val'; usando 'test' como split de validación.",
                        root_path,
                    )
                    split_dir = root_path / "test"
                else:
                    LOGGER.info(
                        "Split 'val' no encontrado en '%s': entrenando sin validación.",
                        root_path,
                    )
                    loaders["val"] = None
                    continue
            else:
                raise FileNotFoundError(f"No existe el split obligatorio '{split_dir}'.")

        is_train = split == "train"
        dataset = TephritidaeDataset(
            root=str(split_dir), transform=build_transforms(train=is_train)
        )
        sampler = build_sampler(dataset, canonical) if is_train else None
        loaders[split] = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=bool(is_train and sampler is None),
            sampler=sampler,
            num_workers=int(num_workers),
            pin_memory=bool(pin_memory),
            drop_last=bool(drop_last and is_train),
            generator=generator,
        )
        if verbose:
            LOGGER.info(dataset.describe())

    return loaders