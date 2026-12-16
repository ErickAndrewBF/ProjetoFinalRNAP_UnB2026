from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import __version__
from src.categorizer import MAX_SYMBOLS, VALID_METHODS, DeepEmbeddingCategorizer
from src.cbnn import AVAILABLE_COMPRESSORS, AVAILABLE_METRICS
from src.comparator import build_comparator
from src.compression_scorer import (
    DEFAULT_AFFINITY_TAU,
    VALID_AFFINITY_MAPPINGS,
    CompressionScorer,
)
from src.dataset import TephritidaeDataset, build_transforms
from src.models import CLASS_NAMES, JUMBO_CONFIGS, NUM_CLASSES, VALID_ARCHS, build_model
from src.trainer import (
    load_checkpoint,
    resolve_device,
    resolve_output_dir,
    set_seed,
    setup_logging,
)

LOGGER = logging.getLogger("run_reranking")

DEFAULT_OUTPUT_TEMPLATE = "outputs/rerank/{stamp}"
VALID_METRICS: Tuple[str, str] = ("cosine", "l2")
INFO_METRICS: Tuple[str, ...] = tuple(AVAILABLE_METRICS)
VALID_CLI_METRICS: Tuple[str, ...] = VALID_METRICS + INFO_METRICS
VALID_SIMILARITY_ENGINES: Tuple[str, str] = ("comparator_s", "compression")
VALID_KNN_BACKENDS: Tuple[str, str, str] = ("auto", "exact", "faiss")
VALID_RERANK_MODES: Tuple[str, str, str, str] = ("none", "sknn", "poe", "pcnn")
DEFAULT_K_VALUES: Tuple[int, ...] = (1, 3, 5, 10)
NEUTRAL_AFFINITY: float = 0.5
DEFAULT_PCNN_K: int = 2
DEFAULT_PCNN_N: int = 1
DEFAULT_SCORE_BLOCK_SIZE: int = 512
EMBEDDING_KEYS: Tuple[str, str, str, str] = ("E_train", "y_train", "E_test", "y_test")
VALID_CALIBRATION_MODES: Tuple[str, str, str] = ("none", "random", "knn")
DEFAULT_CALIBRATE_PERCENTILE: float = 95.0
DEFAULT_CALIBRATE_TARGET: float = 0.05
DEFAULT_CALIBRATE_SAMPLES: int = 30


def _parse_int_list(text: Union[str, Sequence[int]]) -> List[int]:
    tokens = (
        [str(i) for i in text]
        if isinstance(text, (list, tuple))
        else str(text).replace(";", ",").split(",")
    )
    values: List[int] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        try:
            val = int(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"'{token}' no es un entero.") from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(f"K debe ser positivo ({val}).")
        values.append(val)
    if not values:
        raise argparse.ArgumentTypeError("La lista de K no puede estar vacía.")
    return sorted(set(values))


def _fmt_pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{float(value):.2f}%"


def _round_optional(value: Optional[float], ndigits: int = 4) -> Optional[float]:
    return None if value is None else round(float(value), int(ndigits))


def resolve_cli_metrics(
    metric: Optional[str] = None, knn_metric: Optional[str] = None
) -> Tuple[str, Optional[str]]:
    req = None if metric is None else str(metric).strip().lower()
    if req is not None and req not in VALID_CLI_METRICS:
        raise ValueError(f"Métrica desconocida: {metric!r}; use {list(VALID_CLI_METRICS)}.")
    forced = None if knn_metric is None else str(knn_metric).strip().lower()
    if forced is not None and forced not in VALID_METRICS:
        raise ValueError(f"--knn-metric desconocida: {knn_metric!r}; use {list(VALID_METRICS)}.")
    info_metric = req if req in INFO_METRICS else None
    emb_metric = None if req in INFO_METRICS else req
    return forced or emb_metric or "cosine", info_metric


def resolve_rerank_mode(rerank: Optional[str], similarity_engine: str = "comparator_s") -> str:
    engine = str(similarity_engine).strip().lower()
    if engine not in VALID_SIMILARITY_ENGINES:
        raise ValueError(f"Motor desconocido: {similarity_engine!r}.")
    if rerank is None:
        return "pcnn" if engine == "compression" else "poe"
    mode = str(rerank).strip().lower()
    if mode not in VALID_RERANK_MODES:
        raise ValueError(f"Modo de re-ranking desconocido: {rerank!r}.")
    return mode


def classification_metrics(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    class_names: Sequence[str] = (),
) -> Dict[str, Optional[float]]:
    pred = torch.as_tensor(predictions).reshape(-1).long()
    target = torch.as_tensor(targets).reshape(-1).long()
    total = int(target.numel())
    correct_mask = pred == target
    correct = int(correct_mask.sum().item())

    metrics: Dict[str, Optional[float]] = {
        "acc1": 100.0 * correct / total if total else None,
        "correct": correct,
        "total": total,
    }
    if class_names and len(class_names) <= 10:
        for index, name in enumerate(class_names):
            in_class = target == index
            support = int(in_class.sum().item())
            hits = int((correct_mask & in_class).sum().item())
            metrics[f"acc_{name}"] = 100.0 * hits / support if support else None
            metrics[f"support_{name}"] = support
    return metrics


def _accuracy_by_class(
    metrics: Dict[str, Optional[float]], class_names: Sequence[str] = ()
) -> Dict[str, Optional[float]]:
    if not class_names or len(class_names) > 10:
        return {}
    return {f"acc_{name}": metrics.get(f"acc_{name}") for name in class_names}


def build_split_inference_datasets(
    data_root: Union[str, Path],
    eval_split: str = "test",
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[TephritidaeDataset, TephritidaeDataset, DataLoader, DataLoader]:
    root = Path(data_root).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    split_name = str(eval_split).strip().lower()
    if split_name not in ("val", "test"):
        raise ValueError(f"eval_split inválido: {eval_split!r}. Use 'val' o 'test'.")

    train_root, eval_root = root / "train", root / split_name
    for split_root in (train_root, eval_root):
        if not split_root.is_dir():
            raise FileNotFoundError(f"No existe el split '{split_root}'.")

    transform = build_transforms(train=False)
    train_ds = TephritidaeDataset(str(train_root), transform=transform)
    eval_ds = TephritidaeDataset(str(eval_root), transform=transform)
    if tuple(train_ds.classes) != tuple(eval_ds.classes):
        raise ValueError(f"Las clases de train y {split_name} no coinciden.")

    common = dict(
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
    )
    LOGGER.info("Datos (%s): %s | %s", split_name, train_ds.describe(), eval_ds.describe())
    return train_ds, eval_ds, DataLoader(train_ds, **common), DataLoader(eval_ds, **common)


def embedding_dim(model: torch.nn.Module) -> int:
    if type(model).__name__ == "TimmCNNWrapper":
        return int(model.embed_dim)
    return int((int(getattr(model, "J", 1)) + 1) * int(model.embed_dim))


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: Optional[Union[str, torch.device]] = None,
    collect_logits: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    model.eval()
    device = torch.device(next(model.parameters()).device if device is None else device)
    J = int(getattr(model, "J", 1))
    is_cnn = type(model).__name__ == "TimmCNNWrapper"

    embeddings, labels, logits_list = [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        z = model.forward_features(images)
        if is_cnn:
            features = z[:, J:].mean(dim=1)
        else:
            features = torch.cat([z[:, :J].flatten(1), z[:, J:].mean(dim=1)], dim=1)
        embeddings.append(F.normalize(features, p=2, dim=1).float().cpu())
        labels.append(targets.reshape(-1).long().cpu())
        if collect_logits:
            logits_list.append(model.forward_head(z).float().cpu())

    E = torch.cat(embeddings, dim=0)
    y = torch.cat(labels, dim=0)
    if not collect_logits:
        return E, y
    return E, y, torch.cat(logits_list, dim=0)


@torch.no_grad()
def classifier_logits(
    model: torch.nn.Module, loader: DataLoader, device: Optional[Union[str, torch.device]] = None
) -> torch.Tensor:
    model.eval()
    device = torch.device(next(model.parameters()).device if device is None else device)
    return torch.cat(
        [model(imgs.to(device, non_blocking=True)).float().cpu() for imgs, _ in loader],
        dim=0,
    )


def save_embeddings_cache(
    path: Union[str, Path],
    E_train: torch.Tensor,
    y_train: torch.Tensor,
    E_eval: torch.Tensor,
    y_eval: torch.Tensor,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        E_train=E_train.detach().cpu().numpy(),
        y_train=y_train.detach().cpu().numpy(),
        E_test=E_eval.detach().cpu().numpy(),
        y_test=y_eval.detach().cpu().numpy(),
    )
    LOGGER.info(
        "Embeddings guardados: %s | E_train=%s | E_eval=%s",
        target,
        tuple(E_train.shape),
        tuple(E_eval.shape),
    )
    return target


def load_embeddings_cache(
    path: Union[str, Path],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el cache de embeddings: '{source}'.")
    data = np.load(source)
    E_train = torch.from_numpy(np.ascontiguousarray(data["E_train"], dtype=np.float32))
    y_train = torch.from_numpy(np.ascontiguousarray(data["y_train"])).long().reshape(-1)
    E_eval = torch.from_numpy(np.ascontiguousarray(data["E_test"], dtype=np.float32))
    y_eval = torch.from_numpy(np.ascontiguousarray(data["y_test"])).long().reshape(-1)
    return E_train, y_train, E_eval, y_eval


def pairwise_scores(E_test: torch.Tensor, E_train: torch.Tensor, metric: str = "cosine") -> torch.Tensor:
    E_test, E_train = E_test.float(), E_train.float()
    if metric == "cosine":
        return E_test @ E_train.t()
    d2 = (
        E_test.pow(2).sum(dim=1, keepdim=True)
        - 2.0 * (E_test @ E_train.t())
        + E_train.pow(2).sum(dim=1).unsqueeze(0)
    )
    return -d2.clamp_min(0.0)


def blockwise_scores(
    E_test: torch.Tensor,
    E_train: torch.Tensor,
    metric: str = "cosine",
    block_size: int = DEFAULT_SCORE_BLOCK_SIZE,
) -> torch.Tensor:
    block_size, n_test = int(block_size), int(E_test.size(0))
    if block_size <= 0 or n_test <= block_size:
        return pairwise_scores(E_test, E_train, metric=metric)
    return torch.cat(
        [
            pairwise_scores(E_test[s : s + block_size], E_train, metric=metric)
            for s in range(0, n_test, block_size)
        ],
        dim=0,
    )


def rank_neighbors(scores: torch.Tensor, n: int) -> torch.Tensor:
    n = max(1, min(int(n), int(scores.size(1))))
    return torch.argsort(scores, dim=1, descending=True, stable=True)[:, :n].long()


def knn_predict(neighbors: torch.Tensor, y_train: torch.Tensor, k: int, num_classes: int) -> torch.Tensor:
    k = max(1, min(int(k), int(neighbors.size(1))))
    selected = neighbors[:, :k]
    votes = torch.zeros(neighbors.size(0), int(num_classes), dtype=torch.float32)
    votes.scatter_add_(1, y_train[selected].long(), torch.ones_like(selected, dtype=torch.float32))
    return votes.argmax(dim=1)


def compute_knn_accuracy(
    neighbors: torch.Tensor,
    y_train: torch.Tensor,
    y_test: torch.Tensor,
    k_values: Sequence[int],
    num_classes: int,
    class_names: Sequence[str] = (),
) -> Tuple[Dict[str, Optional[float]], Dict[str, Dict[str, Optional[float]]]]:
    overall: Dict[str, Optional[float]] = {}
    per_class: Dict[str, Dict[str, Optional[float]]] = {}
    for k in k_values:
        predictions = knn_predict(neighbors, y_train, k, num_classes=num_classes)
        report = classification_metrics(predictions, y_test, class_names=class_names)
        key = f"K{int(k)}"
        overall[key] = report["acc1"]
        per_class[key] = _accuracy_by_class(report, class_names=class_names)
        LOGGER.info("k-NN %s: acc1=%s", key, _fmt_pct(report["acc1"]))
    return overall, per_class


class ClassKnnIndex:
    backend = "exact"

    def __init__(self, E_train: torch.Tensor, y_train: torch.Tensor, metric: str = "cosine") -> None:
        train = torch.as_tensor(E_train).detach().float().cpu()
        labels = torch.as_tensor(y_train).detach().reshape(-1).long().cpu()
        self.metric = str(metric)
        self.embedding_dim = int(train.size(1))
        self.classes = tuple(sorted({int(v) for v in labels.tolist()}))
        self._global_ids: Dict[int, torch.Tensor] = {}
        self._matrices: Dict[int, torch.Tensor] = {}
        for c in self.classes:
            mask = labels == c
            mat = train[mask]
            if self.metric == "cosine":
                mat = F.normalize(mat, p=2, dim=1)
            self._matrices[c] = mat
            self._global_ids[c] = torch.nonzero(mask, as_tuple=False).reshape(-1).long()

    def class_counts(self) -> Dict[int, int]:
        return {int(c): int(m.size(0)) for c, m in self._matrices.items()}

    @property
    def min_class_size(self) -> int:
        counts = self.class_counts()
        return min(counts.values()) if counts else 0

    def search(self, queries: torch.Tensor, class_id: int, n: int = DEFAULT_PCNN_N) -> Tuple[torch.Tensor, torch.Tensor]:
        queries = torch.as_tensor(queries).detach().float().cpu()
        if queries.dim() == 1:
            queries = queries.unsqueeze(0)
        mat = self._matrices[int(class_id)]
        if self.metric == "cosine":
            scores = F.normalize(queries, p=2, dim=1) @ mat.t()
        else:
            d2 = (
                queries.pow(2).sum(dim=1, keepdim=True)
                - 2.0 * (queries @ mat.t())
                + mat.pow(2).sum(dim=1).unsqueeze(0)
            )
            scores = -d2.clamp_min(0.0)
        n_eff = max(1, min(int(n), int(scores.size(1))))
        vals, pos = torch.topk(scores, n_eff, dim=1, largest=True, sorted=True)
        return self._global_ids[int(class_id)][pos.long()], vals.float()


class FaissClassKnnIndex(ClassKnnIndex):
    backend = "faiss"

    def __init__(self, E_train: torch.Tensor, y_train: torch.Tensor, metric: str = "cosine") -> None:
        super().__init__(E_train, y_train, metric=metric)
        import faiss

        idx_cls = faiss.IndexFlatIP if self.metric == "cosine" else faiss.IndexFlatL2
        self._indexes: Dict[int, Any] = {}
        for c, mat in self._matrices.items():
            idx = idx_cls(self.embedding_dim)
            idx.add(np.ascontiguousarray(mat.numpy(), dtype=np.float32))
            self._indexes[c] = idx

    def search(self, queries: torch.Tensor, class_id: int, n: int = DEFAULT_PCNN_N) -> Tuple[torch.Tensor, torch.Tensor]:
        queries = torch.as_tensor(queries).detach().float().cpu()
        if queries.dim() == 1:
            queries = queries.unsqueeze(0)
        c = int(class_id)
        payload = np.ascontiguousarray(queries.numpy(), dtype=np.float32)
        if self.metric == "cosine":
            norms = np.linalg.norm(payload, axis=1, keepdims=True)
            payload = payload / np.clip(norms, 1e-12, None)
        n_eff = max(1, min(int(n), int(self._indexes[c].ntotal)))
        dists, pos = self._indexes[c].search(payload, n_eff)
        vals = torch.from_numpy(np.asarray(dists, dtype=np.float32))
        ids = torch.from_numpy(np.asarray(pos, dtype=np.int64))
        if self.metric == "l2":
            vals = -vals
        return self._global_ids[c][ids], vals


def build_class_index(
    backend: str = "auto",
    E_train: Optional[torch.Tensor] = None,
    y_train: Optional[torch.Tensor] = None,
    metric: str = "cosine",
) -> ClassKnnIndex:
    key = str(backend).strip().lower()
    if key == "exact":
        return ClassKnnIndex(E_train, y_train, metric=metric)
    try:
        return FaissClassKnnIndex(E_train, y_train, metric=metric)
    except ImportError:
        return ClassKnnIndex(E_train, y_train, metric=metric)


@torch.no_grad()
def pairwise_affinity(
    comparator: torch.nn.Module, x1: torch.Tensor, x2: torch.Tensor, symmetric: bool = False
) -> torch.Tensor:
    aff = comparator.affinity(x1, x2)
    if symmetric:
        aff = 0.5 * (aff + comparator.affinity(x2, x1))
    return aff.float().cpu()


@torch.no_grad()
def pcnn_affinities_comparator(
    comparator: torch.nn.Module,
    eval_dataset: TephritidaeDataset,
    train_dataset: TephritidaeDataset,
    neighbors: torch.Tensor,
    device: torch.device,
    pair_batch_size: int = 64,
    symmetric: bool = False,
) -> torch.Tensor:
    comparator.eval()
    neighbors = torch.as_tensor(neighbors).detach().long().cpu()
    n_eval, k_classes, n_neighbors = int(neighbors.size(0)), int(neighbors.size(1)), int(neighbors.size(2))
    pair_batch_size = max(1, int(pair_batch_size))
    affinities = torch.zeros(n_eval, k_classes, n_neighbors, dtype=torch.float32)
    flat = neighbors.reshape(n_eval, -1)

    for i in range(n_eval):
        query, _ = eval_dataset[i]
        query = query.unsqueeze(0).to(device)
        row_ids = [int(j) for j in flat[i].tolist()]
        row_scores = []
        for s in range(0, len(row_ids), pair_batch_size):
            chunk = row_ids[s : s + pair_batch_size]
            x2 = torch.stack([train_dataset[j][0] for j in chunk]).to(device)
            x1 = query.expand(len(chunk), *query.shape[1:])
            row_scores.append(pairwise_affinity(comparator, x1, x2, symmetric))
        affinities[i] = torch.cat(row_scores, dim=0).reshape(k_classes, n_neighbors)
    return affinities


def compression_affinities(
    scorer: CompressionScorer, E_eval: torch.Tensor, E_train: torch.Tensor, neighbors: torch.Tensor
) -> torch.Tensor:
    neighbors = torch.as_tensor(neighbors).detach().long().cpu()
    shape = tuple(int(v) for v in neighbors.shape)
    flat = neighbors.reshape(shape[0], -1)

    train_strings = scorer.encode(E_train)
    query_strings = scorer.encode(E_eval)

    unique_train_ids = torch.unique(flat).tolist()
    for uid in unique_train_ids:
        scorer._safe_length(train_strings[int(uid)])

    matrix = torch.zeros(flat.shape, dtype=torch.float32)
    for i in range(flat.size(0)):
        row_ids = [int(j) for j in flat[i].tolist()]
        cands = [train_strings[j] for j in row_ids]
        affs = scorer.compute_affinities(query_strings[i], cands)
        matrix[i] = torch.from_numpy(np.asarray(affs, dtype=np.float32))
    return matrix.reshape(shape)


def pcnn_candidate_classes(probabilities: torch.Tensor, k: int = DEFAULT_PCNN_K) -> Tuple[torch.Tensor, torch.Tensor]:
    probabilities = torch.as_tensor(probabilities).detach().float().cpu()
    k = max(1, min(int(k), int(probabilities.size(1))))
    top = torch.topk(probabilities, k, dim=1, largest=True, sorted=True)
    return top.indices.long(), top.values.float()


def pcnn_neighbors(
    index: ClassKnnIndex, E_eval: torch.Tensor, class_ids: torch.Tensor, n: int = DEFAULT_PCNN_N
) -> Tuple[torch.Tensor, torch.Tensor]:
    E_eval = torch.as_tensor(E_eval).detach().float().cpu()
    class_ids = torch.as_tensor(class_ids).detach().long().cpu()
    n_eval, k_classes = int(class_ids.size(0)), int(class_ids.size(1))
    n_eff = max(1, min(int(n), int(index.min_class_size)))
    neighbors = torch.zeros(n_eval, k_classes, n_eff, dtype=torch.int64)
    scores = torch.zeros(n_eval, k_classes, n_eff, dtype=torch.float32)
    for slot in range(k_classes):
        col = class_ids[:, slot]
        for c in torch.unique(col).tolist():
            rows = torch.nonzero(col == int(c), as_tuple=False).reshape(-1)
            ids, vals = index.search(E_eval[rows], int(c), n_eff)
            neighbors[rows, slot, : ids.size(1)] = ids
            scores[rows, slot, : vals.size(1)] = vals
    return neighbors, scores


def rerank_pcnn(
    class_ids: torch.Tensor,
    class_probabilities: torch.Tensor,
    affinities: torch.Tensor,
    num_classes: int,
    n_neighbors: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    class_ids = torch.as_tensor(class_ids).detach().long().cpu()
    class_probabilities = torch.as_tensor(class_probabilities).detach().float().cpu()
    affinities = torch.as_tensor(affinities).detach().float().cpu()
    used = affinities.size(2) if n_neighbors is None else max(1, min(int(n_neighbors), int(affinities.size(2))))
    aggregated = affinities[:, :, :used].mean(dim=2)
    weighted = class_probabilities * aggregated

    scores = torch.zeros(int(class_ids.size(0)), int(num_classes), dtype=torch.float32)
    scores.scatter_(1, class_ids, weighted)
    predictions = scores.argmax(dim=1)
    total = scores.sum(dim=1)
    winning = scores.gather(1, predictions.unsqueeze(1)).squeeze(1)
    confidence = torch.where(total > 0, winning / total.clamp(min=1e-12), torch.zeros_like(winning))
    return predictions, confidence, scores


def calibrate_compression_tau(
    args: argparse.Namespace,
    scorer: CompressionScorer,
    E_train: torch.Tensor,
    y_train: torch.Tensor,
    knn_metric: str = "cosine",
) -> Optional[Dict[str, Any]]:
    mode = str(getattr(args, "calibrate_tau", "none") or "none").strip().lower()
    if mode == "none":
        return None
    percentile = float(getattr(args, "calibrate_percentile", DEFAULT_CALIBRATE_PERCENTILE))
    target = float(getattr(args, "calibrate_target", DEFAULT_CALIBRATE_TARGET))
    max_samples = int(getattr(args, "calibrate_samples", DEFAULT_CALIBRATE_SAMPLES))
    seed = int(getattr(args, "seed", 0))
    strings = scorer.encode(E_train)

    if mode == "random":
        scorer.calibrate_tau(strings, percentile=percentile, max_samples=max_samples, target_affinity=target, seed=seed)
    else:
        n_nb = int(args.pcnn_n if args.calibrate_neighbors is None else args.calibrate_neighbors)
        index = build_class_index(str(args.knn_backend), E_train, y_train, metric=knn_metric)
        labels = y_train.reshape(-1).long().cpu()
        take = max(1, min(max_samples, int(labels.numel())))
        sampled = np.sort(np.random.default_rng(seed).choice(int(labels.numel()), size=take, replace=False))
        wanted = max(1, min(n_nb + 1, index.min_class_size))
        found: List[Tuple[int, int]] = []
        for c in sorted({int(labels[int(p)]) for p in sampled}):
            members = sampled[labels[sampled].numpy() == int(c)]
            ids, _ = index.search(E_train[torch.as_tensor(members, dtype=torch.long)], int(c), wanted)
            for row, q_id in enumerate(members.tolist()):
                nbs = [int(v) for v in ids[row].tolist() if int(v) != int(q_id)][: max(1, n_nb)]
                found.extend((int(q_id), nb) for nb in nbs)
        pairs = sorted(dict.fromkeys(found))
        scorer.calibrate_tau_from_pairs(
            [(strings[l], strings[r]) for l, r in pairs], percentile=percentile, target_affinity=target, source="knn"
        )
    rec = dict(scorer.tau_calibration or {})
    rec["mode"] = mode
    return rec


def load_classifier_model(
    classifier_ckpt: Union[str, Path], arch: str, size: str, device: torch.device, num_classes: int = NUM_CLASSES
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    model = build_model(arch=arch, num_classes=int(num_classes), size=size, pretrained=False, device=device)
    metadata = load_checkpoint(classifier_ckpt, model, device=device)
    model.to(device).eval()
    return model, metadata


def build_comparator_model(
    args: argparse.Namespace, device: torch.device
) -> Tuple[torch.nn.Module, Optional[Dict[str, Any]]]:
    comparator = build_comparator(
        arch=args.arch,
        size=args.size,
        hidden=args.comparator_hidden,
        cross_attn_depth=args.cross_attn_depth,
        cross_attn_heads=args.cross_attn_heads,
        cross_attn_dim_head=args.cross_attn_dim_head,
        head_dropout=args.head_dropout,
        freeze_backbone=True,
        device=device,
    )
    comparator.eval()
    if args.smoke:
        return comparator, None
    metadata = load_checkpoint(args.comparator_ckpt, comparator, device=device)
    return comparator, metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extrae embeddings, busca k-NN y re-rankea con PCNN (red S o compresión NCD/CDM/CLM).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    models = parser.add_argument_group("modelos")
    models.add_argument("--classifier-ckpt", required=True)
    models.add_argument("--comparator-ckpt", default=None)

    arch = parser.add_argument_group("arquitectura")
    arch.add_argument("--arch", default="jumbo", choices=list(VALID_ARCHS))
    arch.add_argument("--size", default="base", choices=sorted(JUMBO_CONFIGS))
    arch.add_argument("--num-classes", type=int, default=None, help="Clases del dataset (None = autodetectar).")
    arch.add_argument("--comparator-hidden", type=int, default=1024)
    arch.add_argument("--cross-attn-depth", type=int, default=2)
    arch.add_argument("--cross-attn-heads", type=int, default=8)
    arch.add_argument("--cross-attn-dim-head", type=int, default=64)
    arch.add_argument("--head-dropout", type=float, default=0.1)

    data = parser.add_argument_group("datos")
    data.add_argument("--data-root", default="data/processed")
    data.add_argument(
        "--eval-split",
        default="test",
        choices=("val", "test"),
        help="Split a evaluar ('val' para calibrar/seleccionar sin tocar test; 'test' para evaluación final).",
    )
    data.add_argument(
        "--selection-source",
        default="none",
        choices=("none", "val"),
        help="Marca en los metadatos si la configuración/tau se seleccionó previamente en 'val'.",
    )
    data.add_argument("--batch-size", type=int, default=32)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)

    knn = parser.add_argument_group("k-NN")
    knn.add_argument("--metric", default=None, choices=list(VALID_CLI_METRICS))
    knn.add_argument("--knn-metric", default=None, choices=list(VALID_METRICS))
    knn.add_argument("--knn-backend", default="auto", choices=list(VALID_KNN_BACKENDS))
    knn.add_argument("--score-block-size", type=int, default=DEFAULT_SCORE_BLOCK_SIZE)
    knn.add_argument("--k-values", type=_parse_int_list, default=list(DEFAULT_K_VALUES))
    knn.add_argument("--n-candidates", type=int, default=20)

    eng = parser.add_argument_group("motor de similitud")
    eng.add_argument("--similarity-engine", default="comparator_s", choices=list(VALID_SIMILARITY_ENGINES))
    eng.add_argument("--compressor", default="zstd", choices=list(AVAILABLE_COMPRESSORS))
    eng.add_argument("--categorizer", default="sax", choices=list(VALID_METHODS))
    eng.add_argument("--n-bins", type=int, default=16)
    eng.add_argument("--affinity-mapping", default="linear", choices=list(VALID_AFFINITY_MAPPINGS))
    eng.add_argument("--affinity-tau", type=float, default=DEFAULT_AFFINITY_TAU)
    eng.add_argument("--calibrate-tau", default="none", choices=list(VALID_CALIBRATION_MODES))
    eng.add_argument("--calibrate-percentile", type=float, default=DEFAULT_CALIBRATE_PERCENTILE)
    eng.add_argument("--calibrate-target", type=float, default=DEFAULT_CALIBRATE_TARGET)
    eng.add_argument("--calibrate-samples", type=int, default=DEFAULT_CALIBRATE_SAMPLES)
    eng.add_argument("--calibrate-neighbors", type=int, default=None)

    rerank = parser.add_argument_group("re-ranking")
    rerank.add_argument("--rerank", default=None, choices=list(VALID_RERANK_MODES))
    rerank.add_argument("--k", type=int, default=5)
    rerank.add_argument("--pcnn-k", type=int, default=DEFAULT_PCNN_K)
    rerank.add_argument("--pcnn-n", type=int, default=DEFAULT_PCNN_N)
    rerank.add_argument("--symmetric", action="store_true")
    rerank.add_argument("--pair-batch-size", type=int, default=64)

    exe = parser.add_argument_group("ejecución y salida")
    exe.add_argument("--device", default="auto")
    exe.add_argument("--seed", type=int, default=0)
    exe.add_argument("--cpu-threads", type=int, default=0)
    exe.add_argument("--output-dir", default=None)
    exe.add_argument("--save-embeddings", action="store_true")
    exe.add_argument("--load-embeddings", default=None)
    exe.add_argument("--smoke", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        knn_metric, info_metric = resolve_cli_metrics(args.metric, args.knn_metric)
        rerank_mode = resolve_rerank_mode(args.rerank, args.similarity_engine)
    except ValueError as exc:
        parser.error(str(exc))

    engine = str(args.similarity_engine).strip().lower()
    if engine == "compression" and info_metric is None:
        info_metric = "ncd"
    if rerank_mode != "none" and engine == "comparator_s" and args.comparator_ckpt is None and not args.smoke:
        parser.error("--comparator-ckpt es obligatorio con --similarity-engine comparator_s.")

    output_dir = resolve_output_dir(args.output_dir, REPO_ROOT, DEFAULT_OUTPUT_TEMPLATE)
    log_file = setup_logging(output_dir, "rerank.log")
    set_seed(args.seed)
    if int(args.cpu_threads) > 0:
        torch.set_num_threads(int(args.cpu_threads))
    device = resolve_device(args.device)

    train_ds, eval_ds, train_loader, eval_loader = build_split_inference_datasets(
        args.data_root,
        eval_split=args.eval_split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    num_classes = int(args.num_classes) if args.num_classes is not None else int(train_ds.n_classes)
    all_class_names = tuple(train_ds.classes)
    report_class_names = all_class_names if len(all_class_names) <= 10 else ()

    if rerank_mode == "pcnn" and not 1 <= int(args.pcnn_k) <= num_classes:
        parser.error(f"--pcnn-k debe estar en [1, {num_classes}].")

    model, classifier_meta = load_classifier_model(
        args.classifier_ckpt, args.arch, args.size, device, num_classes=num_classes
    )
    dim = embedding_dim(model)

    if args.load_embeddings:
        E_train, y_train, E_eval, y_eval = load_embeddings_cache(args.load_embeddings)
        logits_eval = classifier_logits(model, eval_loader, device=device)
    else:
        E_train, y_train = extract_embeddings(model, train_loader, device=device)
        E_eval, y_eval, logits_eval = extract_embeddings(model, eval_loader, device=device, collect_logits=True)

    if args.save_embeddings:
        save_embeddings_cache(output_dir / "embeddings.npz", E_train, y_train, E_eval, y_eval)

    probabilities = torch.softmax(logits_eval.float(), dim=1)
    conf_classifier, pred_classifier = probabilities.max(dim=1)
    classifier_report = classification_metrics(pred_classifier, y_eval, class_names=report_class_names)

    t0_knn = time.perf_counter()
    scores = blockwise_scores(E_eval, E_train, metric=knn_metric, block_size=int(args.score_block_size))
    neighbors = rank_neighbors(scores, int(args.n_candidates))
    knn_time_sec = time.perf_counter() - t0_knn
    k_values = sorted({int(k) for k in args.k_values})
    knn_overall, knn_per_class = compute_knn_accuracy(
        neighbors, y_train, y_eval, k_values, num_classes=num_classes, class_names=report_class_names
    )

    scorer: Optional[CompressionScorer] = None
    comparator: Optional[torch.nn.Module] = None
    comparator_meta: Optional[Dict[str, Any]] = None
    tau_calibration: Optional[Dict[str, Any]] = None
    pred_rerank: Optional[torch.Tensor] = None
    conf_rerank: Optional[torch.Tensor] = None
    rerank_report: Optional[Dict[str, Optional[float]]] = None
    pcnn_section: Optional[Dict[str, Any]] = None

    if rerank_mode != "none":
        if engine == "compression":
            cat = DeepEmbeddingCategorizer(method=args.categorizer, n_bins=int(args.n_bins)).fit(E_train)
            scorer = CompressionScorer(
                compressor_name=args.compressor,
                metric=str(info_metric),
                affinity_mapping=args.affinity_mapping,
                tau=float(args.affinity_tau),
                categorizer=cat,
            )
            tau_calibration = calibrate_compression_tau(args, scorer, E_train, y_train, knn_metric=knn_metric)
        else:
            comparator, comparator_meta = build_comparator_model(args, device)

        if rerank_mode == "pcnn":
            started = time.perf_counter()
            class_ids, class_probs = pcnn_candidate_classes(probabilities, int(args.pcnn_k))
            index = build_class_index(args.knn_backend, E_train, y_train, metric=knn_metric)
            grid, _ = pcnn_neighbors(index, E_eval, class_ids, int(args.pcnn_n))
            if scorer is not None:
                affinities = compression_affinities(scorer, E_eval, E_train, grid)
            else:
                affinities = pcnn_affinities_comparator(
                    comparator,
                    eval_ds,
                    train_ds,
                    grid,
                    device=device,
                    pair_batch_size=int(args.pair_batch_size),
                    symmetric=bool(args.symmetric),
                )
            pred_rerank, conf_rerank, _ = rerank_pcnn(
                class_ids, class_probs, affinities, num_classes=num_classes, n_neighbors=int(args.pcnn_n)
            )
            rerank_report = classification_metrics(pred_rerank, y_eval, class_names=report_class_names)
            covered = (class_ids == y_eval.reshape(-1, 1)).any(dim=1)
            pcnn_section = {
                "protocol": "pcnn",
                "similarity_engine": engine,
                "k_classes": int(class_ids.size(1)),
                "n_neighbors": int(grid.size(2)),
                "knn_backend": index.backend,
                "knn_metric": knn_metric,
                "n_candidates": int(args.n_candidates),
                "seconds": round(time.perf_counter() - started, 2),
                "compression": scorer.to_dict(include_train_lengths=True) if scorer else None,
                "accuracy": {
                    "acc1": _round_optional(rerank_report.get("acc1")),
                    "acc_af": _round_optional(rerank_report.get("acc_af")),
                    "acc_cc": _round_optional(rerank_report.get("acc_cc")),
                    "correct": rerank_report.get("correct"),
                    "total": rerank_report.get("total"),
                    "gt_in_candidates": _round_optional(100.0 * float(covered.float().mean())),
                    "mean_affinity": round(float(affinities.mean()), 6),
                },
            }

    knn_best = {k: v for k, v in knn_overall.items() if v is not None}
    best_knn_acc = max(knn_best.values()) if knn_best else None
    best_knn_key = max(knn_best, key=lambda n: knn_best[n]) if knn_best else None

    rerank_section: Dict[str, Any] = {}
    if rerank_mode != "none" and rerank_report is not None:
        acc1 = rerank_report.get("acc1")
        rerank_section[rerank_mode] = {
            "acc1": _round_optional(acc1),
            "acc_af": _round_optional(rerank_report.get("acc_af")),
            "acc_cc": _round_optional(rerank_report.get("acc_cc")),
            "correct": rerank_report.get("correct"),
            "total": rerank_report.get("total"),
            "delta_vs_classifier": (
                None
                if acc1 is None or classifier_report.get("acc1") is None
                else round(float(acc1) - float(classifier_report["acc1"]), 4)
            ),
            "delta_vs_knn": (
                None
                if acc1 is None or best_knn_acc is None
                else round(float(acc1) - float(best_knn_acc), 4)
            ),
            "best_knn": best_knn_key,
        }

    metrics_payload = {
        "classifier": {
            "acc1": _round_optional(classifier_report.get("acc1")),
            "acc_af": _round_optional(classifier_report.get("acc_af")),
            "acc_cc": _round_optional(classifier_report.get("acc_cc")),
            "correct": classifier_report.get("correct"),
            "total": classifier_report.get("total"),
        },
        "knn": {**{k: _round_optional(v) for k, v in knn_overall.items()}, "seconds": round(knn_time_sec, 4)},
        "knn_per_class": knn_per_class,
        "rerank": rerank_section,
        "pcnn": pcnn_section or {},
        "settings": {
            "eval_split": args.eval_split,
            "selection_source": args.selection_source,
            "metric": knn_metric,
            "n_candidates": int(args.n_candidates),
            "rerank": rerank_mode,
            "k": int(args.k),
            "similarity_engine": engine,
            "info_metric": info_metric,
        },
    }

    config_payload = {
        "version": __version__,
        "phase": 15,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "output_dir": str(output_dir),
        "device": str(device),
        "smoke": bool(args.smoke),
        "eval_split": args.eval_split,
        "selection_source": args.selection_source,
        "embedding_dim": int(dim),
        "n_train": int(E_train.size(0)),
        "n_eval": int(E_eval.size(0)),
        "num_classes": num_classes,
        "class_names": list(all_class_names),
        "similarity_engine": engine,
        "rerank_mode": rerank_mode,
        "knn_metric": knn_metric,
        "info_metric": info_metric,
        "compressor": args.compressor if engine == "compression" else None,
        "categorizer": args.categorizer if engine == "compression" else None,
        "n_bins": int(args.n_bins) if engine == "compression" else None,
        "aggregation": scorer.aggregation if scorer else None,
        "affinity_mapping": args.affinity_mapping if engine == "compression" else None,
        "affinity_tau": float(scorer.tau) if scorer else None,
        "tau_calibration": tau_calibration,
        "args": vars(args),
    }

    (output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if scorer is not None:
        comp_payload = {
            "compressor": scorer.compressor_name,
            "metric": scorer.metric,
            "categorizer": args.categorizer,
            "n_bins": int(args.n_bins),
            "aggregation": scorer.aggregation,
            "affinity_mapping": scorer.affinity_mapping,
            "tau": float(scorer.tau),
            "tau_calibration": tau_calibration or {"applied": False, "source": "none"},
            "cache": scorer.cache_stats(),
        }
        (output_dir / "compression.json").write_text(
            json.dumps(comp_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    LOGGER.info(
        "Resumen (%s): C=%s | Mejor k-NN=%s | Re-rank (%s)=%s",
        args.eval_split,
        _fmt_pct(classifier_report.get("acc1")),
        _fmt_pct(best_knn_acc),
        rerank_mode,
        _fmt_pct(rerank_report.get("acc1") if rerank_report else None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())