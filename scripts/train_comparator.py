from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import __version__
from src.comparator import (
    DEFAULT_CROSS_ATTN_DEPTH,
    DEFAULT_CROSS_ATTN_DIM_HEAD,
    DEFAULT_CROSS_ATTN_HEADS,
    DEFAULT_HEAD_DROPOUT,
    DEFAULT_HEAD_HIDDEN,
    NUM_DECISIONS,
    PAIR_CLASSES,
    build_comparator,
)
from src.dataset import TephritidaeDataset, build_transforms
from src.models import JUMBO_CONFIGS, VALID_ARCHS, build_model
from src.trainer import (
    VALID_MONITOR_MODES,
    VALID_MONITORS,
    VALID_SCHEDULERS,
    TrainConfig,
    Trainer,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    resolve_device,
    resolve_output_dir,
    set_seed,
    setup_logging,
)

LOGGER = logging.getLogger("train_comparator")
DEFAULT_OUTPUT_TEMPLATE = "outputs/train_comparator/{stamp}"
DEFAULT_POSITIVE_RATIO: float = 0.5


class PairDataset(Dataset):
    """Generador de pares (x1, x2) para entrenar S (Sección 3.4.3 del Paper 1)."""

    SAME_LABEL: float = 0.0
    DIFFERENT_LABEL: float = 1.0

    def __init__(
        self,
        dataset: TephritidaeDataset,
        pairs_per_epoch: Optional[int] = None,
        seed: int = 0,
        swap: bool = True,
        positive_ratio: float = DEFAULT_POSITIVE_RATIO,
        deterministic: bool = False,
        hard_negatives: Optional[Dict[int, List[int]]] = None,
        hard_positives: Optional[Dict[int, List[int]]] = None,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.seed = int(seed)
        self.swap = bool(swap)
        self.positive_ratio = float(positive_ratio)
        self.deterministic = bool(deterministic)
        self.pairs_per_epoch = int(pairs_per_epoch if pairs_per_epoch is not None else len(dataset))
        self.hard_negatives = hard_negatives
        self.hard_positives = hard_positives

        self.n_classes = int(dataset.n_classes)
        self._indices_by_class: Dict[int, np.ndarray] = {
            c: np.flatnonzero(dataset.class_array == c) for c in range(self.n_classes)
        }
        self._classes = [c for c, idx in self._indices_by_class.items() if idx.size > 0]
        self._classes_with_pairs = [
            c for c, idx in self._indices_by_class.items() if idx.size >= 2
        ]
        self._rng = random.Random(self.seed)
        self._epoch = 0
        self._parity_balance = abs(self.positive_ratio - DEFAULT_POSITIVE_RATIO) < 1e-9

    def start_epoch(self) -> int:
        self._epoch += 1
        if not self.deterministic:
            self._rng = random.Random(self.seed * 1_000_003 + self._epoch * 7919)
        return self._epoch

    def __len__(self) -> int:
        return self.pairs_per_epoch

    def _sample_pair(self, positive: bool, rng: random.Random) -> Tuple[int, int]:
        if positive:
            if self.hard_positives:
                anchor = rng.choice(list(self.hard_positives.keys()))
                return anchor, rng.choice(self.hard_positives[anchor])
            c = rng.choice(self._classes_with_pairs)
            pool = self._indices_by_class[c]
            i1, i2 = rng.sample(range(int(pool.size)), 2)
            return int(pool[i1]), int(pool[i2])

        if self.hard_negatives:
            anchor = rng.choice(list(self.hard_negatives.keys()))
            return anchor, rng.choice(self.hard_negatives[anchor])
        ca, cb = rng.sample(self._classes, 2)
        pa, pb = self._indices_by_class[ca], self._indices_by_class[cb]
        return int(pa[rng.randrange(pa.size)]), int(pb[rng.randrange(pb.size)])

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = (
            random.Random(self.seed * 1_000_003 + int(index))
            if self.deterministic
            else self._rng
        )
        positive = (
            (index % 2 == 0)
            if self._parity_balance
            else (rng.random() < self.positive_ratio)
        )
        first, second = self._sample_pair(positive, rng)
        img1, _ = self.dataset[first]
        img2, _ = self.dataset[second]
        target = torch.tensor(
            [self.SAME_LABEL if positive else self.DIFFERENT_LABEL], dtype=torch.float32
        )
        if self.swap and rng.random() < 0.5:
            return img2, img1, target
        return img1, img2, target


class PairEpochLoader:
    def __init__(self, loader: DataLoader, dataset: PairDataset) -> None:
        self.loader = loader
        self.dataset = dataset

    def __iter__(self) -> Any:
        self.dataset.start_epoch()
        return iter(self.loader)

    def __len__(self) -> int:
        return len(self.loader)


class ComparatorTrainer(Trainer):
    """Subclase ultraligera de Trainer: sólo adapta _forward_batch para pares (x1, x2, y)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["class_names"] = PAIR_CLASSES
        super().__init__(*args, **kwargs)
        self.num_classes = NUM_DECISIONS

    def _forward_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img1 = batch[0].to(self.device, non_blocking=True)
        img2 = batch[1].to(self.device, non_blocking=True)
        target = batch[2].to(self.device, non_blocking=True).long().reshape(-1)
        logits = self.model(img1, img2)
        targets_oh = F.one_hot(target, num_classes=self.num_classes).float()
        loss = self.criterion(logits, targets_oh)
        return logits, target, loss


@torch.no_grad()
def build_hard_pair_pools(
    classifier: nn.Module,
    dataset: TephritidaeDataset,
    device: torch.device,
    top_q: int = 10,
    batch_size: int = 32,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """Implementa exactamente la Figura 4 y Sección 3.4.3 del Paper 1."""
    classifier.eval()
    eval_ds = TephritidaeDataset(root=dataset.root, transform=build_transforms(train=False))
    loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    J = int(getattr(classifier, "J", 1))
    embs, logits_list = [], []
    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        z = classifier.forward_features(imgs)
        feat = torch.cat([z[:, :J].flatten(1), z[:, J:].mean(dim=1)], dim=1)
        embs.append(F.normalize(feat, p=2, dim=1).cpu())
        logits_list.append(classifier.forward_head(z).float().cpu())

    E = torch.cat(embs, dim=0)
    logits = torch.cat(logits_list, dim=0)
    y = torch.as_tensor(dataset.class_array, dtype=torch.long)
    n_classes = int(dataset.n_classes)
    q = max(1, min(int(top_q), n_classes))

    class_indices = {
        c: torch.nonzero(y == c, as_tuple=False).reshape(-1) for c in range(n_classes)
    }
    top_q_preds = torch.topk(logits, k=q, dim=1).indices

    pos_pool: Dict[int, List[int]] = {}
    neg_pool: Dict[int, List[int]] = {}

    for i in range(len(dataset)):
        gt = int(y[i])
        e_i = E[i]

        same_idx = class_indices[gt]
        same_idx = same_idx[same_idx != i]
        if same_idx.numel() > 0:
            sims = E[same_idx] @ e_i
            k_pos = min(q, int(same_idx.numel()))
            pos_pool[i] = same_idx[torch.topk(sims, k_pos).indices].tolist()

        hard_negs: List[int] = []
        for pred_c in top_q_preds[i].tolist():
            if int(pred_c) == gt:
                continue
            cand_idx = class_indices[int(pred_c)]
            if cand_idx.numel() > 0:
                best_nn = cand_idx[torch.argmax(E[cand_idx] @ e_i)]
                hard_negs.append(int(best_nn))
        if hard_negs:
            neg_pool[i] = hard_negs

    LOGGER.info(
        "Hard Mining Paper 1 (Fig. 4) listo: Q=%d | pos=%d | neg=%d",
        q,
        len(pos_pool),
        len(neg_pool),
    )
    return pos_pool, neg_pool


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entrena la red comparadora S (CrossViT) con o sin validación.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--arch", default="jumbo", choices=list(VALID_ARCHS))
    parser.add_argument("--classifier-ckpt", required=True)
    parser.add_argument("--size", default="base", choices=list(JUMBO_CONFIGS))
    parser.add_argument(
        "--num-classes", type=int, default=None, help="Clases del clasificador C original."
    )
    parser.add_argument("--device", default=None)

    arch = parser.add_argument_group("arquitectura S")
    arch.add_argument("--comparator-hidden", type=int, default=DEFAULT_HEAD_HIDDEN)
    arch.add_argument("--cross-attn-depth", type=int, default=DEFAULT_CROSS_ATTN_DEPTH)
    arch.add_argument("--cross-attn-heads", type=int, default=DEFAULT_CROSS_ATTN_HEADS)
    arch.add_argument("--cross-attn-dim-head", type=int, default=DEFAULT_CROSS_ATTN_DIM_HEAD)
    arch.add_argument("--head-dropout", type=float, default=DEFAULT_HEAD_DROPOUT)
    arch.add_argument("--attn-dropout", type=float, default=0.0)
    arch.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Congelar el extractor de C (--no-freeze-backbone afina todo S).",
    )

    data = parser.add_argument_group("datos y muestreo de pares")
    data.add_argument("--data-root", default="data/processed")
    data.add_argument("--batch-size", type=int, default=32)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    data.add_argument("--pairs-per-epoch", type=int, default=None)
    data.add_argument("--val-pairs", type=int, default=None)
    data.add_argument("--no-pair-swap", action="store_true")
    data.add_argument("--pair-sampling", default="hard", choices=("random", "hard"))
    data.add_argument("--top-q", type=int, default=10)
    data.add_argument("--use-val", action=argparse.BooleanOptionalAction, default=True)
    data.add_argument("--val-fallback-to-test", action="store_true")

    opt = parser.add_argument_group("optimización")
    opt.add_argument("--epochs", type=int, default=30)
    opt.add_argument("--lr", type=float, default=1e-4)
    opt.add_argument("--weight-decay", type=float, default=0.05)
    opt.add_argument("--warmup-epochs", type=int, default=5)
    opt.add_argument("--min-lr", type=float, default=0.0)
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
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir, "train.log")

    set_seed(int(args.seed))
    device = resolve_device(args.device)
    data_root = (
        (REPO_ROOT / args.data_root).resolve()
        if not Path(args.data_root).is_absolute()
        else Path(args.data_root).resolve()
    )

    train_dataset = TephritidaeDataset(
        root=str(data_root / "train"), transform=build_transforms(train=True)
    )
    num_classes = (
        int(args.num_classes) if args.num_classes is not None else int(train_dataset.n_classes)
    )

    val_dir = data_root / "val"
    if not args.use_val:
        val_dataset = None
    elif val_dir.is_dir():
        val_dataset = TephritidaeDataset(
            root=str(val_dir), transform=build_transforms(train=False)
        )
    elif args.val_fallback_to_test and (data_root / "test").is_dir():
        LOGGER.warning("No existe 'val/'; usando 'test/' para validar S.")
        val_dataset = TephritidaeDataset(
            root=str(data_root / "test"), transform=build_transforms(train=False)
        )
    else:
        LOGGER.info("Split 'val' no disponible: entrenando S sin validación.")
        val_dataset = None

    ckpt_path = Path(args.classifier_ckpt).expanduser()
    classifier = build_model(
        arch=args.arch,
        num_classes=num_classes,
        size=args.size,
        pretrained=False,
        device=device,
    )
    load_checkpoint(ckpt_path, classifier, device=device)
    classifier.eval()

    pos_pool = neg_pool = None
    if args.pair_sampling == "hard":
        pos_pool, neg_pool = build_hard_pair_pools(
            classifier,
            train_dataset,
            device,
            top_q=int(args.top_q),
            batch_size=int(args.batch_size),
        )

    comparator = build_comparator(
        arch=args.arch,
        size=args.size,
        hidden=int(args.comparator_hidden),
        cross_attn_depth=int(args.cross_attn_depth),
        cross_attn_heads=int(args.cross_attn_heads),
        cross_attn_dim_head=int(args.cross_attn_dim_head),
        dropout=float(args.attn_dropout),
        head_dropout=float(args.head_dropout),
        freeze_backbone=bool(args.freeze_backbone),
        device=device,
    )

    state_dict = {
        k: v
        for k, v in classifier.state_dict().items()
        if not k.startswith(("head.", "model.head.", "model.fc."))
    }
    comparator.backbone.load_state_dict(state_dict, strict=False)
    if args.freeze_backbone:
        comparator.freeze()
    else:
        comparator.unfreeze()

    del classifier
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_pairs = PairDataset(
        train_dataset,
        pairs_per_epoch=args.pairs_per_epoch,
        seed=args.seed,
        swap=not args.no_pair_swap,
        deterministic=False,
        hard_positives=pos_pool,
        hard_negatives=neg_pool,
    )
    train_loader = PairEpochLoader(
        DataLoader(
            train_pairs,
            batch_size=int(args.batch_size),
            shuffle=False,
            drop_last=True,
            num_workers=int(args.num_workers),
            pin_memory=bool(args.pin_memory),
        ),
        train_pairs,
    )

    val_loader = None
    if val_dataset is not None:
        val_pairs = PairDataset(
            val_dataset,
            pairs_per_epoch=args.val_pairs or 2 * len(val_dataset),
            seed=args.seed + 1,
            swap=False,
            deterministic=True,
        )
        val_loader = PairEpochLoader(
            DataLoader(
                val_pairs,
                batch_size=int(args.batch_size),
                shuffle=False,
                drop_last=False,
                num_workers=int(args.num_workers),
                pin_memory=bool(args.pin_memory),
            ),
            val_pairs,
        )

    optimizer = build_optimizer(
        comparator, lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    scheduler = build_scheduler(
        optimizer,
        total_epochs=int(args.epochs),
        warmup_epochs=int(args.warmup_epochs),
        min_lr=float(args.min_lr),
        name=args.scheduler,
    )
    criterion = nn.BCEWithLogitsLoss()

    config = TrainConfig(
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        sampler_mode=f"pairs_{args.pair_sampling}",
        pin_memory=bool(args.pin_memory),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        warmup_epochs=int(args.warmup_epochs),
        min_lr=float(args.min_lr),
        grad_clip_norm=float(args.grad_clip_norm),
        scheduler=args.scheduler,
        monitor=args.monitor,
        monitor_mode=args.monitor_mode or "auto",
        save_freq=int(args.save_freq),
        save_last=bool(args.save_last),
        early_stopping_patience=int(args.early_stopping_patience),
        early_stopping_min_delta=float(args.early_stopping_min_delta),
        seed=int(args.seed),
        device=str(device),
        tensorboard=bool(args.tensorboard),
        amp=bool(args.amp),
    )

    trainer = ComparatorTrainer(
        comparator, device, criterion, optimizer, scheduler, config=config
    )
    history, best_metric = trainer.fit(train_loader, val_loader, output_dir)
    training_summary = getattr(trainer, "training_summary", {})

    metrics_payload = {
        "run": {
            "monitor": config.monitor,
            "monitor_mode": config.monitor_mode,
            "epochs": len(history),
            "best_metric": best_metric,
            "training_summary": training_summary,
        },
        "pairs": {
            "train_per_epoch": len(train_pairs),
            "val": 0 if val_loader is None else len(val_loader.dataset),
            "sampling": args.pair_sampling,
        },
        "history": list(history),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "train_config": config.to_dict(),
                "training_summary": training_summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())