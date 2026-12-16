from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from matplotlib import cm as mpl_cm
from matplotlib import colors as mpl_colors
from PIL import Image
from torch.utils.data import DataLoader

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
    PAIR_CLASSES,
    SAME_INDEX,
    build_comparator,
)
from src.dataset import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, TephritidaeDataset, build_transforms
from src.models import JUMBO_CONFIGS, VALID_ARCHS
from src.trainer import load_checkpoint, resolve_device, resolve_output_dir, set_seed, setup_logging

LOGGER = logging.getLogger("visualize_attention")
DEFAULT_OUTPUT_TEMPLATE = "outputs/visualize_attention/{stamp}"
NORMALIZE_EPS: float = 1e-8
PAIR_LABELS: Tuple[str, str] = tuple(PAIR_CLASSES)


def global_embedding(z: torch.Tensor, jumbo_tokens: int) -> torch.Tensor:
    J = int(jumbo_tokens)
    features = torch.cat([z[:, :J].flatten(1), z[:, J:].mean(dim=1)], dim=1)
    return F.normalize(features, p=2, dim=1)


@torch.no_grad()
def extract_train_embeddings(comparator: torch.nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    comparator.eval()
    J = int(comparator.J)
    chunks = [
        global_embedding(comparator.backbone.forward_features(imgs.to(device, non_blocking=True)), J).float().cpu()
        for imgs, _ in loader
    ]
    return torch.cat(chunks, dim=0)


def reduce_attention_map(attn: torch.Tensor, jumbo_tokens: int, grid: Tuple[int, int]) -> torch.Tensor:
    num_patches = int(grid[0]) * int(grid[1])
    if int(attn.size(-1)) == int(jumbo_tokens) + num_patches:
        attn = attn[..., int(jumbo_tokens) :]
    pooled = attn.float().mean(dim=1).mean(dim=1)
    heatmap = rearrange(pooled, "b (h w) -> b h w", h=int(grid[0]), w=int(grid[1])).squeeze(0)
    mn, mx = float(heatmap.min().item()), float(heatmap.max().item())
    return (heatmap - mn) / (mx - mn + NORMALIZE_EPS)


def upsample_heatmap(heatmap: torch.Tensor, size: int = IMAGE_SIZE) -> np.ndarray:
    resized = F.interpolate(
        heatmap.float().unsqueeze(0).unsqueeze(0), size=(int(size), int(size)), mode="bilinear", align_corners=False
    )
    return resized.squeeze(0).squeeze(0).clamp(0.0, 1.0).cpu().numpy()


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.detach().cpu().clone()
    for ch, (m, s) in enumerate(zip(IMAGENET_MEAN, IMAGENET_STD)):
        img[ch] = img[ch] * float(s) + float(m)
    return (img.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def blend_overlay(image: np.ndarray, heatmap: np.ndarray, cmap: Any, alpha: float) -> np.ndarray:
    rgba = cmap(np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0))
    heat_rgb = (rgba[..., :3] * 255.0).round().astype(np.uint8)
    base = Image.fromarray(np.ascontiguousarray(image))
    over = Image.fromarray(np.ascontiguousarray(heat_rgb))
    return np.array(Image.blend(base, over, float(alpha)), dtype=np.uint8)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualiza los mapas de calor de atención cruzada de S.")
    parser.add_argument("--arch", default="jumbo", choices=list(VALID_ARCHS))
    parser.add_argument("--comparator-ckpt", required=True)
    parser.add_argument("--size", default="base", choices=sorted(JUMBO_CONFIGS))
    parser.add_argument("--comparator-hidden", type=int, default=DEFAULT_HEAD_HIDDEN)
    parser.add_argument("--cross-attn-depth", type=int, default=DEFAULT_CROSS_ATTN_DEPTH)
    parser.add_argument("--cross-attn-heads", type=int, default=DEFAULT_CROSS_ATTN_HEADS)
    parser.add_argument("--cross-attn-dim-head", type=int, default=DEFAULT_CROSS_ATTN_DIM_HEAD)
    parser.add_argument("--head-dropout", type=float, default=DEFAULT_HEAD_DROPOUT)
    parser.add_argument("--attn-dropout", type=float, default=0.0)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--test-index", type=int, default=0)
    parser.add_argument("--neighbor-index", type=int, default=None)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--num-pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cmap", default="jet")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--no-colorbar", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_dir = resolve_output_dir(args.output_dir, REPO_ROOT, DEFAULT_OUTPUT_TEMPLATE)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir, "run.log")

    set_seed(int(args.seed))
    device = resolve_device(args.device)
    cmap = matplotlib.colormaps[args.cmap]

    comparator = build_comparator(
        arch=args.arch, size=args.size, hidden=args.comparator_hidden,
        cross_attn_depth=args.cross_attn_depth, cross_attn_heads=args.cross_attn_heads,
        cross_attn_dim_head=args.cross_attn_dim_head, dropout=args.attn_dropout,
        head_dropout=args.head_dropout, freeze_backbone=True, device=device,
    )
    load_checkpoint(args.comparator_ckpt, comparator, device=device)
    comparator.freeze().eval()

    data_root = (REPO_ROOT / args.data_root).resolve() if not Path(args.data_root).is_absolute() else Path(args.data_root).resolve()
    transform = build_transforms(train=False)
    train_ds = TephritidaeDataset(str(data_root / "train"), transform=transform)
    test_ds = TephritidaeDataset(str(data_root / "test"), transform=transform)
    class_names = train_ds.classes

    total_test = len(test_ds)
    num_pairs = min(int(args.num_pairs), total_test)
    if args.random:
        indices = random.Random(int(args.seed)).sample(range(total_test), num_pairs)
    else:
        indices = [int(args.test_index) + i for i in range(num_pairs)]

    E_train = None
    if args.neighbor_index is None:
        loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=int(args.num_workers))
        E_train = extract_train_embeddings(comparator, loader, device)

    grid = (int(comparator.backbone.grid_size[0]), int(comparator.backbone.grid_size[1]))
    J = int(comparator.J)
    pairs_records: List[Dict[str, Any]] = []

    for idx_test in indices:
        img1, lbl1 = test_ds[idx_test]
        lbl1 = int(lbl1)
        if args.neighbor_index is None:
            with torch.no_grad():
                z1 = comparator.backbone.forward_features(img1.unsqueeze(0).to(device))
                e_test = global_embedding(z1, J).float().cpu().squeeze(0)
            sims = E_train @ e_test
            idx_nn = int(torch.argmax(sims).item())
            sim_val = float(sims[idx_nn].item())
        else:
            idx_nn = int(args.neighbor_index)
            sim_val = 0.0

        img2, lbl2 = train_ds[idx_nn]
        lbl2 = int(lbl2)

        with torch.no_grad():
            logits, attn_maps = comparator(img1.unsqueeze(0).to(device), img2.unsqueeze(0).to(device), return_attn=True)
            probs = torch.softmax(logits.float(), dim=-1)[0]
            affinity = float(probs[SAME_INDEX].item())
            pred_idx = int(torch.argmax(probs).item())

        H12 = torch.stack([reduce_attention_map(a12, J, grid) for a12, _ in attn_maps], dim=0).mean(dim=0)
        H21 = torch.stack([reduce_attention_map(a21, J, grid) for _, a21 in attn_maps], dim=0).mean(dim=0)
        heat_12 = upsample_heatmap(H12)
        heat_21 = upsample_heatmap(H21)

        disp1 = denormalize_image(img1)
        disp2 = denormalize_image(img2)
        name1 = class_names[lbl1] if lbl1 < len(class_names) else f"c{lbl1}"
        name2 = class_names[lbl2] if lbl2 < len(class_names) else f"c{lbl2}"
        label_pair = PAIR_LABELS[SAME_INDEX if lbl1 == lbl2 else 1]

        figure, axes = plt.subplots(2, 2, figsize=(11.0, 11.5), squeeze=False)
        panels = (
            (axes[0][0], disp1, f"img1 (test #{idx_test}: {name1})"),
            (axes[0][1], disp2, f"img2 (train #{idx_nn}: {name2}, cos={sim_val:+.3f})"),
            (axes[1][0], blend_overlay(disp1, heat_21, cmap, args.alpha), "img2 -> img1 (atención sobre img1)"),
            (axes[1][1], blend_overlay(disp2, heat_12, cmap, args.alpha), "img1 -> img2 (atención sobre img2)"),
        )
        for ax, pic, title in panels:
            ax.imshow(pic, interpolation="nearest")
            ax.set_title(title, fontsize=9.5)
            ax.axis("off")

        if not args.no_colorbar:
            sm = mpl_cm.ScalarMappable(norm=mpl_colors.Normalize(vmin=0.0, vmax=1.0), cmap=cmap)
            sm.set_array(np.concatenate([heat_12.ravel(), heat_21.ravel()]))
            bar = figure.colorbar(sm, ax=axes.ravel().tolist(), aspect=40, pad=0.02)
            bar.set_label("atención cruzada normalizada [0, 1]", fontsize=9)

        figure.suptitle(f"affinity={affinity:.4f} | pred={PAIR_LABELS[pred_idx]} | real={label_pair}", fontsize=10.5)
        fname = f"pair_test{idx_test:04d}_nn{idx_nn:04d}.png"
        out_path = output_dir / fname
        figure.savefig(out_path, dpi=int(args.dpi), bbox_inches="tight")
        plt.close(figure)

        pairs_records.append({
            "test_index": idx_test, "test_class": name1,
            "neighbor_index": idx_nn, "neighbor_class": name2,
            "affinity": affinity, "prediction": PAIR_LABELS[pred_idx],
            "label": label_pair, "output": fname,
        })
        LOGGER.info("XAI generado: %s (affinity=%.4f)", fname, affinity)

    (output_dir / "config.json").write_text(json.dumps({"args": vars(args), "pairs": pairs_records}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())