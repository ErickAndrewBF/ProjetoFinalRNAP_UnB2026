from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

DEFAULT_STRUCTURED_DIR: Path = Path("/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/data/structured")
DEFAULT_PROCESSED_DIR: Path = Path("/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/data/processed")
DEFAULT_OUTPUT: Path = Path(
    "/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/outputs/Q1_Flies_Consolidated/fig_segmentation_pair.png"
)

IMG_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def find_matching_pair(
    structured_dir: Path,
    processed_dir: Path,
    preferred_class: Optional[str] = None,
    specific_filename: Optional[str] = None,
) -> Optional[Tuple[Path, Path, str]]:
    raw_files = [
        p for p in structured_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]
    if specific_filename:
        raw_files = [p for p in raw_files if p.name == specific_filename]
    if preferred_class:
        cls_filtered = [p for p in raw_files if preferred_class.lower() in str(p.parent).lower()]
        if cls_filtered:
            raw_files = cls_filtered

    raw_files.sort()
    for raw_path in raw_files:
        for split in ("train", "val", "test"):
            split_dir = processed_dir / split
            if not split_dir.is_dir():
                continue
            matches = [m for m in split_dir.rglob(raw_path.name) if m.is_file()]
            if matches:
                return raw_path, matches[0], split
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Genera figura comparativa Sin Segmentar vs. Segmentada.")
    parser.add_argument("--structured-dir", default=str(DEFAULT_STRUCTURED_DIR))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--class-filter", default=None, help="Ej. ceratitis o anastrepha")
    parser.add_argument("--filename", default=None, help="Nombre exacto de archivo si deseas fijar uno")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    pair = find_matching_pair(
        Path(args.structured_dir),
        Path(args.processed_dir),
        preferred_class=args.class_filter,
        specific_filename=args.filename,
    )
    if pair is None:
        print("[ERROR] No se encontró un par con el mismo nombre entre structured/ y processed/{train,val,test}/.")
        return 1

    raw_path, proc_path, split_name = pair
    img_raw = Image.open(raw_path).convert("RGB")
    img_proc = Image.open(proc_path).convert("RGB")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    axes[0].imshow(img_raw)
    axes[0].set_title(f"(a) Sem Segmentação ({raw_path.name})", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(img_proc)
    axes[1].set_title(f"(b) Segmentada [split: {split_name}]", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    fig.tight_layout()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Par guardado en: {out_path} ({raw_path} <-> {proc_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())