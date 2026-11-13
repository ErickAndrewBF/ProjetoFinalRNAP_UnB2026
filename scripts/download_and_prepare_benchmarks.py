from __future__ import annotations

import os
import shutil
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw_benchmarks"
CUB_OUT = REPO_ROOT / "data" / "cub200_224"
CARS_OUT = REPO_ROOT / "data" / "cars196_224"

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"


def resize_256_center_crop_224(img: np.ndarray) -> np.ndarray:
    """Preprocesamiento oficial Paper 1 (Sec 3.4.2): lado menor a 256 -> CenterCrop 224x224."""
    h, w = img.shape[:2]
    scale = 256.0 / min(h, w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    top = (new_h - 224) // 2
    left = (new_w - 224) // 2
    return resized[top : top + 224, left : left + 224]


def _process_file_task(args: Tuple[Path, Path]) -> int:
    src, dst = args
    if dst.exists():
        return 0
    img = cv2.imread(str(src))
    if img is None:
        return 0
    cropped = resize_256_center_crop_224(img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), cropped)
    return 1


def prepare_cub200(workers: int = 8) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tgz_path = RAW_DIR / "CUB_200_2011.tgz"
    extracted_root = RAW_DIR / "CUB_200_2011"

    if not extracted_root.is_dir():
        if not tgz_path.is_file():
            print(f"[CUB-200] Descargando desde Caltech ({CUB_URL})...")
            urllib.request.urlretrieve(CUB_URL, tgz_path)
        print("[CUB-200] Extrayendo archivo tar.gz...")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=RAW_DIR)

    images = {}
    with open(extracted_root / "images.txt", encoding="utf-8") as f:
        for line in f:
            img_id, rel_path = line.strip().split()
            images[img_id] = rel_path

    splits = {}
    with open(extracted_root / "train_test_split.txt", encoding="utf-8") as f:
        for line in f:
            img_id, is_train = line.strip().split()
            splits[img_id] = "train" if is_train == "1" else "test"

    tasks: List[Tuple[Path, Path]] = []
    for img_id, rel_path in images.items():
        split = splits[img_id]
        src_path = extracted_root / "images" / rel_path
        dst_path = CUB_OUT / split / rel_path
        tasks.append((src_path, dst_path))

    print(f"[CUB-200] Procesando {len(tasks)} imágenes a 224x224 en '{CUB_OUT}'...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        created = sum(ex.map(_process_file_task, tasks))
    print(f"[CUB-200] Listo ({created} nuevas imágenes escritas).")


def prepare_cars196() -> None:
    """Descarga Stanford Cars-196 vía HuggingFace Datasets (los servidores de Stanford suelen estar caídos)."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[Cars-196] Instalando 'datasets' para descargar Stanford Cars...")
        os.system(f"{os.sys.executable} -m pip install -q datasets")
        from datasets import load_dataset

    print("[Cars-196] Descargando desde HuggingFace ('tanganke/stanford_cars')...")
    ds = load_dataset("tanganke/stanford_cars")
    for split_name in ("train", "test"):
        split_data = ds[split_name]
        print(f"[Cars-196] Exportando split '{split_name}' ({len(split_data)} muestras)...")
        for idx, item in enumerate(split_data):
            label = int(item["label"])
            dst = CARS_OUT / split_name / f"class_{label:03d}" / f"{split_name}_{idx:05d}.jpg"
            if dst.exists():
                continue
            pil_img = item["image"].convert("RGB")
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            cropped = resize_256_center_crop_224(bgr)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), cropped)
    print(f"[Cars-196] Listo en '{CARS_OUT}'.")


if __name__ == "__main__":
    prepare_cub200(workers=8)
    prepare_cars196()