from __future__ import annotations

import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import scipy.io

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw_benchmarks"
CUB_OUT = REPO_ROOT / "data" / "cub200_224"
CARS_OUT = REPO_ROOT / "data" / "cars196_224"
DOGS_OUT = REPO_ROOT / "data" / "dogs120_224"

CUB_URLS = (
    "https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz",
    "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
)
DOGS_IMAGES_URL = "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
DOGS_LISTS_URL = "http://vision.stanford.edu/aditya86/ImageNetDogs/lists.tar"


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


def _ensure_hf_datasets() -> Any:
    try:
        from datasets import load_dataset
        return load_dataset
    except ImportError:
        print("Instalando 'datasets' en el entorno...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
        from datasets import load_dataset
        return load_dataset


def _export_hf_dataset(hf_repo: str, out_dir: Path, split_map: Dict[str, str]) -> bool:
    load_dataset = _ensure_hf_datasets()
    try:
        print(f"Descargando '{hf_repo}' desde HuggingFace Hub...")
        ds = load_dataset(hf_repo)
    except Exception as exc:
        print(f"  [!] No se pudo usar '{hf_repo}': {exc}")
        return False

    for hf_split, target_split in split_map.items():
        if hf_split not in ds:
            continue
        split_data = ds[hf_split]
        total = len(split_data)
        print(f"  -> Exportando split '{target_split}' ({total} imágenes) en '{out_dir / target_split}'...")
        written = 0
        for idx, item in enumerate(split_data):
            label = int(item["label"])
            dst = out_dir / target_split / f"class_{label:03d}" / f"{target_split}_{idx:05d}.jpg"
            if dst.exists():
                continue
            pil_img = item["image"].convert("RGB")
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            cropped = resize_256_center_crop_224(bgr)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), cropped)
            written += 1
            if (idx + 1) % 2000 == 0 or (idx + 1) == total:
                print(f"     Progreso {target_split}: {idx + 1}/{total} (nuevas={written})")
    return True


def _download_with_curl(url: str, dest: Path, min_bytes: int = 10_000) -> bool:
    cmd = [
        "curl", "-L", "--fail", "--retry", "3",
        "-A", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
        "-o", str(dest), url,
    ]
    print(f"Descargando con curl: {url}")
    return subprocess.call(cmd) == 0 and dest.is_file() and dest.stat().st_size > min_bytes


def prepare_cub200(workers: int = 8) -> None:
    if (CUB_OUT / "train").is_dir() and (CUB_OUT / "test").is_dir():
        n_tr = sum(1 for _ in (CUB_OUT / "train").rglob("*.jpg"))
        n_te = sum(1 for _ in (CUB_OUT / "test").rglob("*.jpg"))
        if n_tr >= 5900 and n_te >= 5700:
            print(f"[CUB-200] Ya existe completo en '{CUB_OUT}' (train={n_tr}, test={n_te}). Omitiendo.")
            return

    print("[CUB-200] Intentando descarga directa vía HuggingFace Hub...")
    if _export_hf_dataset("efekankavalci/CUB_200_2011", CUB_OUT, {"train": "train", "test": "test"}):
        print(f"[CUB-200] Listo en '{CUB_OUT}'.")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tgz_path = RAW_DIR / "CUB_200_2011.tgz"
    extracted_root = RAW_DIR / "CUB_200_2011"
    if not extracted_root.is_dir():
        if not tgz_path.is_file() or tgz_path.stat().st_size < 100_000_000:
            for url in CUB_URLS:
                if _download_with_curl(url, tgz_path, min_bytes=100_000_000):
                    break
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=RAW_DIR)

    images = dict(line.strip().split() for line in open(extracted_root / "images.txt", encoding="utf-8"))
    splits = {
        k: ("train" if v == "1" else "test")
        for k, v in (line.strip().split() for line in open(extracted_root / "train_test_split.txt", encoding="utf-8"))
    }
    tasks = [(extracted_root / "images" / rel, CUB_OUT / splits[i] / rel) for i, rel in images.items()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        created = sum(ex.map(_process_file_task, tasks))
    print(f"[CUB-200] Listo ({created} nuevas imágenes escritas).")


def prepare_cars196() -> None:
    if (CARS_OUT / "train").is_dir() and (CARS_OUT / "test").is_dir():
        n_tr = sum(1 for _ in (CARS_OUT / "train").rglob("*.jpg"))
        n_te = sum(1 for _ in (CARS_OUT / "test").rglob("*.jpg"))
        if n_tr >= 8000 and n_te >= 8000:
            print(f"[Cars-196] Ya existe completo en '{CARS_OUT}' (train={n_tr}, test={n_te}). Omitiendo.")
            return

    print("[Cars-196] Descargando Stanford Cars-196 desde HuggingFace Hub...")
    if _export_hf_dataset("tanganke/stanford_cars", CARS_OUT, {"train": "train", "test": "test"}):
        print(f"[Cars-196] Listo en '{CARS_OUT}'.")
    else:
        raise RuntimeError("No se pudo descargar Stanford Cars-196.")


def prepare_dogs120(workers: int = 8) -> None:
    """Descarga Stanford Dogs-120 oficial (12,000 train / 8,580 test) desde Stanford Vision."""
    if (DOGS_OUT / "train").is_dir() and (DOGS_OUT / "test").is_dir():
        n_tr = sum(1 for _ in (DOGS_OUT / "train").rglob("*.jpg"))
        n_te = sum(1 for _ in (DOGS_OUT / "test").rglob("*.jpg"))
        if n_tr == 12000 and n_te == 8580:
            print(f"[Dogs-120] Ya existe completo y exacto en '{DOGS_OUT}' (train={n_tr}, test={n_te}). Omitiendo.")
            return
        print(f"[Dogs-120] Conteo incompleto o de split no oficial (train={n_tr}, test={n_te}). Limpiando '{DOGS_OUT}'...")
        import shutil
        shutil.rmtree(DOGS_OUT, ignore_errors=True)

    print("[Dogs-120] Descargando tarballs oficiales de Stanford Vision (12,000 train / 8,580 test)...")
    dogs_raw = RAW_DIR / "stanford_dogs"
    dogs_raw.mkdir(parents=True, exist_ok=True)
    img_tar = dogs_raw / "images.tar"
    lst_tar = dogs_raw / "lists.tar"

    if not (dogs_raw / "Images").is_dir():
        if not img_tar.is_file() or img_tar.stat().st_size < 700_000_000:
            if not _download_with_curl(DOGS_IMAGES_URL, img_tar, min_bytes=700_000_000):
                raise RuntimeError("No se pudo descargar images.tar de Stanford Dogs.")
        print("[Dogs-120] Extrayendo images.tar...")
        with tarfile.open(img_tar, "r:") as tar:
            tar.extractall(path=dogs_raw)

    if not (dogs_raw / "train_list.mat").is_file():
        if not lst_tar.is_file() or lst_tar.stat().st_size < 10_000:
            if not _download_with_curl(DOGS_LISTS_URL, lst_tar, min_bytes=10_000):
                raise RuntimeError("No se pudo descargar lists.tar de Stanford Dogs.")
        print("[Dogs-120] Extrayendo lists.tar...")
        with tarfile.open(lst_tar, "r:") as tar:
            tar.extractall(path=dogs_raw)

    tasks: List[Tuple[Path, Path]] = []
    for split_name, mat_name in (("train", "train_list.mat"), ("test", "test_list.mat")):
        mat = scipy.io.loadmat(str(dogs_raw / mat_name))
        file_list = [str(item[0][0]) for item in mat["file_list"]]
        for rel_path in file_list:
            src = dogs_raw / "Images" / rel_path
            dst = DOGS_OUT / split_name / rel_path
            tasks.append((src, dst))

    print(f"[Dogs-120] Procesando {len(tasks)} imágenes a 224x224 en '{DOGS_OUT}'...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        created = sum(ex.map(_process_file_task, tasks))
    n_tr = sum(1 for _ in (DOGS_OUT / "train").rglob("*.jpg"))
    n_te = sum(1 for _ in (DOGS_OUT / "test").rglob("*.jpg"))
    print(f"[Dogs-120] Listo ({created} nuevas; train={n_tr}, test={n_te}).")


if __name__ == "__main__":
    prepare_cub200(workers=8)
    prepare_cars196()
    prepare_dogs120(workers=8)