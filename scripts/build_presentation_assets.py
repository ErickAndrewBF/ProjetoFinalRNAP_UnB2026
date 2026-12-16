#!/usr/bin/env python
"""Gera os assets estáticos da apresentação interativa em `docs/`.

- Serializa os CSVs consolidados (única fonte numérica) e os embute em `docs/app.js`
  entre os marcadores `/*__DATA_START__*/` e `/*__DATA_END__*/`.
- Gera o QR Code real (SVG) do repositório em `docs/assets/qr_repo.svg`.
- Copia as figuras consolidadas para `docs/assets/`.
- Cria uma versão web (redimensionada e sem metadados EXIF/GPS) da foto do microscópio.

Uso:
    env/bin/python scripts/build_presentation_assets.py
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONS = ROOT / "outputs" / "Q1_Flies_Consolidated"
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
REPO_URL = "https://github.com/ErickAndrewBF/ProjetoFinalRNAP_UnB2026"

NUM_FIELDS = {
    "n_neighbors", "calibrated_tau", "acc1", "acc_af", "acc_cc",
    "delta_vs_classifier", "delta_vs_knn", "knn_seconds", "pcnn_seconds",
    "rank_in_method",
}
KEEP = [
    "data_mode", "arch", "training_regime", "sampling", "size", "method", "run_name",
    "compressor", "discretization", "exp_mapping", "n_neighbors", "calibrated_tau",
    "acc1", "acc_af", "acc_cc", "delta_vs_classifier", "delta_vs_knn",
    "knn_seconds", "pcnn_seconds", "rank_in_method",
]


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out = {}
            for k in KEEP:
                v = r.get(k, "")
                if k in NUM_FIELDS:
                    out[k] = round(float(v), 4) if v not in ("", None) else None
                else:
                    out[k] = v if v != "" else None
            rows.append(out)
    return rows


def embed_data() -> None:
    best = load(CONS / "consolidated_best_per_exp.csv")
    top3 = load(CONS / "consolidated_top3_ncd_per_exp.csv")
    payload = (
        "/*__DATA_START__*/\n"
        "// Gerado automaticamente por scripts/build_presentation_assets.py — NÃO editar à mão.\n"
        f"const BEST = {json.dumps(best, ensure_ascii=False)};\n"
        f"const TOP3 = {json.dumps(top3, ensure_ascii=False)};\n"
        "/*__DATA_END__*/"
    )
    app = DOCS / "app.js"
    src = app.read_text(encoding="utf-8")
    new, n = re.subn(r"/\*__DATA_START__\*/.*?/\*__DATA_END__\*/", lambda _m: payload, src, flags=re.S)
    if n != 1:
        raise SystemExit("Marcadores de dados não encontrados em docs/app.js")
    app.write_text(new, encoding="utf-8")
    print(f"app.js: {len(best)} linhas (best) + {len(top3)} linhas (top3) embutidas")


def make_qr() -> None:
    import segno

    qr = segno.make(REPO_URL, error="m")
    qr.save(str(ASSETS / "qr_repo.svg"), scale=8, border=2, dark="#0b1f33", light="#ffffff")
    print("QR Code gerado em docs/assets/qr_repo.svg")


def copy_figures() -> None:
    for name in ("fig_segmentation_pair.png", "plot_jumbo_accuracy.png", "plot_jumbo_class_balance.png"):
        shutil.copy2(CONS / name, ASSETS / name)
    print("Figuras consolidadas copiadas para docs/assets/")


def web_photo() -> None:
    from PIL import Image, ImageOps

    src = ASSETS / "foto_microscopio.jpg"
    if not src.exists():
        print("Aviso: docs/assets/foto_microscopio.jpg ausente — a apresentação mostrará um placeholder.")
        return
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    img.thumbnail((1200, 1600))
    img.save(ASSETS / "foto_microscopio_web.jpg", "JPEG", quality=85, optimize=True)  # sem EXIF/GPS
    print("Foto web (sem EXIF) gerada em docs/assets/foto_microscopio_web.jpg")


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    copy_figures()
    make_qr()
    web_photo()
    embed_data()
