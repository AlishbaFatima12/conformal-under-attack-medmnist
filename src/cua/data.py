"""Download, verify and load the MedMNIST v3 (28x28) datasets used here.

URLs and MD5 checksums are copied from the official `medmnist` package (v3.0.2, medmnist/info.py).
The data are not redistributed in this repository; run `python tools/download_data.py` first.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

DATASETS = {
    "pneumoniamnist": {
        "url": "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1",
        "md5": "28209eda62fecd6e6a2d98b1501bb15f",
        "modality": "chest X-ray",
        "classes": ["normal", "pneumonia"],
        "license": "CC BY 4.0",
    },
    "dermamnist": {
        "url": "https://zenodo.org/records/10519652/files/dermamnist.npz?download=1",
        "md5": "0744692d530f8e62ec473284d019b0c7",
        "modality": "dermatoscope",
        "classes": ["actinic keratoses", "basal cell carcinoma", "benign keratosis", "dermatofibroma",
                    "melanoma", "melanocytic nevi", "vascular lesions"],
        "license": "CC BY-NC 4.0",
    },
    "bloodmnist": {
        "url": "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1",
        "md5": "7053d0359d879ad8a5505303e11de1dc",
        "modality": "blood cell microscope",
        "classes": ["basophil", "eosinophil", "erythroblast", "immature granulocytes", "lymphocyte",
                    "monocyte", "neutrophil", "platelet"],
        "license": "CC BY 4.0",
    },
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str) -> Path:
    info = DATASETS[name]
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{name}.npz"
    if not path.exists():
        urllib.request.urlretrieve(info["url"], path)
    got = md5(path)
    if got != info["md5"]:
        raise ValueError(f"{path.name}: MD5 {got} does not match the official {info['md5']}")
    return path


@dataclass
class Split:
    x: torch.Tensor  # float32, N x C x 28 x 28, values in [0, 1]
    y: torch.Tensor  # int64, N


def _to_tensor(images: np.ndarray, labels: np.ndarray) -> Split:
    x = torch.from_numpy(images.astype(np.float32) / 255.0)
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    return Split(x.contiguous(), torch.from_numpy(labels.reshape(-1).astype(np.int64)))


def load(name: str) -> dict[str, Split]:
    """Return the official train / val / test splits. Val is used only for calibration."""
    with np.load(download(name)) as z:
        return {s: _to_tensor(z[f"{s}_images"], z[f"{s}_labels"]) for s in ("train", "val", "test")}
