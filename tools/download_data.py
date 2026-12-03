"""Download the three MedMNIST datasets from Zenodo and check their MD5 against the official values."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cua.data import DATASETS, download  # noqa: E402

for name in DATASETS:
    print(name, "->", download(name), "(MD5 ok)")
