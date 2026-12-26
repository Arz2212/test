#!/usr/bin/env python3
"""Download and prepare EMNIST Letters (26 classes A-Z) as .npy files.

Output (default: ../data/emnist_letters next to this script's parent dir):
    trainX.npy  float32 (124800, 784)  values in [0, 1], upright orientation
    trainY.npy  float32 (124800, 26)   one-hot labels (0='A' .. 25='Z')
    testX.npy   float32 (20800, 784)   values in [0, 1], upright orientation
    testY.npy   float32 (20800, 26)    one-hot labels (0='A' .. 25='Z')

Note on EMNIST conventions:
  - Raw EMNIST IDX images are stored transposed (column-major). We transpose
    each 28x28 image (axes 1 and 2) so letters are upright like MNIST/KMNIST.
  - Raw EMNIST Letters labels are 1-indexed (1..26). We shift by -1 to 0..25.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "emnist_letters"
REQUIRED = ("trainX.npy", "trainY.npy", "testX.npy", "testY.npy")

FALLBACK_ZIP_URLS = (
    "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
    "https://rds.westernsydney.edu.au/Institutes/MARCS/BENS/EMNIST/emnist-gzip.zip",
)


def _read_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Bad IDX image magic {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows, cols)


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Bad IDX label magic {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n)


def _one_hot(labels: np.ndarray, n_classes: int = 26) -> np.ndarray:
    out = np.zeros((labels.size, n_classes), dtype=np.float32)
    out[np.arange(labels.size), labels] = 1.0
    return out


def _load_via_torchvision(raw_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from torchvision.datasets import EMNIST

    ds_tr = EMNIST(root=str(raw_dir), split="letters", train=True, download=True)
    ds_te = EMNIST(root=str(raw_dir), split="letters", train=False, download=True)
    train_x = ds_tr.data.numpy()  # (124800, 28, 28) uint8, transposed
    train_y = ds_tr.targets.numpy()
    test_x = ds_te.data.numpy()  # (20800, 28, 28) uint8, transposed
    test_y = ds_te.targets.numpy()
    return train_x, train_y, test_x, test_y


def _load_via_direct_zip(raw_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zip_path = raw_dir / "emnist_gzip.zip"
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        last_err = None
        for url in FALLBACK_ZIP_URLS:
            try:
                print(f"Downloading {url} ...", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                tmp = zip_path.with_suffix(".part")
                with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                    shutil.copyfileobj(resp, f, length=1024 * 1024)
                tmp.replace(zip_path)
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"  failed: {exc}", flush=True)
        else:
            raise RuntimeError(f"Failed to download EMNIST zip: {last_err}")

    extract_dir = raw_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    needed = {
        "emnist-letters-train-images-idx3-ubyte.gz",
        "emnist-letters-train-labels-idx1-ubyte.gz",
        "emnist-letters-test-images-idx3-ubyte.gz",
        "emnist-letters-test-labels-idx1-ubyte.gz",
    }
    found: dict[str, Path] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = Path(member).name
            if base in needed:
                dst = extract_dir / base
                if not dst.exists():
                    with zf.open(member) as src, open(dst, "wb") as out:
                        shutil.copyfileobj(src, out)
                found[base] = dst

    missing = needed - set(found)
    if missing:
        raise RuntimeError(f"Missing EMNIST letters files in zip: {missing}")

    train_x = _read_idx_images(found["emnist-letters-train-images-idx3-ubyte.gz"])
    train_y = _read_idx_labels(found["emnist-letters-train-labels-idx1-ubyte.gz"])
    test_x = _read_idx_images(found["emnist-letters-test-images-idx3-ubyte.gz"])
    test_y = _read_idx_labels(found["emnist-letters-test-labels-idx1-ubyte.gz"])
    return train_x, train_y, test_x, test_y


def _ascii_preview(img28: np.ndarray, label_idx: int) -> str:
    letter = chr(ord("A") + int(label_idx))
    lines = [f"Label {label_idx} ('{letter}'):"]
    for row in img28[::2]:
        lines.append("".join("#" if v > 0.35 else ("." if v > 0.1 else " ") for v in row))
    return "\n".join(lines)


def ensure_emnist_letters(out_dir: str | Path = DEFAULT_OUT_DIR, force: bool = False) -> Path:
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not force and all((out_dir / name).exists() for name in REQUIRED):
        print(f"EMNIST Letters already present in {out_dir}")
        return out_dir

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        print("Loading EMNIST Letters via torchvision ...", flush=True)
        train_x, train_y, test_x, test_y = _load_via_torchvision(raw_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"torchvision download failed ({exc}), trying direct ZIP mirrors ...", flush=True)
        train_x, train_y, test_x, test_y = _load_via_direct_zip(raw_dir)

    # Verify labels are 1..26 and shift to 0..25
    assert int(train_y.min()) == 1 and int(train_y.max()) == 26, (
        f"Unexpected train label range: [{train_y.min()}, {train_y.max()}]"
    )
    assert int(test_y.min()) == 1 and int(test_y.max()) == 26, (
        f"Unexpected test label range: [{test_y.min()}, {test_y.max()}]"
    )
    train_y = (train_y.astype(np.int64) - 1)
    test_y = (test_y.astype(np.int64) - 1)

    # Transpose each 28x28 image so letters are upright (standard EMNIST fix)
    train_x = np.ascontiguousarray(train_x.transpose(0, 2, 1)).astype(np.float32) / 255.0
    test_x = np.ascontiguousarray(test_x.transpose(0, 2, 1)).astype(np.float32) / 255.0

    # Sanity checks
    assert train_x.shape == (124800, 28, 28), f"Unexpected train_x shape: {train_x.shape}"
    assert test_x.shape == (20800, 28, 28), f"Unexpected test_x shape: {test_x.shape}"
    tr_counts = np.bincount(train_y, minlength=26)
    te_counts = np.bincount(test_y, minlength=26)
    assert np.all(tr_counts == 4800), f"Unbalanced train counts: {tr_counts}"
    assert np.all(te_counts == 800), f"Unbalanced test counts: {te_counts}"

    print(
        f"Dataset stats: train mean={train_x.mean():.4f} std={train_x.std():.4f} | "
        f"test mean={test_x.mean():.4f} std={test_x.std():.4f}",
        flush=True,
    )
    for idx in (0, 800, 1600):
        print(_ascii_preview(test_x[idx], test_y[idx]), flush=True)

    np.save(out_dir / "trainX.npy", train_x.reshape(-1, 28 * 28))
    np.save(out_dir / "trainY.npy", _one_hot(train_y, 26))
    np.save(out_dir / "testX.npy", test_x.reshape(-1, 28 * 28))
    np.save(out_dir / "testY.npy", _one_hot(test_y, 26))

    print(f"Saved EMNIST Letters to: {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download EMNIST Letters (26 classes)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    ensure_emnist_letters(args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
