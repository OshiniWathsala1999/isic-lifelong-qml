"""Data access for the lifelong learning experiments.

Two kinds of input:
  features  cached frozen ResNet-18 features (features/train.pt, features/test.pt)
  images    images resized once and cached as uint8 tensors (data/cache/*.pt) for the
            end-to-end ResNet-18, so each epoch does not re-decode thousands of JPEGs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import FEATURE_DIR, ROOT, SEED, SPLIT_DIR

CACHE_DIR = ROOT / "data" / "cache"
CACHE_SIZE = 256  # images stored at 256x256, randomly cropped to 224 during training
CROP = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_split(split: str, input_kind: str, image_dir: Path | None = None) -> dict:
    """Return dict with X (features or uint8 images), y (labels) and task ids for a split."""
    if input_kind == "features":
        d = torch.load(FEATURE_DIR / f"{split}.pt")
        return {"X": d["X"].float(), "y": d["y"].long(), "task": d["task"].long()}
    if input_kind == "images":
        return _load_image_cache(split, image_dir)
    raise ValueError(input_kind)


def _load_image_cache(split: str, image_dir: Path | None) -> dict:
    path = CACHE_DIR / f"{split}_{CACHE_SIZE}.pt"
    if not path.exists():
        if image_dir is None:
            raise ValueError("--images is needed the first time, to build the image cache")
        df = pd.read_csv(SPLIT_DIR / f"{split}.csv")
        imgs = torch.empty((len(df), 3, CACHE_SIZE, CACHE_SIZE), dtype=torch.uint8)
        for i, name in enumerate(df["image"]):
            img = Image.open(Path(image_dir) / f"{name}.jpg").convert("RGB")
            img = img.resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR)
            imgs[i] = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)
            if i % 1000 == 0:
                print(f"caching {split} images: {i}/{len(df)}", flush=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"X": imgs, "y": torch.tensor(df["label"].values), "task": torch.tensor(df["task"].values)}, path)
    d = torch.load(path)
    return {"X": d["X"], "y": d["y"].long(), "task": d["task"].long()}


def prepare_images(x: torch.Tensor, train: bool) -> torch.Tensor:
    """uint8 images -> normalised float tensors. Random crop and flips for training only."""
    x = x.float() / 255.0
    n = x.shape[0]
    if train:
        i, j = np.random.randint(0, CACHE_SIZE - CROP + 1, size=2)
        x = x[:, :, i:i + CROP, j:j + CROP]
        flip_h = torch.rand(n, device=x.device) < 0.5
        x[flip_h] = x[flip_h].flip(3)
        flip_v = torch.rand(n, device=x.device) < 0.5
        x[flip_v] = x[flip_v].flip(2)
    else:
        off = (CACHE_SIZE - CROP) // 2
        x = x[:, :, off:off + CROP, off:off + CROP]
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def rehearsal_indices(train: dict, current_task: int, fraction: float, seed: int = SEED) -> np.ndarray:
    """Indices of the training samples used for task `current_task`.

    All samples of the current task, plus a stratified random `fraction` of each class from every
    previous task (fraction 0 = Naive strategy, 1.0 = all previous data). The sample for a given
    task and fraction is fixed by the seed, so it is the same in every run.
    """
    tasks = train["task"].numpy()
    labels = train["y"].numpy()
    idx = [np.where(tasks == current_task)[0]]
    if fraction > 0:
        rng = np.random.default_rng(seed + current_task)
        for c in np.unique(labels[tasks < current_task]):
            pool = np.where((tasks < current_task) & (labels == c))[0]
            k = max(1, int(round(fraction * len(pool)))) if fraction < 1 else len(pool)
            idx.append(rng.choice(pool, size=k, replace=False))
    return np.concatenate(idx)
