"""Step 2: run a frozen, ImageNet-pretrained ResNet-18 over every image once and cache the features.

The hybrid quantum-classical model and the parameter-matched classical head both use
ResNet-18 as a fixed feature extractor, so the 512-d features only need computing once.
Every later experiment then trains on these cached tensors, which is much faster.

Outputs (in features/):
  train.pt, test.pt  dict with X (N x 512 float tensor), y (labels), task, image ids

Usage:
  python src/extract_features.py --images /path/to/ISIC2018_Task3_Training_Input
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from common import FEATURE_DIR, SPLIT_DIR, get_device, get_logger, set_seed

# Standard ImageNet preprocessing, no augmentation, so the cached features are deterministic.
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ISICImages(Dataset):
    def __init__(self, split_csv: Path, image_dir: Path, transform=EVAL_TRANSFORM):
        self.df = pd.read_csv(split_csv)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.image_dir / f"{row['image']}.jpg").convert("RGB")
        return self.transform(img), int(row["label"])


def build_backbone(pretrained: bool = True) -> torch.nn.Module:
    """ResNet-18 with the final fully connected layer removed, so it outputs 512-d features."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    for p in net.parameters():
        p.requires_grad = False
    return net.eval()


@torch.no_grad()
def extract(split: str, image_dir: Path, backbone, device, batch_size: int, workers: int, log) -> None:
    ds = ISICImages(SPLIT_DIR / f"{split}.csv", image_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    feats = []
    for b, (x, _) in enumerate(loader):
        feats.append(backbone(x.to(device)).cpu())
        if b % 20 == 0:
            log.info("%s: batch %d/%d", split, b + 1, len(loader))
    X = torch.cat(feats)
    out = {
        "X": X,
        "y": torch.tensor(ds.df["label"].values),
        "task": torch.tensor(ds.df["task"].values),
        "image": ds.df["image"].tolist(),
    }
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(out, FEATURE_DIR / f"{split}.pt")
    log.info("Saved %s features: %s", split, tuple(X.shape))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="Folder with the ISIC_*.jpg training images")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true", help="Only for offline smoke tests")
    args = parser.parse_args()

    set_seed()
    log = get_logger("extract_features")
    device = get_device()
    log.info("Device: %s", device)
    backbone = build_backbone(pretrained=not args.no_pretrained).to(device)
    for split in ("train", "test"):
        extract(split, Path(args.images), backbone, device, args.batch_size, args.workers, log)


if __name__ == "__main__":
    main()
