"""Shared settings and helpers used by every script in this repo."""
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch

# Seed = last four digits of the applicant reference number (0018).
SEED = 18

# The seven ISIC 2018 Task 3 classes, in the column order of the official
# ground-truth CSV. This fixed order is what gets shuffled with the seed,
# so the task sequence is reproducible.
ALL_CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

CLASS_NAMES = {
    "MEL": "Melanoma",
    "NV": "Melanocytic nevus",
    "BCC": "Basal cell carcinoma",
    "AKIEC": "Actinic keratosis / Bowen's disease",
    "BKL": "Benign keratosis",
    "DF": "Dermatofibroma",
    "VASC": "Vascular lesion",
}

CLASSES_PER_TASK = 2
TEST_SIZE = 0.20

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
FEATURE_DIR = ROOT / "features"
LOG_DIR = ROOT / "logs"


def set_seed(seed: int = SEED) -> None:
    """Fix every random number generator we use so runs can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(name: str) -> logging.Logger:
    """Log to the console and to logs/<name>.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_DIR / f"{name}.log")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def load_task_config() -> dict:
    """Read the task sequence written by prepare_data.py."""
    with open(SPLIT_DIR / "tasks.json") as f:
        return json.load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
