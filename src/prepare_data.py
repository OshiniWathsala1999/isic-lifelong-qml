"""Step 1: build the lifelong learning scenario from the ISIC 2018 Task 3 training data.

What it does, following the task description:
  (i)   shuffle the seven classes with the seed,
  (ii)  drop the last class in the shuffled order,
  (iii) make a stratified 80/20 train/test split of the remaining images,
  then group the six kept classes into three tasks of two classes each.

Outputs (in data/splits/):
  tasks.json  seed, shuffled order, dropped class, task sequence, label ids
  train.csv   image, class, label, task  (80%)
  test.csv    image, class, label, task  (20%)

Usage:
  python src/prepare_data.py --csv /path/to/ISIC2018_Task3_Training_GroundTruth.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (ALL_CLASSES, CLASS_NAMES, CLASSES_PER_TASK, SEED, SPLIT_DIR,
                    TEST_SIZE, get_logger)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="ISIC2018_Task3_Training_GroundTruth.csv")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    log = get_logger("prepare_data")

    # The ground-truth CSV is one-hot: column per class, 1.0 for the true class.
    gt = pd.read_csv(args.csv)
    missing = [c for c in ALL_CLASSES if c not in gt.columns]
    if missing:
        raise ValueError(f"Columns missing from ground-truth CSV: {missing}")
    gt["class"] = gt[ALL_CLASSES].idxmax(axis=1)
    log.info("Loaded %d images. Counts per class:\n%s", len(gt), gt["class"].value_counts().to_string())

    # (i) shuffle the classes with the seed. np.random.default_rng is used on purpose:
    # it gives the same result on every machine and numpy version.
    rng = np.random.default_rng(args.seed)
    shuffled = [str(c) for c in rng.permutation(ALL_CLASSES)]

    # (ii) drop the last class in the shuffled order.
    dropped = shuffled[-1]
    kept = shuffled[:-1]

    # Label ids follow the shuffled order, so task t owns labels 2t and 2t+1.
    label_of = {c: i for i, c in enumerate(kept)}
    tasks = [kept[i:i + CLASSES_PER_TASK] for i in range(0, len(kept), CLASSES_PER_TASK)]
    task_of = {c: t for t, group in enumerate(tasks) for c in group}

    data = gt[gt["class"].isin(kept)][["image", "class"]].copy()
    data["label"] = data["class"].map(label_of)
    data["task"] = data["class"].map(task_of)

    # (iii) stratified 80/20 split, stratified on the class label.
    train, test = train_test_split(data, test_size=TEST_SIZE, stratify=data["label"],
                                   random_state=args.seed)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train.sort_values("image").to_csv(SPLIT_DIR / "train.csv", index=False)
    test.sort_values("image").to_csv(SPLIT_DIR / "test.csv", index=False)

    config = {
        "seed": args.seed,
        "shuffle_method": "numpy.random.default_rng(seed).permutation(ALL_CLASSES)",
        "original_order": ALL_CLASSES,
        "shuffled_order": shuffled,
        "dropped_class": dropped,
        "kept_classes": kept,
        "label_of": label_of,
        "tasks": tasks,
        "task_names": [[CLASS_NAMES[c] for c in group] for group in tasks],
    }
    with open(SPLIT_DIR / "tasks.json", "w") as f:
        json.dump(config, f, indent=2)

    # Summary to paste into the first line of the report.
    seq = " -> ".join("[" + ", ".join(CLASS_NAMES[c] for c in g) + "]" for g in tasks)
    log.info("Seed %d | shuffled order: %s | dropped: %s", args.seed, shuffled, dropped)
    log.info("Task sequence: %s", seq)
    summary = pd.crosstab(pd.concat([train.assign(split="train"), test.assign(split="test")])["class"],
                          pd.concat([train.assign(split="train"), test.assign(split="test")])["split"])
    log.info("Images per class and split:\n%s", summary.loc[kept].to_string())
    log.info("Train %d, test %d. Saved to %s", len(train), len(test), SPLIT_DIR)


if __name__ == "__main__":
    main()
