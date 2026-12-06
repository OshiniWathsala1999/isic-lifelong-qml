"""Train one lifelong learning scenario and record everything the report needs.

The scenario: three tasks of two classes each, learned one after another, with a single
6-output head. For each task the model is trained on that task's data (plus a rehearsal sample of
earlier tasks if --rehearsal > 0), then tested on the test data of every task.

Recorded in results/<run_name>.json:
  R               3x3 accuracy matrix, R[i][j] = balanced accuracy on task j after training on task i
                  (balanced accuracy = mean recall over the classes of task j; the prediction is the
                  argmax over all 6 outputs, as in a single-head setup)
  avg_accuracy    mean of the last row of R (accuracy on all tasks at the end)
  avg_forgetting  mean over tasks 1..T-1 of (best accuracy on that task after learning it, before
                  the final task - final accuracy); negative values mean the task improved
  overall_bacc    balanced accuracy over all 6 classes on the whole test set, after each task
  drift           per parameter group, L2 norm of the change in parameters during each task
                  (absolute and relative to the norm at the start of the task)
  grad_norms      per parameter group, mean gradient L2 norm in each epoch
  history         training loss per epoch

Examples:
  python src/lifelong.py --model quantum --rehearsal 0
  python src/lifelong.py --model matched --rehearsal 0.05
  python src/lifelong.py --model resnet  --rehearsal 0.10 --images data/raw/ISIC2018_Task3_Training_Input
  python src/lifelong.py --model quantum --rehearsal 0.20 --shots 1024
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import ROOT, SEED, get_device, get_logger, load_task_config, set_seed
from data import load_split, prepare_images, rehearsal_indices
from models import build_model, count_params

RESULTS_DIR = ROOT / "results"


def config_name(args, epochs: int, lr: float) -> str:
    """Everything except the rehearsal share, so runs of one configuration can be grouped."""
    name = args.model
    if args.model in ("quantum", "matched"):
        name += f"_L{args.layers}" + ("_ru" if args.reupload else "")
        name += f"_{args.readout}" + (f"_a{args.angle_scale:g}" if args.angle_scale != 0.5 else "")
    if args.model == "quantum" and args.shots:
        name += f"_shots{args.shots}_{args.shot_mode}"
    name += f"_e{epochs}_lr{lr:g}"
    return name + (f"_{args.tag}" if args.tag else "")


def run_name(args, epochs: int, lr: float) -> str:
    return f"{config_name(args, epochs, lr)}_reh{int(round(args.rehearsal * 100)):03d}"


def batches(n: int, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, batch_size):
        yield order[s:s + batch_size]


def to_input(X, idx, kind: str, device, train: bool):
    x = X[idx].to(device)
    return prepare_images(x, train) if kind == "images" else x


@torch.no_grad()
def predict(model, data: dict, kind: str, device, batch_size: int) -> np.ndarray:
    model.eval()
    preds = []
    rng = np.random.default_rng(0)
    for idx in batches(len(data["y"]), batch_size, False, rng):
        preds.append(model(to_input(data["X"], idx, kind, device, train=False)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean recall over the classes present in y_true."""
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]))


def snapshot(model) -> dict:
    return {g: torch.cat([p.detach().flatten().cpu().clone() for p in ps]) for g, ps in model.param_groups().items()}


def group_grad_norms(model) -> dict:
    out = {}
    for g, ps in model.param_groups().items():
        grads = [p.grad.detach().flatten() for p in ps if p.grad is not None]
        out[g] = float(torch.cat(grads).norm()) if grads else 0.0
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["quantum", "matched", "resnet"], required=True)
    p.add_argument("--rehearsal", type=float, default=0.0, help="fraction of previous data replayed: 0 = Naive")
    p.add_argument("--epochs", type=int, default=None, help="epochs per task (default 15 heads, 5 resnet)")
    p.add_argument("--lr", type=float, default=None, help="default 5e-3 heads, 1e-4 resnet")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--layers", type=int, default=3, help="StronglyEntanglingLayers depth (quantum)")
    p.add_argument("--reupload", action="store_true", help="data re-uploading in the circuit (quantum)")
    p.add_argument("--readout", choices=["linear", "qubit"], default="linear",
                   help="linear: <Z> of all 8 qubits -> Linear(8->6); qubit: <Z> of qubit c is class c")
    p.add_argument("--angle-scale", type=float, default=0.5, help="encoding angles in (-k*pi, k*pi)")
    p.add_argument("--shots", type=int, default=None, help="finite shots for the quantum head")
    p.add_argument("--shot-mode", choices=["sampled", "device"], default="sampled")
    p.add_argument("--no-class-weights", action="store_true", help="plain cross-entropy")
    p.add_argument("--images", default=None, help="image folder (resnet, first run only)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--tag", default="")
    p.add_argument("--no-pretrained", action="store_true", help="offline smoke tests only")
    args = p.parse_args()

    is_resnet = args.model == "resnet"
    epochs = args.epochs or (5 if is_resnet else 15)
    lr = args.lr or (1e-4 if is_resnet else 5e-3)
    kind = "images" if is_resnet else "features"
    # The quantum circuit is simulated on the CPU. The ResNet uses the GPU if there is one.
    device = get_device() if is_resnet else torch.device("cpu")

    set_seed(args.seed)
    name = run_name(args, epochs, lr)
    log = get_logger(name)
    cfg = load_task_config()
    n_tasks = len(cfg["tasks"])
    log.info("Run %s | tasks %s | rehearsal %.2f | epochs %d | lr %g | device %s",
             name, cfg["tasks"], args.rehearsal, epochs, lr, device)

    train = load_split("train", kind, Path(args.images) if args.images else None)
    test = load_split("test", kind, Path(args.images) if args.images else None)
    if kind == "features":
        # Standardise each feature with the mean and std of the FIRST task's training data only,
        # because in a lifelong setting later data is not available at the start. Without this,
        # the compression layer's outputs saturate the tanh and its gradients vanish.
        first = train["X"][train["task"] == 0]
        mu, sd = first.mean(0), first.std(0) + 1e-6
        train["X"] = (train["X"] - mu) / sd
        test["X"] = (test["X"] - mu) / sd

    model = build_model(args.model, n_layers=args.layers, shots=args.shots, shot_mode=args.shot_mode,
                        pretrained=not args.no_pretrained, reupload=args.reupload,
                        readout=args.readout, angle_scale=args.angle_scale * math.pi).to(device)
    log.info("Trainable parameters: %d %s", count_params(model),
             {g: sum(p.numel() for p in ps) for g, ps in model.param_groups().items()})
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(args.seed)

    test_tasks = test["task"].numpy()
    test_y = test["y"].numpy()
    R = np.zeros((n_tasks, n_tasks))
    overall = []
    drift, grad_norms, history = [], [], []
    t0 = time.time()

    for t in range(n_tasks):
        idx_t = rehearsal_indices(train, t, args.rehearsal if t > 0 else 0.0, args.seed)
        y_t = train["y"][idx_t]
        counts = torch.bincount(y_t, minlength=6).float()
        log.info("Task %d: %d training samples, per class %s", t + 1, len(idx_t), counts.long().tolist())

        # Class-weighted cross-entropy: the data is very imbalanced (NV dominates task 3), and we
        # report balanced accuracy. Weights are inverse class frequency in this task's training set.
        if args.no_class_weights:
            criterion = nn.CrossEntropyLoss()
        else:
            w = torch.where(counts > 0, counts.sum() / (counts.clamp(min=1) * (counts > 0).sum()), torch.zeros_like(counts))
            criterion = nn.CrossEntropyLoss(weight=w.to(device))

        before = snapshot(model)
        for ep in range(epochs):
            model.train()
            losses, gn = [], {}
            for b in batches(len(idx_t), args.batch_size, True, rng):
                idx = idx_t[b]
                x = to_input(train["X"], idx, kind, device, train=True)
                y = train["y"][idx].to(device)
                optimiser.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                for g, v in group_grad_norms(model).items():
                    gn.setdefault(g, []).append(v)
                optimiser.step()
                losses.append(loss.item())
            ep_gn = {g: float(np.mean(v)) for g, v in gn.items()}
            grad_norms.append({"task": t + 1, "epoch": ep + 1, **ep_gn})
            history.append({"task": t + 1, "epoch": ep + 1, "loss": float(np.mean(losses))})
            log.info("Task %d epoch %d/%d loss %.4f grad norms %s", t + 1, ep + 1, epochs,
                     np.mean(losses), {g: round(v, 4) for g, v in ep_gn.items()})

        after = snapshot(model)
        drift.append({"task": t + 1, **{g: {"abs": float((after[g] - before[g]).norm()),
                                             "rel": float((after[g] - before[g]).norm() / (before[g].norm() + 1e-12))}
                                         for g in after}})

        preds = predict(model, test, kind, device, args.batch_size)
        for j in range(n_tasks):
            m = test_tasks == j
            R[t, j] = balanced_accuracy(test_y[m], preds[m])
        seen = test_tasks <= t
        overall.append(balanced_accuracy(test_y[seen], preds[seen]))
        log.info("After task %d: R row %s | balanced acc on all seen classes %.4f", t + 1,
                 np.round(R[t], 4).tolist(), overall[-1])

    avg_acc = float(R[-1].mean())
    forgetting = [float(R[j:-1, j].max() - R[-1, j]) for j in range(n_tasks - 1)]
    avg_forget = float(np.mean(forgetting))
    log.info("R =\n%s", np.round(R, 4))
    log.info("Average accuracy %.4f | average forgetting %.4f | per task forgetting %s | time %.0fs",
             avg_acc, avg_forget, np.round(forgetting, 4).tolist(), time.time() - t0)

    RESULTS_DIR.mkdir(exist_ok=True)
    result = {
        "run": name, "config": config_name(args, epochs, lr), "args": vars(args),
        "group_sizes": {g: sum(p.numel() for p in ps) for g, ps in model.param_groups().items()}, "epochs": epochs, "lr": lr, "seed": args.seed,
        "tasks": cfg["tasks"], "trainable_params": count_params(model),
        "R": R.tolist(), "avg_accuracy": avg_acc, "avg_forgetting": avg_forget,
        "forgetting_per_task": forgetting, "overall_bacc_seen": overall,
        "drift": drift, "grad_norms": grad_norms, "history": history,
        "seconds": time.time() - t0,
    }
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    log.info("Saved %s", RESULTS_DIR / f"{name}.json")


if __name__ == "__main__":
    main()
