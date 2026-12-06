"""Collect every results/*.json into tables and figures for the report.

Outputs:
  results/summary.csv               one row per run: average accuracy, average forgetting, ...
  results/R_matrices.md             the accuracy matrix R of every run, as markdown tables
  figures/rehearsal_curves.png      average accuracy and forgetting against rehearsal %
  figures/drift_naive.png           relative parameter drift per task, Naive runs
  figures/grad_norms_naive.png      gradient norm per epoch across tasks, Naive runs

Usage:
  python src/summarize.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def load_runs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]


def group_sizes(r: dict) -> dict:
    """Number of parameters in each group (rebuilt from the run settings for older results)."""
    if "group_sizes" in r:
        return r["group_sizes"]
    import math
    from models import build_model
    a = r["args"]
    m = build_model(a["model"], n_layers=a["layers"], pretrained=False, reupload=a.get("reupload", False),
                    readout=a.get("readout", "linear"), angle_scale=a.get("angle_scale", 0.5) * math.pi)
    return {g: sum(p.numel() for p in ps) for g, ps in m.param_groups().items()}


def main() -> None:
    runs = load_runs()
    if not runs:
        print("No results yet.")
        return
    FIGURES.mkdir(exist_ok=True)

    rows = []
    for r in runs:
        a = r["args"]
        rows.append({
            "run": r["run"], "config": r.get("config", r["run"]), "model": a["model"], "rehearsal_pct": round(a["rehearsal"] * 100),
            "layers": a["layers"] if a["model"] == "quantum" else None,
            "shots": a["shots"], "params": r["trainable_params"],
            "avg_accuracy": round(r["avg_accuracy"], 4), "avg_forgetting": round(r["avg_forgetting"], 4),
            "final_bacc_all_6": round(r["overall_bacc_seen"][-1], 4), "minutes": round(r["seconds"] / 60, 1),
        })
    df = pd.DataFrame(rows).sort_values(["config", "rehearsal_pct"])
    df.to_csv(RESULTS / "summary.csv", index=False)
    print(df.to_string(index=False))

    lines = []
    for r in runs:
        n = len(r["R"])
        lines.append(f"### {r['run']}\n")
        lines.append("| after task \\ test task | " + " | ".join(f"T{j + 1}" for j in range(n)) + " |")
        lines.append("|---|" + "---|" * n)
        for i, row in enumerate(r["R"]):
            lines.append(f"| T{i + 1} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
        lines.append(f"\nAverage accuracy {r['avg_accuracy']:.3f}, average forgetting {r['avg_forgetting']:.3f}\n")
    (RESULTS / "R_matrices.md").write_text("\n".join(lines))

    # Seed check: the same configuration run with several seeds (runs tagged seedNN)
    seeds = {r["run"]: r["seed"] for r in runs}
    df["seed"] = df["run"].map(seeds)
    df["base_config"] = df["config"].str.replace(r"_seed\d+", "", regex=True)
    multi = df[df["shots"].isna()].groupby(["base_config", "rehearsal_pct"]).filter(lambda g: g["seed"].nunique() > 1)
    if len(multi):
        seed_tab = (multi.groupby(["base_config", "rehearsal_pct"])
                    .agg(n_seeds=("seed", "nunique"),
                         acc_mean=("avg_accuracy", "mean"), acc_sd=("avg_accuracy", "std"),
                         forget_mean=("avg_forgetting", "mean"), forget_sd=("avg_forgetting", "std"))
                    .round(4).reset_index())
        seed_tab.to_csv(RESULTS / "seed_check.csv", index=False)
        print("\nSeed check (mean and standard deviation over seeds):")
        print(seed_tab.to_string(index=False))

    # Rehearsal curves: main seed, exact expectation values, one line per configuration
    main_seed = df["seed"].min()
    main = df[(df["seed"] == main_seed) & df["shots"].isna()]
    pretty = {"quantum": "Hybrid quantum (8 qubits)", "matched": "Classical head, matched params",
              "resnet": "ResNet-18 fine-tuned"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cfg, g in main.groupby("config"):
        if g["rehearsal_pct"].nunique() < 2:
            continue  # single naive runs of other settings are in summary.csv
        g = g.sort_values("rehearsal_pct")
        label = pretty.get(g["model"].iloc[0], cfg)
        for ax, col in zip(axes, ["avg_accuracy", "avg_forgetting"]):
            ax.plot(g["rehearsal_pct"], g[col], marker="o", label=label)
    shots = df[df["shots"].notna() & (df["seed"] == main_seed)]
    for _, row in shots.iterrows():
        for ax, col in zip(axes, ["avg_accuracy", "avg_forgetting"]):
            ax.scatter(row["rehearsal_pct"], row[col], marker="*", s=160, color="black", zorder=5,
                       label=f"Hybrid quantum, {int(row['shots'])} shots")
    for ax, title in zip(axes, ["Average balanced accuracy (higher is better)", "Average forgetting (lower is better)"]):
        ax.set_xlabel("Rehearsal (% of previous data replayed)")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 5, 10, 20, 100], labels=["0", "5", "10", "20", "100"])
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "rehearsal_curves.png", dpi=150)

    # Drift and gradient norms for the Naive runs (main seed, exact)
    naive = [r for r in runs if r["args"]["rehearsal"] == 0 and not r["args"]["shots"] and r["seed"] == main_seed]
    if naive:
        # Root-mean-square change per parameter, so groups of very different sizes and
        # initial scales can be compared on one axis.
        fig, axes = plt.subplots(1, len(naive), figsize=(4.5 * len(naive), 3.8), squeeze=False)
        for ax, r in zip(axes[0], naive):
            sizes = group_sizes(r)
            d = pd.DataFrame([{"task": x["task"], **{g: (v["abs"] / (sizes.get(g, 1) ** 0.5)) for g, v in x.items() if g != "task"}}
                              for x in r["drift"]])
            d.set_index("task").plot.bar(ax=ax, rot=0)
            ax.set_title(r["run"], fontsize=9)
            ax.set_ylabel("RMS change per parameter" if sizes else "L2 change")
        fig.tight_layout()
        fig.savefig(FIGURES / "drift_naive.png", dpi=150)

        fig, axes = plt.subplots(1, len(naive), figsize=(4.5 * len(naive), 3.8), squeeze=False)
        for ax, r in zip(axes[0], naive):
            g = pd.DataFrame(r["grad_norms"])
            g["step"] = range(1, len(g) + 1)
            for col in [c for c in g.columns if c not in ("task", "epoch", "step")]:
                ax.plot(g["step"], g[col], label=col)
            for b in g.groupby("task")["step"].min().values[1:]:
                ax.axvline(b - 0.5, color="grey", ls="--", lw=0.8)
            ax.set_yscale("log")
            ax.set_xlabel("epoch (dashed line = new task)")
            ax.set_ylabel("mean gradient L2 norm")
            ax.set_title(r["run"], fontsize=9)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / "grad_norms_naive.png", dpi=150)
    print(f"Saved tables to {RESULTS} and figures to {FIGURES}")


if __name__ == "__main__":
    main()
