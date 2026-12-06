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

    # Rehearsal curves (exact expectation values only)
    exact = df[df["shots"].isna()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for model, g in exact.groupby("config"):
        g = g.sort_values("rehearsal_pct")
        axes[0].plot(g["rehearsal_pct"], g["avg_accuracy"], marker="o", label=model)
        axes[1].plot(g["rehearsal_pct"], g["avg_forgetting"], marker="o", label=model)
    for ax, title in zip(axes, ["Average balanced accuracy", "Average forgetting"]):
        ax.set_xlabel("Rehearsal (% of previous data)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "rehearsal_curves.png", dpi=150)

    # Drift and gradient norms for the Naive runs
    naive = [r for r in runs if r["args"]["rehearsal"] == 0 and not r["args"]["shots"]]
    if naive:
        fig, axes = plt.subplots(1, len(naive), figsize=(4.5 * len(naive), 3.8), squeeze=False)
        for ax, r in zip(axes[0], naive):
            d = pd.DataFrame([{"task": x["task"], **{g: v["rel"] for g, v in x.items() if g != "task"}} for x in r["drift"]])
            d.set_index("task").plot.bar(ax=ax)
            ax.set_title(r["run"])
            ax.set_ylabel("relative parameter change")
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
            ax.set_title(r["run"])
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES / "grad_norms_naive.png", dpi=150)
    print(f"Saved tables to {RESULTS} and figures to {FIGURES}")


if __name__ == "__main__":
    main()
