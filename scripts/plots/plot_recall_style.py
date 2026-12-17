"""Recall curves for one domain, one line per method.

  python results/plot_recall_style.py results/antibody__sonnet-5.json \
         results/antibody__sonnet-5 Antibody

Writes two figures:
  <prefix>_agent.{png,pdf}   BO / HARIBO / Agent, on the assays the agent ran
  <prefix>_prior.{png,pdf}   BO / HARIBO / Prior only, on every eligible assay

The two use different task sets on purpose: the agent could only be prompted on the
assays whose pool fits one prompt, while every loop method ran on all of them. The
assay count is in each title so the panels are not mistaken for each other.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

JSON_PATH = sys.argv[1] if len(sys.argv) > 1 else "results/antibody__sonnet-5.json"
OUT_PREFIX = sys.argv[2] if len(sys.argv) > 2 else "results/antibody__sonnet-5"
TITLE = sys.argv[3] if len(sys.argv) > 3 else "Antibody"

per_task = json.load(open(JSON_PATH))["per_task"]
TASKS = sorted(per_task)
AGENT_TASKS = [k for k in TASKS if "agent" in per_task[k]]

GRAY, BLUE, GREEN, ORANGE = "#7A7A7A", "#1F77B4", "#2CA02C", "#FF7F0E"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.edgecolor": "#111111",
    "axes.linewidth": 1.0,
})


def mean_curve(method, keys):
    m = np.array([per_task[k][method] for k in keys], dtype=float)
    return np.arange(1, m.shape[1] + 1), m.mean(axis=0)


def panel(methods, keys, out, title=TITLE):
    fig, ax = plt.subplots(figsize=(4.6, 4.5), dpi=300)
    lo, hi = 1.0, 0.0
    for meth, color, label in methods:
        x, mu = mean_curve(meth, keys)
        ax.plot(x, mu, color=color, marker="o", markersize=5.0, linewidth=2.4,
                label=label, zorder=3)
        lo, hi = min(lo, mu.min()), max(hi, mu.max())

    ax.set_title(f"{title} ({len(keys)} assays)", fontsize=14, fontweight="bold", pad=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, color="#EBEBEB", linewidth=0.8, alpha=0.9)

    ax.set_xlim(0.8, 10.3)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_xlabel("experimental round", fontsize=12, labelpad=7)
    ax.set_ylabel("cumulative hit recall", fontsize=12, labelpad=7)
    ax.set_ylim(max(0.0, lo - 0.04), hi + 0.04)
    ax.tick_params(direction="out", length=4.5, width=1.0, labelsize=12)

    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.155),
              ncol=len(methods), fontsize=9.5, handlelength=1.5,
              handletextpad=0.5, columnspacing=1.2)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.89, bottom=0.21)

    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  {out}.png/.pdf  ({len(keys)} assays)  " +
          "  ".join(f"{m}={mean_curve(m, keys)[1][-1]:.3f}" for m, _, _ in methods))


print("writing:")
panel([("bo", GRAY, "BO"), ("haribo", BLUE, "HARIBO"), ("agent", GREEN, "Agent")],
      AGENT_TASKS, f"{OUT_PREFIX}_agent")
panel([("bo", GRAY, "BO"), ("haribo", BLUE, "HARIBO"), ("prior", ORANGE, "Prior only")],
      TASKS, f"{OUT_PREFIX}_prior")
