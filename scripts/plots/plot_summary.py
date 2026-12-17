"""Four-panel summary of one results/<domain>__<prior>.json.

  python results/plot_summary.py results/protein__sonnet-5.json results/protein__sonnet-5 Protein

A  cumulative hit recall vs round, mean over tasks with 95% CI bands
B  final recall minus BO, paired per task, 95% CI + paired-Wilcoxon stars
C  per-task correlation between the Sonnet prior and the measured objective
D  the 10-round re-querying agent on the tasks it ran
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

RES, OUT = sys.argv[1], sys.argv[2]
TITLE = sys.argv[3] if len(sys.argv) > 3 else "Antibody"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "lines.linewidth": 1.4,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "figure.dpi": 150, "savefig.bbox": "tight",
})
# Okabe-Ito
BLACK, ORANGE, SKY, GREEN = "#000000", "#E69F00", "#56B4E9", "#009E73"
YELLOW, BLUE, VERM, PURPLE = "#F0E442", "#0072B2", "#D55E00", "#CC79A7"

r = json.load(open(RES))
summary, per_task = r["summary"], r["per_task"]
tasks = sorted(per_task)
LABEL = {"bo": "BO", "prior": "prior only", "blend": "blend (1/2)", "pibo": "$\\pi$BO",
         "bopro": "BOPrO", "lgbo": "LGBO", "lam_learned": "$\\lambda$ learned",
         "haribo": "HARIBO", "agent": "agent (10 rounds)"}


def curves(method, keys=tasks):
    """(rounds, mean, ci95) of the per-round recall curve across tasks."""
    m = np.array([per_task[k][method] for k in keys if method in per_task[k]], dtype=float)
    n = len(m)
    return np.arange(1, m.shape[1] + 1), m.mean(0), 1.96 * m.std(0, ddof=1) / np.sqrt(n)


def final(method, keys=tasks):
    return np.array([per_task[k][method][-1] for k in keys if method in per_task[k]], float)


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.30)
axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)])

# ---- A: recall curves (the three that carry the story) ----------------------
for meth, col, ls in [("bo", BLACK, "-"), ("haribo", BLUE, "-"), ("prior", ORANGE, "--")]:
    x, mu, ci = curves(meth)
    axA.plot(x, mu, ls, color=col, label=LABEL[meth], zorder=3)
    axA.fill_between(x, mu - ci, mu + ci, color=col, alpha=0.15, lw=0, zorder=2)
axA.set_xlabel("Round")
axA.set_ylabel("Cumulative hit recall")
axA.set_xticks(range(1, 11))
axA.set_ylim(0, None)
axA.legend(frameon=False, loc="upper left")
axA.set_title(f"{TITLE}, Sonnet 5 prior (n = {len(tasks)} assays)", pad=6)

# ---- B: paired delta vs BO --------------------------------------------------
bo = final("bo")
meths = [m for m in r["config"]["methods"] if m != "bo"]
rows = []
for m in meths:
    d = final(m) - bo
    rows.append((m, d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d)), summary[m]["p"]))
rows.sort(key=lambda t: t[1])
y = np.arange(len(rows))
cols = [BLUE if m == "haribo" else (ORANGE if m == "prior" else "#555555") for m, *_ in rows]
for yi, (m, mu, ci, p), c in zip(y, rows, cols):
    axB.errorbar(mu, yi, xerr=ci, fmt="o", color=c, ms=4.5, capsize=2.5,
                 elinewidth=1.1, markeredgewidth=0)
    axB.text(mu + ci + 0.006, yi, stars(p), va="center", fontsize=6.5, color=c)
axB.axvline(0, color=BLACK, lw=0.8, ls=":", zorder=1)
axB.set_yticks(y)
axB.set_yticklabels([LABEL[m] for m, *_ in rows])
axB.set_xlabel("Final recall minus BO")
axB.set_ylim(-0.7, len(rows) - 0.3)
axB.set_title("Paired difference vs BO", pad=6)

# ---- C: how good is the prior, per task ------------------------------------
corr = np.array([per_task[k]["corr_prior_y"] for k in tasks], float)
axC.hist(corr, bins=np.arange(-0.6, 0.65, 0.075), color=SKY,
         edgecolor="white", linewidth=0.6)
axC.axvline(0, color=BLACK, lw=1.0, ls=":")
axC.axvline(corr.mean(), color=VERM, lw=1.4,
            label=f"mean = {corr.mean():+.3f}")
axC.set_xlabel("Pearson $r$ (Sonnet prior vs measured objective)")
axC.set_ylabel("Assays")
axC.legend(frameon=False, loc="upper right")
axC.set_title(f"{(corr < 0).sum()} of {len(corr)} assays have $r < 0$", pad=6)

# ---- D: the 10-round agent on its own task subset ---------------------------
akeys = [k for k in tasks if "agent" in per_task[k]]
bars = [("bo", BLACK), ("haribo", BLUE), ("agent", PURPLE)]
for i, (m, c) in enumerate(bars):
    v = final(m, akeys)
    axD.bar(i, v.mean(), 0.6, color=c, alpha=0.85,
            yerr=1.96 * v.std(ddof=1) / np.sqrt(len(v)), capsize=3,
            error_kw=dict(elinewidth=1.1))
    axD.text(i, 0.03, f"{v.mean():.3f}", ha="center", va="bottom",
             fontsize=7, color="white", fontweight="bold")
axD.set_xticks(range(len(bars)))
axD.set_xticklabels([LABEL[m] for m, _ in bars])
axD.set_ylabel("Final cumulative hit recall")
axD.set_ylim(0, 0.84)
axD.set_title(f"One-shot prior vs re-querying agent (n = {len(akeys)})", pad=6)
# run_benchmark.py prints this block but does not persist it; recompute it the way
# haribo/stats.py does (paired Wilcoxon on the per-task differences).
for i, (m, y0) in enumerate([("haribo", 0.73), ("agent", 0.79)]):
    d = final(m, akeys) - final("bo", akeys)
    p = float(wilcoxon(d).pvalue)
    axD.plot([0, 0, i + 1, i + 1], [y0 - 0.015, y0, y0, y0 - 0.015], lw=0.9, color=BLACK)
    axD.text((i + 1) / 2, y0 + 0.006, f"{stars(p)}", ha="center", fontsize=6.5)
    print(f"  {m} vs bo on {len(akeys)} agent tasks: delta={d.mean():+.4f} p={p:.2e}")

for ax, lab in zip((axA, axB, axC, axD), "abcd"):
    ax.text(-0.14, 1.07, lab, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left")

fig.text(0.5, -0.01,
         "Datasets are the replication unit; 20 seeds, 10 rounds, batch $n/20$. "
         "Shading and bars are 95% CI of the mean; stars are the paired Wilcoxon test "
         "(*** $p<0.001$, * $p<0.05$).",
         ha="center", va="top", fontsize=6.5, color="#444444")

for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext}", dpi=300)
print("wrote", OUT + ".pdf", OUT + ".png")
print(f"corr_prior_y: mean={corr.mean():+.4f}  median={np.median(corr):+.4f}  "
      f"neg={(corr < 0).sum()}/{len(corr)}")
