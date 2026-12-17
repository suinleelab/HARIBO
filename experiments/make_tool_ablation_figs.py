"""Agent with / without tools vs pure BO vs HARIBO, all domains + gene per screen (fig_bda_tool_ablation style).

    python experiments/make_tool_ablation_figs.py

Input: agent_ablation/results/source_data.csv (written by agent_ablation/evaluate.py): per-task
cumulative hit recall of the 10-round re-queried agent (Qwen2.5-32B-Instruct) without tools
(arm `notools`, the paper's agent baseline) and with all tools (arm `tools`), plus HARIBO / pure BO
with the Qwen prior on the same tasks.

Outputs (experiments/figures/tool_ablation/):
  fig_tool_ablation_domains.*       a-d gene / protein / antibody / AutoML (task means)
  fig_tool_ablation_gene_screens.*  a mean + b-g the six gene screens
  source_data.csv, legend.md
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(HERE, "agent_ablation", "results", "source_data.csv")
OUT = os.path.join(HERE, "figures", "tool_ablation")
# protein: the 183 assays of the main protein result (results/protein_matched__sonnet-5*.png), a subset
# of the 212 assays the agent ablation ran on
PROTEIN_REF = os.path.join(REPO, "results", "protein_matched__sonnet-5.json")
# per-seed curves for the per-screen intervals: HARIBO / BO from gene_seed_curves.py,
# agent from its run files
SEEDS_HB = os.path.join(HERE, "tool_ablation_seeds", "gene_seed_curves.json")
AGENT_RUNS = os.path.join(HERE, "agent_ablation", "runs", "gene")
R = 10

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 6, "axes.titlesize": 7, "axes.labelsize": 6, "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5, "legend.fontsize": 6, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
})

DOMAINS = [("gene", "Gene", "screens"), ("protein_matched", "Protein", "assays"),
           ("antibody", "Antibody", "assays"), ("lcbench", "AutoML", "LCBench datasets")]
SCREENS = [("IFNG", "IFN-γ"), ("IL2", "IL-2"), ("Sanchez21", "Sanchez21"),
           ("Sanchez21_down", "Sanchez21 (down)"), ("Carnevale22_Adenosine", "Carnevale22 adenosine"),
           ("Steinhart_crispra_GD2_D22", "Steinhart CRISPRa GD2")]

# colours follow fig_bda_tool_ablation: HARIBO blue, BO grey, agent green, agent + tools red
STYLE = {
    "haribo":  dict(label="HARIBO (1 LLM query, Qwen prior)", c="#3A78B5", m="o", lw=1.5, z=5),
    "bo":      dict(label="Pure BO", c="#8A8A8A", m="o", lw=1.2, z=3),
    "notools": dict(label="Agent without tools (10 rounds)", c="#4E9A3E", m="o", lw=1.2, z=4),
    "tools":   dict(label="Agent with tools (10 rounds)", c="#C0392B", m="s", lw=1.2, z=4),
}
KEYS = list(STYLE)


def load():
    """{domain: {method: {task: np.array(R)}}} for the four methods (protein restricted to PROTEIN_REF)."""
    keep = {"protein_matched": set(json.load(open(PROTEIN_REF))["per_task"])}
    D = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.full(R, np.nan))))
    for r in csv.DictReader(open(SRC)):
        if r["method"] in STYLE and (r["domain"] not in keep or r["task"] in keep[r["domain"]]):
            D[r["domain"]][r["method"]][r["task"]][int(r["round"]) - 1] = float(r["recall"])
    for dom, ts in keep.items():
        for m in KEYS:
            missing = ts - set(D[dom][m])
            assert not missing, f"{dom}/{m}: {len(missing)} reference tasks missing, e.g. {sorted(missing)[:3]}"
    return D


def gene_seed_curves(D):
    """{method: {screen: (seeds x R)}}; agent curves recomputed from the run files and checked
    against the seed means in source_data.csv."""
    sys.path.insert(0, REPO)
    from haribo.data import load_task
    out = {m: {} for m in KEYS}
    hb = json.load(open(SEEDS_HB))
    for s, _ in SCREENS:
        for m in ("haribo", "bo"):
            out[m][s] = np.asarray(hb[s][m], float)
        task = load_task("gene", s)
        for m in ("notools", "tools"):
            cs = []
            for f in sorted(glob.glob(os.path.join(AGENT_RUNS, m, f"{s}__s*.json"))):
                taken, c = set(), []
                for b in json.load(open(f))["rounds"][:R]:
                    taken.update(int(i) for i in b)
                    c.append(float(task.is_hit[list(taken)].sum()) / task.n_hit)
                cs.append(c + [c[-1]] * (R - len(c)))
            out[m][s] = np.asarray(cs, float)
        for m in KEYS:
            assert np.allclose(out[m][s].mean(0), D["gene"][m][s], atol=1e-5), (m, s)
    return out


def mean_curve(per_task, tasks):
    return np.mean([per_task[t] for t in tasks], axis=0)


def ci95(curves):
    """mean and 95% t-interval of the mean over rows (units or seeds)."""
    c = np.asarray(curves, float)
    m, n = c.mean(0), c.shape[0]
    h = student_t.ppf(0.975, n - 1) * c.std(0, ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def draw_ci(ax, x, ci, k):
    draw(ax, x, ci[0], k, ci[1], ci[2])


def draw(ax, x, y, k, lo=None, hi=None):
    st = STYLE[k]
    ax.plot(x, y, color=st["c"], lw=st["lw"], marker=st["m"], ms=2.4 if st["lw"] > 1 else 2.0,
            mec="white", mew=0.3, zorder=st["z"], solid_capstyle="round")
    if lo is not None:
        ax.fill_between(x, lo, hi, color=st["c"], alpha=0.11, lw=0, zorder=st["z"] - 2)


def handles():
    return [Line2D([], [], color=STYLE[k]["c"], lw=STYLE[k]["lw"], marker=STYLE[k]["m"], ms=2.6,
                   mec="white", mew=0.3) for k in KEYS]


def axes_style(ax, title):
    ax.set_title(title, fontweight="bold", pad=3)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#EBEBEB", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Experimental round", labelpad=1.5)


def panel_letter(ax, s, first):
    ax.text(-0.20 if first else -0.14, 1.05, s, transform=ax.transAxes, fontsize=7, fontweight="bold",
            ha="right", va="bottom")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, name)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 300}),
                    ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(f"{base}.{ext}", **kw)
    plt.close(fig)
    print(f"wrote {os.path.relpath(base, REPO)}.svg/.pdf/.png/.tiff")


W, LEFT, RIGHT, GAP, PH = 7.2, 0.42, 0.08, 0.30, 1.30
PW = (W - LEFT - RIGHT - 3 * GAP) / 4
x = np.arange(1, R + 1)


def fig_domains(D):
    bottom, top = 0.49, 0.22
    H = bottom + PH + top
    fig = plt.figure(figsize=(W, H))
    for i, (dom, name, unit) in enumerate(DOMAINS):
        tasks = sorted(D[dom]["notools"])
        ax = fig.add_axes([(LEFT + i * (PW + GAP)) / W, bottom / H, PW / W, PH / H])
        for k in KEYS:
            draw_ci(ax, x, ci95([D[dom][k][t] for t in tasks]), k)
        axes_style(ax, f"{name} ({len(tasks)} {unit})")
        panel_letter(ax, "abcd"[i], i == 0)
        if i == 0:
            ax.set_ylabel("Cumulative hit recall", labelpad=2)
    fig.legend(handles(), [STYLE[k]["label"] for k in KEYS], loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.6, handletextpad=0.5)
    save(fig, "fig_tool_ablation_domains")


def fig_gene(D):
    dom, tasks = "gene", [s for s, _ in SCREENS]
    seeds = gene_seed_curves(D)
    top, mid, bottom = 0.22, 0.50, 0.34
    H = top + PH + mid + PH + bottom
    fig = plt.figure(figsize=(W, H))
    panels = [("mean", f"Mean of {len(tasks)} screens")] + SCREENS
    for k, (s, title) in enumerate(panels):
        row, col = divmod(k, 4)
        yb = (H - top - PH - row * (PH + mid)) / H
        ax = fig.add_axes([(LEFT + col * (PW + GAP)) / W, yb, PW / W, PH / H])
        for m in KEYS:
            if s == "mean":                         # 95% CI across the six screens
                draw_ci(ax, x, ci95([D[dom][m][t] for t in tasks]), m)
            elif m in ("haribo", "bo"):             # 95% CI across 20 seeds
                draw_ci(ax, x, ci95(seeds[m][s]), m)
            else:                                   # agent: range of its 2 seeds
                c = seeds[m][s]
                draw(ax, x, c.mean(0), m, c.min(0), c.max(0))
        axes_style(ax, title)
        panel_letter(ax, "abcdefg"[k], col == 0)
        if col == 0:
            ax.set_ylabel("Cumulative hit recall", labelpad=2)
    lax = fig.add_axes([(LEFT + 3 * (PW + GAP) - 0.05) / W, bottom / H, (PW + 0.13) / W, PH / H])
    lax.axis("off")
    lax.legend(handles(), [STYLE[k]["label"] for k in KEYS], loc="center left", frameon=False,
               handlelength=2.2, handletextpad=0.5, labelspacing=0.7, borderaxespad=0)
    save(fig, "fig_tool_ablation_gene_screens")


def main():
    D = load()
    fig_domains(D)
    fig_gene(D)

    rows = [["domain", "method", "task", "round", "recall"]]
    for dom, _, _ in DOMAINS:
        for k in KEYS:
            for t in sorted(D[dom][k]):
                rows += [[dom, k, t, r + 1, f"{v:.6g}"] for r, v in enumerate(D[dom][k][t])]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "source_data.csv"), "w", newline="") as f:
        csv.writer(f).writerows(rows)

    print(f"\nrecall after round 10\n  {'':24s}" + "".join(f"{k:>10s}" for k in KEYS))
    for dom, name, _ in DOMAINS:
        tasks = sorted(D[dom]["notools"])
        print(f"  {name + ' (mean)':24s}" + "".join(f"{mean_curve(D[dom][k], tasks)[-1]:10.3f}" for k in KEYS))
    for s, lab in SCREENS:
        print(f"  {'gene: ' + lab:24s}" + "".join(f"{D['gene'][k][s][-1]:10.3f}" for k in KEYS))

    with open(os.path.join(OUT, "legend.md"), "w") as f:
        f.write(
            "**fig_tool_ablation_domains. Agent with and without tools versus pure BO and HARIBO across four "
            "domains.** Cumulative hit recall over 10 rounds, mean over 6 gene screens, 183 protein assays "
            "(the assay set of the main protein results), "
            "36 antibody assays (pools ≤ 1200) and 30 LCBench datasets; bands, 95% confidence interval of the mean "
            "across screens / assays / datasets. The agent (Qwen2.5-32B-Instruct) is "
            "re-queried every round with all measurements so far; *without tools* is the paper's agent "
            "baseline, *with tools* adds every round the tools of the prior-revision study (gene: Gene "
            "Search [DepMap Achilles], Reactome Pathways, Feature Neighbors, Model Ranking; protein: ESM "
            "Score, ESM Ranking, Mutation Properties, Position Data, Feature Neighbors, Model Ranking; "
            "antibody: ESM Naturalness, ESM Ranking, Sequence Properties, Feature Neighbors, Model Ranking; "
            "AutoML: Hyperparameter Profile, Config Lookup, Feature Neighbors, Model Ranking), up to 5 tool "
            "answers × 4 calls per round. HARIBO queries the same model once for its prior and runs the "
            "ridge surrogate with a learned prior weight; pure BO uses no prior. Agent: 2 seeds per gene "
            "screen, 1 per protein / antibody assay, 3 per LCBench dataset; HARIBO and BO: 20 seeds.\n\n"
            "**fig_tool_ablation_gene_screens. Agent with and without tools versus pure BO and HARIBO on each "
            "gene perturbation screen.** **a**, mean of the six screens; **b–g**, individual screens "
            "(128 genes per round; agent: mean of 2 seeds; HARIBO and BO: mean of 20 seeds). Bands: **a**, 95% "
            "confidence interval of the mean across screens; **b–g**, 95% confidence interval across the 20 "
            "seeds for HARIBO and BO, and the range of the two seeds for the agent.\n")
    print("wrote", os.path.relpath(OUT, REPO) + "/source_data.csv, legend.md")


if __name__ == "__main__":
    main()
