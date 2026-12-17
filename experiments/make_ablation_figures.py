"""Tool-ablation figures, one per domain, double-column journal format.

    python experiments/make_ablation_figures.py

Arms: no tools, every tool alone, the domain-knowledge tool group, the statistical tool group
(Feature Neighbors + Model Ranking = the BO features / surrogate), all tools. Arms whose results
are not there yet are left out and named on stdout, so this can be re-run at any time.

Figure (width 7.2 in = 183 mm, text 5-7 pt, height follows the number of arms):
  a  prior quality of the revised prior (2) on the untested candidates, paired vs the one-shot (1):
     dense domains: change in Spearman rho; gene: hit rate of the 128-gene list
  b  precision of the next batch: dense: change vs (1); gene: change in prior-arm recall@R10
  c  closed loop, recall@R10 change vs (1): prior alone (open) and HARIBO (filled)
  d  tool calls per revision, by tool, with tokens per revision
Statistics: mean and 95% t-interval of the paired per-unit difference (unit = assay / dataset /
screen); paired two-sided Wilcoxon signed-rank test of each arm against "no tools",
Benjamini-Hochberg across the arms of a panel (* q<0.05, ** q<0.01, *** q<0.001).

Writes figures/ablation/fig_ablation_<domain>.{svg,pdf,tiff,png}, source_data_<domain>.csv and
legends.md (figure legends with n and tests).
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, "tool_augment", "results")
LC = os.path.join(HERE, "lcbench", "results")
OUT = os.path.join(HERE, "figures", "ablation")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6,
    "axes.titlesize": 7,
    "axes.labelsize": 6,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 6,
    "legend.fontsize": 5.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.0,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "xtick.major.pad": 1.5,
    "legend.frameon": False,
    "lines.linewidth": 0.8,
})

# visual vocabulary: one neutral (no tools), one family per tool kind, one hero (all tools)
C_NONE, C_ALL = "#4D4D4D", "#0F4D92"
C_DOM, C_STAT = "#42949E", "#9A4D8E"
DOM_SHADES = ["#2E7A83", "#42949E", "#7DBDC4", "#B5DDE1"]
STAT_SHADES = {"Feature Neighbors": "#9A4D8E", "Model Ranking": "#D3A6CC"}
C_REF = "#767676"
BAND = "#F2F2F2"
STAT_TOOLS = ("Feature Neighbors", "Model Ranking")

DOMAINS = {
    "gene": dict(
        title="Gene perturbation", unit="screens",
        tools=["Gene Search", "Reactome Pathways", "Feature Neighbors", "Model Ranking"],
        domain_label="DepMap + Reactome"),
    "protein": dict(
        title="Protein variant effects", unit="assays",
        file=os.path.join(TA, "protein_matched_summary.json"),
        tools=["ESM Score", "ESM Ranking", "Mutation Properties", "Position Data",
               "Feature Neighbors", "Model Ranking"],
        domain_label="ESM + properties + position"),
    "antibody": dict(
        title="Antibody developability", unit="assays",
        file=os.path.join(TA, "antibody_summary.json"),
        tools=["ESM Naturalness", "ESM Ranking", "Sequence Properties",
               "Feature Neighbors", "Model Ranking"],
        domain_label="ESM + sequence properties"),
    "lcbench": dict(
        title="AutoML (LCBench)", unit="datasets",
        file=os.path.join(LC, "lcbench_tool_augment_summary.json"),
        tools=["Hyperparameter Profile", "Config Lookup", "Feature Neighbors", "Model Ranking"],
        domain_label="HP profile + config lookup"),
}


def slug(n):
    return n.lower().replace(" ", "_")


def arm_order(tools):
    dom = [t for t in tools if t not in STAT_TOOLS]
    stat = [t for t in tools if t in STAT_TOOLS]
    return (["notools"] + [f"only_{slug(t)}" for t in dom] + [f"only_{slug(t)}" for t in stat]
            + ["group_domain", "group_stat", "tools"])


def arm_meta(arm, cfg):
    """(label, colour, block) for a row."""
    tools = cfg["tools"]
    dom = [t for t in tools if t not in STAT_TOOLS]
    if arm == "notools":
        return "No tools", C_NONE, 0
    if arm == "tools":
        return "All tools", C_ALL, 3
    if arm == "group_domain":
        return "Domain tools (all)", C_DOM, 2
    if arm == "group_stat":
        return "Statistical tools (FN+MR)", C_STAT, 2
    name = next(t for t in tools if f"only_{slug(t)}" == arm)
    if name in STAT_TOOLS:
        return f"{name} only", STAT_SHADES[name], 1
    return f"{name} only", DOM_SHADES[dom.index(name) % len(DOM_SHADES)], 1


def tool_colour(name, cfg):
    dom = [t for t in cfg["tools"] if t not in STAT_TOOLS]
    return STAT_SHADES[name] if name in STAT_TOOLS else DOM_SHADES[dom.index(name) % len(DOM_SHADES)]


# ---------------------------------------------------------------- data
def load_gene():
    p = os.path.join(TA, "tool_augment_summary.json")
    if not os.path.exists(p):
        return None
    g = json.load(open(p))
    units = sorted(g)
    arms = sorted(set.intersection(*[set(g[u]["A"]["arms"]) for u in units]))
    D = {"units": units, "arms": arms, "kind": "gene"}
    D["ref"] = {"(1) list": np.array([g[u]["A"]["p1_precision"] for u in units]),
                "BO next batch": np.array([g[u]["A"]["bo_next_hits_128"] / 128 for u in units]),
                "random": np.array([g[u]["A"]["random_hits_128"] / 128 for u in units])}
    D["a"] = {a: np.array([g[u]["A"]["arms"][a]["p2_precision"] for u in units]) for a in arms}
    fin = lambda u, k, m: g[u]["B"][k][m][-1]                                   # noqa: E731
    D["prior1"] = np.array([fin(u, "(1)", "prior") for u in units])
    D["haribo1"] = np.array([fin(u, "(1)", "haribo") for u in units])
    D["prior2"] = {a: np.array([fin(u, f"(1)+(2) {a}", "prior") for u in units]) for a in arms}
    D["haribo2"] = {a: np.array([fin(u, f"(1)+(2) {a}", "haribo") for u in units]) for a in arms}
    D["calls"] = {a: {k: np.mean([g[u]["A"]["arms"][a]["tool_calls_by_kind"].get(k, 0) for u in units])
                      for k in DOMAINS["gene"]["tools"]} for a in arms}
    D["tokens"] = {a: np.mean([g[u]["A"]["arms"][a]["tokens_mean"] for u in units]) for a in arms}
    return D


def load_dense(path, tools):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    A, B = d["A"], d["B"]
    units = sorted(A)
    arms = sorted(set.intersection(*[set(A[u]["arms"]) for u in units]))
    D = {"units": units, "arms": arms, "kind": "dense"}
    col = lambda k: np.array([A[u].get(k, np.nan) for u in units], float)        # noqa: E731
    D["rho1"], D["prec1"] = col("rho_1"), col("prec_1")
    D["rho2"] = {a: np.array([A[u]["arms"][a]["rho_2"] for u in units], float) for a in arms}
    D["prec2"] = {a: np.array([A[u]["arms"][a]["prec_2"] for u in units], float) for a in arms}
    D["ref_rho"] = {"ESM2": col("rho_esm")} if "rho_esm" in A[units[0]] else {}
    D["ref_prec"] = {"BO next batch": col("prec_bo_next"), "random": col("prec_random")}
    if "prec_esm" in A[units[0]]:
        D["ref_prec"]["ESM2"] = col("prec_esm")
    D["prior1"] = np.array([B[u]["(1)"]["prior"] for u in units])
    D["haribo1"] = np.array([B[u]["(1)"]["haribo"] for u in units])
    D["prior2"] = {a: np.array([B[u][f"(2) {a}"]["prior"] for u in units]) for a in arms}
    D["haribo2"] = {a: np.array([B[u][f"(2) {a}"]["haribo"] for u in units]) for a in arms}
    D["calls"] = {a: {k: np.mean([A[u]["arms"][a]["tool_calls_by_kind"].get(k, 0) for u in units])
                      for k in tools} for a in arms}
    D["tokens"] = {a: np.mean([A[u]["arms"][a]["tokens_mean"] for u in units]) for a in arms}
    return D


# ---------------------------------------------------------------- statistics
def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def wilcoxon_p(a, b):
    d = np.round(np.asarray(a, float) - np.asarray(b, float), 12)
    d = d[np.isfinite(d)]
    if len(d) < 2 or not np.any(d != 0):
        return 1.0
    return float(stats.wilcoxon(d).pvalue)


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def stars(q):
    return "***" if q < 1e-3 else "**" if q < 1e-2 else "*" if q < 0.05 else ""


# ---------------------------------------------------------------- drawing
def row_bands(ax, blocks, n):
    """Pale bands behind the single-tool and group blocks; thin rules between blocks."""
    y = np.arange(n)[::-1]
    for b in (1, 2):
        rows = [y[i] for i in range(n) if blocks[i] == b]
        if rows and b == 1:
            ax.axhspan(min(rows) - 0.5, max(rows) + 0.5, color=BAND, lw=0, zorder=0)
    for i in range(1, n):
        if blocks[i] != blocks[i - 1]:
            ax.axhline(y[i] + 0.5, color="#BDBDBD", lw=0.4, zorder=0.5)


def forest(ax, vals, base, arms, colours, xlabel, open_vals=None, sig=True, zero=True):
    """Paired change vs base per arm: mean +- 95% CI; optional open markers (second series)."""
    n = len(arms)
    y = np.arange(n)[::-1]
    if zero:
        ax.axvline(0, color=C_REF, lw=0.5, ls=(0, (2, 2)), zorder=1)
    rows = []
    for yi, a, c in zip(y, arms, colours):
        m, h = mean_ci(vals[a] - base)
        off = 0.0
        if open_vals is not None:
            mo, ho = mean_ci(open_vals[a] - open_vals["__base__"])
            ax.errorbar(mo, yi + 0.17, xerr=ho, fmt="o", ms=2.6, mfc="white", mec=c, ecolor=c,
                        elinewidth=0.6, capsize=0, mew=0.6, zorder=3)
            off = -0.17
            rows.append((a, "prior alone", mo, ho))
        ax.errorbar(m, yi + off, xerr=h, fmt="o", ms=2.8, color=c, elinewidth=0.8, capsize=0,
                    zorder=4)
        rows.append((a, "HARIBO" if open_vals is not None else "main", m, h))
    if sig and "notools" in arms:
        others = [a for a in arms if a != "notools"]
        q = bh([wilcoxon_p(vals[a], vals["notools"]) for a in others])
        for a, qa in zip(others, q):
            s = stars(qa)
            if s:
                ax.annotate(s, xy=(1.0, y[arms.index(a)] + off), xycoords=("axes fraction", "data"),
                            xytext=(1, 0), textcoords="offset points", ha="left", va="center",
                            fontsize=5.5, color="#272727", annotation_clip=False)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.margins(x=0.10)
    return rows


def ref_lines(ax, refs, keep_in=None):
    """Vertical reference lines labelled in the strip above the axes; staggered when close.
    A reference far outside the arms' range is not drawn but written at the strip's right end."""
    lo, hi = ax.get_xlim()
    far = {}
    if keep_in is not None:
        span = keep_in
        far = {k: v for k, v in refs.items() if abs(v[0]) > span}
        refs = {k: v for k, v in refs.items() if k not in far}
        vals = [v[0] for v in refs.values()] + [lo, hi]
        lo, hi = min(vals), max(vals)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        lo, hi = ax.get_xlim()
    last, level = None, 0
    for name, (val, ls) in sorted(refs.items(), key=lambda kv: kv[1][0]):
        ax.axvline(val, color=C_REF, lw=0.5, ls=ls, zorder=1)
        level = 1 - level if (last is not None and (val - last) < 0.22 * (hi - lo)) else 0
        ax.annotate(name, xy=(val, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 1.5 + 6.0 * level), textcoords="offset points", ha="center",
                    va="bottom", fontsize=5, color=C_REF, annotation_clip=False)
        last = val
    if far:
        ax.annotate("; ".join(f"{k} {v[0]:+.2f} (off scale)" for k, v in far.items()),
                    xy=(1.0, 1.0), xycoords="axes fraction", xytext=(0, 1.5),
                    textcoords="offset points", ha="right", va="bottom", fontsize=5, color=C_REF)


def calls_panel(ax, D, arms, cfg):
    n = len(arms)
    y = np.arange(n)[::-1]
    left = np.zeros(n)
    for t in cfg["tools"]:
        v = np.array([D["calls"][a].get(t, 0.0) for a in arms])
        ax.barh(y, v, left=left, height=0.62, color=tool_colour(t, cfg), lw=0, zorder=2)
        left += v
    xmax = max(left.max(), 1.0)
    for yi, a, tot in zip(y, arms, left):
        ax.annotate(f"{tot:.1f} | {D['tokens'][a] / 1e3:.0f}k", xy=(tot, yi), xytext=(2, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=5,
                    color="#4D4D4D")
    ax.set_xlim(0, xmax * 1.45)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Tool calls per revision (total | tokens)", labelpad=2)
    return [Patch(color=tool_colour(t, cfg), lw=0, label=t) for t in cfg["tools"]]


def figure(dom, D, cfg, legends, rows_out):
    arms = [a for a in arm_order(cfg["tools"]) if a in D["arms"]]
    missing = [a for a in arm_order(cfg["tools"]) if a not in D["arms"]]
    if missing:
        print(f"{dom}: arms not available yet: {', '.join(missing)}")
    if len(arms) < 2:
        print(f"{dom}: skipped (fewer than two arms)")
        return
    meta = [arm_meta(a, cfg) for a in arms]
    labels, colours, blocks = zip(*meta)
    n, nu = len(arms), len(D["units"])

    # ---- layout in inches: header | titles | reference labels | rows | x axis | legends
    W = 7.2
    row_h = 0.16
    head, title_h, ref_h = 0.17, 0.15, 0.17
    xax_h = 0.30
    leg_rows = 1 if len(cfg["tools"]) <= 4 else 2
    leg_h = 0.085 * leg_rows + 0.08
    plot_h = n * row_h
    H = head + title_h + ref_h + plot_h + xax_h + leg_h
    fig = plt.figure(figsize=(W, H))
    lab_w, right, gap = 1.22, 0.30, 0.22
    panel_w = (W - lab_w - right - 3 * gap) / 4
    y0 = (xax_h + leg_h) / H
    axes = [fig.add_axes([(lab_w + k * (panel_w + gap)) / W, y0, panel_w / W, plot_h / H])
            for k in range(4)]
    for ax in axes:
        row_bands(ax, blocks, n)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    yy = np.arange(n)[::-1]
    for yi, lab, c in zip(yy, labels, colours):
        axes[0].annotate(lab, xy=(0, yi), xycoords=("axes fraction", "data"), xytext=(-9, 0),
                         textcoords="offset points", ha="right", va="center", fontsize=6,
                         color="#272727", annotation_clip=False)
        axes[0].plot([0], [yi], marker="s", ms=3.0, color=c, clip_on=False, zorder=5,
                     transform=matplotlib.transforms.offset_copy(
                         axes[0].get_yaxis_transform(), fig=fig, x=-4.5, units="points"))

    if D["kind"] == "dense":
        ra = forest(axes[0], D["rho2"], D["rho1"], arms, colours, "Δ Spearman ρ vs one-shot prior (1)")
        span = max(abs(axes[0].get_xlim()[0]), abs(axes[0].get_xlim()[1])) * 3
        ref_lines(axes[0], {k: (np.nanmean(v - D["rho1"]), (0, (1, 1))) for k, v in D["ref_rho"].items()},
                  keep_in=span)
        rb = forest(axes[1], D["prec2"], D["prec1"], arms, colours, "Δ precision of next batch vs (1)")
        ls = {"BO next batch": (0, (4, 2)), "random": (0, (1, 1)), "ESM2": (0, (3, 1, 1, 1))}
        ref_lines(axes[1], {k: (np.nanmean(v - D["prec1"]), ls[k]) for k, v in D["ref_prec"].items()},
                  keep_in=1.0)
        titles = ["Revised prior: ranking", "Revised prior: top batch"]
    else:
        zero = np.zeros(nu)
        ra = forest(axes[0], D["a"], zero, arms, colours, "Hit rate of the revised 128-gene list",
                    zero=False)
        ls = {"(1) list": (0, (4, 2)), "BO next batch": (0, (1, 1)), "random": (0, (3, 1, 1, 1))}
        ref_lines(axes[0], {k: (np.nanmean(v), ls[k]) for k, v in D["ref"].items()}, keep_in=1.0)
        rb = forest(axes[1], D["prior2"], D["prior1"], arms, colours,
                    "Δ recall@R10, prior alone, vs (1)")
        titles = ["Revised list: hits", "Closed loop: prior alone"]

    pv = dict(D["prior2"])
    pv["__base__"] = D["prior1"]
    dense = D["kind"] == "dense"
    rc = forest(axes[2], D["haribo2"], D["haribo1"], arms, colours,
                "Δ recall@R10 vs (1)" if dense else "Δ recall@R10, HARIBO, vs (1)",
                open_vals=pv if dense else None)
    handles = calls_panel(axes[3], D, arms, cfg)
    titles += ["Closed loop: 10 rounds" if dense else "Closed loop: HARIBO", "Tool use"]

    for k, (ax, t) in enumerate(zip(axes, titles)):
        ax.annotate(t, xy=(0, 1), xycoords="axes fraction", xytext=(0, ref_h * 72 + 1),
                    textcoords="offset points", ha="left", va="bottom", fontsize=7)
        ax.annotate("abcd"[k], xy=(0, 1), xycoords="axes fraction",
                    xytext=(-(lab_w * 72 - 4) if k == 0 else -9, ref_h * 72 + 1),
                    textcoords="offset points", ha="left", va="bottom", fontsize=7,
                    fontweight="bold")
        ax.tick_params(axis="x", length=2.0, pad=1.5)

    leg_y = (leg_h - 0.03) / H
    if dense:     # marker key for c sits in its (otherwise empty) reference strip
        mk = [Line2D([], [], marker="o", ls="none", ms=2.6, mfc="white", mec="#272727", mew=0.6,
                     label="prior alone"),
              Line2D([], [], marker="o", ls="none", ms=2.8, color="#272727", label="HARIBO")]
        axes[2].legend(handles=mk, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
                       handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1, borderpad=0,
                       fontsize=5.5)
    bb = axes[3].get_position()
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(bb.x1, leg_y),
               ncol=4 if len(handles) <= 4 else 3, handlelength=0.9, handleheight=0.7,
               handletextpad=0.3, columnspacing=0.7, borderaxespad=0, fontsize=5)
    fig.text(0.004, 1 - 0.035 / H, f"{cfg['title']}: tool ablation of the Qwen2.5-32B prior revision "
             f"(n = {nu} {cfg['unit']})", fontsize=7, fontweight="bold", va="top", ha="left")

    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, f"fig_ablation_{dom}")
    fig.savefig(base + ".svg")
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(base + ".png", dpi=300)
    plt.close(fig)
    print(f"wrote figures/ablation/fig_ablation_{dom}.svg/.pdf/.tiff/.png  ({W} x {H:.2f} in, {n} arms)")

    with open(os.path.join(OUT, f"source_data_{dom}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "panel", "arm", "series", "mean", "ci95_halfwidth", "n_units"])
        for panel, rows in (("a", ra), ("b", rb), ("c", rc)):
            for a, series, m, h in rows:
                w.writerow([dom, panel, a, series, f"{m:.6g}", f"{h:.6g}", nu])
        for a in arms:
            for t, v in D["calls"][a].items():
                w.writerow([dom, "d", a, f"calls:{t}", f"{v:.6g}", "", nu])
            w.writerow([dom, "d", a, "tokens", f"{D['tokens'][a]:.6g}", "", nu])
    legends.append(legend_text(dom, cfg, D, arms, nu))


def legend_text(dom, cfg, D, arms, nu):
    unit = cfg["unit"]
    if D["kind"] == "dense":
        a = ("a, Change in Spearman ρ between the revised prior (2) and measured values on the untested "
             "candidates, relative to the one-shot prior (1)" +
             (" (dotted line: ESM2 zero-shot)" if D["ref_rho"] else "") + ". "
             "b, Change in precision of the top-ranked batch (batch = n/20) on the untested candidates "
             "(dashed: ridge BO next batch from the same data; dotted: random"
             + ("; dash-dot: ESM2" if "ESM2" in D["ref_prec"] else "") + "). ")
        c = ("c, Change in cumulative hit recall after 10 rounds (20 seeds; first batch shared with the "
             "revision) when the revised prior replaces (1), for ranking by the prior alone (open) "
             "and for HARIBO (filled). ")
    else:
        a = ("a, Hit rate of the 128 genes proposed after the BioDiscoveryAgent round-two feedback "
             "(dashed: the one-shot list (1); dotted: ridge BO next batch from the same data; "
             "dash-dot: random). ")
        c = ("b, c, Change in cumulative hit recall after 10 rounds (20 seeds) when the prior is the "
             "union (1)+(2) instead of (1), ranking by the prior alone (b) and HARIBO (c). ")
    return (f"**Fig. | {cfg['title']}: tool ablation of the LLM prior revision.** "
            f"Qwen2.5-32B revises its one-shot prior (1) after one measured round, with no tools, "
            f"with a single tool, with the domain tools ({', '.join(t for t in cfg['tools'] if t not in STAT_TOOLS)}), "
            f"with the statistical tools (Feature Neighbors + Model Ranking, i.e. the features and "
            f"ridge surrogate that BO itself uses), or with all tools; "
            f"prompt, budget (≤5 tool answers × ≤4 calls) and decoding are otherwise identical. "
            + a + c +
            "d, Mean tool calls per revision by tool; text gives total calls and tokens per revision. "
            f"Points: mean of the paired per-{unit[:-1]} difference; bars: 95% t-interval "
            f"(n = {nu} {unit}"
            + (", 5 repeats per screen averaged" if dom == "gene" else
               ", 3 seeds per dataset averaged" if dom == "lcbench" else ", 1 revision per assay")
            + "). Asterisks: paired two-sided Wilcoxon signed-rank test against no tools, "
            "Benjamini–Hochberg corrected across arms within the panel (* q < 0.05, ** q < 0.01, "
            "*** q < 0.001). Source data are provided in source_data_" + dom + ".csv.\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    legends = []
    D = load_gene()
    if D:
        figure("gene", D, DOMAINS["gene"], legends, None)
    else:
        print("gene: no summary yet")
    for dom in ("protein", "antibody", "lcbench"):
        cfg = DOMAINS[dom]
        D = load_dense(cfg["file"], cfg["tools"])
        if D:
            figure(dom, D, cfg, legends, None)
        else:
            print(f"{dom}: no summary yet")
    open(os.path.join(OUT, "legends.md"), "w").write("\n".join(legends))
    print("wrote figures/ablation/legends.md")


if __name__ == "__main__":
    main()
