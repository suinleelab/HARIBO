"""Tool ablation as recall curves, one figure per domain.

    python experiments/make_ablation_curves.py            # HARIBO
    python experiments/make_ablation_curves.py --method prior

  a  closed-loop recall of the top hits after each of the 10 rounds, one line per setting
     (the revised prior (2) of that setting plugged into HARIBO, or used alone with --method prior).
     Shaded: 95% t-interval over units for "no tools" and "all tools". Inset: rounds 8-10 enlarged.
  b  tool use per revision: one named horizontal stacked bar per setting, split by tool;
     labels at the bar ends give total calls / tokens.

Same data as make_ablation_figures.py (B_curves of evaluate_dense.py, B of evaluate.py).
Width 7.2 in (183 mm), text 5-7 pt, height follows the number of settings.
Writes figures/ablation_curves/fig_curves_<domain>[_prior].{pdf,png},
source_data_<domain>[_prior].csv and legends[_prior].md.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import stats

from make_ablation_figures import DOMAINS, HERE, LC, STAT_TOOLS, TA, arm_order, mean_ci, slug  # noqa: F401  (also sets rcParams)

OUT = os.path.join(HERE, "figures", "ablation_curves")
SHORT = {"Hyperparameter Profile": "HP Profile"}

C_NONE, C_ALL = "#4D4D4D", "#0072B2"
C_GDOM, C_GSTAT = "#00624A", "#882255"
DOM_SINGLE = ["#009E73", "#56B4E9", "#E69F00", "#8C6D31"]          # Okabe-Ito based
STAT_SINGLE = {"Feature Neighbors": "#CC79A7", "Model Ranking": "#D55E00"}

FIG_W = 7.0
PANEL_A_LEFT, PANEL_A_WIDTH = 1.80, 2.20
PANEL_B_LEFT, PANEL_B_WIDTH = 5.20, 1.64


def style(arm, cfg):
    """(label, colour, linewidth, dashes)"""
    dom = [t for t in cfg["tools"] if t not in STAT_TOOLS]
    if arm == "notools":
        return "No tools", C_NONE, 1.3, None
    if arm == "tools":
        return "All tools", C_ALL, 1.3, None
    if arm == "group_domain":
        return "Domain tools (all)", C_GDOM, 0.9, (3.5, 1.5)
    if arm == "group_stat":
        return "Statistical tools (FN+MR)", C_GSTAT, 0.9, (3.5, 1.5)
    name = next(t for t in cfg["tools"] if f"only_{slug(t)}" == arm)
    c = STAT_SINGLE[name] if name in STAT_TOOLS else DOM_SINGLE[dom.index(name) % len(DOM_SINGLE)]
    return f"{SHORT.get(name, name)} only", c, 0.75, None


# ---------------------------------------------------------------- data
def load(dom, cfg, method):
    """curves[arm] = (units x rounds); refs frozen (1) and BO; tool calls/tokens per arm."""
    if dom == "gene":
        g = json.load(open(os.path.join(TA, "tool_augment_summary.json")))
        units = sorted(g)
        B = {u: g[u]["B"] for u in units}
        A = {u: g[u]["A"] for u in units}
        key = lambda a: f"(1)+(2) {a}"                                          # noqa: E731
    else:
        d = json.load(open(cfg["file"]))
        units = sorted(d["A"])
        B, A = d["B_curves"], d["A"]
        key = lambda a: f"(2) {a}"                                              # noqa: E731
    arms = [a for a in arm_order(cfg["tools"])
            if all(a in A[u]["arms"] and key(a) in B[u] for u in units)]
    missing = [a for a in arm_order(cfg["tools"]) if a not in arms]
    if missing:
        print(f"[{dom}] left out (not complete): {missing}")
    cur = {a: np.array([B[u][key(a)][method] for u in units], float) for a in arms}
    ref = {"frozen": np.array([B[u]["(1)"][method] for u in units], float),
           "bo": np.array([B[u]["(1)"]["bo"] for u in units], float)}
    calls = {a: {t: float(np.mean([A[u]["arms"][a]["tool_calls_by_kind"].get(t, 0) for u in units]))
                 for t in cfg["tools"]} for a in arms}
    tok = {a: float(np.mean([A[u]["arms"][a]["tokens_mean"] for u in units])) for a in arms}
    return dict(units=units, arms=arms, cur=cur, ref=ref, calls=calls, tok=tok)


def ci_band(x):
    m = x.mean(0)
    if len(x) < 2:
        return m, m, m
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(0, ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


# ---------------------------------------------------------------- drawing
def draw_lines(ax, D, cfg, zoom=False):
    R = next(iter(D["cur"].values())).shape[1]
    x = np.arange(1, R + 1)
    for a in D["arms"]:
        lab, c, lw, ds = style(a, cfg)
        m, lo, hi = ci_band(D["cur"][a])
        if a in ("notools", "tools") and not zoom:
            ax.fill_between(x, lo, hi, color=c, alpha=0.10, lw=0, zorder=1)
        z = 4 if a in ("notools", "tools") else 3
        kw = dict(dashes=ds) if ds else {}
        ax.plot(x, m, color=c, lw=lw, zorder=z, solid_capstyle="round", **kw)
        if zoom:
            ax.plot(x[-1], m[-1], "o", ms=1.8, color=c, mec="none", zorder=z)
    return x


def panel_a(ax, D, cfg, method):
    x = draw_lines(ax, D, cfg)
    ax.set_xlim(0.7, x[-1] + 0.3)
    ax.set_xticks(x)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Round", labelpad=2)
    what = "HARIBO" if method == "haribo" else "Revised prior alone"
    ax.set_ylabel(f"{what}: recall of top hits", labelpad=2)
    ax.tick_params(axis="y", which="major", width=0.6, length=2.5, labelsize=5.5)
    ax.tick_params(axis="x", labelsize=5.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
    ax.grid(axis="y", color="#E6E6E6", lw=0.4, zorder=0)

    # inset: last three rounds, where the settings separate (or fail to); put it where fewest lines run
    y0, y1 = ax.get_ylim()
    xs = np.linspace(1, x[-1], 200)
    pts = []
    for c in [D["cur"][a].mean(0) for a in D["arms"]]:
        pts.append(np.c_[(xs - 0.7) / (x[-1] + 0.3 - 0.7), (np.interp(xs, x, c) - y0) / (y1 - y0)])
    pts = np.vstack(pts)
    cands = [[0.62, 0.06, 0.36, 0.37], [0.08, 0.58, 0.36, 0.37], [0.62, 0.30, 0.36, 0.37]]
    hits = [np.sum((pts[:, 0] > r[0] - 0.02) & (pts[:, 0] < r[0] + r[2] + 0.02)
                   & (pts[:, 1] > r[1] - 0.03) & (pts[:, 1] < r[1] + r[3] + 0.03)) for r in cands]
    ins = ax.inset_axes(cands[int(np.argmin(hits))])
    draw_lines(ins, D, cfg, zoom=True)
    ends = [D["cur"][a].mean(0)[-3:] for a in D["arms"]]
    lo, hi = float(np.min(ends)), float(np.max(ends))
    pad = 0.08 * (hi - lo + 1e-9)
    ins.set_xlim(x[-3] - 0.15, x[-1] + 0.15)
    ins.set_ylim(lo - pad, hi + pad)
    ins.set_xticks(x[-3:])
    ins.tick_params(axis="both", labelsize=5, length=1.5, width=0.5, pad=1)
    ins.tick_params(axis="y", which="major", width=0.5, length=1.5)
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
        s.set_color("#808080")
    ins.patch.set_facecolor("white")
    ins.patch.set_alpha(0.95)
    ax.indicate_inset_zoom(ins, edgecolor="#808080", lw=0.5, alpha=1)

    handles, labels = [], []
    for a in D["arms"]:
        lab, c, lw, ds = style(a, cfg)
        handles.append(Line2D([0], [0], color=c, lw=max(lw, 0.9),
                              dashes=ds if ds else (), solid_capstyle="round"))
        labels.append(lab)
    handles.append(Patch(facecolor=C_NONE, alpha=0.15, edgecolor="none"))
    labels.append("95% CI (no tools, all tools)")
    ax.legend(handles, labels, loc="upper right", bbox_to_anchor=(-0.22, 1.0),
              frameon=False, fontsize=5.2, handlelength=2.2, handletextpad=0.55,
              labelspacing=0.48, borderaxespad=0)



def panel_b(ax, D, cfg):
    arms, tools = D["arms"], cfg["tools"]
    n, k = len(arms), len(tools)
    M = np.array([[D["calls"][a][t] for t in tools] for a in arms])
    tot = M.sum(1)
    y = np.arange(n)
    dom = [t for t in tools if t not in STAT_TOOLS]
    colors = {t: (STAT_SINGLE[t] if t in STAT_TOOLS else DOM_SINGLE[dom.index(t) % len(DOM_SINGLE)])
              for t in tools}
    left = np.zeros(n)
    for j, tool in enumerate(tools):
        ax.barh(y, M[:, j], left=left, height=0.62, color=colors[tool], lw=0,
                label=SHORT.get(tool, tool))
        left += M[:, j]

    pad = 0.035 * max(float(tot.max()), 1.0)
    for i, a in enumerate(arms):
        ax.text(tot[i] + pad, y[i], f"{tot[i]:.1f} | {D['tok'][a] / 1e3:.0f}k",
                va="center", ha="left", fontsize=5.2, color="#555555")

    labels = [style(a, cfg)[0] for a in arms]
    ax.set_yticks(y, labels)
    for tick, a in zip(ax.get_yticklabels(), arms):
        tick.set_fontsize(5.4)
        tick.set_fontweight("bold" if a in ("notools", "tools") else "normal")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, max(float(tot.max()), 1.0) * 1.65)
    ax.tick_params(axis="x", labelsize=5, length=2, width=0.5, pad=1)
    ax.set_xlabel("Tool calls per revision (total | tokens)", labelpad=2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)

    for i in range(1, n):
        if arms[i] in ("group_domain", "tools"):
            ax.axhline(i - 0.5, color="#D0D0D0", lw=0.45, zorder=0)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3,
              frameon=False, fontsize=4.8, handlelength=0.9, handletextpad=0.35,
              columnspacing=0.8, borderaxespad=0)


def figure(dom, cfg, D, method, suffix):
    n = len(D["arms"])
    W = FIG_W
    row_h = 0.17
    top, bot = 0.18, 0.60
    plot_h = max(1.70, n * row_h)
    H = top + plot_h + bot
    fig = plt.figure(figsize=(W, H))

    a_l, a_w = PANEL_A_LEFT, PANEL_A_WIDTH
    b_l, b_w = PANEL_B_LEFT, PANEL_B_WIDTH
    y0 = bot / H
    ax_a = fig.add_axes([a_l / W, y0, a_w / W, plot_h / H])
    ax_b = fig.add_axes([b_l / W, y0 + (plot_h - n * row_h) / H, b_w / W, n * row_h / H])

    panel_a(ax_a, D, cfg, method)
    panel_b(ax_b, D, cfg)

    ty = 1 - 0.10 / H
    fig.text(0.004, ty, "a", fontsize=7, fontweight="bold", va="baseline")
    fig.text((b_l - 1.18) / W, ty, "b", fontsize=7, fontweight="bold", va="baseline")

    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, f"fig_curves_{dom}{suffix}")
    save_outputs(fig, base)
    plt.close(fig)
    print(f"wrote {os.path.relpath(base, HERE)}.pdf/.png  ({W} x {H:.2f} in, {n} settings)")


def save_outputs(fig, base):
    """Write publication and preview formats, removing obsolete raster/vector variants."""
    for ext in (".svg", ".tiff"):
        stale = base + ext
        if os.path.exists(stale):
            os.remove(stale)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)


def source_data(dom, cfg, D, method, suffix):
    p = os.path.join(OUT, f"source_data_{dom}{suffix}.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "panel", "setting", "round_or_tool", "mean", "ci95_low", "ci95_high", "n_units"])
        nu = len(D["units"])
        rows = [(style(a, cfg)[0], D["cur"][a]) for a in D["arms"]]
        for lab, X in rows:
            m, lo, hi = ci_band(X)
            for r in range(X.shape[1]):
                w.writerow([dom, f"a:{method}", lab, r + 1, f"{m[r]:.6g}", f"{lo[r]:.6g}", f"{hi[r]:.6g}", nu])
        for a in D["arms"]:
            for t in cfg["tools"]:
                w.writerow([dom, "b", style(a, cfg)[0], f"calls:{t}", f"{D['calls'][a][t]:.6g}", "", "", nu])
            w.writerow([dom, "b", style(a, cfg)[0], "tokens", f"{D['tok'][a]:.6g}", "", "", nu])


def final_test(D):
    """paired Wilcoxon of final-round recall, each setting vs no tools (two-sided), for the legend."""
    out = {}
    if "notools" not in D["cur"]:
        return out
    b = D["cur"]["notools"][:, -1]
    for a in D["arms"]:
        if a == "notools":
            continue
        d = np.round(D["cur"][a][:, -1] - b, 12)
        out[a] = (float(d.mean()), 1.0 if not np.any(d != 0) or len(d) < 2 else float(stats.wilcoxon(d).pvalue))
    return out


def legend_text(dom, cfg, D, method):
    nu = len(D["units"])
    dom_tools = [t for t in cfg["tools"] if t not in STAT_TOOLS]
    what = "HARIBO with the revised prior (2)" if method == "haribo" else "the revised prior (2) used alone"
    tests = final_test(D)
    p_min = min((p for _, p in tests.values()), default=1.0)
    rng = (min((m for m, _ in tests.values()), default=0), max((m for m, _ in tests.values()), default=0))
    unit_note = ("each screen averaged over 5 revisions and 20 seeds; (2) is added to (1) and the loop starts afresh"
                 if dom == "gene" else
                 "20 seeds per unit; round 1 is the batch the LLM saw before revising, shared by all settings")
    return (f"**{cfg['title']}.** **a**, Recall of the top hits after each round for {what}, one line per tool "
            f"setting (key in b). Lines are means "
            f"over n = {nu} {cfg['unit']} ({unit_note}); shading, 95% t-interval for no tools and all tools. Inset, "
            f"rounds 8–10 enlarged. Final-round difference from no tools ranges {rng[0]:+.3f} to {rng[1]:+.3f} "
            f"(smallest uncorrected paired Wilcoxon p = {p_min:.2g}). **b**, Mean tool calls per revision as named "
            f"stacked bars, split by tool; labels give total calls | tokens per revision. Domain tools: "
            f"{', '.join(dom_tools)}{' (HP = hyperparameter)' if dom == 'lcbench' else ''}; statistical tools: Feature Neighbors (FN) and Model Ranking (MR), the BO features "
            f"and surrogate. Qwen2.5-32B; only the tool list differs between settings.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["haribo", "prior"], default="haribo")
    ap.add_argument("--domains", default="gene,protein,antibody,lcbench")
    args = ap.parse_args()
    suffix = "" if args.method == "haribo" else "_prior"
    legends = []
    for dom in args.domains.split(","):
        cfg = DOMAINS[dom]
        D = load(dom, cfg, args.method)
        figure(dom, cfg, D, args.method, suffix)
        source_data(dom, cfg, D, args.method, suffix)
        legends.append(f"### fig_curves_{dom}{suffix}\n\n" + legend_text(dom, cfg, D, args.method) + "\n")
        for a, (m, p) in final_test(D).items():
            print(f"   {dom:9s} {a:30s} R10 diff vs no tools {m:+.4f}  p={p:.3g}")
    with open(os.path.join(OUT, f"legends{suffix}.md"), "w") as f:
        f.write("\n".join(legends))


if __name__ == "__main__":
    import matplotlib.ticker  # noqa: F401
    main()
