"""Figures and tables for the extra experiments, in the style of the paper's Fig. 3 / Table 3.

    python experiments/make_figures.py

Reads whatever results exist (a domain whose results are missing is skipped and named on stdout),
so it can be re-run as each chain finishes. Writes to experiments/figures/:

  fig_tool_augment.{png,pdf}  One column per domain. Top row: the prior arm
                              (rank by the prior alone); bottom row: HARIBO. Each with the one-shot
                              prior (1), the revised prior (2) without tools and with tools, and pure
                              BO for reference. Cumulative hit recall per round.
                              Both figures: line = mean over assays/datasets (each already averaged
                              over 20 seeds); shaded band = +/-1 SEM across assays/datasets.
  fig_lcbench.{png,pdf}       LCBench, 10% and 5% budget, Qwen prior and its sign-flipped
                              version: BO, prior, piBO, BOPrO, HARIBO (+ the re-queried agent).
  tables.md / tables.tex      T1 closed-loop recall@R10, T2 quality of the next batch (prior
                              revision), T3 LCBench recall@R10 + learned w_pi.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, "tool_augment", "results")
LC = os.path.join(HERE, "lcbench", "results")
OUT = os.path.join(HERE, "figures")

GRAY, BLUE, RED, PURPLE, GREEN, ORANGE, LIGHT = (
    "#7A7A7A", "#1F77B4", "#D62728", "#9467BD", "#2CA02C", "#FF7F0E", "#BDBDBD")
VERSIONS = [("v1", "(1) one-shot prior", BLUE),
            ("notools", "(2) revised, no tools", RED),
            ("tools", "(2) revised, with tools", PURPLE)]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.edgecolor": "#111111",
    "axes.linewidth": 1.0,
})


# ---------------------------------------------------------------- loading
def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def tool_augment_domains():
    """[(label, n_units, unit, curves[version][method] -> (units x rounds), A-row dict)]"""
    doms = []
    g = _load(os.path.join(TA, "tool_augment_summary.json"))
    if g:
        names = sorted(g)
        key = {"v1": "(1)", "notools": "(1)+(2) notools", "tools": "(1)+(2) tools"}
        cur = {v: {m: np.array([g[n]["B"][k][m] for n in names])
                   for m in g[names[0]]["B"]["(1)"]} for v, k in key.items()}
        prec = {"v1": [g[n]["A"]["p1_precision"] for n in names],
                "notools": [g[n]["A"]["arms"]["notools"]["p2_precision"] for n in names],
                "tools": [g[n]["A"]["arms"]["tools"]["p2_precision"] for n in names],
                "bo_next": [g[n]["A"]["bo_next_hits_128"] / 128 for n in names],
                "random": [g[n]["A"]["random_hits_128"] / 128 for n in names]}
        cost = {a: (np.mean([g[n]["A"]["arms"][a]["tool_calls_mean"] for n in names]),
                    np.mean([g[n]["A"]["arms"][a]["tokens_mean"] for n in names]))
                for a in ("notools", "tools")}
        doms.append(dict(label="Gene perturbation", short="gene", n=len(names), unit="screens",
                         curves=cur, prec=prec, rho=None, cost=cost,
                         metric="hit rate of the next list (B=128)"))
    else:
        print("skip gene: no tool_augment_summary.json")

    for fname, label, short in [
            (os.path.join(TA, "protein_matched_summary.json"), "Protein variant effects", "protein"),
            (os.path.join(TA, "antibody_summary.json"), "Antibody developability", "antibody"),
            (os.path.join(TA, "antibody_fullseq_summary.json"),
             "Antibody (full VH/VL)", "antibody (full VH/VL)"),
            (os.path.join(LC, "lcbench_tool_augment_summary.json"), "AutoML / LCBench", "LCBench")]:
        d = _load(fname)
        if not d:
            print(f"skip {short}: no {os.path.basename(fname)}")
            continue
        names = sorted(d["A"])
        if "B_curves" not in d:
            print(f"skip {short} curves: {os.path.basename(fname)} predates B_curves "
                  "(re-run evaluate_dense.py); tables use its round-10 numbers")
        src = d.get("B_curves")
        key = {"v1": "(1)", "notools": "(2) notools", "tools": "(2) tools"}
        methods = list(d["B"][names[0]]["(1)"])
        if src:
            cur = {v: {m: np.array([src[n][k][m] for n in names]) for m in methods}
                   for v, k in key.items()}
        else:   # round-10 only: a (units x 1) array keeps the table code identical
            cur = {v: {m: np.array([[d["B"][n][k][m]] for n in names]) for m in methods}
                   for v, k in key.items()}
        A = d["A"]
        prec = {"v1": [A[n]["prec_1"] for n in names],
                "notools": [A[n]["arms"]["notools"]["prec_2"] for n in names],
                "tools": [A[n]["arms"]["tools"]["prec_2"] for n in names],
                "bo_next": [A[n]["prec_bo_next"] for n in names],
                "random": [A[n]["prec_random"] for n in names]}
        if "prec_esm" in A[names[0]]:
            prec["esm"] = [A[n]["prec_esm"] for n in names]
        rho = {"v1": [A[n]["rho_1"] for n in names],
               "notools": [A[n]["arms"]["notools"]["rho_2"] for n in names],
               "tools": [A[n]["arms"]["tools"]["rho_2"] for n in names]}
        if "rho_esm" in A[names[0]]:
            rho["esm"] = [A[n]["rho_esm"] for n in names]
        cost = {a: (np.mean([A[n]["arms"][a]["tool_calls_mean"] for n in names]),
                    np.mean([A[n]["arms"][a]["tokens_mean"] for n in names]))
                for a in ("notools", "tools")}
        doms.append(dict(label=label, short=short, n=len(names),
                         unit="datasets" if short == "LCBench" else "assays",
                         curves=cur, prec=prec, rho=rho, cost=cost, has_curves=bool(src),
                         metric="precision@batch, untested candidates"))
    return doms


def lcbench_runs():
    runs = []
    for b, frac in [(20, "10%"), (10, "5%")]:
        for adv in (False, True):
            d = _load(os.path.join(LC, f"lcbench__qwen2.5-32b__b{b}{'__adv' if adv else ''}.json"))
            if d is None:
                print(f"skip LCBench b{b}{' adv' if adv else ''}: missing")
                continue
            runs.append(dict(batch=b, frac=frac, adv=adv, d=d))
    return runs


# ---------------------------------------------------------------- figures
def _style(ax, title, ylabel=True):
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, color="#EBEBEB", linewidth=0.8, alpha=0.9)
    ax.set_xlim(0.7, 10.3)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.tick_params(direction="out", length=3.5, width=0.9, labelsize=8.5)
    ax.set_xlabel("experimental round", fontsize=9)
    if ylabel:
        ax.set_ylabel("cumulative hit recall", fontsize=9)


def _line(ax, curves, color, label, ls="-", lw=1.9, ms=3.6, band=True, ci=False):
    """curves: (units x rounds). Plots the mean over units, shaded +/- 1 SEM across units
    (ci=True: 95% t-interval of the mean)."""
    curves = np.atleast_2d(np.asarray(curves, float))
    y = np.nanmean(curves, 0)
    x = np.arange(1, len(y) + 1)
    ax.plot(x, y, color=color, ls=ls, lw=lw, marker="o", ms=ms, label=label, zorder=3)
    n = np.sum(np.isfinite(curves), 0)
    if band and curves.shape[0] > 1:
        sem = np.nanstd(curves, 0, ddof=1) / np.sqrt(n)
        if ci:
            from scipy.stats import t as student_t
            sem = sem * student_t.ppf(0.975, n - 1)
        ax.fill_between(x, y - sem, y + sem, color=color, alpha=0.18 if ci else 0.15, lw=0, zorder=2)


def fig_tool_augment(doms):
    doms = [d for d in doms if d.get("has_curves", True)]
    if not doms:
        print("fig_tool_augment: nothing to plot yet")
        return
    nc = len(doms)
    fig, axes = plt.subplots(2, nc, figsize=(3.1 * nc, 5.9), dpi=300, squeeze=False)
    for j, d in enumerate(doms):
        for i, (meth, rowname) in enumerate([("prior", "prior arm"), ("haribo", "HARIBO")]):
            ax = axes[i, j]
            _line(ax, d["curves"]["v1"]["bo"], GRAY, "pure BO")
            for v, lab, c in VERSIONS:
                _line(ax, d["curves"][v][meth], c, lab,
                      ls="-" if v != "v1" else "-", lw=2.2 if v == "v1" else 1.7)
            _style(ax, f"{d['label']} ({d['n']} {d['unit']})" if i == 0 else "", ylabel=(j == 0))
            if j == 0:
                ax.set_ylabel(f"{rowname}\ncumulative hit recall", fontsize=9)
            if i == 0:
                ax.set_xlabel("")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "fig_tool_augment")


def fig_tool_augment_by_prior(doms):
    """fig_tool_augment_by_prior: one row per prior ((1), (2) no tools, (2) with tools), one column per
    domain; lines = pure BO, prior arm, HARIBO (mean over units, band = 95% CI of the mean)."""
    doms = [d for d in doms if d.get("has_curves", True)]
    if not doms:
        return
    nc = len(doms)
    rows = [("v1", "(1) one-shot prior"), ("notools", "(2) revised, no tools"),
            ("tools", "(2) revised, with tools")]
    lines = [("bo", GRAY, "pure BO", 1.5), ("prior", ORANGE, "prior arm", 1.5),
             ("haribo", BLUE, "HARIBO", 1.8)]
    fig, axes = plt.subplots(3, nc, figsize=(3.1 * nc, 8.4), dpi=300, squeeze=False)
    for j, d in enumerate(doms):
        for i, (v, rowname) in enumerate(rows):
            ax = axes[i, j]
            for m, c, lab, lw in lines:
                _line(ax, d["curves"][v][m], c, lab, lw=lw, ms=3.0, ci=True)
            _style(ax, f"{d['label']} ({d['n']} {d['unit']})" if i == 0 else "", ylabel=False)
            if j == 0:
                ax.set_ylabel(f"{rowname}\ncumulative hit recall", fontsize=9)
            if i < 2:
                ax.set_xlabel("")
        # same y range within a column so the three priors compare directly
        lo = min(axes[i, j].get_ylim()[0] for i in range(3))
        hi = max(axes[i, j].get_ylim()[1] for i in range(3))
        for i in range(3):
            axes[i, j].set_ylim(lo, hi)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    _save(fig, "fig_tool_augment_by_prior")


def fig_lcbench(runs):
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(3.1 * len(runs), 3.4), dpi=300, squeeze=False)
    spec = [("bo", GRAY, "pure BO"), ("prior", LIGHT, "prior only"), ("pibo", ORANGE, "πBO"),
            ("bopro", PURPLE, "BOPrO"), ("haribo", BLUE, "HARIBO (1 round)"),
            ("agent", GREEN, "Qwen agent (10 rounds)")]
    for j, r in enumerate(runs):
        ax = axes[0, j]
        pt = r["d"]["per_task"]
        tasks = sorted(pt)
        for meth, c, lab in spec:
            if meth not in pt[tasks[0]]:
                continue
            curves = np.array([pt[t][meth]["recall"] if isinstance(pt[t][meth], dict)
                               else pt[t][meth] for t in tasks], float)
            _line(ax, curves, c, lab, lw=2.2 if meth == "haribo" else 1.7)
        _style(ax, f"batch {r['batch']} ({r['frac']} of pool), "
                   f"{'flipped prior' if r['adv'] else 'Qwen prior'}", ylabel=(j == 0))
    handles, labels = {}, {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=6, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"AutoML: LCBench ({len(tasks)} datasets, 2000 configurations each)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "fig_lcbench")


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"wrote figures/{name}.png/.pdf")


# ---------------------------------------------------------------- tables
def _p(a, b):
    d = np.round(np.asarray(a, float) - np.asarray(b, float), 12)
    d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) > 1 and np.any(d != 0) else 1.0


def _cell(v, base=None, best=False, tex=False, fmt="{:.3f}"):
    s = fmt.format(np.nanmean(v))
    if best:
        s = f"\\textbf{{{s}}}" if tex else f"**{s}**"
    if base is not None and not tex:
        s += f" ({np.nanmean(v) - np.nanmean(base):+.3f}, p={_p(v, base):.0e})"
    return s


def tables(doms, runs):
    md, tex = [], []
    # T1 closed loop
    md += ["## T1. Closed loop after a prior revision: recall@R10 (20 seeds)", "",
           "Columns (2) are paired against (1) on the same units: (difference, Wilcoxon p). "
           "Gene: (2) = union (1)+(2), loop from scratch; dense domains: round one pinned to the "
           "batch the revision saw (`run_curve_fixed`).", "",
           "| domain | n | pure BO | prior (1) | prior (2) no tools | prior (2) tools | "
           "HARIBO (1) | HARIBO (2) no tools | HARIBO (2) tools |", "|---" * 9 + "|"]
    tex += [r"\begin{tabular}{lrcccccc}", r"\toprule",
            r" & & & \multicolumn{3}{c}{prior arm} & \multicolumn{3}{c}{\textsc{Haribo}} \\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
            r"domain & $n$ & pure BO & (1) & (2) & (2)+tools & (1) & (2) & (2)+tools \\",
            r"\midrule"]
    for d in doms:
        fin = {v: {m: d["curves"][v][m][:, -1] for m in ("bo", "prior", "haribo")}
               for v in ("v1", "notools", "tools")}
        row = [fin["v1"]["bo"]] + [fin[v]["prior"] for v in ("v1", "notools", "tools")] + \
              [fin[v]["haribo"] for v in ("v1", "notools", "tools")]
        best = int(np.argmax([np.mean(r) for r in row]))
        md_cells = [_cell(row[0], best=best == 0)]
        for k in range(1, 7):
            base = None if k in (1, 4) else row[1 if k < 4 else 4]
            md_cells.append(_cell(row[k], base, best=best == k))
        md.append(f"| {d['short']} | {d['n']} | " + " | ".join(md_cells) + " |")
        tex.append(f"{d['short']} & {d['n']} & " +
                   " & ".join(_cell(r, best=best == k, tex=True) for k, r in enumerate(row)) +
                   r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", ""]

    # T2 next-batch quality
    md += ["", "## T2. Quality of the revised prior (untested candidates only)", "",
           "Gene: hit rate of the 128-gene list; dense domains: precision of the top batch "
           "and Spearman rho. (2) paired against (1). Tool calls / tokens per revision.", "",
           "| domain | metric | (1) | (2) no tools | (2) tools | ESM2 | BO-next | random | "
           "tool calls | tokens (no tools / tools) |", "|---" * 10 + "|"]
    tex += [r"\begin{tabular}{llcccccc}", r"\toprule",
            r"domain & metric & (1) & (2) & (2)+tools & ESM2 & BO-next & random \\", r"\midrule"]
    for d in doms:
        for mname, src in [("precision", d["prec"]), ("Spearman ρ", d["rho"])]:
            if src is None:
                continue
            cells = [_cell(src["v1"], fmt="{:+.3f}" if "ρ" in mname else "{:.3f}")]
            texc = [cells[0]]
            for a in ("notools", "tools"):
                cells.append(_cell(src[a], src["v1"]))
                texc.append(_cell(src[a], tex=True))
            for k in ("esm", "bo_next", "random"):
                c = _cell(src[k]) if k in src else "–"
                cells.append(c)
                texc.append(c.replace("–", "--"))
            calls = f"{d['cost']['tools'][0]:.1f}" if mname == "precision" else ""
            toks = (f"{d['cost']['notools'][1] / 1e3:.0f}k / {d['cost']['tools'][1] / 1e3:.0f}k"
                    if mname == "precision" else "")
            md.append(f"| {d['short']} | {mname} | " + " | ".join(cells) + f" | {calls} | {toks} |")
            tex_m = mname.replace("ρ", r"$\rho$")
            tex.append(f"{d['short']} & {tex_m} & " + " & ".join(texc) +
                       r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", ""]

    # T3 LCBench
    if runs:
        meths = ["random", "bo", "prior", "blend", "pibo", "bopro", "lgbo", "lam_learned",
                 "haribo", "agent"]
        heads = ["random", "pure BO", "prior", "fixed blend", "πBO", "BOPrO", "LGBO", "λ-learned",
                 "HARIBO", "agent"]
        md += ["", "## T3. LCBench (30 datasets): recall@R10, 20 seeds", "",
               "| budget | prior | corr(π,y) | " + " | ".join(heads) + " | mean w_π |",
               "|---" * (len(heads) + 4) + "|"]
        tex += [r"\begin{tabular}{llc" + "c" * len(heads) + "c}", r"\toprule",
                "budget & prior & corr$(\\pi,y)$ & " +
                " & ".join(h.replace("π", r"$\pi$").replace("λ", r"$\lambda$")
                           .replace("HARIBO", r"\textsc{Haribo}") for h in heads) +
                r" & $\bar w_\pi$ \\", r"\midrule"]
        for r in runs:
            pt = r["d"]["per_task"]
            tasks = sorted(pt)
            fin = {}
            for m in meths:
                if m in pt[tasks[0]]:
                    v = pt[tasks[0]][m]
                    fin[m] = [(pt[t][m]["recall"] if isinstance(v, dict) else pt[t][m])[-1]
                              for t in tasks]
            best = max(fin, key=lambda m: np.mean(fin[m]))
            corr = np.mean([pt[t]["corr_prior_y"] for t in tasks])
            wpi = np.mean(list(r["d"]["w_pi_mean_per_task"].values()))
            pname = "flipped" if r["adv"] else "Qwen"
            cells = [(_cell(fin[m], best=m == best), _cell(fin[m], best=m == best, tex=True))
                     if m in fin else ("–", "--") for m in meths]
            md.append(f"| {r['frac']} (B={r['batch']}) | {pname} | {corr:+.2f} | " +
                      " | ".join(c[0] for c in cells) + f" | {wpi:+.2f} |")
            tex.append(f"{r['frac']} & {pname} & ${corr:+.2f}$ & " +
                       " & ".join(c[1] for c in cells) + f" & ${wpi:+.2f}$ \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", ""]

    open(os.path.join(OUT, "tables.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(OUT, "tables.tex"), "w").write("\n".join(tex).replace("%", r"\%") + "\n")
    print("wrote figures/tables.md, figures/tables.tex")
    print("\n".join(md))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    doms = tool_augment_domains()
    runs = lcbench_runs()
    fig_tool_augment(doms)
    fig_lcbench(runs)
    tables(doms, runs)
