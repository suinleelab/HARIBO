"""Curves and figures for the per-round agent tool ablation (CPU only).

    python experiments/agent_ablation/evaluate.py            # whatever runs exist; arms missing a task are skipped

Agent recall = haribo.data.agent_curve (cumulative hits of the pool indices proposed so far /
hits in the pool), averaged over seeds per task, then over tasks. References on the same tasks:
HARIBO with the Qwen2.5-32B one-shot prior and pure BO (scripts/run_benchmark.py, 20 seeds;
LCBench: experiments/lcbench/results/lcbench__qwen2.5-32b__b20.json).

Writes results/summary_<domain>.json, results/source_data.csv and figures/ (7.2 in wide, 5-7 pt):
  fig_agent_tools_overview.*   4 domains: HARIBO, BO, agent no tools / all tools / tool groups
  fig_agent_tools_<domain>.*   a: every arm per round; b: tool calls per run, by tool
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(EXP)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import agents as A  # noqa: E402
from haribo.data import load_task  # noqa: E402

RUNS = os.environ.get("AGENT_ABL_RUNS") or os.path.join(HERE, "runs")
RES = os.environ.get("AGENT_ABL_RES") or os.path.join(HERE, "results")
FIG = os.path.join(RES, "figures")
PY = sys.executable
DOMAINS = [("gene", "Gene perturbation", "screens"), ("protein_matched", "Protein variant effects", "assays"),
           ("antibody", "Antibody developability", "assays"), ("lcbench", "AutoML (LCBench)", "datasets")]
SHORT = {"gene": "Gene", "protein_matched": "Protein", "antibody": "Antibody", "lcbench": "LCBench"}
LCB_REF = os.path.join(EXP, "lcbench", "results", "lcbench__qwen2.5-32b__b20.json")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 6, "axes.titlesize": 7,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False,
})
C_HARIBO, C_BO, C_NONE, C_ALL, C_GDOM, C_GSTAT = "#3A78B5", "#8A8A8A", "#4E9A3E", "#C0392B", "#00624A", "#882255"
SINGLE = ["#E69F00", "#56B4E9", "#8C6D31", "#7B5EA7", "#CC79A7", "#D55E00"]
CMAP = LinearSegmentedColormap.from_list("calls", ["#FFFFFF", "#C6DBEF", "#4A90C2", "#08306B"])


def label(arm):
    if arm == "notools":
        return "Agent, no tools"
    if arm == "tools":
        return "Agent, all tools"
    if arm == "group_domain":
        return "Agent, domain tools"
    if arm == "group_stat":
        return "Agent, statistical tools (FN+MR)"
    return "Agent, " + arm[5:].replace("_", " ").replace("esm", "ESM") + " only"


def style(arm, domain):
    fixed = {"notools": (C_NONE, 1.3, None, "o"), "tools": (C_ALL, 1.3, None, "s"),
             "group_domain": (C_GDOM, 0.9, (3, 1.5), "^"), "group_stat": (C_GSTAT, 0.9, (3, 1.5), "v")}
    if arm in fixed:
        return fixed[arm]
    singles = [x for x in A.arms_for(domain) if x.startswith("only_")]
    return SINGLE[singles.index(arm) % len(SINGLE)], 0.75, None, "D"


def curve_of(task, rec, R=10):
    taken, out = set(), []
    for b in rec["rounds"][:R]:
        taken.update(int(i) for i in b)
        out.append(float(task.is_hit[list(taken)].sum()) / task.n_hit if taken else 0.0)
    while len(out) < R:
        out.append(out[-1] if out else 0.0)
    return out


def load_domain(domain):
    """{arm: {task: mean curve over seeds}}, calls {arm: {tool: mean calls per run}}, tokens."""
    cur, calls, toks = {}, {}, {}
    tasks = {}
    for arm in A.arms_for(domain):
        files = sorted(glob.glob(os.path.join(RUNS, domain, arm, "*.json")))
        per, cl, tk = {}, {}, []
        for f in files:
            rec = json.load(open(f))
            t = rec["task"]
            if t not in tasks:
                tasks[t] = load_task("lcbench", t, os.path.join(EXP, "lcbench", "hroot")) \
                    if domain == "lcbench" else load_task(domain, t)
            per.setdefault(t, []).append(curve_of(tasks[t], rec))
            for c in (x for r in rec["tool_calls"] for x in r):
                cl[c["tool"]] = cl.get(c["tool"], 0) + 1
            tk.append(rec["usage"].get("input_tokens", 0) + rec["usage"].get("output_tokens", 0))
        if per:
            cur[arm] = {t: np.mean(v, axis=0) for t, v in per.items()}
            calls[arm] = {k: v / len(files) for k, v in cl.items()}
            toks[arm] = float(np.mean(tk))
    return cur, calls, toks


def references(domain, tasks):
    """HARIBO and BO curves on `tasks` (Qwen prior)."""
    if domain == "lcbench":
        pt = json.load(open(LCB_REF))["per_task"]
        rec = lambda v: v["recall"] if isinstance(v, dict) else v                # noqa: E731
        return {m: {t: np.asarray(rec(pt[t][m]), float) for t in tasks if t in pt} for m in ("haribo", "bo")}
    out = os.path.join(RES, f"ref_{domain}.json")
    have = set(json.load(open(out))["per_task"]) if os.path.exists(out) else set()
    if not set(tasks) <= have:
        subprocess.run([PY, os.path.join(REPO, "scripts", "run_benchmark.py"), "--domain", domain,
                        "--prior", "qwen2.5-32b", "--methods", "bo,haribo", "--tasks", ",".join(sorted(tasks)),
                        "--jobs", "16", "--out", out], check=True, cwd=REPO, stdout=subprocess.DEVNULL)
    pt = json.load(open(out))["per_task"]
    return {m: {t: np.asarray(pt[t][m], float) for t in tasks if t in pt} for m in ("haribo", "bo")}


def common_tasks(cur, arms):
    s = None
    for a in arms:
        s = set(cur[a]) if s is None else s & set(cur[a])
    return sorted(s or [])


def mean_curve(d, tasks):
    return np.mean([d[t] for t in tasks], axis=0)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    base = os.path.join(FIG, name)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 300}),
                    ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(f"{base}.{ext}", **kw)
    plt.close(fig)
    print("wrote", os.path.relpath(base, REPO))


def plot_line(ax, x, y, color, lw, ds, marker, z=3):
    kw = dict(dashes=ds) if ds else {}
    ax.plot(x, y, color=color, lw=lw, marker=marker, ms=2.2 if lw > 1 else 1.8, mec="white", mew=0.3,
            zorder=z, **kw)


def axes_style(ax, title):
    ax.set_title(title, fontweight="bold", pad=3)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#EBEBEB", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Experimental round", labelpad=1.5)


def overview(data):
    W, H = 7.2, 2.25
    fig = plt.figure(figsize=(W, H))
    left, right, gap, bottom, h = 0.42, 0.08, 0.30, 0.62, 1.32
    pw = (W - left - right - 3 * gap) / 4
    keys = ["haribo", "bo", "notools", "tools", "group_domain", "group_stat"]
    x = np.arange(1, 11)
    for i, (dom, title, unit) in enumerate(DOMAINS):
        ax = fig.add_axes([(left + i * (pw + gap)) / W, bottom / H, pw / W, h / H])
        if dom not in data:
            ax.set_axis_off()
            continue
        cur, ref, tasks = data[dom]["cur"], data[dom]["ref"], data[dom]["tasks"]
        plot_line(ax, x, mean_curve(ref["bo"], tasks), C_BO, 1.2, None, "o")
        plot_line(ax, x, mean_curve(ref["haribo"], tasks), C_HARIBO, 1.5, None, "o", z=5)
        for arm in keys[2:]:
            if arm in cur:
                c, lw, ds, mk = style(arm, dom)
                plot_line(ax, x, mean_curve(cur[arm], tasks), c, lw, ds, mk)
        axes_style(ax, f"{SHORT[dom]} ({len(tasks)} {unit})")
        ax.text(-0.20 if i == 0 else -0.14, 1.05, "abcd"[i], transform=ax.transAxes, fontsize=7,
                fontweight="bold", ha="right", va="bottom")
        if i == 0:
            ax.set_ylabel("Cumulative hit recall", labelpad=2)
    hs = [Line2D([], [], color=C_HARIBO, lw=1.5, marker="o", ms=2.6, mec="white", mew=0.3),
          Line2D([], [], color=C_BO, lw=1.2, marker="o", ms=2.6, mec="white", mew=0.3)]
    ls = ["HARIBO (1 LLM query, Qwen prior)", "Pure BO"]
    for arm in keys[2:]:
        c, lw, ds, mk = style(arm, "gene")
        hs.append(Line2D([], [], color=c, lw=lw, marker=mk, ms=2.6, mec="white", mew=0.3,
                         **({"dashes": ds} if ds else {})))
        ls.append(label(arm) + (" (10 rounds)" if arm in ("notools", "tools") else ""))
    fig.legend(hs, ls, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.4, handletextpad=0.5)
    save(fig, "fig_agent_tools_overview")


def detail(dom, title, unit, d):
    cur, ref, tasks, calls, toks = d["cur"], d["ref"], d["tasks"], d["calls"], d["toks"]
    arms = [a for a in A.arms_for(dom) if a in cur]
    tools = A.tool_names(dom)
    n = len(arms)
    W, row_h = 7.2, 0.17
    plot_h = max(1.7, (n + 2.3) * row_h)
    top, bot = 0.40, 0.34
    H = top + plot_h + bot
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.42 / W, bot / H, 2.55 / W, plot_h / H])
    x = np.arange(1, 11)
    plot_line(ax, x, mean_curve(ref["bo"], tasks), C_BO, 1.2, None, "o")
    plot_line(ax, x, mean_curve(ref["haribo"], tasks), C_HARIBO, 1.5, None, "o", z=5)
    for arm in arms:
        c, lw, ds, mk = style(arm, dom)
        plot_line(ax, x, mean_curve(cur[arm], tasks), c, lw, ds, mk)
    axes_style(ax, "")
    ax.set_ylabel("Cumulative hit recall", labelpad=2)
    # b: key (doubles as legend of a), calls per run by tool, total calls | tokens
    key_l, key_w, tot_w = 3.25, 1.30, 0.62
    heat_l = key_l + key_w
    heat_w = W - heat_l - tot_w - 0.16
    kh = (n + 2) * row_h
    y0 = (bot + plot_h - kh) / H
    ak = fig.add_axes([key_l / W, y0, key_w / W, kh / H])
    ah = fig.add_axes([heat_l / W, (bot + plot_h - n * row_h) / H, heat_w / W, n * row_h / H])
    at = fig.add_axes([(heat_l + heat_w + 0.10) / W, (bot + plot_h - n * row_h) / H, tot_w / W, n * row_h / H])
    ak.set_xlim(0, 1)
    ak.set_ylim(n + 2 - 0.5, -0.5)
    ak.axis("off")
    rows = [(label(a), *style(a, dom)) for a in arms] + \
           [("HARIBO (1 LLM query)", C_HARIBO, 1.5, None, "o"), ("Pure BO", C_BO, 1.2, None, "o")]
    for i, (lab, c, lw, ds, mk) in enumerate(rows):
        kw = dict(dashes=ds) if ds else {}
        ak.plot([0.02, 0.15], [i, i], color=c, lw=max(lw, 0.9), **kw)
        ak.plot([0.085], [i], marker=mk, ms=2.4, color=c, mec="white", mew=0.3)
        ak.text(0.19, i, lab.replace("Agent, ", ""), va="center", fontsize=5.5,
                fontweight="bold" if i >= n or lab.endswith(("no tools", "all tools")) else "normal")
    M = np.array([[calls[a].get(t, 0.0) for t in tools] for a in arms])
    vmax = max(1.0, float(M.max()))
    ah.pcolormesh(np.arange(len(tools) + 1) - 0.5, np.arange(n + 1) - 0.5, M, cmap=CMAP, vmin=0,
                  vmax=vmax, edgecolors="white", linewidth=0.6)
    ah.set_xlim(-0.5, len(tools) - 0.5)
    ah.set_ylim(n - 0.5, -0.5)
    from tools_lib import arm_tools
    for i, a in enumerate(arms):
        offered = arm_tools(a, tools)
        for j, t in enumerate(tools):
            v = M[i, j]
            s = "–" if t not in offered else ("0" if v == 0 else (f"{v:.1f}" if v < 99.5 else f"{v:.0f}"))
            ah.text(j, i, s, ha="center", va="center", fontsize=5,
                    color="#9E9E9E" if t not in offered else ("white" if v > 0.55 * vmax else "#1A1A1A"))
    ah.set_xticks(range(len(tools)))
    ah.set_xticklabels([t.replace(" ", "\n", 1) for t in tools], fontsize=5, linespacing=0.95)
    ah.xaxis.tick_top()
    ah.tick_params(axis="x", length=0, pad=1.5)
    ah.set_yticks([])
    for s in ah.spines.values():
        s.set_visible(False)
    ah.set_xlabel("Tool calls per run (10 rounds)", labelpad=2)
    tot = M.sum(1)
    for i, a in enumerate(arms):
        at.barh(i, tot[i], height=0.62, color=style(a, dom)[0], lw=0)
        at.text(tot[i] + 0.02 * max(tot.max(), 1), i, f"{tot[i]:.0f} | {toks[a] / 1e6:.1f}M", va="center",
                fontsize=5)
    at.set_ylim(n - 0.5, -0.5)
    at.set_xlim(0, max(tot.max(), 1) * 2.2)
    at.set_yticks([])
    at.spines["left"].set_visible(False)
    at.tick_params(axis="x", labelsize=5, length=2, width=0.5, pad=1)
    at.set_xlabel("Calls | tokens", labelpad=2)
    ty = 1 - 0.18 / H
    fig.text(0.004, ty, "a", fontsize=7, fontweight="bold", va="baseline")
    fig.text(0.47 / W, ty, "Agent re-queried every round", fontsize=7, va="baseline")
    fig.text((key_l - 0.10) / W, ty, "b", fontsize=7, fontweight="bold", va="baseline")
    fig.text(key_l / W, ty, "Tool use", fontsize=7, va="baseline")
    fig.text(1 - 0.004, ty, f"{title} · n = {len(tasks)} {unit}", fontsize=6, ha="right", va="baseline",
             color="#404040")
    save(fig, f"fig_agent_tools_{dom}")


def main(a):
    os.makedirs(RES, exist_ok=True)
    data, rows = {}, [["domain", "method", "task", "round", "recall"]]
    for dom, title, unit in DOMAINS:
        if dom not in a.domains.split(","):
            continue
        cur, calls, toks = load_domain(dom)
        if not cur:
            print(f"[{dom}] no runs yet")
            continue
        arms = [x for x in A.arms_for(dom) if x in cur]
        tasks = common_tasks(cur, arms)
        dropped = sorted(set().union(*[set(cur[x]) for x in arms]) - set(tasks))
        if dropped:
            print(f"[{dom}] {len(dropped)} task(s) not finished in every arm, left out of the means")
        ref = references(dom, tasks)
        tasks = [t for t in tasks if t in ref["haribo"]]
        data[dom] = dict(cur=cur, ref=ref, tasks=tasks, calls=calls, toks=toks)
        summ = {"n_tasks": len(tasks), "final": {}, "curves": {}}
        for m, d in [("haribo", ref["haribo"]), ("bo", ref["bo"])] + [(x, cur[x]) for x in arms]:
            c = mean_curve(d, tasks)
            summ["curves"][m] = c.tolist()
            summ["final"][m] = float(c[-1])
            for t in tasks:
                for r, v in enumerate(d[t], 1):
                    rows.append([dom, m, t, r, f"{v:.6g}"])
        summ["calls"], summ["tokens"] = calls, toks
        json.dump(summ, open(os.path.join(RES, f"summary_{dom}.json"), "w"), indent=1)
        print(f"[{dom}] n={len(tasks)}  R10: " + "  ".join(f"{k}={v:.3f}" for k, v in summ["final"].items()))
        detail(dom, title, unit, data[dom])
    with open(os.path.join(RES, "source_data.csv"), "w", newline="") as f:
        csv.writer(f).writerows(rows)
    if data:
        overview(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="gene,protein_matched,antibody,lcbench")
    main(ap.parse_args())
