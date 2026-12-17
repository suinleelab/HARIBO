"""Score the revisions from revise.py (CPU only).

A. Did the revision fix the prior?   hits among (1) vs hits among the revised (2), per arm,
   against two references that see the same feedback:
     random    expected hits of 128 random untested genes
     BO-next   ridge on the STRING features fitted to the (1) measurements -> top 128 untested
   plus tool usage, how much of (2) was copied from tool outputs, and the cost per revision.
B. Does a refreshed prior help HARIBO?  10-round closed loop, 20 seeds, with prior
     (1)            the paper's frozen one-shot prior
     (1)+(2)        nominated in (1) or in a revision (union indicator)
   for bo / prior / pibo / lgbo / haribo, averaged over the revision repeats.

Writes results/tool_augment_summary.json and results/tool_augment_report.md
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
from haribo.data import load_task, zs  # noqa: E402
from haribo.loop import run_curve  # noqa: E402
from haribo.surrogate import ridge_predict  # noqa: E402

ROOT = os.path.join(HERE, "hroot")
METHODS = ["bo", "prior", "pibo", "lgbo", "haribo"]
SEEDS = range(20)


def indicator(task, genes):
    s = set(genes)
    return np.array([n in s for n in task.names], np.float32)


def part_a(task, recs):
    idx = {n: i for i, n in enumerate(task.names)}
    p1 = [idx[g] for g in recs[0]["rounds"][0] if g in idx]
    h1 = int(task.is_hit[p1].sum())
    untested = np.setdiff1d(np.arange(task.n), p1)
    rate = task.is_hit[untested].mean()
    bo = untested[np.argsort(-ridge_predict(task.Xp, task.y, np.array(p1), untested))[:128]]
    row = {"n": task.n, "n_hit": task.n_hit, "p1_size": len(p1), "p1_hits": h1,
           "p1_precision": h1 / max(1, len(p1)), "random_hits_128": float(128 * rate),
           "bo_next_hits_128": int(task.is_hit[bo].sum()), "arms": {}}
    by_arm = {}
    for r in recs:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in sorted(by_arm.items()):
        hits, sizes, copied, ncalls, req, tok, kinds = [], [], [], [], [], [], {}
        for r in rs:
            p2 = [idx[g] for g in r["rounds"][1] if g in idx and g not in set(r["rounds"][0])]
            hits.append(int(task.is_hit[p2].sum()))
            sizes.append(len(p2))
            seen = set()
            for c in r["tool_calls"]:
                kinds[c["tool"]] = kinds.get(c["tool"], 0) + 1
                seen.update(x.strip() for x in str(c["result"]).replace(";", ",").split(","))
            copied.append(len(set(r["rounds"][1]) & seen) / max(1, len(r["rounds"][1])))
            ncalls.append(len(r["tool_calls"]))
            req.append(r["usage"]["requests"])
            tok.append(r["usage"]["input_tokens"] + r["usage"]["output_tokens"])
        row["arms"][arm] = {
            "reps": len(rs), "p2_size": float(np.mean(sizes)),
            "p2_hits_mean": float(np.mean(hits)), "p2_hits_sd": float(np.std(hits, ddof=1)) if len(hits) > 1 else 0.0,
            "p2_hits_all": hits, "p2_precision": float(np.mean(hits) / max(1, np.mean(sizes))),
            "tool_calls_mean": float(np.mean(ncalls)),
            "tool_calls_by_kind": {k: v / len(rs) for k, v in kinds.items()},
            "frac_genes_from_tool_output": float(np.mean(copied)),
            "requests_mean": float(np.mean(req)), "tokens_mean": float(np.mean(tok))}
    return row


def part_b(task, recs):
    p1 = indicator(task, recs[0]["rounds"][0])
    out = {"(1)": {m: np.mean([run_curve(task.Xp, zs(p1), task.y, task.is_hit, m, task.batch,
                                         seed=s, n_hit=task.n_hit)
                               for s in SEEDS], axis=0).tolist() for m in METHODS}}
    by_arm = {}
    for r in recs:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in sorted(by_arm.items()):
        curves = {m: [] for m in METHODS}
        for r in rs:
            pi = zs(np.maximum(p1, indicator(task, r["rounds"][1])))
            for m in METHODS:
                curves[m].append(np.mean([run_curve(task.Xp, pi, task.y, task.is_hit, m, task.batch,
                                                    seed=s, n_hit=task.n_hit) for s in SEEDS], axis=0))
        out[f"(1)+(2) {arm}"] = {m: np.mean(v, axis=0).tolist() for m, v in curves.items()}
    return out


def main():
    files = sorted(glob.glob(os.path.join(HERE, "results", "revisions", "*", "*.json")))
    recs = [json.load(open(f)) for f in files]
    screens = sorted({r["screen"] for r in recs})
    summary = {}
    md = ["# Tool-augmented revision of the Qwen2.5-32B gene prior\n",
          "(1) = paper's one-shot prior (BDA round one, no tools). (2) = 128 new genes proposed after "
          "seeing the measured scores of every gene in (1). Hits = topmovers minus CEGv2 essentials.\n"]
    for s in screens:
        task = load_task("gene", s, ROOT)
        rs = [r for r in recs if r["screen"] == s]
        a = part_a(task, rs)
        b = part_b(task, rs)
        summary[s] = {"A": a, "B": b}
        md += [f"\n## {s}  (pool {a['n']}, hits {a['n_hit']})\n",
               "| answer | genes | hits | precision |", "|---|---|---|---|",
               f"| (1) one-shot prior | {a['p1_size']} | {a['p1_hits']} | {a['p1_precision']:.3f} |"]
        for arm, v in a["arms"].items():
            md.append(f"| (2) revised, {arm} ({v['reps']} reps) | {v['p2_size']:.0f} | "
                      f"{v['p2_hits_mean']:.1f} ± {v['p2_hits_sd']:.1f} | {v['p2_precision']:.3f} |")
        md += [f"| random 128 untested | 128 | {a['random_hits_128']:.1f} | {a['random_hits_128'] / 128:.3f} |",
               f"| BO-next (ridge on STRING, same data) | 128 | {a['bo_next_hits_128']} | {a['bo_next_hits_128'] / 128:.3f} |", ""]
        for arm, v in a["arms"].items():
            md.append(f"- {arm}: {v['tool_calls_mean']:.1f} tool calls/revision {v['tool_calls_by_kind']}, "
                      f"{100 * v['frac_genes_from_tool_output']:.0f}% of (2) appeared in a tool output, "
                      f"{v['requests_mean']:.1f} requests, {v['tokens_mean'] / 1e3:.1f}k tokens per revision")
        md += ["", "Closed loop, recall after 10 rounds (20 seeds; revision repeats averaged):", "",
               "| prior | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
        for k, v in b.items():
            md.append(f"| {k} | " + " | ".join(f"{v[m][-1]:.3f}" for m in METHODS) + " |")
    json.dump(summary, open(os.path.join(HERE, "results", "tool_augment_summary.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", "tool_augment_report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
