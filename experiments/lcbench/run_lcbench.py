"""HARIBO + baselines on LCBench (CPU). Same surrogate / loop / scoring code as the paper
(haribo.methods.score); this file only adds a random arm, simple regret and the learned w_pi.

Settings  prior = Qwen2.5-32B one-shot prior (llm_lcbench.py prior)
          --adversarial flips its sign (the -ESM stress test, here -LLM)
          --batch 20 (10% of the pool over 10 rounds) or 10 (5%)
Metrics   top-5% recall after 10 rounds (paper metric); normalized simple regret
          (y_max - best found) / (y_max - y_median); HARIBO's w_pi after the last round.
Replication unit: dataset (20 seeds each); paired Wilcoxon vs BO from haribo.stats.
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from haribo.data import list_tasks, load_prior, load_task  # noqa: E402
from haribo.methods import score  # noqa: E402
from haribo.stats import format_table, summarize  # noqa: E402
from haribo.surrogate import haribo_fit  # noqa: E402

ROOT = os.path.join(HERE, "hroot")
METHODS = ["random", "bo", "prior", "blend", "pibo", "bopro", "lgbo", "lam_learned", "haribo"]


def curve(task, prior, method, batch, rounds, seed):
    rng = np.random.default_rng(seed)
    y, hit = task.y, task.is_hit
    ymax, ymed = y.max(), np.median(y)
    sel = np.zeros(task.n, bool)
    rec, reg, gamma = [], [], None
    for r in range(rounds):
        cand, obs = np.where(~sel)[0], np.where(sel)[0]
        if method == "random":
            s = rng.normal(0, 1, len(cand))
        else:
            s = score(method, task.Xp, prior, obs, cand, y, rng, batch, r, rounds)
        sel[cand[np.argsort(s + rng.normal(0, 1e-9, len(cand)))[::-1][:batch]]] = True
        rec.append(float(hit[sel].sum()) / task.n_hit)
        reg.append(float((ymax - y[sel].max()) / (ymax - ymed + 1e-9)))
    if method == "haribo":
        obs = np.where(sel)[0]
        gamma = haribo_fit(task.Xp, prior, obs, obs[:1], y)[1]
    return rec, reg, gamma


def agent_curves(task, model, batch_ok):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "agents", "lcbench", model, f"{task.name}__s*.json"))):
        a = json.load(open(f))
        taken, rec, reg = set(), [], []
        for b in a["rounds"]:
            taken.update(b)
            idx = list(taken)
            rec.append(float(task.is_hit[idx].sum()) / task.n_hit)
            reg.append(float((task.y.max() - task.y[idx].max()) / (task.y.max() - np.median(task.y) + 1e-9)))
        out.append((rec, reg, sum(a["random_filled"])))
    return out if (out and batch_ok) else []


def one(args):
    name, a = args
    t = load_task("lcbench", name, ROOT)
    try:
        pi = load_prior(t, a.prior, ROOT, adversarial=a.adversarial)
    except FileNotFoundError:
        return None
    res = {"corr_prior_y": float(np.corrcoef(pi, t.y)[0, 1]) if pi.std() > 0 else 0.0}
    for m in a.methods:
        cs = [curve(t, pi, m, a.batch, a.rounds, s) for s in range(a.seeds)]
        res[m] = {"recall": np.mean([c[0] for c in cs], axis=0).tolist(),
                  "regret": np.mean([c[1] for c in cs], axis=0).tolist()}
        if m == "haribo":
            res[m]["w_pi"] = [c[2] for c in cs]
    ag = agent_curves(t, a.prior, a.batch == 20 and not a.adversarial)
    if ag:
        res["agent"] = {"recall": np.mean([x[0] for x in ag], axis=0).tolist(),
                        "regret": np.mean([x[1] for x in ag], axis=0).tolist(),
                        "reps": len(ag), "random_filled": [x[2] for x in ag]}
    return name, res


def main(a):
    names = list_tasks("lcbench", ROOT)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = [r for r in ex.map(one, [(n, a) for n in names]) if r is not None]
    per = dict(res)
    cols = list(a.methods) + (["agent"] if any("agent" in v for v in per.values()) else [])
    sub = [n for n in per if all(c in per[n] for c in cols)]
    tag = f"lcbench__{a.prior}__b{a.batch}" + ("__adv" if a.adversarial else "")
    out = {"config": vars(a), "per_task": per, "tasks": sub}
    lines = []
    for metric in ("recall", "regret"):
        s = summarize({c: [per[n][c][metric][-1] for n in sub] for c in cols})
        out[f"summary_{metric}"] = s
        lines.append(format_table(f"{tag} | {metric} after {a.rounds} rounds", s, cols).replace("recall", metric))
    w = [np.mean(per[n]["haribo"]["w_pi"]) for n in sub if "haribo" in per[n]]
    out["w_pi_mean_per_task"] = dict(zip(sub, map(float, w)))
    lines.append(f"\n  HARIBO w_pi after round {a.rounds}: mean {np.mean(w):+.3f}, "
                 f">0 on {np.mean(np.array(w) > 0):.0%} of {len(w)} datasets; "
                 f"corr(prior, y) mean {np.mean([per[n]['corr_prior_y'] for n in sub]):+.3f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", f"{tag}.json"), "w"), indent=1)
    txt = "\n".join(lines)
    open(os.path.join(HERE, "results", f"{tag}.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", default="qwen2.5-32b")
    ap.add_argument("--adversarial", action="store_true")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--jobs", type=int, default=30)
    a = ap.parse_args()
    a.methods = a.methods.split(",")
    main(a)
