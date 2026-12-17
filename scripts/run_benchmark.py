"""Run HARIBO and the baselines on one domain with one prior.

  # gene, Qwen2.5-32B agent prior (paper Table 2 row 1)
  python scripts/run_benchmark.py --domain gene --prior qwen2.5-32b
  # protein, ESM2 prior, good and adversarial (paper Table 3)
  python scripts/run_benchmark.py --domain protein --prior esm
  python scripts/run_benchmark.py --domain protein --prior esm --adversarial
  # add the re-querying agent's curve next to the loop methods
  python scripts/run_benchmark.py --domain gene --prior sonnet-5 --agent sonnet-5

Writes results/<domain>__<prior>[__adv].json with per-task curves and the summary table.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haribo.data import (REPO, agent_curve, has_prior, list_tasks, load_agent,  # noqa: E402
                         load_prior, load_task)
from haribo.loop import run_task  # noqa: E402
from haribo.methods import METHODS  # noqa: E402
from haribo.stats import format_table, summarize  # noqa: E402


def one_task(args):
    name, a = args
    t = load_task(a.domain, name, a.root)
    if not t.eligible() or not has_prior(t, a.prior, a.root):
        return None
    pi = load_prior(t, a.prior, a.root, adversarial=a.adversarial)
    seeds = range(a.seed0, a.seed0 + a.seeds)
    out = {"n": t.n, "n_hit": t.n_hit, "batch": t.batch,
           "corr_prior_y": float(np.corrcoef(pi, t.y)[0, 1]) if pi.std() > 0 else 0.0}
    for m in a.methods:
        out[m] = run_task(t, pi, m, seeds=seeds, rounds=a.rounds, c=a.c, alpha=a.alpha).tolist()
    if a.agent:
        rec = load_agent(a.domain, a.agent, name, a.root)
        if rec is not None:
            out["agent"] = agent_curve(t, rec)[:a.rounds]
    return name, out


def main(a):
    names = a.tasks.split(",") if a.tasks else list_tasks(a.domain, a.root)
    jobs = [(n, a) for n in names]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(one_task, jobs))
    else:
        res = [one_task(j) for j in jobs]
    per_task = {k: v for k, v in (r for r in res if r is not None)}
    if not per_task:
        sys.exit(f"no eligible {a.domain} task has prior {a.prior!r} under {a.root or REPO}")
    cols = list(a.methods) + (["agent"] if a.agent else [])
    # the agent column only covers tasks it ran on; summarize it on that subset
    final = {m: [per_task[t][m][-1] for t in per_task] for m in a.methods}
    summary = summarize(final)
    title = f"{a.domain} | prior={a.prior}{' (adversarial)' if a.adversarial else ''}"
    print(format_table(title, summary, list(a.methods)))
    if a.agent:
        sub = [t for t in per_task if "agent" in per_task[t]]
        if sub:
            s2 = summarize({"bo": [per_task[t]["bo"][-1] for t in sub],
                            "haribo": [per_task[t]["haribo"][-1] for t in sub],
                            "agent": [per_task[t]["agent"][-1] for t in sub]})
            print(format_table(f"agent ({a.agent}) on its {len(sub)} tasks", s2,
                               ["bo", "haribo", "agent"]))
    tag = f"{a.domain}__{a.prior}" + ("__adv" if a.adversarial else "") + (a.suffix or "")
    out = a.out or os.path.join(a.root or REPO, "results", f"{tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"config": {k: v for k, v in vars(a).items() if k != "root"},
               "summary": summary, "per_task": per_task, "columns": cols},
              open(out, "w"), indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--prior", required=True,
                    help="esm, or a directory name under priors/<domain>/ (e.g. qwen2.5-32b)")
    ap.add_argument("--methods", default=",".join(METHODS), help="comma list (default: all)")
    ap.add_argument("--adversarial", action="store_true", help="flip the prior's sign")
    ap.add_argument("--agent", default=None, help="also report agents/<domain>/<AGENT>/ curves")
    ap.add_argument("--tasks", default=None, help="comma list (default: all eligible)")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5, help="round-one prior fraction")
    ap.add_argument("--c", type=float, default=0.7, help="LGBO confidence")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--suffix", default=None)
    a = ap.parse_args()
    a.methods = [m for m in a.methods.split(",") if m]
    main(a)
