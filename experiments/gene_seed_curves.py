"""Per-seed HARIBO / pure BO curves on the six gene screens (Qwen2.5-32B prior), for the intervals of
fig_tool_ablation_gene_screens. Same call as scripts/run_benchmark.py (20 seeds, alpha 0.5, c 0.7),
which only stores the seed mean; the mean of these curves is checked against
agent_ablation/results/ref_gene.json.

    python experiments/gene_seed_curves.py
-> experiments/tool_ablation_seeds/gene_seed_curves.json {task: {method: [[10 rounds] x 20 seeds]}}
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from haribo.data import load_prior, load_task  # noqa: E402
from haribo.loop import run_curve  # noqa: E402

TASKS = ["IFNG", "IL2", "Sanchez21", "Sanchez21_down", "Carnevale22_Adenosine", "Steinhart_crispra_GD2_D22"]
OUT = os.path.join(HERE, "tool_ablation_seeds", "gene_seed_curves.json")


def job(arg):
    name, m, s = arg
    t = load_task("gene", name)
    pi = load_prior(t, "qwen2.5-32b")
    return name, m, s, run_curve(t.Xp, pi, t.y, t.is_hit, m, t.batch, rounds=10, seed=s, n_hit=t.n_hit,
                                 c=0.7, alpha=0.5)


def main():
    jobs = [(n, m, s) for n in TASKS for m in ("bo", "haribo") for s in range(20)]
    out = {n: {m: [None] * 20 for m in ("bo", "haribo")} for n in TASKS}
    with ProcessPoolExecutor(16) as ex:
        for n, m, s, c in ex.map(job, jobs):
            out[n][m][s] = c
    ref = json.load(open(os.path.join(HERE, "agent_ablation", "results", "ref_gene.json")))["per_task"]
    for n in TASKS:
        for m in ("bo", "haribo"):
            d = np.abs(np.mean(out[n][m], 0) - np.asarray(ref[n][m])).max()
            print(f"{n:28s} {m:7s} max |mean - ref| = {d:.2e}")
            assert d < 1e-9, "does not reproduce ref_gene.json"
    json.dump(out, open(OUT, "w"))
    print("wrote", os.path.relpath(OUT, REPO))


if __name__ == "__main__":
    main()
