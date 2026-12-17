"""Driver: every (domain, task, seed, arm) agent run, spread over the vLLM servers given by
--base_url (comma list) or $HARIBO_VLLM_URL, skip-if-exists so it resumes.

    python experiments/agent_ablation/run.py --base_url http://127.0.0.1:8000/v1   # everything
    python experiments/agent_ablation/run.py --domains lcbench --arms notools,tools --tasks adult --dry
    python experiments/agent_ablation/run.py --fake       # CPU smoke test with a scripted LLM

Output: experiments/agent_ablation/runs/<domain>/<arm>/<task>__s<seed>.json, transcripts in
experiments/agent_ablation/logs/transcripts/.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(EXP)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(EXP, "common"))
import agents as A  # noqa: E402
from haribo.agents.gene_bda import Screen  # noqa: E402
from haribo.agents.pool_agent import agent_eligible  # noqa: E402
from haribo.data import has_prior, list_tasks, load_task  # noqa: E402
from haribo.llm import Refused  # noqa: E402

RUNS = os.environ.get("AGENT_ABL_RUNS") or os.path.join(HERE, "runs")
TDIR = os.environ.get("AGENT_ABL_TDIR") or os.path.join(HERE, "logs", "transcripts")
REPS = {"gene": 2, "protein_matched": 1, "antibody": 1, "lcbench": 3}
_print = threading.Lock()


def say(*a):
    with _print:
        print(time.strftime("[%F %T]"), *a, flush=True)


def tasks_for(domain, only=None):
    if domain == "lcbench":
        import llm_lcbench as L
        names = list_tasks("lcbench", L.ROOT)
    else:
        names = []
        for nm in list_tasks(domain):
            t = load_task(domain, nm)
            if domain == "gene":
                ok = t.eligible() and os.path.exists(os.path.join(REPO, "raw", "gene", f"ground_truth_{nm}.csv"))
            else:
                ok = agent_eligible(t)
            if ok and has_prior(t, "qwen2.5-32b"):     # HARIBO reference needs the Qwen prior
                names.append(nm)
    return [n for n in names if not only or n in only]


def out_path(domain, arm, task, seed):
    return os.path.join(RUNS, domain, arm, f"{task}__s{seed}.json")


def run_one(llm, domain, arm, task, seed, gene_tools):
    tlog = os.path.join(TDIR, f"{domain}_{arm}_{task}_s{seed}.log")
    with open(tlog, "w") as log:
        if domain == "gene":
            screen = Screen(task, raw_dir=os.path.join(REPO, "raw", "gene"))
            rec = A.gene_agent(llm, screen, arm, tools=gene_tools, log=log)
            t = load_task("gene", task)
            pos = {g: i for i, g in enumerate(t.names)}
            rec["rounds_genes"] = rec["rounds"]
            rec["rounds"] = [[pos[g] for g in r if g in pos] for r in rec["rounds_genes"]]
        elif domain == "lcbench":
            rec = A.lcbench_agent(llm, task, arm, seed, log=log)
        else:
            rec = A.dense_agent(llm, load_task(domain, task), arm, seed=seed, log=log)
    rec.update({"domain": domain, "arm": arm, "task": task, "seed": seed, "model": llm.model,
                "turns": A.TURNS, "max_calls": A.MAX_CALLS})
    return rec


def main(a):
    os.makedirs(TDIR, exist_ok=True)
    domains = a.domains.split(",")
    only = set(a.tasks.split(",")) if a.tasks else None
    jobs = []
    for d in domains:
        arms = A.arms_for(d) if a.arms == "all" else [x for x in a.arms.split(",") if x in A.arms_for(d)]
        reps = a.reps if a.reps else REPS[d]
        for t in tasks_for(d, only):
            for s in range(reps):
                for arm in arms:
                    if not os.path.exists(out_path(d, arm, t, s)):
                        jobs.append((d, arm, t, s))
    # gene runs are the longest: start them first; the rest interleaved so every arm advances
    random.Random(0).shuffle(jobs)
    jobs.sort(key=lambda j: j[0] != "gene")
    by = {}
    for j in jobs:
        by[(j[0], j[1])] = by.get((j[0], j[1]), 0) + 1
    say(f"{len(jobs)} runs to do: " + ", ".join(f"{d}/{arm}={n}" for (d, arm), n in sorted(by.items())))
    if a.dry or not jobs:
        return

    if a.fake:
        from fake_llm import FakeLLM
        llm = FakeLLM()
    else:
        if a.base_url:
            os.environ["HARIBO_VLLM_URL"] = a.base_url
        import pool_llm
        llm = pool_llm.make_llm_any(a.model, "pool", max_tokens=3000)
        llm.backend.ping()
    gene_tools = A.gene_tools(tasks_for("gene", only)) if any(j[0] == "gene" and j[1] != "notools"
                                                              for j in jobs) else None
    done = {"n": 0, "fail": 0}

    def work(job):
        d, arm, t, s = job
        p = out_path(d, arm, t, s)
        if os.path.exists(p):
            return
        t0 = time.time()
        try:
            rec = run_one(llm, d, arm, t, s, gene_tools)
        except Refused as e:
            say(f"REFUSED {d}/{arm}/{t}/s{s}: {e}")
            return
        except Exception as e:
            done["fail"] += 1
            say(f"FAILED {d}/{arm}/{t}/s{s}: {type(e).__name__}: {e}")
            if a.fake:
                traceback.print_exc()
            return
        rec["seconds"] = time.time() - t0
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        json.dump(rec, open(tmp, "w"))
        os.replace(tmp, p)
        done["n"] += 1
        nc = sum(len(c) for c in rec["tool_calls"])
        say(f"done {done['n']}/{len(jobs)} {d}/{arm}/{t}/s{s}: {nc} tool calls, "
            f"{rec['usage']['requests']} requests, {rec['seconds']:.0f}s")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    say(f"finished: {done['n']} written, {done['fail']} failed; usage {llm.usage.as_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="gene,protein_matched,antibody,lcbench")
    ap.add_argument("--arms", default="all", help="all, or a comma list (notools,tools,only_<tool>,group_*)")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--reps", type=int, default=0, help="seeds per task (default: per domain)")
    ap.add_argument("--model", default="qwen2.5-32b")
    ap.add_argument("--base_url", default=None,
                    help="vLLM endpoint(s), comma-separated (default: $HARIBO_VLLM_URL)")
    ap.add_argument("--workers", type=int, default=192)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--fake", action="store_true", help="scripted LLM, for a CPU smoke test")
    main(ap.parse_args())
