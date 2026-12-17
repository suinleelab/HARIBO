"""Run the re-querying AI co-scientist baseline (10 LLM-queried rounds with feedback).

  python scripts/run_agent.py --domain gene --model qwen2.5-32b --base_url http://localhost:8001/v1
  python scripts/run_agent.py --domain protein_matched --model sonnet-5 --workers 8
  python scripts/run_agent.py --domain antibody --model qwen2.5-7b

Records go to agents/<domain>/<tag>/<task>.json; compare with
  python scripts/run_benchmark.py --domain <domain> --prior <prior> --agent <tag>
Tasks the model refuses are excluded and listed, never random-filled.
"""
import argparse
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haribo.agents import agent_eligible, run_agent  # noqa: E402
from haribo.data import agent_path, list_tasks, load_task, save_agent  # noqa: E402
from haribo.llm import Refused, make_llm  # noqa: E402

_print = threading.Lock()


def main(a):
    llm = make_llm(a.model, base_url=a.base_url, effort=a.effort)
    if not llm.is_api:
        llm.backend.ping()
    tag = a.tag or llm.tag
    names = a.tasks.split(",") if a.tasks else list_tasks(a.domain, a.root)
    todo = []
    for n in names:
        if os.path.exists(agent_path(a.domain, tag, n, a.root)) and not a.overwrite:
            continue
        t = load_task(a.domain, n, a.root)
        ok = t.eligible() if t.domain == "gene" else agent_eligible(t)
        if ok and (t.domain != "gene" or os.path.exists(os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw", "gene",
                f"ground_truth_{n}.csv"))):
            todo.append(t)
    print(f"{len(todo)} {a.domain} tasks -> agents/{a.domain}/{tag}/  ({llm.model})", flush=True)
    refused = []
    os.makedirs("logs", exist_ok=True)

    def work(t):
        with open(os.path.join("logs", f"agent_{a.domain}_{tag}_{t.name}.log"), "w") as log:
            try:
                rec = run_agent(llm, t, rounds=a.rounds, seed=a.seed, log=log)
            except Refused as e:
                refused.append(t.name)
                with _print:
                    print(f"  EXCLUDED {t.name}: {e}", flush=True)
                return
        from haribo.data import agent_curve
        rec["curve"] = agent_curve(t, rec)
        save_agent(a.domain, tag, t.name, rec, a.root)
        with _print:
            print(f"  {t.name:<44} R{a.rounds} recall={rec['curve'][-1]:.3f}  "
                  f"{rec['usage']['requests']} requests", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f"excluded (refused): {len(refused)} {refused}")
    print(f"total usage: {llm.usage.as_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    # protein_matched: the agent needs mutant names, which only the matched cache carries
    ap.add_argument("--domain", required=True, choices=["gene", "protein", "protein_matched",
                                                        "antibody"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="seed for random top-up of short batches")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--root", default=None)
    main(ap.parse_args())
