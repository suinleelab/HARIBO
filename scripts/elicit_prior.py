"""Elicit an AI co-scientist prior once per task and save it under priors/<domain>/<tag>/.

  # open model on a local vLLM server (scripts/serve_vllm.sh)
  python scripts/elicit_prior.py --domain gene --model qwen2.5-32b --base_url http://localhost:8001/v1
  python scripts/elicit_prior.py --domain gene --model qwen3-8b
  # Claude (needs ANTHROPIC_API_KEY)
  python scripts/elicit_prior.py --domain gene --model sonnet-5 --workers 6
  python scripts/elicit_prior.py --domain protein --model sonnet-5 --tasks BLAT_ECOLX_Stiffler_2015

Existing priors are skipped (delete the json to redo). Then run:
  python scripts/run_benchmark.py --domain gene --prior <tag>
"""
import argparse
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haribo.data import list_tasks, load_task, prior_path, save_prior  # noqa: E402
from haribo.llm import Refused, make_llm  # noqa: E402
from haribo.priors import LowCoverage, elicit  # noqa: E402

_print = threading.Lock()


def main(a):
    llm = make_llm(a.model, base_url=a.base_url, effort=a.effort)
    if not llm.is_api:
        llm.backend.ping()
    tag = a.tag or llm.tag
    names = a.tasks.split(",") if a.tasks else list_tasks(a.domain, a.root)
    todo = []
    for n in names:
        if os.path.exists(prior_path(a.domain, tag, n, a.root)) and not a.overwrite:
            continue
        t = load_task(a.domain, n, a.root)
        if a.domain != "gene" and not t.eligible():
            continue
        if a.domain.startswith("protein") and all(s.isdigit() for s in t.names):
            print(f"  skip {n}: no mutant names in this cache"); continue
        if a.domain == "antibody" and "heavy" not in t.extra:
            print(f"  skip {n}: no sequences"); continue
        todo.append(t)
    print(f"{len(todo)} {a.domain} tasks -> priors/{a.domain}/{tag}/  ({llm.model})", flush=True)
    os.makedirs(os.path.join(a.root or ".", "logs"), exist_ok=True)

    def work(t):
        log = open(os.path.join(a.root or ".", "logs", f"elicit_{a.domain}_{tag}_{t.name}.log"), "w")
        try:
            rec = elicit(llm, t, log=log)
        except (Refused, LowCoverage) as e:
            with _print:
                print(f"  EXCLUDED {t.name}: {e}", flush=True)
            return
        finally:
            log.close()
        save_prior(a.domain, tag, t.name, rec, a.root)
        k = len(rec.get("nominated", [])) or len(rec.get("values", []))
        with _print:
            print(f"  {t.name:<44} {k:>5} {'nominated' if rec['kind'] == 'nomination' else 'scored'}"
                  f"  {rec['usage']['requests']} requests", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f"total usage: {llm.usage.as_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["gene", "protein", "protein_matched", "antibody"])
    ap.add_argument("--model", required=True, help="preset (qwen2.5-7b, qwen3-8b, qwen2.5-32b, "
                    "sonnet-5, opus-5, ...) or a raw model id")
    ap.add_argument("--base_url", default=None, help="vLLM endpoint(s), comma-separated")
    ap.add_argument("--effort", default=None, help="Claude effort (default high)")
    ap.add_argument("--tag", default=None, help="output name under priors/<domain>/")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--root", default=None)
    main(ap.parse_args())
