"""Tool-augmented revision of the LCBench prior (AutoML domain).

Same protocol as experiments/tool_augment/revise_all.py, in the AutoML domain:

  (1)       the one-shot Qwen2.5-32B prior for this dataset (priors/lcbench/qwen2.5-32b/<ds>.json):
            a recommended range + importance per hyperparameter -> dense pi over the 2000 configs
  round 1   HARIBO's own first batch for seed s (20 configs = 10% budget, half by prior, half
            random; exactly the first batch of haribo.loop.run_curve), measured
  (2)       the model re-states the seven rules after seeing those 20 measurements
              notools  reflect on the measurements, then give the revised rules
              tools    the same, plus the AutoML tools below, called BDA-style for up to
                       4 answers x 4 calls before the final rules
            The revised rules go through the SAME prior_scores() conversion as (1), so (1) and
            (2) are directly comparable dense priors over the same pool.

Tools (every one reads only the measured configurations or the pool's own coordinates):
  Model Ranking <N>          ridge on phi fitted to all measured accuracies -> top-N untested
                             configs (the BO surrogate itself)
  Feature Neighbors <id>     the 10 untested configs closest to <id> in phi
  Hyperparameter Profile <h> measured accuracy by quartile bin of hyperparameter <h>
  Config Lookup <id>         that configuration's hyperparameters (and its accuracy if measured)

Output: results/revisions/lcbench/<arm>/<ds>__s<seed>.json, transcripts in logs/transcripts/
Evaluate with the shared scorer:
    python ../tool_augment/evaluate_dense.py --domain lcbench --root hroot --base . --tag lcbench
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.linear_model import RidgeCV

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [REPO, HERE, os.path.join(HERE, "..", "tool_augment")]
from haribo.data import list_tasks, load_task, raw_prior  # noqa: E402
from haribo.llm import Refused, Usage, make_llm  # noqa: E402
from haribo.methods import score, zs  # noqa: E402
from tools_lib import arm_tools  # noqa: E402
from llm_lcbench import (NAMES, SETUP, SPACE_TXT, describe, extract_json,  # noqa: E402
                         fmt_cfg, prior_scores)

ROOT = os.path.join(HERE, "hroot")
SOURCE = "qwen2.5-32b"
TURNS, MAX_CALLS = 4, 4
_print = threading.Lock()


def say(*a):
    with _print:
        print(*a, flush=True)


def round_one(task, prior1, seed):
    """HARIBO's first batch for `seed` (identical to haribo.loop.run_curve round one)."""
    rng = np.random.default_rng(seed)
    cand = np.arange(task.n)
    s = score("haribo", task.Xp, zs(prior1), np.array([], int), cand, task.y, rng, task.batch, 0, 10)
    pick = cand[np.argsort(s + rng.normal(0, 1e-9, len(cand)))[::-1][:task.batch]]
    return sorted(int(i) for i in pick)


def section(text, name, nxt=r"\n\s*\d\.\s|\Z"):
    m = re.search(name + r"\s*:\s*(.*?)(?=" + nxt + ")", text, re.S | re.I)
    return m.group(1).strip() if m else ""


SPECS = [
    ("Model Ranking", "<N>", "fits a ridge regression on the configuration features to ALL "
     "accuracies measured so far and returns the top-N untested configurations (N <= 50)"),
    ("Feature Neighbors", "<config id>", "the 10 untested configurations closest to <config id> "
     "in the feature space the statistical model uses"),
    ("Hyperparameter Profile", "<hyperparameter name>", "the measured accuracies grouped into "
     "quartile bins of that hyperparameter (mean, best and count per bin)"),
    ("Config Lookup", "<config id>", "the hyperparameters of that configuration, and its measured "
     "accuracy if it has been measured"),
]


class LcbTools:
    def __init__(self, task, measured, arm="tools"):
        self.task = task
        self.measured = set(int(i) for i in measured)
        self.labels = [f"C{i:04d}" for i in range(task.n)]
        self.raw = np.asarray(task.extra["hp_raw"], float)
        self._model = None
        allowed = arm_tools(arm, [n for n, _, _ in SPECS]) if arm != "notools" else []
        self.specs = [s for s in SPECS if s[0] in allowed]
        self.regex = re.compile(r"(" + "|".join(re.escape(n) for n, _, _ in self.specs) + r")\s*:\s*([^\n,;]+)",
                                re.IGNORECASE)
        self.canon = {n.lower(): n for n, _, _ in self.specs}

    def describe(self, max_calls, turns):
        lines = [f"- {n}: {arg}  returns {d}." for n, arg, d in self.specs]
        return ("You have access to the following tools. To call a tool, write one line per call "
                "in the \"Tool Calls\" section, exactly as shown:\n" + "\n".join(lines)
                + f"\nYou may make up to {max_calls} tool calls per answer and {turns} answers with "
                "tool calls in total. Tool results are appended to the prompt and you are asked again.\n")

    def parse_calls(self, text, stop_at=r"Revised Prior\s*:"):
        head = re.split(stop_at, text, maxsplit=1)[0]
        out = []
        for name, arg in self.regex.findall(head):
            arg = arg.strip()
            if arg.lower() in ("none", "") or "<" in arg:
                continue
            out.append((self.canon[name.lower()], arg))
        return out

    def _i(self, arg):
        m = re.search(r"(\d+)", arg)
        i = int(m.group(1)) if m else None
        return i if i is not None and 0 <= i < self.task.n else None

    def _untested(self):
        return np.array([i for i in range(self.task.n) if i not in self.measured])

    def _fmt(self, i):
        s = f"{self.labels[i]}: {fmt_cfg(self.raw[i])}"
        return s + (f"  [measured accuracy {self.task.y[i]:.4f}"
                    f"{', HIT' if self.task.is_hit[i] else ''}]" if i in self.measured else "")

    def model_ranking(self, arg):
        k = max(1, min(50, int(re.findall(r"\d+", arg)[0]) if re.findall(r"\d+", arg) else 10))
        obs = np.array(sorted(self.measured))
        if len(obs) < 5:
            return "Not enough measurements to fit the model."
        if self._model is None:
            self._model = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(self.task.Xp[obs], self.task.y[obs])
        cand = self._untested()
        pred = self._model.predict(self.task.Xp[cand])
        return "\n".join(self._fmt(cand[j]) for j in np.argsort(-pred)[:k])

    def neighbors(self, arg):
        i = self._i(arg)
        if i is None:
            return f"{arg} is not a configuration id"
        X = self.task.Xp / (np.linalg.norm(self.task.Xp, axis=1, keepdims=True) + 1e-12)
        sim = X @ X[i]
        out = [j for j in np.argsort(-sim) if j != i and j not in self.measured][:10]
        return "\n".join(self._fmt(j) for j in out)

    def profile(self, arg):
        name = arg.strip().strip("<>[]`'\" .").lower().replace(" ", "_")
        if name not in NAMES:
            return f"Unknown hyperparameter {arg!r}; choose from {', '.join(NAMES)}"
        j = NAMES.index(name)
        obs = np.array(sorted(self.measured))
        if len(obs) < 4:
            return "Not enough measurements."
        v, y = self.raw[obs, j], self.task.y[obs]
        qs = np.quantile(v, [0, 0.25, 0.5, 0.75, 1.0])
        rows = []
        for b in range(4):
            lo, hi = qs[b], qs[b + 1]
            m = (v >= lo) & (v <= hi if b == 3 else v < hi)
            if m.sum():
                rows.append(f"  {name} in [{lo:.4g}, {hi:.4g}]: n={int(m.sum())}, "
                            f"mean accuracy {y[m].mean():.4f}, best {y[m].max():.4f}")
        return f"Measured accuracy by {name} quartile:\n" + "\n".join(rows)

    def call(self, name, arg):
        try:
            if name == "Model Ranking":
                return self.model_ranking(arg)
            if name == "Feature Neighbors":
                return self.neighbors(arg)
            if name == "Hyperparameter Profile":
                return self.profile(arg)
            if name == "Config Lookup":
                i = self._i(arg)
                return self._fmt(i) if i is not None else f"{arg} is not a configuration id"
        except Exception as e:
            return f"Tool error ({type(e).__name__})"
        return "Unknown tool"


RULES_FMT = ('{"batch_size": {"low": <number>, "high": <number>, "importance": <0-1>}, '
             '"learning_rate": {...}, "momentum": {...}, "weight_decay": {...}, '
             '"num_layers": {...}, "max_units": {...}, "max_dropout": {...}}')


def feedback(task, r1, tools):
    rows = "\n".join("  " + tools._fmt(i) for i in sorted(r1, key=lambda i: -task.y[i]))
    nh = int(task.is_hit[r1].sum())
    return (f"\nYour prior was used to choose a first round of {len(r1)} configurations out of the "
            f"{task.n} in the pool, and they have now been trained and evaluated "
            f"(HIT = top 5% of the whole pool):\n{rows}\n"
            f"Hits found: {nh} of {len(r1)} measured.\n")


def revise(llm, task, ds, prior1_rules, r1, arm, log, tries=3):
    tools = LcbTools(task, r1, arm)
    use = arm != "notools"      # tools, only_<tool>, group_* (ablation)
    usage = Usage()
    head = ("You are an expert in machine learning and hyperparameter optimization.\n\n"
            f"{describe(ds)}\n\n{SETUP}\n\nSearch space:\n{SPACE_TXT}\n\n"
            "Before any experiment you gave this prior over the search space (a recommended range "
            "and an importance per hyperparameter):\n"
            f"{json.dumps(prior1_rules)}\n"
            + feedback(task, r1, tools))
    ask = ("\nRevise your prior using these results"
           + (" and the tools" if use else "")
           + ". Respond in this format exactly:\n"
           "1. Reflection: what the measurements say about where your prior was right or wrong.\n")
    if use:
        head += "\n" + tools.describe(MAX_CALLS, TURNS)
        ask += ('2. Tool Calls: zero or more tool call lines as described above (write "None" when '
                'you are done).\n3. Revised Prior: only a JSON object, in exactly this form:\n'
                + RULES_FMT + '\n(write "Pending" while you are still calling tools)\n')
    else:
        ask += ("2. Revised Prior: only a JSON object, in exactly this form:\n" + RULES_FMT + "\n")
    prompt = head + ask
    obs, calls_log, turns, rules = "", [], 0, None
    for it in range(TURNS + tries):
        extra = ('\nYou have used all your tool calls. Give the Revised Prior now (write "None" '
                 'under Tool Calls).\n') if (use and turns >= TURNS) else ""
        try:
            text = llm.chat(prompt + obs + extra, usage=usage, max_tokens=1200)
        except Refused:
            continue
        if log:
            print(f"--- turn {it}\n{text}", file=log, flush=True)
        if use:
            calls = tools.parse_calls(text)
            if calls and turns < TURNS:
                turns += 1
                obs += f"\n\nTool results (answer {turns} of {TURNS} with tool calls):"
                for name, arg in calls[:MAX_CALLS]:
                    res = tools.call(name, arg)[:2000]
                    calls_log.append({"tool": name, "arg": arg, "result": res})
                    obs += f"\n{name}: {arg}\nResult: {res}"
                continue
        body = section(text, "Revised Prior", r"\Z") or text
        cand = extract_json(body, "obj")
        if cand:
            try:
                prior_scores(cand, task.extra["hp_unit"])
                rules = cand
                break
            except (TypeError, KeyError, ValueError):
                pass
        obs += "\n\nThat answer had no usable Revised Prior JSON. Give the JSON object now."
    if rules is None:
        raise ValueError(f"{ds}/{arm}: no parsable revised prior")
    return {"revised_values": prior_scores(rules, task.extra["hp_unit"]).tolist(), "rules": rules,
            "tool_calls": calls_log, "usage": usage.as_dict()}


def main(a):
    llm = make_llm(a.model, base_url=a.base_url, max_tokens=1200)
    if not llm.is_api:
        llm.backend.ping()
    names = a.tasks.split(",") if a.tasks else list_tasks("lcbench", ROOT)
    arms = a.arms.split(",")
    say(f"lcbench: {len(names)} datasets x {arms} x {a.reps} seed(s) = "
        f"{len(names) * len(arms) * a.reps} revisions")
    tdir = os.path.join(HERE, "logs", "transcripts")
    os.makedirs(tdir, exist_ok=True)
    jobs = [(ds, arm, s) for ds in names for arm in arms for s in range(a.reps)]

    def work(job):
        ds, arm, seed = job
        out = os.path.join(HERE, "results", "revisions", "lcbench", arm, f"{ds}__s{seed}.json")
        if os.path.exists(out):
            return
        os.makedirs(os.path.dirname(out), exist_ok=True)
        task = load_task("lcbench", ds, ROOT)
        rec1 = json.load(open(os.path.join(ROOT, "priors", "lcbench", SOURCE, f"{ds}.json")))
        prior1 = raw_prior(task, SOURCE, ROOT)
        r1 = round_one(task, prior1, seed)
        t0 = time.time()
        with open(os.path.join(tdir, f"lcbench_{arm}_{ds}_s{seed}.log"), "w") as log:
            rec = revise(llm, task, ds, rec1["rules"], r1, arm, log)
        rec.update({"model": llm.model, "domain": "lcbench", "task": ds, "arm": arm, "seed": seed,
                    "round_one": r1, "seconds": time.time() - t0})
        json.dump(rec, open(out, "w"))
        say(f"  {arm:8s} {ds[:40]:40s} s{seed}: {len(rec['tool_calls'])} tool calls, "
            f"{rec['usage']['requests']} requests, {time.time() - t0:.0f}s")

    with ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(work, j) for j in jobs]:
            try:
                f.result()
            except Exception as e:
                say(f"  FAILED: {type(e).__name__}: {e}")
    say(f"usage: {llm.usage.as_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-32b")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--arms", default="notools,tools")
    ap.add_argument("--reps", type=int, default=3, help="seeds 0..reps-1")
    ap.add_argument("--workers", type=int, default=16)
    main(ap.parse_args())
