"""LLM side of the LCBench experiment: one-shot prior and the re-querying agent.

prior  ONE request per dataset. The model sees the dataset's meta-features (name withheld,
       against leakage), the fixed training setup and the 7-dim search space, and returns
       a recommended range and an importance in [0, 1] for each hyperparameter. The prior
       score of every pool configuration x is then
           pi(x) = sum_h imp_h * exp(-d_h(x) / 0.1) / sum_h imp_h,
       d_h = distance of x_h outside the recommended range on the unit-scaled (log where the
       space is log) axis. -> hroot/priors/lcbench/qwen2.5-32b/<ds>.json  (kind "dense")
agent  the co-scientist re-queried every round (10 rounds x 20 configs, 3 repeats): all
       measured configurations and accuracies so far are in the prompt; it proposes 20 new
       configurations, each mapped to the nearest unmeasured pool configuration.
       -> hroot/agents/lcbench/qwen2.5-32b/<ds>__s<k>.json
"""
import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from haribo.data import list_tasks, load_task  # noqa: E402
from haribo.llm import Refused, Usage, make_llm  # noqa: E402
from prepare_lcbench import SPACE, unit  # noqa: E402

ROOT = os.path.join(HERE, "hroot")
META = json.load(open(os.path.join(ROOT, "data", "lcbench_meta.json")))
_print = threading.Lock()

SETUP = """A fully connected neural network is trained on this dataset for 50 epochs: funnel-shaped MLP (layer widths shrink from max_units), ReLU, SGD with momentum, cosine-annealed learning rate, class-weighted cross-entropy, standardized inputs, mean imputation of missing values. Dropout rises linearly up to max_dropout across layers. The objective is validation accuracy."""

SPACE_TXT = "\n".join(f"- {n}: {lo} to {hi}{' (log scale)' if lg else ''}"
                      + (" (integer)" if n in ("batch_size", "num_layers", "max_units") else "")
                      for n, lo, hi, lg in SPACE)


def describe(ds):
    m = META["datasets"][ds]
    s = (f"Tabular classification dataset (name withheld): {m['instances']} instances, "
         f"{m['features']} features")
    if m.get("numeric_features") is not None:
        s += f" ({int(m['numeric_features'])} numeric, {int(m['symbolic_features'])} categorical)"
    s += f", {m['classes']} classes"
    if m.get("majority_pct") is not None:
        s += f", majority class {m['majority_pct']:.1f}% of instances"
    if m.get("missing_pct") is not None:
        s += f", {m['missing_pct']:.1f}% missing values"
    return s + "."


PRIOR_PROMPT = """You are an expert in machine learning and hyperparameter optimization.

{desc}

{setup}

Search space:
{space}

Before any experiment is run, give your best prior belief about which hyperparameter values will give the highest validation accuracy on this dataset. For EVERY hyperparameter give a recommended range (inside the search space) and how important it is to stay in that range (importance from 0 = does not matter to 1 = critical).

Respond with only a JSON object, no other text, in exactly this form:
{{"batch_size": {{"low": <number>, "high": <number>, "importance": <0-1>}}, "learning_rate": {{...}}, "momentum": {{...}}, "weight_decay": {{...}}, "num_layers": {{...}}, "max_units": {{...}}, "max_dropout": {{...}}}}"""

AGENT_PROMPT = """You are an expert in machine learning and hyperparameter optimization, running a sequential experiment campaign.

{desc}

{setup}

Search space:
{space}

{history}
This is round {r} of {rounds}. Propose {k} NEW hyperparameter configurations to evaluate next, aiming to find as many of the top-performing configurations as possible over the campaign. Do not repeat configurations already evaluated.

Respond with only a JSON list of {k} objects, no other text, each of the form:
{{"batch_size": <int>, "learning_rate": <float>, "momentum": <float>, "weight_decay": <float>, "num_layers": <int>, "max_units": <int>, "max_dropout": <float>}}"""

NAMES = [s[0] for s in SPACE]


def extract_json(text, kind):
    text = re.sub(r"```(?:json)?", "", text)
    i, j = (text.find("{"), text.rfind("}")) if kind == "obj" else (text.find("["), text.rfind("]"))
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None


def prior_scores(rules, U):
    num, den = np.zeros(len(U)), 0.0
    for j, n in enumerate(NAMES):
        r = rules[n]
        lo, hi = sorted([float(r["low"]), float(r["high"])])
        _, slo, shi, lg = SPACE[j]
        lo, hi = max(lo, slo), min(hi, shi)
        if lg and lo <= 0:
            lo = slo
        ulo, uhi = unit(n, lo), unit(n, hi)
        imp = float(np.clip(float(r.get("importance", 0.5)), 0, 1))
        d = np.maximum(0, np.maximum(ulo - U[:, j], U[:, j] - uhi))
        num += imp * np.exp(-d / 0.1)
        den += imp
    return num / den if den > 0 else np.zeros(len(U))


def elicit_prior(llm, ds, tries=3):
    t = load_task("lcbench", ds, ROOT)
    usage = Usage()
    prompt = PRIOR_PROMPT.format(desc=describe(ds), setup=SETUP, space=SPACE_TXT)
    for _ in range(tries):
        text = llm.chat(prompt, usage=usage, max_tokens=800)
        rules = extract_json(text, "obj")
        try:
            vals = prior_scores(rules, t.extra["hp_unit"])
            break
        except (TypeError, KeyError, ValueError):
            continue
    else:
        raise ValueError(f"{ds}: no parsable prior after {tries} tries; last: {text[:300]}")
    return {"kind": "dense", "model": llm.model, "values": vals.tolist(), "rules": rules,
            "prompt": prompt, "response": text, "usage": usage.as_dict()}


def fmt_cfg(raw):
    return ", ".join(f"{n}={int(round(v)) if n in ('batch_size', 'num_layers', 'max_units') else float(f'{v:.4g}')}"
                     for n, v in zip(NAMES, raw))


def run_agent(llm, ds, seed, rounds=10, k=20, tries=3):
    t = load_task("lcbench", ds, ROOT)
    U, raw = t.extra["hp_unit"], t.extra["hp_raw"]
    rng = np.random.default_rng(1000 + seed)
    usage, sel, out_rounds, filled = Usage(), np.zeros(t.n, bool), [], []
    for r in range(rounds):
        obs = np.where(sel)[0]
        if len(obs):
            order = obs[np.argsort(-t.y[obs])]
            hist = "Configurations evaluated so far (best first), with validation accuracy (%):\n" + \
                   "\n".join(f"{fmt_cfg(raw[i])} -> {t.y[i]:.2f}" for i in order) + "\n"
        else:
            hist = "No configuration has been evaluated yet.\n"
        prompt = AGENT_PROMPT.format(desc=describe(ds), setup=SETUP, space=SPACE_TXT,
                                     history=hist, r=r + 1, rounds=rounds, k=k)
        props = None
        for _ in range(tries):
            text = llm.chat(prompt, usage=usage, max_tokens=3000)
            props = extract_json(text, "list")
            if isinstance(props, list) and props:
                break
        picks = []
        for p in (props or [])[:k]:
            try:
                u = np.array([np.clip(unit(n, max(float(p[n]), 1e-12)), 0, 1) for n in NAMES])
            except (TypeError, KeyError, ValueError):
                continue
            dist = np.linalg.norm(U - u, axis=1)
            dist[sel] = np.inf
            dist[picks] = np.inf
            picks.append(int(np.argmin(dist)))
        n_fill = k - len(picks)
        if n_fill > 0:
            free = np.setdiff1d(np.where(~sel)[0], picks)
            picks += rng.choice(free, n_fill, replace=False).tolist()
        filled.append(n_fill)
        sel[picks] = True
        out_rounds.append(picks)
    return {"model": llm.model, "dataset": ds, "seed": seed, "rounds": out_rounds,
            "random_filled": filled, "usage": usage.as_dict()}


def main(a):
    llm = make_llm(a.model, base_url=a.base_url)
    if not llm.is_api:
        llm.backend.ping()
    names = a.tasks.split(",") if a.tasks else list_tasks("lcbench", ROOT)
    if a.what == "prior":
        jobs = [(ds, None) for ds in names]
        path = lambda ds, s: os.path.join(ROOT, "priors", "lcbench", llm.tag, f"{ds}.json")  # noqa: E731
    else:
        jobs = [(ds, s) for ds in names for s in range(a.reps)]
        path = lambda ds, s: os.path.join(ROOT, "agents", "lcbench", llm.tag, f"{ds}__s{s}.json")  # noqa: E731

    def work(job):
        ds, s = job
        p = path(ds, s)
        if os.path.exists(p):
            return
        try:
            rec = elicit_prior(llm, ds) if a.what == "prior" else run_agent(llm, ds, s)
        except (Refused, ValueError) as e:
            with _print:
                print(f"  EXCLUDED {ds} {s}: {e}", flush=True)
            return
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(rec, open(p, "w"))
        with _print:
            extra = f" filled={sum(rec['random_filled'])}" if a.what == "agent" else ""
            print(f"  {a.what} {ds} {'' if s is None else s}: {rec['usage']['requests']} requests{extra}",
                  flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(work, j) for j in jobs]:
            try:
                f.result()
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
    print("usage:", llm.usage.as_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prior", "agent"])
    ap.add_argument("--model", default="qwen2.5-32b")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=16)
    main(ap.parse_args())
