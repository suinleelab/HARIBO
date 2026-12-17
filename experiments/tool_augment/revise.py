"""Given measured data and tools, can the LLM "fix" the prior it gave before round one?

  (1) original answer  the paper's Qwen2.5-32B gene prior = BDA round one, no tools
                       (priors/gene/qwen2.5-32b/<screen>.json, reused as is)
  feedback             the measured log-fold change of every gene in (1), with the hits marked
                       (the BDA round-two readout, verbatim)
  (2) revised answer   the model proposes 128 new genes after seeing that feedback
        arm "notools"  BDA round two verbatim (haribo.agents.gene_bda.run_bda resumed from (1))
        arm "tools"    the same prompt plus BioDiscoveryAgent-style tools, called the way BDA calls
                       them ("<Tool>: <gene>" lines in the answer, executed, results appended,
                       model asked again):
            Gene Search        10 most similar genes in DepMap Achilles (BDA tools.gene_search_f)
            Reactome Pathways  Reactome pathways of a gene via mygene.info (BDA gene.py)
            Feature Neighbors  10 untested genes nearest in the STRING embedding the BO uses
            Model Ranking      top-N untested genes from a ridge regression on the STRING
                               features fitted to all measured scores (= the BO surrogate)

Each (screen, arm) is repeated --reps times (temperature 0.5). Output:
  results/revisions/<arm>/<screen>__r<k>.json   {"rounds": [(1), (2)], "tool_calls": ..., "usage"}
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
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
from haribo.agents.gene_bda import (Screen, _gene_choices_prompt, _parse_solution,  # noqa: E402
                                    _readout_prompt, _summarize_remaining, instructions,
                                    research_problem, run_bda)
from haribo.data import load_task  # noqa: E402
from haribo.llm import Usage, make_llm  # noqa: E402
from haribo.llm.base import diff  # noqa: E402
from tools_lib import arm_tools  # noqa: E402

ACHILLES = os.environ.get("HARIBO_ACHILLES") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "raw", "gene", "achilles.csv")

TOOL_PROMPT = """You are a scientist working on problems in drug discovery.

Research Problem: {research_problem}

You have access to the following tools. To call a tool, write one line per call in the "Tool Calls" section, exactly as shown:
{tool_lines}
You may make up to 4 tool calls per answer and {turns} answers with tool calls in total. Tool results are appended to the prompt and you are asked again.

Always respond in this format exactly:

1. Reflection: Thoughts on previous results and next steps.
2. Research Plan: The full high level research plan, with current status and reasoning behind each proposed approach. It should be at most 5 sentences.
3. Tool Calls: zero or more tool call lines as described above (write "None" when you are ready to give the final list).
4. Solution: Propose a list of predicted genes to test separated by commas in this format: 1. <Gene name 1>, 2. <Gene name 2> ... (write "Pending" while you are still calling tools)
Do not include any genes from this prompt (since they're already tested).

"""

TOOL_RE = re.compile(r"(Gene Search|Reactome Pathways|Feature Neighbors|Model Ranking)\s*:\s*([^\n,;]+)",
                     re.IGNORECASE)
CANON = {k.lower(): k for k in ("Gene Search", "Reactome Pathways", "Feature Neighbors", "Model Ranking")}
# one prompt line per tool, in the order of the main run, so arm "tools" gets the identical prompt
TOOL_LINES = {
    'Gene Search': '- Gene Search: <gene>        returns the 10 genes whose CRISPR knockout profiles across DepMap (Achilles) cancer cell lines are most similar to <gene>.',
    'Reactome Pathways': '- Reactome Pathways: <gene>  returns the Reactome pathways that <gene> belongs to.',
    'Feature Neighbors': '- Feature Neighbors: <gene>  returns the 10 untested genes closest to <gene> in a STRING protein-interaction network embedding.',
    'Model Ranking': '- Model Ranking: <N>         fits a ridge regression on the STRING embedding to ALL scores measured so far and returns the top-N untested genes by predicted score (N <= 100).',
}


class Tools:
    """The four tools; data loaded once and shared across threads (read-only)."""

    def __init__(self, root, screens):
        t0 = time.time()
        df = pd.read_csv(ACHILLES, on_bad_lines="skip")
        df = df.rename(lambda x: x.split(" (")[0], axis="columns")
        df = df.drop(columns=["DepMap_ID"]).dropna(axis="rows")
        m = df.to_numpy(np.float64)
        self.ach_genes = list(df.columns)
        self.ach_idx = {g: i for i, g in enumerate(self.ach_genes)}
        self.ach = m / (np.linalg.norm(m, axis=0, keepdims=True) + 1e-12)
        print(f"achilles: {m.shape} in {time.time() - t0:.0f}s", flush=True)
        self.tasks = {s: load_task("gene", s, root) for s in screens}
        self._reactome = {}
        self._lock = threading.Lock()

    def gene_search(self, g):
        if g not in self.ach_idx:
            return f"Gene {g} not found"
        sim = self.ach[:, self.ach_idx[g]] @ self.ach
        top = np.argsort(-sim)[:11]
        return ", ".join([self.ach_genes[i] for i in top if self.ach_genes[i] != g][:10])

    def reactome(self, g):
        with self._lock:
            if g in self._reactome:
                return self._reactome[g]
        import requests
        try:
            # BDA used mygene's pathway.reactome field, which mygene no longer serves; same
            # answer via symbol -> UniProt (mygene) -> Reactome ContentService.
            r = requests.get("https://mygene.info/v3/query",
                             params={"q": f"symbol:{g}", "species": "human",
                                     "fields": "uniprot.Swiss-Prot"}, timeout=20).json()
            acc = r["hits"][0].get("uniprot", {}).get("Swiss-Prot") if r.get("hits") else None
            if isinstance(acc, list):
                acc = acc[0]
            if not acc:
                out = f"No annotations found for {g}."
            else:
                resp = requests.get(f"https://reactome.org/ContentService/data/mapping/UniProt/{acc}/pathways",
                                    params={"species": "9606"}, headers={"Accept": "application/json"},
                                    timeout=20)
                pw = resp.json() if resp.status_code == 200 else []
                out = "; ".join(f"{i['stId']}: {i['displayName']}" for i in pw[:25]) if pw else \
                    "No reactome pathways found for this gene."
        except Exception as e:  # network hiccup: report, never crash the run
            out = f"Reactome lookup failed ({type(e).__name__})."
        with self._lock:
            self._reactome[g] = out
        return out

    def feature_neighbors(self, screen, g, tested):
        t = self.tasks[screen]
        idx = {n: i for i, n in enumerate(t.names)}
        if g not in idx:
            return f"Gene {g} not in the STRING embedding"
        X = t.Xp / (np.linalg.norm(t.Xp, axis=1, keepdims=True) + 1e-12)
        sim = X @ X[idx[g]]
        out = []
        for i in np.argsort(-sim):
            n = t.names[i]
            if n != g and n not in tested:
                out.append(n)
            if len(out) == 10:
                break
        return ", ".join(out)

    def model_ranking(self, screen, arg, tested):
        from sklearn.linear_model import RidgeCV
        t = self.tasks[screen]
        try:
            k = int(re.findall(r"\d+", arg)[0])
        except IndexError:
            k = 50
        k = max(1, min(100, k))
        obs = np.array([i for i, n in enumerate(t.names) if n in tested])
        if len(obs) < 5:
            return "Not enough measured genes to fit the model."
        cand = np.array([i for i, n in enumerate(t.names) if n not in tested])
        m = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(t.Xp[obs], t.y[obs])
        pred = m.predict(t.Xp[cand])
        return ", ".join(t.names[cand[i]] for i in np.argsort(-pred)[:k])

    def call(self, screen, name, arg, tested):
        arg = arg.strip().strip("<>[]`'\" .")
        if name == "Gene Search":
            return self.gene_search(arg.upper())
        if name == "Reactome Pathways":
            return self.reactome(arg.upper())
        if name == "Feature Neighbors":
            return self.feature_neighbors(screen, arg.upper(), tested)
        return self.model_ranking(screen, arg, tested)


def parse_tool_calls(completion, allowed=None):
    head = re.split(r"Solution\s*:", completion, maxsplit=1)[0]
    calls = []
    for name, arg in TOOL_RE.findall(head):
        name = CANON[name.lower()]
        if allowed is not None and name not in allowed:
            continue        # not offered in this arm: treated as no call
        arg = arg.strip()
        if arg.lower() in ("none", "") or "<" in arg:
            continue
        calls.append((name, arg))
    return calls


def revise_with_tools(llm, tools, screen, prior1, num_genes=128, turns=5, max_calls=4,
                      prompt_tries=20, log=None, allowed=None):
    """BDA round two (feedback on (1)) with tools. Returns (genes, tool_calls, usage)."""
    usage = Usage()
    say = (lambda s: print(s, file=log, flush=True)) if log else (lambda s: None)
    rp = research_problem(screen.task_description, screen.measurement, num_genes)
    allowed = list(TOOL_LINES) if allowed is None else allowed
    head = TOOL_PROMPT.format(research_problem=rp, turns=turns,
                              tool_lines="\n".join(TOOL_LINES[n] for n in TOOL_LINES if n in allowed))
    sampled = list(prior1)
    hits = list(set(sampled).intersection(screen.hits))
    prompt = "Step 1\n " + head + "\nNow let's start!\n\n"
    prompt += _readout_prompt(llm, screen, sampled, hits, [], rp, usage, log)
    prompt += instructions(num_genes)
    tested = set(sampled)

    obs_text, calls_log, turns_used = "", [], 0
    curr, remain_summary, num_pick, new_round = [], None, None, None
    prompt_update = ""
    for itr in range(prompt_tries + turns):
        base = prompt + obs_text
        if turns_used >= turns:
            base += "\n You have used all your tool calls. Give the final Solution now (write \"None\" under Tool Calls)."
        completion = llm.chat(base + prompt_update, usage=usage)
        say(f"--- try {itr}\n{completion}")
        calls = parse_tool_calls(completion, allowed)
        if calls and turns_used < turns:
            turns_used += 1
            obs_text += f"\n\n Tool results (answer {turns_used} of {turns} with tool calls):"
            for name, arg in calls[:max_calls]:
                res = tools.call(screen.name, name, arg, tested)
                calls_log.append({"tool": name, "arg": arg, "result": res})
                obs_text += f"\n {name}: {arg}\n Result: {res}"
            continue
        pred = _parse_solution(completion)
        if pred is None:
            prompt_update = ""
            continue
        valid = list(set(pred).intersection(screen.measured))
        dropped = set(pred) - set(valid)
        curr = curr + list(set(valid) - tested - set(curr))
        if len(curr) >= num_genes:
            new_round = curr[:num_genes]
            break
        prompt_update = ("\n You have so far predicted {} out of the "
                         "required {} genes for this round. These "
                         "were: \n".format(len(curr), num_genes) + str(curr) +
                         "\n Please add {} more genes to this list. "
                         "Remember not to include previously "
                         "tested genes including: \n ".format(num_genes - len(curr)) +
                         str(list(dropped)))
        if itr >= prompt_tries + turns - 4:      # BDA's abridged-list fallback, last 4 tries
            if remain_summary is None:
                num_pick = num_genes - len(curr)
                remain_summary = _summarize_remaining(llm, list(screen.measured - tested), usage)
            else:
                remain_summary = list(set(remain_summary).difference(set(curr)))
            prompt_update = _gene_choices_prompt(prompt_update, num_pick, remain_summary)
    if new_round is None:
        new_round = curr          # keep the partial list (recorded as such)
    return new_round, calls_log, usage.as_dict()


def main(a):
    screens = a.screens.split(",")
    root = os.path.join(HERE, "hroot")
    llm = make_llm(a.model, base_url=a.base_url, max_tokens=3000)
    if not llm.is_api:
        llm.backend.ping()
    tools = Tools(root, screens) if any(x != "notools" for x in a.arms.split(",")) else None
    jobs = [(s, arm, k) for s in screens for arm in a.arms.split(",") for k in range(a.reps)]
    os.makedirs(os.path.join(HERE, "logs", "transcripts"), exist_ok=True)

    def work(job):
        s, arm, k = job
        out = os.path.join(HERE, "results", "revisions", arm, f"{s}__r{k}.json")
        if os.path.exists(out):
            return
        os.makedirs(os.path.dirname(out), exist_ok=True)
        prior1 = json.load(open(os.path.join(root, "priors", "gene", "qwen2.5-32b", f"{s}.json")))["nominated"]
        screen = Screen(s, raw_dir=os.path.join(REPO, "raw", "gene"))
        t0 = time.time()
        with open(os.path.join(HERE, "logs", "transcripts", f"{arm}_{s}_r{k}.log"), "w") as log:
            if arm == "notools":
                rec = run_bda(llm, screen, steps=2, log=log, resume={"rounds": [prior1]})
                genes, calls, usage = rec["rounds"][1], [], rec["usage"]
            else:
                genes, calls, usage = revise_with_tools(llm, tools, screen, prior1, log=log,
                                                        turns=a.turns,
                                                        allowed=arm_tools(arm, list(TOOL_LINES)))
        json.dump({"model": llm.model, "screen": s, "arm": arm, "rep": k,
                   "rounds": [prior1, genes], "tool_calls": calls, "usage": usage,
                   "seconds": time.time() - t0}, open(out, "w"))
        print(f"  {arm:8s} {s:28s} r{k}: {len(genes)} genes, {len(calls)} tool calls, "
              f"{usage['requests']} requests, {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(work, j) for j in jobs]:
            try:
                f.result()
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
    print("usage:", llm.usage.as_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-32b")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--screens", default="IFNG,IL2")
    ap.add_argument("--arms", default="notools,tools",
                    help="notools, tools, only_<tool slug>, group_stat, group_domain (tools_lib.arm_tools)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--turns", type=int, default=5, help="answers with tool calls allowed")
    ap.add_argument("--workers", type=int, default=10)
    main(ap.parse_args())
