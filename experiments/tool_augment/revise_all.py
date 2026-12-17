"""Given measured data (and tools), can the LLM
co-scientist fix its own prior?  All domains, one protocol.

  (1)       the paper's Qwen2.5-32B one-shot prior   priors/<domain>/qwen2.5-32b/<task>.json
  round 1   HARIBO's own round-one batch for seed s (half top-by-(1), half random; exactly the
            first batch of haribo.loop.run_curve), measured
  (2)       the model revises its prior after seeing those measurements
     notools  gene: BDA round two verbatim (run_bda resumed with round 1)
              protein / antibody: reflect on the measurements, then re-score every untested
              candidate 0-10 (paper's scoring prompt + feedback + its earlier score)
     tools    the same, plus the domain's tools (tools_lib.py), called BDA-style for up to
              4 answers x 4 calls before the final list / re-scoring

Output: results/revisions/<domain>/<arm>/<task>__s<seed>.json, transcripts in logs/transcripts/
Usage:  python revise_all.py --domain gene --reps 5          (seeds 0..4)
        python revise_all.py --domain protein_matched        (1 seed per assay)
        python revise_all.py --domain antibody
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [REPO, os.path.join(HERE, "..", "common"), HERE]
from haribo.agents.gene_bda import (Screen, _gene_choices_prompt, _parse_solution,  # noqa: E402
                                    _readout_prompt, _summarize_remaining, instructions,
                                    research_problem, run_bda)
from haribo.agents.pool_agent import fingerprints  # noqa: E402
from haribo.data import has_prior, list_tasks, load_task, raw_prior  # noqa: E402
from haribo.llm import Refused, Usage  # noqa: E402
from haribo.methods import score, zs  # noqa: E402
from haribo.priors.llm_scoring import _LINE_MUT  # noqa: E402
from pool_llm import make_llm_any  # noqa: E402
from tools_lib import TaskTools  # noqa: E402

ROOT = os.path.join(HERE, "hroot")
SOURCE = "qwen2.5-32b"
TURNS, MAX_CALLS = 5, 4      # same tool budget as the gene run (revise.py: turns=5, max_calls=4)
# the model often echoes the whole description before the score ("Ab0007 [H:Q5V,...]: 6"),
# so take the id at the start of the line and the number at the end of it
_LINE_AB = re.compile(r"^\s*Ab\s*0*(\d+)\b.*?[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*$", re.I | re.M)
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


# =================================================================== gene
TOOL_GENE_FMT = """Always respond in this format exactly:

1. Reflection: Thoughts on previous results and next steps.
2. Research Plan: The full high level research plan, with current status and reasoning behind each proposed approach. It should be at most 5 sentences.
3. Tool Calls: zero or more tool call lines as described above (write "None" when you are ready to give the final list).
4. Solution: Propose a list of predicted genes to test separated by commas in this format: 1. <Gene name 1>, 2. <Gene name 2> ... (write "Pending" while you are still calling tools)
Do not include any genes from this prompt (since they're already tested).

"""


def gene_tools(llm, tools, screen, sampled, num_genes=128, prompt_tries=20, log=None):
    usage = Usage()
    rp = research_problem(screen.task_description, screen.measurement, num_genes)
    head = ("You are a scientist working on problems in drug discovery.\n\nResearch Problem: "
            f"{rp}\n\n" + tools.describe(MAX_CALLS, TURNS, "gene") + "\n" + TOOL_GENE_FMT)
    hits = list(set(sampled).intersection(screen.hits))
    prompt = "Step 1\n " + head + "\nNow let's start!\n\n"
    prompt += _readout_prompt(llm, screen, sampled, hits, [], rp, usage, log)
    prompt += instructions(num_genes)
    tested = set(sampled)
    obs_text, calls_log, turns_used = "", [], 0
    curr, remain_summary, num_pick, new_round, prompt_update = [], None, None, None, ""
    total = prompt_tries + TURNS
    for itr in range(total):
        base = prompt + obs_text
        if turns_used >= TURNS:
            base += "\n You have used all your tool calls. Give the final Solution now (write \"None\" under Tool Calls)."
        completion = llm.chat(base + prompt_update, usage=usage, max_tokens=3000)
        if log:
            print(f"--- try {itr}\n{completion}", file=log, flush=True)
        calls = tools.parse_calls(completion)
        if calls and turns_used < TURNS:
            turns_used += 1
            obs_text += f"\n\n Tool results (answer {turns_used} of {TURNS} with tool calls):"
            for name, arg in calls[:MAX_CALLS]:
                res = tools.call(name, arg)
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
        prompt_update = ("\n You have so far predicted {} out of the required {} genes for this round. "
                         "These were: \n".format(len(curr), num_genes) + str(curr) +
                         "\n Please add {} more genes to this list. Remember not to include previously "
                         "tested genes including: \n ".format(num_genes - len(curr)) + str(list(dropped)))
        if itr >= total - 4:
            if remain_summary is None:
                num_pick = num_genes - len(curr)
                remain_summary = _summarize_remaining(llm, list(screen.measured - tested), usage)
            else:
                remain_summary = list(set(remain_summary).difference(set(curr)))
            prompt_update = _gene_choices_prompt(prompt_update, num_pick, remain_summary)
    return (new_round if new_round is not None else curr), calls_log, usage.as_dict()


def revise_gene(llm, task, prior1, r1, arm, log):
    screen = Screen(task.name, raw_dir=os.path.join(REPO, "raw", "gene"))
    sampled = [task.names[i] for i in r1]
    if arm == "notools":
        rec = run_bda(llm, screen, steps=2, log=log, resume={"rounds": [sampled]})
        genes, calls, usage = rec["rounds"][1], [], rec["usage"]
    else:
        tools = TaskTools(task, r1, list(task.names), arm=arm)
        genes, calls, usage = gene_tools(llm, tools, screen, sampled, log=log)
    return {"revised_genes": genes, "tool_calls": calls, "usage": usage}


# =================================================================== protein / antibody
def header(task):
    if task.domain.startswith("protein"):
        m = {k: str(task.extra.get(f"meta_{k}", "")) for k in ("name", "uniprot", "organism", "assay", "seltype")}
        return (f"You are an expert protein biochemist analyzing a deep mutational scanning experiment.\n"
                f"Protein: {m['name']} (UniProt {m['uniprot']}, organism: {m['organism']}).\n"
                f"Measured property: {m['assay']} ({m['seltype']}). A HIGHER measured score means the "
                f"variant is MORE functional/stable/fit for this assay.\n"), \
            "0 = strongly decreases/abolishes, 5 = neutral, 10 = strongly increases"
    prop = str(task.extra.get("meta_property", task.name))
    return (f"You are an antibody engineer assessing developability. Property: {prop}. "
            f"A HIGHER score means the antibody is MORE favorable for this property.\n"), \
        "0 = poor, 5 = average, 10 = excellent"


class Dense:
    def __init__(self, task, prior1, r1, rep="fingerprint"):
        self.task, self.p1, self.r1, self.rep = task, prior1, r1, rep
        self.protein = task.domain.startswith("protein")
        if self.protein:
            self.labels = list(task.names)
            self.desc = self.fb_desc = self.labels
        else:
            self.labels = [f"Ab{i:04d}" for i in range(task.n)]
            # cap=6 (the pool_agent default) truncates every diff list on the diverse natural-
            # antibody assays, leaving ~4% of candidates with IDENTICAL descriptions, which the
            # model then cannot score apart. cap=30 makes every candidate unique and still fits.
            fh = fingerprints([str(s) for s in task.extra["heavy"]], "H", cap=30)
            fl = fingerprints([str(s) for s in task.extra["light"]], "L", cap=30)
            # feedback rows stay compact whatever the scoring representation is
            self.fb_desc = [f"Ab{i:04d} [{a}; {c}]" for i, (a, c) in enumerate(zip(fh, fl))]
            if rep == "sequence":        # the paper's one-shot prompt: full VH / VL sequences
                self.desc = [f"Ab{i:04d} HEAVY={h} | LIGHT={l}" for i, (h, l) in
                             enumerate(zip([str(x) for x in task.extra["heavy"]],
                                           [str(x) for x in task.extra["light"]]))]
            else:
                self.desc = self.fb_desc
        self.head, self.scale = header(task)
        y = task.y
        self.y_z = (y - y.mean()) / (y.std() + 1e-9)
        tested = set(r1)
        self.untested = [i for i in range(task.n) if i not in tested]

    def feedback(self, cap=150):
        r1 = sorted(self.r1, key=lambda i: -self.y_z[i])
        if len(r1) > cap:
            r1 = r1[:cap // 2] + r1[-cap // 2:]
        rows = "\n".join(f"  {self.fb_desc[i]}  measured {self.y_z[i]:+.2f}  "
                         f"{'HIT' if self.task.is_hit[i] else '-'}  (your earlier score {self.p1[i]:g})"
                         for i in r1)
        nh = int(self.task.is_hit[self.r1].sum())
        what = "mutation" if self.protein else "antibody"
        return (f"\nBefore any experiment you scored every {what} in the pool from 0 to 10 ({self.scale}). "
                f"One round of {len(self.r1)} measurements is now available (values standardized over the "
                f"assay; HIT = top 5% of the whole pool){'; best and worst shown' if len(self.r1) > cap else ''}:\n"
                f"{rows}\nHits found: {nh} of {len(self.r1)} measured. The pool has {self.task.n} candidates; "
                f"{len(self.untested)} are untested.\n")

    def analyse(self, llm, tools, usage, log):
        base = self.head + self.feedback()
        fmt = ("\nAnalyse these results{} to decide how to revise your scores for the untested candidates.\n"
               "Respond in this format exactly:\n"
               "1. Reflection: what the measurements say about where your earlier scores were right or wrong.\n")
        if tools is None:
            prompt = base + fmt.format("") + \
                "2. Revision Notes: at most 10 concrete rules you will apply when re-scoring the untested candidates.\n"
            text = llm.chat(prompt, usage=usage, max_tokens=1500)
            if log:
                print(f"--- analysis\n{text}", file=log, flush=True)
            return text.strip(), [], ""
        prompt = base + "\n" + tools.describe(MAX_CALLS, TURNS, "") + fmt.format(" and use the tools") + \
            ("2. Tool Calls: zero or more tool call lines as described above (write \"None\" when you are done).\n"
             "3. Revision Notes: at most 10 concrete rules you will apply when re-scoring the untested "
             "candidates (write \"Pending\" while you are still calling tools).\n")
        obs, calls_log, turns, text = "", [], 0, ""
        for _ in range(TURNS + 2):
            extra = ("\nYou have used all your tool calls. Give your final Reflection and Revision Notes now "
                     "(write \"None\" under Tool Calls).\n") if turns >= TURNS else ""
            text = llm.chat(prompt + obs + extra, usage=usage, max_tokens=1500)
            if log:
                print(f"--- analysis turn {turns}\n{text}", file=log, flush=True)
            calls = tools.parse_calls(text, stop_at=r"Revision Notes\s*:")
            if calls and turns < TURNS:
                turns += 1
                obs += f"\nTool results (answer {turns} of {TURNS} with tool calls):"
                for name, arg in calls[:MAX_CALLS]:
                    res = tools.call(name, arg)[:1500]
                    calls_log.append({"tool": name, "arg": arg, "result": res})
                    obs += f"\n{name}: {arg}\nResult: {res}"
                continue
            notes = section(text, "Revision Notes", r"\Z")
            if notes and not notes.lower().startswith("pending"):
                break
            turns = TURNS      # notes still pending: force the final answer on the next pass
        return text.strip(), calls_log, section(text, "Revision Notes", r"\Z")

    # ---------------------------------------------------------------- re-scoring
    def parse_scores(self, text, part):
        """'<name>: score' lines -> {pool index: score}, restricted to this chunk."""
        got = {}
        if self.protein:
            idx = {self.labels[i]: i for i in part}
            for line in (text or "").splitlines():
                m = _LINE_MUT.match(line.strip())
                if m and m.group(1) in idx:
                    got[idx[m.group(1)]] = float(m.group(2))
        else:
            want = set(part)
            for m in _LINE_AB.finditer(text or ""):
                i = int(m.group(1))
                if i in want:
                    got[i] = float(m.group(2))
        return {i: min(10.0, max(0.0, v)) for i, v in got.items()}

    def rescore(self, llm, analysis, usage, log, chunk=None, fill_rounds=3):
        """Re-score every untested candidate 0-10 given the analysis (the paper's scale)."""
        chunk = chunk or (40 if self.protein else (10 if self.rep == "sequence" else 50))
        what = "mutation" if self.protein else "antibody"
        head = (self.head + self.feedback() + "\nYour analysis of those measurements:\n"
                + analysis.strip()
                + f"\n\nNow RE-SCORE untested {what}s on the same 0-10 scale ({self.scale}), applying "
                "what the measurements taught you: change a score where the data says the earlier one "
                "was wrong, keep it where the data does not speak to it.\n"
                "Output EXACTLY one line per candidate as 'NAME: score'. No other text.\n\n")
        got = {}

        def run(todo):
            for i in range(0, len(todo), chunk):
                part = todo[i:i + chunk]
                rows = "\n".join(f"{self.desc[j]} (earlier score {self.p1[j]:g})" for j in part)
                try:
                    text = llm.chat(head + rows, temperature=0.0, usage=usage,
                                    max_tokens=16 * len(part) + 200)
                except Refused:
                    continue
                if log:
                    print(f"--- rescore {self.labels[part[0]]}..{self.labels[part[-1]]}\n{text}",
                          file=log, flush=True)
                got.update(self.parse_scores(text, part))

        run(self.untested)
        for _ in range(fill_rounds):
            missing = [i for i in self.untested if i not in got]
            if not missing:
                break
            before = len(got)
            run(missing)
            if len(got) == before:
                break
        vals = np.asarray(self.p1, float).copy()     # anything unanswered keeps its earlier score
        for i, v in got.items():
            vals[i] = v
        return vals.tolist(), len(got) / max(1, len(self.untested))


def revise_dense(llm, task, prior1, r1, arm, log, rep="fingerprint"):
    d = Dense(task, prior1, r1, rep=rep)
    tools = None if arm == "notools" else TaskTools(task, r1, d.labels, prior1=prior1, arm=arm)
    usage = Usage()
    analysis, calls, _ = d.analyse(llm, tools, usage, log)
    values, answered = d.rescore(llm, analysis, usage, log)
    return {"revised_values": values, "answered": answered, "tool_calls": calls,
            "usage": usage.as_dict()}


# =================================================================== driver
def main(a):
    llm = make_llm_any(a.model, base_url=a.base_url, max_tokens=3000)
    if not llm.is_api:
        llm.backend.ping()
    names = a.tasks.split(",") if a.tasks else list_tasks(a.domain, ROOT)
    tasks = []
    for nm in names:
        t = load_task(a.domain, nm, ROOT)
        if t.eligible() and has_prior(t, SOURCE, ROOT):
            tasks.append(t)
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        tasks = [t for i, t in enumerate(tasks) if i % n == k]
    arms = a.arms.split(",")
    say(f"{a.domain}: {len(tasks)} tasks x {arms} x {a.reps} seed(s) = "
        f"{len(tasks) * len(arms) * a.reps} revisions")
    tdir = os.path.join(HERE, "logs", "transcripts")
    os.makedirs(tdir, exist_ok=True)
    jobs = [(t, arm, s) for t in tasks for arm in arms for s in range(a.reps)]

    def work(job):
        task, arm, seed = job
        out = os.path.join(HERE, "results", "revisions", a.tag or a.domain, arm,
                           f"{task.name}__s{seed}.json")
        if os.path.exists(out):
            return
        os.makedirs(os.path.dirname(out), exist_ok=True)
        prior1 = raw_prior(task, SOURCE, ROOT)
        r1 = round_one(task, prior1, seed)
        t0 = time.time()
        with open(os.path.join(tdir, f"{a.tag or a.domain}_{arm}_{task.name}_s{seed}.log"), "w") as log:
            rec = (revise_gene(llm, task, prior1, r1, arm, log) if a.domain == "gene"
                   else revise_dense(llm, task, prior1, r1, arm, log, rep=a.repr))
        rec.update({"model": llm.model, "repr": a.repr, "domain": a.domain, "task": task.name, "arm": arm,
                    "seed": seed, "round_one": r1, "seconds": time.time() - t0})
        json.dump(rec, open(out, "w"))
        cov = f"answered {100 * rec['answered']:.0f}%, " if "answered" in rec else ""
        say(f"  {arm:8s} {task.name[:46]:46s} s{seed}: {len(rec['tool_calls'])} tool calls, "
            f"{cov}{rec['usage']['requests']} requests, {time.time() - t0:.0f}s")

    with ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(work, j) for j in jobs]:
            try:
                f.result()
            except Exception as e:
                say(f"  FAILED: {type(e).__name__}: {e}")
    say(f"usage: {llm.usage.as_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="protein_matched",
                    choices=["gene", "protein_matched", "protein", "antibody"])
    ap.add_argument("--model", default="qwen2.5-32b")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--arms", default="notools,tools",
                    help="notools, tools, only_<tool slug>, group_stat, group_domain (tools_lib.arm_tools)")
    ap.add_argument("--reps", type=int, default=1, help="seeds 0..reps-1")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", default=None, help="k/n: take every n-th task starting at k")
    ap.add_argument("--repr", default="fingerprint", choices=["fingerprint", "sequence"],
                    help="antibody only: how candidates are shown when re-scoring")
    ap.add_argument("--tag", default=None, help="output under results/revisions/<tag>/ (default: domain)")
    main(ap.parse_args())
