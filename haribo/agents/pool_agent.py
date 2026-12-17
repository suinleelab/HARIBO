"""A BDA-style re-querying agent for the protein and antibody domains (the 10-round baseline).

Each round the model sees the remaining pool and every candidate it has already proposed,
with that candidate's standardized measured value and whether it was a hit, and names the
next batch. Its cumulative hit recall is the agent's curve. Ported from the paper's
`protein_agent_loop.py` / `antibody_agent_loop.py` with the prompts unchanged.

An under-filled batch is topped up at random (the batch is spent either way) and the fill
rate is recorded. A refusal raises `Refused`: the task must be excluded, because a refused
agent would otherwise score as a random-fill agent.
"""
import re
from collections import Counter

import numpy as np

from ..llm import Refused, Usage

PROTEIN_SYS = ("You are a protein engineer choosing which variants to assay next. "
               "You must answer with variant names only, one per line, no commentary.")
PROTEIN_TMPL = """Deep mutational scan: {assay}
Goal: find the variants in the top 5% of measured fitness.

Candidate pool ({npool} single amino-acid substitutions, wild-type numbering):
{pool}
{feedback}
Propose the {b} variants from the pool that you would measure next.
Rules: choose only from the pool, never repeat a variant already measured, output exactly
{b} lines, each a bare variant name such as A123V. No numbering, no explanation."""
PROTEIN_FB_NONE = "\nNo variants have been measured yet.\n"
PROTEIN_FB = ("\nMeasured so far (fitness is standardized; HIT means top 5% of the whole assay):\n"
              "{rows}\nHits found: {nh} of {nm} measured.\n")

ANTIBODY_SYS = ("You are an antibody engineer choosing which variants to assay next. "
                "Answer with candidate IDs only, one per line, no commentary.")
ANTIBODY_TMPL = """Antibody developability assay: {assay}
Goal: find the variants in the top 5% of measured fitness.

Candidates ({npool}). Each line is an ID and how that variant differs from the pool's
most common heavy (H) and light (L) chain; "wt" means identical to it.
{pool}
{feedback}
Propose the {b} candidate IDs you would measure next.
Rules: choose only from the list, never repeat one already measured, output exactly {b}
lines, each a bare ID such as Ab0042. No numbering, no explanation."""
ANTIBODY_FB_NONE = "\nNothing has been measured yet.\n"
ANTIBODY_FB = ("\nMeasured so far (fitness standardized; HIT means top 5% of the assay):\n"
               "{rows}\nHits found: {nh} of {nm} measured.\n")
ANTIBODY_POOL_MAX = 1200          # larger pools do not fit one prompt

_MUT = re.compile(r"\b([A-Z]\d{1,5}[A-Z])\b")
_AB = re.compile(r"\bAB(\d{4})\b")


def fingerprints(seqs, tag, cap=6):
    """Positions where each chain differs from the pool's most common chain."""
    modal = Counter(seqs).most_common(1)[0][0]
    out = []
    for s in seqs:
        d = [f"{modal[i]}{i + 1}{s[i]}" for i in range(min(len(s), len(modal))) if s[i] != modal[i]]
        if len(s) != len(modal):
            d.append(f"len{len(s)}")
        out.append("wt" if not d else f"{tag}:" + ",".join(d[:cap]) + ("+" if len(d) > cap else ""))
    return out


class _Domain:
    def __init__(self, task):
        self.task = task
        if task.domain.startswith("protein"):
            self.sys, self.tmpl = PROTEIN_SYS, PROTEIN_TMPL
            self.fb_none, self.fb = PROTEIN_FB_NONE, PROTEIN_FB
            self.labels = list(task.names)
            self.tok_per = 12
            self.idx = {}
            for i, s in enumerate(self.labels):
                self.idx.setdefault(s, i)
        elif task.domain == "antibody":
            self.sys, self.tmpl = ANTIBODY_SYS, ANTIBODY_TMPL
            self.fb_none, self.fb = ANTIBODY_FB_NONE, ANTIBODY_FB
            fh = fingerprints([str(s) for s in task.extra["heavy"]], "H")
            fl = fingerprints([str(s) for s in task.extra["light"]], "L")
            self.labels = [f"Ab{i:04d}" for i in range(task.n)]
            self.desc = [f"Ab{i:04d}  {a}  {c}" for i, (a, c) in enumerate(zip(fh, fl))]
            self.tok_per = 10
        else:
            raise ValueError(task.domain)

    def pool_text(self, remaining):
        if self.task.domain.startswith("protein"):
            return ", ".join(self.labels[i] for i in remaining)
        return "\n".join(self.desc[i] for i in remaining)

    def parse(self, text, taken):
        out = []
        if self.task.domain.startswith("protein"):
            cands = (self.idx.get(m.group(1)) for m in _MUT.finditer(text.upper()))
        else:
            cands = (int(m.group(1)) for m in _AB.finditer(text.upper()))
        for i in cands:
            if i is not None and 0 <= i < self.task.n and i not in taken and i not in out:
                out.append(i)
        return out


def run_pool_agent(llm, task, rounds=10, seed=0, log=None):
    """Returns {"rounds", "curve", "fill_rate", "usage"}; raises Refused."""
    D = _Domain(task)
    y, ih, n, b = task.y, task.is_hit, task.n, task.batch
    y_z = (y - y.mean()) / (y.std() + 1e-9)
    rng = np.random.default_rng(seed)
    usage = Usage()
    taken, batches, curve, fills = [], [], [], []
    for r in range(rounds):
        seen = set(taken)
        remaining = [i for i in range(n) if i not in seen]
        rows = "\n".join(f"  {D.labels[i]}  {y_z[i]:+.2f}  {'HIT' if ih[i] else '-'}"
                         for i in taken[-120:])
        fb = D.fb_none if not taken else D.fb.format(
            rows=rows, nh=int(sum(bool(ih[i]) for i in taken)), nm=len(taken))
        text = D.tmpl.format(assay=task.name, npool=len(remaining),
                             pool=D.pool_text(remaining), feedback=fb, b=b)
        out = llm.chat(text, system=D.sys, temperature=0.7, usage=usage,
                       max_tokens=None if llm.is_api else 64 + D.tok_per * b)
        if log:
            print(f"--- {task.name} round {r + 1}\n{out}", file=log, flush=True)
        pick = D.parse(out, seen)[:b]
        short = b - len(pick)
        if short > 0:
            pool = [i for i in remaining if i not in set(pick)]
            pick += [int(i) for i in rng.choice(pool, min(short, len(pool)), replace=False)]
        fills.append(short / b)
        taken += [int(i) for i in pick]
        batches.append([int(i) for i in pick])
        curve.append(float(ih[np.array(taken, int)].sum()) / task.n_hit)
    return {"model": llm.model, "task": task.name, "rounds": batches, "curve": curve,
            "fill_rate": float(np.mean(fills)), "usage": usage.as_dict()}


def agent_eligible(task):
    if not task.eligible():
        return False
    if task.domain == "antibody":
        return task.n <= ANTIBODY_POOL_MAX and "heavy" in task.extra
    return task.domain.startswith("protein") and not all(s.isdigit() for s in task.names)


__all__ = ["run_pool_agent", "agent_eligible", "Refused"]
