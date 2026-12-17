"""Dense LLM priors: the co-scientist rates every candidate 0-10 (protein, antibody).

Ported from the paper's `protein_llm_arm.py` / `antibody_llm_arm.py`; prompts unchanged.
Candidates are scored in chunks; anything the model silently omits is re-asked for up to
`fill_rounds` times, and what is still missing is imputed with the median (recorded as
`answered`). A task answered below `min_answered` is not recorded, so a later pass retries it
instead of inheriting an all-imputed (constant) prior.
"""
import re

import numpy as np

from ..llm import Refused, Usage

_LINE_MUT = re.compile(r"\s*([A-Z][0-9]+[A-Z])\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)")
_AB = re.compile(r"Ab(\d+):\s*([0-9]+(?:\.[0-9]+)?)")


class LowCoverage(Exception):
    pass


def protein_prompt(meta, chunk):
    return (
        f"You are an expert protein biochemist analyzing a deep mutational scanning experiment.\n"
        f"Protein: {meta['name']} (UniProt {meta['uniprot']}, organism: {meta['organism']}).\n"
        f"Measured property: {meta['assay']} ({meta['seltype']}). A HIGHER measured score means the "
        f"variant is MORE functional/stable/fit for this assay.\n\n"
        f"For each single mutation (format WT-position-MUT, e.g. A123P), predict its effect on the "
        f"measured property on a 0-10 scale: 0 = strongly decreases/abolishes, 5 = neutral, "
        f"10 = strongly increases. Use your knowledge of THIS specific protein's structure and "
        f"function. If you are unfamiliar with this protein, output 5.\n"
        f"Output EXACTLY one line per mutation as 'MUTATION: score'. No other text.\n\n"
        f"Mutations: " + ", ".join(chunk))


def antibody_prompt(prop, heavy, light):
    lines = "\n".join(f"Ab{j}: HEAVY={h} | LIGHT={l}" for j, (h, l) in enumerate(zip(heavy, light)))
    return (
        f"You are an antibody engineer assessing developability. Property: {prop}. "
        f"A HIGHER score means the antibody is MORE favorable for this property.\n"
        f"For each antibody, predict a 0-10 score (0=poor, 5=average, 10=excellent) "
        f"from its heavy (VH) and light (VL) sequences. Use your knowledge of antibody "
        f"biophysics (CDR composition, hydrophobicity, charge, liabilities). "
        f"If unsure, output 5.\nOutput EXACTLY one line per antibody as 'Ab<j>: score'.\n\n" + lines)


def _ask(llm, prompt, usage, max_tokens, retries=6):
    for _ in range(retries):
        try:
            return llm.chat(prompt, temperature=0.0, usage=usage,
                            max_tokens=None if llm.is_api else max_tokens)
        except Refused:
            return ""                  # leave the chunk missing; the fill pass retries it
        except Exception as e:         # transient server/network error
            if any(m in str(e).lower() for m in ("credit balance", "authentication",
                                                 "invalid x-api-key", "permission")):
                raise
            print("  retry:", str(e)[:80], flush=True)
    return ""


def _score(llm, items, chunk_size, make_prompt, parse, usage, max_tokens, fill_rounds):
    """items: list of candidate indices -> {index: score}."""
    out = {}

    def run(todo):
        for i in range(0, len(todo), chunk_size):
            chunk = todo[i:i + chunk_size]
            text = _ask(llm, make_prompt(chunk), usage, max_tokens)
            out.update(parse(text, chunk))

    run(items)
    for _ in range(fill_rounds):
        missing = [i for i in items if i not in out]
        if not missing:
            break
        before = len(out)
        run(missing)
        if len(out) == before:
            break
    return out


def score_protein(llm, task, chunk_size=40, fill_rounds=3, min_answered=0.5):
    meta = {k: str(task.extra.get(f"meta_{k}", "")) for k in
            ("name", "uniprot", "organism", "assay", "seltype")}
    names = task.names

    def parse(text, chunk):
        want = {names[i]: i for i in chunk}
        got = {}
        for line in (text or "").splitlines():
            m = _LINE_MUT.match(line.strip())
            if m and m.group(1) in want:
                got[want[m.group(1)]] = float(m.group(2))
        return got

    usage = Usage()
    got = _score(llm, list(range(task.n)), chunk_size,
                 lambda ch: protein_prompt(meta, [names[i] for i in ch]), parse, usage,
                 1500, fill_rounds)
    return _finish(llm, got, task, usage, min_answered)


def score_antibody(llm, task, chunk_size=10, fill_rounds=3, min_answered=0.5):
    heavy = [str(s) for s in task.extra["heavy"]]
    light = [str(s) for s in task.extra["light"]]
    prop = str(task.extra.get("meta_property", task.name))

    def parse(text, chunk):
        got = {}
        for m in _AB.finditer(text or ""):
            if int(m.group(1)) < len(chunk):
                got[chunk[int(m.group(1))]] = float(m.group(2))
        return got

    usage = Usage()
    got = _score(llm, list(range(task.n)), chunk_size,
                 lambda ch: antibody_prompt(prop, [heavy[i] for i in ch], [light[i] for i in ch]),
                 parse, usage, 600, fill_rounds)
    return _finish(llm, got, task, usage, min_answered)


def _finish(llm, got, task, usage, min_answered):
    v = np.array([got.get(i, np.nan) for i in range(task.n)], float)
    answered = float(np.isfinite(v).mean())
    if answered < min_answered:
        raise LowCoverage(f"{task.name}: answered {answered:.2f} < {min_answered}")
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    return {"kind": "dense", "model": llm.model, "values": v.astype(float).tolist(),
            "answered": answered, "usage": usage.as_dict()}
