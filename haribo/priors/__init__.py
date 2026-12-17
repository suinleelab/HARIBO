"""Eliciting an AI co-scientist prior once, before the first experiment.

    rec = elicit(llm, task)            # -> dict to save with haribo.data.save_prior

gene      round one of the BDA harness; the prior is the nominated gene list
protein   the model rates every single mutant 0-10
antibody  the model rates every antibody 0-10
"""
from ..agents.gene_bda import Screen, run_bda
from .llm_scoring import LowCoverage, score_antibody, score_protein


def elicit(llm, task, log=None, **kw):
    if task.domain == "gene":
        rec = run_bda(llm, Screen(task.name), steps=1, log=log, **kw)
        return {"kind": "nomination", "model": llm.model, "nominated": rec["rounds"][0],
                "usage": rec["usage"]}
    if task.domain.startswith("protein"):
        return score_protein(llm, task, **kw)
    if task.domain == "antibody":
        return score_antibody(llm, task, **kw)
    raise ValueError(task.domain)


__all__ = ["elicit", "LowCoverage"]
