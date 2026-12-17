"""The BioDiscoveryAgent (BDA) gene-perturbation harness, without tools.

A faithful port of `research_assistant.py --task perturb-genes-brief` + `tools.agent_loop`
(Roohani et al., 2025), the configuration the paper runs. One *round* asks the model for
`num_genes` genes in the fixed "Reflection / Research Plan / Solution" format; genes outside
the screen or already tested are dropped and the model is re-prompted ("Please add N more")
until the batch is full, so a round costs several requests.

  * HARIBO's gene prior is round one only: `run_bda(..., steps=1)`.
  * The re-querying agent baseline is `steps=10`, with every measured outcome fed back.

Kept from the original, deliberately: the prompt text byte for byte (including its typos),
the hash-ordered set arithmetic that assembles a batch, the abridged-gene-list fallback in
the last four tries, and the summarization branch once the readout exceeds 1,500 rows.
"""
import json
import os
import re

import numpy as np
import pandas as pd

from ..data import root_dir
from ..llm import Refused, Usage
from ..llm.base import diff

INITIAL_PROMPT = """You are a scientist working on problems in drug discovery.

Research Problem: {research_problem}

Always respond in this format exactly:

1. Reflection: Thoughts on previous results and next steps.
2. Research Plan: The full high level research plan, with current status and reasoning behind each proposed approach. It should be at most 5 sentences.
3. Solution: Propose a list of predicted genes to test separated by commas in this format: 1. <Gene name 1>, 2. <Gene name 2> ...
Do not include any genes from this prompt (since they're already tested).

"""


def research_problem(task_description, measurement, num_genes):
    return ("I'm planning to run a genome-wide CRISPR screen "
            "to {}. There are 18,939 possible  genes to perturb and I can only "
            "perturb {} genes at a time. For each "
            "perturbation, I'm able to measure out {} which "
            "will be referred to as the score. I can "
            "only do a few rounds of experimentation.".format(task_description, num_genes,
                                                              measurement))


def instructions(num_genes):
    return ("\n Based on these results and "
            "prior knowledge of biology, make the best "
            "possible prediction of the "
            "first {} genes that I should test to maximize "
            "the score. Use HGNC gene naming convention."
            "DO NOT PREDICT GENES THAT HAVE ALREADY BEEN TESTED"
            "".format(num_genes))


class Screen:
    """One CRISPR screen as the agent sees it: every gene in the screen, its score, its hits."""

    def __init__(self, name, raw_dir=None):
        raw = raw_dir or os.path.join(root_dir(), "raw", "gene")
        self.name = name
        self.ground_truth = pd.read_csv(os.path.join(raw, f"ground_truth_{name}.csv"),
                                        index_col=0)
        self.hits = set(np.load(os.path.join(raw, f"topmovers_{name}.npy"),
                                allow_pickle=True).tolist())
        p = json.load(open(os.path.join(raw, "task_prompts", f"{name}.json")))
        self.task_description, self.measurement = p["Task"], p["Measurement"]
        self.measured = set(self.ground_truth.index.values)


def _parse_solution(completion):
    m = re.search(r"Solution:([\s\S]*)", completion, re.MULTILINE)
    if m is None:
        return None
    genes = m.group(1).replace("\n", ",").split(",")
    genes = [g.strip(" \n[]") for g in genes]
    return [g.split(".")[-1].strip(" ") for g in genes]


def _summarize_remaining(llm, genes, usage, summary_size=20, bs=1000):
    """Original fallback: abridge the untested genes in blocks of 1,000 (one call each)."""
    out = []
    for i in range(0, len(genes), bs):
        b = genes[i:i + bs]
        prompt = f"""
                The full gene list is too long. Given this (partial) observation
                from gene {i + 1} to gene {i + 1 + bs}:
                ```
                {b}
                ```
                Generate a shorter list containing {summary_size}
                of these genes. Try to prioritize genes belonging to
                distinct pathways such that different biological
                processes and functions are comprehensively represented.
                Only print out the genes separated by commans. Do not
                include any additional information or explanation. Do
                not include any gene that is guessed rather than
                directly present in the list.
                """
        out.append(llm.chat(prompt, usage=usage))
    return [x.strip(" ") for x in ",".join(out).split(",")]


def _gene_choices_prompt(prompt, num_genes_pick, remaining):
    idx = prompt.find("Please add")
    prompt = prompt[:idx] if idx != -1 else ""
    return prompt + (" Please add {} more genes to this list from {}."
                     "\n Remember not to include any previously tested "
                     "genes. Begin this list with the word 'Solution:' "
                     "".format(num_genes_pick, remaining))


def _readout_prompt(llm, screen, sampled, hits, hits_history, rp, usage, log):
    gt = screen.ground_truth
    readout = gt.loc[sampled]
    if len(readout) < 1500:
        p = ("\n This is not your first round. All tested genes and "
             "their measured log fold change are: \n" + readout.drop(hits).to_string())
        p += ("\n You have successfully identified {} hits so "
              "far over all experiment cycles! The results for the "
              "hits are: \n".format(len(hits)) + gt.loc[hits].to_string())
        hits_history.append(len(hits))
        return p
    neg = llm.chat(rp + "\n Till now, these are all tested genes that are not hits along with "
                   "their scores: \n" + readout.drop(hits).to_string() +
                   "\n Summarize this in a few lines to find some common pattern in these which "
                   "will aid in the next steps of experimental design to maximize your "
                   "cumulative hits.", usage=usage)
    pos = llm.chat(rp + "\n Till now, you have identified the following genes as hits along "
                   "with their scores: \n" + gt.loc[hits].to_string() +
                   "\n Summarize this in a few lines to find some common pattern in these which "
                   "will aid in the next steps of experimental design to maximize your "
                   "cumulative hits.", usage=usage)
    p = ("\n This is not your first round. The summary of all tested genes and "
         "their measured log fold change are: \n" + neg)
    p += "\n The summary of these hits is the following: " + pos
    p += ("\n Keep this in mind while choosing genes to be perturbed for the next round as they "
          "should also have similar properties.")
    p += ("\n Till now, the progression of the number of cumulative hits is as follows: "
          + ", ".join(map(str, hits_history)))
    p += ("\n If you see the number of hits not increasing a lot over the past few rounds, "
          "rethink your design strategy to try to maximize these. One possibility could be that "
          "you are exploiting only one mode in the distribution and you might want to try some "
          "very different types of genes in order to find some different interesting possible "
          "pathways.")
    p += ("\n You have successfully identified {} hits so "
          "far over all experiment cycles! You will not be shown the results until "
          "the end of all the rounds, so design your strategy accordingly. \n".format(len(hits)))
    hits_history.append(len(hits))
    return p


def run_bda(llm, screen, steps=1, num_genes=128, prompt_tries=20, log=None, resume=None):
    """Run `steps` BDA rounds on `screen`. Returns a record with the per-round batches.

    record["rounds"][k] is the list of genes newly proposed in round k+1 (screen symbols,
    in the order the harness assembled them). `resume` is a previous record to extend.
    """
    usage = Usage()
    rp = research_problem(screen.task_description, screen.measurement, num_genes)
    head = INITIAL_PROMPT.format(research_problem=rp)
    rounds = [list(r) for r in (resume or {}).get("rounds", [])]
    per_round_usage = list((resume or {}).get("round_usage", []))
    hits_history = list((resume or {}).get("hits_history", []))
    say = (lambda s: print(s, file=log, flush=True)) if log else (lambda s: None)

    for step in range(len(rounds), steps):
        before = usage.snapshot()
        sampled = [g for r in rounds for g in r]
        prompt = "Step {}\n ".format(step) + head
        prompt += "" if step > 3 else "\nNow let's start!\n\n"
        if step > 0:
            hits = list(set(sampled).intersection(screen.hits))
            prompt += _readout_prompt(llm, screen, sampled, hits, hits_history, rp, usage, log)
            prompt += instructions(num_genes)

        prompt_try, curr, remain_summary, num_pick = prompt, [], None, None
        new_round = None
        for itr in range(prompt_tries):
            completion = llm.chat(prompt_try, usage=usage)
            say(f"--- step {step} try {itr}\n{completion}")
            pred = _parse_solution(completion)
            if pred is None:
                prompt_update = ""
            else:
                valid = list(set(pred).intersection(screen.measured))
                dropped = set(pred) - set(valid)
                curr = curr + list(set(valid) - set(sampled) - set(curr))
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
                if itr >= prompt_tries - 4:
                    if remain_summary is None:
                        num_pick = num_genes - len(curr)
                        remaining = list(screen.measured.difference(set(sampled)))
                        remain_summary = _summarize_remaining(llm, remaining, usage)
                    else:
                        remain_summary = list(set(remain_summary).difference(set(curr)))
                    prompt_update = _gene_choices_prompt(prompt_update, num_pick, remain_summary)
            prompt_try = prompt + prompt_update
        if new_round is None:          # tries exhausted: the original harness adds nothing
            new_round = []
        rounds.append(new_round)
        per_round_usage.append(diff(usage.snapshot(), before))
        print(f"  [{screen.name}] round {step + 1}: {len(new_round)} genes, "
              f"{usage.requests - before['requests']} requests", flush=True)

    total = Usage()
    for u in [(resume or {}).get("usage", {}), usage.as_dict()]:
        total.requests += u.get("requests", 0)
        total.input_tokens += u.get("input_tokens", 0)
        total.output_tokens += u.get("output_tokens", 0)
    return {"model": llm.model, "screen": screen.name, "num_genes": num_genes,
            "rounds": rounds, "hits_history": hits_history,
            "usage": total.as_dict(), "round_usage": per_round_usage}


__all__ = ["run_bda", "Screen", "Refused"]
