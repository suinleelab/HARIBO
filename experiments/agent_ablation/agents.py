"""Re-querying closed-loop agents (10 rounds, LLM asked every round) with and without tools.

The no-tool arm IS the paper's agent baseline, called unchanged:
    gene      haribo.agents.gene_bda.run_bda          (BioDiscoveryAgent harness, 128 genes / round)
    protein   haribo.agents.pool_agent.run_pool_agent (variant names, batch n // 20)
    antibody  haribo.agents.pool_agent.run_pool_agent (Ab ids, batch n // 20)
    lcbench   experiments/lcbench/llm_lcbench.run_agent  (20 configurations / round)

A tool arm runs the same agent with the same prompt, plus, in EVERY round, the tools of
experiments/tool_augment (same names, descriptions and implementations) offered BDA-style before
the round's batch is given: the model writes "<Tool>: <arg>" lines, the harness runs them and
appends the results, and the model is asked again, for at most TURNS answers with tool calls and
MAX_CALLS calls per answer (the tool_augment budget, 5 x 4), now per round. Tools see exactly what
has been measured so far. Which tools an arm gets is tools_lib.arm_tools (notools, tools,
only_<tool>, group_stat, group_domain).
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(EXP)
TA = os.path.join(EXP, "tool_augment")
LCB = os.path.join(EXP, "lcbench")
for p in (REPO, TA, LCB):
    if p not in sys.path:
        sys.path.insert(0, p)

from haribo.agents.gene_bda import (_gene_choices_prompt, _parse_solution,  # noqa: E402
                                    _readout_prompt, _summarize_remaining, instructions,
                                    research_problem, run_bda)
from haribo.agents.pool_agent import _Domain, run_pool_agent  # noqa: E402
from haribo.llm import Usage  # noqa: E402
from tools_lib import TaskTools, arm_tools  # noqa: E402

TURNS, MAX_CALLS = 5, 4          # tool_augment budget, applied per round
RESULT_CHARS = 1500              # per tool result, as in tool_augment's dense revision
OBS_CHARS = 30000                # cap on the tool-result block of one round (context safety)


def bare_calls(text, names, stop):
    """With ONE tool offered, Qwen often lists only the arguments under "Tool Calls:" ("46" instead
    of "Position Data: 46"); read each such line as a call to that tool."""
    if len(names) != 1:
        return []
    m = re.search(r"Tool Calls\s*:(.*?)(?:" + stop + r"|\Z)", text, re.S | re.I)
    out = []
    for line in (m.group(1) if m else "").splitlines():
        a = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip("`")
        if not a or a.lower() in ("none", "pending", "n/a") or "<" in a or len(a) > 60:
            continue
        out.append((names[0], a))
    return out


def _tail(s, n=OBS_CHARS):
    return s if len(s) <= n else "\n[earlier tool results omitted]\n" + s[-n:]


def tool_names(domain):
    if domain == "gene":
        import revise
        return list(revise.TOOL_LINES)
    if domain == "lcbench":
        import revise_lcbench
        return [n for n, _, _ in revise_lcbench.SPECS]
    kind = "protein" if domain.startswith("protein") else domain
    return [s[0] for s in TaskTools.SPECS[kind]]


def arms_for(domain):
    names = tool_names(domain)
    stat = [n for n in names if n in ("Feature Neighbors", "Model Ranking")]
    dom = [n for n in names if n not in stat]
    slug = lambda n: n.lower().replace(" ", "_")                            # noqa: E731
    return (["notools", "tools"] + [f"only_{slug(n)}" for n in dom + stat]
            + ["group_domain", "group_stat"])


# ============================================================================ gene
_GENE_TOOLS = {}


def gene_tools(screens):
    import revise
    key = tuple(sorted(screens))
    if key not in _GENE_TOOLS:
        _GENE_TOOLS[key] = revise.Tools(None, list(key))
    return _GENE_TOOLS[key]


def gene_agent(llm, screen, arm, tools=None, steps=10, num_genes=128, prompt_tries=20, log=None):
    """BDA for `steps` rounds; arm != notools adds the tool_augment gene tools every round.
    Returns {"rounds": [[gene, ...] per round], "tool_calls": [[...] per round], "usage"}."""
    if arm == "notools":
        rec = run_bda(llm, screen, steps=steps, num_genes=num_genes, log=log)
        return {"rounds": rec["rounds"], "tool_calls": [[] for _ in rec["rounds"]],
                "usage": rec["usage"], "round_usage": rec["round_usage"]}
    import revise
    allowed = arm_tools(arm, list(revise.TOOL_LINES))
    usage = Usage()
    say = (lambda s: print(s, file=log, flush=True)) if log else (lambda s: None)
    rp = research_problem(screen.task_description, screen.measurement, num_genes)
    head = revise.TOOL_PROMPT.format(research_problem=rp, turns=TURNS, tool_lines="\n".join(
        revise.TOOL_LINES[n] for n in revise.TOOL_LINES if n in allowed))
    rounds, hits_history, calls_rounds = [], [], []
    for step in range(steps):
        sampled = [g for r in rounds for g in r]
        tested = set(sampled)
        prompt = "Step {}\n ".format(step) + head
        prompt += "" if step > 3 else "\nNow let's start!\n\n"
        if step > 0:
            hits = list(set(sampled).intersection(screen.hits))
            prompt += _readout_prompt(llm, screen, sampled, hits, hits_history, rp, usage, log)
            prompt += instructions(num_genes)
        obs, calls_log, used = "", [], 0
        curr, remain_summary, num_pick, new_round, update = [], None, None, None, ""
        total = prompt_tries + TURNS
        for itr in range(total):
            base = prompt + _tail(obs)
            if used >= TURNS:
                base += ("\n You have used all your tool calls. Give the final Solution now "
                         "(write \"None\" under Tool Calls).")
            completion = llm.chat(base + update, usage=usage)
            say(f"--- step {step} try {itr}\n{completion}")
            calls = revise.parse_tool_calls(completion, allowed) or \
                bare_calls(completion, allowed, r"\n\s*\d\.\s*Solution\s*:|Solution\s*:")
            if calls and used < TURNS:
                used += 1
                obs += f"\n\n Tool results (answer {used} of {TURNS} with tool calls):"
                for name, arg in calls[:MAX_CALLS]:
                    res = tools.call(screen.name, name, arg, tested)
                    calls_log.append({"tool": name, "arg": arg, "result": res[:RESULT_CHARS]})
                    obs += f"\n {name}: {arg}\n Result: {res}"
                continue
            pred = _parse_solution(completion)
            if pred is None:
                update = ""
                continue
            valid = list(set(pred).intersection(screen.measured))
            dropped = set(pred) - set(valid)
            curr = curr + list(set(valid) - tested - set(curr))
            if len(curr) >= num_genes:
                new_round = curr[:num_genes]
                break
            update = ("\n You have so far predicted {} out of the required {} genes for this round. "
                      "These were: \n".format(len(curr), num_genes) + str(curr) +
                      "\n Please add {} more genes to this list. Remember not to include previously "
                      "tested genes including: \n ".format(num_genes - len(curr)) + str(list(dropped)))
            if itr >= total - 4:                 # BDA's abridged-list fallback, last 4 tries
                if remain_summary is None:
                    num_pick = num_genes - len(curr)
                    remain_summary = _summarize_remaining(llm, list(screen.measured - tested), usage)
                else:
                    remain_summary = list(set(remain_summary).difference(set(curr)))
                update = _gene_choices_prompt(update, num_pick, remain_summary)
        rounds.append(new_round if new_round is not None else [])   # as run_bda: nothing if exhausted
        calls_rounds.append(calls_log)
        print(f"  [{screen.name} {arm}] round {step + 1}: {len(rounds[-1])} genes, "
              f"{len(calls_log)} tool calls", flush=True)
    return {"rounds": rounds, "tool_calls": calls_rounds, "usage": usage.as_dict()}


# ============================================================================ protein / antibody
DENSE_FMT = ("\nYou may call the tools above before choosing. Respond in this format exactly:\n"
             "Tool Calls: zero or more tool call lines as described above (write \"None\" when you "
             "are ready to choose).\n"
             "Answer: the {b} {what} you would measure next, one per line, bare {item} only "
             "(write \"Pending\" while you are still calling tools).\n")
SYS_TOOLS = {
    "protein": ("You are a protein engineer choosing which variants to assay next. You may first call "
                "tools; your final Answer lists variant names only, one per line, no commentary."),
    "antibody": ("You are an antibody engineer choosing which variants to assay next. You may first "
                 "call tools; your final Answer lists candidate IDs only, one per line, no commentary."),
}


def dense_agent(llm, task, arm, rounds=10, seed=0, log=None):
    """Pool agent (protein / antibody). Returns the run_pool_agent record (+ tool_calls)."""
    if arm == "notools":
        rec = run_pool_agent(llm, task, rounds=rounds, seed=seed, log=log)
        rec["tool_calls"] = [[] for _ in rec["rounds"]]
        return rec
    D = _Domain(task)
    kind = "protein" if task.domain.startswith("protein") else "antibody"
    what, item = ("variants", "variant names such as A123V") if kind == "protein" else \
        ("candidates", "IDs such as Ab0042")
    y, ih, n, b = task.y, task.is_hit, task.n, task.batch
    y_z = (y - y.mean()) / (y.std() + 1e-9)
    rng = np.random.default_rng(seed)
    usage = Usage()
    taken, batches, curve, fills, calls_rounds = [], [], [], [], []
    for r in range(rounds):
        seen = set(taken)
        remaining = [i for i in range(n) if i not in seen]
        rows = "\n".join(f"  {D.labels[i]}  {y_z[i]:+.2f}  {'HIT' if ih[i] else '-'}"
                         for i in taken[-120:])
        fb = D.fb_none if not taken else D.fb.format(
            rows=rows, nh=int(sum(bool(ih[i]) for i in taken)), nm=len(taken))
        text = D.tmpl.format(assay=task.name, npool=len(remaining),
                             pool=D.pool_text(remaining), feedback=fb, b=b)
        # same prompt; its answer-only rule becomes the Answer section of the tool format
        text = text.split("\nRules:")[0] + ("\nRules: choose only from the pool, never repeat one "
                                            "already measured, give exactly {} in the Answer.\n".format(b))
        tools = TaskTools(task, taken, D.labels, arm=arm)
        prompt = text + "\n" + tools.describe(MAX_CALLS, TURNS, "") + DENSE_FMT.format(b=b, what=what, item=item)
        obs, used, calls_log, pick = "", 0, [], []
        for it in range(TURNS + 3):
            extra = ("\nYou have used all your tool calls. Give the Answer now (write \"None\" under "
                     "Tool Calls).\n") if used >= TURNS else ""
            out = llm.chat(prompt + _tail(obs) + extra, system=SYS_TOOLS[kind], temperature=0.7,
                           usage=usage, max_tokens=max(600, 200 + D.tok_per * b))
            if log:
                print(f"--- {task.name} round {r + 1} turn {it}\n{out}", file=log, flush=True)
            calls = tools.parse_calls(out, stop_at=r"Answer\s*:") or \
                bare_calls(out, [x[0] for x in tools.specs], r"Answer\s*:")
            if calls and used < TURNS:
                used += 1
                obs += f"\nTool results (answer {used} of {TURNS} with tool calls):"
                for name, arg in calls[:MAX_CALLS]:
                    res = tools.call(name, arg)[:RESULT_CHARS]
                    calls_log.append({"tool": name, "arg": arg, "result": res})
                    obs += f"\n{name}: {arg}\nResult: {res}"
                continue
            m = re.search(r"Answer\s*:(.*)", out, re.S | re.I)
            pick = D.parse(m.group(1) if m else out, seen)[:b]
            if pick:
                break
            used = TURNS                      # nothing usable yet: ask for the final Answer
        short = b - len(pick)
        if short > 0:
            pool = [i for i in remaining if i not in set(pick)]
            pick += [int(i) for i in rng.choice(pool, min(short, len(pool)), replace=False)]
        fills.append(short / b)
        taken += [int(i) for i in pick]
        batches.append([int(i) for i in pick])
        calls_rounds.append(calls_log)
        curve.append(float(ih[np.array(taken, int)].sum()) / task.n_hit)
    return {"model": llm.model, "task": task.name, "rounds": batches, "curve": curve,
            "fill_rate": float(np.mean(fills)), "tool_calls": calls_rounds, "usage": usage.as_dict()}


# ============================================================================ LCBench
def lcbench_agent(llm, ds, arm, seed, rounds=10, k=20, tries=3, log=None):
    import llm_lcbench as L
    import revise_lcbench as RL
    if arm == "notools":
        rec = L.run_agent(llm, ds, seed, rounds=rounds, k=k, tries=tries)
        rec["tool_calls"] = [[] for _ in rec["rounds"]]
        return rec
    t = L.load_task("lcbench", ds, L.ROOT)
    U, raw = t.extra["hp_unit"], t.extra["hp_raw"]
    rng = np.random.default_rng(1000 + seed)
    usage, sel, out_rounds, filled, calls_rounds = Usage(), np.zeros(t.n, bool), [], [], []
    labels = [f"C{i:04d}" for i in range(t.n)]
    for r in range(rounds):
        obs_idx = np.where(sel)[0]
        if len(obs_idx):
            order = obs_idx[np.argsort(-t.y[obs_idx])]
            hist = "Configurations evaluated so far (best first), with validation accuracy (%):\n" + \
                   "\n".join(f"{labels[i]}: {L.fmt_cfg(raw[i])} -> {t.y[i]:.2f}" for i in order) + "\n"
        else:
            hist = "No configuration has been evaluated yet.\n"
        text = L.AGENT_PROMPT.format(desc=L.describe(ds), setup=L.SETUP, space=L.SPACE_TXT,
                                     history=hist, r=r + 1, rounds=rounds, k=k)
        text = text.split("\nRespond with only a JSON list")[0]
        tools = RL.LcbTools(t, obs_idx.tolist(), arm)
        prompt = (text + "\n" + tools.describe(MAX_CALLS, TURNS)
                  + "\nRespond in this format exactly:\nTool Calls: zero or more tool call lines as "
                    "described above (write \"None\" when you are ready).\nAnswer: only a JSON list of "
                  + f"{k} objects, each of the form " + '{"batch_size": <int>, "learning_rate": <float>, '
                    '"momentum": <float>, "weight_decay": <float>, "num_layers": <int>, "max_units": <int>, '
                    '"max_dropout": <float>} (write "Pending" while you are still calling tools).\n')
        obs, used, calls_log, props = "", 0, [], None
        for it in range(TURNS + tries):
            extra = ("\nYou have used all your tool calls. Give the Answer now (write \"None\" under "
                     "Tool Calls).\n") if used >= TURNS else ""
            out = llm.chat(prompt + _tail(obs) + extra, usage=usage, max_tokens=3000)
            if log:
                print(f"--- {ds} s{seed} round {r + 1} turn {it}\n{out}", file=log, flush=True)
            calls = tools.parse_calls(out, stop_at=r"Answer\s*:") or \
                bare_calls(out, [x[0] for x in tools.specs], r"Answer\s*:")
            if calls and used < TURNS:
                used += 1
                obs += f"\n\nTool results (answer {used} of {TURNS} with tool calls):"
                for name, arg in calls[:MAX_CALLS]:
                    res = tools.call(name, arg)[:2000]
                    calls_log.append({"tool": name, "arg": arg, "result": res})
                    obs += f"\n{name}: {arg}\nResult: {res}"
                continue
            m = re.search(r"Answer\s*:(.*)", out, re.S | re.I)
            props = L.extract_json(m.group(1) if m else out, "list")
            if isinstance(props, list) and props:
                break
            used = TURNS
        picks = []
        for p in (props or [])[:k]:
            try:
                u = np.array([np.clip(L.unit(nm, max(float(p[nm]), 1e-12)), 0, 1) for nm in L.NAMES])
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
        calls_rounds.append(calls_log)
    return {"model": llm.model, "dataset": ds, "seed": seed, "rounds": out_rounds,
            "random_filled": filled, "tool_calls": calls_rounds, "usage": usage.as_dict()}
