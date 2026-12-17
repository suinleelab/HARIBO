"""Re-querying closed-loop agents (the "AI co-scientist, 10 rounds" baseline)."""
from .gene_bda import Screen, run_bda
from .pool_agent import agent_eligible, run_pool_agent


def run_agent(llm, task, rounds=10, seed=0, log=None):
    """Run the agent baseline on one task; returns a record whose "rounds" index the task."""
    if task.domain == "gene":
        rec = run_bda(llm, Screen(task.name), steps=rounds, log=log)
        pos = {g: i for i, g in enumerate(task.names)}
        rec["rounds_genes"] = rec["rounds"]
        rec["rounds"] = [[pos[g] for g in r if g in pos] for r in rec["rounds_genes"]]
        return rec
    return run_pool_agent(llm, task, rounds=rounds, seed=seed, log=log)


__all__ = ["run_agent", "run_bda", "run_pool_agent", "agent_eligible", "Screen"]
