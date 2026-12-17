"""Self-contained tests: the surrogate math, the loop, and the LLM-facing parsers (fake LLM)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haribo.data import Task  # noqa: E402
from haribo.loop import run_curve  # noqa: E402
from haribo.methods import METHODS, zs  # noqa: E402
from haribo.surrogate import haribo_fit  # noqa: E402


def synthetic(gamma, n=2000, d=10, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    pi = 0.5 * X[:, 0] + rng.normal(size=n)          # prior partly explained by phi
    y = X @ rng.normal(size=d) * 0.5 + gamma * (pi - 0.5 * X[:, 0]) + 0.5 * rng.normal(size=n)
    return zs(X), zs(pi), y


def test_trust_close_to_partial_ridge():
    """gamma agrees with the explicit ridge that leaves the [1, pi] block unpenalized (Eq. 1)."""
    from sklearn.linear_model import RidgeCV
    from haribo.surrogate import CV_GRID
    X, pi, y = synthetic(1.0)
    obs, cand = np.arange(300), np.arange(300, 2000)
    _, gamma = haribo_fit(X, pi, obs, cand, y)
    alpha = RidgeCV(alphas=CV_GRID).fit(X[obs], y[obs]).alpha_
    U = np.column_stack([np.ones(300), pi[obs], X[obs]])
    P = np.diag([0, 0] + [alpha] * X.shape[1])
    theta = np.linalg.solve(U.T @ U + P, U.T @ y[obs])
    assert abs(gamma - theta[1]) < 0.05


@pytest.mark.parametrize("g,sign", [(1.0, 1), (-1.0, -1), (0.0, 0)])
def test_trust_sign(g, sign):
    X, pi, y = synthetic(g)
    _, gamma = haribo_fit(X, pi, np.arange(500), np.arange(500, 600), y)
    if sign == 0:
        assert abs(gamma) < 0.15
    else:
        assert np.sign(gamma) == sign and abs(gamma) > 0.5


def test_loop_all_methods_and_adversarial_robustness():
    X, pi, y = synthetic(-1.5, n=1500)
    hit = y >= np.quantile(y, 0.95)
    rec = {m: np.mean([run_curve(X, pi, y, hit, m, 60, rounds=6, seed=s)[-1] for s in range(3)])
           for m in METHODS}
    assert all(0 <= v <= 1 for v in rec.values())
    assert rec["haribo"] > rec["blend"] and rec["haribo"] >= rec["bo"] - 0.02


def test_reproducible():
    X, pi, y = synthetic(1.0, n=800)
    hit = y >= np.quantile(y, 0.95)
    assert run_curve(X, pi, y, hit, "haribo", 40, seed=7) == \
        run_curve(X, pi, y, hit, "haribo", 40, seed=7)


# --------------------------------------------------------------- fake-LLM harness tests
class FakeLLM:
    is_api = True
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, prompt, system=None, usage=None, **kw):
        self.prompts.append(prompt)
        if usage is not None:
            usage.add(10, 5)
        r = self.replies.pop(0) if self.replies else ""
        return r(prompt) if callable(r) else r


def test_bda_tops_up_until_full(tmp_path):
    import json
    import pandas as pd
    from haribo.agents.gene_bda import Screen, run_bda
    genes = [f"G{i}" for i in range(50)]
    raw = tmp_path / "raw"; (raw / "task_prompts").mkdir(parents=True)
    pd.DataFrame({"Gene": genes, "Score": np.arange(50.0)}).to_csv(raw / "ground_truth_T.csv",
                                                                   index=False)
    np.save(raw / "topmovers_T.npy", np.array(genes[:5]))
    json.dump({"Task": "do x", "Measurement": "y"}, open(raw / "task_prompts" / "T.json", "w"))
    llm = FakeLLM(["1. Reflection: r\n2. Research Plan: p\n3. Solution: 1. G1, 2. G2, 3. FAKE1",
                   "Solution: G3, G4, G5"])
    rec = run_bda(llm, Screen("T", raw_dir=str(raw)), steps=1, num_genes=5)
    assert sorted(rec["rounds"][0]) == ["G1", "G2", "G3", "G4", "G5"]
    assert rec["usage"]["requests"] == 2
    assert "Please add 3 more genes" in llm.prompts[1] and "FAKE1" in llm.prompts[1]
    assert llm.prompts[0].startswith("Step 0\n You are a scientist")


def test_pool_agent_protein_parse_and_fill():
    from haribo.agents.pool_agent import run_pool_agent
    n = 100
    names = [f"A{i + 1}V" for i in range(n)]
    y = np.arange(n, dtype=np.float32)
    t = Task("P", "protein", np.zeros((n, 2)), y, y >= 95, names, 5)
    llm = FakeLLM(["A100V\nA99V\nnonsense\nA98V"] * 10)
    rec = run_pool_agent(llm, t, rounds=2)
    assert rec["rounds"][0][:3] == [99, 98, 97] and len(rec["rounds"][0]) == 5
    assert rec["curve"][0] == 3 / 5 and np.isclose(rec["fill_rate"], (2 / 5 + 1) / 2)


def test_protein_scoring_fills_and_imputes():
    from haribo.priors.llm_scoring import score_protein
    n = 6
    t = Task("P", "protein", np.zeros((n, 2)), np.zeros(n, np.float32), np.zeros(n, bool),
             [f"A{i + 1}V" for i in range(n)], 2)
    llm = FakeLLM(["A1V: 1\nA2V: 2\nA3V: 3", "A4V: 4\nA5V: 5", ""])
    rec = score_protein(llm, t, chunk_size=6)
    assert rec["values"][:5] == [1, 2, 3, 4, 5] and rec["values"][5] == 3.0
    assert np.isclose(rec["answered"], 5 / 6)
