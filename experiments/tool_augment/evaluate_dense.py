"""Score the protein / antibody revisions from revise_all.py (CPU only).

A. Did the revision fix the prior?  Over the UNTESTED candidates only (the ones the model
   re-scored), for the frozen prior (1) and each revised prior (2):
     rho        Spearman correlation with the measured value
     prec@b     hits among the top-b (b = the task's batch), against three references that
                see the same data: ESM2, BO-next (ridge on phi fitted to the round-one
                measurements) and the random rate
   plus tool usage, re-scoring coverage and cost.
B. Does the refreshed prior help the closed loop?  10 rounds, 20 seeds, bo / prior / pibo /
   lgbo / haribo, with prior (1) vs each revised (2).  (As in the gene report, the loop is
   replayed from scratch, so every seed inherits what seed 0's first batch taught the model.)

Usage:  python evaluate_dense.py --domain protein_matched
Writes results/<domain>_summary.json and results/<domain>_report.md
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
from haribo.data import load_task, raw_prior  # noqa: E402
from haribo.methods import score as score_fn  # noqa: E402
from haribo.methods import zs  # noqa: E402
from haribo.surrogate import ridge_predict  # noqa: E402

ROOT = os.path.join(HERE, "hroot")
SOURCE = "qwen2.5-32b"
METHODS = ["bo", "prior", "pibo", "lgbo", "haribo"]
SEEDS = range(20)


def prec_at_b(task, order_score, pool, b, draws=50, seed=0):
    """Hit rate among the top-b of `pool` ranked by `order_score` (higher first).

    The 0-10 priors take only ~6-8 distinct values, so the top-b cutoff almost always falls
    inside a block of ties. Plain argsort would break those ties by array index -- an arbitrary
    choice whose spread across tie-breaks (sd ~0.05) is larger than the differences being
    measured. Ties are therefore broken at random and averaged, as haribo.loop.run_curve does.
    """
    s = np.asarray(order_score, float)
    rng = np.random.default_rng(seed)
    eps = 1e-9 * (float(np.ptp(s)) or 1.0)
    return float(np.mean([task.is_hit[pool[np.argsort(-(s + rng.normal(0, eps, len(s))))[:b]]].mean()
                          for _ in range(draws)]))


def run_curve_fixed(Xp, prior, y, is_hit, method, batch, first, rounds=10, seed=0, n_hit=None):
    """run_curve with round one pinned to `first`, the batch the revision actually saw.

    Without pinning, seeds 1..19 start from first batches the revised prior never saw, so the
    revision carries information from seed 0's batch into runs that never measured it, which
    flatters (2) against (1). Pinning also gives every method the shared first batch that
    the realistic-budget setting, so the curves differ only in the weighting rule.
    """
    n = len(y)
    n_hit = int(is_hit.sum()) if n_hit is None else n_hit
    rng = np.random.default_rng(seed)
    sel = np.zeros(n, bool)
    sel[np.asarray(first, int)] = True
    rec = [float(is_hit[sel].sum()) / n_hit]
    for r in range(1, rounds):
        cand, obs = np.where(~sel)[0], np.where(sel)[0]
        if len(cand) == 0:
            rec.append(rec[-1])
            continue
        s = score_fn(method, Xp, prior, obs, cand, y, rng, batch, r, rounds)
        sel[cand[np.argsort(s + rng.normal(0, 1e-9, len(cand)))[::-1][:batch]]] = True
        rec.append(float(is_hit[sel].sum()) / n_hit)
    return rec


def part_a(task, recs):
    r1 = np.asarray(recs[0]["round_one"], int)
    pool = np.setdiff1d(np.arange(task.n), r1)
    b = task.batch
    p1 = raw_prior(task, SOURCE, ROOT)
    bo_next = ridge_predict(task.Xp, task.y, r1, pool)
    row = {"n": task.n, "n_hit": task.n_hit, "batch": b, "n_untested": len(pool),
           "r1_hits": int(task.is_hit[r1].sum()),
           "rho_1": float(spearmanr(p1[pool], task.y[pool]).statistic),
           "prec_1": prec_at_b(task, p1[pool], pool, b),
           "prec_bo_next": prec_at_b(task, bo_next, pool, b),
           "prec_random": float(task.is_hit[pool].mean()), "arms": {}}
    if "prior_esm" in task.extra:          # no foundation-model prior on LCBench
        esm = raw_prior(task, "esm", ROOT)
        row["rho_esm"] = float(spearmanr(esm[pool], task.y[pool]).statistic)
        row["prec_esm"] = prec_at_b(task, esm[pool], pool, b)
    by_arm = {}
    for r in recs:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in sorted(by_arm.items()):
        rho, prec, moved, kinds, ncalls, req, tok, cov, secs = [], [], [], {}, [], [], [], [], []
        for r in rs:
            p2 = np.asarray(r["revised_values"], float)
            rho.append(float(spearmanr(p2[pool], task.y[pool]).statistic))
            prec.append(prec_at_b(task, p2[pool], pool, b))
            moved.append(float(np.mean(np.abs(p2[pool] - p1[pool]))))
            for c in r["tool_calls"]:
                kinds[c["tool"]] = kinds.get(c["tool"], 0) + 1
            ncalls.append(len(r["tool_calls"]))
            req.append(r["usage"]["requests"])
            tok.append(r["usage"]["input_tokens"] + r["usage"]["output_tokens"])
            cov.append(r.get("answered", float("nan")))
            secs.append(r.get("seconds", float("nan")))
        row["arms"][arm] = {
            "reps": len(rs), "rho_2": float(np.mean(rho)), "prec_2": float(np.mean(prec)),
            "mean_abs_score_change": float(np.mean(moved)),
            "tool_calls_mean": float(np.mean(ncalls)),
            "tool_calls_by_kind": {k: v / len(rs) for k, v in kinds.items()},
            "answered_mean": float(np.nanmean(cov)), "requests_mean": float(np.mean(req)),
            "tokens_mean": float(np.mean(tok)), "seconds_mean": float(np.nanmean(secs))}
    return row


def part_b(task, recs):
    """Every curve starts from the SAME measured first batch the revision saw (see
    run_curve_fixed), so (1) vs (2) isolates the revision and nothing else.
    Returns (final recall per prior/method, mean per-round recall curve per prior/method)."""
    r1 = np.asarray(recs[0]["round_one"], int)
    p1 = raw_prior(task, SOURCE, ROOT)

    def curve(pi, m):
        return np.mean([run_curve_fixed(task.Xp, pi, task.y, task.is_hit, m, task.batch, r1,
                                        seed=s, n_hit=task.n_hit) for s in SEEDS], axis=0)

    curves = {"(1)": {m: curve(zs(p1), m).tolist() for m in METHODS}}
    by_arm = {}
    for r in recs:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in sorted(by_arm.items()):
        per = [{m: curve(zs(np.asarray(r["revised_values"], float)), m) for m in METHODS}
               for r in rs]
        curves[f"(2) {arm}"] = {m: np.mean([c[m] for c in per], axis=0).tolist()
                                for m in METHODS}
    out = {k: {m: float(v[m][-1]) for m in METHODS} for k, v in curves.items()}
    return out, curves


def one_task(job):
    domain, name, recs = job
    task = load_task(domain, name, ROOT)
    return (name, part_a(task, recs)) + part_b(task, recs)


def agg(vals, base=None):
    a = np.asarray(vals, float)
    a = a[np.isfinite(a)]
    out = {"mean": float(a.mean()), "ci95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a)))
           if len(a) > 1 else 0.0, "n": len(a)}
    if base is not None:
        b = np.asarray(base, float)
        ok = np.isfinite(b) & np.isfinite(np.asarray(vals, float))
        d = np.round(np.asarray(vals, float)[ok] - b[ok], 12)   # float noise is not a difference
        out["delta"] = float(d.mean())
        out["p"] = float(wilcoxon(d).pvalue) if np.any(d != 0) and len(d) > 1 else 1.0
    return out


def main(a):
    global HERE, ROOT
    if a.base:
        HERE = os.path.abspath(a.base)
    if a.root:
        ROOT = os.path.abspath(a.root)
    tag = a.tag or a.domain
    out_name = a.out or tag
    files = sorted(glob.glob(os.path.join(HERE, "results", "revisions", tag, "*", "*.json")))
    recs = [json.load(open(f)) for f in files]
    if not recs:
        sys.exit(f"no revisions under {HERE}/results/revisions/{tag}/")
    by_task = {}
    for r in recs:
        by_task.setdefault(r["task"], []).append(r)
    arms = sorted({r["arm"] for r in recs})
    jobs = [(a.domain, name, rs) for name, rs in sorted(by_task.items())
            if len({r["arm"] for r in rs}) == len(arms)]      # keep the comparison paired
    A, B, C = {}, {}, {}
    with Pool(a.workers) as pool:
        for name, pa, pb, pc in pool.imap_unordered(one_task, jobs, chunksize=1):
            A[name], B[name], C[name] = pa, pb, pc
    names = sorted(A)
    print(f"{a.domain}: {len(names)} tasks with all arms ({len(recs)} revisions)")

    col = lambda k: [A[n][k] for n in names]                                  # noqa: E731
    arm_col = lambda arm, k: [A[n]["arms"][arm][k] for n in names]            # noqa: E731
    md = [f"# Tool-augmented revision of the Qwen2.5-32B {tag} prior \n",
          f"(1) = the paper's one-shot 0-10 prior over the whole pool. One round of {'n/20'} "
          "candidates is then measured (HARIBO's own first batch, seed 0) and the model re-scores "
          "every untested candidate, without tools (`notools`) or with the domain's tools (`tools`).\n",
          f"Replication unit: assay ({len(names)} of {len(by_task)} with every arm). "
          "All numbers are over the untested candidates only.\n",
          "\n## A. Prior quality after the revision\n",
          "| prior | Spearman rho | +-95% | vs (1) | p | precision@batch | +-95% | vs (1) | p |",
          "|---|---|---|---|---|---|---|---|---|"]
    rho1, prec1 = col("rho_1"), col("prec_1")
    rows = [("(1) one-shot prior", rho1, prec1, False)]
    for arm in arms:
        rows.append((f"(2) revised, {arm}", arm_col(arm, "rho_2"), arm_col(arm, "prec_2"), True))
    if "prec_esm" in A[names[0]]:
        rows.append(("ESM2 (foundation-model prior)", col("rho_esm"), col("prec_esm"), True))
    rows += [("BO-next (ridge on phi, same data)", None, col("prec_bo_next"), True),
             ("random", None, col("prec_random"), True)]
    for label, rho, prec, cmp1 in rows:
        r = agg(rho, rho1 if cmp1 else None) if rho is not None else None
        p = agg(prec, prec1 if cmp1 else None)
        rc = (f"| {r['mean']:+.3f} | {r['ci95']:.3f} | " +
              (f"{r['delta']:+.3f} | {r['p']:.1e} |" if "delta" in r else " |  |")) if r else \
             "| - | - | - | - |"
        pc = (f" {p['mean']:.3f} | {p['ci95']:.3f} | " +
              (f"{p['delta']:+.3f} | {p['p']:.1e} |" if "delta" in p else " |  |"))
        md.append(f"| {label} {rc}{pc}")
    md += ["", "Cost and tool use per revision:", ""]
    for arm in arms:
        k = lambda f: float(np.mean(arm_col(arm, f)))                         # noqa: E731
        kinds = {}
        for n in names:
            for t, v in A[n]["arms"][arm]["tool_calls_by_kind"].items():
                kinds[t] = kinds.get(t, 0) + v / len(names)
        md.append(f"- {arm}: {k('tool_calls_mean'):.1f} tool calls "
                  f"{ {t: round(v, 1) for t, v in sorted(kinds.items())} }, "
                  + (f"{100 * k('answered_mean'):.0f}% of untested candidates re-scored, "
                     if np.isfinite(k('answered_mean')) else "")
                  + 
                  f"mean |score change| {k('mean_abs_score_change'):.2f}, "
                  f"{k('requests_mean'):.1f} requests, {k('tokens_mean') / 1e3:.0f}k tokens, "
                  f"{k('seconds_mean'):.0f}s")
    # a domain whose revision rewrites rules instead of per-candidate scores has no coverage
    low = {arm: [n for n in names if np.isfinite(A[n]["arms"][arm]["answered_mean"])
                 and A[n]["arms"][arm]["answered_mean"] < 0.5] for arm in arms}
    for arm in arms:
        if low[arm]:
            md.append(f"- NOTE {arm}: {len(low[arm])}/{len(names)} assays re-scored under 50% of their "
                      f"untested candidates. Unanswered candidates keep their (1) score, so those "
                      f"assays pull (2) toward (1): {', '.join(low[arm][:5])}"
                      + (" ..." if len(low[arm]) > 5 else ""))
    md += ["", "\n## B. Closed loop, recall after 10 rounds (20 seeds, shared first batch)\n",
           "| prior | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
    keys = ["(1)"] + [f"(2) {arm}" for arm in arms]
    base = {m: [B[n]["(1)"][m] for n in names] for m in METHODS}
    for key in keys:
        cells = []
        for m in METHODS:
            v = [B[n][key][m] for n in names]
            s = agg(v, base[m] if key != "(1)" else None)
            cells.append(f"{s['mean']:.3f}" + (f" ({s['delta']:+.3f}, p={s['p']:.0e})"
                                               if "delta" in s else ""))
        md.append(f"| {key} | " + " | ".join(cells) + " |")
    json.dump({"A": A, "B": B, "B_curves": C}, open(os.path.join(HERE, "results", f"{out_name}_summary.json"), "w"))
    open(os.path.join(HERE, "results", f"{out_name}_report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="protein_matched")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default=None, help="results/revisions/<tag>/ (default: domain)")
    ap.add_argument("--root", default=None, help="HARIBO root holding data/ and priors/")
    ap.add_argument("--base", default=None, help="directory holding results/ (default: this one)")
    ap.add_argument("--out", default=None, help="report basename (default: tag)")
    main(ap.parse_args())
