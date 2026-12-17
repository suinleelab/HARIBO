"""Aggregation across tasks. The replication unit is the dataset (assay / screen)."""
import numpy as np
from scipy.stats import wilcoxon


def summarize(per_task, ref="bo"):
    """per_task: {method: [final recall per task]} -> {method: mean, ci95, delta, p, wins}."""
    out = {}
    base = np.asarray(per_task.get(ref, []), float)
    for m, vals in per_task.items():
        a = np.asarray(vals, float)
        row = {"mean": float(a.mean()), "n": len(a),
               "ci95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0}
        if m != ref and len(base) == len(a) and len(a) > 0:
            d = a - base
            row["delta"] = float(d.mean())
            row["frac_up"] = float((d > 0).mean())
            row["p"] = float(wilcoxon(d).pvalue) if np.any(d != 0) and len(a) > 1 else 1.0
        out[m] = row
    return out


def format_table(title, summary, methods):
    lines = [f"\n== {title} (n={summary[methods[0]]['n']} tasks) ==",
             f"  {'method':<13}{'recall':>8}{'+-95%':>8}{'vs BO':>9}{'p':>10}"]
    for m in methods:
        if m not in summary:
            continue
        r = summary[m]
        d = f"{r['delta']:+.3f}" if "delta" in r else ""
        p = f"{r['p']:.1e}" if "p" in r else ""
        lines.append(f"  {m:<13}{r['mean']:>8.3f}{r['ci95']:>8.3f}{d:>9}{p:>10}")
    return "\n".join(lines)
