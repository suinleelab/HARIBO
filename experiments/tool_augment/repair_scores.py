"""Recover antibody re-scores that the old line parser dropped (no new model calls).

Until 2026-11-07 23:10 the antibody parser required the score to follow the id directly
("Ab0007: 6"), so every line where the model echoed the description first
("Ab0007 [H:Q5V,...]: 6") was discarded and that candidate silently kept its (1) score.
The model's answers are in logs/transcripts/, so this re-parses them with the fixed
pattern and rewrites `revised_values` / `answered`. Nothing else changes, and a record
whose coverage does not improve is left exactly as it is.

  python repair_scores.py --tag antibody [--dry_run]

The original record is kept next to it as <name>.json.preparse once, so the repair is
reversible and never applied twice to the same file.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [REPO, HERE]
from haribo.data import load_task, raw_prior  # noqa: E402
from revise_all import ROOT, SOURCE, _LINE_AB  # noqa: E402


def main(a):
    files = sorted(glob.glob(os.path.join(HERE, "results", "revisions", a.tag, "*", "*.json")))
    if not files:
        sys.exit(f"no records under results/revisions/{a.tag}/")
    tot_before, tot_after, changed = [], [], 0
    for f in files:
        rec = json.load(open(f))
        tr = os.path.join(HERE, "logs", "transcripts",
                          f"{a.tag}_{rec['arm']}_{rec['task']}_s{rec['seed']}.log")
        if not os.path.exists(tr):
            print(f"  no transcript for {os.path.basename(f)}")
            continue
        task = load_task(a.domain, rec["task"], ROOT)
        p1 = raw_prior(task, SOURCE, ROOT)
        untested = {i for i in range(task.n) if i not in set(rec["round_one"])}
        got = {}
        for m in _LINE_AB.finditer(open(tr, errors="replace").read()):
            i, v = int(m.group(1)), float(m.group(2))
            if i in untested:
                got[i] = min(10.0, max(0.0, v))          # later rounds overwrite earlier ones
        before = rec.get("answered", 0.0)
        after = len(got) / max(1, len(untested))
        tot_before.append(before)
        tot_after.append(max(before, after))
        if after <= before + 1e-9:
            continue
        vals = np.asarray(p1, float).copy()
        for i, v in got.items():
            vals[i] = v
        changed += 1
        print(f"  {rec['arm']:8s} {rec['task'][:44]:44s} {before:.2f} -> {after:.2f}")
        if not a.dry_run:
            if not os.path.exists(f + ".preparse"):
                shutil.copy2(f, f + ".preparse")
            rec.update({"revised_values": vals.tolist(), "answered": after, "reparsed": True})
            json.dump(rec, open(f, "w"))
    print(f"\n{len(files)} records, {changed} improved"
          f"{' (dry run, nothing written)' if a.dry_run else ''}; "
          f"coverage {np.mean(tot_before):.2f} -> {np.mean(tot_after):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="antibody")
    ap.add_argument("--domain", default="antibody")
    ap.add_argument("--dry_run", action="store_true")
    main(ap.parse_args())
