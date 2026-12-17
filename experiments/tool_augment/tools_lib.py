"""Tools the co-scientist may call while revising its prior, one set per domain.

Called the BioDiscoveryAgent way: the model writes "<Tool name>: <argument>" lines, the harness
runs them and appends the results to the prompt. Every tool reads only (a) public / pretrained
resources or (b) the candidates measured so far, never an unmeasured label.

gene      Gene Search        DepMap Achilles co-essentiality, 10 most similar genes (BDA tool)
          Reactome Pathways  Reactome pathways of a gene (BDA tool; symbol -> UniProt -> Reactome API)
          Feature Neighbors  10 untested genes nearest in the STRING embedding (the BO features)
          Model Ranking      ridge on the BO features fitted to all measured scores -> top-N untested
protein   ESM Score          ESM2-650M zero-shot score of a variant (+ its percentile in the pool)
          ESM Ranking        top-N untested variants by ESM2 zero-shot score
          Mutation Properties  hydrophobicity / volume / charge change, residue classes
          Position Data      every pool variant at a position, with measured values where measured
          Feature Neighbors, Model Ranking  as for genes (features: one-hot -> PCA-50)
antibody  ESM Naturalness    ESM2 naturalness of a candidate (+ percentile)
          ESM Ranking        top-N untested candidates by ESM2 naturalness
          Sequence Properties  VH/VL length, net charge, hydrophobic fraction, sequence liabilities
          Feature Neighbors, Model Ranking  as above
"""
import re
import threading
import time

import numpy as np
from sklearn.linear_model import RidgeCV

ACHILLES = os.environ.get("HARIBO_ACHILLES") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "raw", "gene", "achilles.csv")
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8,
          K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2,
           I=166.7, L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8,
           Y=193.6, V=140.0)
CHG = dict(D=-1, E=-1, K=1, R=1)
CLASS = {**{a: "hydrophobic aliphatic" for a in "AVLIM"}, **{a: "aromatic" for a in "FWY"},
         **{a: "polar" for a in "STNQ"}, **{a: "acidic" for a in "DE"}, **{a: "basic" for a in "KRH"},
         "G": "glycine", "P": "proline", "C": "cysteine"}

_ach = {}
_ach_lock = threading.Lock()


def achilles():
    with _ach_lock:
        if not _ach:
            import pandas as pd
            t0 = time.time()
            df = pd.read_csv(ACHILLES, on_bad_lines="skip")
            df = df.rename(lambda x: x.split(" (")[0], axis="columns")
            df = df.drop(columns=["DepMap_ID"]).dropna(axis="rows")
            m = df.to_numpy(np.float64)
            _ach["genes"] = list(df.columns)
            _ach["idx"] = {g: i for i, g in enumerate(_ach["genes"])}
            _ach["M"] = m / (np.linalg.norm(m, axis=0, keepdims=True) + 1e-12)
            print(f"achilles {m.shape} loaded in {time.time() - t0:.0f}s", flush=True)
        return _ach


_reactome, _r_lock = {}, threading.Lock()


def reactome(g):
    with _r_lock:
        if g in _reactome:
            return _reactome[g]
    import requests
    try:
        r = requests.get("https://mygene.info/v3/query",
                         params={"q": f"symbol:{g}", "species": "human",
                                 "fields": "uniprot.Swiss-Prot"}, timeout=20).json()
        acc = r["hits"][0].get("uniprot", {}).get("Swiss-Prot") if r.get("hits") else None
        acc = acc[0] if isinstance(acc, list) else acc
        if not acc:
            out = f"No annotations found for {g}."
        else:
            resp = requests.get(f"https://reactome.org/ContentService/data/mapping/UniProt/{acc}/pathways",
                                params={"species": "9606"}, headers={"Accept": "application/json"},
                                timeout=20)
            pw = resp.json() if resp.status_code == 200 else []
            out = "; ".join(f"{i['stId']}: {i['displayName']}" for i in pw[:25]) if pw else \
                "No reactome pathways found for this gene."
    except Exception as e:
        out = f"Reactome lookup failed ({type(e).__name__})."
    with _r_lock:
        _reactome[g] = out
    return out


def _int_arg(arg, default=50, hi=100):
    m = re.findall(r"\d+", arg)
    return max(1, min(hi, int(m[0]) if m else default))


STAT_TOOLS = ("Feature Neighbors", "Model Ranking")   # the statistical model's own view of the data


def tool_slug(name):
    return name.lower().replace(" ", "_")


def arm_tools(arm, names):
    """Tool names an arm may call (ablation):
         tools         every tool of the domain (the main comparison)
         only_<slug>   that one tool alone, e.g. only_gene_search, only_esm_score
         group_stat    Feature Neighbors + Model Ranking (the BO features / surrogate)
         group_domain  every other tool (domain knowledge: DepMap, Reactome, ESM, properties ...)
         notools       none"""
    names = list(names)
    if arm == "notools":
        return []
    if arm == "tools":
        return names
    if arm == "group_stat":
        return [n for n in names if n in STAT_TOOLS]
    if arm == "group_domain":
        return [n for n in names if n not in STAT_TOOLS]
    if arm.startswith("only_"):
        hit = [n for n in names if tool_slug(n) == arm[5:]]
        if hit:
            return hit
    raise ValueError(f"unknown arm {arm!r}; tools here: {[tool_slug(n) for n in names]}")


class TaskTools:
    """Tools bound to one task and the set of measured candidate indices (grows never here:
    the revision happens after a single measured round)."""

    SPECS = {
        "gene": [
            ("Gene Search", "<gene>", "the 10 genes whose CRISPR knockout profiles across DepMap (Achilles) cancer cell lines are most similar to <gene>"),
            ("Reactome Pathways", "<gene>", "the Reactome pathways that <gene> belongs to"),
            ("Feature Neighbors", "<gene>", "the 10 untested genes closest to <gene> in a STRING protein-interaction network embedding"),
            ("Model Ranking", "<N>", "fits a ridge regression on the STRING embedding to ALL scores measured so far and returns the top-N untested genes by predicted score (N <= 100)"),
        ],
        "protein": [
            ("ESM Score", "<variant>", "the ESM2-650M protein language model zero-shot score of <variant> (log-likelihood ratio mutant vs wild type; higher = more natural) and its percentile in the pool"),
            ("ESM Ranking", "<N>", "the top-N untested variants by ESM2 zero-shot score (N <= 100)"),
            ("Mutation Properties", "<variant>", "hydrophobicity (Kyte-Doolittle), side-chain volume and charge change of the substitution, and the residue classes"),
            ("Position Data", "<position number>", "every pool variant at that position, with its measured value if measured"),
            ("Feature Neighbors", "<variant>", "the 10 untested variants closest to <variant> in the sequence-feature space the statistical model uses"),
            ("Model Ranking", "<N>", "fits a ridge regression on the sequence features to ALL values measured so far and returns the top-N untested variants by predicted value (N <= 100)"),
        ],
        "antibody": [
            ("ESM Naturalness", "<id>", "the ESM2 protein language model naturalness of candidate <id> (higher = more natural sequence) and its percentile in the pool"),
            ("ESM Ranking", "<N>", "the top-N untested candidates by ESM2 naturalness (N <= 100)"),
            ("Sequence Properties", "<id>", "VH/VL lengths, net charge, hydrophobic fraction and sequence liabilities (N-glycosylation, deamidation, isomerization, unpaired Cys, Met/Trp) of candidate <id>"),
            ("Feature Neighbors", "<id>", "the 10 untested candidates closest to <id> in the sequence-feature space the statistical model uses"),
            ("Model Ranking", "<N>", "fits a ridge regression on the sequence features to ALL values measured so far and returns the top-N untested candidates by predicted value (N <= 100)"),
        ],
    }

    def __init__(self, task, measured, labels, prior1=None, arm="tools"):
        self.task, self.labels = task, labels
        self.kind = "protein" if task.domain.startswith("protein") else task.domain
        self.measured = set(int(i) for i in measured)
        self.idx = {}
        for i, s in enumerate(labels):
            self.idx.setdefault(s.upper(), i)
        self.y_z = (task.y - task.y.mean()) / (task.y.std() + 1e-9)
        self.prior1 = prior1
        allowed = arm_tools(arm, [s[0] for s in self.SPECS[self.kind]])
        self.specs = [s for s in self.SPECS[self.kind] if s[0] in allowed]
        names = [s[0] for s in self.specs]
        self.regex = re.compile(r"(" + "|".join(re.escape(n) for n in names) + r")\s*:\s*([^\n,;]+)",
                                re.IGNORECASE)
        self.canon = {n.lower(): n for n in names}
        self._model = None

    # ---------------------------------------------------------------- prompt text
    def describe(self, max_calls, turns, unit):
        lines = [f"- {n}: {arg}  returns {d}." for n, arg, d in self.specs]
        return ("You have access to the following tools. To call a tool, write one line per call "
                "in the \"Tool Calls\" section, exactly as shown:\n" + "\n".join(lines) +
                f"\nYou may make up to {max_calls} tool calls per answer and {turns} answers with tool "
                f"calls in total. Tool results are appended to the prompt and you are asked again.\n")

    def parse_calls(self, text, stop_at=r"(Solution|Revision Notes)\s*:"):
        head = re.split(stop_at, text, maxsplit=1)[0]
        calls = []
        for name, arg in self.regex.findall(head):
            arg = arg.strip()
            if arg.lower() in ("none", "") or "<" in arg:
                continue
            calls.append((self.canon[name.lower()], arg))
        return calls

    # ---------------------------------------------------------------- helpers
    def _i(self, arg):
        a = arg.strip().strip("<>[]`'\" .").upper()
        if self.kind == "antibody":
            m = re.search(r"AB(\d+)", a)
            return int(m.group(1)) if m and int(m.group(1)) < self.task.n else None
        return self.idx.get(a)

    def _untested(self):
        return np.array([i for i in range(self.task.n) if i not in self.measured])

    def _fmt(self, i):
        s = self.labels[i]
        if i in self.measured:
            return f"{s} (measured {self.y_z[i]:+.2f}{', HIT' if self.task.is_hit[i] else ''})"
        return s

    def model_ranking(self, arg):
        k = _int_arg(arg)
        obs = np.array(sorted(self.measured))
        if len(obs) < 5:
            return "Not enough measurements to fit the model."
        if self._model is None:
            self._model = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(self.task.Xp[obs], self.task.y[obs])
        cand = self._untested()
        pred = self._model.predict(self.task.Xp[cand])
        return ", ".join(self.labels[cand[j]] for j in np.argsort(-pred)[:k])

    def neighbors(self, arg):
        i = self._i(arg)
        if i is None:
            return f"{arg} is not in the candidate pool"
        X = self.task.Xp / (np.linalg.norm(self.task.Xp, axis=1, keepdims=True) + 1e-12)
        sim = X @ X[i]
        out = [self.labels[j] for j in np.argsort(-sim) if j != i and j not in self.measured][:10]
        return ", ".join(out)

    def esm(self, arg):
        i = self._i(arg)
        if i is None:
            return f"{arg} is not in the candidate pool"
        e = np.asarray(self.task.extra["prior_esm"], float)
        pct = 100.0 * (e < e[i]).mean()
        return f"{self.labels[i]}: ESM2 score {e[i]:+.3f} ({pct:.0f}th percentile of the pool)"

    def esm_ranking(self, arg):
        k = _int_arg(arg)
        e = np.asarray(self.task.extra["prior_esm"], float)
        cand = self._untested()
        return ", ".join(self.labels[cand[j]] for j in np.argsort(-e[cand])[:k])

    def mutation(self, arg):
        m = re.match(r"([A-Z])(\d+)([A-Z])", arg.strip().strip("<>[]`'\" .").upper())
        if not m or m.group(1) not in KD or m.group(3) not in KD:
            return f"Cannot parse {arg} as a substitution like A123V"
        w, p, t = m.group(1), m.group(2), m.group(3)
        return (f"{w}{p}{t}: {w} ({CLASS[w]}) -> {t} ({CLASS[t]}); hydrophobicity change "
                f"{KD[t] - KD[w]:+.1f} (Kyte-Doolittle); volume change {VOL[t] - VOL[w]:+.0f} A^3; "
                f"charge change {CHG.get(t, 0) - CHG.get(w, 0):+d}"
                + ("; introduces proline" if t == "P" else "") + ("; removes glycine" if w == "G" else ""))

    def position(self, arg):
        m = re.findall(r"\d+", arg)
        if not m:
            return "Give a position number"
        p = m[0]
        hits = [i for i, s in enumerate(self.labels) if re.fullmatch(rf"[A-Z]{p}[A-Z]", s)]
        if not hits:
            return f"No pool variant at position {p}"
        return "; ".join(self._fmt(i) for i in hits)

    def seqprops(self, arg):
        i = self._i(arg)
        if i is None:
            return f"{arg} is not in the candidate pool"
        out = []
        for tag, s in (("VH", str(self.task.extra["heavy"][i])), ("VL", str(self.task.extra["light"][i]))):
            charge = sum(s.count(a) for a in "KR") - sum(s.count(a) for a in "DE")
            hyd = sum(s.count(a) for a in "AILMFWV") / max(1, len(s))
            liab = {"N-glyc": len(re.findall(r"N[^P][ST]", s)), "deamid NG/NS": len(re.findall(r"N[GS]", s)),
                    "isomer DG/DS": len(re.findall(r"D[GS]", s)), "Cys": s.count("C"),
                    "Met": s.count("M"), "Trp": s.count("W")}
            out.append(f"{tag} length {len(s)}, net charge {charge:+d}, hydrophobic fraction {hyd:.2f}, "
                       + ", ".join(f"{k} {v}" for k, v in liab.items()))
        return f"{self.labels[i]}: " + " | ".join(out)

    def gene_search(self, arg):
        g = arg.strip().strip("<>[]`'\" .").upper()
        A = achilles()
        if g not in A["idx"]:
            return f"Gene {g} not found"
        sim = A["M"][:, A["idx"][g]] @ A["M"]
        return ", ".join([A["genes"][i] for i in np.argsort(-sim)[:11] if A["genes"][i] != g][:10])

    def call(self, name, arg):
        try:
            if name == "Model Ranking":
                return self.model_ranking(arg)
            if name == "Feature Neighbors":
                return self.neighbors(arg)
            if name == "Gene Search":
                return self.gene_search(arg)
            if name == "Reactome Pathways":
                return reactome(arg.strip().strip("<>[]`'\" .").upper())
            if name in ("ESM Score", "ESM Naturalness"):
                return self.esm(arg)
            if name == "ESM Ranking":
                return self.esm_ranking(arg)
            if name == "Mutation Properties":
                return self.mutation(arg)
            if name == "Position Data":
                return self.position(arg)
            if name == "Sequence Properties":
                return self.seqprops(arg)
        except Exception as e:  # a tool must never crash the run
            return f"Tool error ({type(e).__name__})"
        return "Unknown tool"
