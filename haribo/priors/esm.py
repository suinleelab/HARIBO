"""Foundation-model priors (ESM2-650M).

protein   ProteinGym's precomputed zero-shot score for each single mutant (ESM2-650M column
          preferred), looked up from the ProteinGym zero-shot directory.
antibody  ESM2 "naturalness": mean per-residue log-likelihood of the heavy chain plus that of
          the light chain, one unmasked forward pass each.
"""
import glob
import os

import numpy as np

ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
ZS_HINTS = ("ESM2_650M", "ESM2_3B", "ESM1v_ensemble", "EVE_ensemble", "MSA_Transformer_ensemble")


def proteingym_zero_shot(assay, zs_root, hints=ZS_HINTS):
    """{mutant: score} from the best-matching ProteinGym zero-shot file, or None."""
    import pandas as pd
    cands = glob.glob(os.path.join(zs_root, "**", assay + ".csv"), recursive=True)
    if not cands:
        return None
    cands.sort(key=lambda p: next((i for i, m in enumerate(hints) if m.lower() in p.lower()), 99))
    df = pd.read_csv(cands[0])
    if "mutant" not in df.columns:
        return None
    cols = [c for c in df.columns if c not in ("mutant", "mutated_sequence", "DMS_score",
                                               "DMS_score_bin")
            and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        return None
    col = next((c for m in hints for c in cols if m.lower() in c.lower()), cols[0])
    return dict(zip(df["mutant"], df[col].astype(float)))


def protein_prior(mutants, assay, zs_root):
    m = proteingym_zero_shot(assay, zs_root)
    if m is None:
        return None
    v = np.array([m.get(x, np.nan) for x in mutants], float)
    if not np.isfinite(v).any():
        return None
    return np.where(np.isfinite(v), v, np.nanmin(v)).astype(np.float32)


class Naturalness:
    def __init__(self, model=ESM_MODEL, device=None):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForMaskedLM.from_pretrained(model).to(self.dev).eval()

    def __call__(self, seqs, bs=16):
        torch, tok = self.torch, self.tok
        out = []
        with torch.no_grad():
            for i in range(0, len(seqs), bs):
                enc = tok(seqs[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                          max_length=400).to(self.dev)
                logp = torch.log_softmax(self.model(**enc).logits.float(), dim=-1)
                ids, mask = enc["input_ids"], enc["attention_mask"].bool()
                tok_lp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                special = torch.zeros_like(mask)
                for sid in (tok.cls_token_id, tok.eos_token_id, tok.pad_token_id):
                    if sid is not None:
                        special |= ids == sid
                valid = mask & ~special
                out.extend(((tok_lp * valid).sum(1) / valid.sum(1).clamp(min=1)).cpu().tolist())
        return np.array(out, np.float32)


def antibody_prior(heavy, light, scorer=None):
    scorer = scorer or Naturalness()
    return scorer(list(heavy)) + scorer(list(light))
