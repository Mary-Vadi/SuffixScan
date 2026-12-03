"""Confirmatory-stage analyses. Kept separate from the four verified modules so that their hash (and therefore the
pilot's token caches) stays valid.

* LOCKED: the method chosen on the pilot by the pre-registered rule is V9 = change-point mixture score
  (minimum suffix 60 tokens, step 5) on martingale increments of the V4 witness (between-passage covariance).
  `assert_locked()` fails if any of these settings changed since the pilot.
* No-prefix robustness: remove the human prompt that each machine passage starts with (AdaDetectGPT's benchmark:
  120 tokens; Fast-DetectGPT's: 30), so machine passages are entirely machine-written. Two arms: drop the shared
  tokens from the statistic (`strip_shared_prefix`; machine tokens stay conditioned on the prompt), and cut the prompt
  from the text exactly as the builder made it (`exact_prompt_cut`) and re-score both remainders from scratch.
* External baselines: per-sample scores from the official baseline scripts (Likelihood, Rank, LogRank, Entropy from
  detect_gltr.py; RoBERTa from detect_roberta.py), oriented on the training data only.
* Cross-generator: witness fitted on generator A's texts (other datasets), calibrated and tested on generator B.
"""
from __future__ import annotations

import inspect
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

import adaplus_core as C
import adaplus_eval as EV
import adaplus_extract as E

LOCKED_METHOD = "V9 change-point mixture, V4 witness"
REFERENCE = EV.REFERENCE
TOKEN_KEYS = ("lp", "F", "m", "C", "mu", "var")


def assert_locked():
    sig = inspect.signature(E.changepoint_mixture).parameters
    assert sig["min_len"].default == 60 and sig["step"].default == 5, "change-point settings changed since the pilot"
    assert LOCKED_METHOD in EV.VARIANTS, "locked method missing from the variant list"
    fit = EV.VARIANTS[LOCKED_METHOD]
    assert fit.__closure__ is not None and any(getattr(c.cell_contents, "__name__", "") == "beta_between"
                                               for c in fit.__closure__), "V9 no longer uses the V4 witness"
    return {"method": LOCKED_METHOD, "min_len": 60, "step": 5, "witness": "beta_between (V4)"}


# ------------------------------------------------------------------------------------- no-prefix test
def shared_prefix_len(h: dict, m: dict, tol: float = 1e-2, min_shared: int = 5) -> int:
    """Number of leading scored tokens that a human text and its machine continuation share."""
    n = min(len(h["lp"]), len(m["lp"]))
    diff = np.abs(np.asarray(h["lp"][:n], float) - np.asarray(m["lp"][:n], float)) > tol
    k = int(np.argmax(diff)) if diff.any() else n
    return k if k >= min_shared else 0


def _slice(tok: dict, k: int) -> dict:
    return {key: tok[key][k:] for key in TOKEN_KEYS} | {k2: v for k2, v in tok.items() if k2 not in TOKEN_KEYS}


def strip_shared_prefix(cache: dict, min_tokens: int = 20):
    """Return a cache whose machine passages contain no human prefix (both texts lose the shared part), and the
    shared lengths. Pairs left with fewer than `min_tokens` tokens on either side are dropped (counted)."""
    out = {"human": [], "machine": []}
    ks, dropped = [], 0
    for h, m in zip(cache["human"], cache["machine"]):
        k = shared_prefix_len(h, m)
        hs, ms = _slice(h, k), _slice(m, k)
        if len(hs["lp"]) < min_tokens or len(ms["lp"]) < min_tokens:
            dropped += 1; continue
        out["human"].append(hs); out["machine"].append(ms); ks.append(k)
    return out, {"pairs": len(ks), "dropped": dropped, "shared_prefix_mean": float(np.mean(ks)) if ks else 0.0,
                 "shared_prefix_min": int(np.min(ks)) if ks else 0, "shared_prefix_max": int(np.max(ks)) if ks else 0,
                 "share_with_prefix": float(np.mean(np.array(ks) > 0)) if ks else 0.0}


def exact_prompt_cut(human: str, machine: str, tok, n_prompt: int):
    """Remove the human prompt exactly as the official data builders made it: the prompt is the first `n_prompt`
    token ids of the human text (special tokens such as OPT's BOS included, as in `input_ids[:, :n_prompt]`), and the
    machine text is the builder's decode of prompt + continuation. Returns (human remainder, machine remainder,
    status); status is "exact" when the human text starts with the losslessly decoded prompt and the machine text
    starts with the prompt as the builder decoded it, otherwise "mismatch" (the pair is then dropped, not guessed)."""
    ids = tok(human, return_token_type_ids=False)["input_ids"][:n_prompt]
    raw = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    dec = tok.decode(ids, skip_special_tokens=True)
    if not (human.startswith(raw) and machine.startswith(dec)):
        return None, None, "mismatch"
    return human[len(raw):].strip(), machine[len(dec):].strip(), "exact"


# ---------------------------------------------------------------------------------- external baselines
def attach_external(cache: dict, scores: Dict[str, dict]):
    """scores[name] = {"real": [...], "samples": [...]} in data order (as the official scripts write them)."""
    for name, p in scores.items():
        if len(p["real"]) != len(cache["human"]) or len(p["samples"]) != len(cache["machine"]):
            raise ValueError(f"{name}: {len(p['real'])}/{len(p['samples'])} scores for "
                             f"{len(cache['human'])}/{len(cache['machine'])} texts")
        for t, s in zip(cache["human"], p["real"]):
            t.setdefault("ext", {})[name] = float(s)
        for t, s in zip(cache["machine"], p["samples"]):
            t.setdefault("ext", {})[name] = float(s)


def external_variant(name: str) -> Callable:
    """Zero-shot (or pre-trained) score from an official script; its sign is chosen on the training data only."""
    def fit(Ht, Mt):
        get = lambda toks: np.array([t["ext"][name] for t in toks], float)
        sign = 1.0 if get(Mt).mean() >= get(Ht).mean() else -1.0
        return (lambda toks: sign * get(toks)), {"sign": sign}
    return fit


# ------------------------------------------------------------------------------------- cross-generator
def run_cross_generator(items: Dict[str, Dict[str, List[EV.Item]]], datasets: List[str], cfg: EV.Config,
                        variants: Dict[str, Callable]) -> pd.DataFrame:
    """items[model][dataset]. For every ordered pair (A, B), A != B, and test dataset D: fit on A's texts from the
    other datasets, calibrate within B's D (half of the pairs) and test on the rest of B's D."""
    rows = []
    models = list(items)
    for A in models:
        for B in models:
            if A == B:
                continue
            for D in datasets:
                tr = [d for d in EV.train_sets(D, datasets) if d in items[A]]
                if D not in items[B] or not tr:
                    continue
                train = [it for d in tr for it in items[A][d]]
                for rep in range(cfg.repetitions):
                    S = EV.make_splits(train, items[B][D], cfg, rep)
                    rw, _ = EV.evaluate_split(S, variants, cfg, {"fit_model": A, "test_model": B, "dataset": D, "rep": rep})
                    rows += rw
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------- pre-registered decision
# Inference over repeated random splits. The R splits reuse the same pairs, so their test halves overlap and the
# per-split differences are positively correlated; their spread (e.g. the 2.5% quantile) is a variability band, not a
# confidence bound. We use the corrected resampled t-test of Nadeau & Bengio (2003, Machine Learning 52:239-281),
# variance factor (1/R + n_test/n_train), with n_test/n_train = test share / calibration share of the test domain
# (0.5/0.5 = 1 here). One-sided 97.5% bounds.
from scipy import stats as _stats

TEST_TO_CAL = 1.0          # (1 - cal_within_frac) / cal_within_frac with cal_within_frac = 0.5
NI_MARGIN = {"within TPR@5%": -0.02, "AUROC": -0.005}


def corrected_bounds(x, ratio: float = TEST_TO_CAL, level: float = 0.975):
    x = np.asarray(x, float)
    R = len(x)
    if R < 2:
        return float("nan"), float("nan")
    se = np.sqrt((1.0 / R + ratio) * x.var(ddof=1))
    q = _stats.t.ppf(level, R - 1)
    return float(x.mean() - q * se), float(x.mean() + q * se)


def _deltas(df: pd.DataFrame, method: str, ref: str, metric: str, keys=("model", "dataset")) -> pd.Series:
    keys = list(keys)
    a = df[df.variant == method].set_index(keys + ["rep"])[metric]
    b = df[df.variant == ref].set_index(keys + ["rep"])[metric]
    return (a - b.reindex(a.index)).dropna()


def paired_vs(df: pd.DataFrame, method: str, ref: str, metric: str, keys=("model", "dataset")) -> pd.DataFrame:
    """Per cell: mean difference over splits, corrected 95% bounds, and the descriptive 2.5%/97.5% split quantiles."""
    keys = list(keys)
    rows = []
    for k, x in _deltas(df, method, ref, metric, keys).groupby(level=keys):
        lo, hi = corrected_bounds(x.values)
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)),
                         **{"mean Δ": x.mean(), "lower (corrected t)": lo, "upper (corrected t)": hi,
                            "2.5% of splits": x.quantile(0.025), "97.5% of splits": x.quantile(0.975), "reps": len(x)}))
    return pd.DataFrame(rows)


def pooled_vs(df: pd.DataFrame, method: str, ref: str, metric: str) -> dict:
    """Difference averaged over cells within each split, then the corrected bounds over splits."""
    d = _deltas(df, method, ref, metric)
    cells = d.groupby(level=["model", "dataset"]).ngroups
    per_rep = d.groupby(level="rep").mean()
    lo, hi = corrected_bounds(per_rep.values)
    return {"cells": int(cells), "mean Δ": round(float(per_rep.mean()), 4), "lower (corrected t)": round(lo, 4),
            "upper (corrected t)": round(hi, 4)}


def decision(main: pd.DataFrame, fast: pd.DataFrame, noprefix: Dict[str, pd.DataFrame], expected_cells: int = 6) -> dict:
    """Pre-registered rule (CHANGES_ROUND4.md, amended before any confirmatory result). A missing cell fails a test
    rather than passing it vacuously.

    H1 (primary; mixed-authorship texts, AdaDetectGPT's benchmark as released, 120-token human prompt): V9 - V1 in
       within-domain calibrated TPR@5%: corrected lower bound > 0 in every cell.
    H2 (fully machine-written texts; strict no-prefix arm, prompt cut from the text and both texts re-scored, both
       benchmarks): TPR@5% difference averaged over the cells of each benchmark: lower bound > 0 -> superior;
       otherwise lower bound >= -0.02 -> non-inferior; otherwise inferior. AUROC: lower bound >= -0.005 required.
    H3 (Fast-DetectGPT's released benchmark, 30-token prompt): non-inferiority with the same margins.
    """
    res = {}
    prim = paired_vs(main, LOCKED_METHOD, REFERENCE, "within TPR@5%")
    complete = len(prim) == expected_cells
    res["H1 primary: V9 > V1 in TPR@5% in every cell (AdaDetectGPT benchmark, mixed texts)"] = bool(
        complete and (prim["lower (corrected t)"] > 0).all())
    res["H1 cells present"] = f"{len(prim)} of {expected_cells}"
    res["H1 cells"] = prim.round(4).to_dict("records")

    def noninf(df, label, superiority=False):
        t = pooled_vs(df, LOCKED_METHOD, REFERENCE, "within TPR@5%")
        a = pooled_vs(df, LOCKED_METHOD, REFERENCE, "AUROC")
        ok_cells = t["cells"] == expected_cells and a["cells"] == expected_cells
        auc_ok = ok_cells and a["lower (corrected t)"] >= NI_MARGIN["AUROC"]
        if superiority:
            verdict = ("missing cells" if not ok_cells else
                       "superior" if t["lower (corrected t)"] > 0 and auc_ok else
                       "non-inferior" if t["lower (corrected t)"] >= NI_MARGIN["within TPR@5%"] and auc_ok else "inferior")
            res[f"{label}: verdict"] = verdict
        else:
            res[f"{label}: non-inferior (TPR@5% lower >= -0.02 and AUROC lower >= -0.005)"] = bool(
                ok_cells and t["lower (corrected t)"] >= NI_MARGIN["within TPR@5%"] and auc_ok)
        res[f"{label} (TPR@5%)"] = t
        res[f"{label} (AUROC)"] = a
        res[f"{label} (cells, TPR@5%)"] = paired_vs(df, LOCKED_METHOD, REFERENCE, "within TPR@5%").round(4).to_dict("records")

    for bench in ("ada", "fast"):
        df = noprefix.get(f"{bench}, text")
        if df is not None and len(df):
            noninf(df, f"H2 fully machine-written ({bench} benchmark, prompt cut and re-scored)", superiority=True)
        else:
            res[f"H2 fully machine-written ({bench} benchmark, prompt cut and re-scored): verdict"] = "not run"
    if fast is not None and len(fast):
        noninf(fast, "H3 Fast-DetectGPT benchmark as released")
    for name, df in noprefix.items():                 # descriptive: the token-level strip
        if name.endswith("tokens") and df is not None and len(df):
            res[f"descriptive: no-prefix tokens arm ({name})"] = pooled_vs(df, LOCKED_METHOD, REFERENCE, "within TPR@5%")
    for metric in ("within TPR@1%",):
        res[f"descriptive: V9 - V1 in {metric} (AdaDetectGPT benchmark)"] = pooled_vs(main, LOCKED_METHOD, REFERENCE, metric)
    fpr = main[main.variant == LOCKED_METHOD][["within FPR@1%", "within FPR@5%"]].mean()
    res["achieved within-domain FPR (V9, AdaDetectGPT benchmark)"] = {k: round(float(v), 4) for k, v in fpr.items()}
    return res
