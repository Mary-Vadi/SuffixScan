"""Analysis 9 (post-hoc, plan fixed 1 Dec 2026 before running; Step 8 plan doc, section "Post-hoc analysis plan").

Uses only the stored token statistics / Binoculars terms of Steps 7 and 8, the same splits, fitting sets and
calibration as the original runs. No text is generated.

A. Witness x aggregation (crossed design): witnesses {identity (Fast-DetectGPT terms), AdaDetectGPT's released
   estimator, binormal (V9's)} x aggregations {whole text U_0, soft-maximum suffix scan (V9's), hard-maximum scan}.
B. Direct paired intervals for Study 2 (V9 vs AdaDetectGPT, Fast-DetectGPT, Binoculars).
C. Source-document bootstrap: one multinomial draw of source documents per domain, shared across generators,
   repetitions and detectors; fitted detectors and split assignments fixed; conformal thresholds and rates recomputed
   with the weights.
D. False-positive uncertainty: bootstrap interval of the pooled achieved FPR, share of (cell, repetition) above the
   target, and the spread expected from calibration alone, Beta(k, n + 1 - k) with k = floor(gamma (n + 1)).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import adaplus_confirm as CF
import adaplus_core as C
import adaplus_eval as EV
import adaplus_extract as E
import adaplus_step7 as S7
import adaplus_step8 as S8

GAMMAS = (0.01, 0.05)
B_DRAWS = 1000
V0, V1, V9, MAXSUF, CUSUM, BINO, FS, BS = S7.V0, S7.V1, S7.V9, S7.MAXSUF, S7.CUSUM, S8.BINO, S8.FS, S8.BS
V4 = "V4 + between-passage covariance"
ID_SOFT = "Fast-DetectGPT terms, soft suffix scan"
ADA_SOFT = "AdaDetectGPT witness, soft suffix scan"
ADA_HARD = "AdaDetectGPT witness, hard suffix scan"

WITNESSES = ("identity", "ada", "binormal")
AGGS = ("whole", "soft", "hard")
CROSS: Dict[Tuple[str, str], str] = {
    ("identity", "whole"): V0, ("identity", "soft"): ID_SOFT, ("identity", "hard"): FS,
    ("ada", "whole"): V1, ("ada", "soft"): ADA_SOFT, ("ada", "hard"): ADA_HARD,
    ("binormal", "whole"): V4, ("binormal", "soft"): V9, ("binormal", "hard"): MAXSUF,
}
EXISTING = {"step7": (V0, V1, V9, MAXSUF), "step8": (V0, V1, V9, MAXSUF, FS, BINO, BS)}
LOCKED9 = {"cross": {f"{w}/{a}": n for (w, a), n in CROSS.items()}, "B": B_DRAWS, "gammas": GAMMAS,
           "rule": "S=V9-V4 (scan), G=V9-V1 (total): lower(S)>0 & S>=G/2 -> scan main; lower(S)>0 & S<G/2 -> both; "
                   "lower(S)<=0 -> witness explains the gain", "reproduce_tol": "one text per cell"}


def crossed_variants() -> Dict[str, Callable]:
    """The nine detectors. Existing ones use their original fitters (so the original results are reproduced exactly);
    the new ones use the same building blocks (orientation on the fitting data, the Step 7 grid)."""
    return {
        V0: EV.VARIANTS[V0], ID_SOFT: EV._token_score(E.changepoint_mixture), FS: S8._fit_fs,
        V1: EV.VARIANTS[V1], ADA_SOFT: EV._token_score(E.changepoint_mixture, C.beta_ada_official),
        ADA_HARD: EV._token_score(E.max_suffix, C.beta_ada_official),
        V4: EV.VARIANTS[V4], V9: EV.VARIANTS[V9], MAXSUF: S7.NEW_VARIANTS[MAXSUF],
    }


def arm_variants(arm: str) -> Dict[str, Callable]:
    """Arm A also needs the weighted CUSUM (pre-registered comparator, for the bootstrap); Arm C Binoculars and BS."""
    v = crossed_variants()
    if arm == "A":
        v[CUSUM] = S7.NEW_VARIANTS[CUSUM]
    if arm == "C":
        v[BINO] = S8._fit_bino; v[BS] = S8._fit_bs
    return v


# -------------------------------------------------------------------------------------- scoring a split
def score_split(S: Dict[str, List[EV.Item]], vars_: Dict[str, Callable], cfg: EV.Config, tag: dict,
                min_tokens: Optional[int] = None):
    """As EV.evaluate_split for the within-domain metrics, but also returns the scores with their source documents
    (pair ids) for the bootstrap. rows: one dict per variant with the same metric names as the original runs."""
    EV.check_disjoint(S)
    mt = cfg.min_tokens if min_tokens is None else min_tokens
    fit = [it for it in S["fit"] if len(it.tok["lp"]) >= mt]
    Ht = [it.tok for it in fit if it.label == 0]; Mt = [it.tok for it in fit if it.label == 1]
    th = [it for it in S["test"] if it.label == 0]; tm = [it for it in S["test"] if it.label == 1]
    cw = S["cal_within"]
    pid = lambda its: np.array([it.pair_id for it in its], dtype=object)
    ids = {"cal": pid(cw), "th": pid(th), "tm": pid(tm)}
    rows, store = [], []
    for name, fitter in vars_.items():
        scorer, _ = fitter(Ht, Mt)
        h, m, sw = (np.asarray(scorer([it.tok for it in x]), float) for x in (th, tm, cw))
        for arr, what in ((h, "test human"), (m, "test machine"), (sw, "cal_within")):
            if not np.all(np.isfinite(arr)):
                raise FloatingPointError(f"{name}: non-finite {what} scores ({tag})")
        r = dict(tag, variant=name, n_cal_within=len(sw), n_test_h=len(h), n_test_m=len(m), AUROC=C.auroc(h, m))
        for g in cfg.gammas:
            r[f"within FPR@{g:.0%}"] = float((C.conformal_pvalues(sw, h) <= g).mean())
            r[f"within TPR@{g:.0%}"] = float((C.conformal_pvalues(sw, m) <= g).mean())
        rows.append(r)
        store.append(dict(tag, variant=name, cal=sw, th=h, tm=m))
    return rows, store, ids


def split_arm_a(items_by_domain, D, cfg, rep):
    doms = [d for d in S7.ENGLISH_DOMAINS if d in items_by_domain]
    train = [it for d in doms if d != D for it in items_by_domain[d]]
    return S7.cap_fit(EV.make_splits(train, items_by_domain[D], cfg, rep), S7.FIT_CAP, cfg.seed * 7919 + rep)


def split_arm_c(items_by_domain, D, cfg, rep):
    other = [it for d in items_by_domain if d != D for it in items_by_domain[d]]
    return S7.cap_fit(EV.make_splits(other, items_by_domain[D], cfg, rep), S8.FIT_CAP, cfg.seed * 7919 + rep)


def run_cell(make_split: Callable[[int], dict], vars_, cfg, tag, reps=None):
    rows, store, ids = [], [], {}
    for rep in (range(cfg.repetitions) if reps is None else reps):
        rw, st, ix = score_split(make_split(rep), vars_, cfg, dict(tag, rep=rep))
        rows += rw; store += st; ids[rep] = ix
    return rows, store, ids


# ------------------------------------------------------------------------------------ reproduction check
def reproduction_check(new: pd.DataFrame, old: pd.DataFrame, names: Sequence[str], gamma: str = "within TPR@1%"):
    """Max |difference| in TPR and in machine texts per (cell, rep) between the re-run and the saved original rows."""
    key = ["model", "dataset", "rep", "variant"]
    a = new[new.variant.isin(names)].set_index(key)
    b = old[old.variant.isin(names)].set_index(key)
    j = a[[gamma, "n_test_m"]].join(b[[gamma]], rsuffix="_old", how="inner")
    missing = len(b) - len(j)
    d = (j[gamma] - j[gamma + "_old"]).abs()
    texts = (d * j["n_test_m"]).round(6)
    return {"compared": int(len(j)), "missing": int(missing), "max |TPR diff|": float(d.max()) if len(d) else None,
            "max texts differing": float(texts.max()) if len(texts) else None,
            "pass": bool(missing == 0 and len(j) > 0 and texts.max() <= 1.0 + 1e-9)}


# ----------------------------------------------------------------------------------------- A: contrasts
def crossed_contrasts(df: pd.DataFrame, metric: str = "within TPR@1%") -> dict:
    """Scan effects per witness, witness effects per aggregation, the interaction, and the 3 x 3 table of levels."""
    out = {"levels": {f"{w}/{a}": round(float(df[df.variant == CROSS[(w, a)]][metric].mean()), 4)
                      for w in WITNESSES for a in AGGS if CROSS[(w, a)] in set(df.variant)}}
    for w in WITNESSES:
        for a in ("soft", "hard"):
            out[f"scan effect | {w} witness | {a} - whole"] = CF.pooled_vs(df, CROSS[(w, a)], CROSS[(w, "whole")], metric)
    for a in AGGS:
        out[f"witness effect | {a} | binormal - ada"] = CF.pooled_vs(df, CROSS[("binormal", a)], CROSS[("ada", a)], metric)
    d = (CF._deltas(df, V9, V4, metric) - CF._deltas(df, ADA_SOFT, V1, metric)).dropna()
    per_rep = d.groupby(level="rep").mean()
    lo, hi = CF.corrected_bounds(per_rep.values)
    out["interaction | (binormal soft - whole) - (ada soft - whole)"] = {
        "mean Δ": round(float(per_rep.mean()), 4), "lower (corrected t)": round(lo, 4), "upper (corrected t)": round(hi, 4)}
    return out


def interpret(df: pd.DataFrame, metric: str = "within TPR@1%") -> dict:
    """The pre-registered reading of where V9's gain over AdaDetectGPT comes from (LOCKED9['rule'])."""
    S = CF.pooled_vs(df, V9, V4, metric); G = CF.pooled_vs(df, V9, V1, metric)
    if S["lower (corrected t)"] > 0 and S["mean Δ"] >= G["mean Δ"] / 2:
        reading = "the scan is the main source of the gain"
    elif S["lower (corrected t)"] > 0:
        reading = "both the scan and the witness contribute"
    else:
        reading = "the witness explains the gain"
    return {"S = V9 - binormal whole (scan)": S, "G = V9 - AdaDetectGPT (total)": G,
            "W = binormal whole - AdaDetectGPT (witness)": CF.pooled_vs(df, V4, V1, metric), "reading": reading}


# ---------------------------------------------------------------------------------------- C: bootstrap
def _weighted_rates(cal, cal_w, test, test_w, gamma):
    """Conformal p-values with integer resampling weights: p(s) = (1 + sum_i w_i 1{c_i >= s}) / (1 + sum_i w_i);
    returns the weighted share of test texts with p <= gamma, per draw. cal_w: (B, n_cal), test_w: (B, n_test)."""
    order = np.argsort(-cal, kind="stable")
    c_desc = cal[order]
    cum = np.concatenate([np.zeros((cal_w.shape[0], 1), np.float32), np.cumsum(cal_w[:, order], axis=1)], axis=1)
    k = np.searchsorted(-c_desc, -test, side="right")               # number of calibration scores >= s
    p = (1.0 + cum[:, k]) / (1.0 + cum[:, -1:])
    flag = p <= gamma
    tot = test_w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (flag * test_w).sum(1) / tot, np.nan)


class DocBootstrap:
    """One multinomial draw of source documents per domain (pair ids grouped by the cell's dataset), shared across
    generators, repetitions and detectors."""

    def __init__(self, ids_by_cell: Dict[tuple, Dict[int, dict]], B: int = B_DRAWS, seed: int = 2026):
        uni: Dict[str, set] = {}
        for (model, D), reps in ids_by_cell.items():
            for ix in reps.values():
                uni.setdefault(D, set()).update(*[set(v) for v in ix.values()])
        rng = np.random.default_rng(seed)
        self.col = {D: {p: j for j, p in enumerate(sorted(u))} for D, u in uni.items()}
        self.W = {D: rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=B).astype(np.float32)
                  for D, u in sorted(uni.items())}
        self.B = B

    def weights(self, D, pids):
        return self.W[D][:, [self.col[D][p] for p in pids]]

    def pooled(self, store: List[dict], ids_by_cell, variants: Sequence[str], what: str = "tpr", gamma: float = 0.01,
               identity: bool = False) -> Dict[str, np.ndarray]:
        """Per variant: the bootstrap distribution (B,) of the rate averaged over cells within a repetition, then over
        repetitions. identity=True uses unit weights (reproduces the plain estimate; for tests)."""
        acc: Dict[str, Dict[int, list]] = {v: {} for v in variants}
        for rec in store:
            v = rec["variant"]
            if v not in acc:
                continue
            D, rep = rec["dataset"], rec["rep"]
            ix = ids_by_cell[(rec["model"], D)][rep]
            key = "tm" if what == "tpr" else "th"
            if identity:
                cw = np.ones((1, len(ix["cal"])), np.float32); tw = np.ones((1, len(ix[key])), np.float32)
            else:
                cw, tw = self.weights(D, ix["cal"]), self.weights(D, ix[key])
            acc[v].setdefault(rep, []).append(_weighted_rates(rec["cal"], cw, rec[key], tw, gamma))
        return {v: np.mean([np.nanmean(np.stack(cells), axis=0) for cells in reps.values()], axis=0)
                for v, reps in acc.items() if reps}


def boot_interval(dist_a: np.ndarray, dist_b: Optional[np.ndarray] = None) -> dict:
    x = dist_a if dist_b is None else dist_a - dist_b
    x = x[np.isfinite(x)]
    return {"mean": round(float(np.mean(x)), 4), "lower (bootstrap)": round(float(np.percentile(x, 2.5)), 4),
            "upper (bootstrap)": round(float(np.percentile(x, 97.5)), 4), "draws": int(len(x))}


# -------------------------------------------------------------------------------------- D: FPR spread
def calibration_spread(n: int, gamma: float = 0.01) -> dict:
    """Realised FPR of a split-conformal threshold from n exchangeable calibration texts: Beta(k, n + 1 - k)."""
    from scipy.stats import beta
    k = int(np.floor(gamma * (n + 1)))
    if k < 1:
        return {"n": n, "k": k, "note": "too few calibration texts to flag anything"}
    dist = beta(k, n + 1 - k)
    return {"n": int(n), "k": k, "mean": round(k / (n + 1), 5), "5%": round(float(dist.ppf(0.05)), 5),
            "95%": round(float(dist.ppf(0.95)), 5), "P(realised FPR > gamma)": round(float(dist.sf(gamma)), 3)}


def fpr_summary(df: pd.DataFrame, gamma_col: str = "within FPR@1%", gamma: float = 0.01) -> pd.DataFrame:
    g = df.groupby("variant")[gamma_col]
    return pd.DataFrame({"mean achieved FPR": g.mean().round(5),
                         "share of (cell, rep) above target": g.apply(lambda s: float((s > gamma + 1e-12).mean())).round(3),
                         "max (cell, rep)": g.max().round(4)})


def direct_table7(mixed: pd.DataFrame, full: pd.DataFrame) -> dict:
    out = {}
    for arm, df in (("mixed", mixed), ("fully machine", full)):
        for ref in (V1, V0, BINO):
            if ref in set(df.variant):
                out[f"{arm} | V9 - {ref}"] = S8._compare(df, V9, ref, "within TPR@1%")
    return out
