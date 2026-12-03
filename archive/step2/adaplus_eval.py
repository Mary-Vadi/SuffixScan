"""Explicit evaluation protocol for every detector variant.

Units. Every passage is an `Item` with a pair_id (a human text and its machine continuation share it), a source_id
(the original document), its domain (dataset), generator ("human" or the model) and label. Splits are made by
pair, never by passage, and are checked for pair and source overlap before anything is fitted.

Splits for test domain D, repetition r (seeded, predetermined):
    fit         pairs of the training domains, minus the cross-domain calibration pairs  -> fit the detector
    cal_cross   a share of the training-domain pairs (humans only are used)              -> threshold, other domains
    cal_within  a share of the test-domain pairs (humans only are used)                  -> threshold, same domain
    test        the remaining test-domain pairs                                           -> all reported rates
Reported per (D, variant, repetition):
    calibrated FP / TP counts and rates at each target FPR, for both thresholds, with Clopper-Pearson intervals;
    ROC summaries on the test pairs (AUROC, pAUC, "oracle" TPR at FPR: threshold read off the test humans).
    Within-domain calibration has the split-conformal guarantee E[FPR] <= target (exchangeable humans);
    cross-domain calibration does not (it measures how the FPR transfers).
Every fitted detector (its parameters/diagnostics) and every threshold is stored in `records`.

`replicate_protocol` additionally reproduces AdaDetectGPT's own protocol (fit on all training pairs, ROC metrics on
all test pairs) for comparison with the paper.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import adaplus_core as C
import adaplus_extract as E


# ------------------------------------------------------------------------------------------------ data model
@dataclass
class Item:
    tok: dict = field(repr=False)
    label: int
    pair_id: str
    source_id: str
    domain: str
    generator: str


def items_from_cache(cache: dict, domain: str, generator: str) -> List[Item]:
    """cache = {"human": [...], "machine": [...]} with pair i = same prompt (AdaDetectGPT / Fast-DetectGPT data)."""
    if len(cache["human"]) != len(cache["machine"]):
        raise ValueError(f"{domain}: unpaired cache ({len(cache['human'])} human vs {len(cache['machine'])} machine)")
    out = []
    for i, (h, m) in enumerate(zip(cache["human"], cache["machine"])):
        pid = f"{domain}:{i}"
        out += [Item(h, 0, pid, pid, domain, "human"), Item(m, 1, pid, pid, domain, generator)]
    return out


@dataclass
class Config:
    gammas: Tuple[float, ...] = (0.01, 0.05)
    cal_cross_frac: float = 0.3      # share of training-domain pairs held out for cross-domain calibration
    cal_within_frac: float = 0.5     # share of test-domain pairs used for within-domain calibration
    repetitions: int = 10
    seed: int = 0
    min_tokens: int = 2              # passages shorter than this are excluded from fitting (recorded)
    bootstrap: int = 1000            # for the replication of AdaDetectGPT's protocol


def _split_pairs(items: List[Item], frac: float, rng) -> Tuple[List[Item], List[Item]]:
    pids = sorted({it.pair_id for it in items})
    sel = set(rng.choice(pids, int(round(frac * len(pids))), replace=False)) if pids else set()
    return [it for it in items if it.pair_id in sel], [it for it in items if it.pair_id not in sel]


def make_splits(train: List[Item], test: List[Item], cfg: Config, rep: int) -> Dict[str, List[Item]]:
    rng = np.random.default_rng(cfg.seed * 100003 + rep)
    cal_cross, fit = [], []
    for d in sorted({it.domain for it in train}):           # stratified by training domain
        a, b = _split_pairs([it for it in train if it.domain == d], cfg.cal_cross_frac, rng)
        cal_cross += a; fit += b
    cal_within, test_part = _split_pairs(test, cfg.cal_within_frac, rng)
    S = {"fit": fit, "cal_cross": [it for it in cal_cross if it.label == 0],
         "cal_within": [it for it in cal_within if it.label == 0], "test": test_part}
    check_disjoint(S)
    return S


def check_disjoint(S: Dict[str, List[Item]]):
    names = list(S)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for key in ("pair_id", "source_id"):
                a = {getattr(it, key) for it in S[names[i]]}
                b = {getattr(it, key) for it in S[names[j]]}
                if a & b:
                    raise ValueError(f"split overlap on {key}: {names[i]} vs {names[j]} ({len(a & b)} shared)")


def _ids_hash(items: List[Item]) -> str:
    return hashlib.sha256("|".join(sorted(f"{it.pair_id}/{it.label}" for it in items)).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------------- the variants (ladder)
# fit(H_tokens, M_tokens) -> (score(tokens) -> np.ndarray, diagnostics dict); higher score = more machine-like

def _passages(toks):
    return E.to_passages(toks)


def _linear(beta_fn, name):
    def fit(Ht, Mt):
        Hp, Mp = _passages(Ht), _passages(Mt)
        b = C.orient(beta_fn(Hp, Mp), Hp, Mp)
        if not np.all(np.isfinite(b)) or np.linalg.norm(b) < 1e-12:
            raise FloatingPointError(f"{name}: invalid witness coefficients")
        diag = {"beta": (b / np.linalg.norm(b)).round(6).tolist()}
        if beta_fn is _tail5 or beta_fn is _tail1:
            diag["optimiser"] = {k: v for k, v in C.TAIL_DIAG.items() if k != "messages"}
        return (lambda toks: C.stat_T(_passages(toks), b)), diag
    return fit


def _tail5(H, M): return C.beta_tail(H, M, gamma=0.05)
def _tail1(H, M): return C.beta_tail(H, M, gamma=0.01)


def _fast(Ht, Mt):
    return (lambda toks: C.stat_fast(_passages(toks))), {}


def _whitened(kind):
    def fit(Ht, Mt):
        m = C.WhitenedClassifier(kind).fit(_passages(Ht), _passages(Mt))
        return (lambda toks: m.score(_passages(toks))), m.diag
    return fit


def _token_score(score_fn, beta_fn=None):
    def fit(Ht, Mt):
        b, diag = None, {}
        if beta_fn is not None:
            Hp, Mp = _passages(Ht), _passages(Mt)
            b = C.orient(beta_fn(Hp, Mp), Hp, Mp); diag = {"beta": (b / np.linalg.norm(b)).round(6).tolist()}
        return (lambda toks: np.array([score_fn(*E.increments(t, b)) for t in toks])), diag
    return fit


VARIANTS: Dict[str, Callable] = {
    "V0 Fast-DetectGPT (analytic, full passage)": _fast,
    "V1 AdaDetectGPT (released code)":            _linear(C.beta_ada_official, "V1"),
    "V2 + paper solver Sigma^-1 delta":           _linear(C.beta_ada_paper, "V2"),
    "V3 + centred training features":             _linear(C.beta_centered, "V3"),
    "V4 + between-passage covariance":            _linear(C.beta_between, "V4"),
    "V5 + low-FPR binormal witness (5%)":         _linear(_tail5, "V5"),
    "V6 + low-FPR binormal witness (1%)":         _linear(_tail1, "V6"),
    "V7 quadratic LR (separate covariances)":     _whitened("qda"),
    "V7a covariance-only quadratic LR":           _whitened("qda_cov"),
    "V7b shared-covariance Gaussian LR":          _whitened("gauss_lda"),
    "V7c LDA (scikit-learn, auto shrinkage)":     _whitened("sk_lda"),
    "V7d logistic regression (L2)":               _whitened("logistic"),
    "V8a fixed-window max, 60 tokens":            _token_score(E.fixed_window_max),
    "V8b max suffix score":                       _token_score(E.max_suffix),
    "V8 change-point mixture score":              _token_score(E.changepoint_mixture),
    "V9 change-point mixture, V4 witness":        _token_score(E.changepoint_mixture, C.beta_between),
}
REFERENCE = "V1 AdaDetectGPT (released code)"


def train_sets(dataset: str, datasets: List[str]) -> List[str]:
    """AdaDetectGPT protocol: the other datasets; yelp/essay are trained on squad & xsum."""
    if dataset in ("yelp", "essay"):
        return ["squad", "xsum"]
    return [d for d in datasets if d != dataset]


# ------------------------------------------------------------------------------------------- one split
def evaluate_split(S: Dict[str, List[Item]], variants: Dict[str, Callable], cfg: Config, tag: dict):
    check_disjoint(S)
    fit = [it for it in S["fit"] if len(it.tok["lp"]) >= cfg.min_tokens]
    n_short = len(S["fit"]) - len(fit)
    Ht = [it.tok for it in fit if it.label == 0]; Mt = [it.tok for it in fit if it.label == 1]
    th = [it.tok for it in S["test"] if it.label == 0]; tm = [it.tok for it in S["test"] if it.label == 1]
    cc = [it.tok for it in S["cal_cross"]]; cw = [it.tok for it in S["cal_within"]]
    rows, records = [], []
    for name, fitter in variants.items():
        scorer, diag = fitter(Ht, Mt)
        h, m, sc, sw = scorer(th), scorer(tm), scorer(cc), scorer(cw)
        for arr, what in ((h, "test human"), (m, "test machine"), (sc, "cal_cross"), (sw, "cal_within")):
            if not np.all(np.isfinite(arr)):
                raise FloatingPointError(f"{name}: non-finite {what} scores ({tag})")
        r = dict(tag, variant=name, n_fit_h=len(Ht), n_fit_m=len(Mt), n_fit_short_excluded=n_short,
                 n_cal_cross=len(sc), n_cal_within=len(sw), n_test_h=len(h), n_test_m=len(m))
        r.update({k: f(h, m) for k, f in C.METRICS.items()})
        rec = dict(tag, variant=name, diagnostics=diag, fit_ids=_ids_hash(S["fit"]), test_ids=_ids_hash(S["test"]),
                   thresholds={})
        for g in cfg.gammas:
            for cal, cname in ((sw, "within"), (sc, "cross")):
                fp = int((C.conformal_pvalues(cal, h) <= g).sum()); tp = int((C.conformal_pvalues(cal, m) <= g).sum())
                lo, hi = C.clopper_pearson(fp, len(h))
                r[f"{cname} FP@{g:.0%}"] = fp
                r[f"{cname} FPR@{g:.0%}"] = fp / len(h)
                r[f"{cname} FPR@{g:.0%} CI"] = f"[{lo:.4f}, {hi:.4f}]"
                r[f"{cname} TPR@{g:.0%}"] = tp / len(m)
                rec["thresholds"][f"{cname}@{g}"] = C.conformal_threshold(cal, g)
        rows.append(r); records.append(rec)
    return rows, records


# ----------------------------------------------------------------------------------- the full protocol
def run_protocol(items_by_domain: Dict[str, List[Item]], datasets: List[str], cfg: Config,
                 variants: Dict[str, Callable] = VARIANTS, model_tag: str = ""):
    rows, records = [], []
    for D in datasets:
        tr = [d for d in train_sets(D, datasets) if d in items_by_domain]
        if D not in items_by_domain or not tr:
            continue
        train = [it for d in tr for it in items_by_domain[d]]
        for rep in range(cfg.repetitions):
            S = make_splits(train, items_by_domain[D], cfg, rep)
            rw, rc = evaluate_split(S, variants, cfg, {"model": model_tag, "dataset": D, "rep": rep})
            rows += rw; records += rc
    return pd.DataFrame(rows), records


def summarise(df: pd.DataFrame, cfg: Config, ref: str = REFERENCE) -> pd.DataFrame:
    """Mean over repetitions and the 2.5-97.5% range across repetitions (variability of fitting + calibration +
    test split, conditional on this data sample); paired differences to the reference per repetition."""
    keys = ["model", "dataset", "variant"]
    metrics = ["AUROC", "pAUC@10%", "oracle TPR@1%", "oracle TPR@5%"] + \
        [f"{c} {k}@{g:.0%}" for g in cfg.gammas for c in ("within", "cross") for k in ("FPR", "TPR")]
    g = df.groupby(keys, sort=False)[metrics]
    out = g.mean()
    for mname in ("AUROC", f"within TPR@{cfg.gammas[-1]:.0%}", f"within FPR@{cfg.gammas[-1]:.0%}"):
        q = df.groupby(keys, sort=False)[mname].quantile([0.025, 0.975]).unstack()
        out[f"{mname} range"] = "[" + q[0.025].round(4).astype(str) + ", " + q[0.975].round(4).astype(str) + "]"
    for mname in ("AUROC", f"within TPR@{cfg.gammas[-1]:.0%}"):
        base = df[df.variant == ref][["model", "dataset", "rep", mname]].rename(columns={mname: "_ref"})
        mm = df[keys + ["rep", mname]].merge(base, on=["model", "dataset", "rep"])
        mm["_d"] = mm[mname] - mm["_ref"]
        a = mm.groupby(keys, sort=False)["_d"].agg(mean="mean", lo=lambda x: np.quantile(x, 0.025),
                                                   hi=lambda x: np.quantile(x, 0.975))
        txt = a["mean"].map("{:+.4f}".format) + " [" + a["lo"].map("{:+.4f}".format) + ", " + a["hi"].map("{:+.4f}".format) + "]"
        out[f"Δ{mname} vs V1 (over repetitions)"] = txt.reindex(out.index)
    return out.reset_index()


# ----------------------------------------------------- replication of AdaDetectGPT's protocol (for the paper)
def replicate_protocol(items_by_domain: Dict[str, List[Item]], datasets: List[str], cfg: Config,
                       variants: Dict[str, Callable] = VARIANTS, model_tag: str = "") -> pd.DataFrame:
    """Fit on ALL training-domain pairs, ROC metrics on ALL test pairs (as in the paper). The paired bootstrap is over
    test pairs and is conditional on the fitted detector (it does not include fitting variability)."""
    rows = []
    for D in datasets:
        tr = [d for d in train_sets(D, datasets) if d in items_by_domain]
        if D not in items_by_domain or not tr:
            continue
        fit = [it for d in tr for it in items_by_domain[d] if len(it.tok["lp"]) >= cfg.min_tokens]
        Ht = [it.tok for it in fit if it.label == 0]; Mt = [it.tok for it in fit if it.label == 1]
        test = items_by_domain[D]
        th = [it.tok for it in test if it.label == 0]; tm = [it.tok for it in test if it.label == 1]
        sc = {}
        for name, fitter in variants.items():
            scorer, _ = fitter(Ht, Mt)
            sc[name] = (scorer(th), scorer(tm))
        hr, mr = sc[REFERENCE]
        for name, (h, m) in sc.items():
            r = {"model": model_tag, "dataset": D, "variant": name, **{k: f(h, m) for k, f in C.METRICS.items()}}
            for k in ("AUROC", "oracle TPR@1%"):
                pt, lo, hi = C.paired_bootstrap(h, m, hr, mr, C.METRICS[k], B=cfg.bootstrap)
                r[f"Δ{k} vs V1 [95% CI, conditional]"] = f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            rows.append(r)
    return pd.DataFrame(rows)


def across_cells(df: pd.DataFrame, metric: str = "AUROC", ref: str = REFERENCE) -> pd.DataFrame:
    """DESCRIPTIVE summary over (model, dataset) cells: mean and median difference to the reference, wins.
    A Wilcoxon p-value is shown for orientation only: cells share datasets and training data, so they are not
    independent units, and a handful of cells carries little evidence."""
    from scipy.stats import wilcoxon
    piv = df.pivot_table(index=["model", "dataset"], columns="variant", values=metric)
    out = []
    for v in piv.columns:
        if v == ref:
            continue
        d = (piv[v] - piv[ref]).dropna()
        p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
        out.append({"variant": v, f"mean Δ{metric}": d.mean(), f"median Δ{metric}": d.median(),
                    "wins": int((d > 0).sum()), "cells": len(d), "Wilcoxon p (descriptive)": p})
    return pd.DataFrame(out).sort_values(f"mean Δ{metric}", ascending=False).reset_index(drop=True)
