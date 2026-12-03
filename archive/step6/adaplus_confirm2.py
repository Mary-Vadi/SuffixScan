"""Pre-registered decision for the V13 confirmation (written 29 Nov 2026, before any confirmatory data; V13_NOTE.md).

Models never used before: Qwen2.5-7B, Mistral-7B, Llama-3-8B (AdaDetectGPT's newer-model experiment).
Datasets: xsum, squad, writing, yelp, essay. Arms: 'released' (official builder output: 120-token human prompt +
machine continuation, i.e. mixed texts) and 'noprompt' (prompt cut exactly as the builder made it and both texts
re-scored, i.e. fully machine-written). Outcome: within-domain calibrated TPR; effect = V13 minus comparator, averaged
over the model x dataset cells within each split; corrected resampled-t 95% bounds (adaplus_confirm.pooled_vs).

P1: V13 - AdaDetectGPT (V1) at 1% FPR: lower bound > 0 in both arms.
P2: V13 - Fast-DetectGPT (V0) at 1% FPR: lower bound > 0 in both arms.
Secondary (reported regardless): the same at 5% FPR and AUROC; cells won / lost and the worst cell; achieved FPR;
V13 vs V9. A missing cell fails a primary test (no vacuous pass).
"""
from __future__ import annotations

from typing import Dict

import pandas as pd

import adaplus_confirm as CF

V13 = "V13 change-point LR, estimated drifts"
V1 = "V1 AdaDetectGPT (released code)"
V0 = "V0 Fast-DetectGPT (analytic, full passage)"
V9 = "V9 change-point mixture, V4 witness"


def cells(df: pd.DataFrame, method: str, ref: str, metric: str) -> pd.Series:
    a = df[df.variant == method].set_index(["model", "dataset", "rep"])[metric]
    b = df[df.variant == ref].set_index(["model", "dataset", "rep"])[metric]
    return (a - b.reindex(a.index)).dropna().groupby(level=["model", "dataset"]).mean()


def decision(arms: Dict[str, pd.DataFrame], expected_cells: int) -> dict:
    res = {"expected cells per arm": expected_cells}
    for ref, tag in ((V1, "P1 V13 > AdaDetectGPT"), (V0, "P2 V13 > Fast-DetectGPT")):
        ok = True
        for arm in ("released", "noprompt"):
            df = arms.get(arm)
            if df is None or not len(df):
                res[f"{tag} | {arm}"] = "arm missing"; ok = False; continue
            p = CF.pooled_vs(df, V13, ref, "within TPR@1%")
            passed = p["cells"] == expected_cells and p["lower (corrected t)"] > 0
            ok &= passed
            res[f"{tag} | {arm} | TPR@1%"] = {**p, "pass": bool(passed)}
        res[f"{tag} at 1% FPR in both arms"] = bool(ok)
    for arm, df in arms.items():
        if df is None or not len(df):
            continue
        for ref in (V1, V0, V9):
            for metric in ("within TPR@1%", "within TPR@5%", "AUROC"):
                p = CF.pooled_vs(df, V13, ref, metric)
                c = cells(df, V13, ref, metric)
                res[f"secondary | {arm} | V13 - {ref.split(' (')[0]} | {metric}"] = {
                    **p, "cells won": int((c > 0).sum()), "tied": int((c == 0).sum()), "lost": int((c < 0).sum()),
                    "worst cell": round(float(c.min()), 4), "worst cell at": "/".join(c.idxmin()) if len(c) else None}
        fpr = df[df.variant == V13][["within FPR@1%", "within FPR@5%"]].mean()
        res[f"secondary | {arm} | V13 achieved FPR"] = {k: round(float(v), 4) for k, v in fpr.items()}
    return res
