"""Step 8: suffix scanning as a training-free add-on for zero-shot detectors (pre-registered 30 Nov 2026, before any
Step 8 data existed; plan: Claude doc "Step 8 plan: suffix scanning as an add-on for zero-shot detectors").

Add-ons (both nest their original detector: the full text, k = 0, is one candidate):
  FS (suffix-scanned Fast-DetectGPT): max_k sum_{t>=k} Z_t / sqrt(sum_{t>=k} s_t^2), Z_t = log p(x_t) - mu_t and
     s_t^2 = its variance (Fast-DetectGPT's analytic terms, scorer = reference = generator).
  BS (suffix-scanned Binoculars): detector score -min_k sum_{t>=k} l_t / sum_{t>=k} chi_t, l_t = -log p_perf(x_t),
     chi_t = -sum_v p_obs(v) log p_perf(v) (Falcon-7B observer / Falcon-7B-Instruct performer, 8-bit as in Step 7).
  Grid: k = 0, 5, 10, ... with at least 60 scored tokens after k (V9's grid).

Arm C (fresh human text from 2025): BBC News 2025-02..06 and arXiv 2025-01..05 (RealTimeData, LatestEval). Each
document gives a human text (first 200 generator tokens), a mixed text (first k human tokens, k ~ U{20..180} moved to a
word start, + machine continuation to 200 tokens) and a fully machine text (200 tokens generated after the first ~30
human tokens, which are then removed). Generators = white-box scorers = Qwen2.5-7B, Mistral-7B-v0.1, Llama-3-8B.
Cells = generator x domain (6).

H1 (primary, Arm C mixed): FS - Fast-DetectGPT and BS - Binoculars in within-domain calibrated TPR at 1% FPR, pooled
    over cells within each of 10 splits, corrected resampled-t 95% lower bound > 0 for EACH; at least 5 of 6 cells.
H2 (primary, Arm C fully machine): the same differences, lower bound > -0.02 for EACH; at least 5 of 6 cells.
S1 (secondary, Step 7 RAID Arm B texts reused, Llama-3-8B scorer): H2's comparisons, at least 9 of 11 generators.
S2-S4, D1-D3: secondary and descriptive (see `decision8`).
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import adaplus_confirm as CF
import adaplus_eval as EV
import adaplus_extract as E
import adaplus_step7 as S7

# ------------------------------------------------------------------------------------------------ constants
FS = "FS suffix-scanned Fast-DetectGPT"
BS = "BS suffix-scanned Binoculars"
V0, V1, V9, MAXSUF, BINO = S7.V0, S7.V1, S7.V9, S7.MAXSUF, S7.BINO
PRIMARY = ((FS, V0), (BS, BINO))
S2_REFS = (V9, V1, MAXSUF)
MIN_LEN, STEP = 60, 5               # suffix grid (V9's)
H2_MARGIN = -0.02
MIN_CELLS_C = 5                     # of 6
MIN_GENERATORS_S1 = 9               # of 11
FPR_OK = 0.015

TOTAL_TOKENS = S7.TOTAL_TOKENS      # 200
DOC_TOKENS = 230                    # a document needs at least this many tokens under all three tokenizers
PER_DOMAIN = 2500                   # documents drawn per domain (seeded)
PROMPT_FULL, PROMPT_LO, PROMPT_HI = 30, 20, 40   # fully machine text: prompt of ~30 human tokens (word start), removed
MIN_TOKENS_FULL = 150               # a fully machine text shorter than this (generator tokens, re-tokenised) is dropped
FIT_CAP = S7.FIT_CAP
BBC_MONTHS = ["2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]
ARXIV_MONTHS = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05"]
DOMAINS = ["bbc2025", "arxiv2025"]

LOCKED8 = {"primary": [list(p) for p in PRIMARY], "H2_margin": H2_MARGIN, "min_cells": MIN_CELLS_C,
           "min_generators_S1": MIN_GENERATORS_S1, "grid": {"min_len": MIN_LEN, "step": STEP},
           "doc_tokens": DOC_TOKENS, "per_domain": PER_DOMAIN, "prompt_full": [PROMPT_FULL, PROMPT_LO, PROMPT_HI],
           "min_tokens_full": MIN_TOKENS_FULL, "bbc_months": BBC_MONTHS, "arxiv_months": ARXIV_MONTHS,
           "fit_cap": FIT_CAP, "metric": "within TPR@1%", "max_cut_mismatch": 0.05, "fpr_ok": FPR_OK}


# ------------------------------------------------------------------------------------------- the add-ons
def suffix_starts(T: int, min_len: int = MIN_LEN, step: int = STEP) -> np.ndarray:
    """Candidate starts k = 0, step, ... with at least min_len tokens after k (only k = 0 when T < min_len)."""
    return np.arange(0, max(T - min_len, 0) + 1, step)


def fs_stat(Z, s2, min_len: int = MIN_LEN, step: int = STEP) -> float:
    """FS on Fast-DetectGPT's analytic terms (k = 0 gives Fast-DetectGPT's statistic exactly)."""
    return E.max_suffix(np.asarray(Z, float), np.asarray(s2, float), min_len, step)


def bino_ratio(l, x) -> float:
    """Binoculars score from its per-token terms: mean log-perplexity / mean cross-perplexity (lower = machine)."""
    l, x = np.asarray(l, np.float64), np.asarray(x, np.float64)
    return float(l.sum() / x.sum())


def bs_ratio(l, x, min_len: int = MIN_LEN, step: int = STEP) -> float:
    """Smallest suffix Binoculars ratio over the grid (k = 0 gives Binoculars exactly)."""
    l, x = np.asarray(l, np.float64), np.asarray(x, np.float64)
    cl, cx = np.cumsum(l[::-1])[::-1], np.cumsum(x[::-1])[::-1]
    ks = suffix_starts(len(l), min_len, step)
    return float((cl[ks] / cx[ks]).min())


def binoculars_terms(texts: Sequence[str], tok, observer, performer, device: str = "cuda", max_tokens: int = 512,
                     batch_size: int = 8) -> List[dict]:
    """Per-token Binoculars terms for each text, tokenised exactly as `adaplus_step7.binoculars_score` (truncation at
    max_tokens, no added special tokens beyond the tokenizer's default). Texts are batched by length with right
    padding; for text i with n real tokens: l = -log p_perf(x_t) and x = -sum_v p_obs(v) log p_perf(v) for the n - 1
    predicted positions, and x_last = the cross-entropy at the last position (used by the official package's mean;
    reported only). bino_ratio(l, x) == adaplus_step7.binoculars_score(text) up to float rounding."""
    import torch
    lens = [len(tok([t], truncation=True, max_length=max_tokens, return_token_type_ids=False)["input_ids"][0])
            for t in texts]
    order = np.argsort(lens, kind="stable")
    out: List[Optional[dict]] = [None] * len(texts)
    side, pad = tok.padding_side, tok.pad_token
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        for b0 in range(0, len(texts), batch_size):
            idx = order[b0:b0 + batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                      max_length=max_tokens, return_token_type_ids=False).to(device)
            with torch.no_grad():
                lo = observer(**enc).logits.float()
                lp = performer(**enc).logits.float()
            logp = torch.log_softmax(lp, -1)
            ce = -(torch.softmax(lo, -1) * logp).sum(-1)                       # [B, L]
            nll = -logp[:, :-1].gather(-1, enc["input_ids"][:, 1:, None]).squeeze(-1)
            n = enc["attention_mask"].sum(1).tolist()
            for j, i in enumerate(idx):
                out[i] = {"l": nll[j, :n[j] - 1].double().cpu().numpy(), "x": ce[j, :n[j] - 1].double().cpu().numpy(),
                          "x_last": float(ce[j, n[j] - 1])}
            del lo, lp, logp, ce, nll
    finally:
        tok.padding_side, tok.pad_token = side, pad
    return out


def official_style_ratio(terms: dict) -> float:
    """The official Binoculars package averages the cross-perplexity over all positions including the last one
    (which predicts beyond the text); reported as a check only."""
    x = np.r_[terms["x"], terms["x_last"]]
    return float(np.mean(terms["l"]) / np.mean(x))


# ------------------------------------------------------------------------------------------ the variants
def _fit_fs(Ht, Mt):
    return (lambda toks: np.array([fs_stat(*E.increments(t, None)) for t in toks])), {"fitting": "none"}


def _bino_terms(t):
    b = t["ext"]["bino"]
    return b["l"], b["x"]


def _fit_bino(Ht, Mt):
    """Binoculars from the stored per-token terms (lower = machine, so the detector score is its negative)."""
    return (lambda toks: np.array([-bino_ratio(*_bino_terms(t)) for t in toks])), {"fitting": "none"}


def _fit_bs(Ht, Mt):
    return (lambda toks: np.array([-bs_ratio(*_bino_terms(t)) for t in toks])), {"fitting": "none"}


ZERO_SHOT: Dict[str, Callable] = {V0: EV.VARIANTS[V0], FS: _fit_fs, BINO: _fit_bino, BS: _fit_bs}
FITTED: Dict[str, Callable] = {V9: EV.VARIANTS[V9], V1: EV.VARIANTS[V1], MAXSUF: S7.NEW_VARIANTS[MAXSUF]}


def variants(with_fitted: bool = True) -> Dict[str, Callable]:
    return {**ZERO_SHOT, **(FITTED if with_fitted else {})}


# ------------------------------------------------------------------------------------------------ Arm C data
_BBC_BOILER = re.compile(r"This video can not be played\s*To play this video you need to enable JavaScript in your browser\.?")
_ARX_INTRO = re.compile(r"§\s*introduction\b", re.I)
_ARX_MARK = re.compile(r"\s*<(?:cit\.|ref)>")
_WS = re.compile(r"\s+")


def clean_bbc(text) -> Optional[str]:
    """BBC article body: the video-player notice removed, whitespace runs collapsed to one space, stripped."""
    if not isinstance(text, str):
        return None
    t = _WS.sub(" ", _BBC_BOILER.sub(" ", text)).strip()
    return t or None


def clean_arxiv(text) -> Optional[str]:
    """arXiv paper: the introduction section only (from the first '§ Introduction' heading to the next '§'), citation
    and reference placeholders removed, whitespace collapsed. None if there is no introduction heading."""
    if not isinstance(text, str):
        return None
    m = _ARX_INTRO.search(text)
    if m is None:
        return None
    body = text[m.end():]
    nxt = body.find("§")
    body = body if nxt < 0 else body[:nxt]
    t = _WS.sub(" ", _ARX_MARK.sub("", body)).strip()
    return t or None


def arm_c_documents(bbc: pd.DataFrame, arxiv: pd.DataFrame) -> pd.DataFrame:
    """bbc: columns link, content (+ month); arxiv: entry_id, text (+ month). One row per document (source id,
    domain, cleaned text); duplicates by id or by cleaned text are dropped (first kept)."""
    b = pd.DataFrame({"source": "bbc:" + bbc["link"].astype(str), "domain": DOMAINS[0],
                      "text": [clean_bbc(t) for t in bbc["content"]]})
    a = pd.DataFrame({"source": "arxiv:" + arxiv["entry_id"].astype(str).str.replace(r"v\d+$", "", regex=True),
                      "domain": DOMAINS[1], "text": [clean_arxiv(t) for t in arxiv["text"]]})
    d = pd.concat([b, a], ignore_index=True).dropna(subset=["text"])
    return d.drop_duplicates("source").drop_duplicates("text").reset_index(drop=True)


def arm_c_plan(docs: pd.DataFrame, token_counts: Dict[str, Sequence[int]], seed: int,
               per_domain: int = PER_DOMAIN) -> pd.DataFrame:
    """Documents with at least DOC_TOKENS tokens under every tokenizer; up to per_domain per domain chosen by a seeded
    hash of the source id; seeded k and decoding as in Step 7."""
    ok = np.all([np.asarray(c) >= DOC_TOKENS for c in token_counts.values()], axis=0)
    d = docs[ok].copy()
    d["_u"] = [S7.stable_uniform("pick8|" + s, seed) for s in d["source"]]
    d = d.sort_values("_u").groupby("domain", sort=False).head(per_domain).drop(columns="_u")
    d = d.sort_values(["domain", "source"]).reset_index(drop=True)
    d["k"] = [S7.draw_k(s, seed) for s in d["source"]]
    d["decoding"] = [S7.draw_decoding(s, seed) for s in d["source"]]
    return d


def generate_full(model, tok, rows: List[dict], seed: int, batch_size: int = 48, device: str = "cuda") -> List[dict]:
    """Fully machine text for one generator: the prompt is the tokenizer's special prefix + the first p human tokens
    (p = PROMPT_FULL moved to a word start within [PROMPT_LO, PROMPT_HI]); the model generates exactly TOTAL_TOKENS
    tokens (EOS suppressed), with the document's decoding (Step 7's explicit SAMPLING); the prompt is then removed.
    Returns one record per row: text (decoded generation, outer whitespace stripped), gen_ids, prompt length."""
    import torch
    sp = S7.special_prefix(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prepared = []
    for r in rows:
        ids = S7.content_ids(tok, r["text"])
        p = S7.snap_k(tok, ids, PROMPT_FULL, PROMPT_LO, PROMPT_HI)
        prepared.append(dict(r, p=p, prompt_ids=ids[:p]))
    out = []
    for dec in sorted({r["decoding"] for r in prepared}):
        group = sorted([r for r in prepared if r["decoding"] == dec], key=lambda r: (r["p"], r["source"]))
        for b0 in range(0, len(group), batch_size):
            batch = group[b0:b0 + batch_size]
            inputs = [sp + r["prompt_ids"] for r in batch]
            L = max(len(x) for x in inputs)
            ids = torch.tensor([[pad] * (L - len(x)) + x for x in inputs], device=device)
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in inputs], device=device)
            torch.manual_seed(int(S7.stable_uniform(f"genfull|{dec}|{batch[0]['source']}", seed) * 2 ** 31))
            with torch.no_grad():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=TOTAL_TOKENS,
                                   min_new_tokens=TOTAL_TOKENS, pad_token_id=pad, **S7.SAMPLING[dec])
            for r, row in zip(batch, g[:, L:].tolist()):
                gen = row[:TOTAL_TOKENS]
                out.append({"source": r["source"], "domain": r["domain"], "decoding": dec, "p": r["p"],
                            "full": tok.decode(gen, skip_special_tokens=True).strip(), "gen_ids": gen})
    order = {r["source"]: i for i, r in enumerate(rows)}
    return sorted(out, key=lambda r: order[r["source"]])


def full_status(tok, rec: dict) -> str:
    if S7.degenerate(rec["gen_ids"]):
        return "degenerate"
    return "ok" if len(S7.content_ids(tok, rec["full"])) >= MIN_TOKENS_FULL else "short"


def items_arm_c(cache: dict, domain: str, model: str, which: str) -> List[EV.Item]:
    """cache: {"human": [...], "mixed": [...], "full": [...], "info": [...]} in document order (documents whose mixed and
    fully machine texts both passed the checks). which = "mixed" (H1) or "full" (H2). Pair id = the document."""
    n = len(cache["info"])
    if not all(len(cache[k]) == n for k in ("human", "mixed", "full")):
        raise ValueError(f"{model}/{domain}: unpaired cache")
    out = []
    for h, m, inf in zip(cache["human"], cache[which], cache["info"]):
        pid = f"C:{domain}:{inf['source']}"
        h = dict(h, info=dict(inf, role="human")); m = dict(m, info=dict(inf, role=which))
        out += [EV.Item(h, 0, pid, pid, domain, "human"), EV.Item(m, 1, pid, pid, domain, model)]
    return out


# ---------------------------------------------------------------------------------------------- protocol
def run_arm_c_cell(items_by_domain: Dict[str, List[EV.Item]], D: str, cfg: EV.Config, vars_: Dict[str, Callable],
                   model: str, fit_items: Optional[List[EV.Item]] = None, fit_cap: int = FIT_CAP,
                   reps: Optional[Sequence[int]] = None):
    """One cell (model, D): fit (fitted comparators only) on the other domain's pairs (capped), calibrate within D,
    test on the rest of D. fit_items overrides the fitting pool (e.g. the other domain's texts when that cell itself is
    excluded from evaluation). Zero-shot detectors ignore the fitting data."""
    train = fit_items if fit_items is not None else [it for d in items_by_domain if d != D for it in items_by_domain[d]]
    if not train:
        raise ValueError(f"{model}/{D}: no texts of the other domain to fit on")
    rows, records = [], []
    for rep in (range(cfg.repetitions) if reps is None else reps):
        Sp = S7.cap_fit(EV.make_splits(train, items_by_domain[D], cfg, rep), fit_cap, cfg.seed * 7919 + rep)
        rw, rc = EV.evaluate_split(Sp, vars_, cfg, {"model": model, "dataset": D, "rep": rep})
        rows += rw; records += rc
    return rows, records


# ------------------------------------------------------------------------------------------- the decision
def _compare(df: pd.DataFrame, meth: str, ref: str, metric: str) -> dict:
    p = CF.pooled_vs(df, meth, ref, metric)
    c = (df[df.variant == meth].set_index(["model", "dataset", "rep"])[metric] -
         df[df.variant == ref].set_index(["model", "dataset", "rep"])[metric]).dropna() \
        .groupby(level=["model", "dataset"]).mean()
    return {**p, "cells won": int((c > 0).sum()), "lost": int((c < 0).sum()),
            "worst cell": round(float(c.min()), 4) if len(c) else None,
            "worst cell at": "/".join(c.idxmin()) if len(c) else None}


def _has(df, *names) -> bool:
    return df is not None and len(df) > 0 and all(n in set(df.variant) for n in names)


def decision8(mixed: pd.DataFrame, full: pd.DataFrame, s1: Optional[pd.DataFrame] = None) -> dict:
    """Pre-registered rule (module docstring). A comparison that cannot be computed fails (no vacuous pass)."""
    res = {"locked": LOCKED8}
    flags = {}
    for hyp, df, margin, label in (("H1", mixed, 0.0, "beats"), ("H2", full, H2_MARGIN, "not worse than")):
        ok = True
        for meth, ref in PRIMARY:
            key = f"{hyp} {meth.split(' ')[0]} {label} {ref}"
            if not _has(df, meth, ref):
                res[key] = "comparison missing"; flags[(hyp, meth)] = False; ok = False; continue
            p = _compare(df, meth, ref, "within TPR@1%")
            passed = p["cells"] >= MIN_CELLS_C and p["lower (corrected t)"] > margin
            res[key] = {**p, "pass": bool(passed)}
            flags[(hyp, meth)] = bool(passed); ok &= passed
        res[hyp + (" (fresh mixed text: FS beats Fast-DetectGPT and BS beats Binoculars at 1% FPR)" if hyp == "H1" else
                   " (fresh fully machine text: FS and BS not worse than their detectors by 2 points)")] = bool(ok)
        flags[hyp] = bool(ok)
    per = {m.split(" ")[0]: ("improves mixed text, no cost on fully machine text" if flags[("H1", m)] and flags[("H2", m)]
                             else "improves mixed text, with a cost on fully machine text" if flags[("H1", m)]
                             else "no improvement on mixed text") for m, _ in PRIMARY}
    res["per add-on"] = per
    res["claim supported"] = (
        "main claim (H1 and H2): a training-free add-on that improves both detectors on mixed text at no cost on fully "
        "machine text" if flags["H1"] and flags["H2"] else
        "mixed text only (H1), with a measured cost on fully machine text" if flags["H1"] else
        "helps one detector only (see 'per add-on')" if any(flags[("H1", m)] for m, _ in PRIMARY) else
        "not supported as pre-registered (see the comparisons)")
    if s1 is not None and len(s1):
        ok = True
        for meth, ref in PRIMARY:
            key = f"S1 | RAID (reused) | {meth.split(' ')[0]} not worse than {ref}"
            if not _has(s1, meth, ref):
                res[key] = "comparison missing"; ok = False; continue
            p = _compare(s1, meth, ref, "within TPR@1%")
            g = int(s1[s1.variant == meth]["model"].nunique())
            passed = g >= MIN_GENERATORS_S1 and p["lower (corrected t)"] > H2_MARGIN
            res[key] = {**p, "generators": g, "pass": bool(passed)}; ok &= passed
        res["S1 (RAID fully machine, reused Step 7 texts: same rule as H2)"] = bool(ok)
    else:
        res["S1 (RAID fully machine, reused Step 7 texts: same rule as H2)"] = "not run"
    for arm, df in (("Arm C mixed", mixed), ("Arm C full", full), ("S1 RAID", s1)):
        if df is None or not len(df):
            continue
        present = set(df.variant)
        # the primary pairs first, then each add-on against V9, AdaDetectGPT, the Step 7 max-suffix scan (S2) and the
        # other zero-shot detector (FS vs Binoculars, BS vs Fast-DetectGPT)
        pairs = list(PRIMARY) + [(FS, r) for r in S2_REFS + (BINO,)] + [(BS, r) for r in S2_REFS + (V0,)]
        for meth, ref in pairs:
            if meth not in present or ref not in present:
                continue
            for metric in ("within TPR@1%", "within TPR@5%", "AUROC"):
                res[f"secondary | {arm} | {meth.split(' ')[0]} - {ref} | {metric}"] = _compare(df, meth, ref, metric)
        fpr = df.groupby("variant")["within FPR@1%"].mean()
        res[f"S4 | {arm} | achieved FPR at the 1% target"] = {k: round(float(v), 4) for k, v in fpr.items()}
        res[f"S4 | {arm} | all methods <= {FPR_OK}"] = bool((fpr <= FPR_OK).all())
        res[f"levels | {arm} | mean within TPR@1%"] = {k: round(float(v), 4) for k, v in
                                                       df.groupby("variant")["within TPR@1%"].mean().items()}
    return res
