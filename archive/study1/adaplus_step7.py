"""Step 7: confirmation of change-point detection on mixed-authorship text (pre-registered 30 Nov 2026, before any
Step 7 data existed; plan: "Step 7 plan: confirming change-point detection on mixed-authorship text").

Methods (locked before Step 7): V9 (primary) = change-point mixture score on V4-witness increments (adaplus_eval,
CODE_SHA 0d792943); V13 (secondary) = change-point likelihood ratio with estimated drifts (adaplus_v13, 13943f57).

Arm A (mixed text): RAID English human documents (8 domains). For each document, k ~ U{20..180}: positive = first k
human tokens + machine continuation to 200 tokens; negative = first 200 human tokens. Generators = scorers =
Qwen2.5-7B, Mistral-7B-v0.1, Llama-3-8B (white-box). Cells = model x domain (24).
Arm B (fully machine, black-box): RAID's own machine texts (11 generators, 5 closed), no attack, scored by Llama-3-8B,
first 200 tokens. Cells = generator x domain; fitting leaves out the test generator and the test domain.

H1 (primary, Arm A): V9 - comparator in within-domain calibrated TPR at 1% FPR, averaged over cells within each of 10
    splits, corrected resampled-t 95% lower bound > 0, for EACH comparator in H1_REFS (AdaDetectGPT, Fast-DetectGPT,
    the weighted CUSUM-max change-point test of Li, Zhu, Li & Shi 2026). At least MIN_CELLS_A cells.
H2 (primary, Arm B): V9 - comparator, same outcome: lower bound > -0.02 for each of H2_REFS (AdaDetectGPT,
    Fast-DetectGPT). At least MIN_GENERATORS_B generators.
S1-S4, D1-D4: secondary and descriptive (see `decision7`).
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import adaplus_confirm as CF
import adaplus_core as C
import adaplus_eval as EV
import adaplus_extract as E

# ------------------------------------------------------------------------------------------------ constants
V9 = "V9 change-point mixture, V4 witness"
V13 = "V13 change-point LR, estimated drifts"
V1 = "V1 AdaDetectGPT (released code)"
V0 = "V0 Fast-DetectGPT (analytic, full passage)"
CUSUM = "CUSUM-max change-point test (Li et al. 2026), V4 witness"
CUSUM_DRIFT = "CUSUM-max, drift form (Gaussian GLR), V4 witness"
MAXSUF = "Max-suffix scan, V4 witness"
CLIP = "Clipped AdaDetectGPT (Li, Chakraborty & Tewari 2026)"
BINO = "Binoculars (Falcon-7B / Falcon-7B-Instruct, 8-bit)"

H1_REFS = (V1, V0, CUSUM)
H2_REFS = (V1, V0)
S1_REFS = (CUSUM_DRIFT, MAXSUF, CLIP, BINO)
H2_MARGIN = -0.02
MIN_CELLS_A = 20                 # of 24
MIN_GENERATORS_B = 9             # of 11
FPR_OK = 0.015                   # S4: mean achieved FPR at the 1% target

ENGLISH_DOMAINS = ["abstracts", "books", "news", "poetry", "recipes", "reddit", "reviews", "wiki"]
RAID_GENERATORS = ["chatgpt", "gpt4", "gpt3", "gpt2", "llama-chat", "mistral", "mistral-chat", "mpt", "mpt-chat",
                   "cohere", "cohere-chat"]
CLOSED_GENERATORS = {"chatgpt", "gpt4", "gpt3", "cohere", "cohere-chat"}
CHAT_GENERATORS = {"chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat", "cohere-chat"}

TOTAL_TOKENS = 200               # Arm A text length (generator tokens) and Arm B truncation (scorer tokens)
K_MIN, K_MAX = 20, 180           # Arm A human prefix length, uniform
MIN_TOKENS_B = 100               # Arm B: machine texts shorter than this (scorer tokens) are dropped
PER_GENERATOR_B = 2400           # Arm B machine texts per generator (stratified by domain)
FIT_CAP = 1500                   # at most this many pairs in a fitting set (seeded subsample; Step 6 used ~1190)
CUSUM_MIN_SEG = 5                # tokens on each side of a CUSUM split
CLIP_QUANTILES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
SAMPLING = {"default": dict(do_sample=True, top_k=50, top_p=1.0, temperature=1.0, repetition_penalty=1.0),
            "reppen": dict(do_sample=True, top_k=50, top_p=1.0, temperature=1.0, repetition_penalty=1.2)}

LOCKED7 = {"primary": V9, "H1_refs": list(H1_REFS), "H2_refs": list(H2_REFS), "H2_margin": H2_MARGIN,
           "metric": "within TPR@1%", "min_cells_A": MIN_CELLS_A, "min_generators_B": MIN_GENERATORS_B,
           "total_tokens": TOTAL_TOKENS, "k_range": [K_MIN, K_MAX], "fit_cap": FIT_CAP,
           "per_generator_B": PER_GENERATOR_B, "boundary": "drawn k moved to the nearest word start", "max_cut_mismatch": 0.05, "min_tokens_B": MIN_TOKENS_B, "cusum_min_seg": CUSUM_MIN_SEG,
           "clip_quantiles": list(CLIP_QUANTILES), "sampling": SAMPLING}


# ------------------------------------------------------------------------------------- seeded assignments
def stable_uniform(key: str, seed: int) -> float:
    """Deterministic U[0,1) from a string key (platform independent)."""
    h = hashlib.sha256(f"{seed}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def draw_k(doc_id: str, seed: int, lo: int = K_MIN, hi: int = K_MAX) -> int:
    return lo + int(stable_uniform("k|" + doc_id, seed) * (hi - lo + 1))


def draw_decoding(doc_id: str, seed: int) -> str:
    return "default" if stable_uniform("dec|" + doc_id, seed) < 0.5 else "reppen"


# ------------------------------------------------------------------------------------------------ RAID data
def raid_humans(df: pd.DataFrame) -> pd.DataFrame:
    """Human documents of the 8 English domains, no attack, one row per source."""
    h = df[(df["model"] == "human") & (df["attack"] == "none") & (df["domain"].isin(ENGLISH_DOMAINS))]
    h = h.drop_duplicates("source_id" if h["source_id"].notna().all() else "id")
    h = h.assign(source=h["source_id"].where(h["source_id"].notna(), h["id"]).astype(str))
    if h["source"].duplicated().any():
        raise ValueError("duplicate human sources after de-duplication")
    return h[["source", "domain", "generation"]].rename(columns={"generation": "text"}).reset_index(drop=True)


def raid_machine_sample(df: pd.DataFrame, sources_by_domain: Dict[str, set], per_generator: int, seed: int) -> pd.DataFrame:
    """At most one generation per (generator, source), only sources in `sources_by_domain` (so every machine text has
    its human document), stratified evenly over domains, decoding/penalty variants drawn uniformly. Seeded."""
    m = df[(df["model"].isin(RAID_GENERATORS)) & (df["attack"] == "none") & (df["domain"].isin(ENGLISH_DOMAINS))].copy()
    m["source"] = m["source_id"].astype(str)
    m = m[[s in sources_by_domain.get(d, set()) for s, d in zip(m["source"], m["domain"])]]
    m["_u"] = [stable_uniform(f"pick|{g}|{i}", seed) for g, i in zip(m["model"], m["id"].astype(str))]
    m = m.sort_values("_u").drop_duplicates(["model", "source"])           # random variant per (generator, source)
    out = []
    per_dom = per_generator // len(ENGLISH_DOMAINS)
    for g in RAID_GENERATORS:
        for d in ENGLISH_DOMAINS:
            out.append(m[(m["model"] == g) & (m["domain"] == d)].head(per_dom))
    out = pd.concat(out)
    return out[["id", "source", "domain", "model", "decoding", "repetition_penalty", "generation"]].rename(
        columns={"model": "generator", "generation": "text"}).reset_index(drop=True)


# ------------------------------------------------------------------------------------ tokenizer helpers
def special_prefix(tok) -> list:
    """Special tokens the tokenizer puts before content by default (e.g. BOS for Llama/Mistral, none for Qwen)."""
    probe = tok("hello world")["input_ids"]
    plain = tok("hello world", add_special_tokens=False)["input_ids"]
    if probe[len(probe) - len(plain):] != plain:
        raise ValueError("unexpected special-token layout")
    return list(probe[:len(probe) - len(plain)])


def content_ids(tok, text: str) -> list:
    return tok(text, add_special_tokens=False)["input_ids"]


def cut_ok(tok, text: str, prefix_ids: Sequence[int]) -> bool:
    """True when re-tokenising `text` reproduces `prefix_ids` at its start (the human/machine boundary is exact)."""
    ids = content_ids(tok, text)
    return list(ids[:len(prefix_ids)]) == list(prefix_ids)


WORD_START = ("\u0120", "\u2581", "\u010a")        # byte-level BPE space, SentencePiece space, byte-level newline


def snap_k(tok, ids: Sequence[int], k: int, lo: int = K_MIN, hi: int = K_MAX) -> int:
    """Move the drawn boundary k to the nearest token that starts a new word (searching down first, then up), so the
    human part ends at a word boundary, as when a person stops writing and a model continues. Unchanged if none."""
    pieces = tok.convert_ids_to_tokens(list(ids[:hi + 1]))
    starts = lambda j: j < len(pieces) and (pieces[j].startswith(WORD_START) or pieces[j].startswith("\n"))
    for j in list(range(k, lo - 1, -1)) + list(range(k + 1, hi + 1)):
        if starts(j):
            return j
    return k


def degenerate(gen_ids: Sequence[int], min_distinct: float = 0.25) -> bool:
    """Pre-registered filter for broken continuations: fewer than 25% distinct tokens, or empty."""
    return len(gen_ids) == 0 or len(set(gen_ids)) / len(gen_ids) < min_distinct


def truncate_text(tok, text: str, n: int = TOTAL_TOKENS):
    """First n content tokens of `text`, decoded (Arm B truncation). Returns (text, number of tokens kept)."""
    ids = content_ids(tok, text)[:n]
    return tok.decode(ids, skip_special_tokens=True), len(ids)


def generate_mixed(model, tok, rows: List[dict], seed: int, batch_size: int = 48, device: str = "cuda") -> List[dict]:
    """Arm A construction for one generator. rows: dicts with source, domain, text, k, decoding (seeded beforehand);
    k is moved to the nearest word start (`snap_k`). The prompt is the tokenizer's special prefix + the first k human
    tokens; the model continues for exactly
    TOTAL_TOKENS - k tokens (EOS suppressed until then); sampling settings are explicit (SAMPLING), so a model's own
    generation_config never changes them. Returns one record per row with both texts and the ids for the checks."""
    import torch
    sp = special_prefix(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prepared = []
    for r in rows:
        ids = content_ids(tok, r["text"])
        if len(ids) < TOTAL_TOKENS:
            raise ValueError(f"{r['source']}: fewer than {TOTAL_TOKENS} tokens")
        k = snap_k(tok, ids, r["k"])
        prepared.append(dict(r, k_drawn=r["k"], k=k, human_ids=ids[:TOTAL_TOKENS], prefix_ids=ids[:k]))
    out = []
    for dec in sorted({r["decoding"] for r in prepared}):
        group = sorted([r for r in prepared if r["decoding"] == dec], key=lambda r: (r["k"], r["source"]))
        for b0 in range(0, len(group), batch_size):
            batch = group[b0:b0 + batch_size]
            inputs = [sp + r["prefix_ids"] for r in batch]
            L = max(len(x) for x in inputs)
            ids = torch.tensor([[pad] * (L - len(x)) + x for x in inputs], device=device)
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in inputs], device=device)
            n_new = TOTAL_TOKENS - min(r["k"] for r in batch)
            torch.manual_seed(int(stable_uniform(f"gen|{dec}|{batch[0]['source']}", seed) * 2 ** 31))
            with torch.no_grad():
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=n_new, min_new_tokens=n_new,
                                   pad_token_id=pad, **SAMPLING[dec])
            for r, row in zip(batch, g[:, L:].tolist()):
                gen = row[:TOTAL_TOKENS - r["k"]]
                out.append({"source": r["source"], "domain": r["domain"], "k": r["k"], "k_drawn": r["k_drawn"], "decoding": dec,
                            "human": tok.decode(r["human_ids"], skip_special_tokens=True),
                            "mixed": tok.decode(r["prefix_ids"] + gen, skip_special_tokens=True),
                            "prefix_ids": r["prefix_ids"], "gen_ids": gen})
    order = {r["source"]: i for i, r in enumerate(rows)}
    return sorted(out, key=lambda r: order[r["source"]])


def binoculars_score(text: str, tok, observer, performer, device: str = "cuda", max_tokens: int = 512) -> float:
    """Binoculars (Hans et al., 2024), as in the official code: log-perplexity of the text under the performer divided
    by the observer-performer cross-perplexity (mean over tokens of -sum_v p_obs(v) log p_perf(v)). Lower = machine."""
    import torch
    enc = tok([text], return_tensors="pt", truncation=True, max_length=max_tokens,
              return_token_type_ids=False).to(device)
    with torch.no_grad():
        lo = observer(**enc).logits[:, :-1].float()
        lp = performer(**enc).logits[:, :-1].float()
    labels = enc["input_ids"][:, 1:]
    logp = torch.log_softmax(lp, -1)
    ppl = -logp.gather(-1, labels[..., None]).squeeze(-1).mean()
    x_ppl = -(torch.softmax(lo, -1) * logp).sum(-1).mean()
    return float(ppl / x_ppl)


# --------------------------------------------------------------------------------------- token statistics
def wcusum_path(Y, w, min_seg: int = CUSUM_MIN_SEG):
    """Signed weighted CUSUM of Li, Zhu, Li & Shi (2026, eq. 2) over the whole text, one-sided (later part higher):
    W(t) = sqrt(S_w(1:t) S_w(t+1:T) / S_w(1:T)) * (Ybar^w_{t+1:T} - Ybar^w_{1:t}), t = tokens before the split.
    Returns (t, W(t)); empty arrays when no split leaves min_seg tokens on each side."""
    Y, w = np.asarray(Y, float), np.asarray(w, float)
    T = len(Y)
    if T < 2 * min_seg:
        return np.array([], int), np.array([], float)
    cw, cy = np.cumsum(w), np.cumsum(w * Y)
    t = np.arange(min_seg, T - min_seg + 1)
    Sl, Sr = cw[t - 1], cw[-1] - cw[t - 1]
    return t, np.sqrt(Sl * Sr / cw[-1]) * ((cy[-1] - cy[t - 1]) / Sr - cy[t - 1] / Sl)


def _wcusum_max(Y, w, min_seg=CUSUM_MIN_SEG) -> float:
    t, W = wcusum_path(Y, w, min_seg)
    if len(t) == 0:                                              # no admissible split: standardised weighted sum
        return float((w * Y).sum() / np.sqrt(w.sum()))
    return float(W.max())


CUSUM_MODES = ("wcp", "vcp")


def cusum_weights(Z, s2, mode: str, floor: float):
    """Token-level unit score and weights. 'wcp': Y_t = Z_t, w_t = 1 / max(s_t^2, floor) (inverse variance, as in
    their theory; the floor stops near-deterministic tokens from taking all the weight). 'vcp': Y_t = Z_t, w_t = 1
    (their vanilla algorithm; with token-level units it equals their generalized CUSUM, Proposition 6)."""
    Z, s2 = np.asarray(Z, float), np.asarray(s2, float)
    if mode == "wcp":
        return Z, 1.0 / np.maximum(s2, floor)
    if mode == "vcp":
        return Z, np.ones_like(Z)
    raise ValueError(mode)


def cusum_drift(Z, s2, min_seg: int = CUSUM_MIN_SEG) -> float:
    """Gaussian GLR for a change in the drift a of Z_t ~ N(a s_t^2, s_t^2): Y_t = Z_t / s_t^2, weight s_t^2."""
    Z, s2 = np.asarray(Z, float), np.asarray(s2, float)
    return _wcusum_max(Z / s2, s2, min_seg)


def _fit_cusum(Ht, Mt):
    """CUSUM-max test built from Li et al. (2026): V4-witness token scores (the same token statistics as V9); their
    weighted (WCP) or vanilla (VCP) CUSUM, chosen on the fitting data only to maximise TPR at 5% FPR; the document
    score is the largest one-sided CUSUM over all splits. Variance floor = 5% quantile of the fitting tokens' s_t^2."""
    Hp, Mp = E.to_passages(Ht), E.to_passages(Mt)
    b = C.orient(C.beta_between(Hp, Mp), Hp, Mp)
    incH = [E.increments(t, b) for t in Ht]
    incM = [E.increments(t, b) for t in Mt]
    floor = float(np.quantile(np.concatenate([s for _, s in incH + incM]), 0.05))
    best, best_tpr = None, -1.0
    for mode in CUSUM_MODES:
        h = np.array([_wcusum_max(*cusum_weights(z, s, mode, floor)) for z, s in incH])
        m = np.array([_wcusum_max(*cusum_weights(z, s, mode, floor)) for z, s in incM])
        tpr = C.tpr_at_fpr(h, m, 0.05)
        if tpr > best_tpr + 1e-12:
            best, best_tpr = mode, tpr
    diag = {"beta": (b / np.linalg.norm(b)).round(6).tolist(), "mode": best, "variance_floor": floor,
            "fit_tpr@5%": best_tpr}
    score = lambda toks: np.array([_wcusum_max(*cusum_weights(*E.increments(t, b), best, floor)) for t in toks])
    score.beta, score.mode, score.floor = b, best, floor
    return score, diag


def cusum_argmax(Z, s2, mode: str = "wcp", floor: float = 1e-6, min_seg: int = CUSUM_MIN_SEG) -> int:
    """Estimated boundary (tokens before the split) of the one-sided CUSUM; for the localisation check."""
    t, W = wcusum_path(*cusum_weights(Z, s2, mode, floor), min_seg)
    return int(t[int(np.argmax(W))]) if len(t) else 0


def clipped_stat(Z, s2, floor: float) -> float:
    """Lower-clipped standardised sum: sum_t max(Z_t, floor) / sqrt(sum_t s_t^2) (floor = -inf: no clipping)."""
    Z, s2 = np.asarray(Z, float), np.asarray(s2, float)
    return float(np.maximum(Z, floor).sum() / np.sqrt(s2.sum()))


# ------------------------------------------------------------------------------------------- new variants
def _fit_clipped(Ht, Mt):
    """Clipped AdaDetectGPT: official AdaDetectGPT witness; clipping floor chosen on the fitting data only, among
    no clipping and the CLIP_QUANTILES of the fitting humans' token scores, to maximise TPR at 5% FPR (fitting data);
    ties go to the weaker clipping."""
    Hp, Mp = E.to_passages(Ht), E.to_passages(Mt)
    b = C.orient(C.beta_ada_official(Hp, Mp), Hp, Mp)
    incH = [E.increments(t, b) for t in Ht]
    incM = [E.increments(t, b) for t in Mt]
    zH = np.concatenate([z for z, _ in incH])
    floors = [-np.inf] + [float(np.quantile(zH, q)) for q in sorted(CLIP_QUANTILES)]
    best, best_tpr = -np.inf, -1.0
    for f in floors:
        h = np.array([clipped_stat(z, s, f) for z, s in incH]); m = np.array([clipped_stat(z, s, f) for z, s in incM])
        tpr = C.tpr_at_fpr(h, m, 0.05)
        if tpr > best_tpr + 1e-12:
            best, best_tpr = f, tpr
    diag = {"beta": (b / np.linalg.norm(b)).round(6).tolist(), "floor": best, "fit_tpr@5%": best_tpr}
    return (lambda toks: np.array([clipped_stat(*E.increments(t, b), best) for t in toks])), diag


def _fit_binoculars(Ht, Mt):
    """Binoculars needs no fitting; lower Binoculars score = machine, so the detector score is its negative."""
    get = lambda toks: np.array([-t["ext"]["binoculars"] for t in toks], float)
    return get, {"sign": "fixed (lower Binoculars = machine)"}


NEW_VARIANTS: Dict[str, Callable] = {
    CUSUM: _fit_cusum,
    CUSUM_DRIFT: EV._token_score(cusum_drift, C.beta_between),
    MAXSUF: EV._token_score(E.max_suffix, C.beta_between),
    CLIP: _fit_clipped,
}


def variants(include_binoculars: bool, v13_variants: Dict[str, Callable]) -> Dict[str, Callable]:
    out = {V0: EV.VARIANTS[V0], V1: EV.VARIANTS[V1], V9: EV.VARIANTS[V9]}
    out.update(v13_variants)
    out.update(NEW_VARIANTS)
    if include_binoculars:
        out[BINO] = _fit_binoculars
    return out


# ---------------------------------------------------------------------------------------------- protocol
def cap_fit(S: Dict[str, List[EV.Item]], cap: int, seed: int) -> Dict[str, List[EV.Item]]:
    pids = sorted({it.pair_id for it in S["fit"]})
    if len(pids) > cap:
        keep = set(np.random.default_rng(seed).choice(pids, cap, replace=False))
        S = dict(S, fit=[it for it in S["fit"] if it.pair_id in keep])
    EV.check_disjoint(S)
    return S


def items_arm_a(cache: dict, domain: str, model: str) -> List[EV.Item]:
    """cache: {"human": [...], "machine": [...], "info": [{"source", "k", "decoding"}, ...]} in pair order."""
    if not (len(cache["human"]) == len(cache["machine"]) == len(cache["info"])):
        raise ValueError(f"{model}/{domain}: unpaired cache")
    out = []
    for h, m, inf in zip(cache["human"], cache["machine"], cache["info"]):
        pid = f"A:{domain}:{inf['source']}"
        h = dict(h, info=dict(inf, role="human")); m = dict(m, info=dict(inf, role="mixed"))
        out += [EV.Item(h, 0, pid, pid, domain, "human"), EV.Item(m, 1, pid, pid, domain, model)]
    return out


def run_arm_a_cell(items_by_domain: Dict[str, List[EV.Item]], D: str, cfg: EV.Config, vars_: Dict[str, Callable],
                   model: str, fit_cap: int = FIT_CAP, reps: Optional[Sequence[int]] = None):
    """One Arm A cell (model, domain D): fit on the other domains (capped), calibrate within D, test on the rest of D."""
    doms = [d for d in ENGLISH_DOMAINS if d in items_by_domain]
    train = [it for d in doms if d != D for it in items_by_domain[d]]
    rows, records = [], []
    for rep in (range(cfg.repetitions) if reps is None else reps):
        Sp = cap_fit(EV.make_splits(train, items_by_domain[D], cfg, rep), fit_cap, cfg.seed * 7919 + rep)
        rw, rc = EV.evaluate_split(Sp, vars_, cfg, {"model": model, "dataset": D, "rep": rep})
        rows += rw; records += rc
    return rows, records


def run_arm_a(items_by_domain: Dict[str, List[EV.Item]], cfg: EV.Config, vars_: Dict[str, Callable], model: str,
              fit_cap: int = FIT_CAP):
    rows, records = [], []
    for D in [d for d in ENGLISH_DOMAINS if d in items_by_domain]:
        rw, rc = run_arm_a_cell(items_by_domain, D, cfg, vars_, model, fit_cap)
        rows += rw; records += rc
    return pd.DataFrame(rows), records


def items_arm_b(human_toks: Dict[str, list], human_info: Dict[str, list], machine: Dict[str, Dict[str, tuple]]):
    """human_toks[domain] / human_info[domain]: Arm A Llama human token dicts and infos (source ids).
    machine[generator][domain] = (token dicts, infos). Pair id = source: a human document and the machine texts
    generated from its title share it, so they always fall in the same split."""
    H = {d: [EV.Item(dict(t, info=dict(i, role="human")), 0, f"B:{i['source']}", f"B:{i['source']}", d, "human")
             for t, i in zip(human_toks[d], human_info[d])] for d in human_toks}
    M = {g: {d: [EV.Item(dict(t, info=dict(i, role="machine")), 1, f"B:{i['source']}", f"B:{i['source']}", d, g)
                 for t, i in zip(*machine[g][d])] for d in machine[g]} for g in machine}
    return H, M


def arm_b_cells(H: Dict[str, List[EV.Item]], M: Dict[str, Dict[str, List[EV.Item]]], min_machine: int = 100):
    return [(G, D) for G in RAID_GENERATORS if G in M for D in ENGLISH_DOMAINS
            if D in H and D in M[G] and len(M[G][D]) >= min_machine]


def arm_b_split(H, M, G: str, D: str, cfg: EV.Config, rep: int, fit_cap: int = FIT_CAP):
    """Cell (G, D): fit on humans of the other domains and machine texts of the other generators in the other
    domains (capped); calibrate within D (half of D's pairs, humans only); test on the rest of D's humans and G's D."""
    doms = [d for d in ENGLISH_DOMAINS if d in H]
    train = [it for d in doms if d != D for it in H[d]] + \
            [it for g in M if g != G for d in M[g] if d != D for it in M[g][d]]
    return cap_fit(EV.make_splits(train, H[D] + M[G][D], cfg, rep), fit_cap, cfg.seed * 7919 + rep)


def run_arm_b_cell(H, M, G: str, D: str, cfg: EV.Config, vars_: Dict[str, Callable], fit_cap: int = FIT_CAP,
                   reps: Optional[Sequence[int]] = None):
    rows, records = [], []
    for rep in (range(cfg.repetitions) if reps is None else reps):
        rw, rc = EV.evaluate_split(arm_b_split(H, M, G, D, cfg, rep, fit_cap), vars_, cfg,
                                   {"model": G, "dataset": D, "rep": rep})
        rows += rw; records += rc
    return rows, records


def run_arm_b(H: Dict[str, List[EV.Item]], M: Dict[str, Dict[str, List[EV.Item]]], cfg: EV.Config,
              vars_: Dict[str, Callable], fit_cap: int = FIT_CAP, min_machine: int = 1):
    rows, records = [], []
    for G, D in arm_b_cells(H, M, min_machine):
        rw, rc = run_arm_b_cell(H, M, G, D, cfg, vars_, fit_cap)
        rows += rw; records += rc
    return pd.DataFrame(rows), records


# --------------------------------------------------------------------------------------- descriptive strata
def stratified_rates(splits: Dict[tuple, Dict[str, List[EV.Item]]], vars_: Dict[str, Callable],
                     strata: Callable[[dict], str], gamma: float = 0.01) -> pd.DataFrame:
    """Descriptive (D1-D4): for each cell's split (normally repetition 0), threshold every detector at `gamma` on the
    within-domain calibration humans, then report the detection rate per stratum of the test machine texts."""
    rows = []
    for cell, S in splits.items():
        fit = [it for it in S["fit"] if len(it.tok["lp"]) >= 2]
        Ht = [it.tok for it in fit if it.label == 0]; Mt = [it.tok for it in fit if it.label == 1]
        cw = [it.tok for it in S["cal_within"]]
        tm = [it for it in S["test"] if it.label == 1]
        th = [it.tok for it in S["test"] if it.label == 0]
        for name, fitter in vars_.items():
            try:
                scorer, _ = fitter(Ht, Mt)
                sc_m, sc_h, sc_c = scorer([it.tok for it in tm]), scorer(th), scorer(cw)
            except KeyError:                       # e.g. Binoculars not computed for this cell
                continue
            hit = C.conformal_pvalues(sc_c, sc_m) <= gamma
            fpr = float((C.conformal_pvalues(sc_c, sc_h) <= gamma).mean())
            keys = np.array([strata(it.tok["info"]) for it in tm])
            for k in sorted(set(keys)):
                rows.append({"cell": "/".join(map(str, cell)), "variant": name, "stratum": k,
                             "n": int((keys == k).sum()), f"TPR@{gamma:.0%}": float(hit[keys == k].mean()),
                             f"cell FPR@{gamma:.0%}": fpr})
    return pd.DataFrame(rows)


def human_fraction_bin(info: dict) -> str:
    r = info["k"] / TOTAL_TOKENS
    return "human 10-37%" if r < 0.37 else ("human 37-63%" if r < 0.63 else "human 63-90%")


def localisation(items: List[EV.Item], fit_items: List[EV.Item]) -> dict:
    """Descriptive check that the CUSUM baseline works as intended: boundary error (tokens) of its argmax against the
    observed boundary (shared prefix of the human and mixed texts of a pair). The CUSUM is fitted on `fit_items`."""
    score, _ = _fit_cusum([it.tok for it in fit_items if it.label == 0], [it.tok for it in fit_items if it.label == 1])
    by_pair: Dict[str, dict] = {}
    for it in items:
        by_pair.setdefault(it.pair_id, {})[it.label] = it.tok
    err = []
    for p in by_pair.values():
        if 0 in p and 1 in p:
            k = CF.shared_prefix_len(p[0], p[1])
            if k > 0:
                err.append(abs(cusum_argmax(*E.increments(p[1], score.beta), score.mode, score.floor) - k))
    err = np.array(err, float)
    return {"pairs": int(len(err)), "mode": score.mode,
            "median |error| (tokens)": float(np.median(err)) if len(err) else float("nan"),
            "share within 10 tokens": float((err <= 10).mean()) if len(err) else float("nan")}


# ------------------------------------------------------------------------------------------- the decision
def _gens(df: pd.DataFrame) -> int:
    return int(df["model"].nunique()) if len(df) else 0


def decision7(arm_a: pd.DataFrame, arm_b: pd.DataFrame) -> dict:
    """Pre-registered rule (module docstring). A comparison that cannot be computed fails (no vacuous pass)."""
    res = {"locked": LOCKED7}
    ok1 = True
    for ref in H1_REFS:
        if arm_a is None or not len(arm_a) or ref not in set(arm_a.variant):
            res[f"H1 V9 > {ref}"] = "comparison missing"; ok1 = False; continue
        p = CF.pooled_vs(arm_a, V9, ref, "within TPR@1%")
        passed = p["cells"] >= MIN_CELLS_A and p["lower (corrected t)"] > 0
        res[f"H1 V9 > {ref}"] = {**p, "pass": bool(passed)}
        ok1 &= passed
    res["H1 (mixed text: V9 beats AdaDetectGPT, Fast-DetectGPT and CUSUM-max at 1% FPR)"] = bool(ok1)
    ok2 = True
    for ref in H2_REFS:
        if arm_b is None or not len(arm_b) or ref not in set(arm_b.variant):
            res[f"H2 V9 not worse than {ref}"] = "comparison missing"; ok2 = False; continue
        p = CF.pooled_vs(arm_b, V9, ref, "within TPR@1%")
        g = _gens(arm_b[arm_b.variant == V9])
        passed = g >= MIN_GENERATORS_B and p["lower (corrected t)"] > H2_MARGIN
        res[f"H2 V9 not worse than {ref}"] = {**p, "generators": g, "pass": bool(passed)}
        ok2 &= passed
    res["H2 (fully machine, black-box RAID: V9 not worse than AdaDetectGPT or Fast-DetectGPT by 2 points)"] = bool(ok2)
    res["claim supported"] = ("main claim (H1 and H2)" if ok1 and ok2 else
                              "mixed text only (H1)" if ok1 else
                              "not supported as pre-registered (see the comparisons)")
    for arm, df in (("Arm A", arm_a), ("Arm B", arm_b)):
        if df is None or not len(df):
            continue
        present = set(df.variant)
        refs = [r for r in (V1, V0, CUSUM) + S1_REFS if r in present] + ([V9] if V13 in present else [])
        for ref in refs:
            meth = V13 if ref == V9 else V9
            for metric in ("within TPR@1%", "within TPR@5%", "AUROC"):
                p = CF.pooled_vs(df, meth, ref, metric)
                c = (df[df.variant == meth].set_index(["model", "dataset", "rep"])[metric] -
                     df[df.variant == ref].set_index(["model", "dataset", "rep"])[metric]).dropna() \
                    .groupby(level=["model", "dataset"]).mean()
                res[f"secondary | {arm} | {meth.split(' ')[0]} - {ref} | {metric}"] = {
                    **p, "cells won": int((c > 0).sum()), "lost": int((c < 0).sum()),
                    "worst cell": round(float(c.min()), 4) if len(c) else None,
                    "worst cell at": "/".join(c.idxmin()) if len(c) else None}
        if V13 in present:
            for metric in ("within TPR@1%",):
                res[f"secondary | {arm} | V13 - {V1} | {metric}"] = CF.pooled_vs(df, V13, V1, metric)
        fpr = df.groupby("variant")["within FPR@1%"].mean()
        res[f"S4 | {arm} | achieved FPR at the 1% target"] = {k: round(float(v), 4) for k, v in fpr.items()}
        res[f"S4 | {arm} | all methods <= {FPR_OK}"] = bool((fpr <= FPR_OK).all())
    return res
