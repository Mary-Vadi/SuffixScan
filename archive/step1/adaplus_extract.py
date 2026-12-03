"""GPU extraction of token-level sufficient statistics (one forward pass per model per text).

For every text we keep, per scored token t (arrays of length T):
    lp   log p_score(x_t)                     raw observed scoring log-prob
    F    phi(max(lp, START))                  [T, d] basis of the observed log-prob
    m    E_{v~q_ref} phi(max(lp(v), START))   [T, d]
    C    Cov_{v~q_ref} phi(.)                  [T, d, d]
    mu   E_{v~q_ref} lp(v),  var  Var_{v~q_ref} lp(v)       (Fast-DetectGPT analytic)
Every detector studied (Fast-DetectGPT, AdaDetectGPT as released/as written, all proposed variants, scan
statistics with any witness) is a function of these arrays, so the language models run only once.
"""
from __future__ import annotations

import math

import numpy as np
import torch

import adaplus_core as C

_KNOTS = torch.tensor(C.official_knots(), dtype=torch.float64)


def basis_torch(x: torch.Tensor, order: int = C.ORDER, n_bases: int = C.N_BASES) -> torch.Tensor:
    """Vectorised uniform-knot B-spline basis (same values as the official code), x of any shape -> [..., d]."""
    t = _KNOTS.to(x.device, torch.float32)
    h = t[1] - t[0]
    u = (x.unsqueeze(-1) - t[:n_bases]) / h
    out = torch.zeros_like(u)
    for j in range(order + 2):
        out = out + (-1) ** j * math.comb(order + 1, j) * torch.clamp(u - j, min=0) ** order
    out = out / math.factorial(order)
    return torch.where((u >= 0) & (u < order + 1), out, torch.zeros_like(out))


@torch.no_grad()
def token_stats(logits_ref: torch.Tensor, logits_score: torch.Tensor, labels: torch.Tensor, chunk: int = 64) -> dict:
    """logits_* [T, V] for the positions that predict labels [T]. Vocabularies are cut to the common size,
    as in the official code. Returns numpy float32 arrays."""
    Vc = min(logits_ref.shape[-1], logits_score.shape[-1])
    lr, ls = logits_ref[:, :Vc].float(), logits_score[:, :Vc].float()
    lp_all = torch.log_softmax(ls, -1)
    q_all = torch.softmax(lr, -1)
    lp = lp_all.gather(-1, labels[:, None]).squeeze(-1)
    mu = (q_all * lp_all).sum(-1)
    var = (q_all * lp_all * lp_all).sum(-1) - mu ** 2
    F = basis_torch(lp.clamp_min(C.START))
    ms, Cs = [], []
    for a in range(0, lp_all.shape[0], chunk):
        B = basis_torch(lp_all[a:a + chunk].clamp_min(C.START))          # [c, V, d]
        q = q_all[a:a + chunk]
        m = torch.einsum("cv,cvd->cd", q, B)
        E2 = torch.einsum("cv,cvd,cve->cde", q, B, B)
        ms.append(m); Cs.append(E2 - m[:, :, None] * m[:, None, :])
    out = dict(lp=lp, F=F, m=torch.cat(ms), C=torch.cat(Cs), mu=mu, var=var)
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in out.items()}


def passage_row(tok: dict) -> tuple:
    """Per-passage sufficient statistics (see adaplus_core.Passages) from token-level arrays."""
    F, m, Cc = (tok[k].astype(np.float64) for k in ("F", "m", "C"))
    D = F - m
    lp, mu, var = (tok[k].astype(np.float64) for k in ("lp", "mu", "var"))
    return (len(lp), F.sum(0), F.T @ F, D.sum(0), D.T @ D, Cc.sum(0), (lp - mu).sum(), var.sum())


def to_passages(tokens: list) -> C.Passages:
    return C.stack([passage_row(t) for t in tokens])


@torch.no_grad()
def score_text(text: str, tok_score, model_score, tok_ref=None, model_ref=None, device="cuda") -> dict:
    """Tokenise and run the models exactly as the official scripts do (labels = input_ids[:, 1:])."""
    enc = tok_score(text, return_tensors="pt", padding=True, return_token_type_ids=False).to(device)
    labels = enc.input_ids[:, 1:]
    ls = model_score(**enc).logits[:, :-1]
    if model_ref is None:
        lr = ls
    else:
        enc_r = tok_ref(text, return_tensors="pt", padding=True, return_token_type_ids=False).to(device)
        assert torch.all(enc_r.input_ids[:, 1:] == labels), "Tokenizer is mismatch."
        lr = model_ref(**enc_r).logits[:, :-1]
    return token_stats(lr[0], ls[0], labels[0])


# --------------------------------------------------------------------------- statistics needing token arrays
def increments(tok: dict, beta=None):
    """Martingale increments Z_t and conditional variances s_t^2 for witness beta (None = identity)."""
    if beta is None:
        return tok["lp"].astype(np.float64) - tok["mu"], tok["var"].astype(np.float64)
    b = np.asarray(beta, np.float64)
    Z = (tok["F"].astype(np.float64) - tok["m"]) @ b
    s2 = np.einsum("i,tij,j->t", b, tok["C"].astype(np.float64), b)
    return Z, np.maximum(s2, 1e-12)


def _suffix_U(Z, s2, min_len, step):
    cz, cs = np.cumsum(Z[::-1])[::-1], np.cumsum(s2[::-1])[::-1]
    ks = np.arange(0, max(len(Z) - min_len, 0) + 1, step)
    return cz[ks] / np.sqrt(cs[ks])


def max_suffix(Z, s2, min_len: int = 60, step: int = 5) -> float:
    """Competitor: the largest standardised suffix sum (machine text assumed to run to the end)."""
    return float(_suffix_U(Z, s2, min_len, step).max())


def fixed_window_max(Z, s2, width: int = 60, step: int = 5) -> float:
    """Competitor: the largest standardised sum over windows of `width` tokens anywhere in the passage
    (covers machine spans in the middle and alternating spans). Full sum when the passage is shorter."""
    if len(Z) <= width:
        return float(Z.sum() / np.sqrt(s2.sum()))
    cz, cs = np.r_[0, np.cumsum(Z)], np.r_[0, np.cumsum(s2)]
    a = np.arange(0, len(Z) - width + 1, step)
    return float(((cz[a + width] - cz[a]) / np.sqrt(cs[a + width] - cs[a])).max())


def changepoint_mixture(Z, s2, min_len: int = 60, step: int = 5) -> float:
    """Detection score for mixed authorship: log of the average over suffix starts k (uniform weights) of exp(U_k),
    U_k = sum_{t>=k} Z_t / sqrt(sum_{t>=k} s_t^2). It is a heuristic score, not a likelihood ratio, and carries no
    false-positive guarantee by itself (calibrate it like any score). Equals the full-sum statistic when T < min_len."""
    U = _suffix_U(Z, s2, min_len, step)
    return float(np.log(np.mean(np.exp(U - U.max()))) + U.max())
