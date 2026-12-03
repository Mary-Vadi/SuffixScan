"""V13 — change-point likelihood-ratio detector with estimated drifts (LOCKED 29 Nov 2026, before any confirmatory data).

For the V4 witness beta (AdaDetectGPT's B-spline witness with between-passage covariance, as in V9), each token gives an
increment Z_t = beta'(phi(x_t) - E_q phi) and a conditional variance s_t^2 = beta' C_t beta under the scoring model.

Token model within a class c (human H, machine M):  Z_t ~ N(a_c s_t^2, s_t^2)  ("drift proportional to variance").
* a_H: human drift per unit variance, from the training human passages: sum Z / sum s^2.
* a_M: machine drift per unit variance, by maximum likelihood on the training machine passages with the change point
  marginalised (training machine passages may themselves start with human text; no pairing or prompt removal needed).
  This replaces the white-box assumption a_M = 0, which fails on the standard benchmarks: they sample with the Hugging
  Face default top-k = 50, so machine text drifts towards high-probability tokens.
Suffix log-likelihood ratio, "machine from token k onward" vs "human throughout" (S_k = sum_{t>=k} Z_t, V_k = sum s_t^2):
    Lambda_k = (a_M - a_H) S_k - (a_M^2 - a_H^2) V_k / 2.
Score = log [ 1/2 exp(Lambda_0) + 1/2 mean_{k>0} exp(Lambda_k) ]: prior 1/2 on "fully machine-written" (k = 0), the rest
uniform over V9's change-point grid (suffixes of at least 60 tokens, step 5). Equal prior mass on the sharp and the
composite alternative is Jeffreys' convention; it is not tuned. Calibration (FPR control) is by split-conformal p-values
in the evaluation protocol, as for every detector.

Invariances (unit-tested): scale and sign of beta. Reduces to V10 (fixed tilt) when a_M = 0.
Development history (all on the pilot models GPT-2-XL and GPT-Neo-2.7B only; see V13_NOTE.md): V10/V12 (a_M = 0) failed;
token-bin LR, constant-drift and intercept-drift models were worse; an empirical-Bayes prior over the change location was
best when training and test texts were structured alike but failed under structure mismatch, so it was rejected.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

import adaplus_core as C
import adaplus_extract as E

LOCKED = {"name": "V13 change-point LR, estimated drifts", "witness": "beta_between (V4)", "min_len": 60, "step": 5,
          "pi_full": 0.5, "token_model": "Z ~ N(a s^2, s^2)", "a_H": "pooled training humans",
          "a_M": "MLE, change point marginalised", "grid_points": 61}
MIN_LEN, STEP, PI_FULL = 60, 5, 0.5


def suffix_SV(Z, s2, min_len: int = MIN_LEN, step: int = STEP):
    cz, cs = np.cumsum(Z[::-1])[::-1], np.cumsum(s2[::-1])[::-1]
    ks = np.arange(0, max(len(Z) - min_len, 0) + 1, step)
    return cz[ks], cs[ks]


def mixture(lam, pi_full=PI_FULL) -> float:
    if len(lam) == 1:
        return float(lam[0])
    logw = np.r_[np.log(pi_full), np.full(len(lam) - 1, np.log((1 - pi_full) / (len(lam) - 1)))]
    return float(logsumexp(lam + logw))


def score_SV(S_k, V_k, a_h: float, a_m: float, pi_full=PI_FULL) -> float:
    return mixture((a_m - a_h) * S_k - (a_m ** 2 - a_h ** 2) * V_k / 2.0, pi_full)


def mle_machine_drift(SVs, a_h: float, pi_full=PI_FULL, grid_points: int = 61) -> float:
    """argmax over a_M of sum_i log sum_k pi_k exp(Lambda_k): the training machine passages' log-likelihood under
    'human up to k, machine after' relative to 'human throughout' (which does not depend on a_M). Grid search over a wide
    bracket, then bounded scalar refinement."""
    S_tot = sum(S[0] for S, _ in SVs); V_tot = sum(V[0] for _, V in SVs)
    naive = S_tot / V_tot
    width = 3 * abs(naive - a_h) + 1e-6
    grid = np.linspace(min(a_h, naive) - width, max(a_h, naive) + width, grid_points)
    nll = lambda a: -sum(score_SV(S, V, a_h, a, pi_full) for S, V in SVs)
    vals = [nll(a) for a in grid]
    j = int(np.argmin(vals))
    if j in (0, grid_points - 1):
        raise FloatingPointError(f"V13: machine-drift MLE on the edge of its bracket ({grid[j]})")
    res = minimize_scalar(nll, bounds=(grid[j - 1], grid[j + 1]), method="bounded", options={"xatol": 1e-10})
    return float(res.x)


def fit_v13(Ht, Mt, pi_full=PI_FULL):
    """Fit on training token dicts (human list, machine list). Returns (score function, diagnostics)."""
    Hp, Mp = E.to_passages(Ht), E.to_passages(Mt)
    b = C.orient(C.beta_between(Hp, Mp), Hp, Mp)
    if not np.all(np.isfinite(b)) or np.linalg.norm(b) < 1e-12:
        raise FloatingPointError("V13: invalid witness coefficients")
    incH = [E.increments(t, b) for t in Ht]
    a_h = sum(Z.sum() for Z, _ in incH) / sum(s.sum() for _, s in incH)
    SVm = [suffix_SV(*E.increments(t, b)) for t in Mt]
    a_m = mle_machine_drift(SVm, a_h, pi_full)
    if not abs(a_m - a_h) > 1e-12:
        raise FloatingPointError("V13: machine and human drifts coincide; the likelihood ratio is degenerate")
    diag = {"beta": (b / np.linalg.norm(b)).round(6).tolist(), "a_h": a_h, "a_m": a_m,
            "a_m_naive": sum(S[0] for S, _ in SVm) / sum(V[0] for _, V in SVm)}
    return (lambda toks: np.array([score_SV(*suffix_SV(*E.increments(t, b)), a_h, a_m, pi_full) for t in toks])), diag


VARIANT_NAME = "V13 change-point LR, estimated drifts"
VARIANTS = {VARIANT_NAME: fit_v13}
