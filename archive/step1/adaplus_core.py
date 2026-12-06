"""Core library: AdaDetectGPT reproduction (as released and as written in the paper) and the proposed
tail-aware witness estimators, all operating on per-passage sufficient statistics.

Notation (one passage, tokens t = 1..L, scoring log-probs lp_t(v), reference probs q_t(v)):
    z_t   = max(lp_t(x_t), START)                     observed log-prob (clamped as in the official code)
    phi   = B-spline basis on [START, END] (official config: 7 quadratic bases, uniform knots) 
    m_t   = E_{v~q_t} phi(max(lp_t(v), START))         d-vector
    C_t   = Cov_{v~q_t} phi(.)                         d x d
For a witness w = phi' beta the AdaDetectGPT / Fast-DetectGPT-type statistic is
    T(beta) = beta' S / sqrt(beta' V beta),   S = sum_t (phi(z_t) - m_t),   V = sum_t C_t.
Under exact sampling from q (white-box machine text) T(beta) -> N(0,1) for every fixed beta (martingale CLT).

Per-passage sufficient statistics (computed once per text by `extract_*`; arrays over passages):
    L  (n,)         number of scored tokens
    R  (n,d)        sum_t phi(z_t)                    (raw, used by the released AdaDetectGPT training)
    Q  (n,d,d)      sum_t phi(z_t) phi(z_t)'
    S  (n,d)        sum_t (phi(z_t) - m_t)
    P  (n,d,d)      sum_t (phi(z_t) - m_t)(phi(z_t) - m_t)'
    V  (n,d,d)      sum_t C_t
    fd_num, fd_den  (n,)  Fast-DetectGPT analytic numerator sum_t(lp_t(x_t) - E_q lp_t) and sum_t Var_q lp_t
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata

START, END, N_BASES, ORDER = -32.0, 0.0, 7, 2          # official default config of AdaDetectGPT


# ------------------------------------------------------------------------------------------------ basis
def official_knots(start=START, end=END, n_bases=N_BASES, order=ORDER) -> np.ndarray:
    """Exactly `helper.get_knots` of the official repo (uniform, slightly widened range)."""
    rng = end - start
    start, end = start - rng * 0.001, end + rng * 0.001
    m = order - 1
    nk = n_bases - m
    dk = (end - start) / (nk - 1)
    return np.linspace(start - dk * (m + 1), end + dk * (m + 1), nk + 2 * m + 2).astype(np.float32).astype(np.float64)


def _cardinal_bspline(u: np.ndarray, k: int) -> np.ndarray:
    """Cardinal B-spline of degree k on [0, k+1] (uniform knots 0..k+1), via the explicit truncated-power formula."""
    out = np.zeros_like(u, dtype=np.float64)
    for j in range(k + 2):
        out += (-1) ** j * math.comb(k + 1, j) * np.clip(u - j, 0, None) ** k
    out /= math.factorial(k)
    out[(u < 0) | (u >= k + 1)] = 0.0
    return out


def basis(x: np.ndarray, knots: Optional[np.ndarray] = None, order: int = ORDER, n_bases: int = N_BASES) -> np.ndarray:
    """B-spline design matrix [len(x), n_bases] for uniform knots (equals scipy splev / the official torch code)."""
    t = official_knots() if knots is None else knots
    h = t[1] - t[0]
    x = np.asarray(x, dtype=np.float64)[..., None]
    u = (x - t[:n_bases]) / h
    return _cardinal_bspline(u, order)


# ---------------------------------------------------------------------------------- sufficient statistics
@dataclass
class Passages:
    L: np.ndarray
    R: np.ndarray
    Q: np.ndarray
    S: np.ndarray
    P: np.ndarray
    V: np.ndarray
    fd_num: np.ndarray
    fd_den: np.ndarray

    def __len__(self):
        return len(self.L)

    def subset(self, idx) -> "Passages":
        idx = np.asarray(idx)
        return Passages(*(getattr(self, f)[idx] for f in FIELDS))

    @staticmethod
    def concat(parts: Sequence["Passages"]) -> "Passages":
        return Passages(*(np.concatenate([getattr(p, f) for p in parts]) for f in FIELDS))

    def to_npz(self, path):
        np.savez_compressed(path, **{f: getattr(self, f) for f in FIELDS})

    @staticmethod
    def from_npz(path) -> "Passages":
        z = np.load(path)
        return Passages(*(z[f] for f in FIELDS))


FIELDS = ["L", "R", "Q", "S", "P", "V", "fd_num", "fd_den"]


def passage_stats_from_tokens(lp_obs: np.ndarray, lp_vocab: np.ndarray, q_vocab: np.ndarray) -> Tuple:
    """Sufficient statistics of ONE passage from token-level arrays (numpy; used by tests and the simulator).
    lp_obs [T], lp_vocab [T,V] scoring log-probs, q_vocab [T,V] reference probs."""
    zc = np.maximum(lp_obs, START)
    F = basis(zc)                                                   # [T,d]
    B = basis(np.maximum(lp_vocab, START))                          # [T,V,d]
    m = np.einsum("tv,tvd->td", q_vocab, B)
    E2 = np.einsum("tv,tvd,tve->tde", q_vocab, B, B)
    C = E2 - m[:, :, None] * m[:, None, :]
    D = F - m
    mu_lp = (q_vocab * lp_vocab).sum(-1)
    var_lp = (q_vocab * lp_vocab ** 2).sum(-1) - mu_lp ** 2
    return (len(lp_obs), F.sum(0), F.T @ F, D.sum(0), D.T @ D, C.sum(0), (lp_obs - mu_lp).sum(), var_lp.sum())


def stack(rows: Iterable[Tuple]) -> Passages:
    cols = list(zip(*rows))
    return Passages(*(np.asarray(c, dtype=np.float64) for c in cols))


# --------------------------------------------------------------------------------------------- statistics
def stat_T(P: Passages, beta: np.ndarray) -> np.ndarray:
    """T(beta) for every passage (beta without intercept; an intercept cancels in the statistic)."""
    num = P.S @ beta
    den = np.einsum("i,nij,j->n", beta, P.V, beta)
    return num / np.sqrt(np.maximum(den, 1e-12))


def stat_fast(P: Passages) -> np.ndarray:
    """Fast-DetectGPT analytic statistic (identity witness)."""
    return P.fd_num / np.sqrt(np.maximum(P.fd_den, 1e-12))


# ------------------------------------------------------------------------------ witness estimators
def _with_intercept(P: Passages):
    """Feature arrays with the constant column the official config adds (intercept = 1)."""
    n, d = P.R.shape
    R = np.concatenate([P.L[:, None], P.R], 1)
    Q = np.zeros((n, d + 1, d + 1)); Q[:, 0, 0] = P.L; Q[:, 0, 1:] = P.R; Q[:, 1:, 0] = P.R; Q[:, 1:, 1:] = P.Q
    return R, Q


def _within_cov(R, Q, L):
    """Per-passage unbiased covariance of token features divided by L (official code), summed over passages.
    Passages with fewer than 2 tokens have no within-passage covariance and are skipped (the official code would
    divide by zero)."""
    ok = L >= 2
    R, Q, L = R[ok], Q[ok], L[ok]
    W = (Q - R[:, :, None] * R[:, None, :] / L[:, None, None]) / (L[:, None, None] - 1)
    return (W / L[:, None, None]).sum(0)


def beta_ada_official(H: Passages, M: Passages, eps: float = 1e-12) -> np.ndarray:
    """AdaDetectGPT exactly as released (nuisance_func.BSplineTwoSample, constraint=False, intercept=1):
    raw features, within-passage covariance, beta = Sigma^{-1/2} delta / ||.||. Returns beta WITHOUT the intercept."""
    Rh, Qh = _with_intercept(H); Rm, Qm = _with_intercept(M)
    delta = (Rm / M.L[:, None]).sum(0) - (Rh / H.L[:, None]).sum(0)
    Sig = _within_cov(Rh, Qh, H.L) + _within_cov(Rm, Qm, M.L)
    w, U = np.linalg.eigh(Sig)
    b = U @ np.diag(np.clip(w, eps, None) ** -0.5) @ U.T @ delta
    b = b / np.linalg.norm(b)
    return b[1:]


def beta_ada_paper(H: Passages, M: Passages) -> np.ndarray:
    """Same objective, but its actual maximiser beta = Sigma^{-1} delta (paper eq. 15), intercept dropped."""
    delta = (M.R / M.L[:, None]).sum(0) - (H.R / H.L[:, None]).sum(0)
    Sig = _within_cov(H.R, H.Q, H.L) + _within_cov(M.R, M.Q, M.L)
    return np.linalg.lstsq(Sig, delta, rcond=None)[0]


def beta_centered(H: Passages, M: Passages) -> np.ndarray:
    """Training aligned with the test statistic: centered increments phi(z_t) - m_t, within-passage covariance."""
    delta = (M.S / M.L[:, None]).sum(0) - (H.S / H.L[:, None]).sum(0)
    Sig = _within_cov(H.S, H.P, H.L) + _within_cov(M.S, M.P, M.L)
    return np.linalg.lstsq(Sig, delta, rcond=None)[0]


def _lw_cov(X: np.ndarray) -> np.ndarray:
    from sklearn.covariance import LedoitWolf
    return LedoitWolf().fit(X).covariance_


def beta_between(H: Passages, M: Passages) -> np.ndarray:
    """Binormal AUC-optimal linear combination (Su & Liu 1993) of passage-level centered features
    x_i = S_i / sqrt(L_i), with BETWEEN-passage covariances (Ledoit-Wolf shrinkage)."""
    xh = H.S / np.sqrt(H.L)[:, None]; xm = M.S / np.sqrt(M.L)[:, None]
    Sig = _lw_cov(xh) + _lw_cov(xm)
    return np.linalg.solve(Sig, xm.mean(0) - xh.mean(0))


def _moments(T):
    return T.mean(), T.std(ddof=1)


def objective_binormal(beta, H: Passages, M: Optional[Passages], k: Optional[float]) -> float:
    """Binormal surrogate on the EXACT statistic T(beta) (higher is better).
    k = None : AUC version          (mu_m - mu_h) / sqrt(s_h^2 + s_m^2)        [AUC = Phi(.)]
    k >= 0   : TPR at FPR version   (mu_m - mu_h - k s_h) / s_m                [TPR = Phi(.) at FPR = 1 - Phi(k)]
    M = None : white-box one-sample version, machine side N(0,1) by the martingale CLT (mu_m = 0, s_m = 1)."""
    mh, sh = _moments(stat_T(H, beta))
    mm, sm = (0.0, 1.0) if M is None else _moments(stat_T(M, beta))
    if k is None:
        return (mm - mh) / math.sqrt(sh ** 2 + sm ** 2)
    return (mm - mh - k * sh) / sm


def beta_tail(H: Passages, M: Optional[Passages], gamma: Optional[float] = 0.05, kind: str = "binormal",
              inits: Optional[Sequence[np.ndarray]] = None, n_random: int = 8, seed: int = 0) -> np.ndarray:
    """Proposed estimator: maximise a low-FPR surrogate of the exact statistic over the witness coefficients.
    kind = "binormal": k = z_{1-gamma} (TPR at FPR gamma under a binormal model);
    kind = "cantelli": k = sqrt((1-gamma)/gamma) (distribution-free one-sided Chebyshev bound);
    gamma = None     : binormal AUC surrogate."""
    k = None if gamma is None else (norm.ppf(1 - gamma) if kind == "binormal" else math.sqrt((1 - gamma) / gamma))
    d = H.S.shape[1]
    rng = np.random.default_rng(seed)
    starts = list(inits or [])
    if M is not None:
        starts += [beta_between(H, M), beta_centered(H, M)]
    starts += [rng.normal(size=d) for _ in range(n_random)]
    def f(b):
        nb = np.linalg.norm(b)
        if not np.isfinite(nb) or nb < 1e-12:
            return np.inf
        v = objective_binormal(b / nb, H, M, k)
        return -v if np.isfinite(v) else np.inf
    best, best_val, n_ok, msgs = None, np.inf, 0, []
    for b0 in starts:
        if not np.all(np.isfinite(b0)) or np.linalg.norm(b0) < 1e-12:
            msgs.append("invalid start"); continue
        b0 = b0 / np.linalg.norm(b0)
        if (M is not None) and objective_binormal(b0, H, M, k) < objective_binormal(-b0, H, M, k):
            b0 = -b0
        r = minimize(f, b0, method="BFGS", options={"maxiter": 500, "gtol": 1e-7})
        ok = np.isfinite(r.fun) and np.all(np.isfinite(r.x)) and np.linalg.norm(r.x) > 1e-12
        # BFGS often stops with "precision loss" at a flat optimum; accept any finite improvement, record the status
        msgs.append(f"{'ok' if r.success else 'stopped'}: {r.message}" if ok else "non-finite")
        if ok:
            n_ok += 1
            if r.fun < best_val:
                best, best_val = r.x / np.linalg.norm(r.x), r.fun
    TAIL_DIAG.clear()
    TAIL_DIAG.update(starts=len(starts), finite_runs=n_ok, objective=-best_val if best is not None else None,
                     messages=msgs, fallback=best is None)
    if best is None:                                   # declared fallback: the binormal AUC-optimal closed form
        if M is None:
            raise FloatingPointError("beta_tail: no finite optimum and no machine data for the fallback")
        best = beta_between(H, M); best = best / np.linalg.norm(best)
    return best


TAIL_DIAG: dict = {}                                   # diagnostics of the last beta_tail call


def orient(beta: np.ndarray, H: Passages, M: Passages) -> np.ndarray:
    """Sign so that machine text scores higher on the TRAINING data (never uses test data)."""
    return beta if stat_T(M, beta).mean() >= stat_T(H, beta).mean() else -beta


# ----------------------------------------------------------------------------------------------- metrics
def auroc(h, m) -> float:
    """AUROC (machine higher), ties averaged. NOT flipped when < 0.5 (the official metrics.py flips)."""
    h, m = np.asarray(h, float), np.asarray(m, float)
    r = rankdata(np.r_[h, m])
    return float((r[len(h):].sum() - len(m) * (len(m) + 1) / 2) / (len(h) * len(m)))


def tpr_at_fpr(h, m, gamma) -> float:
    """TPR at the largest threshold whose empirical FPR on these humans is <= gamma (ROC operating point)."""
    h = np.sort(np.asarray(h, float)); m = np.asarray(m, float)
    k = int(np.floor(gamma * len(h)))                     # number of humans allowed above the threshold
    thr = h[len(h) - k - 1] if k < len(h) else -np.inf    # flag strictly above this human score
    return float((m > thr).mean())


def pauc(h, m, gamma_max=0.1) -> float:
    """McClish-standardized partial AUC over FPR in [0, gamma_max] (0.5 = chance, 1 = perfect)."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(h)), np.ones(len(m))]
    return float(roc_auc_score(y, np.r_[h, m], max_fpr=gamma_max))


def calibrated_rates(cal_h, h, m, gamma) -> Tuple[float, float]:
    """Split-conformal threshold from human scores `cal_h` that were NOT used to fit the detector: flag if p <= gamma.
    Returns (FPR on test humans, TPR on test machines). The finite-sample guarantee E[FPR] <= gamma holds only when
    cal_h and the test humans are exchangeable (same population); across domains it is not guaranteed."""
    ph, pm = conformal_pvalues(cal_h, h), conformal_pvalues(cal_h, m)
    return float((ph <= gamma).mean()), float((pm <= gamma).mean())


def conformal_pvalues(cal_h, s) -> np.ndarray:
    """p(s) = (1 + #{calibration scores >= s}) / (n + 1); ties count against flagging (conservative)."""
    cal = np.sort(np.asarray(cal_h, float))
    s = np.asarray(s, float)
    if len(cal) == 0:
        raise ValueError("empty calibration set")
    if not (np.all(np.isfinite(cal)) and np.all(np.isfinite(s))):
        raise FloatingPointError("non-finite scores in conformal calibration")
    n_ge = len(cal) - np.searchsorted(cal, s, side="left")
    return (1.0 + n_ge) / (len(cal) + 1.0)


def conformal_threshold(cal_h, gamma) -> float:
    """Smallest score t such that every s > t gets p(s) <= gamma (the decision rule written as a threshold)."""
    cal = np.sort(np.asarray(cal_h, float))
    k = int(np.floor(gamma * (len(cal) + 1))) - 1        # allowed number of calibration scores >= s
    return float(cal[len(cal) - 1 - k]) if k >= 0 else float("inf")


def clopper_pearson(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    from scipy.stats import beta as B
    a = 1 - level
    lo = 0.0 if k == 0 else float(B.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(B.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def pair_split(n: int, frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Random split of pair indices 0..n-1 (a human text and its machine continuation stay together)."""
    idx = np.random.default_rng(seed).permutation(n)
    k = int(round(frac * n))
    return np.sort(idx[:k]), np.sort(idx[k:])


def indomain_conformal(h, m, gamma, R: int = 20, seed: int = 0) -> Tuple[float, float]:
    """Exchangeable (in-domain) calibration: per repetition, half of the test-domain PAIRS calibrate the threshold on
    their human texts; FPR/TPR are measured on the other half. Mean over R splits. Requires paired h, m."""
    h, m = np.asarray(h, float), np.asarray(m, float)
    if len(h) != len(m):
        raise ValueError("in-domain conformal evaluation needs paired human/machine scores")
    out = np.array([calibrated_rates(h[a], h[b], m[b], gamma)
                    for a, b in (pair_split(len(h), 0.5, seed + r) for r in range(R))])
    return float(out[:, 0].mean()), float(out[:, 1].mean())


METRICS = {"AUROC": auroc, "oracle TPR@1%": lambda h, m: tpr_at_fpr(h, m, 0.01),
           "oracle TPR@5%": lambda h, m: tpr_at_fpr(h, m, 0.05), "pAUC@10%": lambda h, m: pauc(h, m, 0.10)}
# "oracle": the threshold is read off the TEST humans (a retrospective ROC point), unlike a calibrated threshold.


def paired_bootstrap(h_a, m_a, h_b, m_b, metric, B=2000, seed=0, paired_idx=True):
    """CI for metric(A) - metric(B). Human i and machine i share a prompt in these benchmarks, so pairs are
    resampled together (paired_idx=True requires equal lengths)."""
    rng = np.random.default_rng(seed)
    h_a, m_a, h_b, m_b = map(np.asarray, (h_a, m_a, h_b, m_b))
    n = len(h_a)
    point = metric(h_a, m_a) - metric(h_b, m_b)
    diffs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        j = i if paired_idx else rng.integers(0, len(m_a), len(m_a))
        diffs[b] = metric(h_a[i], m_a[j]) - metric(h_b[i], m_b[j])
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


# ---------------------------------------------------------------- quadratic (likelihood-ratio) detectors
def whiten(P: Passages, ridge: float = 1e-3) -> np.ndarray:
    """x_i = V_i^{-1/2} S_i. Under exact sampling from q the multivariate martingale CLT gives x_i -> N(0, I_d)
    (Cramer-Wold + the scalar MCLT for every direction). A relative ridge stabilises bases with ~no mass."""
    n, d = P.S.shape
    X = np.empty((n, d))
    for i in range(n):
        tr = np.trace(P.V[i])
        if not (np.all(np.isfinite(P.V[i])) and np.isfinite(tr) and tr > 0):
            raise np.linalg.LinAlgError(f"whiten: passage {i} has a non-finite or zero conditional covariance")
        Vi = P.V[i] + ridge * tr / d * np.eye(d)          # declared relative ridge, part of the method
        w, U = np.linalg.eigh(Vi)
        if w.min() <= 0:
            raise np.linalg.LinAlgError(f"whiten: passage {i} covariance not positive definite after ridge")
        X[i] = U @ ((U.T @ P.S[i]) / np.sqrt(w))
    if not np.all(np.isfinite(X)):
        raise FloatingPointError("whiten: non-finite whitened statistics")
    return X


def _gauss_logpdf(X, mu, Sig, rcond: float = 1e-10):
    d = X.shape[1]
    if not np.all(np.isfinite(Sig)):
        raise np.linalg.LinAlgError("non-finite covariance")
    w, U = np.linalg.eigh(Sig)
    if w.min() <= rcond * w.max():
        raise np.linalg.LinAlgError(f"near-singular covariance (condition number {w.max() / max(w.min(), 1e-300):.2e})")
    Z = (X - mu) @ U / np.sqrt(w)
    return -0.5 * (Z ** 2).sum(1) - 0.5 * np.log(w).sum() - 0.5 * d * np.log(2 * np.pi)


class QuadraticLR:
    """Gaussian likelihood ratio log N(x; machine) - log N(x; human) on whitened statistics x = V^{-1/2} S.
    machine=None: white-box null N(0, I) from the martingale CLT (no machine training text needed).
    Human (and machine, if given) Gaussians use Ledoit-Wolf covariances. Higher score = more machine-like."""

    def __init__(self, ridge: float = 1e-3):
        self.ridge = ridge

    def fit(self, H: Passages, M: Optional[Passages] = None) -> "QuadraticLR":
        Xh = whiten(H, self.ridge)
        self.mu_h, self.S_h = Xh.mean(0), _lw_cov(Xh)
        d = Xh.shape[1]
        if M is None:
            self.mu_m, self.S_m = np.zeros(d), np.eye(d)
        else:
            Xm = whiten(M, self.ridge)
            self.mu_m, self.S_m = Xm.mean(0), _lw_cov(Xm)
        self.diag = covariance_diagnostics(self.mu_h, self.S_h, self.mu_m, self.S_m)
        return self

    def score(self, P: Passages) -> np.ndarray:
        X = whiten(P, self.ridge)
        return _gauss_logpdf(X, self.mu_m, self.S_m) - _gauss_logpdf(X, self.mu_h, self.S_h)


def covariance_diagnostics(mu_h, S_h, mu_m, S_m) -> dict:
    """Where does a Gaussian likelihood-ratio detector get its information?
    Generalised eigenvalues of S_m relative to S_h (1 = equal variance in that direction), condition numbers, and the
    split of the symmetrised KL divergence between the two Gaussians into a mean part and a covariance part."""
    from scipy.linalg import eigh
    lam = eigh(S_m, S_h, eigvals_only=True)
    Sh_inv, Sm_inv = np.linalg.inv(S_h), np.linalg.inv(S_m)
    dmu = mu_m - mu_h
    mean_part = 0.5 * dmu @ (Sh_inv + Sm_inv) @ dmu
    cov_part = 0.5 * (np.trace(Sh_inv @ S_m) + np.trace(Sm_inv @ S_h)) - len(dmu)
    return {"gen_eigenvalues_m_vs_h": lam.round(4).tolist(), "cond_S_h": float(np.linalg.cond(S_h)),
            "cond_S_m": float(np.linalg.cond(S_m)), "symKL_mean_part": float(mean_part),
            "symKL_covariance_part": float(cov_part)}


class WhitenedClassifier:
    """Comparators for the quadratic LR on the SAME whitened features x = V^{-1/2} S (to test whether covariance
    information is what helps):
      "qda"       separate Ledoit-Wolf covariances (= QuadraticLR, two-sample)
      "qda_cov"   separate covariances, common mean (covariance information only)
      "gauss_lda" shared (pooled) Ledoit-Wolf covariance: the shared-covariance Gaussian likelihood ratio (linear)
      "sk_lda"    scikit-learn LinearDiscriminantAnalysis with automatic shrinkage (should agree with gauss_lda)
      "logistic"  L2-regularised logistic regression on standardised features (C = 1)"""

    def __init__(self, kind: str, ridge: float = 1e-3):
        assert kind in ("qda", "qda_cov", "gauss_lda", "sk_lda", "logistic"), kind
        self.kind, self.ridge = kind, ridge

    def fit(self, H: Passages, M: Passages) -> "WhitenedClassifier":
        Xh, Xm = whiten(H, self.ridge), whiten(M, self.ridge)
        k = self.kind
        if k in ("qda", "qda_cov"):
            self.mu_h, self.S_h, self.mu_m, self.S_m = Xh.mean(0), _lw_cov(Xh), Xm.mean(0), _lw_cov(Xm)
            if k == "qda_cov":
                mu = np.r_[Xh, Xm].mean(0); self.mu_h = self.mu_m = mu
            self.diag = covariance_diagnostics(self.mu_h, self.S_h, self.mu_m, self.S_m)
        elif k == "gauss_lda":
            self.mu_h, self.mu_m = Xh.mean(0), Xm.mean(0)
            S = _lw_cov(np.r_[Xh - self.mu_h, Xm - self.mu_m])
            self.S_h = self.S_m = S
            self.diag = {"cond_S": float(np.linalg.cond(S))}
        else:
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            X, y = np.r_[Xh, Xm], np.r_[np.zeros(len(Xh)), np.ones(len(Xm))]
            self.model = (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto") if k == "sk_lda"
                          else make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))).fit(X, y)
            self.diag = {}
        return self

    def score(self, P: Passages) -> np.ndarray:
        X = whiten(P, self.ridge)
        if self.kind in ("sk_lda", "logistic"):
            out = self.model.decision_function(X)
        else:
            out = _gauss_logpdf(X, self.mu_m, self.S_m) - _gauss_logpdf(X, self.mu_h, self.S_h)
        if not np.all(np.isfinite(out)):
            raise FloatingPointError(f"{self.kind}: non-finite scores")
        return out
