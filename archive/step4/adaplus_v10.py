"""V10: change-point likelihood ratio on the martingale increments (development module; the four verified modules
are unchanged).

Model. For a witness beta, the increments are Z_t = beta'(phi(x_t) - E_q phi) with conditional variance
s_t^2 = beta' C_t beta under the scoring model q.
* Machine tokens (x_t ~ q, white-box): E[Z_t | past] = 0 exactly.
* Human tokens: an exponential tilt p_t(x) ∝ q_t(x) exp(-c beta'phi(x)) gives, to first order in c,
  E_p[Z_t | past] = -c s_t^2 (the drift is proportional to the conditional variance).
Under a Gaussian approximation, the log-likelihood ratio of "machine-written from token k onward" against "human
throughout" is
    Lambda_k = sum_{t>=k} [ (a_M - a_H) Z_t - (a_M^2 - a_H^2) s_t^2 / 2 ],   a_H = -c, a_M = 0 (white-box),
             = c S_k + c^2 V_k / 2,   S_k = sum_{t>=k} Z_t,  V_k = sum_{t>=k} s_t^2.
The detection score averages the likelihood ratios over the change-point location k (uniform prior on the same grid
as V9, k = 0 included):  score = log mean_k exp(Lambda_k).

Why this fixes V9. V9 averages exp(U_k) with U_k = S_k / sqrt(V_k): every suffix is standardised, so a long machine
stretch carries no more weight than a short one. Lambda_k keeps the evidence term c^2 V_k / 2, which grows with the
length of the machine stretch: for a fully machine-written passage the k = 0 term dominates and the score behaves like
the full-passage likelihood ratio; for a human prefix plus machine suffix the suffix term dominates.

c is the only fitted number: the human drift per unit conditional variance, a_H = sum_H S / sum_H V on the training
human passages (scale-free in beta). Classical background: the score is a Shiryaev-Roberts / Bayesian mixture
statistic over the change point (Shiryaev 1963; Roberts 1966; Pollak 1985), here evaluated once at the end of a
passage with closed-form suffix likelihood ratios.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

import adaplus_core as C
import adaplus_extract as E

MIN_LEN, STEP = 60, 5          # the same suffix grid as V9, so the only change is the likelihood-ratio form


def suffix_sums(Z, s2, min_len: int = MIN_LEN, step: int = STEP):
    cz, cs = np.cumsum(Z[::-1])[::-1], np.cumsum(s2[::-1])[::-1]
    ks = np.arange(0, max(len(Z) - min_len, 0) + 1, step)
    return cz[ks], cs[ks]


def suffix_llr(Z, s2, a_h: float, a_m: float = 0.0, min_len: int = MIN_LEN, step: int = STEP):
    S, V = suffix_sums(Z, s2, min_len, step)
    return (a_m - a_h) * S - (a_m ** 2 - a_h ** 2) * V / 2.0


PI_FULL = 0.5                  # prior mass on "fully machine-written" (k = 0); the rest is uniform over k > 0


def cplr(Z, s2, a_h: float, a_m: float = 0.0, min_len: int = MIN_LEN, step: int = STEP, pi_full=PI_FULL) -> float:
    """log sum_k pi_k exp(Lambda_k). pi_full=None gives the uniform prior over the whole grid (k = 0 included)."""
    lam = suffix_llr(Z, s2, a_h, a_m, min_len, step)
    if pi_full is None or len(lam) == 1:
        return float(logsumexp(lam) - np.log(len(lam)))
    logw = np.r_[np.log(pi_full), np.full(len(lam) - 1, np.log((1 - pi_full) / (len(lam) - 1)))]
    return float(logsumexp(lam + logw))


def full_llr(Z, s2, a_h: float, a_m: float = 0.0) -> float:
    S, V = float(np.sum(Z)), float(np.sum(s2))
    return (a_m - a_h) * S - (a_m ** 2 - a_h ** 2) * V / 2.0


# ------------------------------------------------------------------ hierarchical version (human drift varies by passage)
# Human passage i has its own tilt c_i ~ N(mu, tau2) (estimated from training humans). For a segment with sums (S, V),
#   f(S, V) = log E_c exp(-c S - c^2 V / 2) = -1/2 log(1 + tau2 V) + (mu/tau2 - S)^2 / (2 (V + 1/tau2)) - mu^2/(2 tau2),
# the log-likelihood of the segment under "human, unknown c" relative to drift 0. Then
#   human throughout:          f(S_0, V_0)
#   machine from token k:      f(S_0 - S_k, V_0 - V_k)       (the prefix shares the passage's own c; suffix drift 0)
#   Lambda_k = f(S_0 - S_k, V_0 - V_k) - f(S_0, V_0);  k = 0 gives the heterogeneity-aware full-passage test.
# tau2 -> 0 recovers the fixed-c model above.
def f_marg(S, V, mu: float, tau2: float):
    S, V = np.asarray(S, float), np.asarray(V, float)
    if tau2 <= 1e-12:
        return -mu * S - mu ** 2 * V / 2.0
    return (-0.5 * np.log1p(tau2 * V) + (mu / tau2 - S) ** 2 / (2.0 * (V + 1.0 / tau2)) - mu ** 2 / (2.0 * tau2))


def hcplr(Z, s2, mu: float, tau2: float, min_len: int = MIN_LEN, step: int = STEP, pi_full=None) -> float:
    S_k, V_k = suffix_sums(Z, s2, min_len, step)
    S0, V0 = S_k[0], V_k[0]
    lam = f_marg(S0 - S_k, V0 - V_k, mu, tau2) - f_marg(S0, V0, mu, tau2)
    if pi_full is None or len(lam) == 1:
        return float(logsumexp(lam) - np.log(len(lam)))
    logw = np.r_[np.log(pi_full), np.full(len(lam) - 1, np.log((1 - pi_full) / (len(lam) - 1)))]
    return float(logsumexp(lam + logw))


def tilt_population(SV):
    """Method of moments for c_i ~ N(mu, tau2) from per-passage (S_i, V_i) of training humans:
    c_hat_i = -S_i / V_i has mean mu and variance tau2 + 1/V_i (Var(S_i | c_i) = V_i)."""
    S, V = np.array([x[0] for x in SV]), np.array([x[1] for x in SV])
    c_hat = -S / V
    w = V / V.sum()
    mu = float(-S.sum() / V.sum())
    tau2 = float(max(np.sum(w * (c_hat - mu) ** 2) - np.sum(w / V), 0.0))
    return mu, tau2


# ------------------------------------------------------------------ empirical-Bayes version (no Gaussian assumption)
# G = population of human tilts, estimated by the nonparametric MLE on a grid (Kiefer & Wolfowitz 1956), solved by an
# interior-point method with an optimality certificate (Koenker & Mizera 2014; Lindsay 1983), from the training humans'
# (S_i, V_i) with per-passage likelihood exp(-c S_i - c^2 V_i / 2). The training humans are the fit split only.
#   f_G(S, V) = log sum_j g_j exp(-c_j S - c_j^2 V / 2)
GRID_SIZE = 300
LAST_NPMLE = {}


def npmle_tilts(SV, grid_size: int = GRID_SIZE, gap_tol: float = 1e-7):
    """NPMLE of the tilt population (Kiefer & Wolfowitz 1956) on an equally spaced grid covering every passage's
    estimate +/- 3 s.e. Solved as the concave programme  max (1/n) sum_i log (L g)_i  over the simplex by a
    log-barrier Newton method (interior point, as advocated by Koenker & Mizera 2014; EM is far too slow on this flat
    likelihood). Optimality certificate (Lindsay 1983): D_j = (1/n) sum_i L_ij / (L g)_i <= 1 for every grid point,
    with equality on the support; we require max_j D_j - 1 <= gap_tol."""
    S, V = np.array([x[0] for x in SV], float), np.array([x[1] for x in SV], float)
    n = len(S)
    c_hat = -S / V
    se = 1 / np.sqrt(V)
    grid = np.linspace(np.min(c_hat - 3 * se), np.max(c_hat + 3 * se), grid_size)
    logL = -np.outer(S, grid) - np.outer(V, grid ** 2) / 2.0          # n x J
    shift = logL.max(1, keepdims=True)
    L = np.exp(logL - shift)
    J = grid_size
    g = np.full(J, 1.0 / J)
    mu, newton_steps = 1.0, 0

    def obj(g, mu):
        return float(np.mean(np.log(L @ g)) + mu * np.sum(np.log(g)))

    while True:
        for _ in range(200):                                           # Newton on the barrier problem
            f = L @ g
            grad = L.T @ (1.0 / f) / n + mu / g
            H = -(L.T * (1.0 / f ** 2)) @ L / n - np.diag(mu / g ** 2)
            K = np.block([[H, np.ones((J, 1))], [np.ones((1, J)), np.zeros((1, 1))]])
            step = np.linalg.solve(K, np.r_[-grad, 0.0])[:J]
            dec = float(-step @ (H @ step))                            # Newton decrement^2
            if dec < 1e-14:
                break
            t = 1.0
            neg = step < 0
            if neg.any():
                t = min(1.0, 0.99 * float(np.min(-g[neg] / step[neg])))
            o = obj(g, mu)
            while obj(g + t * step, mu) < o + 0.25 * t * float(grad @ step) and t > 1e-12:
                t *= 0.5
            g = g + t * step
            g = g / g.sum()
            newton_steps += 1
        if mu < 1e-13:
            break
        mu *= 0.1
    D = L.T @ (1.0 / (L @ g)) / n
    gap = float(D.max() - 1.0)
    keep = g > 1e-9 * g.max()
    LAST_NPMLE.clear()
    LAST_NPMLE.update({"newton_steps": newton_steps, "optimality_gap": gap, "certified": gap <= gap_tol,
                       "mean_loglik": float(np.mean(np.log(L @ g)) + np.mean(shift)), "grid_size": J,
                       "grid_range": [float(grid[0]), float(grid[-1])]})
    return grid[keep], g[keep] / g[keep].sum()


def f_eb(S, V, grid, g):
    S, V = np.atleast_1d(np.asarray(S, float)), np.atleast_1d(np.asarray(V, float))
    return logsumexp(-np.outer(S, grid) - np.outer(V, grid ** 2) / 2.0 + np.log(g), axis=1)


def ebcplr(Z, s2, grid, g, min_len: int = MIN_LEN, step: int = STEP, pi_full=None) -> float:
    S_k, V_k = suffix_sums(Z, s2, min_len, step)
    S0, V0 = S_k[0], V_k[0]
    pre = f_eb(S0 - S_k, V0 - V_k, grid, g)
    pre[0] = 0.0                                                      # empty prefix
    lam = pre - f_eb(S0, V0, grid, g)[0]
    if pi_full is None or len(lam) == 1:
        return float(logsumexp(lam) - np.log(len(lam)))
    logw = np.r_[np.log(pi_full), np.full(len(lam) - 1, np.log((1 - pi_full) / (len(lam) - 1)))]
    return float(logsumexp(lam + logw))


def _drift(toks, b):
    S = V = 0.0
    for t in toks:
        Z, s2 = E.increments(t, b)
        S += Z.sum(); V += s2.sum()
    return S / V


_MEMO = {}


def _split_key(Ht, Mt):
    """Identifies the training passages exactly: the token dicts live for the whole run (they belong to the loaded
    caches), so the tuple of their ids is unique to this composition. (The ids of the per-split lists are not: Python
    may reuse them after a list is freed.)"""
    return (tuple(map(id, Ht)), tuple(map(id, Mt)))


def _fit_beta(Ht, Mt):
    """V4 witness, oriented; memoised for the current training set (all variants of a split share it)."""
    key = _split_key(Ht, Mt)
    if _MEMO.get("beta_key") == key:
        return _MEMO["beta"]
    b = _fit_beta_raw(Ht, Mt)
    _MEMO.update(beta_key=key, beta=b)
    return b


def _fit_population(Ht, Mt, b):
    key = _split_key(Ht, Mt)
    if _MEMO.get("pop_key") != key:
        grid, g = npmle_tilts(_sv(Ht, b))
        _MEMO.update(pop_key=key, pop=(grid, g, dict(LAST_NPMLE)))
    return _MEMO["pop"]


def _fit_beta_raw(Ht, Mt):
    Hp, Mp = E.to_passages(Ht), E.to_passages(Mt)
    b = C.orient(C.beta_between(Hp, Mp), Hp, Mp)
    if not np.all(np.isfinite(b)) or np.linalg.norm(b) < 1e-12:
        raise FloatingPointError("V10: invalid witness coefficients")
    return b


def _mle_machine_drift(Mt, b, a_h, grid=None):
    """Maximum-likelihood a_M with the change point marginalised (uniform prior), on training machine passages."""
    grid = np.linspace(a_h, -a_h, 81) if grid is None else grid
    inc = [E.increments(t, b) for t in Mt]
    ll = [np.mean([cplr(Z, s2, a_h, a) for Z, s2 in inc]) for a in grid]
    return float(grid[int(np.argmax(ll))])


def _sv(toks, b):
    return [(Z.sum(), s2.sum()) for Z, s2 in (E.increments(t, b) for t in toks)]


def make_variant(kind: str):
    """Pre-declared development variants (all use the V4 witness and the V9 suffix grid):
    'fixed'      V10   fixed human tilt, change-point LR, prior 1/2 on fully machine
    'fixed_full' V10a  fixed human tilt, full-passage LR only (ablation)
    'eb'         V12   empirical-Bayes human tilts (NPMLE), change-point LR, prior 1/2 on fully machine  [main]
    'eb_unif'    V12u  as V12 with the uniform prior over the grid (k = 0 included, as V9)
    'eb_full'    V12a  empirical-Bayes full-passage LR only (ablation)"""
    def fit(Ht, Mt):
        b = _fit_beta(Ht, Mt)
        diag = {"beta": (b / np.linalg.norm(b)).round(6).tolist()}
        if kind.startswith("fixed"):
            a_h = _drift(Ht, b)            # any sign: the likelihood ratio is invariant to the sign of beta
            if not abs(a_h) > 1e-12:
                raise FloatingPointError(f"human drift is zero ({a_h}): the fixed-tilt model is not identifiable")
            diag["a_h"] = a_h
            if kind == "fixed_full":
                return (lambda toks: np.array([full_llr(*E.increments(t, b), a_h) for t in toks])), diag
            return (lambda toks: np.array([cplr(*E.increments(t, b), a_h, pi_full=PI_FULL) for t in toks])), diag
        grid, g, em = _fit_population(Ht, Mt, b)
        diag.update({"npmle_atoms": int(len(grid)), "npmle_mean": float(grid @ g),
                     "npmle_sd": float(np.sqrt(g @ (grid - grid @ g) ** 2)), "npmle_min": float(grid.min()), **em})
        if kind == "eb_full":
            return (lambda toks: np.array([-f_eb(Z.sum(), s2.sum(), grid, g)[0]
                                           for Z, s2 in (E.increments(t, b) for t in toks)])), diag
        pf = PI_FULL if kind == "eb" else None
        return (lambda toks: np.array([ebcplr(*E.increments(t, b), grid, g, pi_full=pf) for t in toks])), diag
    return fit


DEV_VARIANTS = {
    "V10 fixed-tilt change-point LR": make_variant("fixed"),
    "V10a fixed-tilt full-passage LR (ablation)": make_variant("fixed_full"),
    "V12 empirical-Bayes change-point LR": make_variant("eb"),
    "V12u empirical-Bayes change-point LR, uniform prior": make_variant("eb_unif"),
    "V12a empirical-Bayes full-passage LR (ablation)": make_variant("eb_full"),
}
CANDIDATES = ["V9 change-point mixture, V4 witness", "V10 fixed-tilt change-point LR",
              "V12 empirical-Bayes change-point LR", "V12u empirical-Bayes change-point LR, uniform prior"]
