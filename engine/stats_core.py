"""
Shared statistical primitives: assumption checks and effect sizes.

The engine's stance is that the assumption check IS part of the analysis.
Every comparison path calls these and reports the result in plain
language, then runs both the parametric and nonparametric test so the
reader can see what the recommendation rests on.

Effect sizes always come with a confidence interval. A point estimate
without an interval is half an answer; for the small samples this lab
runs, the interval is often the more honest number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

# Deterministic bootstrap so identical input gives byte-identical output.
_BOOT_SEED = 20240517
_BOOT_N = 5000


@dataclass
class AssumptionResult:
    normal: bool
    equal_variance: bool | None
    detail: str            # human-readable explanation
    recommend_nonparametric: bool


def check_assumptions(*groups, alpha: float = 0.05) -> AssumptionResult:
    """Shapiro-Wilk normality on each group and Levene equal-variance.

    Recommends the nonparametric path if any group fails normality or
    variances differ - matching the manual workflow the lab already
    follows (Shapiro -> Wilcoxon/Mann-Whitney).
    """
    groups = [np.asarray(g, float) for g in groups]
    groups = [g[~np.isnan(g)] for g in groups]

    normal_flags, notes = [], []
    for i, g in enumerate(groups, 1):
        if len(g) < 3:
            normal_flags.append(False)
            notes.append(f"group {i}: n={len(g)} too small to assess "
                          f"normality (treated as non-normal)")
            continue
        # Shapiro is unreliable / degenerate for tiny or constant samples.
        if np.allclose(g, g[0]):
            normal_flags.append(False)
            notes.append(f"group {i}: zero variance")
            continue
        w, p = stats.shapiro(g)
        ok = p > alpha
        normal_flags.append(ok)
        notes.append(f"group {i}: Shapiro W={w:.3f}, p={p:.3f} "
                     f"({'normal' if ok else 'non-normal'})")

    all_normal = all(normal_flags)

    equal_var = None
    if len(groups) >= 2 and all(len(g) >= 2 for g in groups):
        try:
            _, lp = stats.levene(*groups, center="median")
            equal_var = lp > alpha
            notes.append(
                f"Levene p={lp:.3f} "
                f"({'equal' if equal_var else 'unequal'} variances)"
            )
        except Exception:
            equal_var = None

    recommend_np = (not all_normal)
    return AssumptionResult(
        normal=all_normal,
        equal_variance=equal_var,
        detail="; ".join(notes),
        recommend_nonparametric=recommend_np,
    )


# ---- Effect sizes (each returns estimate + 95% CI) -------------------

def _boot_ci(stat_fn, *samples, n=_BOOT_N, alpha=0.05):
    rng = np.random.default_rng(_BOOT_SEED)
    boot = np.empty(n)
    sizes = [len(s) for s in samples]
    for i in range(n):
        resampled = [
            s[rng.integers(0, len(s), len(s))] for s in samples
        ]
        try:
            boot[i] = stat_fn(*resampled)
        except Exception:
            boot[i] = np.nan
    boot = boot[~np.isnan(boot)]
    if boot.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def hedges_g(x, y):
    """Bias-corrected standardized mean difference for independent
    samples (Hedges' g). Preferred over raw Cohen's d at the small
    samples this lab runs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float("nan"), (float("nan"), float("nan"))
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1))
                 / (nx + ny - 2))
    d = (x.mean() - y.mean()) / sp if sp > 0 else np.nan
    J = 1 - 3 / (4 * (nx + ny) - 9)
    g = J * d
    ci = _boot_ci(
        lambda a, b: (lambda s: ((a.mean() - b.mean()) / s) *
                      (1 - 3 / (4 * (len(a) + len(b)) - 9))
                      if s > 0 else np.nan)(
            np.sqrt(((len(a) - 1) * a.var(ddof=1) +
                     (len(b) - 1) * b.var(ddof=1)) /
                    (len(a) + len(b) - 2))),
        x, y,
    )
    return float(g), ci


def mean_diff_welch_ci(x, y, conf: float = 0.95):
    """Raw mean difference ``mean(x) - mean(y)`` with a Welch (unequal-
    variance, Satterthwaite-df) confidence interval. Returned alongside a
    standardized effect size when the config asks for the mean-difference
    CI; it never replaces the test's own p-value or g."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return float("nan"), float("nan"), float("nan")
    s1, s2 = x.std(ddof=1), y.std(ddof=1)
    diff = float(x.mean() - y.mean())
    se = np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    num = (s1 ** 2 / n1 + s2 ** 2 / n2) ** 2
    den = (s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1)
    dfw = num / den if den > 0 else float("nan")
    q = stats.t.ppf(1 - (1 - conf) / 2, dfw) if np.isfinite(dfw) else float("nan")
    if not np.isfinite(q) or se == 0:
        return diff, float("nan"), float("nan")
    return diff, float(diff - q * se), float(diff + q * se)


def cohens_d_av(x, y):
    """Cohen's d using the *average* of the two group SDs as the
    denominator (d_av), an alternative to the pooled-SD Hedges' g."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    s_av = (x.std(ddof=1) + y.std(ddof=1)) / 2
    return float((x.mean() - y.mean()) / s_av) if s_av > 0 else float("nan")


def cohen_dz(diff):
    """Standardized mean difference for paired data (d_z = mean/sd of
    the differences)."""
    diff = np.asarray(diff, float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 2 or diff.std(ddof=1) == 0:
        return float("nan"), (float("nan"), float("nan"))
    dz = diff.mean() / diff.std(ddof=1)
    ci = _boot_ci(
        lambda d: d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
        diff,
    )
    return float(dz), ci


def rank_biserial_paired(x, y):
    """Effect size for the Wilcoxon signed-rank test."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = ~np.isnan(x) & ~np.isnan(y)
    d = x[mask] - y[mask]
    d = d[d != 0]
    if d.size == 0:
        return float("nan")
    ranks = stats.rankdata(np.abs(d))
    rpos = ranks[d > 0].sum()
    rneg = ranks[d < 0].sum()
    total = rpos + rneg
    return float((rpos - rneg) / total) if total else float("nan")


def rank_biserial_indep(x, y):
    """Effect size for Mann-Whitney U (rank-biserial correlation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(1 - (2 * u) / (len(x) * len(y)))


def epsilon_squared(groups):
    """Effect size for Kruskal-Wallis (epsilon-squared)."""
    groups = [np.asarray(g, float) for g in groups]
    groups = [g[~np.isnan(g)] for g in groups]
    n = sum(len(g) for g in groups)
    if n < 2 or len(groups) < 2:
        return float("nan")
    h, _ = stats.kruskal(*groups)
    return float(h / ((n ** 2 - 1) / (n + 1)))
