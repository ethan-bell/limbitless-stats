"""
Relationship path: correlation between two measures (e.g. age vs
performance, grip vs score). Aggregated to one row per participant,
reports Pearson with a Fisher-z CI when both variables are normal, and
Spearman otherwise, always showing both.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..results import AnalysisResult
from ..columns import resolve
from ..stats_core import check_assumptions

MIN_N = 4


def _pearson_ci(r, n, alpha=0.05):
    if n < 4 or abs(r) >= 1:
        return (float("nan"), float("nan"))
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    crit = stats.norm.ppf(1 - alpha / 2)
    return (float(np.tanh(z - crit * se)),
            float(np.tanh(z + crit * se)))


def correlation(dataset, x: str, y: str) -> AnalysisResult:
    df = dataset.data
    sk = dataset.subject_key
    x = resolve(x, df.columns)
    y = resolve(y, df.columns)

    per = (df.groupby(sk, observed=True)[[x, y]]
             .mean().reset_index().dropna(subset=[x, y]))
    xv = pd.to_numeric(per[x], errors="coerce")
    yv = pd.to_numeric(per[y], errors="coerce")
    valid = pd.DataFrame({"x": xv, "y": yv}).dropna()
    n = len(valid)
    if n < MIN_N:
        raise ValueError(f"Only {n} usable participant pairs; "
                         f"need >= {MIN_N}.")

    a = check_assumptions(valid["x"].values, valid["y"].values)
    r_p, p_p = stats.pearsonr(valid["x"], valid["y"])
    r_s, p_s = stats.spearmanr(valid["x"], valid["y"])
    ci = _pearson_ci(r_p, n)

    if a.recommend_nonparametric:
        test, r, pval = "Spearman correlation", float(r_s), float(p_s)
        reason = (f"At least one variable non-normal ({a.detail}); "
                  f"the rank correlation is reported.")
        eff = f"rho = {r_s:.3f}"
    else:
        test, r, pval = "Pearson correlation", float(r_p), float(p_p)
        reason = (f"Both variables approximately normal ({a.detail}).")
        eff = (f"r = {r_p:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")

    strength = ("no" if pval >= 0.05 else
                "a positive" if r > 0 else "a negative")
    plain = (f"There was {strength} significant association between "
             f"{x} and {y} ({test}, p = {pval:.4f}; {eff}, n = {n}).")
    methods = (f"A {test} assessed the relationship between {x} and "
               f"{y} (n = {n}). {eff}, p = {pval:.4f}.")
    table = pd.DataFrame({
        "statistic": ["n", "Pearson r", "Pearson p",
                      "Spearman rho", "Spearman p"],
        "value": [n, r_p, p_p, r_s, p_s],
    })
    return AnalysisResult(
        name=f"Correlation: {x} vs {y}",
        test_used=test, reason=reason, table=table, p_value=pval,
        effect=eff, plain_summary=plain, methods_sentence=methods,
        notes=[f"Pearson p={p_p:.4f}; Spearman p={p_s:.4f} "
               f"(both shown for transparency)."],
        family="Correlations",
        p_value_role="association between two measures",
    )
