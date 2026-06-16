"""
Model-based paths: ANCOVA (group comparison adjusted for covariates) and
multiple regression (predict an outcome from several variables).

These are the two regression capabilities deliberately kept in scope
because the lab's data calls for them (age, grip strength, baseline
scores as covariates). SEM, logistic/Poisson/survival regression,
Bayesian and ML approaches are intentionally out of scope - see
docs/DECISIONS.md.

Both paths aggregate to one row per participant first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

from ..results import AnalysisResult
from ..columns import resolve

MIN_N = 10  # regression on fewer participants is not trustworthy here


def _one_row_per_subject(df, sk, cols):
    keep = [c for c in cols if c in df.columns]
    return (df.groupby(sk, observed=True)[keep]
              .mean(numeric_only=False).reset_index())


def _safe(name: str) -> str:
    """Make a column name formula-safe for patsy."""
    return "Q('" + str(name).replace("'", "") + "')"


def ancova(dataset, value: str, group: str,
           covariates: list[str]) -> AnalysisResult:
    """Compare groups on `value` after adjusting for `covariates`.

    Reports the adjusted group effect (Type II SS) and the
    covariate-adjusted (estimated marginal) means.
    """
    df = dataset.data
    sk = dataset.subject_key
    value = resolve(value, df.columns)
    group = resolve(group, df.columns)
    covariates = [resolve(c, df.columns) for c in covariates]
    need = [value, group] + covariates

    per = _one_row_per_subject(df, sk, need).dropna(subset=need)
    n = len(per)
    if n < MIN_N:
        raise ValueError(
            f"Only {n} complete participants; ANCOVA needs >= {MIN_N}."
        )
    for c in [value] + covariates:
        per[c] = pd.to_numeric(per[c], errors="coerce")
    per = per.dropna(subset=[value] + covariates)

    cov_terms = " + ".join(_safe(c) for c in covariates)
    formula = f"{_safe(value)} ~ C({_safe(group)}) + {cov_terms}"
    model = ols(formula, data=per).fit()
    aov = anova_lm(model, typ=2).reset_index().rename(
        columns={"index": "term"})

    grp_row = aov[aov["term"].str.contains(group, regex=False)]
    pval = float(grp_row["PR(>F)"].iloc[0]) if not grp_row.empty else None

    # Adjusted means: predict at covariate means for each group level.
    cov_means = {c: per[c].mean() for c in covariates}
    adj = []
    for lv in per[group].dropna().unique():
        scen = pd.DataFrame({group: [lv], **{c: [cov_means[c]]
                                              for c in covariates}})
        adj.append((str(lv), float(model.predict(scen).iloc[0])))
    adj_tbl = pd.DataFrame(adj, columns=[group, "adjusted_mean"])

    sig = ("a significant" if (pval is not None and pval < 0.05)
           else "no significant")
    plain = (f"After adjusting for {', '.join(covariates)}, there was "
             f"{sig} effect of {group} on {value} "
             f"(p = {pval:.4f}, n = {n}).")
    methods = (f"An ANCOVA tested {value} by {group} adjusting for "
               f"{', '.join(covariates)} (n = {n}, Type II SS). "
               f"Group p = {pval:.4f}.")
    return AnalysisResult(
        name=f"ANCOVA: {value} by {group} | {', '.join(covariates)}",
        test_used="ANCOVA (Type II)",
        reason=("Group comparison with covariate adjustment; covariates "
                "held at their sample means for the adjusted means."),
        table=aov, p_value=pval,
        effect=f"R-squared = {model.rsquared:.3f}",
        plain_summary=plain, methods_sentence=methods,
        notes=[f"Adjusted means:\n{adj_tbl.to_string(index=False)}",
               "Only the covariate-adjusted group-effect p-value enters "
               "the multiplicity family; the covariate term p-values are "
               "reported in the ANOVA table (Model details) but are not "
               "individually FDR-corrected."],
        family="ANCOVA",
        p_value_role="covariate-adjusted group effect (Type II SS)",
    )


def multiple_regression(dataset, outcome: str,
                         predictors: list[str]) -> AnalysisResult:
    """Predict `outcome` from several `predictors` simultaneously.

    Categorical predictors are auto-wrapped with C(). Reports
    coefficients, the overall model fit, and an assumption note on
    residuals.
    """
    df = dataset.data
    sk = dataset.subject_key
    outcome = resolve(outcome, df.columns)
    predictors = [resolve(c, df.columns) for c in predictors]
    need = [outcome] + predictors

    per = _one_row_per_subject(df, sk, need).dropna(subset=need)
    per[outcome] = pd.to_numeric(per[outcome], errors="coerce")
    per = per.dropna(subset=[outcome])
    n = len(per)
    if n < max(MIN_N, 5 * len(predictors)):
        raise ValueError(
            f"Only {n} participants for {len(predictors)} predictors; "
            f"need >= {max(MIN_N, 5 * len(predictors))} "
            f"(~5 per predictor)."
        )

    terms = []
    for p in predictors:
        s = pd.to_numeric(per[p], errors="coerce")
        if s.notna().mean() > 0.9 and s.nunique() > 6:
            per[p] = s
            terms.append(_safe(p))
        else:
            terms.append(f"C({_safe(p)})")
    formula = f"{_safe(outcome)} ~ " + " + ".join(terms)
    model = ols(formula, data=per).fit()

    coefs = pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "std_err": model.bse.values,
        "t": model.tvalues.values,
        "p": model.pvalues.values,
    })
    # Normality of residuals (Shapiro) as a reported assumption note.
    from scipy import stats as _st
    resid = model.resid.values
    try:
        _, sw_p = _st.shapiro(resid)
        res_note = (f"Residuals "
                    f"{'approximately normal' if sw_p > 0.05 else 'non-normal'}"
                    f" (Shapiro p={sw_p:.3f}).")
    except Exception:
        res_note = "Residual normality not assessable."

    pmodel = float(model.f_pvalue)
    plain = (f"The model explained {model.rsquared:.1%} of variance in "
             f"{outcome} (overall p = {pmodel:.4f}, n = {n}). {res_note}")
    methods = (f"A multiple linear regression predicted {outcome} from "
               f"{', '.join(predictors)} (n = {n}). "
               f"R-squared = {model.rsquared:.3f}, "
               f"adjusted R-squared = {model.rsquared_adj:.3f}, "
               f"F p = {pmodel:.4f}.")
    return AnalysisResult(
        name=f"Regression: {outcome} ~ {' + '.join(predictors)}",
        test_used="Multiple linear regression (OLS)",
        reason=("Outcome predicted from several variables simultaneously; "
                "continuous predictors entered linearly, categorical "
                "ones dummy-coded."),
        table=coefs, p_value=pmodel,
        effect=(f"R-squared = {model.rsquared:.3f}, adjusted "
                f"R-squared = {model.rsquared_adj:.3f}"),
        plain_summary=plain, methods_sentence=methods,
        notes=[res_note,
               "Only the overall model F-test p-value enters the "
               "multiplicity family; per-coefficient p-values are reported "
               "in the coefficients table (Model details) but are not "
               "individually FDR-corrected."],
        family="Regression",
        p_value_role="overall model F-test",
    )
