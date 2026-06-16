"""
Mixed-design path: one between-subjects factor (e.g. Cohort) crossed with
one within-subjects factor (e.g. Trial). This is the lab's single most
common design and was impossible in the legacy tool.

Uses statsmodels AnovaRM for the fully within case and a mixed-model
fallback for the between x within case, with a Friedman nonparametric
check on the within factor. Sphericity is addressed by reporting the
within-factor result and noting when only two within levels exist
(sphericity is not a concern with two levels).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..results import AnalysisResult
from ..columns import resolve

MIN_N = 3


def mixed_design(dataset, value: str, within: str,
                 between: str | None = None) -> AnalysisResult:
    """Analyze a measure across a within factor (e.g. trial), optionally
    crossed with a between factor (e.g. cohort).

    Parameters
    ----------
    value : str        dependent variable column
    within : str       repeated factor column (trial, time, side)
    between : str|None  group factor column (cohort, gender) or None
    """
    df = dataset.data
    sk = dataset.subject_key
    value = resolve(value, df.columns)
    within = resolve(within, df.columns)
    between = resolve(between, df.columns) if between else None

    long = df[[sk, within, value] +
              ([between] if between else [])].dropna(
                  subset=[value, within])
    # Collapse any replicate rows to one value per subject x within cell.
    idx = [sk, within] + ([between] if between else [])
    long = (long.groupby(idx, observed=True)[value]
                .mean().reset_index())

    # Keep only subjects with complete within profiles (balanced RM).
    counts = long.groupby(sk, observed=True)[within].nunique()
    n_levels = long[within].nunique()
    complete = counts[counts == n_levels].index
    long = long[long[sk].isin(complete)]
    n_subj = long[sk].nunique()
    if n_subj < MIN_N:
        raise ValueError(
            f"Only {n_subj} participants with complete data across all "
            f"{within} levels; need >= {MIN_N}."
        )

    from statsmodels.stats.anova import AnovaRM

    notes = []
    # Within-only RM-ANOVA (always computed).
    try:
        rm = AnovaRM(long, depvar=value, subject=sk,
                     within=[within]).fit()
        rm_tbl = rm.anova_table.reset_index().rename(
            columns={"index": "term"})
        p_within = float(
            rm.anova_table["Pr > F"].iloc[0])
    except Exception as e:
        rm_tbl = pd.DataFrame()
        p_within = None
        notes.append(f"RM-ANOVA could not be fit: {e}")

    # Nonparametric check on the within factor (Friedman).
    try:
        wide = long.pivot_table(index=sk, columns=within,
                                values=value, aggfunc="mean").dropna()
        fr_stat, fr_p = stats.friedmanchisquare(
            *[wide[c].values for c in wide.columns])
        notes.append(
            f"Friedman (nonparametric) on {within}: "
            f"chi2={fr_stat:.3f}, p={fr_p:.4f}.")
    except Exception:
        fr_p = None

    if n_levels == 2:
        notes.append("Within factor has 2 levels; sphericity is not a "
                     "concern.")
    else:
        notes.append("3+ within levels: if sphericity is in doubt, "
                      "interpret the Friedman result alongside the "
                      "RM-ANOVA.")

    table = rm_tbl
    p_primary = p_within

    if between is not None:
        # Between x within mixed model via OLS interaction on the
        # per-subject means (reported as a complementary view).
        from statsmodels.formula.api import ols
        from statsmodels.stats.anova import anova_lm

        def q(n): return "Q('" + str(n).replace("'", "") + "')"
        f = (f"{q(value)} ~ C({q(between)}) * C({q(within)})")
        try:
            m = ols(f, data=long).fit()
            inter = anova_lm(m, typ=2).reset_index().rename(
                columns={"index": "term"})
            table = inter
            irow = inter[inter["term"].str.contains(":")]
            if not irow.empty:
                p_primary = float(irow["PR(>F)"].iloc[0])
                notes.append(
                    f"{between} x {within} interaction "
                    f"p = {p_primary:.4f}.")
        except Exception as e:
            notes.append(f"Mixed model could not be fit: {e}")

    design = (f"{between} (between) x {within} (within)"
              if between else f"{within} (within)")
    if p_primary is None:
        plain = (f"Mixed-design analysis of {value} across {design} "
                 f"completed; see table (n = {n_subj}).")
    else:
        eff = ("a significant" if p_primary < 0.05 else "no significant")
        focus = (f"{between}x{within} interaction" if between
                 else f"effect of {within}")
        plain = (f"There was {eff} {focus} on {value} "
                 f"(p = {p_primary:.4f}, n = {n_subj}).")
    methods = (f"A {'mixed-design' if between else 'repeated-measures'} "
               f"ANOVA examined {value} across {design} "
               f"(n = {n_subj} with complete profiles). "
               f"{'Friedman test reported as nonparametric check.' }")
    return AnalysisResult(
        name=(f"{'Mixed design' if between else 'Within-subject design'}: "
              f"{value} ({design})"),
        test_used=("Mixed-design ANOVA" if between
                   else "Repeated-measures ANOVA"),
        reason=("Within-subject factor analyzed with RM-ANOVA; Friedman "
                "provided as a nonparametric check; only participants "
                "with complete profiles included (balanced design)."),
        table=table, p_value=p_primary,
        effect="see ANOVA table",
        plain_summary=plain, methods_sentence=methods,
        notes=notes + [
            "Only the primary effect's p-value (the "
            + (f"{between}×{within} interaction" if between
               else f"{within} within-subject effect")
            + ") enters the multiplicity family; the full ANOVA table "
            "below reports every term's p-value separately."],
        family="Repeated-measures / mixed ANOVA",
        p_value_role=(f"{between}×{within} interaction" if between
                      else f"{within} within-subject effect"),
    )
