"""
Between-subjects and within-subjects comparison paths.

Both paths enforce the pseudoreplication guard: data is aggregated to one
value per participant before any test, so n is always the number of
participants, never participant-times-trials.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..results import AnalysisResult
from ..columns import resolve
from ..stats_core import (
    check_assumptions, hedges_g, cohen_dz,
    rank_biserial_indep, rank_biserial_paired, epsilon_squared,
    mean_diff_welch_ci, cohens_d_av,
)

MIN_N = 3


def _per_subject(df, subject_key, value, by=None):
    """Collapse to one mean value per participant (per group level if
    `by` is given). This is the structural fix for pseudoreplication."""
    cols = [subject_key] + ([by] if by else [])
    g = (df.dropna(subset=[value])
           .groupby(cols, observed=True)[value]
           .mean()
           .reset_index())
    return g


def between_subjects(dataset, value: str, group: str,
                      level_labels: dict | None = None) -> AnalysisResult:
    """Compare a measure across independent groups (e.g. Cohort, gender).

    2 groups  -> Welch t-test  / Mann-Whitney
    3+ groups -> one-way ANOVA / Kruskal-Wallis
    Always aggregated to one observation per participant first.

    ``level_labels`` optionally maps raw level codes to human-readable
    names (e.g. ``{1: "Men", 2: "Women"}`` or ``{1: "Solo", 2: "2-player"}``).
    Used in the plain-language summary so a reader sees "higher in Men
    than Women" rather than the meaningless "higher in 1 than 2".
    """
    df = dataset.data
    value = resolve(value, df.columns)
    group = resolve(group, df.columns)

    # Anti-pseudoreplication guard: a column produced by a wide->long
    # reshape has one row per participant per repeated-factor-level
    # combination. Comparing it between independent groups would silently
    # average over those factors (collapsing the repeated structure), so
    # it is refused here and the user is steered to the within/mixed
    # paths.
    rm = getattr(dataset, "repeated_measures", None)
    if rm and value in (rm.get("measures") or []):
        factors = rm.get("factors") or (
            [rm["condition"]] if rm.get("condition") else [])
        flist = ", ".join(str(f) for f in factors) or "a repeated factor"
        raise ValueError(
            f"'{value}' is a repeated-measures column (one row per "
            f"participant per level of {flist}). Comparing it between "
            f"groups would average over {flist} and discard the repeated "
            f"structure. Use the within-subjects comparison (two levels of "
            f"one factor) or the mixed design instead."
        )

    labels = level_labels or {}

    def _lbl(v):
        return labels.get(v, labels.get(str(v), str(v)))

    per = _per_subject(df, dataset.subject_key, value, by=group)
    levels = [lv for lv in per[group].dropna().unique()]
    samples = [per.loc[per[group] == lv, value].values for lv in levels]
    sizes = {str(lv): len(s) for lv, s in zip(levels, samples)}

    small = [lv for lv, s in zip(levels, samples) if len(s) < MIN_N]
    if small:
        raise ValueError(
            f"Group(s) {small} have <{MIN_N} participants; "
            f"cannot test (sizes: {sizes})."
        )

    a = check_assumptions(*samples)

    if len(levels) == 2:
        x, y = samples
        t, p_par = stats.ttest_ind(x, y, equal_var=False,
                                   nan_policy="omit")
        u, p_np = stats.mannwhitneyu(x, y, alternative="two-sided")
        g, gci = hedges_g(x, y)
        rb = rank_biserial_indep(x, y)
        # Extra effect sizes / CI, computed always (cheap) but rendered
        # only when the config asks (effect_size / ci_target). Direction is
        # level[0] - level[1] to match the table's row order.
        md, md_lo, md_hi = mean_diff_welch_ci(x, y)
        d_av = cohens_d_av(x, y)

        use_np = a.recommend_nonparametric
        if use_np:
            test = "Mann-Whitney U"
            pval = float(p_np)
            reason = (f"Normality not satisfied ({a.detail}); the "
                      f"rank-based test is reported.")
            eff = f"rank-biserial r = {rb:.3f}"
            stat_txt = f"U = {u:.1f}, p = {p_np:.4f}"
        else:
            test = "Welch t-test"
            pval = float(p_par)
            reason = (f"Normality satisfied ({a.detail}); Welch's t "
                      f"(no equal-variance assumption) is reported.")
            eff = f"Hedges' g = {g:.3f}, 95% CI [{gci[0]:.3f}, {gci[1]:.3f}]"
            stat_txt = f"t = {t:.3f}, p = {p_par:.4f}"

        m = {str(lv): float(np.nanmean(s))
             for lv, s in zip(levels, samples)}
        hi_raw = max(m, key=m.get)
        lo_raw = min(m, key=m.get)
        # Resolve through both the raw value and its string form so a
        # caller can pass either {1: "Men"} or {"1": "Men"}.
        hi_for_lookup = next(lv for lv, s in zip(levels, samples)
                              if str(lv) == hi_raw)
        lo_for_lookup = next(lv for lv, s in zip(levels, samples)
                              if str(lv) == lo_raw)
        hi = _lbl(hi_for_lookup)
        lo = _lbl(lo_for_lookup)
        direction = ("did not differ significantly"
                     if pval >= 0.05 else
                     f"was higher in {hi} than {lo}")
        table = pd.DataFrame({
            "group": [_lbl(l) for l in levels],
            "raw_code": [str(l) for l in levels],
            "n_participants": [sizes[str(l)] for l in levels],
            "mean": [np.nanmean(s) for s in samples],
            "sd": [np.nanstd(s, ddof=1) for s in samples],
        })
        plain = (f"{value} {direction} "
                 f"({test}, {stat_txt}; {eff}).")
        methods = (f"A {test} compared {value} between {group} groups "
                   f"({hi}: n={sizes[hi_raw]}; "
                   f"{lo}: n={sizes[lo_raw]}). "
                   f"{stat_txt}; {eff}.")
        return AnalysisResult(
            name=f"{value} by {group} ({hi} vs {lo})",
            test_used=test, reason=reason, table=table,
            p_value=pval, effect=eff, plain_summary=plain,
            methods_sentence=methods,
            notes=[f"Parametric p={p_par:.4f}; nonparametric p={p_np:.4f} "
                   f"(both shown for transparency)."],
            family="Between-group comparisons",
            p_value_role="between-group difference",
            outcome=value, grouping_factor=group,
            extra_effects={
                "mean_diff": md, "mean_diff_ci": (md_lo, md_hi),
                "mean_diff_levels": f"{_lbl(levels[0])} - {_lbl(levels[1])}",
                "cohens_d_av": d_av,
            },
        )

    # 3+ groups
    f, p_par = stats.f_oneway(*samples)
    h, p_np = stats.kruskal(*samples)
    eps = epsilon_squared(samples)
    use_np = a.recommend_nonparametric
    if use_np:
        test, pval = "Kruskal-Wallis", float(p_np)
        reason = f"Normality not satisfied ({a.detail})."
        stat_txt = f"H = {h:.3f}, p = {p_np:.4f}"
        eff = f"epsilon-squared = {eps:.3f}"
    else:
        test, pval = "One-way ANOVA", float(p_par)
        reason = f"Normality satisfied ({a.detail})."
        stat_txt = f"F = {f:.3f}, p = {p_par:.4f}"
        eff = f"epsilon-squared = {eps:.3f}"
    table = pd.DataFrame({
        "group": [_lbl(l) for l in levels],
        "raw_code": [str(l) for l in levels],
        "n_participants": [len(s) for s in samples],
        "mean": [np.nanmean(s) for s in samples],
        "sd": [np.nanstd(s, ddof=1) for s in samples],
    })
    sig = "differed" if pval < 0.05 else "did not differ"
    plain = f"{value} {sig} across {group} (omnibus {test}, {stat_txt})."
    methods = (f"A {test} examined {value} across {len(levels)} "
               f"{group} groups. {stat_txt}; {eff}.")
    return AnalysisResult(
        # 'omnibus' in the name signals this is the across-all-groups
        # test, not a pairwise comparison - so the brief and headline
        # sheets can group/report them at different prominence.
        name=f"{value} across {group} (omnibus)",
        test_used=test, reason=reason, table=table, p_value=pval,
        effect=eff, plain_summary=plain, methods_sentence=methods,
        notes=[f"Parametric p={p_par:.4f}; nonparametric p={p_np:.4f}."],
        family="Between-group comparisons",
        p_value_role="between-group omnibus difference",
        outcome=value, grouping_factor=group,
    )


def within_subjects(dataset, value: str, condition: str,
                     level_a, level_b) -> AnalysisResult:
    """Compare two within-participant conditions (pre/post, Trial1 vs
    Trial3, R vs L). Pairs are matched on the opaque subject key.
    """
    df = dataset.data
    sk = dataset.subject_key
    value = resolve(value, df.columns)
    condition = resolve(condition, df.columns)

    sub = df[[sk, condition, value]].dropna()
    wide = sub.pivot_table(index=sk, columns=condition,
                           values=value, aggfunc="mean")
    for lv in (level_a, level_b):
        if lv not in wide.columns:
            raise ValueError(
                f"Condition level '{lv}' not found. "
                f"Available: {list(wide.columns)}"
            )
    paired = wide[[level_a, level_b]].dropna()
    if paired.shape[0] < MIN_N:
        raise ValueError(
            f"Only {paired.shape[0]} complete pairs; "
            f"need >= {MIN_N}."
        )
    xa = paired[level_a].values
    xb = paired[level_b].values
    diff = xa - xb

    a = check_assumptions(diff)
    t, p_par = stats.ttest_rel(xa, xb)
    try:
        w, p_np = stats.wilcoxon(xa, xb)
    except ValueError:
        w, p_np = np.nan, np.nan
    dz, dzci = cohen_dz(diff)
    rb = rank_biserial_paired(xa, xb)

    if a.recommend_nonparametric and np.isfinite(p_np):
        test, pval = "Wilcoxon signed-rank", float(p_np)
        reason = (f"Differences not normally distributed ({a.detail}).")
        stat_txt = f"W = {w:.1f}, p = {p_np:.4f}"
        eff = f"rank-biserial r = {rb:.3f}"
    else:
        test, pval = "Paired t-test", float(p_par)
        reason = (f"Differences normally distributed ({a.detail}).")
        stat_txt = f"t = {t:.3f}, p = {p_par:.4f}"
        eff = f"Cohen's dz = {dz:.3f}, 95% CI [{dzci[0]:.3f}, {dzci[1]:.3f}]"

    ma, mb = float(np.mean(xa)), float(np.mean(xb))
    if pval >= 0.05:
        direction = "did not differ significantly"
    else:
        direction = (f"was higher at {level_a} than {level_b}"
                     if ma > mb else
                     f"was higher at {level_b} than {level_a}")
    table = pd.DataFrame({
        "condition": [str(level_a), str(level_b)],
        "n_pairs": [paired.shape[0]] * 2,
        "mean": [ma, mb],
        "sd": [float(np.std(xa, ddof=1)), float(np.std(xb, ddof=1))],
    })
    plain = (f"{value} {direction} between {level_a} and {level_b} "
             f"({test}, {stat_txt}; {eff}).")
    methods = (f"A {test} compared {value} between {level_a} and "
               f"{level_b} ({paired.shape[0]} matched participants). "
               f"{stat_txt}; {eff}.")
    return AnalysisResult(
        name=f"Within-subjects: {value} ({level_a} vs {level_b})",
        test_used=test, reason=reason, table=table, p_value=pval,
        effect=eff, plain_summary=plain, methods_sentence=methods,
        notes=[f"Parametric p={p_par:.4f}; nonparametric p={p_np:.4f}."],
        family="Within-subject comparisons",
        p_value_role="within-subject condition difference",
    )
