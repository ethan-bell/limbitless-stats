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
from statsmodels.stats.multitest import multipletests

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
        outcome=f"{x} vs {y}",
    )


def _aggregate_per_participant(df, sk, variables, aggregate):
    """One value per participant for each variable (the structural fix for
    pseudoreplication on reshaped/long data). ``aggregate`` is a pandas agg
    name: 'mean' (default), 'median', 'first', 'max', 'min'."""
    work = df[[sk]].copy()
    for v in variables:
        work[v] = pd.to_numeric(df[v], errors="coerce")
    return work.groupby(sk, observed=True).agg(aggregate).reset_index()


def correlation_matrix(dataset, x_vars, y_vars, method: str = "spearman",
                       by: str | None = None, aggregate: str = "mean",
                       alpha: float = 0.05,
                       correction: str = "fdr_bh") -> list:
    """Every pairwise X x Y correlation, at the PARTICIPANT level, run
    overall and within each level of ``by`` (e.g. per cohort).

    Returns one :class:`AnalysisResult` per stratum (overall first, then
    each ``by`` level). Each result's ``table`` is the tidy matrix - one
    row per (x, y) pair with n, the coefficient, raw p, and FDR-adjusted p
    - with the multiplicity correction applied WITHIN that stratum's matrix
    (the correlation family). Both raw and adjusted p are reported.

    Every variable is first collapsed to one value per participant
    (``aggregate``), so reshaped within-subject measures (grip, score)
    contribute one summary per participant rather than their long
    trial-level rows. ``method`` is ``spearman`` (default; reports rho),
    ``pearson`` (reports r), or ``auto`` (normality-gated per pair).
    """
    df = dataset.data
    sk = dataset.subject_key
    x_vars = [resolve(v, df.columns) for v in x_vars]
    y_vars = [resolve(v, df.columns) for v in y_vars]
    by = resolve(by, df.columns) if by else None
    if method not in ("spearman", "pearson", "auto"):
        raise ValueError("method must be spearman, pearson, or auto.")
    coef_col = {"spearman": "rho", "pearson": "r", "auto": "coef"}[method]

    # Unique unordered pairs (so a symmetric X==Y matrix isn't duplicated).
    pairs, seen = [], set()
    for x in x_vars:
        for y in y_vars:
            if x == y:
                continue
            key = frozenset((x, y))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((x, y))

    strata = [("overall", df)]
    if by is not None:
        for lv in sorted(df[by].dropna().unique(), key=str):
            strata.append((f"{by}={lv}", df[df[by] == lv]))

    allvars = list(dict.fromkeys(x_vars + y_vars))
    results = []
    for stratum, sdf in strata:
        per = _aggregate_per_participant(sdf, sk, allvars, aggregate)
        rows = []
        for x, y in pairs:
            sub = per[[x, y]].dropna()
            n = len(sub)
            if n < MIN_N or sub[x].nunique() < 2 or sub[y].nunique() < 2:
                rows.append({"x": x, "y": y, "n": n, coef_col: np.nan,
                             "p_raw": np.nan, "note": "n<min or no variance"})
                continue
            if method == "spearman":
                c, p = stats.spearmanr(sub[x], sub[y])
            elif method == "pearson":
                c, p = stats.pearsonr(sub[x], sub[y])
            else:
                a = check_assumptions(sub[x].values, sub[y].values)
                if a.recommend_nonparametric:
                    c, p = stats.spearmanr(sub[x], sub[y])
                else:
                    c, p = stats.pearsonr(sub[x], sub[y])
            rows.append({"x": x, "y": y, "n": int(n), coef_col: float(c),
                         "p_raw": float(p), "note": ""})

        tbl = pd.DataFrame(rows)
        tbl["p_fdr"] = np.nan
        tbl["significant_fdr"] = False
        mask = tbl["p_raw"].notna()
        if mask.any():
            if correction == "none":
                tbl.loc[mask, "p_fdr"] = tbl.loc[mask, "p_raw"]
                tbl.loc[mask, "significant_fdr"] = \
                    tbl.loc[mask, "p_raw"] < alpha
            else:
                rej, padj, _, _ = multipletests(
                    tbl.loc[mask, "p_raw"].values, alpha=alpha,
                    method=correction)
                tbl.loc[mask, "p_fdr"] = padj
                tbl.loc[mask, "significant_fdr"] = rej

        tbl = tbl[["x", "y", "n", coef_col, "p_raw", "p_fdr",
                   "significant_fdr", "note"]]
        n_sig = int(tbl["significant_fdr"].sum())
        method_name = {"spearman": "Spearman", "pearson": "Pearson",
                       "auto": "auto (normality-gated)"}[method]
        results.append(AnalysisResult(
            name=f"Correlation matrix ({stratum})",
            test_used=f"{method_name} correlation",
            reason=(f"Pairwise correlations at the participant level "
                    f"('{aggregate}' per participant); FDR ({correction}) "
                    f"applied within this matrix. Per-pair p-values are in "
                    f"the table."),
            table=tbl, p_value=None, effect="",
            plain_summary=(f"{len(pairs)} pairwise correlations ({stratum}); "
                           f"{n_sig} significant after FDR."),
            methods_sentence=(f"{method_name} correlations between "
                              f"{len(x_vars)} x {len(y_vars)} variables "
                              f"({stratum}), participant-level, "
                              f"FDR-corrected."),
            family=f"Correlation matrix: {stratum}",
            p_value_role="matrix (per-cell p in table)",
        ))
    return results


def participant_summaries(dataset, dominance_col: str | None = None,
                          dominance_map: dict | None = None):
    """Collapse a reshaped (long) frame to ONE row per participant with
    summary columns for each repeated measure, so they can be correlated
    without pseudoreplication. For each measure ``m`` adds ``m_mean`` (over
    all reps) and ``m_<factor>_<level>`` (mean within each within-factor
    level, e.g. ``grip_side_right``, ``score_trial_1``). Non-repeated
    columns (demographics, expanded dummies) are carried through.

    If ``dominance_col`` names a per-participant column giving the dominant
    level of a categorical factor, also adds ``m_dominant`` /
    ``m_nondominant``. When the dominance column shares the factor's
    encoding (e.g. ``dominant_arm`` = right/left vs a ``side`` of
    right/left) it maps directly; when it is CODED differently (e.g.
    ``dominant_arm`` = 1/2), pass ``dominance_map`` to state the mapping
    explicitly, e.g. ``{1: "right", 2: "left"}`` - the engine never guesses
    which arm a code means (DECISIONS #11/#26). Returns a NEW
    participant-level Dataset (no repeated-measures tag).
    """
    from ..dataset import Dataset

    rm = getattr(dataset, "repeated_measures", None)
    if not rm:
        raise ValueError(
            "participant_summaries needs a reshaped (long) dataset; "
            "reshape the repeated measures first.")
    df = dataset.data
    sk = dataset.subject_key
    measures = list(rm.get("measures") or [])
    factors = list(rm.get("factors") or [])
    nonrep = [c for c in dataset.analysis_columns
              if c not in measures and c not in factors]

    out = df.groupby(sk, observed=True)[nonrep].first().reset_index()

    def _merge(series_by_subject, name):
        nonlocal out
        out = out.merge(series_by_subject.rename(name).reset_index(),
                        on=sk, how="left")

    for m in measures:
        mnum = pd.to_numeric(df[m], errors="coerce")
        tmp = pd.DataFrame({sk: df[sk].values, m: mnum.values})
        _merge(tmp.groupby(sk, observed=True)[m].mean(), f"{m}_mean")
        for f in factors:
            for lv in sorted(df[f].dropna().unique(), key=str):
                sel = df[f] == lv
                sub = pd.DataFrame({sk: df.loc[sel, sk].values,
                                    m: mnum[sel].values})
                _merge(sub.groupby(sk, observed=True)[m].mean(),
                       f"{m}_{f}_{lv}")
        if dominance_col and dominance_col in df.columns:
            # Map the dominance column onto a within factor by matching its
            # values to the factor's levels (case/space-insensitive). Only
            # works when they share an encoding (e.g. dominant_arm="right"
            # vs a side="right" level); a coded dominance (1/2) that does
            # not match any level is NOT guessed - dominant/non-dominant are
            # simply skipped, and the per-side summaries remain available.
            def _norm(s):
                return s.astype(str).str.strip().str.lower()
            # The dominant factor-level for each row: mapped through the
            # explicit dominance_map when given (coded 1/2 -> right/left),
            # else the dominance column's own values (shared encoding).
            if dominance_map:
                nm = {str(k).strip().lower(): str(v).strip().lower()
                      for k, v in dominance_map.items()}
                dom_level = _norm(df[dominance_col]).map(nm)
            else:
                dom_level = _norm(df[dominance_col])
            for f in factors:
                # Dominance applies to a CATEGORICAL factor (side, hand),
                # never a numeric index factor (trial, time) - otherwise a
                # coded dominance (1/2) would spuriously match trial 1/2.
                lv = pd.Series(_norm(df[f]).dropna().unique())
                if len(lv) and pd.to_numeric(lv, errors="coerce").notna().all():
                    continue
                is_dom = (_norm(df[f]).values == dom_level.values)
                if not bool(is_dom.any()):
                    continue
                dom = pd.DataFrame({sk: df[sk].values, m: mnum.values,
                                    "_is_dom": is_dom})
                d = dom[dom["_is_dom"]].groupby(sk, observed=True)[m].mean()
                nd = dom[~dom["_is_dom"]].groupby(sk, observed=True)[m].mean()
                _merge(d, f"{m}_dominant")
                _merge(nd, f"{m}_nondominant")
                break          # dominance maps to the first matching factor

    return Dataset(
        data=out, subject_key=sk, quarantined=dataset.quarantined,
        source_hash=dataset.source_hash, source_name=dataset.source_name,
        _id_crosswalk=dataset._id_crosswalk,
        transforms=list(dataset.transforms) + [{
            "type": "participant_summaries", "measures": measures,
            "factors": factors}],
    )
