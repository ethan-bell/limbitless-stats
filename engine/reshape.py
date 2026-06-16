"""
Guided wide -> long reshape for repeated-measures data (multi-factor).

Many exports store one or more repeated factors across COLUMN NAMES -
e.g. ``rightscore_trial1`` encodes both ``side`` (right) and ``trial``
(1) - and several measures at once (``score`` and ``grip``). The
within-subject and mixed analyses need that in LONG form: one row per
participant per factor-level combination, with each measure as its own
value column. Reshaping is mechanical but easy to get subtly wrong by
hand, and a wrong reshape silently corrupts every repeated-measures
result.

Design rules (the core functions implement these; do not weaken them):

  1. Parse ONLY the columns the user selected. Never auto-scan the whole
     sheet - survey items like ``nasatlx_1..6`` / ``sus_1..10`` /
     ``handedness_1..10`` end in ``_<n>`` and would be mistaken for a
     repeated factor. Everything not selected rides along as an id
     column, untouched.
  2. Support MULTIPLE factors per column name and MULTIPLE measures, each
     measure becoming its own value column.
  3. Never fabricate rows. An unbalanced design (``score`` has trials
     1-3, ``grip`` only 1-2) leaves the missing cells NaN and the
     proposal warns; it never invents a ``grip_trial3``.
  4. No participant silently dropped. The pivot keys on a stable
     positional ``__rowid__`` (never NaN, never a possibly-duplicated id
     column), so a NaN - or a duplicated participant id - cannot collapse
     two rows into one.
  5. propose_* mutates nothing; the long frame is built only on confirm.
  6. No averaging during reshape: one value per
     (unit x factor-levels x measure) cell (aggfunc ``first``).

Generalizing to future projects: pass your own ``factors=`` list. Each
factor is ``(name, kind, regex)`` where kind is ``"categorical"`` (level
= matched text, e.g. right/left) or ``"index"`` (level = captured int,
e.g. ``trial2`` -> 2). Adding ``condition`` (with/without), ``phase``
(pre/post), ``hand`` (dominant/nondominant) for a new project is a
one-line config change, not a rewrite.

The core (``propose_reshape`` / ``apply_reshape``) works on a plain
DataFrame + the selected columns. The app-facing wrappers
(``propose_long_spec`` / ``reshape_to_long``) adapt that to the engine's
``Dataset`` and tag the result with ``repeated_measures`` so the
between-subjects guard refuses it (DECISIONS #5, #21).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .dataset import Dataset


# ---- default factor detectors ---------------------------------------
# Categorical factors are matched first and stripped; then the FIRST
# matching index factor claims the numeric level. Whatever text remains
# is the measure.
DEFAULT_FACTORS = [
    # categorical factors (matched first, by text). The longer/negated
    # alternative is listed first so it wins (without before with,
    # non-dominant before dominant). `side` uses only a leading boundary
    # because the level is attached to the measure (rightscore -> right +
    # score); the word-style factors require a non-letter on BOTH sides
    # so a substring like "width" does not match "with".
    ("side",      "categorical", r"(?<![A-Za-z])(right|left)"),
    ("condition", "categorical", r"(?<![A-Za-z])(without|with)(?![A-Za-z])"),
    ("phase",     "categorical", r"(?<![A-Za-z])(post|pre)(?![A-Za-z])"),
    ("hand",      "categorical",
     r"(?<![A-Za-z])(non[-_]?dominant|dominant)(?![A-Za-z])"),
    # numeric / repeated-index factors, tried in order; first hit wins:
    ("trial",   "index", r"[-_]?trial[-_]?0*(\d+)"),
    ("time",    "index", r"[-_]?time[-_]?0*(\d+)"),
    ("session", "index", r"[-_]?session[-_]?0*(\d+)"),
    ("run",     "index", r"[-_]?run[-_]?0*(\d+)"),
    ("block",   "index", r"[-_]?block[-_]?0*(\d+)"),
    ("idx",     "index", r"[-_]0*(\d+)$"),          # last resort: trailing _N
]

_CLEAN = re.compile(r"[-_]+")


def parse_column(name: str, factors=DEFAULT_FACTORS):
    """Return ``(measure, {factor: level})`` for one column name.

    Categorical levels come back as lowercase strings; index levels as
    ints. ``measure`` is the leftover stem after recognized factors are
    removed.
    """
    work = name
    found = {}
    # categorical factors: each may appear once
    for fname, kind, pat in factors:
        if kind != "categorical":
            continue
        m = re.search(pat, work, flags=re.I)
        if m:
            found[fname] = m.group(1).lower()
            work = work[:m.start()] + work[m.end():]
    # at most one index factor per column
    for fname, kind, pat in factors:
        if kind != "index":
            continue
        m = re.search(pat, work, flags=re.I)
        if m:
            found[fname] = int(m.group(1))
            work = work[:m.start()] + work[m.end():]
            break
    measure = _CLEAN.sub("_", work).strip("_") or "value"
    return measure, found


def _records(df, value_cols, factors):
    """Long records keyed by a stable ``__rowid__`` (never NaN), so a NaN
    in any passenger id column - or a duplicated participant id - can't
    drop a row during the pivot.

    Returns ``(long, id_cols, factor_names, parsed, base)`` where ``base``
    carries ``__rowid__`` + the id columns for merging back.
    """
    df = df.reset_index(drop=True)
    id_cols = [c for c in df.columns if c not in value_cols]
    base = df[id_cols].copy()
    base.insert(0, "__rowid__", range(len(df)))

    parsed = {c: parse_column(c, factors) for c in value_cols}
    factor_names = []
    for _, fac in parsed.values():
        for k in fac:
            if k not in factor_names:
                factor_names.append(k)

    work = df[value_cols].copy()
    work.insert(0, "__rowid__", range(len(df)))
    long = work.melt(id_vars="__rowid__", value_vars=value_cols,
                     var_name="__col__", value_name="__value__")
    meta = long["__col__"].map(parsed)
    long["__measure__"] = meta.map(lambda t: t[0])
    for fn in factor_names:
        long[fn] = meta.map(lambda t, fn=fn: t[1].get(fn))
    return long, id_cols, factor_names, parsed, base


def propose_reshape(df: pd.DataFrame, value_cols, factors=DEFAULT_FACTORS) -> dict:
    """No mutation. Returns a preview dict for the confirm-the-parse panel."""
    if not value_cols:
        return {"ok": False, "error": "No columns selected."}

    long, id_cols, factor_names, parsed, base = _records(df, value_cols, factors)
    measures = sorted(long["__measure__"].unique())
    warnings = []

    # factors and their levels
    factor_levels = {}
    for fn in factor_names:
        lv = sorted(x for x in long[fn].dropna().unique())
        factor_levels[fn] = lv
        if len(lv) < 2:
            warnings.append(
                f"Factor '{fn}' has only one level ({lv}); it is not a repeated "
                f"factor here and will fold into the row identity.")

    # columns that yielded no repeated factor at all
    no_factor = [c for c in value_cols if not parsed[c][1]]
    if no_factor:
        warnings.append(
            f"These selected columns have no detectable repeated factor and "
            f"cannot be reshaped: {no_factor}. Deselect them or rename so the "
            f"factor is visible (e.g. score_trial1).")

    # unbalanced coverage across measures (e.g. grip missing trial 3)
    idx_factors = [fn for (fn, kind, _) in factors
                   if kind == "index" and fn in factor_names]
    for fn in idx_factors:
        cov = (long.dropna(subset=[fn])
                   .groupby("__measure__")[fn]
                   .apply(lambda s: tuple(sorted(s.unique()))))
        if cov.nunique() > 1:
            detail = "; ".join(f"{m}: {list(lv)}" for m, lv in cov.items())
            warnings.append(
                f"Unbalanced '{fn}' across measures ({detail}). Missing "
                f"combinations will be blank (NaN), not fabricated.")

    real_factors = [fn for fn in factor_names if len(factor_levels[fn]) >= 2]
    n_rows = len(df) * (
        pd.Series([len(factor_levels[fn]) for fn in real_factors]).prod()
        if real_factors else 1)

    unit = id_cols[0] if id_cols else "__rowid__"
    sample = (long.merge(base[["__rowid__", unit]], on="__rowid__")
                  .loc[:, [unit] + real_factors + ["__measure__", "__value__"]]
                  .head(8)
                  .rename(columns={"__measure__": "measure", "__value__": "value"}))

    return {
        "ok": True,
        "id_cols": id_cols,
        "measures": measures,
        "factors": real_factors,
        "factor_levels": {fn: factor_levels[fn] for fn in real_factors},
        "expected_rows": int(n_rows),
        "expected_value_columns": measures,
        "warnings": warnings,
        "unparsed_columns": no_factor,
        "sample": sample,
    }


def apply_reshape(df: pd.DataFrame, value_cols, factors=DEFAULT_FACTORS) -> pd.DataFrame:
    """Return the long DataFrame, tagged so it can't be misused between-groups."""
    long, id_cols, factor_names, parsed, base = _records(df, value_cols, factors)
    real_factors = [fn for fn in factor_names if long[fn].dropna().nunique() >= 2]

    long = long.dropna(subset=["__measure__"])
    wide = (long.pivot_table(index=["__rowid__"] + real_factors,
                             columns="__measure__",
                             values="__value__",
                             aggfunc="first")   # 1 value per cell; no averaging
                .reset_index())
    wide.columns.name = None

    # bring the id / passenger columns back; rowid never had NaN, so no row loss
    wide = base.merge(wide, on="__rowid__", how="right").drop(columns="__rowid__")

    sort_keys = [c for c in ((id_cols[:1]) + real_factors) if c in wide.columns]
    wide = wide.sort_values(sort_keys).reset_index(drop=True)

    # tidy column order: ids, factors, measures
    measures = sorted(long["__measure__"].unique())
    ordered = (id_cols + real_factors + [m for m in measures if m in wide.columns])
    wide = wide[[c for c in ordered if c in wide.columns]]

    # ---- the tag: mark this frame as within-subject long form ----
    wide.attrs["reshape"] = {
        "is_long_within": True,
        "within_factors": real_factors,
        "measures": measures,
        "unit_of_observation": id_cols[:1],   # e.g. participant_id
        "note": ("Reshaped to long; within-subject/mixed analyses only. "
                 "Do NOT feed to an independent-groups test without first "
                 "collapsing the within factors (that would pseudoreplicate)."),
    }
    return wide


# =====================================================================
# App-facing wrappers: adapt the core to the engine's Dataset + the
# repeated_measures tag the between-subjects guard reads. The web route
# (webapp/server.py) and the engine's analyses use these.
# =====================================================================

def _jsonable(v):
    """Coerce numpy scalars to plain Python so json.dumps is clean."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def propose_long_spec(dataset, columns, factors=DEFAULT_FACTORS) -> dict:
    """Preview the multi-factor reshape for the confirm panel, as a
    JSON-safe dict. ``dataset`` is the engine Dataset; ``columns`` are
    the user-selected repeated columns. Mutates nothing.
    """
    spec = propose_reshape(dataset.data, list(columns), factors=factors)
    if not spec.get("ok"):
        return spec

    factors_used = spec["factors"]
    n_participants = int(dataset.n_subjects)
    levels = {fn: [_jsonable(x) for x in lv]
              for fn, lv in spec["factor_levels"].items()}
    sample = spec["sample"]
    sample_records = (sample.astype(object).where(sample.notna(), None)
                      .to_dict("records"))
    factor_str = " × ".join(factors_used) if factors_used else None
    preview = (
        f"{spec['expected_rows']} rows "
        f"({n_participants} participants"
        + (f" × {factor_str}" if factor_str else "")
        + f"). Measures: {', '.join(spec['measures'])}."
    )
    return {
        "ok": True,
        "id_cols": spec["id_cols"],
        "factors": factors_used,
        "factor_levels": levels,
        "measures": spec["measures"],
        "expected_rows": spec["expected_rows"],
        "n_participants": n_participants,
        "warnings": spec["warnings"],
        "unparsed_columns": spec["unparsed_columns"],
        "sample": sample_records,
        "preview": preview,
    }


def reshape_to_long(dataset, columns, factors=DEFAULT_FACTORS) -> Dataset:
    """Build the long-format Dataset from a CONFIRMED column selection and
    tag it as repeated-measures so the between-subjects path refuses its
    measure columns. Returns a NEW Dataset (the caller replaces the
    active one and resets the session).
    """
    if not columns:
        raise ValueError("No columns selected to reshape.")
    long_df = apply_reshape(dataset.data, list(columns), factors=factors)
    tag = long_df.attrs.get("reshape", {})
    factors_used = list(tag.get("within_factors", []))
    measures = list(tag.get("measures", []))
    if not factors_used:
        raise ValueError(
            "No repeated factor with 2+ levels was found in the selected "
            "columns, so there is nothing to reshape. Select the columns "
            "that vary by trial/side/time (e.g. score_trial1, score_trial2).")
    return Dataset(
        data=long_df,
        subject_key=dataset.subject_key,
        quarantined=dataset.quarantined,
        source_hash=dataset.source_hash,
        source_name=dataset.source_name,
        _id_crosswalk=dataset._id_crosswalk,
        repeated_measures={
            "factors": factors_used,
            "measures": measures,
            # joined label kept for the guard message / legacy single-factor
            # callers that read "condition".
            "condition": " × ".join(factors_used) if factors_used else None,
        },
        transforms=list(dataset.transforms) + [
            {"type": "reshape", "factors": factors_used, "measures": measures}],
    )
