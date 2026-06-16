"""
Mandatory data-integrity gate.

This runs before any analysis and surfaces the failure modes that actually
corrupt results in practice: out-of-range Likert values, duplicated
participants, all-blank rows, groups too small to test, and excessive
missingness. The engine refuses to run analyses flagged as BLOCKING until
the user acknowledges the report.

Severity levels
---------------
- INFO    : worth knowing, not a problem (e.g. some missing covariate data)
- WARNING : analysis can proceed but results may be affected
- BLOCKING: an analysis touching the affected column/group must not run
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Minimum group size we will run an inferential test on. Below this,
# parametric assumptions are uncheckable and estimates are unstable.
MIN_GROUP_N = 3
# A group this small is reportable descriptively but never tested.
SMALL_GROUP_N = 5


@dataclass
class IntegrityFinding:
    severity: str          # 'INFO' | 'WARNING' | 'BLOCKING'
    column: str | None
    message: str


@dataclass
class IntegrityReport:
    findings: list[IntegrityFinding] = field(default_factory=list)

    @property
    def blocking(self) -> list[IntegrityFinding]:
        return [f for f in self.findings if f.severity == "BLOCKING"]

    @property
    def warnings(self) -> list[IntegrityFinding]:
        return [f for f in self.findings if f.severity == "WARNING"]

    @property
    def is_clean(self) -> bool:
        return not self.blocking and not self.warnings

    def add(self, severity, column, message):
        self.findings.append(IntegrityFinding(severity, column, message))

    def as_text(self) -> str:
        if not self.findings:
            return "Data integrity check: no issues found."
        lines = ["Data integrity check:"]
        for sev in ("BLOCKING", "WARNING", "INFO"):
            group = [f for f in self.findings if f.severity == sev]
            for f in group:
                loc = f" [{f.column}]" if f.column else ""
                lines.append(f"  {sev}{loc}: {f.message}")
        return "\n".join(lines)


def check_integrity(
    df: pd.DataFrame,
    subject_key: str,
    likert_specs: dict | None = None,
    group_cols: list[str] | None = None,
) -> IntegrityReport:
    """Run the integrity gate.

    Parameters
    ----------
    df : DataFrame
        The de-identified analysis frame (Dataset.data).
    subject_key : str
        Opaque subject key column.
    likert_specs : dict | None
        Optional ``{column: (min, max)}`` declaring expected scale bounds
        so out-of-range responses are caught (e.g. a 7 on a 1-5 item).
    group_cols : list[str] | None
        Grouping columns to size-check (e.g. ['cohort', 'gender']).
    """
    rep = IntegrityReport()
    likert_specs = likert_specs or {}
    group_cols = group_cols or []

    # Resolve declared names through the canonical resolver so the gate
    # tolerates formatting variation (grip_strength vs GripStrength).
    from .columns import resolve, ColumnNotFound

    def _try(name):
        try:
            return resolve(name, df.columns)
        except ColumnNotFound:
            return name  # keep original; reported as "not present" below

    likert_specs = {_try(k): v for k, v in likert_specs.items()}
    group_cols = [_try(g) for g in group_cols]

    # 1. Duplicate participants.
    dup = df[subject_key][df[subject_key].duplicated()].unique()
    if len(dup) > 0:
        # Duplicate keys are only a problem if the data is meant to be
        # one row per subject; long-format repeated measures legitimately
        # repeat the key. We flag as WARNING so the user confirms intent.
        rep.add(
            "WARNING", subject_key,
            f"{len(dup)} participant key(s) appear on multiple rows "
            f"(e.g. {', '.join(map(str, dup[:3]))}). Expected for "
            f"long-format repeated measures; a problem for wide data."
        )

    # 2. All-blank participants.
    non_key = [c for c in df.columns if c != subject_key]
    if non_key:
        blank_mask = df[non_key].isna().all(axis=1)
        if blank_mask.any():
            keys = df.loc[blank_mask, subject_key].unique()
            rep.add(
                "WARNING", None,
                f"{blank_mask.sum()} row(s) are entirely blank "
                f"(participants: {', '.join(map(str, keys[:5]))})."
            )

    # 3. Out-of-range Likert / scale values.
    for col, bounds in likert_specs.items():
        if col not in df.columns:
            rep.add("INFO", col,
                    "Declared scale column not present; skipped.")
            continue
        lo, hi = bounds
        numeric = pd.to_numeric(df[col], errors="coerce")
        bad = numeric[(numeric < lo) | (numeric > hi)].dropna()
        if len(bad) > 0:
            rep.add(
                "BLOCKING", col,
                f"{len(bad)} value(s) outside the declared {lo}-{hi} "
                f"range (e.g. {sorted(set(bad.tolist()))[:5]}). Fix the "
                f"source data or the scale spec before scoring/analysis."
            )

    # 4. Missingness per analysis column.
    n = len(df)
    for col in non_key:
        miss = df[col].isna().mean()
        if miss == 1.0:
            rep.add("BLOCKING", col,
                    "Column is entirely empty.")
        elif miss >= 0.5:
            rep.add("WARNING", col,
                    f"{miss:.0%} missing - results from this column will "
                    f"rest on <{n - int(miss * n)} observations.")
        elif miss >= 0.2:
            rep.add("INFO", col, f"{miss:.0%} missing.")

    # 5. Ordinal-looking columns: integer-coded with few distinct values
    #    relative to sample size (banded age, education/employment
    #    codes, 0-3 skill ratings). These are numeric but NOT continuous;
    #    using them as a linear covariate or in Pearson correlation is
    #    a silent error. The rule must be sample-size aware: 5 unique
    #    values out of 9 rows is plausibly a sparse continuous measure,
    #    while 5 out of 100 is genuinely ordinal.
    ORDINAL_HINT = ("age", "education", "employ", "degree", "band",
                    "level", "skill", "rating", "cohort")
    n_rows = len(df)
    for col in non_key:
        if col in group_cols:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().mean() < 0.8:
            continue
        nun = s.dropna().nunique()
        name_hit = any(h in str(col).lower() for h in ORDINAL_HINT)
        # Only flag as ordinal if the unique count is BOTH small in
        # absolute terms (<= 8) AND a small fraction of the sample
        # (< 60%), so a 9-row file with 8 unique values isn't flagged.
        density = (nun / max(n_rows, 1))
        looks_coded = (
            nun <= 8
            and float(s.dropna().mod(1).abs().max() or 0) == 0.0
            and density < 0.6
        )
        if looks_coded and (name_hit or nun <= 5):
            rep.add(
                "WARNING", col,
                f"Looks ordinal/coded ({nun} integer levels). Treat as "
                f"a grouping factor, not a continuous covariate or "
                f"correlation variable; use nonparametric or "
                f"group-comparison methods."
            )

    # 6. Group sizes (by SUBJECTS, not rows - the pseudoreplication guard).
    for gcol in group_cols:
        if gcol not in df.columns:
            rep.add("INFO", gcol, "Declared grouping column not present.")
            continue
        sizes = (df.dropna(subset=[gcol])
                   .groupby(gcol, observed=True)[subject_key]
                   .nunique())
        for level, k in sizes.items():
            if k < MIN_GROUP_N:
                rep.add(
                    "BLOCKING", gcol,
                    f"Group '{level}' has only {k} participant(s); "
                    f"below the minimum of {MIN_GROUP_N} for any test. "
                    f"It can be described but not tested."
                )
            elif k < SMALL_GROUP_N:
                rep.add(
                    "WARNING", gcol,
                    f"Group '{level}' has {k} participants; very small. "
                    f"Nonparametric tests will be used and effect-size "
                    f"estimates will be unstable."
                )

    return rep
