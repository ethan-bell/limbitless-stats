"""
Analysis-plan builder: resolve, from a config + a dataset, exactly which
outcomes are compared across which grouping factors and which test each
comparison will use - WITHOUT running anything. This powers ``--dry-run``
so coverage can be verified up front, and it is the single place outcome/
grouping selection lives (replacing the front-end picker's ad-hoc regex).

Two rules this fixes from the old picker:
  * raw questionnaire items (``guess_51``, ``sus_1``, ``spgq_e1``) are
    NEVER promoted to outcomes unless explicitly listed in
    ``outcomes.include`` - only computed subscales and explicit includes
    become outcomes (DECISIONS #25);
  * ``outcomes.include`` accepts ANY continuous column (e.g. ``Score``),
    not just recognized scales.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .stats_core import check_assumptions

# Columns that are *scored subscales* (analysable outcomes) start with one
# of these. A raw item shares the prefix but ends in a number, so it is
# excluded by _is_raw_item below.
_SCORED_PREFIXES = ("sus_score", "sus_composite", "guess_", "spgq_",
                    "ieq_", "ueq_", "wst_", "custom_", "nasa_tlx_",
                    "laterality_quotient")

# Raw questionnaire items: instrument prefix + a bare number (or spgq_<letter><n>).
_RAW_ITEM_RE = re.compile(
    r"^(guess|sus|ieq|ueq|wst|handedness|nasa_?tlx)_\d+$"
    r"|^spgq_[a-z]\d+$", re.I)


def is_raw_item(col: str) -> bool:
    return bool(_RAW_ITEM_RE.match(str(col)))


def is_scored_subscale(col: str) -> bool:
    c = str(col)
    return (any(c == p or c.startswith(p) for p in _SCORED_PREFIXES)
            and not is_raw_item(c))


@dataclass
class PlanItem:
    outcome: str
    grouping: str                 # factor name, or "A within B=level"
    family: str                   # multiplicity family label
    levels: list = field(default_factory=list)
    n_per_level: dict = field(default_factory=dict)
    n_total: int = 0
    chosen_test: str = ""
    test_reason: str = ""
    missing_frac: float = 0.0
    severity: str = "OK"          # OK | INFO | WARN | BLOCK
    note: str = ""


@dataclass
class Plan:
    outcomes: list = field(default_factory=list)
    grouping_factors: list = field(default_factory=list)
    interactions: list = field(default_factory=list)
    items: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def as_table(self) -> pd.DataFrame:
        rows = [{
            "outcome": it.outcome, "grouping": it.grouping,
            "family": it.family, "levels": ", ".join(map(str, it.levels)),
            "n_per_level": ", ".join(f"{k}={v}" for k, v in
                                     it.n_per_level.items()),
            "n_total": it.n_total, "chosen_test": it.chosen_test,
            "reason": it.test_reason, "missing": f"{it.missing_frac:.0%}",
            "severity": it.severity, "note": it.note,
        } for it in self.items]
        return pd.DataFrame(rows)

    def as_text(self) -> str:
        lines = ["ANALYSIS PLAN (dry run - nothing executed)",
                 f"  outcomes ({len(self.outcomes)}): "
                 f"{', '.join(self.outcomes) or '(none)'}",
                 f"  grouping factors: "
                 f"{', '.join(self.grouping_factors) or '(none)'}",
                 f"  interactions: "
                 f"{', '.join(self.interactions) or '(none)'}",
                 f"  comparisons planned: {len(self.items)}"]
        for n in self.notes:
            lines.append(f"  ! {n}")
        if not self.items:
            return "\n".join(lines)
        tbl = self.as_table()
        lines.append("")
        lines.append(tbl.to_string(index=False))
        blocked = [it for it in self.items if it.severity == "BLOCK"]
        if blocked:
            lines.append("")
            lines.append(f"  {len(blocked)} comparison(s) BLOCKED and will "
                         f"be skipped (see severity column).")
        return "\n".join(lines)


def resolve_outcomes(config, analysis_columns) -> list:
    """The set of columns that become outcomes, applying the config's
    include/exclude and the raw-item / scored-subscale rules."""
    cols = [str(c) for c in analysis_columns]
    include = set(config.outcomes.include)
    exclude = set(config.outcomes.exclude)
    factors = set(config.grouping_factors)

    chosen: set = set()
    if config.outcomes.auto_scored_subscales:
        chosen |= {c for c in cols if is_scored_subscale(c)}
    if not config.outcomes.promote_unmapped_items:
        chosen -= {c for c in cols if is_raw_item(c)}
    # Explicit include wins over the raw-item exclusion (you can force a
    # raw item or any continuous column in); exclude always wins last.
    chosen |= (include & set(cols))
    chosen -= exclude
    chosen -= factors
    return sorted(chosen)


def _per_subject(df, sk, value, group):
    """One value per participant per group level (mean), matching the
    comparison path's pseudoreplication guard."""
    sub = df.dropna(subset=[value])
    g = (sub.groupby([sk, group], observed=True)[value]
            .mean().reset_index())
    return g


def _choose_test(samples, n_levels, mode, alpha):
    if n_levels < 2:
        return "n/a", "fewer than two groups"
    if mode == "parametric":
        return ("Welch t-test" if n_levels == 2 else "One-way ANOVA"), \
            "parametric (forced by config)"
    if mode == "nonparametric":
        return ("Mann-Whitney U" if n_levels == 2 else "Kruskal-Wallis"), \
            "nonparametric (forced by config)"
    a = check_assumptions(*samples, alpha=alpha)
    if a.recommend_nonparametric:
        return ("Mann-Whitney U" if n_levels == 2 else "Kruskal-Wallis"), \
            f"normality not satisfied ({a.detail})"
    return ("Welch t-test" if n_levels == 2 else "One-way ANOVA"), \
        f"normality satisfied ({a.detail})"


def _severity(n_per_level, missing_frac, md):
    sev = "OK"
    sizes = list(n_per_level.values())
    if any(s < 3 for s in sizes):
        return "BLOCK"
    if missing_frac >= md.block_at:
        return "BLOCK"
    if any(3 <= s <= 4 for s in sizes):
        sev = "WARN"
    if missing_frac >= md.warn_at:
        sev = "WARN"
    elif missing_frac >= md.info_at and sev == "OK":
        sev = "INFO"
    return sev


def _one_comparison(df, sk, outcome, group, family, label, config) -> PlanItem:
    n_subjects = int(df[sk].nunique())
    per = _per_subject(df, sk, outcome, group)
    levels = [lv for lv in per[group].dropna().unique()]
    samples = [per.loc[per[group] == lv, outcome].values for lv in levels]
    n_per_level = {str(lv): int(len(s)) for lv, s in zip(levels, samples)}
    n_total = int(sum(n_per_level.values()))
    missing_frac = 1.0 - (n_total / n_subjects) if n_subjects else 0.0
    test, reason = _choose_test(
        samples, len(levels), config.test_selection.mode,
        config.test_selection.normality_alpha)
    sev = _severity(n_per_level, missing_frac, config.missing_data)
    return PlanItem(outcome=outcome, grouping=label, family=family,
                    levels=[str(lv) for lv in levels],
                    n_per_level=n_per_level, n_total=n_total,
                    chosen_test=test, test_reason=reason,
                    missing_frac=missing_frac, severity=sev)


def build_plan(config, dataset) -> Plan:
    """Build the full analysis plan from a validated config + dataset."""
    df = dataset.data
    sk = dataset.subject_key
    cols = dataset.analysis_columns
    outcomes = resolve_outcomes(config, cols)

    rm = getattr(dataset, "repeated_measures", None)
    measures = set((rm or {}).get("measures") or [])

    plan = Plan(outcomes=outcomes,
                grouping_factors=list(config.grouping_factors),
                interactions=list(config.interactions))
    if not outcomes:
        plan.notes.append("No outcomes resolved - add columns to "
                          "outcomes.include or enable scored subscales.")

    fam_scope = config.multiplicity.scope

    def family_of(outcome, factor):
        if fam_scope == "global":
            return "all comparisons"
        if fam_scope == "per_outcome":
            return f"outcome: {outcome}"
        return f"factor: {factor}"          # per_grouping_factor (default)

    for factor in config.grouping_factors:
        if factor not in df.columns:
            plan.notes.append(f"grouping factor '{factor}' missing; skipped.")
            continue
        for outcome in outcomes:
            if outcome in measures:
                plan.items.append(PlanItem(
                    outcome=outcome, grouping=factor,
                    family=family_of(outcome, factor),
                    chosen_test="(blocked)", severity="BLOCK",
                    test_reason="within-subject repeated measure",
                    note="reshaped repeated measure - use within/mixed, "
                         "or collapse to one value per participant"))
                continue
            plan.items.append(_one_comparison(
                df, sk, outcome, factor, family_of(outcome, factor),
                factor, config))

    # Interactions A*B: compare across A within each level of B (and the
    # symmetric B within A), so cell/stratified contrasts are explicit.
    for inter in config.interactions:
        parts = [p.strip() for p in str(inter).split("*")]
        if len(parts) != 2 or any(p not in df.columns for p in parts):
            plan.notes.append(f"interaction '{inter}' not runnable; skipped.")
            continue
        a, b = parts
        for strat, across in ((b, a), (a, b)):
            for lv in sorted(df[strat].dropna().unique(), key=str):
                sub = df[df[strat] == lv]
                label = f"{across} within {strat}={lv}"
                for outcome in outcomes:
                    if outcome in measures:
                        continue
                    plan.items.append(_one_comparison(
                        sub, dataset.subject_key, outcome, across,
                        f"interaction: {inter}", label, config))
    return plan
