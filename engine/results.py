"""
Analysis result container and the session-wide multiplicity registry.

Every analysis returns an :class:`AnalysisResult`. Every p-value it
produces is registered with the active :class:`Session` so that, by
default, the final report shows raw AND multiplicity-corrected p-values
together. The user never has to remember to ask for correction - that
was the failure mode of the legacy opt-in flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from statsmodels.stats.multitest import multipletests


@dataclass
class AnalysisResult:
    name: str                       # e.g. "Between-subjects: cohort"
    test_used: str                  # the test actually reported
    reason: str                     # why that test was chosen
    table: pd.DataFrame             # numeric results
    p_value: float | None           # primary p-value (for multiplicity)
    effect: str = ""                # effect size + CI, formatted
    plain_summary: str = ""         # one sentence a non-statistician reads
    methods_sentence: str = ""      # APA-style fragment for a paper
    notes: list = field(default_factory=list)
    # The multiplicity family this result's p-value belongs to. The FDR
    # correction is applied WITHIN a family, never across heterogeneous
    # test types (see docs/DECISIONS.md #24). If empty, the test name is
    # used as the family so unannotated results are still never pooled
    # with a different test type.
    family: str = ""
    # Exactly what ``p_value`` represents - important for multi-coefficient
    # analyses where only one p-value enters the family (e.g. regression's
    # overall F-test) and the per-coefficient p-values are reported
    # separately in ``table``.
    p_value_role: str = ""
    # The outcome (dependent variable) and grouping factor, so a
    # configurable multiplicity scope can form families by outcome or by
    # grouping factor (see engine.config multiplicity.scope).
    outcome: str = ""
    grouping_factor: str = ""
    # Optional extra effect sizes / intervals computed but shown only when
    # the config asks for them (e.g. mean-difference CI, Cohen's d_av), so
    # the default output is unchanged. Keys: mean_diff, mean_diff_ci,
    # mean_diff_levels, cohens_d_av.
    extra_effects: dict = field(default_factory=dict)

    def __str__(self):
        return (f"[{self.name}] {self.test_used}\n"
                f"  why: {self.reason}\n"
                f"  {self.plain_summary}\n"
                f"  {self.effect}")


class Session:
    """Collects results across a run and applies family-wise correction."""

    def __init__(self, correction: str = "fdr_bh", alpha: float = 0.05,
                 scope=None):
        self.results: list[AnalysisResult] = []
        self.correction = correction          # fdr_bh|holm|bonferroni|none
        self.alpha = alpha
        # Optional callable(result) -> family key, used to scope the
        # correction by config (global / per_outcome / per_grouping_factor).
        # Default keeps the per-test-type scoping of DECISIONS #24.
        self.scope = scope

    def add(self, result: AnalysisResult) -> AnalysisResult:
        self.results.append(result)
        return result

    def _family_of(self, result) -> str:
        """The multiplicity family a result belongs to. A configured
        ``scope`` wins; otherwise the explicit family, else the test name,
        so heterogeneous test types are never pooled by default."""
        if self.scope is not None:
            try:
                key = self.scope(result)
                if key:
                    return str(key)
            except Exception:
                pass
        return result.family or result.test_used or "unspecified"

    def corrected_table(self) -> pd.DataFrame:
        """Raw and FDR-corrected p-values for every result that produced
        one. The correction is applied **within each family separately**
        (a regression's omnibus p is not pooled with a batch of t-tests),
        with the method named in the output. The ``family`` column makes
        the scoping explicit.
        """
        cols = ["family", "analysis", "test", "p_raw", "p_adjusted",
                "significant_adjusted"]
        rows = [(self._family_of(r), r.name, r.test_used, r.p_value)
                for r in self.results if r.p_value is not None]
        if not rows:
            return pd.DataFrame(columns=cols)
        base = pd.DataFrame(rows, columns=["family", "analysis", "test",
                                           "p_raw"])
        parts = []
        for _, grp in base.groupby("family", sort=False):
            g = grp.copy()
            if self.correction == "none":
                # No multiplicity correction requested: adjusted == raw,
                # significance judged on the raw p at alpha.
                g["p_adjusted"] = g["p_raw"].values
                g["significant_adjusted"] = g["p_raw"].values < self.alpha
            else:
                reject, p_adj, _, _ = multipletests(
                    grp["p_raw"].values, alpha=self.alpha,
                    method=self.correction)
                g["p_adjusted"] = p_adj
                g["significant_adjusted"] = reject
            parts.append(g)
        df = pd.concat(parts, ignore_index=True)[cols]
        df.attrs["correction_method"] = self.correction
        return df

    def families(self) -> dict:
        """Family name -> number of p-values corrected together in it.
        Used to make the scoped correction visible in the export."""
        out: dict = {}
        for r in self.results:
            if r.p_value is None:
                continue
            fam = self._family_of(r)
            out[fam] = out.get(fam, 0) + 1
        return out
