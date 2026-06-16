"""
Headless, config-driven runner for the analysis engine.

    python -m engine.run --config config.yaml --input study.xlsx --out results.xlsx
    python -m engine.run --config config.yaml --input study.xlsx --dry-run

``--dry-run`` builds and prints the analysis plan (outcomes × groupings ×
chosen test) WITHOUT running anything or writing a file, so coverage can
be verified up front. A full run ingests → scores recognized scales →
validates the config against the data → executes each grouping factor's
family of comparisons → writes the workbook, with the fully-resolved
config echoed into the Provenance sheet.

The statistics are unchanged: this only decides *what* runs and *how the
workbook is laid out*. The same comparison code (engine.pipelines /
engine.analyses) and the same defaults produce identical numbers.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .config import EngineConfig, validate
from .dataset import load_dataset
from .integrity import check_integrity
from .plan import build_plan
from .results import Session
from .pipelines import compare_across_groups
from .export import export_results


def _ordered_items(avail, prefix, n):
    """Return [prefix1..prefixN] resolved from available columns (any
    formatting), or None if the full set is not present."""
    found = {}
    pat = re.compile(rf"(?i)^{prefix}[ _]?0*(\d+)$")
    for c in avail:
        m = pat.match(str(c))
        if m:
            found[int(m.group(1))] = c
    return ([found[i] for i in range(1, n + 1)]
            if all(i in found for i in range(1, n + 1)) else None)


def autoscore(dataset) -> list:
    """Score recognized built-in scales whose items are fully present,
    adding subscale columns to the dataset. Best-effort: a partial scale
    is skipped, not fatal. Returns the names of the columns added."""
    from . import instruments
    avail = list(dataset.analysis_columns)
    added: list = []

    def _apply(inst, cols):
        try:
            res = instruments.score_instrument(inst, dataset.data, cols)
            for c in res.columns:
                dataset.data[c] = res[c].values
                added.append(c)
        except Exception:
            pass

    sus = _ordered_items(avail, "sus", 10)
    if sus:
        _apply("sus", sus)
    guess = _ordered_items(avail, "guess", 55)
    if guess:
        _apply("guess55", guess)
    spgq = [c for c in avail if str(c).lower().startswith("spgq_")]
    if spgq:
        _apply("spgq", spgq)
    return added


def _scope_fn(config):
    s = config.multiplicity.scope
    if s == "global":
        return lambda r: "all comparisons"
    if s == "per_outcome":
        return lambda r: f"outcome: {r.outcome or r.name}"
    # per_grouping_factor (default)
    return lambda r: (f"factor: {r.grouping_factor}" if r.grouping_factor
                      else (r.family or r.test_used))


def run(config: EngineConfig, input_path, subject_col=None, out_path=None,
        dry_run=False):
    """Execute (or, with ``dry_run``, just plan) a config-driven run.
    Returns the Plan on a dry run, or the output Path on a full run."""
    ds = load_dataset(input_path, subject_col=subject_col
                      or "__already_deidentified__")
    autoscore(ds)
    validate(config, ds.analysis_columns, ds)
    plan = build_plan(config, ds)
    if dry_run:
        return plan

    sess = Session(correction=config.multiplicity.method,
                   alpha=config.test_selection.normality_alpha,
                   scope=_scope_fn(config))
    threshold = (config.pairwise.threshold
                 if config.pairwise.gate == "omnibus_p_below" else 1.0)
    messages: list = []
    for factor in config.grouping_factors:
        compare_across_groups(ds, outcomes=plan.outcomes, group=factor,
                              session=sess, pairwise_threshold=threshold,
                              messages=messages)
    # Interactions: stratified sweeps (A within each level of B, and vice
    # versa), so cell contrasts are produced as their own comparisons.
    for inter in config.interactions:
        parts = [p.strip() for p in str(inter).split("*")]
        if len(parts) != 2 or any(p not in ds.data.columns for p in parts):
            continue
        a, b = parts
        inter_label = f"{a}*{b}"
        original = ds.data
        try:
            for strat, across in ((b, a), (a, b)):
                for lv in sorted(ds.data[strat].dropna().unique(), key=str):
                    ds.data = original[original[strat] == lv]
                    before = len(sess.results)
                    compare_across_groups(
                        ds, outcomes=plan.outcomes, group=across,
                        session=sess, pairwise_threshold=threshold,
                        messages=messages)
                    # Stratified cell contrasts are DISTINCT comparisons
                    # (a subset of the data), but the comparison code names
                    # them like the main-effect test and tags the same
                    # grouping factor. Relabel them by their stratum and
                    # move them into the interaction's own FDR family, so
                    # they neither collide with - nor double-count in - the
                    # main factor's comparisons.
                    for r in sess.results[before:]:
                        r.name = f"{r.name} | within {strat}={lv}"
                        r.grouping_factor = inter_label
                        r.family = f"interaction: {inter_label}"
        finally:
            ds.data = original

    rep = check_integrity(ds.data, ds.subject_key,
                          group_cols=config.grouping_factors)
    out = Path(out_path or "results/analysis_results.xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)
    return export_results(ds, sess, rep, out, config=config)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="engine.run",
        description="Config-driven statistical analysis runner.")
    ap.add_argument("--config", required=True, help="config.yaml / .json")
    ap.add_argument("--input", required=True, help="wide-format .xlsx/.csv")
    ap.add_argument("--subject-col", default=None,
                    help="participant-id column (default: auto/de-identified)")
    ap.add_argument("--out", default="results/analysis_results.xlsx")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the analysis plan and exit without running")
    args = ap.parse_args(argv)

    config = EngineConfig.from_file(args.config)
    if args.dry_run:
        plan = run(config, args.input, subject_col=args.subject_col,
                   dry_run=True)
        print(plan.as_text())
        return 0
    out = run(config, args.input, subject_col=args.subject_col,
              out_path=args.out)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
