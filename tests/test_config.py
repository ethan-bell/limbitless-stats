"""
Tests for the config-driven runner: config loading/validation, the plan
builder's outcome resolution (raw-item exclusion + arbitrary-continuous
include), grouping families, and the headless run's sheet/provenance
output. The statistics are unchanged - these assert the *plumbing*.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.config import EngineConfig, validate, ConfigError
from engine.plan import (resolve_outcomes, is_raw_item, is_scored_subscale)
from engine.dataset import Dataset
from engine.results import Session, AnalysisResult
from engine import run as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realdata import find_data_file

REDLINE = find_data_file("Final_Redline_Analysis_Input.xlsx")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / \
    "example_study.xlsx"


@pytest.fixture(scope="module", autouse=True)
def _ensure_example():
    if not EXAMPLE.exists():
        sys.path.insert(0, str(EXAMPLE.parent))
        from make_example import make_example
        make_example(str(EXAMPLE))


# ---- raw item vs scored subscale ------------------------------------

def test_raw_item_vs_subscale_detection():
    assert is_raw_item("guess_51") and is_raw_item("sus_1")
    assert is_raw_item("spgq_e1") and is_raw_item("guess_55")
    assert not is_raw_item("guess_overall") and not is_raw_item("sus_score")
    assert is_scored_subscale("guess_overall")
    assert is_scored_subscale("spgq_empathy") and is_scored_subscale("sus_score")
    assert not is_scored_subscale("guess_51")        # the leak, now blocked


def test_resolve_outcomes_excludes_raw_includes_arbitrary():
    cols = ["Cohort", "Gender", "Score", "guess_51", "guess_overall",
            "spgq_empathy", "sus_1", "sus_score", "age"]
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["Cohort"],
        "outcomes": {"include": ["Score"], "exclude": ["guess_51"]}})
    out = resolve_outcomes(cfg, cols)
    assert "Score" in out                            # arbitrary continuous in
    assert {"guess_overall", "spgq_empathy", "sus_score"} <= set(out)
    assert "guess_51" not in out                     # excluded + raw
    assert "sus_1" not in out                        # raw never auto-promoted
    assert "Cohort" not in out                       # factor isn't an outcome


def test_include_forces_raw_but_exclude_wins():
    cols = ["Cohort", "guess_51"]
    forced = EngineConfig.from_dict({
        "grouping_factors": ["Cohort"],
        "outcomes": {"include": ["guess_51"]}})
    assert "guess_51" in resolve_outcomes(forced, cols)   # explicit include
    both = EngineConfig.from_dict({
        "grouping_factors": ["Cohort"],
        "outcomes": {"include": ["guess_51"], "exclude": ["guess_51"]}})
    assert "guess_51" not in resolve_outcomes(both, cols)  # exclude wins


# ---- validation -----------------------------------------------------

def test_validate_collects_all_problems():
    cols = ["Cohort", "age"]
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["Nope"],
        "outcomes": {"include": ["alsoNope"]},
        "effect_size": "bogus"})
    with pytest.raises(ConfigError) as e:
        validate(cfg, cols)
    probs = " ".join(e.value.problems)
    assert "Nope" in probs and "alsoNope" in probs and "effect_size" in probs


def test_validate_factor_needs_two_levels():
    df = pd.DataFrame({"subject_key": ["P1", "P2", "P3"],
                       "grp": [1, 1, 1], "y": [1, 2, 3]})
    ds = Dataset(data=df, subject_key="subject_key")
    cfg = EngineConfig.from_dict({"grouping_factors": ["grp"]})
    with pytest.raises(ConfigError) as e:
        validate(cfg, ds.analysis_columns, ds)
    assert any("level" in p for p in e.value.problems)


def test_validate_incomplete_scale_map():
    cols = ["sus_1", "sus_2", "Cohort"]
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["Cohort"],
        "scales": {"SUS": {"items": ["sus_1", "sus_2", "sus_missing"]}}})
    with pytest.raises(ConfigError) as e:
        validate(cfg, cols)
    assert any("sus_missing" in p for p in e.value.problems)


def test_unknown_top_level_key_rejected():
    with pytest.raises(ConfigError):
        EngineConfig.from_dict({"grouping_factors": ["X"], "typo_key": 1})


# ---- loading --------------------------------------------------------

def test_yaml_and_json_load(tmp_path):
    yp = tmp_path / "c.yaml"
    yp.write_text("grouping_factors: [Cohort]\n"
                  "multiplicity:\n  method: holm\n")
    cfg = EngineConfig.from_file(yp)
    assert cfg.grouping_factors == ["Cohort"]
    assert cfg.multiplicity.method == "holm"
    jp = tmp_path / "c.json"
    jp.write_text(json.dumps({"grouping_factors": ["Cohort"],
                              "multiplicity": {"method": "bonferroni"}}))
    assert EngineConfig.from_file(jp).multiplicity.method == "bonferroni"


def test_shipped_configs_parse():
    root = Path(__file__).resolve().parents[1]
    EngineConfig.from_file(root / "config.yaml")
    EngineConfig.from_file(root / "configs" / "redline.yaml")


# ---- multiplicity method + scope ------------------------------------

def test_multiplicity_method_none_is_uncorrected():
    s = Session(correction="none")
    empty = pd.DataFrame()
    s.add(AnalysisResult("A", "Welch t-test", "", empty, 0.02,
                         family="F"))
    s.add(AnalysisResult("B", "Welch t-test", "", empty, 0.03, family="F"))
    ct = s.corrected_table()
    assert (ct["p_adjusted"] == ct["p_raw"]).all()


def test_multiplicity_scope_callable_groups_by_factor():
    s = Session(correction="fdr_bh",
                scope=lambda r: f"factor: {r.grouping_factor}")
    empty = pd.DataFrame()
    s.add(AnalysisResult("a", "Welch t-test", "", empty, 0.01,
                         grouping_factor="Cohort"))
    s.add(AnalysisResult("b", "Welch t-test", "", empty, 0.04,
                         grouping_factor="Gender"))
    assert s.families() == {"factor: Cohort": 1, "factor: Gender": 1}


# ---- dry run + full run on the example ------------------------------

def test_dry_run_plan():
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["cohort", "gender"],
        "outcomes": {"include": ["grip_strength"]}})
    plan = R.run(cfg, EXAMPLE, subject_col="participant_id", dry_run=True)
    assert "grip_strength" in plan.outcomes and "sus_score" in plan.outcomes
    assert "sus_1" not in plan.outcomes
    assert {it.family for it in plan.items} == {"factor: cohort",
                                                "factor: gender"}
    assert all(it.chosen_test for it in plan.items)
    assert "ANALYSIS PLAN" in plan.as_text()


def test_full_run_sheets_and_provenance(tmp_path):
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["cohort", "gender"],
        "outcomes": {"include": ["grip_strength"]}})
    out = R.run(cfg, EXAMPLE, subject_col="participant_id",
                out_path=tmp_path / "o.xlsx")
    assert pd.ExcelFile(out).sheet_names == [
        "Findings Brief", "Headline Findings", "Full Results",
        "Methods", "Provenance"]
    prov = pd.read_excel(out, sheet_name="Provenance", header=None)
    blob = " ".join(str(x) for x in prov.values.ravel())
    assert "config.grouping_factors" in blob and "per_grouping_factor" in blob
    full = pd.read_excel(out, sheet_name="Full Results")
    fams = set(str(x) for x in full["FDR family"].dropna())
    assert any("factor:" in f for f in fams)            # scoped by factor


def test_default_config_matches_legacy_workbook(tmp_path):
    # Backward-compat guard: exporting with the DEFAULT config must
    # produce the same sheets and the same Full Results as the old
    # config-less path (the math/layout are unchanged by default).
    from engine.dataset import load_dataset
    from engine.analyses import between_subjects
    from engine.integrity import check_integrity
    from engine.export import export_results
    ds = load_dataset(EXAMPLE, subject_col="participant_id")
    rep = check_integrity(ds.data, ds.subject_key)
    s1 = Session(); s1.add(between_subjects(ds, "grip_strength", "cohort"))
    s2 = Session(); s2.add(between_subjects(ds, "grip_strength", "cohort"))
    legacy = export_results(ds, s1, rep, tmp_path / "legacy.xlsx")
    default = export_results(ds, s2, rep, tmp_path / "default.xlsx",
                             config=EngineConfig())
    assert (pd.ExcelFile(legacy).sheet_names
            == pd.ExcelFile(default).sheet_names)
    fa = pd.read_excel(legacy, sheet_name="Full Results")
    fb = pd.read_excel(default, sheet_name="Full Results")
    pd.testing.assert_frame_equal(fa, fb)


def test_interactions_no_duplicate_or_double_count(tmp_path):
    # A 2-level factor's comparison is emitted once; interaction
    # (stratified) cell contrasts are DISTINCT and live in their own FDR
    # family, so the main between-group families are not double-counted.
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["cohort", "gender"],
        "interactions": ["cohort*gender"],
        "outcomes": {"include": ["grip_strength"]},
        "multiplicity": {"scope": "per_grouping_factor"}})
    out = R.run(cfg, EXAMPLE, subject_col="participant_id",
                out_path=tmp_path / "ix.xlsx")
    full = pd.read_excel(out, sheet_name="Full Results")
    names = list(full["Outcome / comparison"])
    assert len(names) == len(set(names))                  # no duplicates
    fams = full["FDR family"].value_counts().to_dict()
    # 2 outcomes x 2 levels = 2 main comparisons per factor, NOT 6.
    assert fams.get("factor: gender") == 2
    assert fams.get("factor: cohort") == 2
    # the 8 stratified cell contrasts are isolated in the interaction family
    assert fams.get("factor: cohort*gender") == 8


def _four_cohort_xlsx(tmp_path):
    import numpy as np
    rng = np.random.default_rng(0)
    rows = []
    for c in (1, 2, 3, 4):
        for i in range(8):
            rows.append({"participant_id": f"P{c}_{i}", "cohort": c,
                         "Score": 1000 * c + float(rng.normal(0, 50))})
    p = tmp_path / "four.xlsx"
    pd.DataFrame(rows).to_excel(p, index=False)
    return p


def test_included_outcome_runs_across_multilevel_factor_with_pairwise(tmp_path):
    # An included continuous outcome (like Score) is run across a 4-level
    # factor as omnibus + all 6 pairwise contrasts.
    src = _four_cohort_xlsx(tmp_path)
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["cohort"],
        "outcomes": {"include": ["Score"]},
        "pairwise": {"gate": "always"}})           # all pairwise, unconditional
    out = R.run(cfg, src, subject_col="participant_id",
                out_path=tmp_path / "o.xlsx")
    full = pd.read_excel(out, sheet_name="Full Results")
    score = [str(n) for n in full["Outcome / comparison"]
             if str(n).startswith("Score")]
    assert any("(omnibus)" in n for n in score)             # omnibus present
    pairwise = [n for n in score if "(omnibus)" not in n]
    assert len(pairwise) == 6                                # C(4,2) = 6


@pytest.mark.skipif(REDLINE is None,
                    reason="Final_Redline_Analysis_Input.xlsx not found")
def test_redline_score_across_cohort_omnibus_plus_six_pairwise(tmp_path):
    # The user's exact scenario: Score across the 4-level Cohort produces
    # the omnibus + all 6 pairwise (its omnibus is significant, so the
    # default omnibus_p_below gate runs them); guess_51 stays excluded.
    cfg = EngineConfig.from_file(
        Path(__file__).resolve().parents[1] / "configs" / "redline.yaml")
    out = R.run(cfg, REDLINE, subject_col="__already_deidentified__",
                out_path=tmp_path / "rl.xlsx")
    full = pd.read_excel(out, sheet_name="Full Results")
    names = [str(n) for n in full["Outcome / comparison"]]
    assert not any("guess_51" in n for n in names)          # excluded
    main = [n for n in names if n.startswith("Score") and "Cohort" in n
            and "within" not in n]                          # main effect only
    assert any("(omnibus)" in n for n in main)
    assert len([n for n in main if "(omnibus)" not in n]) == 6


def test_output_sheet_subset(tmp_path):
    cfg = EngineConfig.from_dict({
        "grouping_factors": ["cohort"],
        "output": {"sheets": ["Full Results", "Provenance"]}})
    out = R.run(cfg, EXAMPLE, subject_col="participant_id",
                out_path=tmp_path / "o2.xlsx")
    assert pd.ExcelFile(out).sheet_names == ["Full Results", "Provenance"]
