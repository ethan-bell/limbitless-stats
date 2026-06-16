"""
Tests for the de-identification guarantee, the integrity gate, and the
analysis paths. The PII tests are non-negotiable: they assert that
identifiers cannot reach an export under any path.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import load_dataset, check_integrity
from engine.analyses import (
    between_subjects, within_subjects, correlation,
    ancova, multiple_regression, mixed_design,
)
from engine.results import Session
from engine.export import export_results

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / \
    "example_study.xlsx"


@pytest.fixture(scope="module")
def ds():
    if not EXAMPLE.exists():
        sys.path.insert(0, str(EXAMPLE.parent))
        from make_example import make_example
        make_example(str(EXAMPLE))
    return load_dataset(EXAMPLE, subject_col="participant_id")


# ---- PII safety (non-negotiable) ------------------------------------

def test_identifier_is_stripped(ds):
    assert "participant_id" not in ds.data.columns
    assert ds.subject_key == "subject_key"
    assert ds.data["subject_key"].str.match(r"P\d{4}").all()


def test_pii_quarantined(ds):
    assert ds.quarantined.get("RecipientEmail") == "pii"
    assert "RecipientEmail" not in ds.data.columns


def test_free_text_quarantined(ds):
    assert ds.quarantined.get("other_comments") == "free_text"


def test_export_refuses_quarantined(ds):
    leaked = ds.data.copy()
    leaked["RecipientEmail"] = "x@y.z"
    ds2 = type(ds)(data=leaked, subject_key="subject_key",
                   quarantined={"RecipientEmail": "pii"})
    with pytest.raises(RuntimeError):
        ds2.export_safe()


def test_no_subject_column_fails():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    p = Path("/tmp/_nosubj.xlsx")
    df.to_excel(p, index=False)
    with pytest.raises(ValueError):
        load_dataset(p)


def test_already_deidentified_path():
    """A file with no identifier column loads via synthetic keys."""
    df = pd.DataFrame({"cohort": [1, 1, 2, 2, 2],
                       "score": [10, 12, 8, 9, 11]})
    p = Path("/tmp/_already_deid.xlsx")
    df.to_excel(p, index=False)
    ds = load_dataset(p, subject_col="__already_deidentified__")
    assert ds.n_subjects == 5
    # Cohort sizes survive (this is what was broken before).
    sizes = ds.data.groupby("cohort")["subject_key"].nunique()
    assert sizes[1] == 2 and sizes[2] == 3


def test_empty_id_column_refused():
    """A column declared as subject but empty must be refused, not
    collapsed to a single synthetic key (the bug exposed by the
    Redline file where 'ID' was empty)."""
    df = pd.DataFrame({"ID": [None] * 5,
                       "cohort": [1, 1, 2, 2, 2],
                       "score": [10, 12, 8, 9, 11]})
    p = Path("/tmp/_empty_id.xlsx")
    df.to_excel(p, index=False)
    with pytest.raises(ValueError, match="entirely empty"):
        load_dataset(p, subject_col="ID")


def test_constant_id_column_refused():
    """A subject column with only one unique value cannot identify
    participants and must be refused."""
    df = pd.DataFrame({"ID": ["X"] * 5,
                       "cohort": [1, 1, 2, 2, 2],
                       "score": [10, 12, 8, 9, 11]})
    p = Path("/tmp/_const_id.xlsx")
    df.to_excel(p, index=False)
    with pytest.raises(ValueError, match="unique value"):
        load_dataset(p, subject_col="ID")


# ---- Integrity gate --------------------------------------------------

def test_integrity_out_of_range_blocks(ds):
    rep = check_integrity(
        ds.data, ds.subject_key,
        likert_specs={"sus_1": (1, 5)},
    )
    # Synthetic SUS is within 1-5, so no blocking from this.
    bad = ds.data.copy()
    bad.loc[bad.index[0], "sus_1"] = 9
    rep2 = check_integrity(bad, ds.subject_key,
                           likert_specs={"sus_1": (1, 5)})
    assert any(f.severity == "BLOCKING" for f in rep2.findings)


def test_integrity_small_group_blocks(ds):
    small = ds.data.copy()
    # Force a tiny third cohort.
    small.loc[small.index[:2], "cohort"] = 99
    rep = check_integrity(small, ds.subject_key,
                          group_cols=["cohort"])
    assert any(f.severity == "BLOCKING" and "99" in f.message
               for f in rep.findings)


# ---- Analyses run and register p-values -----------------------------

def test_between_subjects(ds):
    r = between_subjects(ds, value="grip_strength", group="cohort")
    assert r.p_value is not None
    assert "Welch" in r.test_used or "Mann-Whitney" in r.test_used
    assert r.plain_summary


def test_within_subjects(ds):
    # Need long format for trial; build a tidy view from wide columns.
    long = _to_long_trials(ds)
    r = within_subjects(long, value="score", condition="trial",
                        level_a=1, level_b=3)
    assert r.p_value is not None
    assert r.table["n_pairs"].iloc[0] == ds.n_subjects


def test_correlation(ds):
    r = correlation(ds, x="age", y="grip_strength")
    assert r.p_value is not None
    assert "Pearson" in r.test_used or "Spearman" in r.test_used


def test_mixed_design_interaction(ds):
    long = _to_long_trials(ds)
    r = mixed_design(long, value="score", within="trial",
                     between="cohort")
    assert r.p_value is not None


def test_ancova(ds):
    r = ancova(ds, value="grip_strength", group="cohort",
               covariates=["age"])
    assert r.p_value is not None
    assert "ANCOVA" in r.test_used


def test_multiple_regression(ds):
    r = multiple_regression(ds, outcome="grip_strength",
                            predictors=["age", "cohort"])
    assert r.p_value is not None


def test_multiplicity_registry(ds):
    s = Session()
    s.add(between_subjects(ds, "grip_strength", "cohort"))
    s.add(correlation(ds, "age", "grip_strength"))
    tab = s.corrected_table()
    assert len(tab) == 2
    assert "p_adjusted" in tab.columns


def test_fdr_is_scoped_by_family_not_pooled():
    # Two different test types must each be their own FDR family - never
    # pooled into one correction. With one member each, adjusted == raw.
    import numpy as np
    s = Session()
    # forge two results with the same raw p but different families
    from engine.results import AnalysisResult
    empty = pd.DataFrame()
    s.add(AnalysisResult("A", "Welch t-test", "", empty, 0.04,
                         family="Between-group comparisons"))
    s.add(AnalysisResult("B", "OLS", "", empty, 0.04, family="Regression"))
    ct = s.corrected_table()
    assert set(ct["family"]) == {"Between-group comparisons", "Regression"}
    # each family has one p -> BH is a no-op within it
    assert (ct["p_adjusted"] == ct["p_raw"]).all()
    # if they had been POOLED (2 tests), BH would inflate to 0.04*2/1=0.08
    assert s.families() == {"Between-group comparisons": 1, "Regression": 1}


def test_export_one_of_each_appears_with_scoped_fdr(ds, tmp_path):
    # Run one of each analysis type; every one must land in the shared
    # store AND the export, with scoped FDR and serialized provenance.
    long = _to_long_trials(ds)
    s = Session()
    s.add(between_subjects(ds, value="grip_strength", group="cohort"))
    s.add(within_subjects(long, value="score", condition="trial",
                          level_a=1, level_b=3))
    s.add(mixed_design(long, value="score", within="trial",
                       between="cohort"))
    s.add(correlation(ds, x="age", y="grip_strength"))
    s.add(ancova(ds, value="grip_strength", group="cohort",
                 covariates=["age"]))
    s.add(multiple_regression(ds, outcome="grip_strength",
                              predictors=["age", "cohort"]))
    assert len(s.results) == 6                       # all in the shared store

    # FDR scoped by family, never pooling heterogeneous test types.
    ct = s.corrected_table()
    fams = set(ct["family"])
    assert {"Between-group comparisons", "Within-subject comparisons",
            "Correlations", "ANCOVA", "Regression"} <= fams
    assert {"family", "analysis", "p_raw", "p_adjusted"} <= set(ct.columns)
    assert ct["p_raw"].notna().all() and ct["p_adjusted"].notna().all()
    # Regression is alone in its family -> adjusted == raw (i.e. NOT pooled
    # with the other five tests, which would have changed it).
    reg_row = ct[ct["family"] == "Regression"]
    assert len(reg_row) == 1
    assert reg_row["p_adjusted"].iloc[0] == pytest.approx(
        reg_row["p_raw"].iloc[0])

    # Multi-coefficient: exactly one p enters the family; the rest reported.
    reg = next(r for r in s.results if r.family == "Regression")
    assert "F-test" in reg.p_value_role
    assert "p" in [str(c) for c in reg.table.columns] and len(reg.table) >= 2
    anc = next(r for r in s.results if r.family == "ANCOVA")
    assert "group effect" in anc.p_value_role

    # Export: every analysis serialized + model details + provenance.
    rep = check_integrity(ds.data, ds.subject_key)
    out = export_results(ds, s, rep, tmp_path / "out.xlsx")
    sheets = pd.ExcelFile(out).sheet_names
    assert "Model details" in sheets
    full = pd.read_excel(out, sheet_name="Full Results")
    blob = " ".join(str(x) for x in full.values.ravel())
    for r in s.results:
        assert r.name in blob                        # every result present
    assert "FDR family" in full.columns or "FDR family" in blob
    # Methods carries the assumption checks + which p enters the family.
    meth = pd.read_excel(out, sheet_name="Methods", header=None)
    mblob = " ".join(str(x) for x in meth.values.ravel())
    assert "overall model F-test" in mblob
    assert "Shapiro" in mblob or "normal" in mblob
    # Model details serializes the per-coefficient tables.
    md = pd.read_excel(out, sheet_name="Model details", header=None)
    mdblob = " ".join(str(x) for x in md.values.ravel())
    assert "Regression" in mdblob and "ANCOVA" in mdblob


def test_auto_compare_two_groups_not_duplicated():
    # A 2-level group factor has nothing to follow up: the comparison IS
    # the single pairwise contrast. It must be registered ONCE (not as an
    # omnibus that is then re-run as the identical pairwise, which would
    # double-count it in the FDR family).
    from engine.dataset import Dataset
    from engine import compare_across_groups
    df = pd.DataFrame({"subject_key": [f"P{i}" for i in range(1, 9)],
                       "cohort": [1, 1, 1, 1, 2, 2, 2, 2],
                       "score": [10, 11, 12, 13, 2, 3, 4, 5]})
    s = Session()
    compare_across_groups(Dataset(data=df, subject_key="subject_key"),
                          outcomes=["score"], group="cohort", session=s)
    assert len(s.results) == 1
    assert "omnibus" not in s.results[0].name
    assert len(s.corrected_table()) == 1


def test_auto_compare_three_groups_omnibus_plus_pairwise():
    # 3 levels: one omnibus + its pairwise follow-ups, none duplicated.
    from engine.dataset import Dataset
    from engine import compare_across_groups
    df = pd.DataFrame({"subject_key": [f"P{i}" for i in range(1, 13)],
                       "cohort": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
                       "score": [10, 11, 12, 13, 2, 3, 4, 5, 20, 21, 22, 23]})
    s = Session()
    compare_across_groups(Dataset(data=df, subject_key="subject_key"),
                          outcomes=["score"], group="cohort", session=s)
    names = [r.name for r in s.results]
    assert sum("(omnibus)" in n for n in names) == 1
    assert len([n for n in names if "(omnibus)" not in n]) == 3   # 3 pairs


def _reshaped_score_ds():
    """8 participants x 2 sides x 2 trials = 32-row long frame, tagged."""
    from engine import reshape
    from engine.dataset import Dataset
    wide = pd.DataFrame({
        "subject_key": [f"P{i}" for i in range(1, 9)],
        "cohort": [1, 1, 1, 1, 2, 2, 2, 2],
        "rightscore_trial1": [5, 6, 7, 8, 2, 3, 4, 5],
        "rightscore_trial2": [6, 8, 7, 9, 3, 4, 5, 7],
        "leftscore_trial1": [4, 5, 6, 7, 1, 2, 3, 4],
        "leftscore_trial2": [5, 5, 8, 6, 2, 4, 3, 5],
    })
    return reshape.reshape_to_long(
        Dataset(data=wide, subject_key="subject_key"),
        ["rightscore_trial1", "rightscore_trial2",
         "leftscore_trial1", "leftscore_trial2"])


def test_auto_compare_blocks_repeated_measure_with_message():
    # A reshaped within-subject measure must NOT silently vanish from a
    # between-groups sweep: no result, but a clear message.
    from engine import compare_across_groups
    ds = _reshaped_score_ds()
    assert len(ds.data) == 32
    s = Session()
    msgs = []
    compare_across_groups(ds, outcomes=["score"], group="cohort",
                          session=s, messages=msgs)            # collapse off
    assert len(s.results) == 0
    assert len(msgs) == 1 and msgs[0]["blocked"]
    assert "score" in msgs[0]["message"]
    assert "pseudoreplicate" in msgs[0]["message"]


def test_auto_compare_collapse_is_participant_level():
    # Opt-in collapse: tested at the PARTICIPANT level. Reported n must be
    # the participant count (8), never the long-frame row count (32).
    from engine import compare_across_groups
    ds = _reshaped_score_ds()
    s = Session()
    msgs = []
    compare_across_groups(ds, outcomes=["score"], group="cohort",
                          session=s, collapse_repeated=True, messages=msgs)
    assert len(s.results) == 1
    r = s.results[0]
    assert "score_mean" in r.name                              # labelled collapsed
    assert int(r.table["n_participants"].sum()) == 8           # 8, not 32
    assert ds.n_subjects == 8


def test_within_only_design_label():
    # Group x repeated factor with NO group factor reads "Within-subject
    # design", not "Mixed design".
    from engine.analyses import mixed_design
    ds = _reshaped_score_ds()
    r = mixed_design(ds, "score", within="trial", between=None)
    assert r.name.startswith("Within-subject design")
    assert "Mixed design" not in r.name


def test_export_roundtrip(ds, tmp_path):
    s = Session()
    s.add(between_subjects(ds, "grip_strength", "cohort"))
    rep = check_integrity(ds.data, ds.subject_key)
    out = export_results(ds, s, rep, tmp_path / "out.xlsx")
    assert out.exists()
    sheets = pd.ExcelFile(out).sheet_names
    # Layered structure: a reader gets the answer before the audit trail.
    assert sheets == ["Findings Brief", "Headline Findings",
                      "Full Results", "Methods", "Provenance"]


def test_determinism(ds):
    r1 = between_subjects(ds, "grip_strength", "cohort")
    r2 = between_subjects(ds, "grip_strength", "cohort")
    assert r1.p_value == r2.p_value
    assert r1.effect == r2.effect


# ---- helper ----------------------------------------------------------

def _to_long_trials(ds):
    """Reshape the wide synthetic data to long trial format, preserving
    the de-identified key, for within/mixed tests."""
    df = ds.data
    sk = ds.subject_key
    score_cols = [c for c in df.columns if "score_trial" in c]
    long = df.melt(id_vars=[sk, "cohort", "gender", "age"],
                   value_vars=score_cols,
                   var_name="cond", value_name="score").dropna()
    long["trial"] = long["cond"].str.extract(r"trial(\d)").astype(int)
    long["side"] = long["cond"].str.extract(r"(right|left)")
    from engine.dataset import Dataset
    return Dataset(data=long.drop(columns=["cond"]),
                   subject_key=sk, quarantined=ds.quarantined,
                   source_hash=ds.source_hash,
                   source_name=ds.source_name)
