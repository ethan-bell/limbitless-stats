"""
Tests for the multi-factor wide->long reshape.

Covers the brief's three acceptance tests (real multigesture file,
generalization to differently-named factors, the survey-item trap) plus
the app-integration guarantees: the reshaped Dataset is tagged so the
between-subjects path refuses its measures, while within/mixed still run.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import reshape
from engine.dataset import Dataset
from engine.analyses import between_subjects, within_subjects
from realdata import find_data_file


MG = find_data_file("r_multigesture.xlsx")
needs_mg = pytest.mark.skipif(
    MG is None, reason="r_multigesture.xlsx not found (set LIMBITLESS_DATA_DIR)")

SEL = ["rightscore_trial1", "rightscore_trial2", "rightscore_trial3",
       "leftscore_trial1", "leftscore_trial2", "leftscore_trial3",
       "rightgrip_trial1", "leftgrip_trial1",
       "rightgrip_trial2", "leftgrip_trial2"]


def _mg():
    d = pd.read_excel(MG, sheet_name="Sheet for R")
    return d, [c for c in SEL if c in d.columns]


# ---- Test 1: real multigesture file ---------------------------------

@needs_mg
def test_multigesture_proposal():
    d, sel = _mg()
    p = reshape.propose_reshape(d, sel)
    assert p["factors"] == ["side", "trial"]
    assert p["factor_levels"]["side"] == ["left", "right"]
    assert [int(x) for x in p["factor_levels"]["trial"]] == [1, 2, 3]
    assert p["measures"] == ["grip", "score"]
    assert p["expected_rows"] == 324
    # exactly one warning, about grip being unbalanced on trial
    assert len(p["warnings"]) == 1
    assert "grip" in p["warnings"][0] and "Unbalanced" in p["warnings"][0]
    # propose mutates nothing
    assert d.shape == (54, d.shape[1])
    assert list(d.columns)  # untouched


@needs_mg
def test_multigesture_applied():
    d, sel = _mg()
    out = reshape.apply_reshape(d, sel)
    assert out.shape[0] == 324
    for c in ("side", "trial", "grip", "score"):
        assert c in out.columns
    # survey items ride along as id columns
    for pfx in ("nasatlx_", "sus_", "handedness_"):
        assert any(str(c).startswith(pfx) for c in out.columns)
    # grip is blank wherever trial == 3 (never fabricated)
    assert out.loc[out["trial"] == 3, "grip"].isna().all()
    # no participant dropped: a fully-covered cell holds one row per
    # original participant-row. participant_id has a duplicate in this
    # file (53 unique of 54), so keying on it would lose a row -> 318;
    # keeping all 54 proves the positional-rowid keying works.
    assert len(out[(out["side"] == "right") & (out["trial"] == 1)]) == 54
    # tag
    tag = out.attrs["reshape"]
    assert tag["within_factors"] == ["side", "trial"]
    assert "grip" in tag["measures"] and "score" in tag["measures"]


# ---- Test 2: generalization to differently-named factors ------------

def test_generalization_default_factors():
    # condition (with/without) + time are now in DEFAULT_FACTORS, so a
    # differently-named project reshapes with NO custom config; measures
    # stay fully general (any residual stem).
    df = pd.DataFrame({
        "participant_id": [1, 2, 3, 4],
        "with_accuracy_time1": [1, 2, 3, 4],
        "with_accuracy_time2": [2, 3, 4, 5],
        "without_rt_time1": [5, 6, 7, 8],
        "without_rt_time2": [6, 7, 8, 9],
    })
    sel = [c for c in df.columns if c != "participant_id"]
    p = reshape.propose_reshape(df, sel)               # defaults only
    assert set(p["factors"]) == {"condition", "time"}
    assert set(p["measures"]) == {"accuracy", "rt"}
    out = reshape.apply_reshape(df, sel)
    for c in ("condition", "time", "accuracy", "rt"):
        assert c in out.columns
    assert set(out["condition"].unique()) == {"with", "without"}


def test_default_factors_do_not_misread_substrings():
    # "width" must not be read as condition "with"; phase/hand compose.
    assert reshape.parse_column("width_trial1")[1] == {"trial": 1}
    measure, facs = reshape.parse_column("pre_dominant_grip_run2")
    assert measure == "grip"
    assert facs == {"phase": "pre", "hand": "dominant", "run": 2}


def test_generalization_custom_factors():
    factors = reshape.DEFAULT_FACTORS + [
        ("condition", "categorical", r"(without|with)")]
    df = pd.DataFrame({
        "participant_id": [1, 2, 3, 4],
        "with_accuracy_time1": [1, 2, 3, 4],
        "with_accuracy_time2": [2, 3, 4, 5],
        "without_accuracy_time1": [5, 6, 7, 8],
        "without_accuracy_time2": [6, 7, 8, 9],
        "with_rt_time1": [10, 11, 12, 13],
        "with_rt_time2": [11, 12, 13, 14],
        "without_rt_time1": [20, 21, 22, 23],
        "without_rt_time2": [21, 22, 23, 24],
    })
    sel = [c for c in df.columns if c != "participant_id"]
    p = reshape.propose_reshape(df, sel, factors=factors)
    assert set(p["factors"]) == {"condition", "time"}
    assert set(p["measures"]) == {"accuracy", "rt"}
    out = reshape.apply_reshape(df, sel, factors=factors)
    for c in ("condition", "time", "accuracy", "rt"):
        assert c in out.columns
    # 4 participants x 2 conditions x 2 times = 16 rows
    assert len(out) == 16
    assert set(out["condition"].unique()) == {"with", "without"}


# ---- Test 3: the survey-item trap -----------------------------------

@needs_mg
def test_survey_items_left_untouched():
    d, sel = _mg()                       # only the trial columns selected
    out = reshape.apply_reshape(d, sel)
    survey = [c for c in d.columns
              if re.match(r"(nasatlx|sus|handedness)_\d+$", str(c))]
    assert survey, "fixture should contain survey items"
    tag = out.attrs["reshape"]
    for c in survey:
        assert c in out.columns                      # present
        assert c not in tag["within_factors"]        # not a factor
        assert c not in tag["measures"]              # not a measure


# ---- App integration: tag + between-groups guard + within -----------

def _wide_ds():
    wide = pd.DataFrame({
        "subject_key": [f"P{i}" for i in range(1, 7)],
        "cohort": [1, 1, 1, 2, 2, 2],
        "rightscore_trial1": [5, 6, 7, 2, 3, 4],
        "rightscore_trial2": [6, 8, 7, 4, 3, 6],
        "leftscore_trial1": [4, 5, 6, 1, 2, 3],
        "leftscore_trial2": [5, 5, 8, 1, 4, 2],
    })
    return Dataset(data=wide, subject_key="subject_key")


_RS_COLS = ["rightscore_trial1", "rightscore_trial2",
            "leftscore_trial1", "leftscore_trial2"]


def test_reshape_to_long_tags_dataset():
    new = reshape.reshape_to_long(_wide_ds(), _RS_COLS)
    assert new.repeated_measures["measures"] == ["score"]
    assert set(new.repeated_measures["factors"]) == {"side", "trial"}
    assert new.n_subjects == 6
    assert len(new.data) == 6 * 2 * 2          # participants x side x trial


def test_between_subjects_refuses_reshaped_measure():
    new = reshape.reshape_to_long(_wide_ds(), _RS_COLS)
    with pytest.raises(ValueError) as e:
        between_subjects(new, value="score", group="cohort")
    msg = str(e.value).lower()
    assert "repeated-measures" in msg and "within" in msg


def test_within_subjects_runs_on_reshaped_side():
    new = reshape.reshape_to_long(_wide_ds(), _RS_COLS)
    r = within_subjects(new, value="score", condition="side",
                        level_a="left", level_b="right")
    assert r.table["n_pairs"].iloc[0] == 6


def test_reshape_to_long_refuses_columns_without_a_factor():
    # Two columns that share no detectable repeated factor cannot reshape.
    df = pd.DataFrame({"subject_key": ["P1", "P2", "P3"],
                       "alpha": [1, 2, 3], "beta": [4, 5, 6]})
    ds = Dataset(data=df, subject_key="subject_key")
    with pytest.raises(ValueError):
        reshape.reshape_to_long(ds, ["alpha", "beta"])
