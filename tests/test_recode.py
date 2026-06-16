"""
Tests for the text-label -> number recoding safety net.

The guarantees asserted here mirror the project's conservatism stance:
  * text-coded columns are detected, numeric ones are left alone;
  * the validated 5-point agree scale is seeded, unknown labels are
    NOT guessed (proposed as None);
  * a confirmed mapping converts labels to exactly the right numbers,
    such that scoring matches the numeric path;
  * an incomplete mapping is REFUSED, never silently coerced to NaN.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import recode, scoring


AGREE = ["Strongly disagree", "Somewhat disagree",
         "Neither agree nor disagree", "Somewhat agree", "Strongly agree"]


def test_is_text_coded_detects_words_not_numbers():
    text = pd.Series(["Strongly agree", "Somewhat agree", "Strongly agree"])
    nums = pd.Series([5, 4, 5])
    nums_as_str = pd.Series(["5", "4", "5"])       # numeric strings are fine
    assert recode.is_text_coded(text)
    assert not recode.is_text_coded(nums)
    assert not recode.is_text_coded(nums_as_str)


def test_is_text_coded_ignores_stray_token():
    # Predominantly numeric with one stray label -> NOT the recoder's job.
    s = pd.Series([1, 2, 3, 4, 5, "N/A"])
    assert not recode.is_text_coded(s)


def test_detect_text_columns():
    df = pd.DataFrame({
        "sus_1": ["Strongly agree", "Somewhat disagree"],
        "age": [34, 51],
    })
    assert recode.detect_text_columns(df, ["sus_1", "age"]) == ["sus_1"]


def test_propose_mapping_seeds_known_leaves_unknown():
    labels = AGREE + ["Mostly true"]            # last one is not seeded
    proposed = recode.propose_mapping(labels)
    assert proposed["Strongly disagree"] == 1
    assert proposed["Neither agree nor disagree"] == 3
    assert proposed["Strongly agree"] == 5
    assert proposed["Mostly true"] is None       # never guessed


def test_propose_mapping_is_formatting_tolerant():
    # Case and extra spaces must still match the seed.
    proposed = recode.propose_mapping(["STRONGLY agree", "strongly   Disagree"])
    assert proposed["STRONGLY agree"] == 5
    assert proposed["strongly   Disagree"] == 1


def test_apply_recode_then_sus_matches_numeric_path():
    # A text-coded SUS row recoded via the seeded mapping must score
    # identically to the same answers entered as numbers.
    # Odd items "Strongly agree"(5), even items "Strongly disagree"(1)
    # -> the classic perfect SUS = 100.
    text_row = {f"sus_{i}": ("Strongly agree" if i % 2 == 1
                             else "Strongly disagree") for i in range(1, 11)}
    df_text = pd.DataFrame([text_row])
    cols = [f"sus_{i}" for i in range(1, 11)]

    mapping = recode.propose_mapping(recode.distinct_labels(df_text, cols))
    assert all(v is not None for v in mapping.values())   # fully seeded
    df_num = recode.apply_recode(df_text, cols, mapping)

    via_recode = scoring.score_sus(df_num, cols)
    direct = scoring.score_sus(
        pd.DataFrame([{f"sus_{i}": (5 if i % 2 == 1 else 1)
                       for i in range(1, 11)}]), cols)
    assert via_recode.iloc[0] == pytest.approx(direct.iloc[0]) == pytest.approx(100.0)


def test_apply_recode_refuses_unmapped_label():
    df = pd.DataFrame({"q1": ["Strongly agree", "Mostly true"]})
    # Mapping covers only the seeded label; "Mostly true" is unmapped.
    mapping = {"Strongly agree": 5}
    assert recode.unmapped_labels(df, ["q1"], mapping) == ["Mostly true"]
    with pytest.raises(ValueError) as e:
        recode.apply_recode(df, ["q1"], mapping)
    assert "Mostly true" in str(e.value)


def test_apply_recode_preserves_blanks():
    df = pd.DataFrame({"q1": ["Strongly agree", None, "Somewhat agree"]})
    mapping = {"Strongly agree": 5, "Somewhat agree": 4}
    out = recode.apply_recode(df, ["q1"], mapping)
    assert out["q1"].iloc[0] == 5
    assert pd.isna(out["q1"].iloc[1])
    assert out["q1"].iloc[2] == 4
