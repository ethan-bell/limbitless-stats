"""
Tests for column-name resolution.

The most important test here is test_does_not_guess_synonyms: the
resolver must REFUSE to silently map 'grip' to 'grip_strength'. Silent
semantic substitution is how the wrong variable gets analyzed.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.columns import resolve, canon, ColumnNotFound, build_index

COLS = ["participant_id", "Grip Strength", "cohort",
        "rightscore_trial1", "age", "SUS_1"]


@pytest.mark.parametrize("query,expected", [
    ("Grip Strength", "Grip Strength"),     # exact
    ("grip_strength", "Grip Strength"),     # underscores
    ("gripstrength", "Grip Strength"),      # no separators
    ("GRIPSTRENGTH", "Grip Strength"),      # case
    ("grip-strength", "Grip Strength"),     # hyphen
    ("  Grip  Strength ", "Grip Strength"), # whitespace
    ("sus_1", "SUS_1"),                     # case on a different col
    ("RightScoreTrial1", "rightscore_trial1"),
])
def test_formatting_variation_resolves(query, expected):
    assert resolve(query, COLS) == expected


def test_does_not_guess_synonyms():
    # 'grip' is a different word, not a formatting variant of
    # 'Grip Strength'. The resolver must NOT pick it.
    with pytest.raises(ColumnNotFound) as ei:
        resolve("grip", COLS)
    # It should still help the human by suggesting the close name.
    assert "Grip Strength" in ei.value.suggestions


def test_unknown_column_suggests():
    with pytest.raises(ColumnNotFound) as ei:
        resolve("cohrt", COLS)          # typo
    assert "cohort" in ei.value.suggestions


def test_truly_absent_column():
    with pytest.raises(ColumnNotFound):
        resolve("bloodpressure", COLS)


def test_canon_examples():
    assert canon("Grip_Strength") == canon("grip strength") == \
        canon("GRIPSTRENGTH") == "gripstrength"


def test_collision_is_recorded():
    idx = build_index(["grip_strength", "GripStrength", "age"])
    assert "__collisions__" in idx     # both map to 'gripstrength'


def test_resolver_in_analysis_path():
    """End-to-end: an analysis accepts a differently-formatted name."""
    from engine import load_dataset
    from engine.analyses import between_subjects

    ex = Path(__file__).resolve().parents[1] / "examples" / \
        "example_study.xlsx"
    if not ex.exists():
        sys.path.insert(0, str(ex.parent))
        from make_example import make_example
        make_example(str(ex))
    ds = load_dataset(ex, subject_col="participant_id")
    # Real column is 'grip_strength'; ask with different formatting.
    r = between_subjects(ds, value="GripStrength", group="Cohort")
    assert r.p_value is not None
