"""
Tests for the study-specific matching-task helper (scripts/score_matching).

This helper lives outside engine/ on purpose (DECISIONS #19), but it is
held to the same hand-computed-expected-values bar as the engine
scorers: a wrong grade silently corrupts the downstream paired
comparison.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import score_matching as sm


# The haptics "without puzzle" key (slot -> correct pattern ID).
KEY_WITHOUT = {1: 6, 2: 3, 3: 9, 4: 8, 5: 1, 6: 5, 7: 4, 8: 7, 9: 2}
COLS = [f"slot{i}" for i in range(1, 10)]


def test_perfect_score():
    # A participant who answers the key exactly: 9/9, 100%.
    row = {f"slot{i}": KEY_WITHOUT[i] for i in range(1, 10)}
    df = pd.DataFrame([row])
    res = sm.score_matching_frame(df, COLS, KEY_WITHOUT)
    assert res["matching_n_correct"].iloc[0] == 9
    assert res["matching_n_answered"].iloc[0] == 9
    assert res["matching_pct_correct"].iloc[0] == pytest.approx(100.0)


def test_partial_score():
    # Slots 1,2,3 correct; 4..9 wrong (use a value that is never the key).
    row = {f"slot{i}": (KEY_WITHOUT[i] if i <= 3 else 0)
           for i in range(1, 10)}
    df = pd.DataFrame([row])
    res = sm.score_matching_frame(df, COLS, KEY_WITHOUT)
    # 3 correct of 9 answered -> 33.33%.
    assert res["matching_n_correct"].iloc[0] == 3
    assert res["matching_n_answered"].iloc[0] == 9
    assert res["matching_pct_correct"].iloc[0] == pytest.approx(100 * 3 / 9)


def test_unanswered_slots_excluded_from_denominator():
    # Answer only slots 1 and 2, both correct. n_answered=2, pct=100.
    row = {f"slot{i}": np.nan for i in range(1, 10)}
    row["slot1"] = KEY_WITHOUT[1]
    row["slot2"] = KEY_WITHOUT[2]
    df = pd.DataFrame([row])
    res = sm.score_matching_frame(df, COLS, KEY_WITHOUT)
    assert res["matching_n_correct"].iloc[0] == 2
    assert res["matching_n_answered"].iloc[0] == 2
    assert res["matching_pct_correct"].iloc[0] == pytest.approx(100.0)


def test_all_blank_gives_nan_pct():
    df = pd.DataFrame([{f"slot{i}": np.nan for i in range(1, 10)}])
    res = sm.score_matching_frame(df, COLS, KEY_WITHOUT)
    assert res["matching_n_correct"].iloc[0] == 0
    assert res["matching_n_answered"].iloc[0] == 0
    assert pd.isna(res["matching_pct_correct"].iloc[0])


def test_column_name_keying_equivalent_to_position():
    row = {f"slot{i}": KEY_WITHOUT[i] for i in range(1, 10)}
    df = pd.DataFrame([row])
    by_name = {f"slot{i}": KEY_WITHOUT[i] for i in range(1, 10)}
    res = sm.score_matching_frame(df, COLS, by_name)
    assert res["matching_n_correct"].iloc[0] == 9


def test_numeric_string_tolerance():
    # Response stored as float, key as string digit -> still matches.
    df = pd.DataFrame([{f"slot{i}": float(KEY_WITHOUT[i])
                        for i in range(1, 10)}])
    str_key = {i: str(KEY_WITHOUT[i]) for i in range(1, 10)}
    res = sm.score_matching_frame(df, COLS, str_key)
    assert res["matching_n_correct"].iloc[0] == 9


def test_incomplete_key_is_refused():
    df = pd.DataFrame([{f"slot{i}": 1 for i in range(1, 10)}])
    short_key = {1: 6, 2: 3}                      # only two of nine
    with pytest.raises(ValueError):
        sm.score_matching_frame(df, COLS, short_key)


def test_prefix_is_applied():
    df = pd.DataFrame([{f"slot{i}": KEY_WITHOUT[i] for i in range(1, 10)}])
    res = sm.score_matching_frame(df, COLS, KEY_WITHOUT, prefix="without")
    assert "without_n_correct" in res.columns
    assert "matching_n_correct" not in res.columns


def test_file_round_trip_writes_new_file(tmp_path):
    df = pd.DataFrame([
        {f"slot{i}": KEY_WITHOUT[i] for i in range(1, 10)},
        {f"slot{i}": 0 for i in range(1, 10)},
    ])
    src = tmp_path / "raw.xlsx"
    df.to_excel(src, index=False)
    out = sm.score_matching_file(src, COLS, KEY_WITHOUT, prefix="without")
    assert out.exists() and out != src         # raw not overwritten
    back = pd.read_excel(out)
    assert list(back["without_n_correct"]) == [9, 0]
