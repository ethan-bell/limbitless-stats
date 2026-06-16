"""
Tests for the participant-level correlation matrix and the per-participant
summaries that feed it.

Covers: every X x Y pair, overall + within each grouping level, Spearman
(rho) / Pearson (r), participant-level aggregation (no pseudoreplication on
long data), FDR within each matrix (raw + adjusted p), symmetric dedup, and
the reshaped-measure summaries (mean / per-factor-level / dominant).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import reshape
from engine.dataset import Dataset
from engine.analyses import correlation_matrix, participant_summaries


def test_matrix_structure_strata_and_fdr():
    rng = np.random.default_rng(0)
    n = 24
    x1 = rng.normal(0, 1, n)
    df = pd.DataFrame({
        "subject_key": [f"P{i}" for i in range(n)],
        "cohort": [1] * 12 + [2] * 12,
        "x1": x1,
        "x2": rng.normal(0, 1, n),
        "y1": x1 * 0.85 + rng.normal(0, 0.3, n),     # correlated with x1
        "dummy": (rng.random(n) > 0.5).astype(int),  # 0/1 like an expanded item
    })
    ds = Dataset(data=df, subject_key="subject_key")
    res = correlation_matrix(ds, x_vars=["x1", "x2", "dummy"],
                             y_vars=["y1"], method="spearman", by="cohort")
    # overall + each cohort level
    assert [r.name for r in res] == [
        "Correlation matrix (overall)",
        "Correlation matrix (cohort=1)",
        "Correlation matrix (cohort=2)"]
    ov = res[0].table
    assert list(ov.columns) == ["x", "y", "n", "rho", "p_raw", "p_fdr",
                                "significant_fdr", "note"]
    assert set(zip(ov.x, ov.y)) == {("x1", "y1"), ("x2", "y1"),
                                    ("dummy", "y1")}        # dummy selectable
    assert (ov["n"] == 24).all()                            # participant-level
    assert abs(ov[(ov.x == "x1") & (ov.y == "y1")]["rho"].iloc[0]) > 0.5
    assert (ov["p_fdr"] >= ov["p_raw"] - 1e-9).all()        # FDR >= raw
    assert "Spearman" in res[0].test_used


def test_matrix_is_participant_level_on_long_data():
    # 8 participants x 3 trials = 24 long rows. n MUST be 8, not 24.
    rng = np.random.default_rng(1)
    rows = []
    for i in range(8):
        base = rng.normal(0, 1)
        for t in (1, 2, 3):
            rows.append({"subject_key": f"P{i}", "trial": t,
                         "score": base + rng.normal(0, 0.1),
                         "grip": base * 0.7 + rng.normal(0, 0.1)})
    ds = Dataset(data=pd.DataFrame(rows), subject_key="subject_key")
    tbl = correlation_matrix(ds, x_vars=["score"], y_vars=["grip"],
                             method="spearman")[0].table
    assert int(tbl["n"].iloc[0]) == 8                       # NOT 24


def test_matrix_pearson_label():
    df = pd.DataFrame({"subject_key": [f"P{i}" for i in range(12)],
                       "a": range(12), "b": [x * 2 for x in range(12)]})
    res = correlation_matrix(Dataset(data=df, subject_key="subject_key"),
                             x_vars=["a"], y_vars=["b"], method="pearson")
    tbl = res[0].table
    assert "r" in tbl.columns and "Pearson" in res[0].test_used
    assert abs(tbl["r"].iloc[0] - 1.0) < 1e-9               # perfect linear


def test_matrix_symmetric_dedup():
    df = pd.DataFrame({"subject_key": [f"P{i}" for i in range(10)],
                       "a": range(10), "b": range(10, 20), "c": range(20, 30)})
    res = correlation_matrix(Dataset(data=df, subject_key="subject_key"),
                             x_vars=["a", "b", "c"], y_vars=["a", "b", "c"])
    assert len(res[0].table) == 3                           # C(3,2), no diagonal


def test_matrix_fdr_none():
    df = pd.DataFrame({"subject_key": [f"P{i}" for i in range(12)],
                       "a": range(12), "b": range(5, 17), "c": range(12)})
    tbl = correlation_matrix(Dataset(data=df, subject_key="subject_key"),
                             x_vars=["a"], y_vars=["b", "c"],
                             method="spearman", correction="none")[0].table
    m = tbl["p_raw"].notna()
    assert (tbl.loc[m, "p_fdr"] == tbl.loc[m, "p_raw"]).all()


# ---- participant summaries (req 4) ----------------------------------

def _reshaped_grip_ds():
    rng = np.random.default_rng(2)
    cols = {"subject_key": [f"P{i}" for i in range(1, 7)],
            "cohort": [1, 1, 1, 2, 2, 2],
            "dominant_arm": ["right", "left", "right", "left", "right", "left"]}
    for side in ("right", "left"):
        for t in (1, 2):
            cols[f"{side}grip_trial{t}"] = rng.normal(30, 5, 6)
    ds = Dataset(data=pd.DataFrame(cols), subject_key="subject_key")
    return reshape.reshape_to_long(
        ds, [f"{s}grip_trial{t}" for s in ("right", "left") for t in (1, 2)])


def test_participant_summaries_columns_and_level():
    long = _reshaped_grip_ds()
    assert long.repeated_measures["measures"] == ["grip"]
    ps = participant_summaries(long, dominance_col="dominant_arm")
    assert ps.n_subjects == 6 and len(ps.data) == 6         # one row per participant
    cols = ps.analysis_columns
    assert "grip_mean" in cols
    assert "grip_side_left" in cols and "grip_side_right" in cols
    assert "grip_trial_1" in cols and "grip_trial_2" in cols
    assert "grip_dominant" in cols and "grip_nondominant" in cols
    assert "cohort" in cols                                  # carried through
    # the summaries are correlatable without pseudoreplication (n == subjects)
    tbl = correlation_matrix(ps, x_vars=["grip_dominant"],
                             y_vars=["grip_nondominant"])[0].table
    assert int(tbl["n"].iloc[0]) == 6


def test_participant_summaries_dominance_map():
    # Coded dominance (1/2) vs a side of right/left: no auto-match, so
    # dominant/non-dominant are skipped UNTIL an explicit map is given.
    rng = np.random.default_rng(3)
    cols = {"subject_key": [f"P{i}" for i in range(1, 7)],
            "dominant_arm": [1, 2, 1, 2, 1, 2]}            # coded, not right/left
    for side in ("right", "left"):
        for t in (1, 2):
            cols[f"{side}grip_trial{t}"] = rng.normal(30, 5, 6)
    ds = Dataset(data=pd.DataFrame(cols), subject_key="subject_key")
    long = reshape.reshape_to_long(
        ds, [f"{s}grip_trial{t}" for s in ("right", "left") for t in (1, 2)])

    no_map = participant_summaries(long, dominance_col="dominant_arm")
    assert "grip_dominant" not in no_map.analysis_columns   # not guessed

    ps = participant_summaries(long, dominance_col="dominant_arm",
                               dominance_map={1: "right", 2: "left"})
    cols2 = ps.analysis_columns
    assert "grip_dominant" in cols2 and "grip_nondominant" in cols2
    p1 = ps.data[ps.data["subject_key"] == "P1"]            # arm 1 -> right
    assert abs(p1["grip_dominant"].iloc[0]
               - p1["grip_side_right"].iloc[0]) < 1e-9
    p2 = ps.data[ps.data["subject_key"] == "P2"]            # arm 2 -> left
    assert abs(p2["grip_dominant"].iloc[0]
               - p2["grip_side_left"].iloc[0]) < 1e-9


def test_participant_summaries_requires_reshaped():
    df = pd.DataFrame({"subject_key": ["P1", "P2"], "x": [1, 2]})
    with pytest.raises(ValueError):
        participant_summaries(Dataset(data=df, subject_key="subject_key"))
