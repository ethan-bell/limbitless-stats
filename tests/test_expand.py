"""
Tests for the confirm-gated multi-select expander (engine.expand).

Covers the brief's five acceptance cases: the two real columns
(activites, videogame_exp), the decimal-comma gate, the free-text guard,
and the downstream fix (indicator columns are numeric so a regression no
longer hits the object-dtype aggregation error). Also checks the
transform reaches the export's provenance.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import expand, load_dataset, check_integrity
from engine.dataset import Dataset
from engine.analyses import multiple_regression
from engine.results import Session
from engine.export import export_results, _transform_summary
from realdata import find_data_file


MG = find_data_file("r_multigesture.xlsx")
needs_mg = pytest.mark.skipif(
    MG is None, reason="r_multigesture.xlsx not found (set LIMBITLESS_DATA_DIR)")


def _mg():
    return pd.read_excel(MG, sheet_name="Sheet for R")


# ---- Test 1: activites (clean multi-select) -------------------------

@needs_mg
def test_activites_propose_and_apply():
    d = _mg()
    p = expand.propose_expand(d, "activites")
    assert p["delimiter"] == ","
    assert p["tokens"] == ["1", "2", "4", "5", "6", "7", "8"]   # no '3'
    assert p["proposed_columns"] == [f"activites_{t}" for t in
                                     ["1", "2", "4", "5", "6", "7", "8"]]
    assert p["decimal_ambiguous"] is False        # 3+-item rows exist
    assert not p["free_text"]
    # propose mutates nothing
    assert "activites_1" not in d.columns

    out = expand.apply_expand(d, "activites")     # defaults: drop, zeros
    inds = [f"activites_{t}" for t in ["1", "2", "4", "5", "6", "7", "8"]]
    assert all(c in out.columns for c in inds)
    assert all(str(out[c].dtype) == "int64" for c in inds)
    assert set(np.unique(out[inds].values)) <= {0, 1}
    assert "activites" not in out.columns          # original dropped
    # row "1,2,8" -> 1 in _1,_2,_8 only
    r = d.index[d["activites"].astype(str).str.strip() == "1,2,8"][0]
    on = [c for c in inds if out.loc[r, c] == 1]
    assert on == ["activites_1", "activites_2", "activites_8"]
    # per-row indicator sum == number of selected codes (non-blank rows)
    nonblank = ~d["activites"].map(expand._is_blank)
    ncodes = d.loc[nonblank, "activites"].astype(str).map(
        lambda v: len({t.strip() for t in v.split(",") if t.strip()}))
    assert list(out.loc[nonblank, inds].sum(axis=1)) == list(ncodes)
    # the one blank row -> all zeros (default empty handling)
    blank = d.index[d["activites"].map(expand._is_blank)]
    assert (out.loc[blank, inds].sum(axis=1) == 0).all()


@needs_mg
def test_activites_keep_original_and_nan_empty():
    d = _mg()
    out = expand.apply_expand(d, "activites", drop_original=False, empty="nan")
    assert "activites" in out.columns                    # kept
    blank = d.index[d["activites"].map(expand._is_blank)]
    assert out.loc[blank, "activites_1"].isna().all()    # blank -> NaN


# ---- Test 2: videogame_exp (decimal ruled out) ----------------------

@needs_mg
def test_videogame_exp():
    d = _mg()
    p = expand.propose_expand(d, "videogame_exp")
    assert p["tokens"] == ["1", "2", "3", "4"]
    # a 3-part value ("2,3,4") exists, so a decimal is impossible -> no gate
    assert p["decimal_ambiguous"] is False
    assert any("decimal is ruled out" in w.lower() for w in p["warnings"])
    out = expand.apply_expand(d, "videogame_exp")
    inds = [f"videogame_exp_{t}" for t in ["1", "2", "3", "4"]]
    assert all(str(out[c].dtype) == "int64" for c in inds)
    assert set(np.unique(out[inds].values)) <= {0, 1}


# ---- Test 3: the decimal gate fires ---------------------------------

def test_decimal_gate():
    # Every multi-item value is exactly two numeric parts -> "2,4" might be
    # 2.4. propose warns; apply refuses without an explicit confirm.
    df = pd.DataFrame({"x": ["2,4", "3,5", "2,4", "1,9"]})
    p = expand.propose_expand(df, "x")
    assert p["decimal_ambiguous"] is True
    assert any("2.4" in w or "decimal" in w.lower() for w in p["warnings"])
    with pytest.raises(ValueError):
        expand.apply_expand(df, "x")                      # refused
    out = expand.apply_expand(df, "x", confirm_decimal=True)
    assert "x_2" in out.columns and str(out["x_2"].dtype) == "int64"


def test_decimal_gate_not_fired_with_three_parts():
    df = pd.DataFrame({"x": ["2,4", "3,5", "2,3,4"]})     # one 3-part value
    p = expand.propose_expand(df, "x")
    assert p["decimal_ambiguous"] is False
    expand.apply_expand(df, "x")                          # no confirm needed


# ---- Test 4: free-text guard ----------------------------------------

def test_free_text_guard():
    # A high-cardinality text column -> looks like free text; refuse
    # without override.
    df = pd.DataFrame({"note": [f"comment number {i} is unique"
                                for i in range(40)]})
    p = expand.propose_expand(df, "note")
    assert p["free_text"] is True
    assert any("free text" in w.lower() for w in p["warnings"])
    with pytest.raises(ValueError):
        expand.apply_expand(df, "note")
    # override works (creates the columns)
    out = expand.apply_expand(df, "note", allow_free_text=True)
    assert any(c.startswith("note_") for c in out.columns)


# ---- Test 5: downstream regression + provenance ---------------------

def _expandable_dataset(n=40):
    patterns = ["1,8", "1,2,8", "8", "1,4", "2,4,5"]
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "subject_key": [f"P{i:04d}" for i in range(1, n + 1)],
        "age": rng.integers(18, 60, n),
        "outcome": rng.normal(50, 10, n).round(2),
        "activites": [patterns[i % len(patterns)] for i in range(n)],
    })
    return Dataset(data=df, subject_key="subject_key")


def test_downstream_regression_runs_after_expand():
    ds = _expandable_dataset()
    new = expand.expand_dataset(ds, "activites")
    for c in ("activites_1", "activites_8"):
        assert c in new.analysis_columns
        assert str(new.data[c].dtype) == "int64"          # numeric, not object
    # The whole point: a regression with these predictors runs (the raw
    # object column would crash the per-subject aggregation).
    r = multiple_regression(new, "outcome", ["age", "activites_1", "activites_8"])
    assert r.p_value is not None
    # provenance transform recorded
    assert new.transforms[-1]["type"] == "expand"
    assert new.transforms[-1]["source_column"] == "activites"
    assert "activites" in _transform_summary(new.transforms[-1])


def test_expand_transform_survives_to_export(tmp_path):
    ds = _expandable_dataset()
    new = expand.expand_dataset(ds, "activites")
    s = Session()
    s.add(multiple_regression(new, "outcome", ["age", "activites_1", "activites_8"]))
    rep = check_integrity(new.data, new.subject_key)
    out = export_results(new, s, rep, tmp_path / "out.xlsx")
    prov = pd.read_excel(out, sheet_name="Provenance", header=None)
    blob = " ".join(str(x) for x in prov.values.ravel())
    assert "expand" in blob and "activites" in blob


# ---- guard: only the selected column is touched ---------------------

def test_unknown_column_is_rejected_not_scanned():
    df = pd.DataFrame({"a": ["1,2", "3,4"], "b": ["x,y", "z,w"]})
    res = expand.propose_expand(df, "missing")
    assert res["ok"] is False
    # expanding 'a' leaves 'b' untouched
    out = expand.apply_expand(df, "a", confirm_decimal=True)
    assert "b" in out.columns and list(out["b"]) == ["x,y", "z,w"]
