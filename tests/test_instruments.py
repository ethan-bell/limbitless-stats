"""
Tests for the instrument-template layer.

Key guarantees asserted here:
  * a wrong item count is BLOCKED, never silently scored;
  * formatting-variant column names resolve in a mapping;
  * a saved template re-validates against a differently-named file;
  * scoring through a template reproduces the direct scorer exactly,
    including on the real Redline data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import instruments, scoring
from realdata import find_data_file

_REDLINE = find_data_file("Final_Redline_Analysis_Input.xlsx")
REDLINE = _REDLINE if _REDLINE is not None else Path("__no_redline__")


def test_catalogue_has_core_instruments():
    for k in ("sus", "spgq", "guess55", "ieq", "ueq", "wst",
              "nasa_tlx", "edinburgh", "custom"):
        assert k in instruments.INSTRUMENTS


def test_nasa_tlx_validate_and_score_through_template():
    cols = [f"tlx_{i}" for i in range(1, 7)]
    df = pd.DataFrame([{c: 10 for c in cols}])      # all 10 on 0-20
    # Wrong count is blocked.
    bad = instruments.validate_mapping("nasa_tlx", cols[:5], cols[:5])
    assert not bad.ok
    # Correct 6-item mapping, with the response scale declared.
    cfg = {"raw_scale_max": 20}
    v = instruments.validate_mapping("nasa_tlx", cols, list(df.columns),
                                     config=cfg)
    assert v.ok
    via = instruments.score_instrument("nasa_tlx", df, v.resolved, config=cfg)
    direct = scoring.score_nasa_tlx(df, cols, raw_scale_max=20)
    # 10 on a 0-20 scale -> 50 on 0-100.
    assert via.iloc[0, 0] == pytest.approx(direct.iloc[0]) == pytest.approx(50.0)


def test_nasa_tlx_scale_max_changes_score_and_bad_value_blocked():
    cols = [f"tlx_{i}" for i in range(1, 7)]
    df = pd.DataFrame([{c: 60 for c in cols}])      # 60 on a 0-100 scale
    via = instruments.score_instrument(
        "nasa_tlx", df, cols, config={"raw_scale_max": 100})
    assert via.iloc[0, 0] == pytest.approx(60.0)    # no rescaling
    # A non-positive scale max is refused.
    bad = instruments.validate_mapping("nasa_tlx", cols, cols,
                                       config={"raw_scale_max": 0})
    assert not bad.ok
    assert any("positive number" in m for m in bad.messages)


def test_nasa_tlx_reverse_performance_through_template():
    cols = [f"tlx_{i}" for i in range(1, 7)]
    df = pd.DataFrame([{c: 4 for c in cols}])       # all 4 on 0-20
    cfg = {"raw_scale_max": 20, "reverse_performance": True,
           "performance_item": 4}
    v = instruments.validate_mapping("nasa_tlx", cols, list(df.columns),
                                     config=cfg)
    assert v.ok
    res = instruments.score_instrument("nasa_tlx", df, v.resolved, config=cfg)
    # Reversed -> the column records the convention and the value shifts.
    assert list(res.columns) == ["nasa_tlx_workload"]
    assert res.iloc[0, 0] == pytest.approx(30.0)
    # And without reversal it stays the as-recorded "raw" column.
    plain = instruments.score_instrument(
        "nasa_tlx", df, v.resolved, config={"raw_scale_max": 20})
    assert list(plain.columns) == ["nasa_tlx_raw"]
    assert plain.iloc[0, 0] == pytest.approx(20.0)


def test_nasa_tlx_reverse_bad_performance_item_blocked():
    cols = [f"tlx_{i}" for i in range(1, 7)]
    cfg = {"reverse_performance": True, "performance_item": 9}
    v = instruments.validate_mapping("nasa_tlx", cols, cols, config=cfg)
    assert not v.ok
    assert any("which of the 6 items" in m for m in v.messages)


def test_edinburgh_validate_and_score_through_template():
    cols = [f"hand_{i}" for i in range(1, 6)]
    df = pd.DataFrame([{c: 5 for c in cols}])        # all "always right" (5)
    v = instruments.validate_mapping("edinburgh", cols, list(df.columns))
    assert v.ok
    via = instruments.score_instrument("edinburgh", df, v.resolved)
    direct = scoring.score_edinburgh_handedness(df, cols)
    assert via["laterality_quotient"].iloc[0] == pytest.approx(
        direct["laterality_quotient"].iloc[0]) == pytest.approx(100.0)
    assert via["handedness_class"].iloc[0] == "Right"


def test_custom_validate_ok_and_bad_spec():
    avail = [f"q{i}" for i in range(1, 5)]
    good = {"subscales": {"a": [1, 2], "b": [3, 4]}, "scale_max": 5}
    v = instruments.validate_mapping("custom", avail, avail, config=good)
    assert v.ok
    # Subscale references an item past the declared count -> blocked.
    bad = {"subscales": {"a": [1, 9]}, "scale_max": 5}
    v2 = instruments.validate_mapping("custom", avail, avail, config=bad)
    assert not v2.ok
    assert any("outside the valid range" in m for m in v2.messages)
    # Reverse-keying without a scale max -> blocked.
    bad2 = {"subscales": {"a": [1, 2]}, "reverse_items": [2]}
    v3 = instruments.validate_mapping("custom", avail, avail, config=bad2)
    assert not v3.ok
    assert any("scale maximum" in m for m in v3.messages)


def test_custom_score_through_template_matches_direct():
    df = pd.DataFrame([{"item_a": 4, "item_b": 4, "item_c": 6, "item_d": 2}])
    cols = ["item_a", "item_b", "item_c", "item_d"]
    cfg = {"subscales": {"pos": [1, 3], "neg": [2, 4]},
           "reverse_items": [4], "scale_max": 7}
    v = instruments.validate_mapping("custom", cols, list(df.columns),
                                     config=cfg)
    assert v.ok
    via = instruments.score_instrument("custom", df, v.resolved, config=cfg)
    direct = scoring.score_custom(
        df, cols, subscales=cfg["subscales"],
        reverse_items=cfg["reverse_items"], scale_max=cfg["scale_max"],
        prefix="custom_")
    for c in direct.columns:
        assert via[c].iloc[0] == pytest.approx(direct[c].iloc[0])


def test_custom_template_round_trip_with_config(tmp_path):
    cols = ["q1", "q2", "q3"]
    cfg = {"subscales": {"s": [1, 2, 3]}, "scale_max": 5}
    p = instruments.save_template(
        tmp_path / "t.json", "CustomStudy",
        mappings={"custom": cols}, configs={"custom": cfg})
    tpl = instruments.load_template(p)
    assert tpl["configs"]["custom"]["subscales"]["s"] == [1, 2, 3]
    # Re-validates (with its config) against a reformatted new file.
    applied = instruments.apply_template(tpl, ["Q 1", "Q 2", "Q 3"])
    assert applied["custom"].ok


def test_validate_blocks_wrong_count():
    avail = [f"q{i}" for i in range(1, 12)]
    v = instruments.validate_mapping("sus", avail[:8], avail)  # only 8
    assert not v.ok
    assert any("expects exactly 10" in m for m in v.messages)


def test_validate_accepts_correct_count():
    avail = [f"sus_{i}" for i in range(1, 11)]
    v = instruments.validate_mapping("sus", avail, avail)
    assert v.ok
    assert len(v.resolved) == 10


def test_validate_resolves_formatting_variants():
    avail = [f"SUS {i}" for i in range(1, 11)]          # spaced + caps
    asked = [f"sus_{i}" for i in range(1, 11)]          # underscored
    v = instruments.validate_mapping("sus", asked, avail)
    assert v.ok
    assert v.resolved == avail                          # mapped through


def test_validate_flags_duplicate_mapping():
    avail = [f"sus_{i}" for i in range(1, 11)]
    dup = avail[:9] + [avail[0]]                         # col reused
    v = instruments.validate_mapping("sus", dup, avail)
    assert not v.ok
    assert any("more than once" in m for m in v.messages)


def test_validate_suggests_on_typo():
    avail = [f"sus_{i}" for i in range(1, 11)]
    asked = [f"sus_{i}" for i in range(1, 10)] + ["sus_X"]
    v = instruments.validate_mapping("sus", asked, avail)
    assert not v.ok
    assert any("not found" in m for m in v.messages)


def test_template_save_and_reapply(tmp_path):
    mappings = {"sus": [f"sus_{i}" for i in range(1, 11)]}
    p = instruments.save_template(tmp_path / "t.json", "DemoStudy",
                                  mappings)
    assert p.exists()
    tpl = instruments.load_template(p)
    assert tpl["study"] == "DemoStudy"
    # New export renamed every column (Caps + spaces) - template must
    # still resolve via the column resolver.
    new_cols = [f"SUS {i}" for i in range(1, 11)] + ["age", "cohort"]
    applied = instruments.apply_template(tpl, new_cols)
    assert applied["sus"].ok
    assert applied["sus"].resolved == [f"SUS {i}" for i in range(1, 11)]


def test_sus_scoring_through_template_matches_direct():
    df = pd.DataFrame([{f"sus_{i}": (5 if i % 2 else 1)
                        for i in range(1, 11)}])
    cols = [f"sus_{i}" for i in range(1, 11)]
    v = instruments.validate_mapping("sus", cols, list(df.columns))
    via = instruments.score_instrument("sus", df, v.resolved)
    direct = scoring.score_sus(df, cols)
    assert via.iloc[0, 0] == pytest.approx(direct.iloc[0])


def test_ueq_blocks_wrong_count():
    # UEQ must be exactly 26 items; a short mapping is blocked, never
    # silently scored.
    avail = [f"ueq_{i}" for i in range(1, 27)]
    v = instruments.validate_mapping("ueq", avail[:20], avail)
    assert not v.ok
    assert any("expects exactly 26" in m for m in v.messages)


def test_ueq_scoring_through_template_matches_direct():
    # A uniformly-positive respondent (+3 everywhere) routed through the
    # template, declared in shuffled/oddly-formatted column names, must
    # reproduce the direct scorer exactly.
    row, asked = {}, []
    for i, (scale, polarity) in scoring._UEQ_ITEMS.items():
        name = f"UEQ {i}"                 # spaced + capitalised source
        row[name] = 7 if polarity == "normal" else 1
        asked.append(f"ueq_{i}")          # declared underscored
    df = pd.DataFrame([row])
    v = instruments.validate_mapping("ueq", asked, list(df.columns))
    assert v.ok
    via = instruments.score_instrument("ueq", df, v.resolved)
    assert via["ueq_overall"].iloc[0] == pytest.approx(3.0)


@pytest.mark.skipif(not REDLINE.exists(),
                    reason="real Redline file not present")
def test_guess_through_template_matches_legacy_on_real_data():
    df = pd.read_excel(REDLINE)
    guess_cols = [f"guess_{i}" for i in range(1, 56)]
    v = instruments.validate_mapping(
        "guess55", guess_cols, list(df.columns))
    assert v.ok
    via = instruments.score_instrument("guess55", df, v.resolved)
    direct = scoring.score_guess55(df)
    for c in direct.columns:
        diff = (via[c] - direct[c]).abs().max()
        assert diff < 1e-9, f"{c} mismatch via template"


@pytest.mark.skipif(not REDLINE.exists(),
                    reason="real Redline file not present")
def test_spgq_through_template_on_real_data():
    df = pd.read_excel(REDLINE)
    spgq_cols = [c for c in df.columns if str(c).startswith("spgq_")]
    v = instruments.validate_mapping("spgq", spgq_cols, list(df.columns))
    assert v.ok
    res = instruments.score_instrument("spgq", df, v.resolved)
    assert "spgq_empathy" in res.columns
    assert "spgq_total" in res.columns
