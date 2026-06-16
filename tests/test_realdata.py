"""
Real-data regression tests: the engine must reproduce the lab's
validated legacy output EXACTLY on the actual study files.

These were run ad hoc when the scorers were written; they are captured
here permanently so "verified on real data" is enforced by the suite,
not a one-off claim. Each test re-implements the *legacy* transform
inline (a short, independent second implementation) and asserts the
engine agrees to within floating-point noise. Independent agreement is a
far stronger check than a hand-picked magic number.

All tests SKIP when the private data file is not present (see
tests/realdata.py for how to point at it). They never fail merely
because the data is absent.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from engine import scoring, recode
import score_matching as sm
from realdata import find_data_file


HAPTICS = find_data_file("Haptics_Data.xlsx")
REDLINE = find_data_file("Final_Redline_Analysis_Input.xlsx")

needs_haptics = pytest.mark.skipif(
    HAPTICS is None, reason="Haptics_Data.xlsx not found (set LIMBITLESS_DATA_DIR)")
needs_redline = pytest.mark.skipif(
    REDLINE is None, reason="Final_Redline_Analysis_Input.xlsx not found")


def _haptics_participants():
    """Replicate the legacy load: drop the Qualtrics descriptor row and
    keep finished, valid participants (Progress=100, Finished, 8-digit
    ID, valid cohort)."""
    raw = pd.read_excel(HAPTICS)
    df = raw.iloc[1:].copy().reset_index(drop=True)
    df["Progress"] = pd.to_numeric(df["Progress"], errors="coerce")
    fin = df["Finished"].astype(str).str.lower().eq("true")
    df["Q1"] = df["Q1"].astype(str).str.strip()
    keep = ((df["Progress"] == 100) & fin
            & df["Q1"].str.fullmatch(r"\d{8}") & ~df["Q1"].eq("00000000")
            & df["Q8"].isin(["Cohort 1", "Cohort 2"]))
    d = df[keep].copy().reset_index(drop=True)
    d["cohort"] = d["Q8"].map({"Cohort 1": 1, "Cohort 2": 2})
    return d


# Legacy UEQ polarity map (Title-case scales) for the independent check.
_LEG_UEQ = {
    1: ("Attractiveness", "normal"), 2: ("Perspicuity", "normal"),
    3: ("Novelty", "reverse"), 4: ("Perspicuity", "reverse"),
    5: ("Stimulation", "reverse"), 6: ("Stimulation", "normal"),
    7: ("Stimulation", "normal"), 8: ("Dependability", "normal"),
    9: ("Efficiency", "reverse"), 10: ("Novelty", "normal"),
    11: ("Dependability", "normal"), 12: ("Attractiveness", "reverse"),
    13: ("Perspicuity", "normal"), 14: ("Attractiveness", "normal"),
    15: ("Novelty", "normal"), 16: ("Attractiveness", "normal"),
    17: ("Dependability", "reverse"), 18: ("Stimulation", "reverse"),
    19: ("Dependability", "reverse"), 20: ("Efficiency", "normal"),
    21: ("Perspicuity", "reverse"), 22: ("Efficiency", "normal"),
    23: ("Efficiency", "reverse"), 24: ("Attractiveness", "reverse"),
    25: ("Attractiveness", "reverse"), 26: ("Novelty", "normal"),
}
_LEG_SCALES = ["Attractiveness", "Perspicuity", "Efficiency",
               "Dependability", "Stimulation", "Novelty"]


@needs_haptics
def test_ueq_matches_legacy_on_real_haptics():
    d = _haptics_participants()
    # Legacy transform.
    iv = pd.DataFrame(index=d.index)
    for i in range(1, 27):
        x = pd.to_numeric(d[f"Q13_{i}"], errors="coerce")
        s, pol = _LEG_UEQ[i]
        iv[f"i{i}_{s}"] = (x - 4) if pol == "normal" else (4 - x)
    leg = pd.DataFrame(index=d.index)
    for s in _LEG_SCALES:
        leg[s] = iv[[c for c in iv.columns if c.endswith("_" + s)]].mean(axis=1)
    leg_prag = leg[["Perspicuity", "Efficiency", "Dependability"]].mean(axis=1)
    leg_hed = leg[["Stimulation", "Novelty"]].mean(axis=1)
    leg_over = leg[_LEG_SCALES].mean(axis=1)

    # Engine.
    eng_in = pd.DataFrame({f"ueq_{i}": pd.to_numeric(d[f"Q13_{i}"],
                                                     errors="coerce")
                           for i in range(1, 27)})
    res = scoring.score_ueq(eng_in)
    for scale in _LEG_SCALES:
        diff = (res[f"ueq_{scale.lower()}"] - leg[scale]).abs().max()
        assert diff < 1e-9, f"{scale} mismatch"
    assert (res["ueq_pragmatic"] - leg_prag).abs().max() < 1e-9
    assert (res["ueq_hedonic"] - leg_hed).abs().max() < 1e-9
    assert (res["ueq_overall"] - leg_over).abs().max() < 1e-9


@needs_haptics
def test_sus_recode_matches_legacy_on_real_haptics():
    d = _haptics_participants()
    sus_cols = [f"Q11_{i}" for i in range(1, 6)] + [f"Q12_{i}" for i in range(1, 6)]
    # These columns really are text-coded in the raw export.
    assert recode.detect_text_columns(d, sus_cols) == sus_cols

    # Engine path: detect -> propose -> (all seeded) -> recode -> score.
    mapping = recode.propose_mapping(recode.distinct_labels(d, sus_cols))
    assert all(v is not None for v in mapping.values())
    d_num = recode.apply_recode(d, sus_cols, mapping)
    eng = scoring.score_sus(
        d_num.rename(columns={c: f"sus_{i + 1}"
                              for i, c in enumerate(sus_cols)}),
        [f"sus_{i}" for i in range(1, 11)])

    # Legacy path.
    leg_map = {"Strongly disagree": 1, "Somewhat disagree": 2,
               "Neither agree nor disagree": 3, "Somewhat agree": 4,
               "Strongly agree": 5}
    items = pd.DataFrame({i: d[c].map(leg_map)
                          for i, c in enumerate(sus_cols, 1)})
    contrib = pd.DataFrame({i: (items[i] - 1 if i % 2 == 1 else 5 - items[i])
                            for i in range(1, 11)})
    legacy = contrib.sum(axis=1) * 2.5

    assert (eng.reset_index(drop=True)
            - legacy.reset_index(drop=True)).abs().max() < 1e-9


@needs_haptics
def test_matching_matches_legacy_on_real_haptics():
    d = _haptics_participants()
    KEY_WITHOUT = {1: 6, 2: 3, 3: 9, 4: 8, 5: 1, 6: 5, 7: 4, 8: 7, 9: 2}
    KEY_WITH = {1: 5, 2: 1, 3: 7, 4: 8, 5: 6, 6: 3, 7: 9, 8: 2, 9: 4}

    def legacy_block(row, cols, key):
        nc = 0
        for slot, col in enumerate(cols, 1):
            v = pd.to_numeric(row.get(col, np.nan), errors="coerce")
            if np.isfinite(v) and int(v) == key[slot]:
                nc += 1
        return nc

    for _, row in d.iterrows():
        if row["cohort"] == 1:
            without = [f"Q9.a_{i}" for i in range(1, 10)]
            withc = [f"Q10.a_{i}" for i in range(1, 10)]
        else:
            withc = [f"Q9.b_{i}" for i in range(1, 10)]
            without = [f"Q10.b_{i}" for i in range(1, 10)]
        fr = pd.DataFrame([row])
        hw = sm.score_matching_frame(fr, without, KEY_WITHOUT,
                                     prefix="wo")["wo_n_correct"].iloc[0]
        hp = sm.score_matching_frame(fr, withc, KEY_WITH,
                                     prefix="wi")["wi_n_correct"].iloc[0]
        assert hw == legacy_block(row, without, KEY_WITHOUT)
        assert hp == legacy_block(row, withc, KEY_WITH)


@needs_haptics
def test_nasa_tlx_matches_legacy_on_real_haptics():
    d = _haptics_participants()
    tlx_cols = [f"Q11.a_{i}" for i in range(1, 7)]
    # Legacy: each slider (0-20) -> x*5, clipped 0-100, then mean of 6.
    leg_items = pd.DataFrame(
        {c: (pd.to_numeric(d[c], errors="coerce") * 5).clip(0, 100)
         for c in tlx_cols})
    legacy = leg_items.mean(axis=1, skipna=True)
    # Engine: mean(x) * 5 on a 0-20 scale (clip is a no-op there).
    eng = scoring.score_nasa_tlx(d, tlx_cols, raw_scale_max=20)
    assert (eng.reset_index(drop=True)
            - legacy.reset_index(drop=True)).abs().max() < 1e-9


@needs_redline
def test_guess_matches_legacy_on_real_redline():
    # GUESS via template must reproduce the direct scorer on the real
    # 48-participant Redline data (the engine's existing strongest check,
    # now also runnable via the data-discovery helper).
    from engine import instruments
    df = pd.read_excel(REDLINE)
    guess_cols = [f"guess_{i}" for i in range(1, 56)]
    v = instruments.validate_mapping("guess55", guess_cols, list(df.columns))
    assert v.ok
    via = instruments.score_instrument("guess55", df, v.resolved)
    direct = scoring.score_guess55(df)
    for c in direct.columns:
        assert (via[c] - direct[c]).abs().max() < 1e-9
