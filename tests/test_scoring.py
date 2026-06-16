"""
Scoring tests with hand-computed expected values.

These are the most important tests in the project: a wrong scoring rule
silently corrupts every downstream result. Each expected number here is
computed by hand in the comment so a successor can verify the test
itself, not just trust it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import scoring


def test_sus_perfect_score():
    # All odd items = 5, all even items = 1.
    # Odd contrib = 5-1 = 4 (x5 items = 20); even contrib = 5-1 = 4
    # (x5 = 20); sum = 40; *2.5 = 100.
    row = {f"sus_{i}": (5 if i % 2 == 1 else 1) for i in range(1, 11)}
    df = pd.DataFrame([row])
    s = scoring.score_sus(df, [f"sus_{i}" for i in range(1, 11)])
    assert s.iloc[0] == pytest.approx(100.0)


def test_sus_worst_score():
    # Mirror image -> 0.
    row = {f"sus_{i}": (1 if i % 2 == 1 else 5) for i in range(1, 11)}
    df = pd.DataFrame([row])
    s = scoring.score_sus(df, [f"sus_{i}" for i in range(1, 11)])
    assert s.iloc[0] == pytest.approx(0.0)


def test_sus_known_midpoint():
    # All items = 3. Odd: 3-1=2 (x5=10). Even: 5-3=2 (x5=10).
    # sum=20; *2.5 = 50.
    row = {f"sus_{i}": 3 for i in range(1, 11)}
    df = pd.DataFrame([row])
    s = scoring.score_sus(df, [f"sus_{i}" for i in range(1, 11)])
    assert s.iloc[0] == pytest.approx(50.0)


def test_sus_requires_ten_items():
    df = pd.DataFrame([{f"sus_{i}": 3 for i in range(1, 6)}])
    with pytest.raises(ValueError):
        scoring.score_sus(df, [f"sus_{i}" for i in range(1, 6)])


def test_nasa_tlx_conversion():
    # Six subscales all = 10 on a 0-20 scale. Mean = 10; *5 = 50.
    cols = [f"tlx_{i}" for i in range(1, 7)]
    df = pd.DataFrame([{c: 10 for c in cols}])
    s = scoring.score_nasa_tlx(df, cols, raw_scale_max=20)
    assert s.iloc[0] == pytest.approx(50.0)


def test_nasa_tlx_already_100():
    cols = [f"tlx_{i}" for i in range(1, 7)]
    df = pd.DataFrame([{c: 60 for c in cols}])
    s = scoring.score_nasa_tlx(df, cols, raw_scale_max=100)
    assert s.iloc[0] == pytest.approx(60.0)


def test_nasa_tlx_reverse_performance():
    # Six items all = 4 on a 0-20 scale. Reverse item 4 (Performance):
    # 20 - 4 = 16. Mean = (4+4+4+16+4+4)/6 = 6; *5 = 30 (vs 20 unreversed).
    cols = [f"tlx_{i}" for i in range(1, 7)]
    df = pd.DataFrame([{c: 4 for c in cols}])
    raw = scoring.score_nasa_tlx(df, cols, raw_scale_max=20)
    rev = scoring.score_nasa_tlx(df, cols, raw_scale_max=20,
                                 reverse_items=[4])
    assert raw.iloc[0] == pytest.approx(20.0)
    assert rev.iloc[0] == pytest.approx(30.0)


def test_nasa_tlx_reverse_out_of_range_raises():
    cols = [f"tlx_{i}" for i in range(1, 7)]
    df = pd.DataFrame([{c: 4 for c in cols}])
    with pytest.raises(ValueError):
        scoring.score_nasa_tlx(df, cols, reverse_items=[7])


def test_likert_reverse_coding():
    # Items 4,4 with one reversed on a 5-point scale: reversed 4 -> 2.
    # mean(4, 2) = 3.
    df = pd.DataFrame([{"a": 4, "b": 4}])
    s = scoring.score_likert_mean(df, ["a", "b"], "x",
                                  reverse_cols=["b"], scale_max=5)
    assert s.iloc[0] == pytest.approx(3.0)


def test_edinburgh_pure_right():
    cols = [f"h{i}" for i in range(1, 4)]
    df = pd.DataFrame([{c: 5 for c in cols}])  # all "always right"
    res = scoring.score_edinburgh_handedness(df, cols)
    # R points = 2*3=6, L=0; LQ = (6-0)/6*100 = 100 -> Right
    assert res["laterality_quotient"].iloc[0] == pytest.approx(100.0)
    assert res["handedness_class"].iloc[0] == "Right"


def test_edinburgh_ambidextrous():
    cols = [f"h{i}" for i in range(1, 4)]
    df = pd.DataFrame([{c: 3 for c in cols}])  # all "indifferent"
    res = scoring.score_edinburgh_handedness(df, cols)
    assert res["laterality_quotient"].iloc[0] == pytest.approx(0.0)
    assert res["handedness_class"].iloc[0] == "Ambidextrous"


def test_cronbach_alpha_range():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 50)
    df = pd.DataFrame({f"i{j}": base + rng.normal(0, 0.3, 50)
                       for j in range(5)})
    a = scoring.cronbach_alpha(df, list(df.columns))
    assert 0.8 < a <= 1.0  # highly correlated items -> high alpha


def test_guess55_item38_fully_collected():
    # The NORMAL case: item 38 collected for everyone. Enjoyment is an
    # ordinary 5-item mean. All items = 4 except 15 reversed (8-4=4),
    # so Enjoyment = mean(4,4,4,4,4) = 4.0 and no warning is attached.
    row = {f"guess_{i}": 4 for i in range(1, 56)}
    df = pd.DataFrame([row, row])
    res = scoring.score_guess55(df)
    assert res["guess_enjoyment"].iloc[0] == pytest.approx(4.0)
    assert "guess_warning" not in res.attrs


def test_guess55_item38_partial_is_flagged():
    # Item 38 present for one participant, missing for the other.
    rows = [{f"guess_{i}": 5 for i in range(1, 56)},
            {f"guess_{i}": 5 for i in range(1, 56)}]
    rows[1]["guess_38"] = np.nan
    df = pd.DataFrame(rows)
    res = scoring.score_guess55(df)
    # Must warn that denominators differ across participants.
    assert "guess_warning" in res.attrs
    assert "item 38" in res.attrs["guess_warning"].lower()


def test_guess55_subscale_means():
    # All 55 items = 5 (item 38 present), except item 15 reverse-keyed
    # (8-5=3). Audio aesthetics [7,16,28,47] all 5 -> mean 5.
    row = {f"guess_{i}": 5 for i in range(1, 56)}
    df = pd.DataFrame([row])
    res = scoring.score_guess55(df)
    assert res["guess_audio_aesthetics"].iloc[0] == pytest.approx(5.0)
    # Enjoyment [6,15,27,38,50] all present: 5,3,5,5,5 -> mean 4.6.
    assert res["guess_enjoyment"].iloc[0] == pytest.approx(4.6)


def test_guess55_handles_missing_item38():
    # Item 38 absent (the lab's real Qualtrics case). Enjoyment present
    # items 6,27,50 = 6 and 15 reversed = 8-6 = 2; sum 6+6+6+2 = 20;
    # lab divisor 4 -> 5.0 (matches Redline3_6 behaviour).
    row = {f"guess_{i}": 6 for i in range(1, 56) if i != 38}
    df = pd.DataFrame([row])
    res = scoring.score_guess55(df)
    assert res["guess_enjoyment"].iloc[0] == pytest.approx(5.0)
    assert not res["guess_usability"].isna().iloc[0]


def test_ieq_reverse_and_total():
    row = {f"ieq_{i}": 5 for i in range(1, 32)}
    df = pd.DataFrame([row])
    res = scoring.score_ieq(df)
    # Control items [28,29,30,31], none reverse-keyed -> mean 5.
    assert res["ieq_control"].iloc[0] == pytest.approx(5.0)
    # A component containing a reverse item differs from 5.
    assert res["ieq_total"].iloc[0] != pytest.approx(5.0)


def test_ueq_all_neutral_is_zero():
    # Every item = 4 (the scale midpoint). normal -> 4-4 = 0,
    # reverse -> 4-4 = 0, so every transformed item is 0 and every
    # scale / composite is 0.0.
    row = {f"ueq_{i}": 4 for i in range(1, 27)}
    df = pd.DataFrame([row])
    res = scoring.score_ueq(df)
    for c in res.columns:
        assert res[c].iloc[0] == pytest.approx(0.0)


def test_ueq_uniformly_positive_respondent_is_plus_three():
    # The decisive polarity test. A respondent who picks the POSITIVE
    # pole of every item must score +3 everywhere. The positive pole is
    # the RIGHT (7) for "normal" items and the LEFT (1) for "reverse"
    # items. normal: 7-4 = +3 ; reverse: 4-1 = +3. So every scale,
    # every composite, and overall = +3.0. If the item->polarity map
    # were wrong, the reversed items would cancel and this would fail.
    row = {}
    for i, (scale, polarity) in scoring._UEQ_ITEMS.items():
        row[f"ueq_{i}"] = 7 if polarity == "normal" else 1
    df = pd.DataFrame([row])
    res = scoring.score_ueq(df)
    for c in res.columns:
        assert res[c].iloc[0] == pytest.approx(3.0)


def test_ueq_uniformly_negative_respondent_is_minus_three():
    # Mirror image: pick the NEGATIVE pole of every item -> -3 every
    # scale. normal negative pole = 1 (1-4 = -3); reverse negative
    # pole = 7 (4-7 = -3).
    row = {}
    for i, (scale, polarity) in scoring._UEQ_ITEMS.items():
        row[f"ueq_{i}"] = 1 if polarity == "normal" else 7
    df = pd.DataFrame([row])
    res = scoring.score_ueq(df)
    for c in res.columns:
        assert res[c].iloc[0] == pytest.approx(-3.0)


def test_ueq_all_sevens_exercises_reverse_items():
    # Every item = 7 (respondent always clicks the rightmost box). This
    # is NOT a uniformly-positive respondent because reverse items have
    # their positive pole on the LEFT. It locks the per-item reverse
    # logic and the scale membership.
    #   Novelty items 3(rev),10(norm),15(norm),26(norm) at x=7:
    #     3:4-7=-3, 10:7-4=3, 15:3, 26:3 -> mean(-3,3,3,3) = 1.5
    #   Efficiency items 9(rev),20(norm),22(norm),23(rev) at x=7:
    #     9:-3, 20:3, 22:3, 23:-3 -> mean = 0.0
    #   Attractiveness 1(n),12(r),14(n),16(n),24(r),25(r) at x=7:
    #     3,-3,3,3,-3,-3 -> mean = 0.0
    row = {f"ueq_{i}": 7 for i in range(1, 27)}
    df = pd.DataFrame([row])
    res = scoring.score_ueq(df)
    assert res["ueq_novelty"].iloc[0] == pytest.approx(1.5)
    assert res["ueq_efficiency"].iloc[0] == pytest.approx(0.0)
    assert res["ueq_attractiveness"].iloc[0] == pytest.approx(0.0)


def test_ueq_composites_are_means_of_scale_means():
    # Pragmatic = mean(perspicuity, efficiency, dependability);
    # Hedonic = mean(stimulation, novelty); Overall = mean of all six.
    # Using the all-7s frame: perspicuity, efficiency, dependability,
    # stimulation all = 0.0 and novelty = 1.5, attractiveness = 0.0.
    #   Pragmatic = mean(0,0,0) = 0.0
    #   Hedonic   = mean(0, 1.5) = 0.75
    #   Overall   = mean(0,0,0,0,0,1.5) = 0.25
    row = {f"ueq_{i}": 7 for i in range(1, 27)}
    df = pd.DataFrame([row])
    res = scoring.score_ueq(df)
    assert res["ueq_pragmatic"].iloc[0] == pytest.approx(0.0)
    assert res["ueq_hedonic"].iloc[0] == pytest.approx(0.75)
    assert res["ueq_overall"].iloc[0] == pytest.approx(0.25)


def test_custom_two_subscales_no_reverse():
    # Items 1..4 = 4,2,6,4. Subscale A = items 1,2 -> mean(4,2)=3.
    # Subscale B = items 3,4 -> mean(6,4)=5. Overall = mean(3,5)=4.
    df = pd.DataFrame([{"q1": 4, "q2": 2, "q3": 6, "q4": 4}])
    res = scoring.score_custom(
        df, ["q1", "q2", "q3", "q4"],
        subscales={"a": [1, 2], "b": [3, 4]})
    assert res["custom_a"].iloc[0] == pytest.approx(3.0)
    assert res["custom_b"].iloc[0] == pytest.approx(5.0)
    assert res["custom_overall"].iloc[0] == pytest.approx(4.0)


def test_custom_reverse_keying():
    # Item 2 reverse-keyed on a 5-point scale: 4 -> (5+1)-4 = 2.
    # Subscale = items 1,2 -> mean(4, 2) = 3.
    df = pd.DataFrame([{"q1": 4, "q2": 4}])
    res = scoring.score_custom(
        df, ["q1", "q2"], subscales={"s": [1, 2]},
        reverse_items=[2], scale_max=5)
    assert res["custom_s"].iloc[0] == pytest.approx(3.0)


def test_custom_rejects_out_of_range_item():
    df = pd.DataFrame([{"q1": 4, "q2": 4}])
    with pytest.raises(ValueError):
        scoring.score_custom(df, ["q1", "q2"], subscales={"s": [1, 3]})


def test_custom_reverse_without_scale_max_raises():
    df = pd.DataFrame([{"q1": 4, "q2": 4}])
    with pytest.raises(ValueError):
        scoring.score_custom(df, ["q1", "q2"], subscales={"s": [1, 2]},
                             reverse_items=[2])   # no scale_max


def test_wheelchair_skills():
    # 5 skills, scores 3,3,2,1,0 ; max 3 ; pass threshold 2.
    cols = [f"wst_{i}" for i in range(1, 6)]
    df = pd.DataFrame([{cols[0]: 3, cols[1]: 3, cols[2]: 2,
                        cols[3]: 1, cols[4]: 0}])
    res = scoring.score_wheelchair_skills(df, cols)
    assert res["wst_total"].iloc[0] == pytest.approx(9)        # 3+3+2+1+0
    assert res["wst_mean"].iloc[0] == pytest.approx(1.8)       # 9/5
    assert res["wst_percent_of_max"].iloc[0] == pytest.approx(60.0)  # 9/15
    assert res["wst_pass_rate"].iloc[0] == pytest.approx(60.0) # 3 of 5 >=2
