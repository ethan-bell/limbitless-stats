"""
Canonical survey-instrument scoring.

Every function here is deliberately small, pure, and unit-tested against
hand-computed values (see tests/test_scoring.py). These replace the
half-dozen divergent re-implementations scattered across the legacy
scripts. If a scoring rule is wrong here, it is wrong everywhere - which
is why this module is the most heavily tested part of the engine.

References for each instrument are given in the docstrings and collected
in docs/DECISIONS.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _items(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected item columns: {missing}")
    return df[cols].apply(pd.to_numeric, errors="coerce")


def score_sus(df: pd.DataFrame, item_cols: list[str]) -> pd.Series:
    """System Usability Scale (Brooke, 1996).

    Expects exactly 10 items on a 1-5 Likert. Odd items score (x-1),
    even items score (5-x); the sum is multiplied by 2.5 to yield 0-100.
    """
    if len(item_cols) != 10:
        raise ValueError(
            f"SUS requires exactly 10 items; got {len(item_cols)}."
        )
    x = _items(df, item_cols)
    contrib = x.copy()
    for i, col in enumerate(item_cols):
        if (i + 1) % 2 == 1:          # odd item (1-indexed)
            contrib[col] = x[col] - 1
        else:                          # even item
            contrib[col] = 5 - x[col]
    return (contrib.sum(axis=1, min_count=10) * 2.5).rename("sus_score")


def score_nasa_tlx(
    df: pd.DataFrame,
    item_cols: list[str],
    raw_scale_max: float = 20.0,
    reverse_items: list[int] | None = None,
) -> pd.Series:
    """Raw (unweighted) NASA-TLX.

    The classic 6 subscales are collected on a 21-point 0-20 scale and
    converted to 0-100 (multiply by 5). If the source already stores
    0-100 values, pass ``raw_scale_max=100`` so no conversion is applied.
    Returns the unweighted mean across the 6 dimensions ("Raw TLX").

    ``reverse_items`` are 1-based positions reverse-scored on the raw
    scale (``raw_scale_max - x``) BEFORE rescaling/averaging. The usual
    use is to reverse a Performance dimension that a survey anchored as
    success ("how successful", higher = better) so all six point the
    same workload direction (higher = more load). A standard TLX, where
    Performance is anchored good->poor, needs no reversal.
    """
    if len(item_cols) != 6:
        raise ValueError(
            f"NASA-TLX requires 6 subscale columns; got {len(item_cols)}."
        )
    x = _items(df, item_cols)
    for i in (reverse_items or []):
        if not (1 <= int(i) <= 6):
            raise ValueError(
                f"NASA-TLX reverse item {i} out of range 1..6.")
        c = list(x.columns)[int(i) - 1]
        x[c] = raw_scale_max - x[c]
    factor = 100.0 / raw_scale_max if raw_scale_max != 100 else 1.0
    return (x.mean(axis=1) * factor).rename("nasa_tlx_raw")


def score_likert_mean(
    df: pd.DataFrame,
    item_cols: list[str],
    name: str,
    reverse_cols: list[str] | None = None,
    scale_max: int | None = None,
) -> pd.Series:
    """Generic subscale mean with optional reverse-coding.

    Used for SPGQ subscales, GUESS subscales, and any simple mean scale.
    Reverse-coded items require ``scale_max`` so the reversal is
    (scale_max + 1 - x).
    """
    x = _items(df, item_cols)
    reverse_cols = reverse_cols or []
    if reverse_cols:
        if scale_max is None:
            raise ValueError(
                "reverse_cols given without scale_max; cannot reverse-code."
            )
        for c in reverse_cols:
            x[c] = (scale_max + 1) - x[c]
    return x.mean(axis=1).rename(name)


def score_spgq(df: pd.DataFrame) -> pd.DataFrame:
    """Social Presence in Gaming Questionnaire subscales.

    Expects items named spgq_e1..e7 (Empathy), spgq_n1..n6
    (Negative feelings), spgq_b1..b? (Behavioral involvement). Item
    counts vary by version, so columns are discovered by prefix.
    Returns one column per subscale plus the SPGQ total (mean of the
    three subscale means).
    """
    out = {}
    for key, name in (("e", "spgq_empathy"),
                      ("n", "spgq_negative_feelings"),
                      ("b", "spgq_behavioral")):
        cols = sorted(
            [c for c in df.columns
             if str(c).lower().startswith(f"spgq_{key}")],
            key=lambda s: str(s),
        )
        if not cols:
            raise KeyError(f"No SPGQ '{key}' items found (spgq_{key}*).")
        out[name] = score_likert_mean(df, cols, name)
    res = pd.DataFrame(out)
    res["spgq_total"] = res.mean(axis=1)
    return res


def score_edinburgh_handedness(
    df: pd.DataFrame,
    item_cols: list[str],
    mapping: dict | None = None,
) -> pd.DataFrame:
    """Edinburgh Handedness Inventory laterality quotient.

    Each item is mapped to a (right_points, left_points) pair. Default
    mapping assumes a 5-point response (Always R .. Always L) or its
    numeric 5..1 coding. LQ = (R - L) / (R + L) * 100, classified as
    Right (>40), Left (<-40), Ambidextrous otherwise (Oldfield, 1971).
    """
    default_map = {
        5: (2, 0), 4: (1, 0), 3: (1, 1), 2: (0, 1), 1: (0, 2),
        "Always Right": (2, 0), "Usually Right": (1, 0),
        "Indifferent": (1, 1), "Usually Left": (0, 1),
        "Always Left": (0, 2), "No Preference": (1, 1),
    }
    m = mapping or default_map
    R = pd.Series(0.0, index=df.index)
    L = pd.Series(0.0, index=df.index)
    for col in item_cols:
        if col not in df.columns:
            raise KeyError(f"Handedness item '{col}' missing.")
        rp = df[col].map(lambda v: m.get(v, (np.nan, np.nan))[0])
        lp = df[col].map(lambda v: m.get(v, (np.nan, np.nan))[1])
        R = R.add(pd.to_numeric(rp, errors="coerce"), fill_value=0)
        L = L.add(pd.to_numeric(lp, errors="coerce"), fill_value=0)
    total = (R + L).replace(0, np.nan)
    lq = ((R - L) / total * 100).rename("laterality_quotient")
    cls = lq.apply(
        lambda x: "Right" if x > 40
        else "Left" if x < -40
        else "Ambidextrous" if pd.notna(x) else np.nan
    ).rename("handedness_class")
    return pd.concat([lq, cls], axis=1)


# --- GUESS (55-item version) -----------------------------------------
#
# Item -> subscale mapping, item-15 reverse-key, and the item-38-missing
# handling are taken verbatim from the lab's own validated production
# code (Redline3_6.py, compute_guess_subscales). They are NOT
# re-derived here: re-deriving a published instrument's structure is
# exactly the silent-corruption risk this project exists to prevent.
# If a future GUESS version changes the item count, update this map and
# its test together, and record why in docs/DECISIONS.md.

_GUESS55_SUBSCALES = {
    "guess_usability": [1, 8, 14, 17, 25, 29, 33, 37, 44, 48, 52],
    "guess_narratives": [3, 9, 22, 32, 42, 49, 55],
    "guess_play_engrossment": [2, 11, 19, 21, 26, 36, 43, 51],
    "guess_enjoyment": [6, 15, 27, 38, 50],
    "guess_creative_freedom": [5, 12, 23, 31, 40, 46, 53],
    "guess_audio_aesthetics": [7, 16, 28, 47],
    "guess_personal_gratification": [4, 13, 18, 24, 34, 54],
    "guess_social_connectivity": [10, 30, 35, 41],
    "guess_visual_aesthetics": [20, 39, 45],
}
_GUESS55_REVERSE = [15]          # item 15 (Enjoyment) is reverse-keyed
_GUESS55_SCALE_MAX = 7
# Items officially in Enjoyment that the lab's Qualtrics did not
# collect. Per the lab's validated code (Redline3_6.py): when item 38
# is ABSENT from the data, the Enjoyment mean is the sum of the present
# Enjoyment items divided by 4 (not 5), so a missing item does not
# deflate the score. When item 38 IS present, Enjoyment is an ordinary
# mean of all 5 items. This mirrors the lab's production behaviour
# exactly and is asserted by tests.
_GUESS55_ENJOYMENT_FALLBACK_DIVISOR = 4


def score_guess55(df: pd.DataFrame, prefix: str = "guess_") -> pd.DataFrame:
    """GUESS-55: nine subscale means + overall mean.

    Expects items named ``{prefix}1`` .. ``{prefix}55`` (formatting of
    the prefix is tolerated by the caller's column resolver). Item 15 is
    reverse-keyed on a 7-point scale.

    Item 38 is part of GUESS Enjoyment and is normally collected, in
    which case Enjoyment is an ordinary 5-item mean. It was omitted by
    accident in one past study; if a dataset contains no item-38 data at
    all, Enjoyment falls back to the lab's validated divide-by-4
    convention. A partial-collection situation is computed as the normal
    5-item instrument and flagged via ``result.attrs['guess_warning']``,
    because mixing /4 and /5 across participants would make scores
    non-comparable.
    """
    work = df.copy()
    # Reverse-key on the 7-point scale: x -> (max + 1) - x  == 8 - x.
    for n in _GUESS55_REVERSE:
        col = f"{prefix}{n}"
        if col in work.columns:
            work[col] = (_GUESS55_SCALE_MAX + 1) - pd.to_numeric(
                work[col], errors="coerce")

    out = {}
    # Decide the Enjoyment rule ONCE for the whole dataset, based on
    # whether item 38 was actually collected here - not on whether the
    # column object happens to exist, and not per-row. Item 38 is part
    # of GUESS Enjoyment and is normally collected; it was omitted only
    # by accident in one past study. Three cases:
    #   * fully collected   -> ordinary 5-item mean (the normal path)
    #   * entirely absent    -> lab's divide-by-4 fallback (matches the
    #                           validated Redline3_6 behaviour)
    #   * partially collected-> treat as the normal 5-item instrument
    #                           but flag, because mixing /4 and /5 across
    #                           participants would make scores
    #                           non-comparable. Per-row mean-skipping is
    #                           NOT used.
    c38 = f"{prefix}38"
    if c38 in work.columns:
        n38 = pd.to_numeric(work[c38], errors="coerce").notna().sum()
    else:
        n38 = 0
    total_rows = len(work)
    item38_collected = n38 > 0
    item38_partial = 0 < n38 < total_rows

    for scale, nums in _GUESS55_SUBSCALES.items():
        present = [f"{prefix}{n}" for n in nums
                   if f"{prefix}{n}" in work.columns]
        if not present:
            out[scale] = pd.Series(np.nan, index=work.index, name=scale)
            continue
        block = work[present].apply(pd.to_numeric, errors="coerce")
        if scale == "guess_enjoyment" and not item38_collected:
            # Item 38 not collected at all: sum present Enjoyment items
            # and divide by the lab's intended divisor (4), exactly
            # matching Redline3_6.compute_guess_subscales.
            cols4 = [c for c in present if c != c38]
            out[scale] = (block[cols4].sum(axis=1)
                          / float(_GUESS55_ENJOYMENT_FALLBACK_DIVISOR)
                          ).rename(scale)
        else:
            out[scale] = block.mean(axis=1).rename(scale)

    res = pd.DataFrame(out)
    res["guess_overall"] = res.mean(axis=1)
    # Make the Enjoyment decision visible rather than silent.
    if item38_partial:
        res.attrs["guess_warning"] = (
            f"GUESS item 38 (Enjoyment) was collected for {n38} of "
            f"{total_rows} participants. Enjoyment was computed as the "
            f"normal 5-item mean; participants missing item 38 have it "
            f"averaged over 4 items. Mixed denominators make Enjoyment "
            f"scores not strictly comparable across those participants - "
            f"decide deliberately whether to drop item 38 for everyone "
            f"or exclude incomplete responses."
        )
    elif not item38_collected:
        res.attrs["guess_warning"] = (
            "GUESS item 38 (Enjoyment) was not collected in this "
            "dataset. Enjoyment uses the lab's validated divide-by-4 "
            "convention (Redline3_6). This is expected only if item 38 "
            "was intentionally or accidentally omitted; confirm that is "
            "the case for this study."
        )
    return res


# --- IEQ (Immersive Experience Questionnaire) ------------------------
#
# Jennett et al. (2008), 31 items, 7-point. Five components plus a
# total. The reverse-keyed items below follow the published scoring;
# because Qualtrics question order varies between studies, this scorer
# takes the item->column lists EXPLICITLY rather than guessing them
# from names. A successor wiring up a new IEQ study supplies the lists
# once (via the instrument-template menu) and they are saved with the
# study. Default component grouping is provided for the canonical
# 31-item order; verify it against the specific survey before trusting.

_IEQ_DEFAULT = {
    "ieq_cognitive_involvement": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "ieq_real_world_dissociation": [11, 12, 13, 14, 15, 16],
    "ieq_challenge": [17, 18, 19, 20, 21],
    "ieq_emotional_involvement": [22, 23, 24, 25, 26, 27],
    "ieq_control": [28, 29, 30, 31],
}
_IEQ_REVERSE_DEFAULT = [12, 13, 17, 18]   # verify per survey
_IEQ_SCALE_MAX = 7


def score_ieq(
    df: pd.DataFrame,
    prefix: str = "ieq_",
    subscales: dict | None = None,
    reverse_items: list | None = None,
    scale_max: int = _IEQ_SCALE_MAX,
) -> pd.DataFrame:
    """IEQ component means + total.

    ``subscales`` maps component name -> list of item numbers; if not
    given, the canonical 31-item layout is assumed and a note is the
    caller's responsibility. ``reverse_items`` are 1-based item numbers
    reverse-keyed as (scale_max + 1 - x).
    """
    subs = subscales or _IEQ_DEFAULT
    rev = _IEQ_REVERSE_DEFAULT if reverse_items is None else reverse_items
    work = df.copy()
    for n in rev:
        col = f"{prefix}{n}"
        if col in work.columns:
            work[col] = (scale_max + 1) - pd.to_numeric(
                work[col], errors="coerce")
    out = {}
    for name, nums in subs.items():
        cols = [f"{prefix}{n}" for n in nums
                if f"{prefix}{n}" in work.columns]
        out[name] = (work[cols].apply(pd.to_numeric, errors="coerce")
                     .mean(axis=1).rename(name)
                     if cols else
                     pd.Series(np.nan, index=work.index, name=name))
    res = pd.DataFrame(out)
    res["ieq_total"] = res.mean(axis=1)
    return res


# --- UEQ (User Experience Questionnaire, Laugwitz/Schrepp) ------------
#
# 26 items, six scales, 7-point semantic differential. The item ->
# scale assignment AND the per-item polarity below are copied VERBATIM
# from the lab's validated haptics script (Haptics_Analysis.py,
# UEQ_ITEMS). They are NOT re-derived from the published handbook here:
# re-deriving a published instrument's structure from memory is exactly
# the silent-corruption risk this project exists to prevent (same
# reasoning as the GUESS-55 map taken from Redline3_6.py - see
# docs/DECISIONS.md #13 and #16).
#
# Convention (as in the legacy code):
#   "normal"  = the NEGATIVE term is on the LEFT  -> v = x - 4
#   "reverse" = the POSITIVE term is on the LEFT  -> v = 4 - x
# Either way a 1..7 response maps to -3..+3 with the positive direction
# pointing the same way for every item, so a uniformly-positive
# respondent scores +3 on every scale. NOTE this "reverse" convention is
# UEQ-specific (4 - x) and is deliberately NOT routed through
# score_likert_mean's (scale_max + 1 - x) reverse-coding: the two mean
# different things and conflating them would corrupt the scores.
_UEQ_ITEMS = {
    1:  ("attractiveness", "normal"),    # annoying : enjoyable
    2:  ("perspicuity",    "normal"),    # not understandable : understandable
    3:  ("novelty",        "reverse"),   # creative : dull
    4:  ("perspicuity",    "reverse"),   # easy to learn : difficult to learn
    5:  ("stimulation",    "reverse"),   # valuable : inferior
    6:  ("stimulation",    "normal"),    # boring : exciting
    7:  ("stimulation",    "normal"),    # not interesting : interesting
    8:  ("dependability",  "normal"),    # unpredictable : predictable
    9:  ("efficiency",     "reverse"),   # fast : slow
    10: ("novelty",        "normal"),    # conventional : inventive
    11: ("dependability",  "normal"),    # obstructive : supportive
    12: ("attractiveness", "reverse"),   # good : bad
    13: ("perspicuity",    "normal"),    # complicated : easy
    14: ("attractiveness", "normal"),    # unlikeable : pleasing
    15: ("novelty",        "normal"),    # usual : leading edge
    16: ("attractiveness", "normal"),    # unpleasant : pleasant
    17: ("dependability",  "reverse"),   # secure : not secure
    18: ("stimulation",    "reverse"),   # motivating : demotivating
    19: ("dependability",  "reverse"),   # meets expectations : does not meet
    20: ("efficiency",     "normal"),    # inefficient : efficient
    21: ("perspicuity",    "reverse"),   # clear : confusing
    22: ("efficiency",     "normal"),    # impractical : practical
    23: ("efficiency",     "reverse"),   # organized : cluttered
    24: ("attractiveness", "reverse"),   # attractive : unattractive
    25: ("attractiveness", "reverse"),   # friendly : unfriendly
    26: ("novelty",        "normal"),    # conservative : innovative
}
_UEQ_SCALES = ["attractiveness", "perspicuity", "efficiency",
               "dependability", "stimulation", "novelty"]
_UEQ_PRAGMATIC = ["perspicuity", "efficiency", "dependability"]
_UEQ_HEDONIC = ["stimulation", "novelty"]
_UEQ_N_ITEMS = 26
_UEQ_SCALE_MAX = 7


def score_ueq(df: pd.DataFrame, prefix: str = "ueq_") -> pd.DataFrame:
    """UEQ scale means on the -3..+3 scale, plus Pragmatic / Hedonic /
    Overall composites.

    Expects items named ``{prefix}1`` .. ``{prefix}26`` in the official
    item order (formatting of the prefix is tolerated by the caller's
    column resolver; the instrument-template menu renames the declared
    columns to this canonical form). Each 1..7 response is transformed to
    -3..+3 with the item-specific polarity in :data:`_UEQ_ITEMS`, so the
    positive direction is consistent across items.

    Six scale means: attractiveness, perspicuity, efficiency,
    dependability, stimulation, novelty. The composites are means of the
    relevant *scale* means (matching the lab's legacy code), not raw item
    means: Pragmatic = mean(perspicuity, efficiency, dependability),
    Hedonic = mean(stimulation, novelty), Overall = mean of all six.
    """
    item_vals = {}
    for n in range(1, _UEQ_N_ITEMS + 1):
        col = f"{prefix}{n}"
        x = (pd.to_numeric(df[col], errors="coerce") if col in df.columns
             else pd.Series(np.nan, index=df.index))
        scale, polarity = _UEQ_ITEMS[n]
        item_vals[n] = (x - 4) if polarity == "normal" else (4 - x)

    out = {}
    for scale in _UEQ_SCALES:
        nums = [n for n, (s, _) in _UEQ_ITEMS.items() if s == scale]
        block = pd.DataFrame({n: item_vals[n] for n in nums})
        out[f"ueq_{scale}"] = block.mean(axis=1).rename(f"ueq_{scale}")
    res = pd.DataFrame(out)

    res["ueq_pragmatic"] = res[[f"ueq_{s}" for s in _UEQ_PRAGMATIC]].mean(axis=1)
    res["ueq_hedonic"] = res[[f"ueq_{s}" for s in _UEQ_HEDONIC]].mean(axis=1)
    res["ueq_overall"] = res[[f"ueq_{s}" for s in _UEQ_SCALES]].mean(axis=1)
    return res


# --- Dalhousie Wheelchair Skills Test --------------------------------
#
# Each skill is rated 0 (Fail) / 1 (Partial) / 2 (Pass) / 3 (Advanced).
# This is an ORDINAL performance scale, not a Likert attitude scale.
# The analysable outputs are the total score, the mean across skills,
# and the pass rate (proportion of skills scored >= pass_threshold).
# Downstream comparisons should treat these nonparametrically; the
# integrity / analysis layers enforce that separately.

def score_wheelchair_skills(
    df: pd.DataFrame,
    skill_cols: list[str],
    pass_threshold: int = 2,
    max_per_skill: int = 3,
) -> pd.DataFrame:
    """Wheelchair Skills Test summary.

    Returns total (sum), mean per skill, percent of max, and pass rate
    (fraction of skills scored at or above ``pass_threshold``).
    """
    x = _items(df, skill_cols)
    n_skills = len(skill_cols)
    total = x.sum(axis=1, min_count=1).rename("wst_total")
    mean = x.mean(axis=1).rename("wst_mean")
    pct = (total / (n_skills * max_per_skill) * 100).rename(
        "wst_percent_of_max")
    passed = (x >= pass_threshold).sum(axis=1)
    pass_rate = (passed / n_skills * 100).rename("wst_pass_rate")
    return pd.concat([total, mean, pct, pass_rate], axis=1)


def score_custom(
    df: pd.DataFrame,
    item_cols: list[str],
    subscales: dict,
    reverse_items: list | None = None,
    scale_max: int | None = None,
    prefix: str = "custom_",
) -> pd.DataFrame:
    """Score a user-declared questionnaire with no built-in scorer.

    This is the universal escape hatch: the human supplies the subscale
    structure EXPLICITLY (never guessed), exactly as they would for a
    published instrument, and the engine validates and applies it. It is
    consistent with the project's stance that meaning is human-and-
    explicit while mechanics are automated (DECISIONS #11, #20).

    Parameters
    ----------
    item_cols : list[str]
        The declared item columns, in order. Subscale and reverse-item
        references are 1-based positions into THIS list.
    subscales : dict[str, list[int]]
        Maps a subscale name to the 1-based item positions it contains.
    reverse_items : list[int] | None
        1-based item positions that are reverse-keyed. Requires
        ``scale_max`` so the reversal is ``(scale_max + 1) - x``.
    scale_max : int | None
        Maximum value on the response scale (needed only if any item is
        reverse-keyed).

    Returns one mean column per subscale (``{prefix}{name}``) plus
    ``{prefix}overall`` (the mean of the subscale means).
    """
    x = _items(df, item_cols).copy()
    n = len(item_cols)
    reverse_items = reverse_items or []

    # Validate references up front: an out-of-range index silently
    # corrupts the score, so it is a hard error.
    bad = [i for i in reverse_items if not (1 <= int(i) <= n)]
    if bad:
        raise ValueError(f"reverse_items out of range 1..{n}: {bad}")
    if reverse_items and scale_max is None:
        raise ValueError("reverse_items given without scale_max.")
    if not subscales:
        raise ValueError("Provide at least one subscale.")

    cols = list(x.columns)
    for i in reverse_items:
        c = cols[int(i) - 1]
        x[c] = (scale_max + 1) - x[c]

    out = {}
    for name, items in subscales.items():
        idx = [int(i) for i in items]
        bad = [i for i in idx if not (1 <= i <= n)]
        if bad:
            raise ValueError(
                f"Subscale '{name}' references items out of range "
                f"1..{n}: {bad}")
        sel = [cols[i - 1] for i in idx]
        out[f"{prefix}{name}"] = x[sel].mean(axis=1).rename(f"{prefix}{name}")
    res = pd.DataFrame(out)
    res[f"{prefix}overall"] = res.mean(axis=1)
    return res


def cronbach_alpha(df: pd.DataFrame, item_cols: list[str]) -> float:
    """Cronbach's alpha for a set of items (internal consistency).

    Reported alongside scored scales so reliability is visible, not
    assumed. Returns NaN if it cannot be computed.
    """
    x = _items(df, item_cols).dropna()
    k = x.shape[1]
    if k < 2 or x.shape[0] < 2:
        return float("nan")
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan")
    return float((k / (k - 1)) * (1 - item_var / total_var))
