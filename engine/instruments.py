"""
Instrument templates.

This replaces the lab's old manual "paste the Qualtrics block into a
master input in a known column order" workflow. Instead, the user
declares once - per study - which columns belong to which scored
instrument (SUS, SPGQ, GUESS-55, IEQ, Wheelchair Skills Test). The
declaration is:

  * validated against the instrument's expected item count before any
    score is produced (a wrong count is blocked, not silently scored);
  * formatting-tolerant (sus_1 / SUS_1 / "SUS 1" resolve to the same
    column via engine.columns.resolve);
  * saved to a small JSON template file so next year's export - with
    different Qualtrics question IDs - only needs the columns
    re-pointed, not the logic rewritten.

A template never auto-guesses which columns are an instrument. Mapping
columns to an instrument is a semantic decision and stays with the
human; the engine only checks and scores what was declared. This is the
same principle as column resolution: formatting is mechanical and
automatic, meaning is human and explicit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import scoring
from .columns import resolve, ColumnNotFound


# Each instrument declares: how many item columns it expects (or None if
# variable), the scorer, and how the declared columns are passed to it.
# "ordered" instruments care about item order (SUS items 1..10, GUESS
# items 1..55); "prefix" instruments are discovered by name pattern.
INSTRUMENTS = {
    "sus": {
        "label": "System Usability Scale (SUS)",
        "n_items": 10,
        "ordered": True,
        "scale": "1-5 Likert",
        "note": "Exactly 10 items, in survey order (item 1 first).",
    },
    "spgq": {
        "label": "Social Presence Gaming Questionnaire (SPGQ)",
        "n_items": None,
        "ordered": False,
        "scale": "1-5 Likert",
        "note": ("Empathy, Negative-feelings and Behavioural items. "
                 "Provide them grouped; subscale split is by the "
                 "spgq_e / spgq_n / spgq_b prefixes."),
    },
    "guess55": {
        "label": "Game User Experience Satisfaction Scale (GUESS-55)",
        "n_items": 55,
        "ordered": True,
        "scale": "1-7 Likert",
        "note": ("55 items in official order (item 1 first). Item 15 is "
                 "reverse-keyed automatically. Item 38 may be absent."),
    },
    "ieq": {
        "label": "Immersive Experience Questionnaire (IEQ)",
        "n_items": 31,
        "ordered": True,
        "scale": "1-7 Likert",
        "note": ("31 items in survey order. Reverse-keyed items and "
                 "component grouping follow the published structure; "
                 "confirm item order matches this survey."),
    },
    "ueq": {
        "label": "User Experience Questionnaire (UEQ)",
        "n_items": 26,
        "ordered": True,
        "scale": "1-7 semantic differential",
        "note": ("26 items in official UEQ order (item 1 first). "
                 "Per-item polarity (which scales are reverse-keyed) is "
                 "fixed and taken from the lab's validated code; the "
                 "raw 1-7 responses become -3..+3 scale means."),
    },
    "wst": {
        "label": "Wheelchair Skills Test (Dalhousie)",
        "n_items": None,
        "ordered": True,
        "scale": "0-3 ordinal per skill",
        "note": ("One column per skill, each scored 0-3. Order does not "
                 "affect the total/mean/pass-rate."),
    },
    "nasa_tlx": {
        "label": "NASA-TLX (raw, unweighted)",
        "n_items": 6,
        "ordered": True,
        "scale": "6 dimensions on a 0-20 or 0-100 scale",
        "needs_config": True,
        "note": ("The six TLX dimensions (Mental, Physical, Temporal, "
                 "Performance, Effort, Frustration), in any order. Set "
                 "the response-scale maximum (21-point 0-20, or 0-100); "
                 "values are rescaled to 0-100 and averaged (Raw TLX). "
                 "Performance is scored as recorded - if your survey "
                 "anchors it 'good->poor', reverse it in the source "
                 "first."),
    },
    "edinburgh": {
        "label": "Edinburgh Handedness Inventory",
        "n_items": None,
        "ordered": True,
        "scale": "per item: Always Left .. Always Right (or 1-5)",
        "note": ("One column per activity (writing, drawing, ...). Each "
                 "answer maps to right/left preference points - text "
                 "('Always Right' .. 'Always Left') or numeric 5..1. "
                 "Returns the laterality quotient (-100..+100) and a "
                 "Right/Left/Ambidextrous class."),
    },
    "custom": {
        "label": "Custom questionnaire (you define the subscales)",
        "n_items": None,
        "ordered": True,
        "scale": "you specify",
        "needs_config": True,
        "note": ("For any instrument without a built-in scorer. Select "
                 "the items in order, then declare the subscales "
                 "(which item numbers belong to each), any reverse-keyed "
                 "items, and the scale maximum. Nothing is guessed - you "
                 "supply the structure, the engine validates and scores "
                 "it."),
    },
}


def validate_custom_config(n_items: int, config: dict | None) -> list[str]:
    """Validate a custom instrument's subscale spec against the number
    of declared items. Returns a list of error messages (empty == ok).

    A bad spec (item index out of range, empty subscales, reverse
    without a scale max) silently corrupts the score, so it blocks
    scoring just like a wrong item count does for built-in instruments.
    """
    msgs: list[str] = []
    config = config or {}
    subs = config.get("subscales") or {}
    rev = config.get("reverse_items") or []
    smax = config.get("scale_max")

    if not subs:
        msgs.append("Declare at least one subscale (name -> item numbers).")
    for name, items in subs.items():
        if not items:
            msgs.append(f"Subscale '{name}' has no items.")
            continue
        bad = [i for i in items if not (1 <= int(i) <= n_items)]
        if bad:
            msgs.append(
                f"Subscale '{name}' references items {bad} outside the "
                f"valid range 1..{n_items}.")
    bad_rev = [i for i in rev if not (1 <= int(i) <= n_items)]
    if bad_rev:
        msgs.append(
            f"Reverse-keyed items {bad_rev} are outside 1..{n_items}.")
    if rev and smax is None:
        msgs.append("Reverse-keyed items need a scale maximum so the "
                    "reversal (max + 1 - x) is defined.")
    return msgs


@dataclass
class TemplateValidation:
    instrument: str
    ok: bool
    resolved: list = field(default_factory=list)
    messages: list = field(default_factory=list)


def validate_mapping(instrument: str, columns: list[str],
                      available: list[str],
                      config: dict | None = None) -> TemplateValidation:
    """Resolve declared columns and check the count BEFORE scoring.

    A wrong item count is a blocking error: scoring a mis-declared
    instrument silently corrupts every downstream result, which is
    exactly what this project exists to prevent.

    ``config`` carries extra structure for instruments that need it
    (currently the ``custom`` instrument's subscale spec). It is
    validated here too, because a bad spec is as corrupting as a wrong
    count.
    """
    if instrument not in INSTRUMENTS:
        return TemplateValidation(
            instrument, False, [],
            [f"Unknown instrument '{instrument}'. "
             f"Known: {', '.join(INSTRUMENTS)}."])
    spec = INSTRUMENTS[instrument]
    resolved, msgs, ok = [], [], True

    for c in columns:
        try:
            resolved.append(resolve(c, available))
        except ColumnNotFound as e:
            ok = False
            sug = getattr(e, "suggestions", [])
            msgs.append(
                f"Column '{c}' not found"
                + (f" - did you mean: {', '.join(sug)}?" if sug else "."))

    if len(set(resolved)) != len(resolved):
        ok = False
        dupes = sorted({c for c in resolved if resolved.count(c) > 1})
        msgs.append(f"The same column is mapped more than once: {dupes}.")

    exp = spec["n_items"]
    if exp is not None and len(columns) != exp:
        ok = False
        msgs.append(
            f"{spec['label']} expects exactly {exp} item columns; "
            f"{len(columns)} were provided. Scoring is blocked until "
            f"the count matches (a mis-declared instrument silently "
            f"corrupts results).")
    elif exp is None and len(columns) < 2:
        ok = False
        msgs.append(f"{spec['label']} needs at least 2 item columns.")

    if instrument == "custom":
        cfg_msgs = validate_custom_config(len(columns), config)
        if cfg_msgs:
            ok = False
            msgs.extend(cfg_msgs)

    if instrument == "nasa_tlx" and config:
        if "raw_scale_max" in config:
            try:
                if float(config["raw_scale_max"]) <= 0:
                    raise ValueError
            except (TypeError, ValueError):
                ok = False
                msgs.append("NASA-TLX response-scale maximum must be a "
                            "positive number (e.g. 20 or 100).")
        if config.get("reverse_performance"):
            try:
                pi = int(config.get("performance_item", 4))
                if not (1 <= pi <= 6):
                    raise ValueError
            except (TypeError, ValueError):
                ok = False
                msgs.append("To reverse Performance, say which of the 6 "
                            "items it is (1-6).")

    if ok:
        msgs.append(
            f"{spec['label']}: {len(resolved)} columns mapped and "
            f"validated ({spec['scale']}).")
    return TemplateValidation(instrument, ok, resolved, msgs)


def _renumber(df: pd.DataFrame, resolved: list[str],
               prefix: str) -> pd.DataFrame:
    """Return a frame whose declared columns are renamed to the
    canonical {prefix}{n} the scorers expect, in the declared order.
    The original frame is untouched."""
    work = df.copy()
    rename = {col: f"{prefix}{i + 1}" for i, col in enumerate(resolved)}
    # Drop any pre-existing canonical names to avoid collisions, then
    # rename the declared columns into place.
    canon_targets = set(rename.values())
    work = work.drop(columns=[c for c in work.columns
                              if c in canon_targets
                              and c not in rename], errors="ignore")
    return work.rename(columns=rename)


def score_instrument(instrument: str, df: pd.DataFrame,
                      resolved: list[str],
                      config: dict | None = None) -> pd.DataFrame:
    """Score a validated instrument and return its subscale frame.

    Assumes ``resolved`` already passed :func:`validate_mapping`.
    ``config`` supplies extra structure for instruments that need it
    (the ``custom`` instrument's subscale spec).
    """
    if instrument == "sus":
        s = scoring.score_sus(df, resolved)
        return s.to_frame()
    if instrument == "spgq":
        # SPGQ scorer discovers e/n/b by prefix; rename declared
        # columns to spgq_eN/nN/bN is not possible without knowing the
        # split, so require the source columns already carry the
        # spgq_e/n/b prefixes (the lab's convention) and pass through.
        missing = [c for c in resolved
                   if not str(c).lower().startswith("spgq_")]
        if missing:
            raise ValueError(
                "SPGQ items must carry spgq_e* / spgq_n* / spgq_b* "
                f"names so subscales can be split; offending: {missing}")
        return scoring.score_spgq(df)
    if instrument == "guess55":
        work = _renumber(df, resolved, "guess_")
        return scoring.score_guess55(work, prefix="guess_")
    if instrument == "ieq":
        work = _renumber(df, resolved, "ieq_")
        return scoring.score_ieq(work, prefix="ieq_")
    if instrument == "ueq":
        work = _renumber(df, resolved, "ueq_")
        return scoring.score_ueq(work, prefix="ueq_")
    if instrument == "wst":
        return scoring.score_wheelchair_skills(df, resolved)
    if instrument == "nasa_tlx":
        config = config or {}
        smax = config.get("raw_scale_max", 20)
        rev = ([int(config.get("performance_item", 4))]
               if config.get("reverse_performance") else [])
        s = scoring.score_nasa_tlx(df, resolved, raw_scale_max=float(smax),
                                   reverse_items=rev)
        # Name the column for the convention used, so the output itself
        # records whether Performance was reversed. "_workload" = all six
        # in the higher-is-more-load direction; "_raw" = as recorded.
        s = s.rename("nasa_tlx_workload" if rev else "nasa_tlx_raw")
        return s.to_frame()
    if instrument == "edinburgh":
        return scoring.score_edinburgh_handedness(df, resolved)
    if instrument == "custom":
        config = config or {}
        subs = {name: [int(i) for i in items]
                for name, items in (config.get("subscales") or {}).items()}
        rev = [int(i) for i in (config.get("reverse_items") or [])]
        return scoring.score_custom(
            df, resolved, subscales=subs, reverse_items=rev,
            scale_max=config.get("scale_max"), prefix="custom_")
    raise ValueError(f"Unknown instrument '{instrument}'.")


# ---- Template persistence -------------------------------------------

def save_template(path: str | Path, study_name: str,
                   mappings: dict, configs: dict | None = None) -> Path:
    """Persist a study's instrument->columns mapping as JSON.

    ``mappings`` is ``{instrument: [original column names]}`` using the
    names as they appeared in the source file, so a future export with
    differently-formatted names still resolves via the column resolver.
    ``configs`` is ``{instrument: config-dict}`` for instruments that
    carry extra structure (the ``custom`` subscale spec); it is saved so
    a reused template re-scores identically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "study": study_name,
        "format_version": 1,
        "mappings": mappings,
        "configs": configs or {},
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_template(path: str | Path) -> dict:
    path = Path(path)
    data = json.loads(path.read_text())
    if "mappings" not in data:
        raise ValueError(f"{path} is not a valid instrument template.")
    return data


def apply_template(template: dict, available: list[str]) -> dict:
    """Re-validate a saved template against a new file's columns.

    Returns ``{instrument: TemplateValidation}`` so the UI can show
    which instruments still resolve and which need their columns
    re-pointed (the only manual step on a new export).
    """
    out = {}
    configs = template.get("configs", {})
    for inst, cols in template.get("mappings", {}).items():
        out[inst] = validate_mapping(inst, cols, available,
                                     config=configs.get(inst))
    return out
