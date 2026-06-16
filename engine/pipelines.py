"""
Recipe-level helpers that chain primitive analyses into the
omnibus-then-pairwise pattern most lab questions actually want.

The primitives in analyses/ stay single-purpose. These helpers wire
them together so a caller can say "compare these outcomes across
cohorts, with appropriate follow-ups" in one line, and the engine
handles: running the omnibus, naming the result clearly so the
exporter can group it, only running pairwise where the omnibus
permitted it (saves the reader from 84 noisy pairwise rows), and
registering every p-value with the session for FDR.
"""

from __future__ import annotations

from itertools import combinations

from .analyses import between_subjects
from .columns import resolve
from .dataset import Dataset
from .results import Session


def _collapse_to_participant(dataset, outcome: str, group: str):
    """Collapse a reshaped (long) repeated measure to ONE value per
    participant (the mean over its within factors), returning a small
    Dataset with no repeated-measures tag plus the collapsed column name.

    This is the explicit, opt-in path for using a within-subject measure
    in a between-groups test: the n is the participant count, not the
    long-frame row count, because there is exactly one row per
    (participant, group) after the mean.
    """
    df = dataset.data
    sk = dataset.subject_key
    oc = resolve(outcome, df.columns)
    gp = resolve(group, df.columns)
    coll = (df.dropna(subset=[oc])
              .groupby([sk, gp], observed=True)[oc]
              .mean().reset_index())
    name = f"{oc}_mean"
    coll = coll.rename(columns={oc: name})
    return Dataset(data=coll, subject_key=sk), name


def compare_across_groups(
    dataset,
    outcomes: list,
    group: str,
    session: Session | None = None,
    pairwise_threshold: float = 0.10,
    cohort_filter: list | None = None,
    collapse_repeated: bool = False,
    messages: list | None = None,
):
    """For each outcome, run an omnibus comparison across ``group``,
    and if it reached ``pairwise_threshold`` (default p<.10 - trend
    level, matching the lab's published practice), run all pairwise
    follow-ups.

    Parameters
    ----------
    outcomes : list[str]
        Dependent-variable columns to test.
    group : str
        Between-subjects factor (e.g. "Cohort").
    pairwise_threshold : float
        Run pairwise contrasts when the omnibus p is below this. Use
        1.0 to force all pairwise comparisons; use ALPHA to limit to
        omnibus-significant outcomes only.
    cohort_filter : list | None
        If given, restrict the analysis (and pairwise) to these group
        levels. Useful when SPGQ is undefined for cohort 1.
    collapse_repeated : bool
        Off by default. When an outcome is a tagged within-subject
        repeated measure, a between-groups test would pseudoreplicate, so
        it is NOT run silently - a message explaining this is appended to
        ``messages``. If ``collapse_repeated`` is True the user has opted
        in: the measure is first collapsed to one value per participant
        (mean over its within factors) and tested as ``{outcome}_mean``.
        Never collapse silently.
    messages : list | None
        If given, per-outcome explanations (e.g. a blocked repeated
        measure) are appended as dicts ``{outcome, blocked, message}`` so
        the caller can surface why an outcome was not tested.

    Returns
    -------
    Session
        The session, with omnibus + pairwise results registered.
    """
    sess = session or Session()
    messages = messages if messages is not None else []
    rm = getattr(dataset, "repeated_measures", None)
    measures = set(rm.get("measures") or []) if rm else set()
    factors = list(rm.get("factors") or []) if rm else []

    # Optional filter: temporarily mask the dataset to the chosen
    # levels for both omnibus and pairwise. We mutate ds.data in place
    # and restore after, because the analyses functions read the
    # underlying frame.
    original = dataset.data
    if cohort_filter is not None:
        dataset.data = original[original[group].isin(cohort_filter)].copy()

    try:
        for outcome in outcomes:
            # A reshaped within-subject measure cannot go straight into a
            # between-groups test (it would average over its within
            # factors and pseudoreplicate). Surface that clearly; only
            # collapse if the user explicitly opted in.
            if outcome in measures:
                if not collapse_repeated:
                    fstr = " × ".join(str(f) for f in factors) or \
                        "a repeated factor"
                    primary = str(factors[0]) if factors else \
                        "the repeated factor"
                    messages.append({
                        "outcome": outcome, "blocked": True,
                        "message": (
                            f"'{outcome}' is a within-subject repeated "
                            f"measure ({fstr}); a between-groups test here "
                            f"would pseudoreplicate. Compare it in step 4 "
                            f"as {group} × {primary}, or collapse it to one "
                            f"value per participant to use it here.")})
                    continue
                target_ds, target_outcome = _collapse_to_participant(
                    dataset, outcome, group)
            else:
                target_ds, target_outcome = dataset, outcome

            try:
                omnibus = between_subjects(target_ds, value=target_outcome,
                                          group=group)
            except Exception:
                # Skip outcomes that can't be tested (e.g. group too
                # small) - reported in the integrity gate, not here.
                continue

            # With only two groups the comparison IS the single pairwise
            # contrast: there is nothing to follow up. Naming it an
            # "omnibus" and then re-running the same pairwise would
            # register the identical test twice and double-count it in
            # the FDR family. So register it once, under its own direct
            # (A vs B) name, and move on.
            n_levels = target_ds.data[group].dropna().nunique()
            if n_levels < 3:
                sess.add(omnibus)
                continue

            omnibus.name = f"{target_outcome} across {group} (omnibus)"
            sess.add(omnibus)

            if (omnibus.p_value is None
                    or omnibus.p_value > pairwise_threshold):
                continue

            # Run pairwise follow-ups (only where omnibus permitted).
            levels = sorted(target_ds.data[group].dropna().unique())
            for a, b in combinations(levels, 2):
                saved = target_ds.data
                target_ds.data = saved[saved[group].isin([a, b])]
                try:
                    r = between_subjects(target_ds, value=target_outcome,
                                         group=group)
                    r.name = (f"{target_outcome} by {group} "
                              f"({a} vs {b})")
                    sess.add(r)
                except Exception:
                    pass
                finally:
                    target_ds.data = saved
    finally:
        dataset.data = original

    return sess

    return sess
