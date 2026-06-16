"""
PII-safe dataset model.

The core idea: the moment data enters the engine, anything identifying is
removed from the analysis frame. Participant IDs are replaced with opaque
sequential keys (P0001, P0002, ...). The original-ID -> key crosswalk is
held separately and is the ONLY object that can re-identify a participant;
it is never written to any analysis output. Known-PII and free-text columns
are quarantined: they travel with the Dataset for the user's reference but
are structurally excluded from analysis and export.

This makes de-identification a property of the data model rather than a
step someone has to remember to run on the way out.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


# Columns from common survey platforms (Qualtrics especially) that are
# identifying or operational and must never enter analysis.
_PII_EXACT = {
    "ipaddress", "ip address", "recipientemail", "recipientfirstname",
    "recipientlastname", "externaldatareference", "externalreference",
    "locationlatitude", "locationlongitude", "email", "firstname",
    "lastname", "name", "phone", "phonenumber", "address",
    "responseid", "userlanguage", "distributionchannel",
}
_PII_SUBSTRING = (
    "email", "ipaddress", "latitude", "longitude", "firstname",
    "lastname", "phone",
)
# Operational Qualtrics metadata: not identifying, but never analysis data.
_OPERATIONAL = {
    "startdate", "enddate", "status", "progress", "finished",
    "recordeddate", "duration (in seconds)", "duration(inseconds)",
}

# Column-name fragments that usually indicate a participant identifier.
_ID_HINTS = ("participant_id", "participantid", "participant", "subject_id",
             "subjectid", "subject", "id")


def _canon(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(name or "")).strip().lower()


def _looks_like_id(col: str) -> bool:
    c = _canon(col)
    # Exact-ish identifier names only. We do NOT treat columns that merely
    # contain "id" as IDs (e.g. "video_id", "trial_id") - those canonicalize
    # to something longer than the hint.
    return c in {"participantid", "participant", "subjectid", "subject", "id"}


def _is_pii(col: str) -> bool:
    c = _canon(col)
    raw = str(col).strip().lower()
    if raw in _PII_EXACT or c in {_canon(x) for x in _PII_EXACT}:
        return True
    return any(s in c for s in _PII_SUBSTRING)


def _is_operational(col: str) -> bool:
    raw = str(col).strip().lower()
    c = _canon(col)
    return raw in _OPERATIONAL or c in {_canon(x) for x in _OPERATIONAL}


def _looks_free_text(series: pd.Series) -> bool:
    """Heuristic: object dtype whose non-null values are mostly long or
    highly unique strings. Free-text demographic 'other' fields are a
    common silent PII vector."""
    # Numeric (or numeric-coercible) columns are never free text.
    coerced = pd.to_numeric(series, errors="coerce")
    if coerced.notna().mean() > 0.8:
        return False
    s = series.dropna().astype(str).str.strip()
    s = s[s != ""]                       # ignore blank cells
    if s.empty or not (s.map(type).eq(str).mean() > 0.5):
        return False
    n = len(s)
    lengths = s.str.len()
    uniq_ratio = s.nunique() / n if n else 0
    # Quarantine if values are highly unique, OR typically long, OR any
    # single response is clearly a sentence (a common PII vector even
    # when most rows are blank/"n/a").
    return (
        (uniq_ratio > 0.85 and n > 5)
        or lengths.mean() > 40
        or (lengths.max() > 50 and lengths.mean() > 15)
    )


@dataclass
class Dataset:
    """A de-identified analysis frame plus quarantined reference material.

    Attributes
    ----------
    data : pd.DataFrame
        Analysis-safe frame. Contains the opaque subject key column
        (``subject_key``) and analysis columns only. No PII, ever.
    subject_key : str
        Name of the opaque key column in ``data`` (always 'subject_key').
    quarantined : dict[str, str]
        Map of excluded column name -> reason ('pii', 'operational',
        'free_text', 'identifier'). Kept for transparency; never exported.
    source_hash : str
        SHA-256 of the raw input file, for provenance.
    source_name : str
        Original file name (not full path), for provenance.
    n_subjects : int
        Number of unique participants after de-identification.
    repeated_measures : dict | None
        Set when this frame was produced by a wide->long reshape. Holds
        ``{"condition": <name>, "measures": [<col>, ...]}``. The measure
        columns have one row PER participant PER condition, so comparing
        them between independent groups would average over the condition
        and reintroduce the pseudoreplication this tool forbids; the
        between-subjects path refuses them (see DECISIONS #21).
    transforms : list[dict]
        Ordered record of structural transforms applied to this frame
        (reshape, multi-select expand, ...). Each entry is a small dict
        describing the transform; the export's Provenance sheet renders
        them so any derived column can be traced back (DECISIONS #23).
    """

    data: pd.DataFrame
    subject_key: str
    quarantined: dict = field(default_factory=dict)
    source_hash: str = ""
    source_name: str = ""
    _id_crosswalk: pd.DataFrame | None = field(default=None, repr=False)
    repeated_measures: dict | None = None
    transforms: list = field(default_factory=list)

    @property
    def n_subjects(self) -> int:
        return int(self.data[self.subject_key].nunique())

    @property
    def analysis_columns(self) -> list[str]:
        return [c for c in self.data.columns if c != self.subject_key]

    def export_safe(self) -> pd.DataFrame:
        """Return a frame guaranteed free of identifiers and quarantined
        columns. This is the ONLY frame that should ever be written to a
        shared output."""
        safe = self.data.copy()
        # Belt and braces: assert nothing quarantined slipped in.
        leaked = [c for c in safe.columns if c in self.quarantined]
        if leaked:
            raise RuntimeError(
                f"Refusing to export: quarantined columns present: {leaked}"
            )
        return safe


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(
    path: str | Path,
    sheet: str | int | None = 0,
    subject_col: str | None = None,
) -> Dataset:
    """Load a spreadsheet into a PII-safe :class:`Dataset`.

    Parameters
    ----------
    path : str or Path
        .xlsx / .xls / .csv input.
    sheet : str | int | None
        Sheet name or index for Excel inputs (ignored for CSV).
    subject_col : str | None
        Explicit participant-ID column. Two special values are accepted:

        * ``None`` (default): auto-detect from common identifier names
          and fail loudly if none is found.
        * ``"__already_deidentified__"``: declare the file already has
          no participant identifier (the lab's analysis-ready master
          sheets are commonly like this). The loader assigns synthetic
          sequential keys, one per row. Use this rather than abusing a
          measurement column as a stand-in identifier.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(path, sheet_name=sheet)
    elif path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        raw = pd.read_csv(path, sep=sep)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    raw.columns = [str(c).strip() for c in raw.columns]

    ALREADY_DEID = "__already_deidentified__"

    # 1. Resolve the subject column.
    synthetic_ids = False
    if subject_col == ALREADY_DEID:
        synthetic_ids = True
        sid = None
    elif subject_col is not None:
        if subject_col not in raw.columns:
            raise ValueError(
                f"Specified subject column '{subject_col}' not found. "
                f"Available: {list(raw.columns)}"
            )
        sid = subject_col
        # Refuse a degenerate identifier column (empty or constant)
        # rather than letting the user proceed and silently collapse
        # everyone to one synthetic key.
        col = raw[sid]
        non_null = col.notna().sum()
        n_unique = col.dropna().astype(str).nunique()
        if non_null == 0:
            raise ValueError(
                f"Column '{sid}' is entirely empty and cannot be used "
                f"as a participant identifier. If this file has no "
                f"identifier column (rows are already de-identified), "
                f"declare that explicitly instead of picking a column."
            )
        if n_unique < 2 and len(col) > 1:
            raise ValueError(
                f"Column '{sid}' has only {n_unique} unique value(s) "
                f"across {len(col)} rows and cannot identify "
                f"participants. Pick a different column, or declare "
                f"the file as already de-identified."
            )
    else:
        candidates = [c for c in raw.columns if _looks_like_id(c)]
        if not candidates:
            raise ValueError(
                "No participant-ID column detected. Within-subject and "
                "mixed analyses require one. Re-load specifying "
                "subject_col=... explicitly, or use "
                "subject_col='__already_deidentified__' if the file is "
                "already de-identified. Columns seen: "
                f"{list(raw.columns)}"
            )
        order = {"participantid": 0, "participant": 1, "subjectid": 2,
                 "subject": 3, "id": 4}
        sid = sorted(candidates, key=lambda c: order.get(_canon(c), 9))[0]

    # 2. Build the opaque crosswalk and de-identify.
    raw = raw.copy()
    if synthetic_ids:
        # One synthetic key per row; no crosswalk to a real identifier
        # because there isn't one.
        keys = [f"P{i + 1:04d}" for i in range(len(raw))]
        raw["subject_key"] = keys
        crosswalk = pd.DataFrame(
            {"original_id": ["(none - row " + str(i + 1) + ")"
                             for i in range(len(raw))],
             "subject_key": keys})
    else:
        unique_ids = raw[sid].astype(str)
        ordered = list(dict.fromkeys(unique_ids))
        mapping = {orig: f"P{idx + 1:04d}"
                   for idx, orig in enumerate(ordered)}
        crosswalk = pd.DataFrame(
            {"original_id": list(mapping.keys()),
             "subject_key": list(mapping.values())}
        )
        raw["subject_key"] = unique_ids.map(mapping)

    # 3. Quarantine PII / operational / free-text / the original ID.
    quarantined: dict[str, str] = {}
    for col in list(raw.columns):
        if col in ("subject_key",):
            continue
        if col == sid:
            quarantined[col] = "identifier"
        elif _is_pii(col):
            quarantined[col] = "pii"
        elif _is_operational(col):
            quarantined[col] = "operational"
        elif _looks_free_text(raw[col]):
            quarantined[col] = "free_text"

    analysis_cols = ["subject_key"] + [
        c for c in raw.columns
        if c not in quarantined and c != "subject_key"
    ]
    analysis = raw[analysis_cols].copy()

    return Dataset(
        data=analysis,
        subject_key="subject_key",
        quarantined=quarantined,
        source_hash=_hash_file(path),
        source_name=path.name,
        _id_crosswalk=crosswalk,
    )
