"""
Single source of truth for *what gets computed* and *how the workbook is
laid out*. A run is driven by one :class:`EngineConfig`, loaded from a
commented ``config.yaml`` (or JSON), validated loudly at startup, and
echoed verbatim into the export's Provenance sheet.

Design rules:
  * Defaults reproduce the current behaviour exactly, so an unconfigured
    run is byte-comparable to the old one (DECISIONS #25).
  * Changing the config changes only what is computed / how it is laid
    out - never the statistical math of a comparison that is already
    correct.
  * YAML is optional: if PyYAML is not installed, a JSON config still
    loads (stdlib), so the engine never hard-depends on a new package.

The validator raises :class:`ConfigError` collecting *all* problems at
once (unknown columns, incomplete scale maps, grouping factors with < 2
levels), so a misconfiguration fails before any analysis runs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path


class ConfigError(ValueError):
    """Raised when a config is structurally invalid or does not match the
    dataset. Carries every problem found, not just the first."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("Invalid configuration:\n  - "
                         + "\n  - ".join(self.problems))


# ---- option vocabularies (validated) --------------------------------
_TEST_MODES = {"auto_normality", "parametric", "nonparametric"}
_VARIANCE_TESTS = {"levene_median", "levene_mean", "none"}
_EFFECT_SIZES = {"hedges_g", "cohens_d_av", "both"}
_CI_TARGETS = {"effect_size", "mean_difference", "both"}
_PAIRWISE_GATES = {"always", "omnibus_p_below"}
_MULT_METHODS = {"fdr_bh", "holm", "bonferroni", "none"}
_MULT_SCOPES = {"global", "per_outcome", "per_grouping_factor"}
_MISSING_STRATEGIES = {"listwise_per_comparison"}

_DEFAULT_SHEETS = ["Findings Brief", "Headline Findings", "Full Results",
                   "Methods", "Provenance"]


@dataclass
class OutcomesConfig:
    include: list = field(default_factory=list)   # ANY continuous column
    exclude: list = field(default_factory=list)
    auto_scored_subscales: bool = True            # promote computed subscales
    promote_unmapped_items: bool = False          # raw items never auto-promote


@dataclass
class TestSelectionConfig:
    mode: str = "auto_normality"                  # see _TEST_MODES
    normality_alpha: float = 0.05
    variance_test: str = "levene_median"


@dataclass
class PairwiseConfig:
    gate: str = "omnibus_p_below"                 # always | omnibus_p_below
    threshold: float = 0.10


@dataclass
class MultiplicityConfig:
    method: str = "fdr_bh"                        # fdr_bh|holm|bonferroni|none
    scope: str = "per_grouping_factor"            # global|per_outcome|per_grouping_factor


@dataclass
class OutputConfig:
    sheets: list = field(default_factory=lambda: list(_DEFAULT_SHEETS))
    per_participant_scores: bool = False
    decimals: int = 4


@dataclass
class MissingDataConfig:
    strategy: str = "listwise_per_comparison"
    info_at: float = 0.10
    warn_at: float = 0.25
    block_at: float = 0.50


@dataclass
class EngineConfig:
    grouping_factors: list = field(default_factory=list)
    interactions: list = field(default_factory=list)
    outcomes: OutcomesConfig = field(default_factory=OutcomesConfig)
    scales: dict = field(default_factory=dict)    # explicit item->subscale maps
    test_selection: TestSelectionConfig = field(
        default_factory=TestSelectionConfig)
    effect_size: str = "hedges_g"                 # hedges_g|cohens_d_av|both
    ci_target: str = "effect_size"                # effect_size|mean_difference|both
    pairwise: PairwiseConfig = field(default_factory=PairwiseConfig)
    multiplicity: MultiplicityConfig = field(default_factory=MultiplicityConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    missing_data: MissingDataConfig = field(default_factory=MissingDataConfig)

    # ---- loading -----------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict | None) -> "EngineConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(
                [f"unknown top-level config key '{k}'" for k in sorted(unknown)])

        def sub(key, klass):
            raw = d.get(key)
            if raw is None:
                return klass()
            if not isinstance(raw, dict):
                raise ConfigError([f"'{key}' must be a mapping."])
            bad = set(raw) - {f.name for f in fields(klass)}
            if bad:
                raise ConfigError(
                    [f"unknown key '{b}' under '{key}'" for b in sorted(bad)])
            return klass(**raw)

        return cls(
            grouping_factors=list(d.get("grouping_factors", []) or []),
            interactions=list(d.get("interactions", []) or []),
            outcomes=sub("outcomes", OutcomesConfig),
            scales=dict(d.get("scales", {}) or {}),
            test_selection=sub("test_selection", TestSelectionConfig),
            effect_size=d.get("effect_size", "hedges_g"),
            ci_target=d.get("ci_target", "effect_size"),
            pairwise=sub("pairwise", PairwiseConfig),
            multiplicity=sub("multiplicity", MultiplicityConfig),
            output=sub("output", OutputConfig),
            missing_data=sub("missing_data", MissingDataConfig),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "EngineConfig":
        path = Path(path)
        text = path.read_text()
        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:                       # pragma: no cover
                raise ConfigError([
                    "Config is YAML but PyYAML is not installed. Install "
                    "pyyaml, or supply the same config as .json."]) from e
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            raise ConfigError(["Config root must be a mapping/object."])
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        return asdict(self)

    def provenance_lines(self) -> list:
        """Flat ``(key, value)`` pairs of the fully-resolved config for the
        Provenance sheet, so a run is reproducible from the workbook."""
        out: list = []

        def walk(prefix, obj):
            if is_dataclass(obj):
                obj = asdict(obj)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    walk(f"{prefix}.{k}" if prefix else k, v)
            else:
                out.append((f"config.{prefix}", _fmt(obj)))

        for f in fields(self):
            walk(f.name, getattr(self, f.name))
        return out


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v) if v else "(none)"
    if isinstance(v, dict):
        return json.dumps(v, default=str) if v else "(none)"
    return str(v)


# ---- validation against a real dataset ------------------------------

def validate(config: EngineConfig, available_columns, dataset=None) -> None:
    """Raise :class:`ConfigError` (collecting ALL problems) if the config
    references unknown columns, declares incomplete scale maps, or names a
    grouping factor with fewer than two levels. ``dataset`` (optional) is
    used to count levels; without it, level checks are skipped."""
    cols = set(map(str, available_columns))
    problems: list = []

    if not config.grouping_factors:
        problems.append("grouping_factors is empty; at least one is required.")
    for g in config.grouping_factors:
        if g not in cols:
            problems.append(f"grouping factor '{g}' is not a column.")
        elif dataset is not None:
            n = int(dataset.data[g].dropna().nunique())
            if n < 2:
                problems.append(
                    f"grouping factor '{g}' has {n} level(s); need >= 2.")

    for inter in config.interactions:
        parts = [p.strip() for p in str(inter).split("*")]
        if len(parts) < 2:
            problems.append(
                f"interaction '{inter}' must reference 2+ factors (A*B).")
        for p in parts:
            if p not in cols:
                problems.append(f"interaction '{inter}' references unknown "
                                f"column '{p}'.")

    for c in config.outcomes.include:
        if c not in cols:
            problems.append(f"outcomes.include lists unknown column '{c}'.")
    for c in config.outcomes.exclude:
        if c not in cols:
            problems.append(f"outcomes.exclude lists unknown column '{c}'.")

    # Scale maps: every declared item must be a real column (an incomplete
    # or mistyped map silently corrupts a subscale, which this tool exists
    # to prevent).
    for scale, spec in (config.scales or {}).items():
        items = _scale_items(spec)
        missing = [i for i in items if i not in cols]
        if missing:
            problems.append(
                f"scale '{scale}' maps to columns not in the data: {missing}.")

    # Enumerated options.
    _check_enum(problems, "test_selection.mode",
                config.test_selection.mode, _TEST_MODES)
    _check_enum(problems, "test_selection.variance_test",
                config.test_selection.variance_test, _VARIANCE_TESTS)
    _check_enum(problems, "effect_size", config.effect_size, _EFFECT_SIZES)
    _check_enum(problems, "ci_target", config.ci_target, _CI_TARGETS)
    _check_enum(problems, "pairwise.gate", config.pairwise.gate,
                _PAIRWISE_GATES)
    _check_enum(problems, "multiplicity.method",
                config.multiplicity.method, _MULT_METHODS)
    _check_enum(problems, "multiplicity.scope",
                config.multiplicity.scope, _MULT_SCOPES)
    _check_enum(problems, "missing_data.strategy",
                config.missing_data.strategy, _MISSING_STRATEGIES)
    for name in config.output.sheets:
        if name not in _DEFAULT_SHEETS:
            problems.append(f"output.sheets lists unknown sheet '{name}'.")

    if problems:
        raise ConfigError(problems)


def _check_enum(problems, name, value, allowed):
    if value not in allowed:
        problems.append(
            f"{name}='{value}' is not one of {sorted(allowed)}.")


def _scale_items(spec) -> list:
    """Flatten a scale spec's declared item columns (lists of column names
    nested under subscale keys). Prefix-style specs (SPGQ) declare no
    explicit items and contribute none."""
    items: list = []
    if isinstance(spec, dict):
        for v in spec.values():
            if isinstance(v, list):
                items.extend(str(x) for x in v if isinstance(x, (str,)))
    return items
