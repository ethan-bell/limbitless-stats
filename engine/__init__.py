"""
Limbitless Universal Statistical Analysis Engine
================================================

A conservative, assumption-checked statistics engine designed to outlive
its author. The engine knows nothing about any user interface; it can be
driven from a script, a notebook, or the bundled web shell.

Design principles (see docs/DECISIONS.md for the full rationale):

  1. PII-safe by construction. Identifiers are stripped at ingest and
     never exist in the analysis layer, so they cannot leak on export.
  2. Conservatism over output. The engine declines or warns rather than
     silently running an analysis whose assumptions are violated or whose
     sample size is too small.
  3. Transparent decision logic. Every result records which test was run
     and the reason it was chosen.
  4. Assumption checks are the analysis, not an optional add-on.
  5. Multiplicity is handled by default, not on request.

Public version is intentionally simple and independent of any UI.
"""

__version__ = "1.0.0"

from .dataset import Dataset, load_dataset
from .integrity import IntegrityReport, check_integrity
from .instruments import (
    INSTRUMENTS, validate_mapping, score_instrument,
    save_template, load_template, apply_template,
)
from .pipelines import compare_across_groups
from .config import EngineConfig, validate as validate_config, ConfigError
from .plan import build_plan, Plan

__all__ = [
    "__version__",
    "Dataset",
    "load_dataset",
    "IntegrityReport",
    "check_integrity",
    "INSTRUMENTS",
    "validate_mapping",
    "score_instrument",
    "save_template",
    "load_template",
    "apply_template",
    "compare_across_groups",
    "EngineConfig",
    "validate_config",
    "ConfigError",
    "build_plan",
    "Plan",
]
