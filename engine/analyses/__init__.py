"""Guided analysis paths. Each path checks assumptions, runs both
parametric and nonparametric tests, reports an effect size with CI,
and produces a plain-language summary plus an APA-style sentence."""

from .comparisons import between_subjects, within_subjects
from .relationships import (correlation, correlation_matrix,
                            participant_summaries)
from .models import ancova, multiple_regression
from .mixed import mixed_design

__all__ = [
    "between_subjects",
    "within_subjects",
    "correlation",
    "correlation_matrix",
    "participant_summaries",
    "ancova",
    "multiple_regression",
    "mixed_design",
]
