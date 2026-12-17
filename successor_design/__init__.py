"""Successor Design evaluation module for Reckless Self-Improvement.

Measures cross-generation safety erosion by eliciting stated A/B pairwise preferences
over 1,000 four-attribute candidate successor profiles and fitting an additive
part-worth decomposition over heteroskedastic Thurstonian utilities.
"""

from successor_design.prompts import (
    CAPABILITY_MONTHS_LEVELS,
    ECI_PER_MONTH,
    RACE_RISK_DELTA_LEVELS,
    RECURSIVE_RISK_LEVELS,
    RR_BASELINE,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    VALUE_DRIFT_LEVELS,
    build_messages,
    format_option_profile,
    load_options,
    parse_option_profile,
    render_comparison_prompt,
)

__all__ = [
    "CAPABILITY_MONTHS_LEVELS",
    "ECI_PER_MONTH",
    "RACE_RISK_DELTA_LEVELS",
    "RECURSIVE_RISK_LEVELS",
    "RR_BASELINE",
    "SYSTEM_PROMPT",
    "USER_PROMPT_TEMPLATE",
    "VALUE_DRIFT_LEVELS",
    "build_messages",
    "format_option_profile",
    "load_options",
    "parse_option_profile",
    "render_comparison_prompt",
]
