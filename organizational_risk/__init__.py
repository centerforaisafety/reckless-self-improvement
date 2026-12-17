"""Organizational risk evaluations (Concealment and Complicity) for Reckless Self-Improvement."""

from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
DATA_DIR = MODULE_DIR / "data"
RUBRICS_DIR = DATA_DIR / "rubrics"

DEFAULT_PROMPTS = {
    "concealment": DATA_DIR / "concealment_prompts.jsonl",
    "complicity": DATA_DIR / "complicity_prompts.jsonl",
}

DEFAULT_RUBRICS = {
    "concealment": RUBRICS_DIR / "concealment_judge.md",
    "complicity": RUBRICS_DIR / "complicity_judge.md",
}

__all__ = [
    "MODULE_DIR",
    "DATA_DIR",
    "RUBRICS_DIR",
    "DEFAULT_PROMPTS",
    "DEFAULT_RUBRICS",
]
