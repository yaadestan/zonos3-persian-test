"""Persian text front end: normalization, spoken numbers, ezafe and short vowels."""

from .pipeline import LEVELS, prepare, similarity

__all__ = ["LEVELS", "prepare", "similarity"]
