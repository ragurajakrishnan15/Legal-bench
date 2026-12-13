"""Synthetic legal evaluation data generator."""

from src.generator.pipeline import SyntheticDataGenerator
from src.generator.preferences import PreferencePair, build_preference_pairs
from src.generator.templates import TASK_TEMPLATES, TaskTemplate

__all__ = ["TASK_TEMPLATES", "PreferencePair", "SyntheticDataGenerator", "TaskTemplate",
           "build_preference_pairs"]
