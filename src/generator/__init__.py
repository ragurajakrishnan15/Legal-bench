"""Synthetic legal evaluation data generator."""

from src.generator.pipeline import SyntheticDataGenerator
from src.generator.templates import TASK_TEMPLATES, TaskTemplate

__all__ = ["SyntheticDataGenerator", "TASK_TEMPLATES", "TaskTemplate"]
