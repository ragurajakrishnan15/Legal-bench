"""Synthetic legal evaluation data generator."""

from src.generator.templates import TASK_TEMPLATES, TaskTemplate
from src.generator.pipeline import SyntheticDataGenerator

__all__ = ["SyntheticDataGenerator", "TASK_TEMPLATES", "TaskTemplate"]
