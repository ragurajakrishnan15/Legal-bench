"""Evaluation harness: rubrics, graders, and score aggregation."""

from src.evaluator.grader import Grader, HeuristicGrader, LLMGrader, get_grader
from src.evaluator.rubrics import get_rubric
from src.evaluator.scorer import aggregate, bootstrap_ci, compare_models, label_for

__all__ = ["Grader", "HeuristicGrader", "LLMGrader", "aggregate", "bootstrap_ci",
           "compare_models", "get_grader", "get_rubric", "label_for"]
