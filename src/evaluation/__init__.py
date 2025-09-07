"""
Evaluation module initialization.
"""

from .metrics import LegalEvaluationMetrics, EvaluationResult, LegalDomainMetrics
from .human_eval import HumanEvaluationFramework, HumanAnnotation, EvaluationTask, HumanEvaluationCriteria
from .evaluator import LegalEvaluationOrchestrator, ComprehensiveEvaluationResult

__all__ = [
    'LegalEvaluationMetrics',
    'EvaluationResult',
    'LegalDomainMetrics',
    'HumanEvaluationFramework',
    'HumanAnnotation',
    'EvaluationTask',
    'HumanEvaluationCriteria',
    'LegalEvaluationOrchestrator',
    'ComprehensiveEvaluationResult'
]
