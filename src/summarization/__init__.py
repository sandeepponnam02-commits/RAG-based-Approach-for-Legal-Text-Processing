"""
Summarization module initialization.
"""

from .pegasus_summarizer import LegalPegasusSummarizer, SummaryResult
from .post_processor import LegalSummaryPostProcessor, ValidationResult

__all__ = [
    'LegalPegasusSummarizer',
    'SummaryResult',
    'LegalSummaryPostProcessor',
    'ValidationResult'
]
