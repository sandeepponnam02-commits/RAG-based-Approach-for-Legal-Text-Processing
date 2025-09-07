"""
Post-processing and validation for legal document summaries.
Ensures accuracy, completeness, and legal compliance.
"""

import re
import logging
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from .pegasus_summarizer import SummaryResult


@dataclass
class ValidationResult:
    """Result from summary validation."""
    is_valid: bool
    confidence: float
    issues: List[str]
    warnings: List[str]
    suggestions: List[str]
    corrected_summary: Optional[str] = None


class LegalSummaryPostProcessor:
    """
    Post-processor for legal document summaries.
    Validates accuracy, completeness, and legal appropriateness.
    """
    
    def __init__(
        self,
        min_summary_length: int = 20,
        max_compression_ratio: float = 0.8,
        min_compression_ratio: float = 0.05,
        preserve_entities: bool = True
    ):
        """
        Initialize post-processor.
        
        Args:
            min_summary_length: Minimum acceptable summary length in words
            max_compression_ratio: Maximum compression ratio
            min_compression_ratio: Minimum compression ratio
            preserve_entities: Whether to check entity preservation
        """
        self.min_summary_length = min_summary_length
        self.max_compression_ratio = max_compression_ratio
        self.min_compression_ratio = min_compression_ratio
        self.preserve_entities = preserve_entities
        
        # Critical legal terms that should be preserved
        self.critical_legal_terms = {
            'plaintiff', 'defendant', 'contract', 'breach', 'damages',
            'negligence', 'liability', 'court', 'statute', 'evidence',
            'precedent', 'jurisdiction', 'appeal', 'motion', 'ruling'
        }
        
        # Legal disclaimers and warnings
        self.required_disclaimers = [
            "This summary is for informational purposes only",
            "Consult qualified legal counsel for specific advice",
            "This does not constitute legal advice"
        ]
        
        # Problematic phrases that should be flagged
        self.problematic_phrases = [
            r'\b(?:definitely|certainly|guaranteed|absolutely)\s+(?:will|won|lose)\b',
            r'\b(?:always|never)\s+(?:wins?|loses?|succeeds?|fails?)\b',
            r'\bguaranteed\s+outcome\b',
            r'\b(?:impossible|certain)\s+(?:victory|defeat)\b'
        ]
        
        self.logger = logging.getLogger(__name__)
    
    def validate_summary(
        self,
        summary_result: SummaryResult,
        require_disclaimers: bool = False
    ) -> ValidationResult:
        """
        Validate a legal summary for accuracy and completeness.
        
        Args:
            summary_result: Summary to validate
            require_disclaimers: Whether to require legal disclaimers
            
        Returns:
            Validation result with issues and suggestions
        """
        issues = []
        warnings = []
        suggestions = []
        
        summary = summary_result.summary
        original = summary_result.original_text
        
        # 1. Check summary length
        word_count = len(summary.split())
        if word_count < self.min_summary_length:
            issues.append(f"Summary too short ({word_count} words, minimum: {self.min_summary_length})")
        
        # 2. Check compression ratio
        compression = summary_result.compression_ratio
        if compression > self.max_compression_ratio:
            warnings.append(f"Low compression ratio ({compression:.2f}), summary may be too long")
        elif compression < self.min_compression_ratio:
            issues.append(f"High compression ratio ({compression:.2f}), summary may be too brief")
        
        # 3. Check for critical legal term preservation
        if self.preserve_entities:
            missing_terms = self._check_term_preservation(original, summary)
            if missing_terms:
                warnings.append(f"Missing critical legal terms: {', '.join(missing_terms)}")
        
        # 4. Check for problematic language
        problematic = self._check_problematic_language(summary)
        if problematic:
            issues.extend([f"Problematic language: {phrase}" for phrase in problematic])
        
        # 5. Check factual consistency
        consistency_issues = self._check_factual_consistency(original, summary)
        if consistency_issues:
            warnings.extend(consistency_issues)
        
        # 6. Check for required disclaimers
        if require_disclaimers:
            missing_disclaimers = self._check_disclaimers(summary)
            if missing_disclaimers:
                suggestions.append("Consider adding legal disclaimer")
        
        # 7. Check summary structure
        structure_issues = self._check_summary_structure(summary)
        if structure_issues:
            suggestions.extend(structure_issues)
        
        # Calculate overall validation confidence
        is_valid = len(issues) == 0
        confidence = self._calculate_validation_confidence(issues, warnings, summary_result.confidence)
        
        # Generate corrected summary if needed
        corrected_summary = None
        if not is_valid or warnings:
            corrected_summary = self._generate_corrected_summary(
                summary, issues, warnings, suggestions
            )
        
        return ValidationResult(
            is_valid=is_valid,
            confidence=confidence,
            issues=issues,
            warnings=warnings,
            suggestions=suggestions,
            corrected_summary=corrected_summary
        )
    
    def enhance_summary(
        self,
        summary_result: SummaryResult,
        add_disclaimers: bool = True,
        improve_structure: bool = True,
        enhance_clarity: bool = True
    ) -> str:
        """
        Enhance a summary with post-processing improvements.
        
        Args:
            summary_result: Original summary result
            add_disclaimers: Whether to add legal disclaimers
            improve_structure: Whether to improve structure
            enhance_clarity: Whether to enhance clarity
            
        Returns:
            Enhanced summary text
        """
        summary = summary_result.summary
        
        # 1. Improve structure
        if improve_structure:
            summary = self._improve_structure(summary, summary_result)
        
        # 2. Enhance clarity
        if enhance_clarity:
            summary = self._enhance_clarity(summary)
        
        # 3. Add legal disclaimers
        if add_disclaimers:
            summary = self._add_disclaimers(summary)
        
        # 4. Final formatting
        summary = self._format_summary(summary)
        
        return summary
    
    def _check_term_preservation(self, original: str, summary: str) -> List[str]:
        """Check if critical legal terms are preserved."""
        original_lower = original.lower()
        summary_lower = summary.lower()
        
        missing_terms = []
        for term in self.critical_legal_terms:
            if term in original_lower and term not in summary_lower:
                missing_terms.append(term)
        
        return missing_terms
    
    def _check_problematic_language(self, summary: str) -> List[str]:
        """Check for problematic legal language."""
        problematic = []
        
        for pattern in self.problematic_phrases:
            matches = re.findall(pattern, summary, re.IGNORECASE)
            problematic.extend(matches)
        
        return problematic
    
    def _check_factual_consistency(self, original: str, summary: str) -> List[str]:
        """Check for potential factual inconsistencies."""
        issues = []
        
        # Check for number/date consistency
        original_numbers = re.findall(r'\$[\d,]+(?:\.\d{2})?|\b\d{4}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b', original)
        summary_numbers = re.findall(r'\$[\d,]+(?:\.\d{2})?|\b\d{4}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b', summary)
        
        # Simple check for major number discrepancies
        original_amounts = [match for match in original_numbers if match.startswith('$')]
        summary_amounts = [match for match in summary_numbers if match.startswith('$')]
        
        if original_amounts and not summary_amounts:
            issues.append("Monetary amounts from original text missing in summary")
        
        # Check for contradictory statements
        contradictory_patterns = [
            (r'\bplaintiff\s+wins?\b', r'\bdefendant\s+wins?\b'),
            (r'\bgranted\b', r'\bdenied\b'),
            (r'\bliable\b', r'\bnot\s+liable\b')
        ]
        
        for pos_pattern, neg_pattern in contradictory_patterns:
            if (re.search(pos_pattern, summary, re.IGNORECASE) and 
                re.search(neg_pattern, summary, re.IGNORECASE)):
                issues.append("Potentially contradictory statements in summary")
        
        return issues
    
    def _check_disclaimers(self, summary: str) -> List[str]:
        """Check for presence of legal disclaimers."""
        missing = []
        
        has_disclaimer = any(
            disclaimer_phrase in summary.lower() 
            for disclaimer_phrase in ["informational purposes", "legal advice", "legal counsel"]
        )
        
        if not has_disclaimer:
            missing.append("Legal disclaimer")
        
        return missing
    
    def _check_summary_structure(self, summary: str) -> List[str]:
        """Check summary structure and organization."""
        suggestions = []
        
        sentences = re.split(r'(?<=[.!?])\s+', summary.strip())
        
        # Check for very long sentences
        long_sentences = [s for s in sentences if len(s.split()) > 30]
        if long_sentences:
            suggestions.append("Consider breaking down long sentences for clarity")
        
        # Check for proper conclusion
        if len(sentences) > 2:
            last_sentence = sentences[-1].lower()
            conclusion_words = ['conclusion', 'therefore', 'thus', 'accordingly', 'finally']
            has_conclusion = any(word in last_sentence for word in conclusion_words)
            
            if not has_conclusion and len(summary.split()) > 100:
                suggestions.append("Consider adding a concluding statement")
        
        return suggestions
    
    def _calculate_validation_confidence(
        self, 
        issues: List[str], 
        warnings: List[str], 
        original_confidence: float
    ) -> float:
        """Calculate overall validation confidence."""
        # Start with original confidence
        confidence = original_confidence
        
        # Reduce confidence based on issues and warnings
        confidence -= len(issues) * 0.3  # Major penalty for issues
        confidence -= len(warnings) * 0.1  # Minor penalty for warnings
        
        return max(min(confidence, 1.0), 0.0)  # Clamp to [0, 1]
    
    def _generate_corrected_summary(
        self,
        summary: str,
        issues: List[str],
        warnings: List[str],
        suggestions: List[str]
    ) -> str:
        """Generate a corrected version of the summary."""
        corrected = summary
        
        # Apply basic corrections
        # Remove problematic absolute statements
        for pattern in self.problematic_phrases:
            corrected = re.sub(pattern, '[REVIEW_NEEDED]', corrected, flags=re.IGNORECASE)
        
        # Add hedging language for strong claims
        strong_claims = re.findall(r'\b(?:will|must|shall)\s+(?:win|lose|succeed|fail)\b', corrected, re.IGNORECASE)
        for claim in strong_claims:
            hedged_claim = claim.replace('will', 'may').replace('must', 'might').replace('shall', 'could')
            corrected = corrected.replace(claim, hedged_claim)
        
        return corrected
    
    def _improve_structure(self, summary: str, summary_result: SummaryResult) -> str:
        """Improve summary structure and organization."""
        sentences = re.split(r'(?<=[.!?])\s+', summary.strip())
        
        # Add topic sentence if summary is substantial
        if len(sentences) > 3 and len(summary.split()) > 50:
            # Extract case/topic name if available
            case_match = re.search(r'\b[A-Z][a-z]+\s+v\.?\s+[A-Z][a-z]+\b', summary)
            if case_match:
                case_name = case_match.group()
                if not summary.startswith(case_name):
                    summary = f"In {case_name}, {summary.lower()}"
        
        return summary
    
    def _enhance_clarity(self, summary: str) -> str:
        """Enhance summary clarity and readability."""
        # Replace legal jargon with clearer terms where appropriate
        clarity_replacements = {
            'aforementioned': 'previously mentioned',
            'hereinafter': 'hereafter referred to as',
            'whereas': 'while',
            'pursuant to': 'according to',
            'inter alia': 'among other things'
        }
        
        enhanced = summary
        for jargon, clear_term in clarity_replacements.items():
            enhanced = re.sub(f'\\b{jargon}\\b', clear_term, enhanced, flags=re.IGNORECASE)
        
        return enhanced
    
    def _add_disclaimers(self, summary: str) -> str:
        """Add appropriate legal disclaimers."""
        disclaimer = ("\n\nNote: This summary is for informational purposes only and "
                     "does not constitute legal advice. Consult qualified legal counsel "
                     "for specific legal matters.")
        
        return summary + disclaimer
    
    def _format_summary(self, summary: str) -> str:
        """Apply final formatting to the summary."""
        # Ensure proper capitalization
        summary = summary.strip()
        if summary:
            summary = summary[0].upper() + summary[1:]
        
        # Clean up extra whitespace
        summary = re.sub(r'\s+', ' ', summary)
        
        # Ensure proper sentence endings
        if summary and not summary.endswith(('.', '!', '?')):
            summary += '.'
        
        return summary


def demo_post_processor():
    """Demonstrate summary post-processing and validation."""
    
    print("=== Legal Summary Post-Processor Demo ===\n")
    
    # Mock summary result for testing
    from dataclasses import dataclass
    
    @dataclass
    class MockSummaryResult:
        original_text: str
        summary: str
        compression_ratio: float
        word_count_original: int
        word_count_summary: int
        confidence: float
        key_points: list
        legal_entities: dict
        processing_time: float
    
    # Sample problematic summary
    problematic_summary = MockSummaryResult(
        original_text="Smith v. Jones involved a contract dispute where the plaintiff alleged breach of contract and sought damages of $50,000.",
        summary="Smith definitely will win this case and Jones will certainly lose big money.",
        compression_ratio=0.3,
        word_count_original=25,
        word_count_summary=12,
        confidence=0.8,
        key_points=[],
        legal_entities={},
        processing_time=1.5
    )
    
    # Initialize post-processor
    processor = LegalSummaryPostProcessor()
    
    # Validate summary
    print("Original Summary:")
    print(f'"{problematic_summary.summary}"')
    print()
    
    validation = processor.validate_summary(problematic_summary)
    
    print("Validation Results:")
    print(f"Valid: {validation.is_valid}")
    print(f"Confidence: {validation.confidence:.2f}")
    
    if validation.issues:
        print("\nIssues:")
        for issue in validation.issues:
            print(f"  ❌ {issue}")
    
    if validation.warnings:
        print("\nWarnings:")
        for warning in validation.warnings:
            print(f"  ⚠️  {warning}")
    
    if validation.suggestions:
        print("\nSuggestions:")
        for suggestion in validation.suggestions:
            print(f"  💡 {suggestion}")
    
    if validation.corrected_summary:
        print(f"\nCorrected Summary:")
        print(f'"{validation.corrected_summary}"')
    
    print("\n" + "="*60)
    
    # Test enhancement
    enhanced_summary = processor.enhance_summary(
        problematic_summary,
        add_disclaimers=True,
        improve_structure=True,
        enhance_clarity=True
    )
    
    print("\nEnhanced Summary:")
    print(f'"{enhanced_summary}"')
    
    print("\nPost-Processing Features:")
    print("- Legal term preservation checking")
    print("- Problematic language detection")
    print("- Factual consistency validation")
    print("- Structure improvement")
    print("- Clarity enhancement")
    print("- Legal disclaimer addition")


if __name__ == "__main__":
    demo_post_processor()
