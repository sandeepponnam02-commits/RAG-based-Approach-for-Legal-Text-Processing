"""
Comprehensive evaluation metrics for legal RAG and summarization.
Includes ROUGE, BLEU, BERTScore, and domain-specific metrics.
"""

import json
import logging
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass
import numpy as np
import re

# Import evaluation libraries (with fallbacks for demo)
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False

try:
    import sacrebleu
    SACREBLEU_AVAILABLE = True
except ImportError:
    SACREBLEU_AVAILABLE = False

try:
    from bert_score import score as bert_score
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False


@dataclass
class EvaluationResult:
    """Comprehensive evaluation result."""
    rouge_scores: Dict[str, float]
    bleu_score: float
    bert_score: Dict[str, float]
    legal_metrics: Dict[str, float]
    overall_score: float
    detailed_analysis: Dict[str, Any]


@dataclass
class LegalDomainMetrics:
    """Legal domain-specific evaluation metrics."""
    legal_term_preservation: float
    factual_accuracy: float
    citation_accuracy: float
    legal_reasoning_quality: float
    completeness: float


class LegalEvaluationMetrics:
    """
    Comprehensive evaluation metrics for legal RAG and summarization systems.
    Combines standard NLP metrics with legal domain-specific measures.
    """
    
    def __init__(
        self,
        rouge_types: List[str] = ['rouge1', 'rouge2', 'rougeL'],
        bert_model: str = 'microsoft/deberta-xlarge-mnli',
        legal_term_weight: float = 0.3,
        factual_weight: float = 0.4,
        fluency_weight: float = 0.3
    ):
        """
        Initialize evaluation metrics.
        
        Args:
            rouge_types: ROUGE metrics to compute
            bert_model: Model for BERTScore computation
            legal_term_weight: Weight for legal term preservation
            factual_weight: Weight for factual accuracy
            fluency_weight: Weight for fluency/readability
        """
        self.rouge_types = rouge_types
        self.bert_model = bert_model
        self.legal_term_weight = legal_term_weight
        self.factual_weight = factual_weight
        self.fluency_weight = fluency_weight
        
        # Initialize ROUGE scorer
        if ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)
        else:
            self.rouge_scorer = None
        
        # Legal vocabulary for domain-specific evaluation
        self.legal_terms = {
            'contract', 'agreement', 'liability', 'damages', 'breach',
            'negligence', 'tort', 'plaintiff', 'defendant', 'court',
            'statute', 'regulation', 'constitutional', 'criminal', 'civil',
            'evidence', 'testimony', 'precedent', 'jurisdiction', 'appeal',
            'motion', 'ruling', 'judgment', 'injunction', 'settlement'
        }
        
        # Legal citation patterns
        self.citation_patterns = [
            r'\b\d+\s+[A-Za-z]\.?\s*\d*d?\s+\d+\b',  # Case citations
            r'\b\d+\s+U\.?S\.?\s+\d+\b',              # US Reports
            r'\b\d+\s+F\.?\s*\d*d?\s+\d+\b',          # Federal Reporter
            r'\b\d+\s+S\.?\s*Ct\.?\s+\d+\b'           # Supreme Court Reporter
        ]
        
        self.logger = logging.getLogger(__name__)
    
    def evaluate_comprehensive(
        self,
        predictions: List[str],
        references: List[str],
        sources: Optional[List[str]] = None
    ) -> EvaluationResult:
        """
        Perform comprehensive evaluation of predictions against references.
        
        Args:
            predictions: Generated text (summaries/answers)
            references: Ground truth text
            sources: Source documents (for factual grounding)
            
        Returns:
            Comprehensive evaluation result
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have same length")
        
        # 1. ROUGE scores
        rouge_scores = self.compute_rouge_scores(predictions, references)
        
        # 2. BLEU score
        bleu_score = self.compute_bleu_score(predictions, references)
        
        # 3. BERTScore
        bert_scores = self.compute_bert_score(predictions, references)
        
        # 4. Legal domain metrics
        legal_metrics = self.compute_legal_metrics(predictions, references, sources)
        
        # 5. Overall score
        overall_score = self._compute_overall_score(
            rouge_scores, bleu_score, bert_scores, legal_metrics
        )
        
        # 6. Detailed analysis
        detailed_analysis = self._generate_detailed_analysis(
            predictions, references, rouge_scores, bert_scores, legal_metrics
        )
        
        return EvaluationResult(
            rouge_scores=rouge_scores,
            bleu_score=bleu_score,
            bert_score=bert_scores,
            legal_metrics=legal_metrics,
            overall_score=overall_score,
            detailed_analysis=detailed_analysis
        )
    
    def compute_rouge_scores(
        self,
        predictions: List[str],
        references: List[str]
    ) -> Dict[str, float]:
        """Compute ROUGE scores."""
        if not ROUGE_AVAILABLE or not self.rouge_scorer:
            return self._mock_rouge_scores(predictions, references)
        
        all_scores = {rouge_type: [] for rouge_type in self.rouge_types}
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            for rouge_type in self.rouge_types:
                all_scores[rouge_type].append(scores[rouge_type].fmeasure)
        
        # Average scores
        avg_scores = {}
        for rouge_type in self.rouge_types:
            avg_scores[rouge_type] = np.mean(all_scores[rouge_type])
        
        return avg_scores
    
    def compute_bleu_score(
        self,
        predictions: List[str],
        references: List[str]
    ) -> float:
        """Compute BLEU score."""
        if not SACREBLEU_AVAILABLE:
            return self._mock_bleu_score(predictions, references)
        
        # SacreBLEU expects list of references for each prediction
        refs_list = [[ref] for ref in references]
        
        bleu = sacrebleu.corpus_bleu(predictions, refs_list)
        return bleu.score / 100.0  # Convert to 0-1 scale
    
    def compute_bert_score(
        self,
        predictions: List[str],
        references: List[str]
    ) -> Dict[str, float]:
        """Compute BERTScore."""
        if not BERTSCORE_AVAILABLE:
            return self._mock_bert_score(predictions, references)
        
        P, R, F1 = bert_score(predictions, references, model_type=self.bert_model)
        
        return {
            'precision': P.mean().item(),
            'recall': R.mean().item(),
            'f1': F1.mean().item()
        }
    
    def compute_legal_metrics(
        self,
        predictions: List[str],
        references: List[str],
        sources: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Compute legal domain-specific metrics."""
        metrics = {}
        
        # 1. Legal term preservation
        metrics['legal_term_preservation'] = self._compute_legal_term_preservation(
            predictions, references
        )
        
        # 2. Citation accuracy (if citations present)
        metrics['citation_accuracy'] = self._compute_citation_accuracy(
            predictions, references
        )
        
        # 3. Factual grounding (if sources provided)
        if sources:
            metrics['factual_grounding'] = self._compute_factual_grounding(
                predictions, sources
            )
        else:
            metrics['factual_grounding'] = 0.5  # Neutral score
        
        # 4. Legal reasoning quality
        metrics['reasoning_quality'] = self._compute_reasoning_quality(
            predictions, references
        )
        
        # 5. Completeness
        metrics['completeness'] = self._compute_completeness(
            predictions, references
        )
        
        return metrics
    
    def _compute_legal_term_preservation(
        self,
        predictions: List[str],
        references: List[str]
    ) -> float:
        """Compute how well legal terms are preserved."""
        preservation_scores = []
        
        for pred, ref in zip(predictions, references):
            ref_terms = set()
            pred_terms = set()
            
            # Extract legal terms from reference and prediction
            for term in self.legal_terms:
                if term in ref.lower():
                    ref_terms.add(term)
                if term in pred.lower():
                    pred_terms.add(term)
            
            # Calculate preservation ratio
            if ref_terms:
                preserved = len(ref_terms.intersection(pred_terms))
                preservation_score = preserved / len(ref_terms)
            else:
                preservation_score = 1.0  # Perfect if no legal terms to preserve
            
            preservation_scores.append(preservation_score)
        
        return np.mean(preservation_scores)
    
    def _compute_citation_accuracy(
        self,
        predictions: List[str],
        references: List[str]
    ) -> float:
        """Compute accuracy of legal citations."""
        accuracy_scores = []
        
        for pred, ref in zip(predictions, references):
            # Extract citations from both texts
            ref_citations = set()
            pred_citations = set()
            
            for pattern in self.citation_patterns:
                ref_citations.update(re.findall(pattern, ref))
                pred_citations.update(re.findall(pattern, pred))
            
            # Calculate citation accuracy
            if ref_citations:
                correct_citations = len(ref_citations.intersection(pred_citations))
                accuracy = correct_citations / len(ref_citations)
            else:
                accuracy = 1.0 if not pred_citations else 0.5  # No false positives
            
            accuracy_scores.append(accuracy)
        
        return np.mean(accuracy_scores)
    
    def _compute_factual_grounding(
        self,
        predictions: List[str],
        sources: List[str]
    ) -> float:
        """Compute factual grounding in source documents."""
        # This is a simplified version - in practice, you'd use
        # more sophisticated semantic similarity or entailment models
        grounding_scores = []
        
        for pred, source in zip(predictions, sources):
            # Simple keyword overlap as proxy for grounding
            pred_words = set(pred.lower().split())
            source_words = set(source.lower().split())
            
            # Filter to content words (remove stopwords)
            stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'}
            pred_content = pred_words - stopwords
            source_content = source_words - stopwords
            
            if pred_content:
                overlap = len(pred_content.intersection(source_content))
                grounding_score = overlap / len(pred_content)
            else:
                grounding_score = 0.0
            
            grounding_scores.append(min(grounding_score, 1.0))
        
        return np.mean(grounding_scores)
    
    def _compute_reasoning_quality(
        self,
        predictions: List[str],
        references: List[str]
    ) -> float:
        """Compute quality of legal reasoning."""
        reasoning_scores = []
        
        # Legal reasoning indicators
        reasoning_words = {
            'because', 'therefore', 'thus', 'consequently', 'however',
            'although', 'whereas', 'given that', 'since', 'accordingly',
            'furthermore', 'moreover', 'nevertheless', 'notwithstanding'
        }
        
        for pred, ref in zip(predictions, references):
            pred_lower = pred.lower()
            ref_lower = ref.lower()
            
            # Count reasoning indicators in both texts
            pred_reasoning = sum(1 for word in reasoning_words if word in pred_lower)
            ref_reasoning = sum(1 for word in reasoning_words if word in ref_lower)
            
            # Score based on presence and appropriateness of reasoning
            if ref_reasoning > 0:
                reasoning_score = min(pred_reasoning / ref_reasoning, 1.0)
            else:
                reasoning_score = 0.5  # Neutral if no reasoning expected
            
            reasoning_scores.append(reasoning_score)
        
        return np.mean(reasoning_scores)
    
    def _compute_completeness(
        self,
        predictions: List[str],
        references: List[str]
    ) -> float:
        """Compute completeness of predictions relative to references."""
        completeness_scores = []
        
        for pred, ref in zip(predictions, references):
            pred_length = len(pred.split())
            ref_length = len(ref.split())
            
            # Heuristic: completeness based on length ratio and content coverage
            length_ratio = pred_length / ref_length if ref_length > 0 else 0
            
            # Content coverage (simplified as word overlap)
            pred_words = set(pred.lower().split())
            ref_words = set(ref.lower().split())
            
            if ref_words:
                content_coverage = len(pred_words.intersection(ref_words)) / len(ref_words)
            else:
                content_coverage = 0.0
            
            # Combine length and content factors
            completeness = (0.4 * min(length_ratio, 1.0)) + (0.6 * content_coverage)
            completeness_scores.append(completeness)
        
        return np.mean(completeness_scores)
    
    def _compute_overall_score(
        self,
        rouge_scores: Dict[str, float],
        bleu_score: float,
        bert_scores: Dict[str, float],
        legal_metrics: Dict[str, float]
    ) -> float:
        """Compute weighted overall score."""
        # Standard NLP metrics
        nlp_score = (
            rouge_scores.get('rougeL', 0.0) * 0.4 +
            bleu_score * 0.3 +
            bert_scores.get('f1', 0.0) * 0.3
        )
        
        # Legal domain metrics
        legal_score = (
            legal_metrics.get('legal_term_preservation', 0.0) * 0.2 +
            legal_metrics.get('citation_accuracy', 0.0) * 0.2 +
            legal_metrics.get('factual_grounding', 0.0) * 0.3 +
            legal_metrics.get('reasoning_quality', 0.0) * 0.15 +
            legal_metrics.get('completeness', 0.0) * 0.15
        )
        
        # Combine with weights
        overall = (
            nlp_score * 0.6 +  # 60% standard metrics
            legal_score * 0.4   # 40% domain-specific metrics
        )
        
        return overall
    
    def _generate_detailed_analysis(
        self,
        predictions: List[str],
        references: List[str],
        rouge_scores: Dict[str, float],
        bert_scores: Dict[str, float],
        legal_metrics: Dict[str, float]
    ) -> Dict[str, Any]:
        """Generate detailed analysis of evaluation results."""
        analysis = {
            'num_samples': len(predictions),
            'avg_prediction_length': np.mean([len(p.split()) for p in predictions]),
            'avg_reference_length': np.mean([len(r.split()) for r in references]),
            'score_breakdown': {
                'rouge': rouge_scores,
                'bert': bert_scores,
                'legal': legal_metrics
            },
            'performance_categories': self._categorize_performance(rouge_scores, bert_scores, legal_metrics)
        }
        
        return analysis
    
    def _categorize_performance(
        self,
        rouge_scores: Dict[str, float],
        bert_scores: Dict[str, float],
        legal_metrics: Dict[str, float]
    ) -> Dict[str, str]:
        """Categorize performance levels."""
        def get_category(score: float) -> str:
            if score >= 0.8:
                return "Excellent"
            elif score >= 0.6:
                return "Good"
            elif score >= 0.4:
                return "Fair"
            else:
                return "Poor"
        
        return {
            'rouge_performance': get_category(rouge_scores.get('rougeL', 0.0)),
            'semantic_similarity': get_category(bert_scores.get('f1', 0.0)),
            'legal_domain_quality': get_category(np.mean(list(legal_metrics.values())))
        }
    
    # Mock functions for when libraries are not available
    def _mock_rouge_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Mock ROUGE scores for demo purposes."""
        # Simple word overlap approximation
        scores = {}
        for rouge_type in self.rouge_types:
            overlaps = []
            for pred, ref in zip(predictions, references):
                pred_words = set(pred.lower().split())
                ref_words = set(ref.lower().split())
                if ref_words:
                    overlap = len(pred_words.intersection(ref_words)) / len(ref_words)
                else:
                    overlap = 0.0
                overlaps.append(overlap)
            scores[rouge_type] = np.mean(overlaps)
        return scores
    
    def _mock_bleu_score(self, predictions: List[str], references: List[str]) -> float:
        """Mock BLEU score for demo purposes."""
        # Simple n-gram overlap approximation
        scores = []
        for pred, ref in zip(predictions, references):
            pred_words = pred.lower().split()
            ref_words = ref.lower().split()
            
            # Simple bigram overlap
            pred_bigrams = set(zip(pred_words[:-1], pred_words[1:]))
            ref_bigrams = set(zip(ref_words[:-1], ref_words[1:]))
            
            if ref_bigrams:
                overlap = len(pred_bigrams.intersection(ref_bigrams)) / len(ref_bigrams)
            else:
                overlap = 0.0
            scores.append(overlap)
        
        return np.mean(scores)
    
    def _mock_bert_score(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Mock BERTScore for demo purposes."""
        # Simple semantic similarity approximation
        similarities = []
        for pred, ref in zip(predictions, references):
            pred_words = set(pred.lower().split())
            ref_words = set(ref.lower().split())
            
            # Jaccard similarity as proxy
            if pred_words or ref_words:
                similarity = len(pred_words.intersection(ref_words)) / len(pred_words.union(ref_words))
            else:
                similarity = 0.0
            similarities.append(similarity)
        
        avg_sim = np.mean(similarities)
        return {
            'precision': avg_sim,
            'recall': avg_sim,
            'f1': avg_sim
        }


def demo_evaluation_metrics():
    """Demonstrate evaluation metrics on sample legal text."""
    
    print("=== Legal Evaluation Metrics Demo ===\n")
    
    # Sample predictions and references
    predictions = [
        "The contract requires offer, acceptance, consideration, and capacity for validity.",
        "Negligence involves duty of care, breach, causation, and damages as essential elements.",
        "Criminal law differs from civil law in burden of proof and penalties imposed."
    ]
    
    references = [
        "A valid contract must have four elements: offer, acceptance, consideration, and legal capacity.",
        "To prove negligence, plaintiff must establish duty, breach of duty, causation, and actual damages.",
        "Criminal law requires proof beyond reasonable doubt while civil law uses preponderance of evidence."
    ]
    
    sources = [
        "Contract law requires mutual assent through offer and acceptance, valuable consideration exchanged between parties, and legal capacity of all parties to enter binding agreements.",
        "Negligence tort requires establishing defendant owed plaintiff duty of care, defendant breached that duty through action or inaction, breach caused plaintiff's harm, and plaintiff suffered actual damages.",
        "Criminal cases require prosecution to prove guilt beyond reasonable doubt, while civil cases need only preponderance of evidence showing defendant more likely than not liable."
    ]
    
    # Initialize evaluator
    evaluator = LegalEvaluationMetrics()
    
    # Perform comprehensive evaluation
    print("Evaluating predictions against references...")
    result = evaluator.evaluate_comprehensive(predictions, references, sources)
    
    print(f"\n=== EVALUATION RESULTS ===")
    print(f"Overall Score: {result.overall_score:.3f}")
    print()
    
    print("ROUGE Scores:")
    for metric, score in result.rouge_scores.items():
        print(f"  {metric}: {score:.3f}")
    print()
    
    print(f"BLEU Score: {result.bleu_score:.3f}")
    print()
    
    print("BERTScore:")
    for metric, score in result.bert_score.items():
        print(f"  {metric}: {score:.3f}")
    print()
    
    print("Legal Domain Metrics:")
    for metric, score in result.legal_metrics.items():
        print(f"  {metric}: {score:.3f}")
    print()
    
    print("Performance Categories:")
    categories = result.detailed_analysis['performance_categories']
    for category, level in categories.items():
        print(f"  {category}: {level}")
    print()
    
    print("Detailed Analysis:")
    analysis = result.detailed_analysis
    print(f"  Number of samples: {analysis['num_samples']}")
    print(f"  Avg prediction length: {analysis['avg_prediction_length']:.1f} words")
    print(f"  Avg reference length: {analysis['avg_reference_length']:.1f} words")
    
    print("\nNote: This demo uses simplified metric calculations for illustration.")
    print("In practice, the system would use full ROUGE, BLEU, and BERTScore implementations.")


if __name__ == "__main__":
    demo_evaluation_metrics()
