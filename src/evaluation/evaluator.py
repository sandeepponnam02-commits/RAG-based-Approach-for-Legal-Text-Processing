"""
Main evaluation orchestrator for legal RAG and summarization systems.
Coordinates automatic metrics and human evaluation.
"""

import logging
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass
import json
from pathlib import Path
from datetime import datetime

from .metrics import LegalEvaluationMetrics, EvaluationResult
from .human_eval import HumanEvaluationFramework, HumanAnnotation


@dataclass
class ComprehensiveEvaluationResult:
    """Combined automatic and human evaluation result."""
    automatic_metrics: EvaluationResult
    human_evaluation: Optional[Dict[str, Any]] = None
    combined_score: Optional[float] = None
    evaluation_metadata: Dict[str, Any] = None


class LegalEvaluationOrchestrator:
    """
    Orchestrates comprehensive evaluation of legal AI systems.
    Combines automatic metrics with human evaluation.
    """
    
    def __init__(
        self,
        automatic_metrics: Optional[LegalEvaluationMetrics] = None,
        human_framework: Optional[HumanEvaluationFramework] = None,
        evaluation_config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize evaluation orchestrator.
        
        Args:
            automatic_metrics: Automatic evaluation metrics
            human_framework: Human evaluation framework
            evaluation_config: Configuration for evaluation
        """
        self.automatic_metrics = automatic_metrics or LegalEvaluationMetrics()
        self.human_framework = human_framework or HumanEvaluationFramework()
        self.evaluation_config = evaluation_config or self._get_default_config()
        
        self.logger = logging.getLogger(__name__)
    
    def evaluate_system(
        self,
        predictions: List[str],
        references: List[str],
        sources: Optional[List[str]] = None,
        questions: Optional[List[str]] = None,
        system_name: str = "legal_ai_system",
        include_human_eval: bool = False,
        evaluation_type: str = "qa"
    ) -> ComprehensiveEvaluationResult:
        """
        Perform comprehensive evaluation of system outputs.
        
        Args:
            predictions: System-generated outputs
            references: Ground truth references
            sources: Source documents used
            questions: Original questions (for QA tasks)
            system_name: Name of the system being evaluated
            include_human_eval: Whether to include human evaluation
            evaluation_type: Type of evaluation ('qa', 'summarization', 'retrieval')
            
        Returns:
            Comprehensive evaluation result
        """
        self.logger.info(f"Starting comprehensive evaluation of {system_name}")
        
        # 1. Automatic metrics evaluation
        self.logger.info("Computing automatic metrics...")
        automatic_result = self.automatic_metrics.evaluate_comprehensive(
            predictions, references, sources
        )
        
        # 2. Human evaluation (if requested)
        human_result = None
        if include_human_eval:
            self.logger.info("Setting up human evaluation...")
            human_result = self._setup_human_evaluation(
                predictions, references, sources, questions, evaluation_type
            )
        
        # 3. Combine results
        combined_score = self._calculate_combined_score(
            automatic_result, human_result
        )
        
        # 4. Create metadata
        evaluation_metadata = {
            'system_name': system_name,
            'evaluation_type': evaluation_type,
            'num_samples': len(predictions),
            'timestamp': datetime.now().isoformat(),
            'config': self.evaluation_config,
            'includes_human_eval': include_human_eval
        }
        
        result = ComprehensiveEvaluationResult(
            automatic_metrics=automatic_result,
            human_evaluation=human_result,
            combined_score=combined_score,
            evaluation_metadata=evaluation_metadata
        )
        
        self.logger.info(f"Evaluation completed. Combined score: {combined_score:.3f}")
        return result
    
    def compare_systems(
        self,
        system_results: Dict[str, ComprehensiveEvaluationResult],
        comparison_criteria: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Compare multiple systems based on evaluation results.
        
        Args:
            system_results: Dictionary of system names to evaluation results
            comparison_criteria: Specific criteria to compare
            
        Returns:
            System comparison report
        """
        if not system_results:
            return {}
        
        comparison_criteria = comparison_criteria or [
            'overall_score', 'rouge_rougeL', 'bert_f1', 
            'legal_term_preservation', 'factual_grounding'
        ]
        
        # Extract scores for comparison
        system_scores = {}
        for system_name, result in system_results.items():
            scores = {
                'overall_score': result.combined_score or result.automatic_metrics.overall_score,
                'rouge_rougeL': result.automatic_metrics.rouge_scores.get('rougeL', 0.0),
                'bert_f1': result.automatic_metrics.bert_score.get('f1', 0.0),
                'legal_term_preservation': result.automatic_metrics.legal_metrics.get('legal_term_preservation', 0.0),
                'factual_grounding': result.automatic_metrics.legal_metrics.get('factual_grounding', 0.0)
            }
            
            # Add human evaluation scores if available
            if result.human_evaluation:
                human_stats = result.human_evaluation.get('overall_statistics', {})
                for criterion in ['factual_accuracy', 'relevance', 'completeness', 'clarity']:
                    if criterion in human_stats:
                        scores[f'human_{criterion}'] = human_stats[criterion].get('mean', 0.0)
            
            system_scores[system_name] = scores
        
        # Rank systems by criteria
        rankings = {}
        for criterion in comparison_criteria:
            if all(criterion in scores for scores in system_scores.values()):
                sorted_systems = sorted(
                    system_scores.items(),
                    key=lambda x: x[1].get(criterion, 0.0),
                    reverse=True
                )
                rankings[criterion] = [system_name for system_name, _ in sorted_systems]
        
        # Calculate overall ranking
        overall_ranking = self._calculate_overall_ranking(system_scores, comparison_criteria)
        
        comparison_report = {
            'system_scores': system_scores,
            'rankings_by_criterion': rankings,
            'overall_ranking': overall_ranking,
            'comparison_summary': self._generate_comparison_summary(system_scores, rankings),
            'comparison_timestamp': datetime.now().isoformat()
        }
        
        return comparison_report
    
    def generate_evaluation_report(
        self,
        result: ComprehensiveEvaluationResult,
        output_path: Optional[str] = None,
        include_detailed_analysis: bool = True
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            result: Evaluation result to report on
            output_path: Optional path to save report
            include_detailed_analysis: Whether to include detailed analysis
            
        Returns:
            Evaluation report dictionary
        """
        report = {
            'evaluation_summary': {
                'system_name': result.evaluation_metadata.get('system_name', 'Unknown'),
                'evaluation_type': result.evaluation_metadata.get('evaluation_type', 'Unknown'),
                'num_samples': result.evaluation_metadata.get('num_samples', 0),
                'timestamp': result.evaluation_metadata.get('timestamp'),
                'combined_score': result.combined_score,
                'includes_human_evaluation': result.human_evaluation is not None
            },
            'automatic_metrics': {
                'overall_score': result.automatic_metrics.overall_score,
                'rouge_scores': result.automatic_metrics.rouge_scores,
                'bleu_score': result.automatic_metrics.bleu_score,
                'bert_scores': result.automatic_metrics.bert_score,
                'legal_domain_metrics': result.automatic_metrics.legal_metrics
            }
        }
        
        # Add human evaluation results
        if result.human_evaluation:
            report['human_evaluation'] = result.human_evaluation
        
        # Add detailed analysis
        if include_detailed_analysis:
            report['detailed_analysis'] = result.automatic_metrics.detailed_analysis
            report['performance_insights'] = self._generate_performance_insights(result)
        
        # Add recommendations
        report['recommendations'] = self._generate_recommendations(result)
        
        # Save to file if requested
        if output_path:
            self._save_report(report, output_path)
        
        return report
    
    def track_evaluation_over_time(
        self,
        results_history: List[ComprehensiveEvaluationResult],
        metrics_to_track: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Track evaluation metrics over time.
        
        Args:
            results_history: List of evaluation results over time
            metrics_to_track: Specific metrics to track
            
        Returns:
            Time series analysis of metrics
        """
        metrics_to_track = metrics_to_track or [
            'overall_score', 'rouge_rougeL', 'bert_f1', 'legal_term_preservation'
        ]
        
        time_series = {}
        for metric in metrics_to_track:
            time_series[metric] = []
        
        timestamps = []
        
        for result in results_history:
            timestamp = result.evaluation_metadata.get('timestamp')
            if timestamp:
                timestamps.append(timestamp)
                
                # Extract metric values
                time_series['overall_score'].append(
                    result.combined_score or result.automatic_metrics.overall_score
                )
                time_series['rouge_rougeL'].append(
                    result.automatic_metrics.rouge_scores.get('rougeL', 0.0)
                )
                time_series['bert_f1'].append(
                    result.automatic_metrics.bert_score.get('f1', 0.0)
                )
                time_series['legal_term_preservation'].append(
                    result.automatic_metrics.legal_metrics.get('legal_term_preservation', 0.0)
                )
        
        # Calculate trends
        trends = {}
        for metric, values in time_series.items():
            if len(values) >= 2:
                # Simple linear trend
                if values[-1] > values[0]:
                    trend = "improving"
                elif values[-1] < values[0]:
                    trend = "declining"
                else:
                    trend = "stable"
                trends[metric] = trend
        
        return {
            'time_series': time_series,
            'timestamps': timestamps,
            'trends': trends,
            'analysis_period': {
                'start': timestamps[0] if timestamps else None,
                'end': timestamps[-1] if timestamps else None,
                'num_evaluations': len(timestamps)
            }
        }
    
    def _setup_human_evaluation(
        self,
        predictions: List[str],
        references: List[str],
        sources: Optional[List[str]],
        questions: Optional[List[str]],
        evaluation_type: str
    ) -> Dict[str, Any]:
        """Setup human evaluation tasks."""
        # Create evaluation batch
        task_ids = self.human_framework.create_evaluation_batch(
            system_outputs=predictions,
            questions=questions,
            source_documents=[sources] if sources else None,
            reference_outputs=references,
            task_type=evaluation_type
        )
        
        return {
            'task_ids': task_ids,
            'evaluation_interface_url': f"/human_eval/batch/{task_ids[0]}",  # Mock URL
            'status': 'setup_complete',
            'instructions': f"Human evaluation setup for {len(task_ids)} tasks"
        }
    
    def _calculate_combined_score(
        self,
        automatic_result: EvaluationResult,
        human_result: Optional[Dict[str, Any]]
    ) -> float:
        """Calculate combined score from automatic and human evaluation."""
        automatic_score = automatic_result.overall_score
        
        if not human_result or 'overall_statistics' not in human_result:
            return automatic_score
        
        # Calculate average human score (normalized to 0-1 scale)
        human_stats = human_result['overall_statistics']
        human_scores = []
        
        for criterion in ['factual_accuracy', 'relevance', 'completeness', 'clarity', 'overall_quality']:
            if criterion in human_stats:
                score = human_stats[criterion].get('mean', 3.0)
                normalized_score = (score - 1) / 4  # Convert 1-5 scale to 0-1
                human_scores.append(normalized_score)
        
        if human_scores:
            human_score = sum(human_scores) / len(human_scores)
            # Weight: 60% automatic, 40% human
            combined_score = 0.6 * automatic_score + 0.4 * human_score
        else:
            combined_score = automatic_score
        
        return combined_score
    
    def _calculate_overall_ranking(
        self,
        system_scores: Dict[str, Dict[str, float]],
        criteria: List[str]
    ) -> List[str]:
        """Calculate overall ranking across all criteria."""
        system_averages = {}
        
        for system_name, scores in system_scores.items():
            relevant_scores = [scores.get(criterion, 0.0) for criterion in criteria if criterion in scores]
            if relevant_scores:
                system_averages[system_name] = sum(relevant_scores) / len(relevant_scores)
            else:
                system_averages[system_name] = 0.0
        
        # Sort by average score
        ranked_systems = sorted(
            system_averages.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [system_name for system_name, _ in ranked_systems]
    
    def _generate_comparison_summary(
        self,
        system_scores: Dict[str, Dict[str, float]],
        rankings: Dict[str, List[str]]
    ) -> Dict[str, Any]:
        """Generate summary of system comparison."""
        if not system_scores:
            return {}
        
        # Find best performing system for each criterion
        best_systems = {}
        for criterion, ranking in rankings.items():
            if ranking:
                best_systems[criterion] = ranking[0]
        
        # Calculate performance gaps
        performance_gaps = {}
        for criterion, ranking in rankings.items():
            if len(ranking) >= 2:
                best_score = system_scores[ranking[0]].get(criterion, 0.0)
                worst_score = system_scores[ranking[-1]].get(criterion, 0.0)
                gap = best_score - worst_score
                performance_gaps[criterion] = gap
        
        return {
            'best_systems_by_criterion': best_systems,
            'performance_gaps': performance_gaps,
            'num_systems_compared': len(system_scores)
        }
    
    def _generate_performance_insights(
        self,
        result: ComprehensiveEvaluationResult
    ) -> Dict[str, Any]:
        """Generate insights from evaluation results."""
        insights = []
        
        # Analyze automatic metrics
        auto_metrics = result.automatic_metrics
        
        if auto_metrics.rouge_scores.get('rougeL', 0.0) < 0.3:
            insights.append("Low ROUGE-L score suggests poor content overlap with references")
        
        if auto_metrics.bert_score.get('f1', 0.0) < 0.5:
            insights.append("Low BERTScore indicates semantic dissimilarity from references")
        
        if auto_metrics.legal_metrics.get('legal_term_preservation', 0.0) < 0.5:
            insights.append("Poor legal term preservation may affect domain accuracy")
        
        if auto_metrics.legal_metrics.get('factual_grounding', 0.0) < 0.4:
            insights.append("Low factual grounding score suggests responses may not be well-supported by sources")
        
        # Analyze human evaluation if available
        if result.human_evaluation:
            human_stats = result.human_evaluation.get('overall_statistics', {})
            
            for criterion, stats in human_stats.items():
                mean_score = stats.get('mean', 3.0)
                if mean_score < 2.5:
                    insights.append(f"Human evaluators rated {criterion} as below average")
                elif mean_score > 4.0:
                    insights.append(f"Human evaluators rated {criterion} as excellent")
        
        return {
            'insights': insights,
            'strengths': self._identify_strengths(result),
            'areas_for_improvement': self._identify_improvements(result)
        }
    
    def _identify_strengths(self, result: ComprehensiveEvaluationResult) -> List[str]:
        """Identify system strengths based on evaluation."""
        strengths = []
        
        auto_metrics = result.automatic_metrics
        
        if auto_metrics.rouge_scores.get('rougeL', 0.0) > 0.7:
            strengths.append("Strong content overlap with reference texts")
        
        if auto_metrics.bert_score.get('f1', 0.0) > 0.8:
            strengths.append("High semantic similarity to references")
        
        if auto_metrics.legal_metrics.get('legal_term_preservation', 0.0) > 0.8:
            strengths.append("Excellent preservation of legal terminology")
        
        if auto_metrics.legal_metrics.get('reasoning_quality', 0.0) > 0.7:
            strengths.append("Good legal reasoning quality")
        
        return strengths
    
    def _identify_improvements(self, result: ComprehensiveEvaluationResult) -> List[str]:
        """Identify areas for improvement."""
        improvements = []
        
        auto_metrics = result.automatic_metrics
        
        if auto_metrics.rouge_scores.get('rouge1', 0.0) < 0.5:
            improvements.append("Improve content relevance and overlap")
        
        if auto_metrics.legal_metrics.get('completeness', 0.0) < 0.6:
            improvements.append("Enhance response completeness")
        
        if auto_metrics.legal_metrics.get('factual_grounding', 0.0) < 0.6:
            improvements.append("Strengthen factual grounding in source documents")
        
        if auto_metrics.legal_metrics.get('citation_accuracy', 0.0) < 0.7:
            improvements.append("Improve accuracy of legal citations")
        
        return improvements
    
    def _generate_recommendations(self, result: ComprehensiveEvaluationResult) -> List[str]:
        """Generate actionable recommendations."""
        recommendations = []
        
        # Based on performance analysis
        if result.automatic_metrics.overall_score < 0.5:
            recommendations.append("Consider fine-tuning the model on domain-specific legal data")
        
        if result.automatic_metrics.legal_metrics.get('legal_term_preservation', 0.0) < 0.6:
            recommendations.append("Implement legal terminology preservation mechanisms")
        
        if result.automatic_metrics.legal_metrics.get('factual_grounding', 0.0) < 0.5:
            recommendations.append("Enhance retrieval quality and grounding verification")
        
        # Add human evaluation recommendations if available
        if result.human_evaluation:
            recommendations.append("Continue human evaluation to validate automatic metrics")
        else:
            recommendations.append("Consider adding human evaluation for comprehensive assessment")
        
        return recommendations
    
    def _save_report(self, report: Dict[str, Any], output_path: str):
        """Save evaluation report to file."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"Evaluation report saved to {output_path}")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default evaluation configuration."""
        return {
            'automatic_metrics': {
                'rouge_types': ['rouge1', 'rouge2', 'rougeL'],
                'bert_model': 'microsoft/deberta-xlarge-mnli',
                'legal_term_weight': 0.3,
                'factual_weight': 0.4,
                'fluency_weight': 0.3
            },
            'human_evaluation': {
                'criteria': ['factual_accuracy', 'relevance', 'completeness', 'clarity', 'legal_soundness'],
                'scale': '1-5',
                'min_annotators_per_task': 2
            },
            'combination_weights': {
                'automatic': 0.6,
                'human': 0.4
            }
        }


def demo_evaluation_orchestrator():
    """Demonstrate the evaluation orchestrator."""
    
    print("=== Legal Evaluation Orchestrator Demo ===\n")
    
    # Initialize orchestrator
    orchestrator = LegalEvaluationOrchestrator()
    
    # Sample data
    predictions = [
        "A contract requires offer, acceptance, consideration, and capacity.",
        "Negligence involves duty, breach, causation, and damages.",
        "Criminal law requires proof beyond reasonable doubt."
    ]
    
    references = [
        "Valid contracts must have offer, acceptance, consideration, and legal capacity.",
        "Negligence requires proving duty of care, breach, causation, and actual damages.",
        "Criminal cases require proof beyond reasonable doubt for conviction."
    ]
    
    sources = [
        "Contract law fundamentals include mutual assent through offer and acceptance...",
        "Tort law negligence elements are well-established in legal precedent...",
        "Criminal law burden of proof is higher than civil law standards..."
    ]
    
    # Perform evaluation
    print("Performing comprehensive evaluation...")
    result = orchestrator.evaluate_system(
        predictions=predictions,
        references=references,
        sources=sources,
        system_name="Legal AI Demo System",
        include_human_eval=False,  # Set to False for demo
        evaluation_type="qa"
    )
    
    print(f"Combined Score: {result.combined_score:.3f}")
    print(f"Automatic Overall Score: {result.automatic_metrics.overall_score:.3f}")
    print()
    
    # Generate report
    report = orchestrator.generate_evaluation_report(result)
    
    print("Evaluation Report Summary:")
    print(f"  System: {report['evaluation_summary']['system_name']}")
    print(f"  Samples: {report['evaluation_summary']['num_samples']}")
    print(f"  ROUGE-L: {report['automatic_metrics']['rouge_scores']['rougeL']:.3f}")
    print(f"  BERT F1: {report['automatic_metrics']['bert_scores']['f1']:.3f}")
    print()
    
    print("Performance Insights:")
    insights = report.get('performance_insights', {})
    for strength in insights.get('strengths', [])[:2]:
        print(f"  ✓ {strength}")
    for improvement in insights.get('areas_for_improvement', [])[:2]:
        print(f"  ⚠ {improvement}")
    
    print("\nRecommendations:")
    for rec in report.get('recommendations', [])[:3]:
        print(f"  • {rec}")
    
    print("\nOrchestrator Features:")
    print("- Combines automatic metrics with human evaluation")
    print("- System comparison and ranking")
    print("- Performance tracking over time")
    print("- Comprehensive reporting")
    print("- Actionable recommendations")


if __name__ == "__main__":
    demo_evaluation_orchestrator()
