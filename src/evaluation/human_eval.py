"""
Human evaluation framework for legal RAG and summarization systems.
Provides structured evaluation protocols and annotation tools.
"""

import json
import logging
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import uuid


@dataclass
class HumanEvaluationCriteria:
    """Criteria for human evaluation."""
    factual_accuracy: int  # 1-5 scale
    relevance: int         # 1-5 scale  
    completeness: int      # 1-5 scale
    clarity: int           # 1-5 scale
    legal_soundness: int   # 1-5 scale
    overall_quality: int   # 1-5 scale
    comments: str = ""


@dataclass
class EvaluationTask:
    """Individual evaluation task for annotators."""
    task_id: str
    task_type: str  # 'qa', 'summarization', 'retrieval'
    question: Optional[str] = None
    source_documents: List[str] = None
    system_output: str = ""
    reference_output: Optional[str] = None
    metadata: Dict[str, Any] = None


@dataclass
class HumanAnnotation:
    """Human annotation result."""
    task_id: str
    annotator_id: str
    criteria_scores: HumanEvaluationCriteria
    timestamp: str
    time_spent_seconds: int
    confidence: int  # 1-5 scale
    expertise_level: str  # 'novice', 'intermediate', 'expert'


class HumanEvaluationFramework:
    """
    Framework for conducting human evaluation of legal AI systems.
    Supports multiple evaluation tasks and annotation protocols.
    """
    
    def __init__(
        self,
        annotation_guidelines_path: Optional[str] = None,
        inter_annotator_agreement_threshold: float = 0.7
    ):
        """
        Initialize human evaluation framework.
        
        Args:
            annotation_guidelines_path: Path to annotation guidelines
            inter_annotator_agreement_threshold: Minimum agreement threshold
        """
        self.annotation_guidelines_path = annotation_guidelines_path
        self.agreement_threshold = inter_annotator_agreement_threshold
        
        # Store evaluation tasks and annotations
        self.tasks: Dict[str, EvaluationTask] = {}
        self.annotations: Dict[str, List[HumanAnnotation]] = {}
        
        # Evaluation protocols
        self.evaluation_protocols = self._load_evaluation_protocols()
        
        self.logger = logging.getLogger(__name__)
    
    def create_evaluation_batch(
        self,
        system_outputs: List[str],
        questions: Optional[List[str]] = None,
        source_documents: Optional[List[List[str]]] = None,
        reference_outputs: Optional[List[str]] = None,
        task_type: str = "qa",
        metadata: Optional[List[Dict]] = None
    ) -> List[str]:
        """
        Create a batch of evaluation tasks.
        
        Args:
            system_outputs: System-generated outputs to evaluate
            questions: Original questions (for QA tasks)
            source_documents: Source documents used
            reference_outputs: Gold standard references
            task_type: Type of task ('qa', 'summarization', 'retrieval')
            metadata: Additional metadata for each task
            
        Returns:
            List of task IDs
        """
        task_ids = []
        
        for i, output in enumerate(system_outputs):
            task_id = str(uuid.uuid4())
            
            task = EvaluationTask(
                task_id=task_id,
                task_type=task_type,
                question=questions[i] if questions else None,
                source_documents=source_documents[i] if source_documents else [],
                system_output=output,
                reference_output=reference_outputs[i] if reference_outputs else None,
                metadata=metadata[i] if metadata else {}
            )
            
            self.tasks[task_id] = task
            self.annotations[task_id] = []
            task_ids.append(task_id)
        
        self.logger.info(f"Created {len(task_ids)} evaluation tasks of type '{task_type}'")
        return task_ids
    
    def get_annotation_interface(self, task_id: str) -> Dict[str, Any]:
        """
        Get annotation interface data for a specific task.
        
        Args:
            task_id: Task identifier
            
        Returns:
            Interface data for annotation tool
        """
        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not found")
        
        task = self.tasks[task_id]
        
        # Create annotation interface
        interface_data = {
            'task_id': task_id,
            'task_type': task.task_type,
            'instructions': self._get_task_instructions(task.task_type),
            'evaluation_criteria': self._get_evaluation_criteria(task.task_type),
            'content': {
                'question': task.question,
                'source_documents': task.source_documents,
                'system_output': task.system_output,
                'reference_output': task.reference_output
            },
            'annotation_form': self._get_annotation_form(task.task_type)
        }
        
        return interface_data
    
    def submit_annotation(
        self,
        task_id: str,
        annotator_id: str,
        criteria_scores: Dict[str, int],
        comments: str = "",
        time_spent: int = 0,
        confidence: int = 3,
        expertise_level: str = "intermediate"
    ) -> bool:
        """
        Submit human annotation for a task.
        
        Args:
            task_id: Task identifier
            annotator_id: Annotator identifier
            criteria_scores: Scores for evaluation criteria
            comments: Additional comments
            time_spent: Time spent on annotation (seconds)
            confidence: Annotator confidence (1-5)
            expertise_level: Annotator expertise level
            
        Returns:
            Success status
        """
        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not found")
        
        # Validate scores
        for criterion, score in criteria_scores.items():
            if not 1 <= score <= 5:
                raise ValueError(f"Score for {criterion} must be between 1 and 5")
        
        # Create evaluation criteria object
        evaluation_criteria = HumanEvaluationCriteria(
            factual_accuracy=criteria_scores.get('factual_accuracy', 3),
            relevance=criteria_scores.get('relevance', 3),
            completeness=criteria_scores.get('completeness', 3),
            clarity=criteria_scores.get('clarity', 3),
            legal_soundness=criteria_scores.get('legal_soundness', 3),
            overall_quality=criteria_scores.get('overall_quality', 3),
            comments=comments
        )
        
        # Create annotation
        annotation = HumanAnnotation(
            task_id=task_id,
            annotator_id=annotator_id,
            criteria_scores=evaluation_criteria,
            timestamp=datetime.now().isoformat(),
            time_spent_seconds=time_spent,
            confidence=confidence,
            expertise_level=expertise_level
        )
        
        # Store annotation
        self.annotations[task_id].append(annotation)
        
        self.logger.info(f"Annotation submitted for task {task_id} by {annotator_id}")
        return True
    
    def calculate_inter_annotator_agreement(
        self,
        task_ids: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Calculate inter-annotator agreement for evaluation criteria.
        
        Args:
            task_ids: Specific tasks to analyze (None for all)
            
        Returns:
            Agreement scores for each criterion
        """
        if task_ids is None:
            task_ids = list(self.tasks.keys())
        
        # Filter tasks with multiple annotations
        multi_annotated_tasks = [
            tid for tid in task_ids 
            if len(self.annotations.get(tid, [])) >= 2
        ]
        
        if not multi_annotated_tasks:
            return {}
        
        # Calculate agreement for each criterion
        criteria_names = [
            'factual_accuracy', 'relevance', 'completeness', 
            'clarity', 'legal_soundness', 'overall_quality'
        ]
        
        agreement_scores = {}
        
        for criterion in criteria_names:
            agreements = []
            
            for task_id in multi_annotated_tasks:
                annotations = self.annotations[task_id]
                scores = [getattr(ann.criteria_scores, criterion) for ann in annotations]
                
                # Calculate pairwise agreement (simplified)
                if len(scores) >= 2:
                    # Use average absolute difference as disagreement measure
                    avg_score = sum(scores) / len(scores)
                    avg_diff = sum(abs(score - avg_score) for score in scores) / len(scores)
                    agreement = max(0, 1 - (avg_diff / 2))  # Normalize to 0-1 scale
                    agreements.append(agreement)
            
            if agreements:
                agreement_scores[criterion] = sum(agreements) / len(agreements)
        
        return agreement_scores
    
    def generate_evaluation_report(
        self,
        task_ids: Optional[List[str]] = None,
        include_individual_scores: bool = True
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            task_ids: Specific tasks to include (None for all)
            include_individual_scores: Whether to include individual scores
            
        Returns:
            Evaluation report
        """
        if task_ids is None:
            task_ids = list(self.tasks.keys())
        
        # Filter tasks with annotations
        annotated_tasks = [
            tid for tid in task_ids 
            if self.annotations.get(tid, [])
        ]
        
        if not annotated_tasks:
            return {'error': 'No annotated tasks found'}
        
        # Calculate aggregate statistics
        all_scores = {
            'factual_accuracy': [],
            'relevance': [],
            'completeness': [],
            'clarity': [],
            'legal_soundness': [],
            'overall_quality': []
        }
        
        task_results = {}
        
        for task_id in annotated_tasks:
            annotations = self.annotations[task_id]
            task_scores = {}
            
            # Average scores across annotators for this task
            for criterion in all_scores.keys():
                scores = [getattr(ann.criteria_scores, criterion) for ann in annotations]
                avg_score = sum(scores) / len(scores)
                task_scores[criterion] = avg_score
                all_scores[criterion].append(avg_score)
            
            if include_individual_scores:
                task_results[task_id] = {
                    'average_scores': task_scores,
                    'num_annotators': len(annotations),
                    'task_type': self.tasks[task_id].task_type
                }
        
        # Calculate overall statistics
        overall_stats = {}
        for criterion, scores in all_scores.items():
            if scores:
                overall_stats[criterion] = {
                    'mean': sum(scores) / len(scores),
                    'min': min(scores),
                    'max': max(scores),
                    'std': (sum((x - sum(scores)/len(scores))**2 for x in scores) / len(scores))**0.5
                }
        
        # Inter-annotator agreement
        agreement_scores = self.calculate_inter_annotator_agreement(task_ids)
        
        report = {
            'evaluation_summary': {
                'total_tasks': len(annotated_tasks),
                'total_annotations': sum(len(self.annotations[tid]) for tid in annotated_tasks),
                'task_types': list(set(self.tasks[tid].task_type for tid in annotated_tasks))
            },
            'overall_statistics': overall_stats,
            'inter_annotator_agreement': agreement_scores,
            'report_generated': datetime.now().isoformat()
        }
        
        if include_individual_scores:
            report['task_results'] = task_results
        
        return report
    
    def export_annotations(
        self,
        filepath: str,
        task_ids: Optional[List[str]] = None,
        format: str = 'json'
    ):
        """
        Export annotations to file.
        
        Args:
            filepath: Output file path
            task_ids: Specific tasks to export (None for all)
            format: Export format ('json', 'csv')
        """
        if task_ids is None:
            task_ids = list(self.tasks.keys())
        
        export_data = {
            'tasks': {tid: asdict(self.tasks[tid]) for tid in task_ids if tid in self.tasks},
            'annotations': {
                tid: [asdict(ann) for ann in self.annotations.get(tid, [])]
                for tid in task_ids
            },
            'export_timestamp': datetime.now().isoformat()
        }
        
        if format.lower() == 'json':
            with open(filepath, 'w') as f:
                json.dump(export_data, f, indent=2)
        else:
            raise ValueError(f"Unsupported export format: {format}")
        
        self.logger.info(f"Exported annotations to {filepath}")
    
    def _load_evaluation_protocols(self) -> Dict[str, Any]:
        """Load evaluation protocols for different task types."""
        return {
            'qa': {
                'description': 'Question Answering Evaluation',
                'criteria': ['factual_accuracy', 'relevance', 'completeness', 'clarity'],
                'instructions': 'Evaluate the quality of the answer given the question and source documents.'
            },
            'summarization': {
                'description': 'Document Summarization Evaluation',
                'criteria': ['factual_accuracy', 'completeness', 'clarity', 'legal_soundness'],
                'instructions': 'Evaluate how well the summary captures the key points of the original document.'
            },
            'retrieval': {
                'description': 'Document Retrieval Evaluation',
                'criteria': ['relevance', 'completeness', 'legal_soundness'],
                'instructions': 'Evaluate the relevance and quality of retrieved documents for the given query.'
            }
        }
    
    def _get_task_instructions(self, task_type: str) -> str:
        """Get instructions for specific task type."""
        return self.evaluation_protocols.get(task_type, {}).get('instructions', '')
    
    def _get_evaluation_criteria(self, task_type: str) -> List[str]:
        """Get evaluation criteria for specific task type."""
        return self.evaluation_protocols.get(task_type, {}).get('criteria', [])
    
    def _get_annotation_form(self, task_type: str) -> Dict[str, Any]:
        """Get annotation form structure for task type."""
        base_form = {
            'factual_accuracy': {
                'label': 'Factual Accuracy',
                'description': 'How factually accurate is the output?',
                'scale': '1 (Completely inaccurate) to 5 (Completely accurate)'
            },
            'relevance': {
                'label': 'Relevance',
                'description': 'How relevant is the output to the input?',
                'scale': '1 (Not relevant) to 5 (Highly relevant)'
            },
            'completeness': {
                'label': 'Completeness',
                'description': 'How complete is the output?',
                'scale': '1 (Incomplete) to 5 (Comprehensive)'
            },
            'clarity': {
                'label': 'Clarity',
                'description': 'How clear and understandable is the output?',
                'scale': '1 (Very unclear) to 5 (Very clear)'
            },
            'legal_soundness': {
                'label': 'Legal Soundness',
                'description': 'How legally sound is the output?',
                'scale': '1 (Legally problematic) to 5 (Legally sound)'
            },
            'overall_quality': {
                'label': 'Overall Quality',
                'description': 'Overall assessment of output quality',
                'scale': '1 (Poor) to 5 (Excellent)'
            }
        }
        
        # Filter criteria based on task type
        relevant_criteria = self._get_evaluation_criteria(task_type)
        if relevant_criteria:
            filtered_form = {k: v for k, v in base_form.items() if k in relevant_criteria}
            filtered_form['overall_quality'] = base_form['overall_quality']  # Always include
            return filtered_form
        
        return base_form


def demo_human_evaluation():
    """Demonstrate human evaluation framework."""
    
    print("=== Human Evaluation Framework Demo ===\n")
    
    # Initialize framework
    framework = HumanEvaluationFramework()
    
    # Create sample evaluation batch
    system_outputs = [
        "A contract requires offer, acceptance, consideration, and capacity.",
        "Negligence involves duty, breach, causation, and damages.",
        "Criminal law requires proof beyond reasonable doubt."
    ]
    
    questions = [
        "What are the elements of a valid contract?",
        "What must be proven for negligence?",
        "What is the burden of proof in criminal law?"
    ]
    
    task_ids = framework.create_evaluation_batch(
        system_outputs=system_outputs,
        questions=questions,
        task_type="qa"
    )
    
    print(f"Created {len(task_ids)} evaluation tasks")
    print(f"Task IDs: {task_ids[:2]}...") # Show first 2 for brevity
    print()
    
    # Simulate annotations
    print("Simulating human annotations...")
    
    # Annotator 1
    framework.submit_annotation(
        task_id=task_ids[0],
        annotator_id="annotator_1",
        criteria_scores={
            'factual_accuracy': 5,
            'relevance': 5,
            'completeness': 4,
            'clarity': 5,
            'legal_soundness': 5,
            'overall_quality': 5
        },
        comments="Accurate and complete answer",
        confidence=5,
        expertise_level="expert"
    )
    
    # Annotator 2 (slight disagreement)
    framework.submit_annotation(
        task_id=task_ids[0],
        annotator_id="annotator_2",
        criteria_scores={
            'factual_accuracy': 4,
            'relevance': 5,
            'completeness': 3,
            'clarity': 4,
            'legal_soundness': 4,
            'overall_quality': 4
        },
        comments="Good answer but could be more detailed",
        confidence=4,
        expertise_level="intermediate"
    )
    
    print("Submitted 2 annotations for first task")
    print()
    
    # Calculate inter-annotator agreement
    agreement = framework.calculate_inter_annotator_agreement([task_ids[0]])
    print("Inter-Annotator Agreement:")
    for criterion, score in agreement.items():
        print(f"  {criterion}: {score:.3f}")
    print()
    
    # Generate evaluation report
    report = framework.generate_evaluation_report([task_ids[0]])
    
    print("Evaluation Report Summary:")
    print(f"  Total tasks: {report['evaluation_summary']['total_tasks']}")
    print(f"  Total annotations: {report['evaluation_summary']['total_annotations']}")
    print()
    
    print("Overall Statistics (for annotated tasks):")
    for criterion, stats in report['overall_statistics'].items():
        print(f"  {criterion}: {stats['mean']:.2f} (±{stats['std']:.2f})")
    
    print("\nHuman Evaluation Features:")
    print("- Structured annotation protocols")
    print("- Multiple evaluation criteria")
    print("- Inter-annotator agreement calculation")
    print("- Comprehensive reporting")
    print("- Export capabilities")


if __name__ == "__main__":
    demo_human_evaluation()
