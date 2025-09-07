"""
Legal Domain RAG and Summarization Pipeline - Main Application

This is the main entry point for the Legal Domain Retrieval-Augmented Generation
and Summarization Pipeline. It provides a command-line interface and web API
for the complete legal document processing system.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('legal_rag_pipeline.log')
    ]
)

logger = logging.getLogger(__name__)

# Import pipeline components
try:
    from src.data import quick_load_and_process, get_default_processor, get_default_loader
    from src.retrieval import HybridLegalRetriever
    from src.llm import LegalQAPipeline, LegalLLMInterface
    from src.summarization import LegalPegasusSummarizer, LegalSummaryPostProcessor
    from src.evaluation import LegalEvaluationOrchestrator
except ImportError as e:
    logger.error(f"Import error: {e}")
    logger.error("Please ensure all dependencies are installed and the package is properly configured")
    sys.exit(1)


class LegalRAGPipeline:
    """
    Complete Legal Domain RAG and Summarization Pipeline.
    
    This class orchestrates the entire pipeline from document loading
    to question answering and summarization with evaluation.
    """
    
    def __init__(
        self,
        retriever_config: Optional[Dict] = None,
        llm_config: Optional[Dict] = None,
        summarizer_config: Optional[Dict] = None,
        evaluator_config: Optional[Dict] = None
    ):
        """
        Initialize the complete pipeline.
        
        Args:
            retriever_config: Configuration for retrieval system
            llm_config: Configuration for LLM interface
            summarizer_config: Configuration for summarization
            evaluator_config: Configuration for evaluation
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Default configurations
        self.retriever_config = retriever_config or {
            'bm25_weight': 0.3,
            'faiss_weight': 0.7,
            'top_k': 10
        }
        
        self.llm_config = llm_config or {
            'provider': 'openai',
            'model': 'gpt-3.5-turbo',
            'temperature': 0.1,
            'max_tokens': 1000
        }
        
        self.summarizer_config = summarizer_config or {
            'model_name': 'google/pegasus-legal_contracts',
            'max_length': 512,
            'min_length': 50
        }
        
        self.evaluator_config = evaluator_config or {
            'compute_rouge': True,
            'compute_bleu': True,
            'compute_bertscore': True,
            'compute_legal_metrics': True
        }
        
        # Initialize components
        self.documents = []
        self.retriever = None
        self.qa_pipeline = None
        self.summarizer = None
        self.post_processor = None
        self.evaluator = None
        
        self.logger.info("Legal RAG Pipeline initialized")
    
    def load_documents(
        self,
        data_path: str,
        format: str = "auto",
        **kwargs
    ) -> int:
        """
        Load and process legal documents.
        
        Args:
            data_path: Path to document data
            format: Data format (auto-detected if not specified)
            **kwargs: Additional arguments for data loading
            
        Returns:
            Number of documents loaded
        """
        self.logger.info(f"Loading documents from: {data_path}")
        
        try:
            # Load and process documents
            self.documents = quick_load_and_process(
                data_path,
                format=format,
                **kwargs
            )
            
            self.logger.info(f"Successfully loaded {len(self.documents)} documents")
            return len(self.documents)
            
        except Exception as e:
            self.logger.error(f"Error loading documents: {e}")
            raise
    
    def setup_retrieval(self) -> None:
        """Setup the retrieval system with loaded documents."""
        if not self.documents:
            raise ValueError("No documents loaded. Call load_documents() first.")
        
        self.logger.info("Setting up retrieval system...")
        
        try:
            # Initialize hybrid retriever
            self.retriever = HybridLegalRetriever(
                bm25_weight=self.retriever_config['bm25_weight'],
                faiss_weight=self.retriever_config['faiss_weight']
            )
            
            # Prepare document texts for indexing
            texts = [doc.content for doc in self.documents]
            doc_ids = [doc.doc_id for doc in self.documents]
            
            # Build indices
            self.retriever.build_indices(texts, doc_ids)
            
            self.logger.info("Retrieval system setup complete")
            
        except Exception as e:
            self.logger.error(f"Error setting up retrieval: {e}")
            raise
    
    def setup_qa_pipeline(self) -> None:
        """Setup the question answering pipeline."""
        if not self.retriever:
            raise ValueError("Retrieval system not setup. Call setup_retrieval() first.")
        
        self.logger.info("Setting up QA pipeline...")
        
        try:
            # Initialize LLM interface
            llm_interface = LegalLLMInterface(
                provider=self.llm_config['provider'],
                model=self.llm_config['model'],
                temperature=self.llm_config['temperature'],
                max_tokens=self.llm_config['max_tokens']
            )
            
            # Initialize QA pipeline
            self.qa_pipeline = LegalQAPipeline(
                retriever=self.retriever,
                llm=llm_interface,
                top_k=self.retriever_config['top_k']
            )
            
            self.logger.info("QA pipeline setup complete")
            
        except Exception as e:
            self.logger.error(f"Error setting up QA pipeline: {e}")
            raise
    
    def setup_summarization(self) -> None:
        """Setup the summarization pipeline."""
        self.logger.info("Setting up summarization pipeline...")
        
        try:
            # Initialize summarizer
            self.summarizer = LegalPegasusSummarizer(
                model_name=self.summarizer_config['model_name'],
                max_length=self.summarizer_config['max_length'],
                min_length=self.summarizer_config['min_length']
            )
            
            # Initialize post-processor
            self.post_processor = LegalSummaryPostProcessor()
            
            self.logger.info("Summarization pipeline setup complete")
            
        except Exception as e:
            self.logger.error(f"Error setting up summarization: {e}")
            raise
    
    def setup_evaluation(self) -> None:
        """Setup the evaluation system."""
        self.logger.info("Setting up evaluation system...")
        
        try:
            self.evaluator = LegalEvaluationOrchestrator(
                compute_rouge=self.evaluator_config['compute_rouge'],
                compute_bleu=self.evaluator_config['compute_bleu'],
                compute_bertscore=self.evaluator_config['compute_bertscore'],
                compute_legal_metrics=self.evaluator_config['compute_legal_metrics']
            )
            
            self.logger.info("Evaluation system setup complete")
            
        except Exception as e:
            self.logger.error(f"Error setting up evaluation: {e}")
            raise
    
    def setup_complete_pipeline(self) -> None:
        """Setup all pipeline components."""
        self.logger.info("Setting up complete pipeline...")
        
        if not self.documents:
            raise ValueError("No documents loaded. Call load_documents() first.")
        
        self.setup_retrieval()
        self.setup_qa_pipeline()
        self.setup_summarization()
        self.setup_evaluation()
        
        self.logger.info("Complete pipeline setup finished")
    
    def answer_question(
        self,
        question: str,
        include_sources: bool = True,
        check_grounding: bool = True
    ) -> Dict[str, Any]:
        """
        Answer a legal question using the RAG pipeline.
        
        Args:
            question: Legal question to answer
            include_sources: Whether to include source documents
            check_grounding: Whether to perform grounding check
            
        Returns:
            Dictionary containing answer and metadata
        """
        if not self.qa_pipeline:
            raise ValueError("QA pipeline not setup. Call setup_qa_pipeline() first.")
        
        self.logger.info(f"Answering question: {question[:100]}...")
        
        try:
            result = self.qa_pipeline.answer_question(
                question=question,
                include_sources=include_sources,
                check_grounding=check_grounding
            )
            
            self.logger.info("Question answered successfully")
            return result
            
        except Exception as e:
            self.logger.error(f"Error answering question: {e}")
            raise
    
    def summarize_document(
        self,
        document_text: str,
        summary_type: str = "abstractive",
        post_process: bool = True
    ) -> Dict[str, Any]:
        """
        Summarize a legal document.
        
        Args:
            document_text: Text to summarize
            summary_type: Type of summary to generate
            post_process: Whether to apply post-processing
            
        Returns:
            Dictionary containing summary and metadata
        """
        if not self.summarizer:
            raise ValueError("Summarizer not setup. Call setup_summarization() first.")
        
        self.logger.info(f"Summarizing document ({len(document_text)} chars)...")
        
        try:
            # Generate summary
            summary_result = self.summarizer.summarize(
                text=document_text,
                summary_type=summary_type
            )
            
            # Apply post-processing if requested
            if post_process and self.post_processor:
                summary_result = self.post_processor.process_summary(
                    summary_result['summary'],
                    original_text=document_text
                )
            
            self.logger.info("Document summarized successfully")
            return summary_result
            
        except Exception as e:
            self.logger.error(f"Error summarizing document: {e}")
            raise
    
    def evaluate_system(
        self,
        test_questions: List[str],
        reference_answers: List[str],
        test_documents: Optional[List[str]] = None,
        reference_summaries: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate the complete system performance.
        
        Args:
            test_questions: Questions for QA evaluation
            reference_answers: Reference answers for QA
            test_documents: Documents for summarization evaluation
            reference_summaries: Reference summaries
            
        Returns:
            Comprehensive evaluation results
        """
        if not self.evaluator:
            raise ValueError("Evaluator not setup. Call setup_evaluation() first.")
        
        self.logger.info("Starting system evaluation...")
        
        try:
            # Generate system answers
            system_answers = []
            for question in test_questions:
                result = self.answer_question(question, include_sources=False)
                system_answers.append(result['answer'])
            
            # Generate system summaries if documents provided
            system_summaries = []
            if test_documents and reference_summaries:
                for doc in test_documents:
                    result = self.summarize_document(doc, post_process=True)
                    system_summaries.append(result['summary'])
            
            # Run evaluation
            evaluation_results = self.evaluator.evaluate_complete_system(
                questions=test_questions,
                generated_answers=system_answers,
                reference_answers=reference_answers,
                documents=test_documents or [],
                generated_summaries=system_summaries,
                reference_summaries=reference_summaries or []
            )
            
            self.logger.info("System evaluation completed")
            return evaluation_results
            
        except Exception as e:
            self.logger.error(f"Error during evaluation: {e}")
            raise
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get information about the current system state."""
        return {
            'documents_loaded': len(self.documents),
            'retriever_ready': self.retriever is not None,
            'qa_pipeline_ready': self.qa_pipeline is not None,
            'summarizer_ready': self.summarizer is not None,
            'evaluator_ready': self.evaluator is not None,
            'configurations': {
                'retriever': self.retriever_config,
                'llm': self.llm_config,
                'summarizer': self.summarizer_config,
                'evaluator': self.evaluator_config
            }
        }


def main():
    """Main CLI interface for the Legal RAG Pipeline."""
    
    parser = argparse.ArgumentParser(
        description="Legal Domain RAG and Summarization Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s load --data-path legal_docs.json --format json
  %(prog)s qa --question "What are the breach of contract remedies?"
  %(prog)s summarize --document-path contract.txt
  %(prog)s evaluate --test-data test_questions.json
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Load command
    load_parser = subparsers.add_parser('load', help='Load legal documents')
    load_parser.add_argument('--data-path', required=True, help='Path to document data')
    load_parser.add_argument('--format', default='auto', help='Data format (auto, json, csv, xml, txt)')
    load_parser.add_argument('--content-field', default='text', help='Field containing document content')
    
    # QA command
    qa_parser = subparsers.add_parser('qa', help='Answer legal questions')
    qa_parser.add_argument('--question', required=True, help='Legal question to answer')
    qa_parser.add_argument('--no-sources', action='store_true', help='Exclude source documents')
    qa_parser.add_argument('--no-grounding', action='store_true', help='Skip grounding check')
    
    # Summarize command
    sum_parser = subparsers.add_parser('summarize', help='Summarize legal documents')
    sum_parser.add_argument('--document-path', required=True, help='Path to document to summarize')
    sum_parser.add_argument('--summary-type', default='abstractive', help='Type of summary')
    sum_parser.add_argument('--no-post-process', action='store_true', help='Skip post-processing')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate system performance')
    eval_parser.add_argument('--test-data', required=True, help='Path to test data (JSON)')
    eval_parser.add_argument('--output-file', help='Output file for results')
    
    # Setup command
    setup_parser = subparsers.add_parser('setup', help='Setup pipeline components')
    setup_parser.add_argument('--config-file', help='Configuration file (JSON)')
    
    # Info command
    subparsers.add_parser('info', help='Show system information')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize pipeline
    pipeline = LegalRAGPipeline()
    
    try:
        if args.command == 'load':
            count = pipeline.load_documents(
                data_path=args.data_path,
                format=args.format,
                content_field=args.content_field
            )
            print(f"Successfully loaded {count} documents")
            
        elif args.command == 'qa':
            # Load documents if not already loaded
            if not pipeline.documents:
                print("No documents loaded. Please run 'load' command first.")
                return
            
            pipeline.setup_complete_pipeline()
            
            result = pipeline.answer_question(
                question=args.question,
                include_sources=not args.no_sources,
                check_grounding=not args.no_grounding
            )
            
            print(f"Question: {args.question}")
            print(f"Answer: {result['answer']}")
            if result.get('confidence'):
                print(f"Confidence: {result['confidence']:.3f}")
            if result.get('sources') and not args.no_sources:
                print(f"Sources: {len(result['sources'])} documents")
            
        elif args.command == 'summarize':
            pipeline.setup_summarization()
            
            # Read document
            with open(args.document_path, 'r', encoding='utf-8') as f:
                document_text = f.read()
            
            result = pipeline.summarize_document(
                document_text=document_text,
                summary_type=args.summary_type,
                post_process=not args.no_post_process
            )
            
            print(f"Document: {args.document_path}")
            print(f"Summary: {result['summary']}")
            if result.get('metrics'):
                print(f"Compression ratio: {result['metrics'].get('compression_ratio', 'N/A')}")
            
        elif args.command == 'evaluate':
            # Load test data
            with open(args.test_data, 'r', encoding='utf-8') as f:
                test_data = json.load(f)
            
            pipeline.setup_complete_pipeline()
            
            results = pipeline.evaluate_system(
                test_questions=test_data['questions'],
                reference_answers=test_data['answers'],
                test_documents=test_data.get('documents', []),
                reference_summaries=test_data.get('summaries', [])
            )
            
            if args.output_file:
                with open(args.output_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2)
                print(f"Results saved to {args.output_file}")
            else:
                print(json.dumps(results, indent=2))
            
        elif args.command == 'setup':
            if args.config_file:
                with open(args.config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                # Update pipeline configurations
                pipeline.retriever_config.update(config.get('retriever', {}))
                pipeline.llm_config.update(config.get('llm', {}))
                pipeline.summarizer_config.update(config.get('summarizer', {}))
                pipeline.evaluator_config.update(config.get('evaluator', {}))
            
            pipeline.setup_complete_pipeline()
            print("Pipeline setup completed")
            
        elif args.command == 'info':
            info = pipeline.get_system_info()
            print(json.dumps(info, indent=2))
            
    except Exception as e:
        logger.error(f"Command failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
