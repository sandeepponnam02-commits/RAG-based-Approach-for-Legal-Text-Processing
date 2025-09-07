"""
Basic RAG Example - Legal Question Answering

This example demonstrates how to use the Legal RAG Pipeline
for basic question answering on legal documents.
"""

import json
import sys
from pathlib import Path

# Add the parent directory to the path to import modules
sys.path.append(str(Path(__file__).parent.parent))

try:
    from main import LegalRAGPipeline
    from src.data import get_default_loader, get_default_processor
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure you're running from the project root directory")
    sys.exit(1)


def create_sample_legal_documents():
    """Create sample legal documents for demonstration."""
    
    sample_documents = [
        {
            "id": "contract_001",
            "title": "Basic Contract Law Principles",
            "text": """
            A contract is a legally binding agreement between two or more parties that creates 
            mutual obligations enforceable by law. The basic elements of a valid contract include:
            
            1. Offer: One party must make a clear proposal to another party
            2. Acceptance: The other party must accept the offer exactly as proposed
            3. Consideration: Each party must provide something of value
            4. Capacity: All parties must have the legal ability to enter into contracts
            5. Legality: The contract's purpose must be legal
            
            A breach of contract occurs when one party fails to perform any duty specified 
            in the contract. Common remedies for breach include monetary damages, specific 
            performance, and contract cancellation.
            """,
            "document_type": "legal_guide",
            "jurisdiction": "General",
            "year": "2023"
        },
        {
            "id": "negligence_001", 
            "title": "Elements of Negligence",
            "text": """
            Negligence is a legal concept that refers to a failure to exercise the level of 
            care that a reasonable person would exercise under similar circumstances. To 
            establish negligence, a plaintiff must prove four elements:
            
            1. Duty: The defendant owed a legal duty to the plaintiff
            2. Breach: The defendant breached that legal duty by acting or failing to act
            3. Causation: The defendant's actions caused the plaintiff's injury
            4. Damages: The plaintiff suffered actual harm or damages
            
            The standard of care is typically defined as what a reasonable person would do 
            under similar circumstances. In professional contexts, the standard may be 
            higher, requiring the level of care that a reasonable professional would provide.
            """,
            "document_type": "legal_guide",
            "jurisdiction": "General", 
            "year": "2023"
        },
        {
            "id": "property_001",
            "title": "Real Property Rights",
            "text": """
            Real property refers to land and anything permanently attached to it, including 
            buildings, fixtures, and natural resources. Property rights include:
            
            1. Right to possess: The right to occupy and control the property
            2. Right to use: The right to utilize the property for lawful purposes
            3. Right to exclude: The right to prevent others from entering or using the property
            4. Right to transfer: The right to sell, lease, or otherwise convey the property
            
            Property can be owned in different forms including fee simple absolute (complete 
            ownership), life estate (ownership for the duration of a person's life), and 
            leasehold estate (temporary ownership through rental agreements).
            
            Adverse possession allows someone to gain ownership of property by openly occupying 
            it for a statutory period, typically 5-20 years depending on jurisdiction.
            """,
            "document_type": "legal_guide",
            "jurisdiction": "General",
            "year": "2023"
        },
        {
            "id": "employment_001",
            "title": "Employment Law Basics",
            "text": """
            Employment law governs the relationship between employers and employees. Key areas include:
            
            1. Hiring: Anti-discrimination laws prohibit discrimination based on protected 
               characteristics such as race, gender, age, religion, and disability
            2. Wages: Fair Labor Standards Act establishes minimum wage and overtime requirements
            3. Safety: Occupational Safety and Health Act requires safe working conditions
            4. Termination: At-will employment allows termination for any lawful reason, but 
               wrongful termination claims can arise from violations of public policy
            
            Employees have rights to organize, bargain collectively, and be free from 
            harassment and discrimination. Employers have obligations to provide equal 
            opportunities and maintain safe workplaces.
            """,
            "document_type": "legal_guide",
            "jurisdiction": "United States",
            "year": "2023"
        },
        {
            "id": "criminal_001",
            "title": "Criminal Law Fundamentals",
            "text": """
            Criminal law defines offenses against the state and establishes punishments. 
            Key principles include:
            
            1. Actus Reus: The guilty act - there must be a voluntary physical act
            2. Mens Rea: The guilty mind - there must be criminal intent
            3. Causation: The defendant's act must cause the prohibited result
            4. Burden of Proof: Prosecution must prove guilt beyond a reasonable doubt
            
            Criminal offenses are classified as:
            - Felonies: Serious crimes punishable by more than one year in prison
            - Misdemeanors: Less serious crimes punishable by up to one year in jail
            - Infractions: Minor violations typically punishable by fines
            
            Defendants have constitutional rights including the right to remain silent, 
            right to an attorney, and right to a jury trial.
            """,
            "document_type": "legal_guide",
            "jurisdiction": "United States",
            "year": "2023"
        }
    ]
    
    # Save to JSON file
    sample_file = Path("examples/sample_legal_docs.json")
    with open(sample_file, 'w', encoding='utf-8') as f:
        json.dump(sample_documents, f, indent=2)
    
    return str(sample_file)


def main():
    """Main function demonstrating basic RAG usage."""
    
    print("=== Legal RAG Pipeline - Basic Example ===\n")
    
    # Create sample documents
    print("1. Creating sample legal documents...")
    sample_file = create_sample_legal_documents()
    print(f"   Created sample documents: {sample_file}")
    
    # Initialize pipeline
    print("\n2. Initializing Legal RAG Pipeline...")
    pipeline = LegalRAGPipeline()
    
    # Load documents
    print("\n3. Loading legal documents...")
    doc_count = pipeline.load_documents(
        data_path=sample_file,
        format="json",
        content_field="text"
    )
    print(f"   Loaded {doc_count} legal documents")
    
    # Setup complete pipeline
    print("\n4. Setting up pipeline components...")
    try:
        pipeline.setup_complete_pipeline()
        print("   ✓ Retrieval system initialized")
        print("   ✓ QA pipeline configured")
        print("   ✓ Summarization system ready")
        print("   ✓ Evaluation framework setup")
    except Exception as e:
        print(f"   ✗ Setup failed: {e}")
        print("   Note: Some components may require API keys or additional setup")
        return
    
    # Test questions
    test_questions = [
        "What are the elements of a valid contract?",
        "What constitutes negligence in legal terms?",
        "What rights do property owners have?",
        "What are the main areas of employment law?",
        "What is the difference between felonies and misdemeanors?"
    ]
    
    print(f"\n5. Answering {len(test_questions)} legal questions...")
    print("=" * 60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\nQuestion {i}: {question}")
        print("-" * 50)
        
        try:
            # Answer the question
            result = pipeline.answer_question(
                question=question,
                include_sources=True,
                check_grounding=True
            )
            
            print(f"Answer: {result['answer']}")
            
            if 'confidence' in result:
                print(f"Confidence: {result['confidence']:.3f}")
            
            if 'sources' in result and result['sources']:
                print(f"Sources: {len(result['sources'])} relevant documents")
                for j, source in enumerate(result['sources'][:2], 1):
                    print(f"  {j}. {source.get('title', 'Untitled')} (Score: {source.get('score', 'N/A'):.3f})")
            
            if 'grounding_check' in result:
                grounding = result['grounding_check']
                print(f"Grounding: {grounding.get('is_grounded', 'Unknown')} (Score: {grounding.get('score', 'N/A'):.3f})")
        
        except Exception as e:
            print(f"Error answering question: {e}")
    
    # Test summarization
    print(f"\n6. Testing document summarization...")
    print("=" * 60)
    
    try:
        # Get a sample document to summarize
        sample_doc = pipeline.documents[0]  # First document
        
        print(f"\nSummarizing: {sample_doc.title}")
        print("-" * 50)
        
        summary_result = pipeline.summarize_document(
            document_text=sample_doc.content,
            summary_type="abstractive",
            post_process=True
        )
        
        print(f"Original length: {len(sample_doc.content)} characters")
        print(f"Summary length: {len(summary_result['summary'])} characters")
        print(f"Summary: {summary_result['summary']}")
        
        if 'metrics' in summary_result:
            metrics = summary_result['metrics']
            if 'compression_ratio' in metrics:
                print(f"Compression ratio: {metrics['compression_ratio']:.2f}")
    
    except Exception as e:
        print(f"Error during summarization: {e}")
    
    # Show system info
    print(f"\n7. System Information:")
    print("=" * 60)
    
    info = pipeline.get_system_info()
    print(f"Documents loaded: {info['documents_loaded']}")
    print(f"Retriever ready: {info['retriever_ready']}")
    print(f"QA pipeline ready: {info['qa_pipeline_ready']}")
    print(f"Summarizer ready: {info['summarizer_ready']}")
    print(f"Evaluator ready: {info['evaluator_ready']}")
    
    print("\n8. Example completed successfully!")
    print("\nNext steps:")
    print("- Try the CLI: python main.py qa --question 'Your legal question'")
    print("- Load your own documents: python main.py load --data-path your_docs.json")
    print("- Run evaluation: python main.py evaluate --test-data test.json")
    
    # Cleanup
    Path(sample_file).unlink()  # Remove sample file


if __name__ == "__main__":
    main()
