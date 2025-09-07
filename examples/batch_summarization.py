"""
Batch Summarization Example

This example demonstrates how to summarize multiple legal documents
in batch using the Legal Pegasus Summarizer.
"""

import json
import sys
import time
from pathlib import Path
from typing import List, Dict

# Add the parent directory to the path to import modules
sys.path.append(str(Path(__file__).parent.parent))

try:
    from src.summarization import LegalPegasusSummarizer, LegalSummaryPostProcessor
    from src.data import LegalDataLoader, LegalDocumentProcessor
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure you're running from the project root directory")
    sys.exit(1)


def create_sample_contracts():
    """Create sample legal contracts for summarization."""
    
    contracts = [
        {
            "id": "contract_001",
            "title": "Software Development Agreement",
            "content": """
            SOFTWARE DEVELOPMENT AGREEMENT
            
            This Software Development Agreement (the "Agreement") is entered into on January 15, 2024, 
            between TechCorp Inc., a Delaware corporation ("Client"), and DevSolutions LLC, a California 
            limited liability company ("Developer").
            
            WHEREAS, Client desires to engage Developer to develop custom software applications;
            WHEREAS, Developer has the expertise and resources to provide such development services;
            
            NOW, THEREFORE, in consideration of the mutual covenants contained herein, the parties agree:
            
            1. SCOPE OF WORK
            Developer shall develop a web-based customer relationship management (CRM) system according 
            to the specifications attached as Exhibit A. The system shall include user authentication, 
            customer data management, reporting functionality, and integration with third-party payment 
            processors.
            
            2. TIMELINE
            Development shall commence on February 1, 2024, and be completed by June 30, 2024. Key 
            milestones include: (a) database design completion by March 1, (b) user interface mockups 
            by March 15, (c) alpha version by May 1, and (d) final testing by June 15.
            
            3. COMPENSATION
            Client shall pay Developer a total fee of $150,000, payable in installments: $30,000 upon 
            signing, $40,000 upon alpha version delivery, $40,000 upon beta version delivery, and 
            $40,000 upon final acceptance.
            
            4. INTELLECTUAL PROPERTY
            All work product developed under this Agreement shall be owned by Client. Developer retains 
            rights to pre-existing intellectual property and general methodologies.
            
            5. CONFIDENTIALITY
            Both parties agree to maintain confidentiality of proprietary information disclosed during 
            the project. This obligation survives termination of the Agreement.
            
            6. WARRANTIES
            Developer warrants that the software will perform substantially in accordance with 
            specifications for 90 days after delivery. Client's sole remedy for breach of warranty 
            is correction of defects or refund of fees paid.
            
            7. LIMITATION OF LIABILITY
            Developer's liability shall not exceed the total fees paid under this Agreement. Neither 
            party shall be liable for consequential, incidental, or punitive damages.
            
            8. TERMINATION
            Either party may terminate this Agreement with 30 days written notice. Upon termination, 
            Client shall pay for work completed to date.
            
            This Agreement constitutes the entire agreement between the parties and may only be modified 
            in writing signed by both parties. It shall be governed by California law.
            
            IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first written above.
            """,
            "contract_type": "software_development",
            "parties": ["TechCorp Inc.", "DevSolutions LLC"],
            "value": "$150,000",
            "duration": "6 months"
        },
        {
            "id": "contract_002",
            "title": "Commercial Lease Agreement", 
            "content": """
            COMMERCIAL LEASE AGREEMENT
            
            This Commercial Lease Agreement is entered into on February 1, 2024, between Metro Properties 
            LLC, a New York limited liability company ("Landlord"), and Gourmet Bistro Inc., a New York 
            corporation ("Tenant").
            
            1. PREMISES
            Landlord leases to Tenant approximately 2,500 square feet of retail space located at 
            123 Main Street, New York, NY 10001, Suite 100 (the "Premises"). The Premises shall be 
            used solely for restaurant operations.
            
            2. TERM
            The lease term is five (5) years, commencing March 1, 2024, and ending February 28, 2029, 
            unless sooner terminated according to the terms hereof.
            
            3. RENT
            Base rent is $8,000 per month, payable in advance on the first day of each month. Rent 
            increases 3% annually beginning March 1, 2025. Tenant shall also pay additional rent for 
            property taxes, insurance, and common area maintenance (estimated $1,200 monthly).
            
            4. SECURITY DEPOSIT
            Tenant has deposited $16,000 as security for performance of Tenant's obligations. The 
            deposit shall be returned within 30 days after lease termination, less any deductions 
            for damages or unpaid rent.
            
            5. USE AND OCCUPANCY
            Premises shall be used exclusively for restaurant operations and for no other purpose. 
            Tenant shall not use the Premises for any illegal activities or in violation of zoning laws.
            
            6. MAINTENANCE AND REPAIRS
            Tenant shall maintain the interior of the Premises in good condition. Landlord shall 
            maintain structural elements, roof, and exterior walls. Tenant is responsible for all 
            utilities except water and sewer.
            
            7. IMPROVEMENTS
            Tenant may make improvements with Landlord's prior written consent. All improvements 
            become Landlord's property upon lease termination unless Landlord requires removal.
            
            8. INSURANCE
            Tenant shall maintain commercial general liability insurance with minimum coverage of 
            $1,000,000 per occurrence and property insurance covering Tenant's personal property 
            and improvements.
            
            9. DEFAULT
            If Tenant fails to pay rent when due or breaches any other provision, Landlord may 
            terminate the lease with 30 days notice and pursue all available remedies including 
            damages and attorney's fees.
            
            10. ASSIGNMENT AND SUBLETTING
            Tenant may not assign this lease or sublet the Premises without Landlord's prior written 
            consent, which shall not be unreasonably withheld.
            
            This lease shall be binding upon the parties' successors and assigns and governed by 
            New York law.
            """,
            "contract_type": "commercial_lease",
            "parties": ["Metro Properties LLC", "Gourmet Bistro Inc."],
            "value": "$8,000/month",
            "duration": "5 years"
        },
        {
            "id": "contract_003",
            "title": "Employment Agreement",
            "content": """
            EMPLOYMENT AGREEMENT
            
            This Employment Agreement is entered into on March 1, 2024, between Global Consulting 
            Group Inc., a Delaware corporation ("Company"), and Sarah Johnson ("Employee").
            
            1. EMPLOYMENT
            Company hereby employs Employee as Senior Marketing Director, and Employee accepts such 
            employment subject to the terms and conditions set forth herein.
            
            2. DUTIES
            Employee shall perform duties typical of a Senior Marketing Director including developing 
            marketing strategies, managing advertising campaigns, overseeing market research, and 
            supervising marketing staff. Employee shall devote full business time and attention to 
            Company's business.
            
            3. COMPENSATION
            Employee's annual base salary is $120,000, payable in bi-weekly installments. Employee 
            is eligible for annual performance bonuses up to 25% of base salary based on achievement 
            of objectives established by mutual agreement.
            
            4. BENEFITS
            Employee is entitled to participate in Company's benefit plans including health insurance, 
            dental insurance, 401(k) plan with company matching, and paid time off of 20 days annually. 
            Company shall reimburse reasonable business expenses.
            
            5. TERM
            This Agreement begins March 1, 2024, and continues until terminated by either party. 
            Either party may terminate employment at any time with or without cause upon 30 days 
            written notice.
            
            6. CONFIDENTIALITY
            Employee agrees to maintain confidentiality of Company's proprietary information including 
            customer lists, marketing strategies, financial information, and trade secrets. This 
            obligation continues indefinitely after employment termination.
            
            7. NON-COMPETITION
            For one year after employment termination, Employee shall not work for competitors within 
            a 50-mile radius of Company's headquarters or solicit Company's customers or employees.
            
            8. INTELLECTUAL PROPERTY
            All work product, inventions, and creative materials developed during employment shall 
            be Company's exclusive property. Employee assigns all rights in such materials to Company.
            
            9. SEVERANCE
            If Company terminates Employee without cause, Employee shall receive severance pay equal 
            to three months' base salary and continued health insurance for the same period.
            
            10. GOVERNING LAW
            This Agreement shall be governed by Delaware law. Any disputes shall be resolved through 
            binding arbitration under the rules of the American Arbitration Association.
            
            By signing below, the parties acknowledge they have read and understood this Agreement.
            """,
            "contract_type": "employment",
            "parties": ["Global Consulting Group Inc.", "Sarah Johnson"],
            "value": "$120,000/year",
            "duration": "At-will"
        }
    ]
    
    return contracts


def main():
    """Main function demonstrating batch summarization."""
    
    print("=== Legal Document Batch Summarization Example ===\n")
    
    # Create sample contracts
    print("1. Creating sample legal contracts...")
    contracts = create_sample_contracts()
    print(f"   Created {len(contracts)} sample contracts")
    
    # Initialize components
    print("\n2. Initializing summarization components...")
    try:
        summarizer = LegalPegasusSummarizer()
        post_processor = LegalSummaryPostProcessor()
        print("   ✓ Legal Pegasus Summarizer initialized")
        print("   ✓ Summary Post-processor ready")
    except Exception as e:
        print(f"   ✗ Initialization failed: {e}")
        print("   Note: Pegasus model may need to be downloaded first")
        return
    
    # Batch summarization
    print(f"\n3. Summarizing {len(contracts)} contracts...")
    print("=" * 80)
    
    summaries = []
    total_start_time = time.time()
    
    for i, contract in enumerate(contracts, 1):
        print(f"\nContract {i}: {contract['title']}")
        print(f"Type: {contract['contract_type']}")
        print(f"Parties: {', '.join(contract['parties'])}")
        print(f"Value: {contract['value']}")
        print(f"Duration: {contract['duration']}")
        print("-" * 60)
        
        # Original document stats
        original_text = contract['content']
        original_length = len(original_text)
        original_words = len(original_text.split())
        
        print(f"Original: {original_length:,} characters, {original_words:,} words")
        
        try:
            # Time the summarization
            start_time = time.time()
            
            # Generate summary
            summary_result = summarizer.summarize(
                text=original_text,
                max_length=200,
                min_length=50,
                summary_type="abstractive"
            )
            
            # Post-process summary
            if post_processor:
                processed_result = post_processor.process_summary(
                    summary=summary_result['summary'],
                    original_text=original_text,
                    document_type=contract['contract_type']
                )
                final_summary = processed_result['processed_summary']
                quality_score = processed_result.get('quality_score', 'N/A')
            else:
                final_summary = summary_result['summary']
                quality_score = 'N/A'
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            # Summary stats
            summary_length = len(final_summary)
            summary_words = len(final_summary.split())
            compression_ratio = original_length / summary_length if summary_length > 0 else 0
            
            print(f"Summary: {summary_length:,} characters, {summary_words:,} words")
            print(f"Compression ratio: {compression_ratio:.1f}x")
            print(f"Processing time: {processing_time:.2f}s")
            print(f"Quality score: {quality_score}")
            print()
            print(f"Summary text:")
            print(f'"{final_summary}"')
            
            # Store results
            summary_data = {
                'contract_id': contract['id'],
                'title': contract['title'],
                'contract_type': contract['contract_type'],
                'original_length': original_length,
                'original_words': original_words,
                'summary_length': summary_length,
                'summary_words': summary_words,
                'compression_ratio': compression_ratio,
                'processing_time': processing_time,
                'quality_score': quality_score,
                'summary': final_summary
            }
            summaries.append(summary_data)
        
        except Exception as e:
            print(f"Error summarizing contract: {e}")
            continue
    
    # Overall statistics
    total_time = time.time() - total_start_time
    
    print(f"\n4. Batch Summarization Results")
    print("=" * 80)
    
    if summaries:
        avg_compression = sum(s['compression_ratio'] for s in summaries) / len(summaries)
        avg_time = sum(s['processing_time'] for s in summaries) / len(summaries)
        total_original_words = sum(s['original_words'] for s in summaries)
        total_summary_words = sum(s['summary_words'] for s in summaries)
        
        print(f"Contracts processed: {len(summaries)}")
        print(f"Total processing time: {total_time:.2f}s")
        print(f"Average time per contract: {avg_time:.2f}s")
        print(f"Average compression ratio: {avg_compression:.1f}x")
        print(f"Total original words: {total_original_words:,}")
        print(f"Total summary words: {total_summary_words:,}")
        print(f"Overall compression: {total_original_words/total_summary_words:.1f}x")
        
        # Save results
        results_file = Path("examples/batch_summarization_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'summary_results': summaries,
                'statistics': {
                    'total_contracts': len(summaries),
                    'total_time': total_time,
                    'average_time': avg_time,
                    'average_compression': avg_compression,
                    'total_original_words': total_original_words,
                    'total_summary_words': total_summary_words,
                    'overall_compression': total_original_words/total_summary_words
                }
            }, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
    
    print(f"\n5. Summary Quality Analysis")
    print("=" * 80)
    
    if summaries:
        for summary in summaries:
            print(f"\n{summary['title']}:")
            print(f"  Compression: {summary['compression_ratio']:.1f}x")
            print(f"  Quality Score: {summary['quality_score']}")
            print(f"  Processing Time: {summary['processing_time']:.2f}s")
            
            # Basic quality indicators
            summary_text = summary['summary']
            has_key_terms = any(term in summary_text.lower() for term in 
                              ['agreement', 'contract', 'party', 'term', 'payment'])
            has_specific_details = any(char.isdigit() for char in summary_text)
            
            print(f"  Contains key legal terms: {'✓' if has_key_terms else '✗'}")
            print(f"  Contains specific details: {'✓' if has_specific_details else '✗'}")
    
    print(f"\n6. Example completed successfully!")
    print("\nNext steps:")
    print("- Try summarizing your own legal documents")
    print("- Experiment with different summary lengths")
    print("- Compare different summarization models")
    print("- Integrate with the full RAG pipeline")


if __name__ == "__main__":
    main()
