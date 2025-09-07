"""
Data processing utilities for legal documents.
Handles preprocessing, cleaning, and format conversion.
"""

import re
import json
import logging
from typing import List, Dict, Tuple, Optional, Any, Union
from pathlib import Path
import pandas as pd
from dataclasses import dataclass


@dataclass
class LegalDocument:
    """Structured representation of a legal document."""
    doc_id: str
    title: str
    content: str
    document_type: str
    jurisdiction: Optional[str] = None
    date: Optional[str] = None
    citations: List[str] = None
    parties: List[str] = None
    topics: List[str] = None
    metadata: Dict[str, Any] = None


class LegalDocumentProcessor:
    """
    Processor for legal documents with domain-specific cleaning and structuring.
    """
    
    def __init__(
        self,
        preserve_citations: bool = True,
        normalize_whitespace: bool = True,
        extract_entities: bool = True
    ):
        """
        Initialize document processor.
        
        Args:
            preserve_citations: Whether to preserve legal citations
            normalize_whitespace: Whether to normalize whitespace
            extract_entities: Whether to extract legal entities
        """
        self.preserve_citations = preserve_citations
        self.normalize_whitespace = normalize_whitespace
        self.extract_entities = extract_entities
        
        # Legal citation patterns
        self.citation_patterns = {
            'case_citation': r'\b\d+\s+[A-Za-z]\.?\s*\d*d?\s+\d+\b',
            'us_reports': r'\b\d+\s+U\.?S\.?\s+\d+\b',
            'federal_reporter': r'\b\d+\s+F\.?\s*\d*d?\s+\d+\b',
            'supreme_court': r'\b\d+\s+S\.?\s*Ct\.?\s+\d+\b',
            'section_ref': r'§\s*\d+(?:\.\d+)*',
            'title_ref': r'\b\d+\s+U\.?S\.?C\.?\s+§?\s*\d+'
        }
        
        # Legal entity patterns
        self.entity_patterns = {
            'parties': r'\b(?:plaintiff|defendant|petitioner|respondent|appellant|appellee)\b',
            'courts': r'\b(?:supreme court|district court|circuit court|appellate court|trial court|court of appeals)\b',
            'judges': r'\b(?:justice|judge|chief justice)\s+[A-Z][a-z]+\b',
            'legal_terms': r'\b(?:contract|agreement|liability|damages|breach|negligence|tort|statute|regulation)\b'
        }
        
        # Document structure patterns
        self.structure_patterns = {
            'section_header': r'^\s*(?:SECTION|SEC\.|§)\s*\d+',
            'subsection_header': r'^\s*\([a-z]\)|^\s*\(\d+\)',
            'paragraph_number': r'^\s*\d+\.',
            'whereas_clause': r'^\s*WHEREAS,',
            'therefore_clause': r'^\s*(?:THEREFORE|NOW, THEREFORE)',
        }
        
        self.logger = logging.getLogger(__name__)
    
    def process_document(
        self,
        content: str,
        doc_id: str = None,
        title: str = None,
        document_type: str = "legal_document"
    ) -> LegalDocument:
        """
        Process a single legal document.
        
        Args:
            content: Raw document content
            doc_id: Document identifier
            title: Document title
            document_type: Type of document
            
        Returns:
            Processed legal document
        """
        # Generate ID if not provided
        if doc_id is None:
            doc_id = f"doc_{hash(content) % 1000000}"
        
        # Extract title if not provided
        if title is None:
            title = self._extract_title(content)
        
        # Clean and preprocess content
        processed_content = self._clean_content(content)
        
        # Extract entities if enabled
        citations = []
        parties = []
        topics = []
        
        if self.extract_entities:
            citations = self._extract_citations(processed_content)
            parties = self._extract_parties(processed_content)
            topics = self._extract_topics(processed_content)
        
        # Extract metadata
        metadata = self._extract_metadata(processed_content)
        
        return LegalDocument(
            doc_id=doc_id,
            title=title,
            content=processed_content,
            document_type=document_type,
            citations=citations,
            parties=parties,
            topics=topics,
            metadata=metadata
        )
    
    def process_batch(
        self,
        documents: List[Dict[str, str]],
        batch_size: int = 100
    ) -> List[LegalDocument]:
        """
        Process multiple documents in batches.
        
        Args:
            documents: List of document dictionaries with 'content' and optional metadata
            batch_size: Number of documents to process at once
            
        Returns:
            List of processed legal documents
        """
        processed_docs = []
        
        self.logger.info(f"Processing {len(documents)} documents in batches of {batch_size}")
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            self.logger.info(f"Processing batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
            
            for doc_data in batch:
                try:
                    processed_doc = self.process_document(
                        content=doc_data['content'],
                        doc_id=doc_data.get('doc_id'),
                        title=doc_data.get('title'),
                        document_type=doc_data.get('document_type', 'legal_document')
                    )
                    processed_docs.append(processed_doc)
                except Exception as e:
                    self.logger.error(f"Error processing document: {e}")
                    continue
        
        self.logger.info(f"Successfully processed {len(processed_docs)} documents")
        return processed_docs
    
    def _clean_content(self, content: str) -> str:
        """Clean and preprocess document content."""
        # Remove HTML tags if present
        content = re.sub(r'<[^>]+>', '', content)
        
        # Remove excessive whitespace
        if self.normalize_whitespace:
            content = re.sub(r'\s+', ' ', content)
            content = re.sub(r'\n\s*\n', '\n\n', content)
        
        # Remove special characters but preserve legal formatting
        content = re.sub(r'[^\w\s\.\,\;\:\(\)\[\]\-\§\$\%\'\"]', ' ', content)
        
        # Preserve important legal structure
        content = self._preserve_legal_structure(content)
        
        return content.strip()
    
    def _preserve_legal_structure(self, content: str) -> str:
        """Preserve important legal document structure."""
        # Preserve section numbering
        content = re.sub(r'\b(SECTION|SEC\.)\s+(\d+)', r'\1 \2', content, flags=re.IGNORECASE)
        
        # Preserve subsection formatting
        content = re.sub(r'\(([a-z])\)', r'(\1)', content)
        content = re.sub(r'\((\d+)\)', r'(\1)', content)
        
        # Preserve legal clauses
        content = re.sub(r'\bWHEREAS,', 'WHEREAS,', content, flags=re.IGNORECASE)
        content = re.sub(r'\bTHEREFORE,', 'THEREFORE,', content, flags=re.IGNORECASE)
        
        return content
    
    def _extract_title(self, content: str) -> str:
        """Extract title from document content."""
        lines = content.strip().split('\n')
        
        # Try to find title in first few lines
        for line in lines[:5]:
            line = line.strip()
            if len(line) > 10 and len(line) < 200:
                # Check if it looks like a title (capitalized, no period at end)
                if line.isupper() or (line[0].isupper() and not line.endswith('.')):
                    return line
        
        # Fallback to first substantial line
        for line in lines[:10]:
            line = line.strip()
            if len(line) > 20:
                return line[:100] + "..." if len(line) > 100 else line
        
        return "Untitled Document"
    
    def _extract_citations(self, content: str) -> List[str]:
        """Extract legal citations from content."""
        citations = []
        
        for citation_type, pattern in self.citation_patterns.items():
            matches = re.findall(pattern, content, re.IGNORECASE)
            citations.extend(matches)
        
        # Remove duplicates and clean up
        citations = list(set(citation.strip() for citation in citations))
        return citations[:20]  # Limit to 20 citations
    
    def _extract_parties(self, content: str) -> List[str]:
        """Extract parties (plaintiff, defendant, etc.) from content."""
        parties = []
        
        # Look for party names in common legal patterns
        party_patterns = [
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+v\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'Plaintiff\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'Defendant\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'Petitioner\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'Respondent\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
        ]
        
        for pattern in party_patterns:
            matches = re.findall(pattern, content)
            if isinstance(matches[0], tuple) if matches else False:
                # For patterns with multiple groups (like "X v. Y")
                for match in matches:
                    parties.extend(match)
            else:
                parties.extend(matches)
        
        # Clean and deduplicate
        parties = list(set(party.strip() for party in parties if len(party.strip()) > 2))
        return parties[:10]  # Limit to 10 parties
    
    def _extract_topics(self, content: str) -> List[str]:
        """Extract legal topics from content."""
        # Common legal topics/areas
        legal_topics = {
            'contract': ['contract', 'agreement', 'breach', 'consideration', 'offer', 'acceptance'],
            'tort': ['negligence', 'tort', 'liability', 'damages', 'duty of care'],
            'criminal': ['criminal', 'felony', 'misdemeanor', 'prosecution', 'defendant'],
            'constitutional': ['constitutional', 'amendment', 'due process', 'equal protection'],
            'corporate': ['corporation', 'shareholder', 'board of directors', 'fiduciary'],
            'employment': ['employment', 'workplace', 'discrimination', 'termination'],
            'property': ['property', 'real estate', 'ownership', 'title', 'deed'],
            'family': ['divorce', 'custody', 'alimony', 'marriage', 'adoption'],
            'intellectual_property': ['patent', 'trademark', 'copyright', 'trade secret'],
            'tax': ['tax', 'taxation', 'IRS', 'deduction', 'exemption']
        }
        
        content_lower = content.lower()
        identified_topics = []
        
        for topic, keywords in legal_topics.items():
            if any(keyword in content_lower for keyword in keywords):
                identified_topics.append(topic)
        
        return identified_topics
    
    def _extract_metadata(self, content: str) -> Dict[str, Any]:
        """Extract metadata from document content."""
        metadata = {}
        
        # Extract dates
        date_patterns = [
            r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            r'\b\d{4}\b'
        ]
        
        dates = []
        for pattern in date_patterns:
            dates.extend(re.findall(pattern, content, re.IGNORECASE))
        
        if dates:
            metadata['dates'] = list(set(dates))[:5]
        
        # Extract monetary amounts
        money_pattern = r'\$[\d,]+(?:\.\d{2})?'
        amounts = re.findall(money_pattern, content)
        if amounts:
            metadata['monetary_amounts'] = list(set(amounts))[:10]
        
        # Document structure info
        metadata['word_count'] = len(content.split())
        metadata['sentence_count'] = len(re.split(r'[.!?]+', content))
        metadata['paragraph_count'] = len([p for p in content.split('\n\n') if p.strip()])
        
        return metadata
    
    def convert_to_dataframe(self, documents: List[LegalDocument]) -> pd.DataFrame:
        """Convert processed documents to pandas DataFrame."""
        data = []
        
        for doc in documents:
            row = {
                'doc_id': doc.doc_id,
                'title': doc.title,
                'content': doc.content,
                'document_type': doc.document_type,
                'jurisdiction': doc.jurisdiction,
                'date': doc.date,
                'word_count': len(doc.content.split()),
                'num_citations': len(doc.citations) if doc.citations else 0,
                'num_parties': len(doc.parties) if doc.parties else 0,
                'topics': ', '.join(doc.topics) if doc.topics else '',
                'citations': ', '.join(doc.citations) if doc.citations else '',
                'parties': ', '.join(doc.parties) if doc.parties else ''
            }
            
            # Add metadata fields
            if doc.metadata:
                for key, value in doc.metadata.items():
                    if isinstance(value, (str, int, float)):
                        row[f'meta_{key}'] = value
                    elif isinstance(value, list):
                        row[f'meta_{key}'] = ', '.join(map(str, value))
            
            data.append(row)
        
        return pd.DataFrame(data)
    
    def save_processed_documents(
        self,
        documents: List[LegalDocument],
        output_path: str,
        format: str = 'json'
    ):
        """Save processed documents to file."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == 'json':
            # Convert to JSON-serializable format
            json_data = []
            for doc in documents:
                doc_dict = {
                    'doc_id': doc.doc_id,
                    'title': doc.title,
                    'content': doc.content,
                    'document_type': doc.document_type,
                    'jurisdiction': doc.jurisdiction,
                    'date': doc.date,
                    'citations': doc.citations or [],
                    'parties': doc.parties or [],
                    'topics': doc.topics or [],
                    'metadata': doc.metadata or {}
                }
                json_data.append(doc_dict)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
                
        elif format.lower() == 'csv':
            df = self.convert_to_dataframe(documents)
            df.to_csv(output_file, index=False)
            
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Saved {len(documents)} processed documents to {output_path}")


def demo_document_processor():
    """Demonstrate document processing capabilities."""
    
    print("=== Legal Document Processor Demo ===\n")
    
    # Sample legal document
    sample_document = """
    SMITH v. JONES CONSTRUCTION COMPANY
    
    No. 2023-CV-1234
    
    WHEREAS, the plaintiff Smith entered into a construction contract with defendant Jones Construction Company on January 15, 2023;
    
    WHEREAS, the contract specified completion by June 30, 2023 for the sum of $150,000;
    
    SECTION 1. FINDINGS OF FACT
    
    The court finds that defendant breached the contract by failing to complete construction within the agreed timeframe. The delay resulted in damages of $25,000 to plaintiff.
    
    SECTION 2. CONCLUSIONS OF LAW
    
    Under state law, a material breach occurs when performance substantially defeats the purpose of the contract. See Johnson v. ABC Corp., 123 F.3d 456 (2020).
    
    THEREFORE, judgment is entered in favor of plaintiff in the amount of $25,000 plus court costs.
    """
    
    # Initialize processor
    processor = LegalDocumentProcessor()
    
    # Process document
    print("Processing sample legal document...")
    processed_doc = processor.process_document(
        content=sample_document,
        doc_id="case_2023_001",
        title="Smith v. Jones Construction Company",
        document_type="court_decision"
    )
    
    print(f"Document ID: {processed_doc.doc_id}")
    print(f"Title: {processed_doc.title}")
    print(f"Type: {processed_doc.document_type}")
    print(f"Word Count: {len(processed_doc.content.split())} words")
    print()
    
    print("Extracted Citations:")
    for citation in processed_doc.citations:
        print(f"  - {citation}")
    print()
    
    print("Extracted Parties:")
    for party in processed_doc.parties:
        print(f"  - {party}")
    print()
    
    print("Identified Topics:")
    for topic in processed_doc.topics:
        print(f"  - {topic}")
    print()
    
    print("Metadata:")
    for key, value in processed_doc.metadata.items():
        print(f"  {key}: {value}")
    print()
    
    print("Processed Content (first 200 chars):")
    print(f'"{processed_doc.content[:200]}..."')
    
    print("\nProcessor Features:")
    print("- Legal citation extraction")
    print("- Party identification")  
    print("- Topic classification")
    print("- Structure preservation")
    print("- Metadata extraction")
    print("- Batch processing")
    print("- Multiple output formats")


if __name__ == "__main__":
    demo_document_processor()
