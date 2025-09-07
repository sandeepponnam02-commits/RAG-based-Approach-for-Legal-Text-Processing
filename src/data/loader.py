"""
Data loading utilities for legal documents.
Supports multiple formats and data sources.
"""

import json
import logging
from typing import List, Dict, Optional, Iterator, Union, Any
from pathlib import Path
import zipfile
import gzip
from dataclasses import dataclass
import xml.etree.ElementTree as ET

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


@dataclass
class DatasetInfo:
    """Information about a loaded dataset."""
    name: str
    size: int
    format: str
    source: str
    description: Optional[str] = None
    metadata: Dict[str, Any] = None


class LegalDataLoader:
    """
    Loader for legal documents from various sources and formats.
    """
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize data loader.
        
        Args:
            cache_dir: Directory for caching downloaded datasets
        """
        self.cache_dir = Path(cache_dir) if cache_dir else Path.cwd() / "data_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Supported file formats
        self.supported_formats = {
            '.json', '.jsonl', '.txt', '.csv', '.xml', '.tsv',
            '.gz', '.zip', '.pdf', '.docx', '.html'
        }
    
    def load_json_documents(
        self,
        file_path: str,
        content_field: str = 'text',
        id_field: str = 'id',
        title_field: str = 'title'
    ) -> List[Dict[str, str]]:
        """
        Load documents from JSON or JSONL file.
        
        Args:
            file_path: Path to JSON/JSONL file
            content_field: Field name containing document content
            id_field: Field name containing document ID
            title_field: Field name containing document title
            
        Returns:
            List of document dictionaries
        """
        documents = []
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self.logger.info(f"Loading documents from {file_path}")
        
        try:
            if file_path.suffix == '.jsonl':
                # Load JSONL (one JSON object per line)
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        try:
                            doc = json.loads(line.strip())
                            processed_doc = self._extract_document_fields(
                                doc, content_field, id_field, title_field, line_num
                            )
                            if processed_doc:
                                documents.append(processed_doc)
                        except json.JSONDecodeError as e:
                            self.logger.warning(f"Invalid JSON at line {line_num}: {e}")
                            continue
            else:
                # Load regular JSON
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    for i, doc in enumerate(data):
                        processed_doc = self._extract_document_fields(
                            doc, content_field, id_field, title_field, i
                        )
                        if processed_doc:
                            documents.append(processed_doc)
                elif isinstance(data, dict):
                    if content_field in data:
                        # Single document
                        processed_doc = self._extract_document_fields(
                            data, content_field, id_field, title_field, 0
                        )
                        if processed_doc:
                            documents.append(processed_doc)
                    else:
                        # Assume documents are nested
                        for key, doc in data.items():
                            if isinstance(doc, dict) and content_field in doc:
                                processed_doc = self._extract_document_fields(
                                    doc, content_field, id_field, title_field, key
                                )
                                if processed_doc:
                                    documents.append(processed_doc)
        
        except Exception as e:
            self.logger.error(f"Error loading JSON documents: {e}")
            raise
        
        self.logger.info(f"Successfully loaded {len(documents)} documents")
        return documents
    
    def load_text_documents(
        self,
        directory_path: str,
        file_pattern: str = "*.txt",
        encoding: str = "utf-8"
    ) -> List[Dict[str, str]]:
        """
        Load documents from text files in a directory.
        
        Args:
            directory_path: Path to directory containing text files
            file_pattern: Glob pattern for matching files
            encoding: Text encoding to use
            
        Returns:
            List of document dictionaries
        """
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        self.logger.info(f"Loading text documents from {directory}")
        
        text_files = list(directory.glob(file_pattern))
        
        for file_path in text_files:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    content = f.read().strip()
                
                if content:
                    doc = {
                        'doc_id': file_path.stem,
                        'title': file_path.stem.replace('_', ' ').title(),
                        'content': content,
                        'source_file': str(file_path)
                    }
                    documents.append(doc)
            
            except Exception as e:
                self.logger.warning(f"Error reading {file_path}: {e}")
                continue
        
        self.logger.info(f"Successfully loaded {len(documents)} text documents")
        return documents
    
    def load_csv_documents(
        self,
        file_path: str,
        content_column: str = 'text',
        id_column: str = 'id',
        title_column: str = 'title'
    ) -> List[Dict[str, str]]:
        """
        Load documents from CSV file.
        
        Args:
            file_path: Path to CSV file
            content_column: Column name containing document content
            id_column: Column name containing document ID
            title_column: Column name containing document title
            
        Returns:
            List of document dictionaries
        """
        if not PANDAS_AVAILABLE:
            raise ImportError("pandas is required for CSV loading. Install with: pip install pandas")
        
        documents = []
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self.logger.info(f"Loading documents from CSV: {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            
            if content_column not in df.columns:
                raise ValueError(f"Content column '{content_column}' not found in CSV")
            
            for idx, row in df.iterrows():
                doc = {
                    'content': str(row[content_column]) if pd.notna(row[content_column]) else '',
                    'doc_id': str(row[id_column]) if id_column in df.columns and pd.notna(row[id_column]) else f"doc_{idx}",
                    'title': str(row[title_column]) if title_column in df.columns and pd.notna(row[title_column]) else f"Document {idx+1}"
                }
                
                # Add other columns as metadata
                for col in df.columns:
                    if col not in [content_column, id_column, title_column]:
                        if pd.notna(row[col]):
                            doc[col] = str(row[col])
                
                if doc['content'].strip():  # Only add non-empty documents
                    documents.append(doc)
        
        except Exception as e:
            self.logger.error(f"Error loading CSV documents: {e}")
            raise
        
        self.logger.info(f"Successfully loaded {len(documents)} documents from CSV")
        return documents
    
    def load_xml_documents(
        self,
        file_path: str,
        document_tag: str = 'document',
        content_tag: str = 'text',
        id_attribute: str = 'id',
        title_tag: str = 'title'
    ) -> List[Dict[str, str]]:
        """
        Load documents from XML file.
        
        Args:
            file_path: Path to XML file
            document_tag: XML tag containing each document
            content_tag: XML tag containing document content
            id_attribute: XML attribute containing document ID
            title_tag: XML tag containing document title
            
        Returns:
            List of document dictionaries
        """
        documents = []
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self.logger.info(f"Loading documents from XML: {file_path}")
        
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            # Find all document elements
            document_elements = root.findall(f".//{document_tag}")
            
            for elem in document_elements:
                doc = {}
                
                # Extract ID from attribute
                doc_id = elem.get(id_attribute)
                if doc_id:
                    doc['doc_id'] = doc_id
                else:
                    doc['doc_id'] = f"doc_{len(documents)}"
                
                # Extract content
                content_elem = elem.find(content_tag)
                if content_elem is not None and content_elem.text:
                    doc['content'] = content_elem.text.strip()
                else:
                    continue  # Skip documents without content
                
                # Extract title
                title_elem = elem.find(title_tag)
                if title_elem is not None and title_elem.text:
                    doc['title'] = title_elem.text.strip()
                else:
                    doc['title'] = f"Document {doc['doc_id']}"
                
                # Extract other elements as metadata
                for child in elem:
                    if child.tag not in [content_tag, title_tag] and child.text:
                        doc[child.tag] = child.text.strip()
                
                documents.append(doc)
        
        except Exception as e:
            self.logger.error(f"Error loading XML documents: {e}")
            raise
        
        self.logger.info(f"Successfully loaded {len(documents)} documents from XML")
        return documents
    
    def load_compressed_documents(
        self,
        file_path: str,
        compression_type: str = "auto"
    ) -> List[Dict[str, str]]:
        """
        Load documents from compressed files.
        
        Args:
            file_path: Path to compressed file
            compression_type: Type of compression ('zip', 'gzip', or 'auto')
            
        Returns:
            List of document dictionaries
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Auto-detect compression type
        if compression_type == "auto":
            if file_path.suffix == '.zip':
                compression_type = 'zip'
            elif file_path.suffix == '.gz':
                compression_type = 'gzip'
            else:
                raise ValueError(f"Cannot auto-detect compression type for {file_path}")
        
        self.logger.info(f"Loading documents from {compression_type} file: {file_path}")
        
        documents = []
        
        try:
            if compression_type == 'zip':
                with zipfile.ZipFile(file_path, 'r') as zip_file:
                    for file_info in zip_file.filelist():
                        if not file_info.is_dir():
                            with zip_file.open(file_info) as f:
                                content = f.read().decode('utf-8', errors='ignore')
                                if content.strip():
                                    doc = {
                                        'doc_id': Path(file_info.filename).stem,
                                        'title': Path(file_info.filename).stem.replace('_', ' ').title(),
                                        'content': content.strip(),
                                        'source_file': file_info.filename
                                    }
                                    documents.append(doc)
            
            elif compression_type == 'gzip':
                with gzip.open(file_path, 'rt', encoding='utf-8') as f:
                    content = f.read()
                    if content.strip():
                        doc = {
                            'doc_id': file_path.stem,
                            'title': file_path.stem.replace('_', ' ').title(),
                            'content': content.strip(),
                            'source_file': str(file_path)
                        }
                        documents.append(doc)
        
        except Exception as e:
            self.logger.error(f"Error loading compressed documents: {e}")
            raise
        
        self.logger.info(f"Successfully loaded {len(documents)} documents from compressed file")
        return documents
    
    def load_from_url(
        self,
        url: str,
        format: str = "auto",
        cache: bool = True,
        **kwargs
    ) -> List[Dict[str, str]]:
        """
        Load documents from a URL.
        
        Args:
            url: URL to download from
            format: File format ('json', 'csv', 'xml', 'txt', or 'auto')
            cache: Whether to cache downloaded files
            **kwargs: Additional arguments for format-specific loaders
            
        Returns:
            List of document dictionaries
        """
        if not REQUESTS_AVAILABLE:
            raise ImportError("requests is required for URL loading. Install with: pip install requests")
        
        self.logger.info(f"Loading documents from URL: {url}")
        
        # Generate cache filename
        import hashlib
        url_hash = hashlib.md5(url.encode()).hexdigest()
        
        # Auto-detect format from URL
        if format == "auto":
            url_path = Path(url.split('?')[0])  # Remove query parameters
            suffix = url_path.suffix.lower()
            
            if suffix in ['.json', '.jsonl']:
                format = 'json'
            elif suffix == '.csv':
                format = 'csv'
            elif suffix == '.xml':
                format = 'xml'
            elif suffix == '.txt':
                format = 'txt'
            else:
                format = 'txt'  # Default fallback
        
        cache_file = self.cache_dir / f"url_{url_hash}.{format}"
        
        # Check cache first
        if cache and cache_file.exists():
            self.logger.info(f"Loading from cache: {cache_file}")
            if format == 'json':
                return self.load_json_documents(cache_file, **kwargs)
            elif format == 'csv':
                return self.load_csv_documents(cache_file, **kwargs)
            elif format == 'xml':
                return self.load_xml_documents(cache_file, **kwargs)
            elif format == 'txt':
                # For single text file from URL
                with open(cache_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                return [{
                    'doc_id': 'url_document',
                    'title': 'Document from URL',
                    'content': content,
                    'source_url': url
                }]
        
        # Download from URL
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Save to cache if enabled
            if cache:
                with open(cache_file, 'wb') as f:
                    f.write(response.content)
                
                # Load from cached file
                if format == 'json':
                    return self.load_json_documents(cache_file, **kwargs)
                elif format == 'csv':
                    return self.load_csv_documents(cache_file, **kwargs)
                elif format == 'xml':
                    return self.load_xml_documents(cache_file, **kwargs)
            else:
                # Process content directly
                content = response.text
                if format == 'json':
                    data = json.loads(content)
                    # Process JSON data similar to load_json_documents
                    if isinstance(data, list):
                        return [self._extract_document_fields(doc, 'text', 'id', 'title', i) 
                               for i, doc in enumerate(data)]
                    else:
                        return [self._extract_document_fields(data, 'text', 'id', 'title', 0)]
                else:
                    # Return as single document
                    return [{
                        'doc_id': 'url_document',
                        'title': 'Document from URL',
                        'content': content,
                        'source_url': url
                    }]
        
        except Exception as e:
            self.logger.error(f"Error loading from URL: {e}")
            raise
    
    def _extract_document_fields(
        self,
        doc: Dict[str, Any],
        content_field: str,
        id_field: str,
        title_field: str,
        default_id: Union[str, int]
    ) -> Optional[Dict[str, str]]:
        """Extract document fields from a dictionary."""
        
        # Extract content
        content = doc.get(content_field, '')
        if not content or not str(content).strip():
            return None
        
        # Extract ID
        doc_id = doc.get(id_field, f"doc_{default_id}")
        
        # Extract title
        title = doc.get(title_field, f"Document {doc_id}")
        
        processed_doc = {
            'doc_id': str(doc_id),
            'title': str(title),
            'content': str(content).strip()
        }
        
        # Add other fields as metadata
        for key, value in doc.items():
            if key not in [content_field, id_field, title_field]:
                processed_doc[key] = str(value) if value is not None else ''
        
        return processed_doc
    
    def get_dataset_info(self, documents: List[Dict[str, str]]) -> DatasetInfo:
        """Get information about a loaded dataset."""
        
        if not documents:
            return DatasetInfo(
                name="Empty Dataset",
                size=0,
                format="unknown",
                source="unknown"
            )
        
        # Calculate statistics
        total_chars = sum(len(doc.get('content', '')) for doc in documents)
        avg_length = total_chars / len(documents) if documents else 0
        
        # Identify common fields
        all_fields = set()
        for doc in documents:
            all_fields.update(doc.keys())
        
        metadata = {
            'num_documents': len(documents),
            'total_characters': total_chars,
            'average_length': avg_length,
            'common_fields': list(all_fields),
            'sample_titles': [doc.get('title', 'Untitled')[:50] for doc in documents[:5]]
        }
        
        return DatasetInfo(
            name="Loaded Dataset",
            size=len(documents),
            format="mixed",
            source="file_system",
            description=f"Dataset with {len(documents)} documents, avg length {avg_length:.1f} chars",
            metadata=metadata
        )


def demo_data_loader():
    """Demonstrate data loading capabilities."""
    
    print("=== Legal Data Loader Demo ===\n")
    
    # Create sample data
    sample_data = [
        {
            "id": "case_001",
            "title": "Contract Dispute Resolution",
            "text": "This case involves a breach of contract between two parties...",
            "court": "District Court",
            "year": "2023"
        },
        {
            "id": "case_002", 
            "title": "Employment Law Violation",
            "text": "The plaintiff alleges wrongful termination based on...",
            "court": "Appeals Court",
            "year": "2023"
        }
    ]
    
    # Save sample data
    sample_file = Path("sample_legal_docs.json")
    with open(sample_file, 'w') as f:
        json.dump(sample_data, f, indent=2)
    
    # Initialize loader
    loader = LegalDataLoader()
    
    print("Loading sample documents...")
    documents = loader.load_json_documents(
        str(sample_file),
        content_field='text',
        id_field='id',
        title_field='title'
    )
    
    print(f"Loaded {len(documents)} documents")
    print()
    
    for i, doc in enumerate(documents, 1):
        print(f"Document {i}:")
        print(f"  ID: {doc['doc_id']}")
        print(f"  Title: {doc['title']}")
        print(f"  Content: {doc['content'][:100]}...")
        print(f"  Court: {doc.get('court', 'N/A')}")
        print(f"  Year: {doc.get('year', 'N/A')}")
        print()
    
    # Get dataset info
    info = loader.get_dataset_info(documents)
    print("Dataset Information:")
    print(f"  Name: {info.name}")
    print(f"  Size: {info.size} documents")
    print(f"  Format: {info.format}")
    print(f"  Average Length: {info.metadata['average_length']:.1f} characters")
    print(f"  Common Fields: {', '.join(info.metadata['common_fields'])}")
    
    # Clean up
    sample_file.unlink()
    
    print("\nLoader Features:")
    print("- JSON/JSONL support")
    print("- CSV support (with pandas)")
    print("- XML support")
    print("- Text file batch loading")
    print("- Compressed file support")
    print("- URL downloading with caching")
    print("- Automatic format detection")
    print("- Flexible field mapping")


if __name__ == "__main__":
    demo_data_loader()
