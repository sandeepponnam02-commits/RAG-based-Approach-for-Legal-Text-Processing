"""
Data processing and loading utilities for legal documents.

This module provides comprehensive tools for loading, processing, and preparing
legal documents for retrieval and analysis pipelines.
"""

from .processor import LegalDocumentProcessor, LegalDocument
from .loader import LegalDataLoader, DatasetInfo

__all__ = [
    'LegalDocumentProcessor',
    'LegalDocument', 
    'LegalDataLoader',
    'DatasetInfo'
]

# Module version
__version__ = '1.0.0'

def get_default_processor():
    """Get a default legal document processor with standard settings."""
    return LegalDocumentProcessor(
        preserve_citations=True,
        normalize_whitespace=True,
        extract_entities=True
    )

def get_default_loader():
    """Get a default legal data loader with standard cache settings."""
    return LegalDataLoader(cache_dir="./data_cache")

def quick_load_and_process(
    file_path,
    format="auto",
    content_field="text",
    **kwargs
):
    """
    Quick utility to load and process documents in one step.
    
    Args:
        file_path: Path to data file
        format: File format (auto-detected if not specified)
        content_field: Field containing document content
        **kwargs: Additional arguments for loader/processor
        
    Returns:
        List of processed LegalDocument objects
    """
    # Initialize components
    loader = get_default_loader()
    processor = get_default_processor()
    
    # Determine loading method based on format
    if format == "auto":
        import pathlib
        suffix = pathlib.Path(file_path).suffix.lower()
        if suffix == ".json" or suffix == ".jsonl":
            format = "json"
        elif suffix == ".csv":
            format = "csv"
        elif suffix == ".xml":
            format = "xml"
        elif suffix == ".txt":
            format = "txt"
    
    # Load documents
    if format == "json":
        raw_docs = loader.load_json_documents(file_path, content_field=content_field, **kwargs)
    elif format == "csv":
        raw_docs = loader.load_csv_documents(file_path, content_column=content_field, **kwargs)
    elif format == "xml":
        raw_docs = loader.load_xml_documents(file_path, content_tag=content_field, **kwargs)
    elif format == "txt":
        raw_docs = loader.load_text_documents(file_path, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    # Process documents
    processed_docs = []
    for doc_data in raw_docs:
        processed_doc = processor.process_document(
            content=doc_data['content'],
            doc_id=doc_data.get('doc_id'),
            title=doc_data.get('title'),
            document_type=doc_data.get('document_type', 'legal_document')
        )
        processed_docs.append(processed_doc)
    
    return processed_docs
