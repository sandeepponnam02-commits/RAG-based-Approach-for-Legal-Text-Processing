"""
Basic tests for the Legal RAG Pipeline components.

This module contains unit tests for the main components of the
Legal Domain RAG and Summarization Pipeline.
"""

import unittest
import sys
from pathlib import Path
import tempfile
import json

# Add the parent directory to the path to import modules
sys.path.append(str(Path(__file__).parent.parent))

try:
    from src.data import LegalDocumentProcessor, LegalDataLoader, LegalDocument
    from src.retrieval import BM25LegalRetriever, FAISSLegalRetriever
    # Note: Other imports may fail if external dependencies aren't installed
except ImportError as e:
    print(f"Warning: Some imports failed: {e}")
    print("Some tests may be skipped if dependencies are not available")


class TestLegalDocumentProcessor(unittest.TestCase):
    """Test cases for LegalDocumentProcessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = LegalDocumentProcessor(
            preserve_citations=True,
            normalize_whitespace=True,
            extract_entities=True
        )
        
        self.sample_legal_text = """
        SMITH v. JONES CONSTRUCTION COMPANY
        
        No. 2023-CV-1234
        
        WHEREAS, the plaintiff Smith entered into a construction contract 
        with defendant Jones Construction Company on January 15, 2023;
        
        SECTION 1. FINDINGS OF FACT
        
        The court finds that defendant breached the contract by failing to 
        complete construction within the agreed timeframe. See Johnson v. ABC Corp., 
        123 F.3d 456 (2020).
        """
    
    def test_document_processing(self):
        """Test basic document processing."""
        processed_doc = self.processor.process_document(
            content=self.sample_legal_text,
            doc_id="test_001",
            title="Test Case",
            document_type="court_decision"
        )
        
        self.assertIsInstance(processed_doc, LegalDocument)
        self.assertEqual(processed_doc.doc_id, "test_001")
        self.assertEqual(processed_doc.title, "Test Case")
        self.assertEqual(processed_doc.document_type, "court_decision")
        self.assertIsNotNone(processed_doc.content)
        self.assertGreater(len(processed_doc.content), 0)
    
    def test_citation_extraction(self):
        """Test legal citation extraction."""
        processed_doc = self.processor.process_document(
            content=self.sample_legal_text,
            doc_id="test_002"
        )
        
        # Should extract the citation "123 F.3d 456"
        self.assertIsNotNone(processed_doc.citations)
        self.assertGreater(len(processed_doc.citations), 0)
    
    def test_party_extraction(self):
        """Test party name extraction."""
        processed_doc = self.processor.process_document(
            content=self.sample_legal_text,
            doc_id="test_003"
        )
        
        # Should extract parties like "Smith" and "Jones Construction Company"
        self.assertIsNotNone(processed_doc.parties)
    
    def test_content_cleaning(self):
        """Test content cleaning functionality."""
        dirty_text = "  This   has    excessive\n\n\nwhitespace   "
        cleaned = self.processor._clean_content(dirty_text)
        
        # Should normalize whitespace
        self.assertNotIn("   ", cleaned)  # No triple spaces
        self.assertNotIn("\n\n\n", cleaned)  # No triple newlines
    
    def test_batch_processing(self):
        """Test batch document processing."""
        documents = [
            {"content": "Contract law document 1", "doc_id": "doc1"},
            {"content": "Contract law document 2", "doc_id": "doc2"},
            {"content": "Contract law document 3", "doc_id": "doc3"}
        ]
        
        processed_docs = self.processor.process_batch(documents, batch_size=2)
        
        self.assertEqual(len(processed_docs), 3)
        self.assertIsInstance(processed_docs[0], LegalDocument)


class TestLegalDataLoader(unittest.TestCase):
    """Test cases for LegalDataLoader."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.loader = LegalDataLoader()
        self.temp_dir = tempfile.mkdtemp()
    
    def test_json_loading(self):
        """Test JSON document loading."""
        # Create temporary JSON file
        sample_data = [
            {
                "id": "doc1",
                "title": "Test Document 1",
                "text": "This is test document content 1",
                "type": "contract"
            },
            {
                "id": "doc2", 
                "title": "Test Document 2",
                "text": "This is test document content 2",
                "type": "case_law"
            }
        ]
        
        json_file = Path(self.temp_dir) / "test_docs.json"
        with open(json_file, 'w') as f:
            json.dump(sample_data, f)
        
        # Test loading
        documents = self.loader.load_json_documents(
            str(json_file),
            content_field="text",
            id_field="id",
            title_field="title"
        )
        
        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0]['doc_id'], "doc1")
        self.assertEqual(documents[0]['content'], "This is test document content 1")
    
    def test_text_loading(self):
        """Test text file loading."""
        # Create temporary text files
        text_dir = Path(self.temp_dir) / "texts"
        text_dir.mkdir()
        
        (text_dir / "doc1.txt").write_text("Content of document 1")
        (text_dir / "doc2.txt").write_text("Content of document 2")
        
        # Test loading
        documents = self.loader.load_text_documents(str(text_dir))
        
        self.assertEqual(len(documents), 2)
        self.assertIn("doc1", [doc['doc_id'] for doc in documents])
        self.assertIn("doc2", [doc['doc_id'] for doc in documents])
    
    def test_dataset_info(self):
        """Test dataset information generation."""
        sample_docs = [
            {"doc_id": "1", "title": "Doc 1", "content": "Short content"},
            {"doc_id": "2", "title": "Doc 2", "content": "Longer content with more words"}
        ]
        
        info = self.loader.get_dataset_info(sample_docs)
        
        self.assertEqual(info.size, 2)
        self.assertIsNotNone(info.metadata)
        self.assertEqual(info.metadata['num_documents'], 2)


class TestBM25Retriever(unittest.TestCase):
    """Test cases for BM25LegalRetriever."""
    
    def setUp(self):
        """Set up test fixtures."""
        try:
            self.retriever = BM25LegalRetriever()
            self.sample_texts = [
                "Contract law governs agreements between parties",
                "Tort law deals with civil wrongs and damages", 
                "Criminal law defines offenses against the state",
                "Property law covers ownership and transfer rights"
            ]
            self.doc_ids = ["doc1", "doc2", "doc3", "doc4"]
            self.retriever.build_index(self.sample_texts, self.doc_ids)
        except ImportError:
            self.skipTest("BM25 dependencies not available")
    
    def test_index_building(self):
        """Test BM25 index construction."""
        self.assertTrue(self.retriever.is_built)
        self.assertEqual(len(self.retriever.doc_ids), 4)
    
    def test_retrieval(self):
        """Test document retrieval."""
        results = self.retriever.retrieve("contract agreement", top_k=2)
        
        self.assertLessEqual(len(results), 2)
        self.assertIsInstance(results, list)
        
        if results:
            # Check result structure
            result = results[0]
            self.assertIn('doc_id', result)
            self.assertIn('score', result)
            self.assertIn('content', result)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def test_data_processing_pipeline(self):
        """Test the complete data processing pipeline."""
        # Create sample data
        sample_docs = [
            {
                "content": "This is a sample legal document about contracts.",
                "doc_id": "contract_001",
                "title": "Contract Basics"
            }
        ]
        
        # Process documents
        processor = LegalDocumentProcessor()
        processed_docs = []
        
        for doc_data in sample_docs:
            processed_doc = processor.process_document(
                content=doc_data['content'],
                doc_id=doc_data['doc_id'],
                title=doc_data['title']
            )
            processed_docs.append(processed_doc)
        
        self.assertEqual(len(processed_docs), 1)
        self.assertIsInstance(processed_docs[0], LegalDocument)
        self.assertEqual(processed_docs[0].doc_id, "contract_001")


class TestConfiguration(unittest.TestCase):
    """Test configuration loading and validation."""
    
    def test_config_file_format(self):
        """Test that config.json is valid JSON."""
        config_path = Path(__file__).parent.parent / "config.json"
        
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            # Check required sections
            expected_sections = ["retriever", "llm", "summarizer", "evaluator"]
            for section in expected_sections:
                self.assertIn(section, config)


def run_tests():
    """Run all tests and display results."""
    print("=== Legal RAG Pipeline Tests ===\n")
    
    # Create test suite
    test_classes = [
        TestLegalDocumentProcessor,
        TestLegalDataLoader,
        TestBM25Retriever,
        TestIntegration,
        TestConfiguration
    ]
    
    suite = unittest.TestSuite()
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\n=== Test Summary ===")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped) if hasattr(result, 'skipped') else 0}")
    
    if result.failures:
        print(f"\nFailures:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback.splitlines()[-1]}")
    
    if result.errors:
        print(f"\nErrors:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.splitlines()[-1]}")
    
    # Return success status
    return len(result.failures) == 0 and len(result.errors) == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
