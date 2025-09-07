# Legal Domain RAG and Summarization Pipeline

A comprehensive Python-based system for legal document retrieval, question answering, and summarization using state-of-the-art NLP techniques.

## Overview

This project implements a complete Legal Domain Retrieval-Augmented Generation (RAG) and Summarization Pipeline that combines:

- **Hybrid Retrieval System**: BM25 + FAISS for optimal document retrieval
- **LLM Integration**: OpenAI and Hugging Face model support with legal-specific prompting
- **Pegasus Summarization**: Specialized summarization for legal documents
- **Grounding Verification**: Factual accuracy checking for generated responses
- **Comprehensive Evaluation**: ROUGE, BLEU, BERTScore, and legal domain-specific metrics

## Key Features

### 🔍 Advanced Retrieval
- **BM25 Retrieval**: Keyword-based search optimized for legal terminology
- **FAISS Dense Retrieval**: Semantic search using sentence transformers
- **Hybrid Approach**: Combines both methods with adaptive weighting
- **Legal Preprocessing**: Domain-specific text cleaning and normalization

### 🤖 LLM Integration
- **Multiple Providers**: Support for OpenAI and Hugging Face models
- **Legal Prompting**: Specialized prompts for legal question answering
- **Confidence Scoring**: Reliability assessment for generated answers
- **Grounding Checks**: Verification against source documents

### 📄 Document Summarization
- **Pegasus Model**: Fine-tuned for legal document summarization
- **Post-processing**: Legal compliance and formatting validation
- **Multiple Summary Types**: Abstractive and extractive summarization
- **Quality Metrics**: Comprehensive summary evaluation

### 📊 Evaluation Framework
- **Automatic Metrics**: ROUGE, BLEU, BERTScore evaluation
- **Human Evaluation**: Structured annotation protocols
- **Legal Metrics**: Domain-specific performance measures
- **Performance Tracking**: Comprehensive result analysis

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for faster processing)

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/your-username/legal-domain-rag.git
cd legal-domain-rag
```

2. **Create virtual environment:**
```bash
python -m venv legal_rag_env
source legal_rag_env/bin/activate  # On Windows: legal_rag_env\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Install additional dependencies for GPU support (optional):**
```bash
pip install faiss-gpu torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

5. **Set up environment variables:**
```bash
export OPENAI_API_KEY="your-openai-api-key"
export HUGGINGFACE_API_TOKEN="your-huggingface-token"  # Optional
```

## Quick Start

### 1. Load and Process Documents

```python
from src.data import quick_load_and_process

# Load legal documents from JSON
documents = quick_load_and_process(
    "data/legal_documents.json",
    format="json",
    content_field="text"
)

print(f"Loaded {len(documents)} documents")
```

### 2. Set Up Retrieval System

```python
from src.retrieval import HybridLegalRetriever

# Initialize hybrid retriever
retriever = HybridLegalRetriever(
    bm25_weight=0.3,
    faiss_weight=0.7
)

# Build indices
texts = [doc.content for doc in documents]
doc_ids = [doc.doc_id for doc in documents]
retriever.build_indices(texts, doc_ids)
```

### 3. Question Answering

```python
from src.llm import LegalQAPipeline, LegalLLMInterface

# Set up LLM interface
llm = LegalLLMInterface(provider="openai", model="gpt-3.5-turbo")

# Create QA pipeline
qa_pipeline = LegalQAPipeline(retriever=retriever, llm=llm)

# Answer questions
result = qa_pipeline.answer_question(
    "What are the legal requirements for a valid contract?"
)

print(f"Answer: {result['answer']}")
print(f"Confidence: {result['confidence']}")
```

### 4. Document Summarization

```python
from src.summarization import LegalPegasusSummarizer

# Initialize summarizer
summarizer = LegalPegasusSummarizer()

# Summarize document
summary_result = summarizer.summarize(
    text="Your legal document text here...",
    max_length=200
)

print(f"Summary: {summary_result['summary']}")
```

### 5. Complete Pipeline

```python
from main import LegalRAGPipeline

# Initialize complete pipeline
pipeline = LegalRAGPipeline()

# Load documents
pipeline.load_documents("data/legal_docs.json")

# Setup all components
pipeline.setup_complete_pipeline()

# Answer questions
qa_result = pipeline.answer_question(
    "What constitutes breach of contract?"
)

# Summarize documents
summary_result = pipeline.summarize_document(
    "Long legal document text..."
)
```

## Command Line Interface

The pipeline includes a comprehensive CLI for easy usage:

### Load Documents
```bash
python main.py load --data-path legal_docs.json --format json
```

### Answer Questions
```bash
python main.py qa --question "What are the elements of negligence?"
```

### Summarize Documents
```bash
python main.py summarize --document-path contract.txt --summary-type abstractive
```

### Evaluate System
```bash
python main.py evaluate --test-data test_questions.json --output-file results.json
```

## Data Formats

The system supports multiple input formats:

### JSON/JSONL
```json
[
  {
    "id": "doc_001",
    "title": "Contract Law Basics",
    "text": "A contract is a legally binding agreement...",
    "court": "Supreme Court",
    "year": "2023"
  }
]
```

### CSV
```csv
id,title,text,court,year
doc_001,Contract Law,A contract is...,Supreme Court,2023
```

### XML
```xml
<documents>
  <document id="doc_001">
    <title>Contract Law Basics</title>
    <text>A contract is a legally binding agreement...</text>
    <court>Supreme Court</court>
  </document>
</documents>
```

## Configuration

### Pipeline Configuration

Create a `config.json` file to customize the pipeline:

```json
{
  "retriever": {
    "bm25_weight": 0.3,
    "faiss_weight": 0.7,
    "top_k": 10
  },
  "llm": {
    "provider": "openai",
    "model": "gpt-3.5-turbo",
    "temperature": 0.1,
    "max_tokens": 1000
  },
  "summarizer": {
    "model_name": "google/pegasus-legal_contracts",
    "max_length": 512,
    "min_length": 50
  },
  "evaluator": {
    "compute_rouge": true,
    "compute_bleu": true,
    "compute_bertscore": true
  }
}
```

### Environment Variables

```bash
# Required for OpenAI
OPENAI_API_KEY=your_openai_api_key

# Optional for Hugging Face
HUGGINGFACE_API_TOKEN=your_huggingface_token

# Optional for custom models
CUSTOM_MODEL_PATH=/path/to/your/model

# Logging level
LOG_LEVEL=INFO
```

## Evaluation

### Automatic Metrics

The system provides comprehensive evaluation metrics:

- **ROUGE**: Recall-Oriented Understudy for Gisting Evaluation
- **BLEU**: Bilingual Evaluation Understudy
- **BERTScore**: Contextual embeddings-based evaluation
- **Legal Domain Metrics**: Specialized metrics for legal content

### Human Evaluation

```python
from src.evaluation import HumanEvaluationFramework

# Set up human evaluation
evaluator = HumanEvaluationFramework()

# Conduct evaluation
results = evaluator.evaluate_answers(
    questions=test_questions,
    answers=system_answers,
    criteria=['accuracy', 'completeness', 'legal_soundness']
)
```

## Examples

### Basic RAG Example
```python
# examples/basic_rag.py
from main import LegalRAGPipeline

pipeline = LegalRAGPipeline()
pipeline.load_documents("data/sample_legal_docs.json")
pipeline.setup_complete_pipeline()

# Ask legal questions
questions = [
    "What are the elements of a valid contract?",
    "What constitutes breach of contract?",
    "What are the remedies for breach of contract?"
]

for question in questions:
    result = pipeline.answer_question(question)
    print(f"Q: {question}")
    print(f"A: {result['answer']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print("-" * 50)
```

### Batch Summarization Example
```python
# examples/batch_summarization.py
from src.summarization import LegalPegasusSummarizer
from src.data import LegalDataLoader

loader = LegalDataLoader()
summarizer = LegalPegasusSummarizer()

# Load documents
documents = loader.load_text_documents("data/contracts/")

# Summarize all documents
for doc in documents:
    summary = summarizer.summarize(doc['content'])
    print(f"Document: {doc['title']}")
    print(f"Summary: {summary['summary']}")
    print("-" * 50)
```

## API Reference

### Core Classes

- **`LegalRAGPipeline`**: Main pipeline orchestrator
- **`HybridLegalRetriever`**: Hybrid retrieval system
- **`LegalQAPipeline`**: Question answering pipeline
- **`LegalPegasusSummarizer`**: Document summarization
- **`LegalEvaluationOrchestrator`**: Evaluation framework

### Key Methods

```python
# Document loading
documents = quick_load_and_process(file_path, format="json")

# Retrieval setup
retriever.build_indices(texts, doc_ids)
results = retriever.retrieve(query, top_k=10)

# Question answering
answer = qa_pipeline.answer_question(question)

# Summarization
summary = summarizer.summarize(text, max_length=200)

# Evaluation
metrics = evaluator.evaluate_complete_system(questions, answers, references)
```

## Performance

### Benchmarks

- **Retrieval Speed**: ~100ms per query (10K documents)
- **QA Response Time**: ~2-5 seconds per question
- **Summarization**: ~1-3 seconds per document
- **Memory Usage**: ~2-4GB for 10K documents

### Optimization Tips

1. **Use GPU**: Enable CUDA for faster model inference
2. **Batch Processing**: Process multiple documents simultaneously
3. **Index Caching**: Cache FAISS indices for faster startup
4. **Model Selection**: Choose appropriate model sizes for your use case

## Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

1. Fork the repository
2. Create a feature branch
3. Install development dependencies: `pip install -r requirements-dev.txt`
4. Run tests: `pytest tests/`
5. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{legal_rag_pipeline,
  title={Legal Domain RAG and Summarization Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/your-username/legal-domain-rag}
}
```

## Support

- **Documentation**: [Full documentation](docs/)
- **Issues**: [GitHub Issues](https://github.com/your-username/legal-domain-rag/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-username/legal-domain-rag/discussions)
- **Email**: your-email@example.com

## Acknowledgments

- OpenAI for GPT models
- Hugging Face for transformer models
- Google for Pegasus summarization model
- FAISS team for efficient similarity search
- Legal NLP research community

---

**Note**: This pipeline is designed for educational and research purposes. For production legal applications, please ensure compliance with relevant regulations and conduct thorough testing.
