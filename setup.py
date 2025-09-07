"""
Setup script for Legal Domain RAG and Summarization Pipeline
"""

from setuptools import setup, find_packages
import os

# Read README for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="legal-rag-pipeline",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Legal Domain Retrieval-Augmented Generation and Summarization Pipeline",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/legal-domain-rag",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Legal Industry",
        "Intended Audience :: Researchers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "isort>=5.0",
            "mypy>=0.800",
        ],
        "gpu": [
            "faiss-gpu>=1.7.0",
            "torch>=1.9.0",
        ],
        "full": [
            "jupyter>=1.0.0",
            "matplotlib>=3.0.0",
            "seaborn>=0.11.0",
            "plotly>=5.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "legal-rag=main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.json", "*.txt", "*.md"],
    },
    keywords="legal nlp rag summarization question-answering",
    project_urls={
        "Bug Reports": "https://github.com/your-username/legal-domain-rag/issues",
        "Source": "https://github.com/your-username/legal-domain-rag",
        "Documentation": "https://legal-domain-rag.readthedocs.io/",
    },
)
