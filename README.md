# WorkspaceIQ — RAG Answer Quality Lab

A local Retrieval-Augmented Generation (RAG) system
for workplace policy question answering, with a
reproducible evaluation framework.

Developed by Palak Pathekar.

## Project Overview

WorkspaceIQ evaluates retrieval accuracy, answer
correctness, faithfulness, citation validity and
abstention behavior using synthetic workplace policies.

The project compares a baseline RAG pipeline (V1)
with an optimized pipeline (V2).

## Key Features

- 25 synthetic workplace policy documents
- 60 benchmark questions
- TF-IDF and BM25 retrieval
- Weighted hybrid retrieval
- Domain-specific query normalization
- Local Ollama inference
- Few-shot prompting
- Citation ID validation and retry
- Unsupported-question abstention
- Streamlit evaluation dashboard
- 45 automated tests

## Technology Stack

- Python 3.12
- Scikit-learn
- Rank-BM25
- Ollama
- Qwen2.5-Coder 1.5B
- Pandas and NumPy
- Streamlit
- Pytest

## Architecture

User Query
    |
Query Normalization (V2)
    |
TF-IDF + BM25 Hybrid Retrieval
    |
Top-K Policy Documents
    |
Context Construction
    |
Local Qwen LLM
    |
Citation Validation and Retry (V2)
    |
Grounded Answer or Abstention

## Knowledge Base

The knowledge base contains 25 fictional policies
covering visitor management, meeting rooms,
employee onboarding, security and facilities.

No confidential company data is used.

## Evaluation Dataset

| Category | Questions |
|---|---:|
| Direct factual | 25 |
| Paraphrased | 15 |
| Multi-document | 5 |
| Unanswerable | 10 |
| False premise | 5 |
| Total | 60 |

Retrieval evaluation uses the 50 questions with
expected supporting documents.

## Experimental Results

| Metric | Baseline V1 | Improved V2 |
|---|---:|---:|
| Hit@1 | 78% | 88% |
| Hit@3 | 82% | 98% |
| Hit@5 | 90% | 98% |
| MRR@5 | 0.8190 | 0.9267 |
| Answer correctness | 68.33% | 85.00% |
| Faithfulness | 94.12% | 87.76% |
| Citation ID validity | 74.29% | 100% |
| Abstention accuracy | 71.67% | 95.00% |
| False abstention | 32% | 4% |
| False-premise correctness | 0% | 80% |
| Unanswerable rejection | 90% | 90% |
| Average latency | 3.224s | 3.872s |

V2 improves retrieval Hit@5 by 8 percentage points
and answer correctness by 16.67 percentage points.

However, faithfulness decreases as the system
answers more questions instead of abstaining.

Correctness and faithfulness labels were assigned
through AI-assisted evidence review.

## Installation

Prerequisites:

- Python 3.12
- Git
- Ollama installed and running

Clone this repository and enter its directory.

Create a virtual environment:

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Configure environment variables:

    cp .env.example .env

Download the required model:

    ollama pull qwen2.5-coder:1.5b

Start Ollama if it is not already running:

    ollama serve

## Run the Application

Baseline CLI:

    python main.py "How long are visitor passes valid?"

Retrieval-only mode:

    python main.py "Password security" --mode search

Streamlit dashboard:

    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

The dashboard supports V1/V2 selection, retrieval
comparison, evaluation metrics and document browsing.

## Run Evaluation

Baseline retrieval:

    python -m evaluation.evaluate

V1 versus V2 retrieval:

    python -m evaluation.compare_retrieval

Baseline answer generation:

    python -m evaluation.evaluate_answers --limit 60

Improved answer generation:

    python -m evaluation.evaluate_answers_v2 --limit 60

## Run Automated Tests

    python -m pytest tests/ -v

Recorded result: 45 passed, zero failures.

## Project Structure

    workspaceiq-rag-lab/
    |-- data/
    |   |-- documents/
    |   |-- evaluation/
    |-- src/
    |-- evaluation/
    |-- tests/
    |-- results/
    |   |-- baseline/
    |   |-- comparison/
    |   |-- v2/
    |-- docs/
    |-- scripts/
    |-- versions/
    |-- app.py
    |-- main.py
    |-- requirements.txt
    |-- .env.example
    |-- README.md

## Limitations

- Retrieval uses lexical matching rather than dense
  semantic embeddings.
- V2 normalization was developed using benchmark
  failures; results are not independent held-out scores.
- Citation ID validity does not guarantee correct
  semantic attribution.
- The small local model can confuse entities,
  deadlines and false premises.
- Evaluation labels are AI-assisted.
- Initial browser testing was limited by system memory.
  Subsequent local functional tests passed.

## Documentation

- docs/failure_analysis.md
- docs/ai_usage.md

## Author

Palak Pathekar


## Final Functional Testing

- All four dashboard pages verified locally.
- Five selected live Q&A tests passed.
- 45/45 automated tests passed in 9.93 seconds.
- Grouped evaluation charts verified.
- [Live testing report](docs/live_testing.md)
