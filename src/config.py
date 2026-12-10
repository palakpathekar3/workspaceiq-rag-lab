import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
EVALUATION_DIR = BASE_DIR / "data" / "evaluation"
RESULTS_DIR = BASE_DIR / "results"

OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST", "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL", "qwen2.5-coder:1.5b"
)

TOP_K = int(os.getenv("TOP_K", "5"))

TFIDF_WEIGHT = 0.5
BM25_WEIGHT = 0.5
