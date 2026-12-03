"""Central configuration. Every tunable lives here and can be overridden in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# --- Models -----------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
EMBED_DIM = 1536                       # output size of text-embedding-3-small
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1")

# --- Vector DB --------------------------------------------------------------
# Empty DB_URL -> embedded Postgres + pgvector (pgserver) stored in ./.pgdata.
# With Docker: postgresql://postgres:postgres@localhost:5432/postgres
DB_URL = os.getenv("DB_URL", "").strip()
PGDATA = ROOT / ".pgdata"

# Which store serves vector search: "pinecone" (default: the shared central index) or
# "pgvector" (local Postgres; run ingest.py first).
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "pinecone").strip().lower()
# Serverless hosting (Vercel sets VERCEL=1): no Postgres there, so vectors come from
# Pinecone and keyword search / KB text run in memory (kb_memory.py). Logs go to stdout.
SERVERLESS = bool(os.getenv("VERCEL")) or os.getenv("SERVERLESS", "") == "1"
if SERVERLESS:
    VECTOR_BACKEND = "pinecone"
# Pinecone mode needs no database at all: KB text + keyword search are built in memory
# from ./kb (kb_memory.py). Postgres is only used in pgvector mode.
KB_IN_MEMORY = VECTOR_BACKEND == "pinecone"
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "vectra-kb")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "kb")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")          # free Starter plan: aws / us-east-1
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# --- Retrieval / answering --------------------------------------------------
TOP_K = int(os.getenv("TOP_K", "5"))
# Below this cosine similarity we abstain without calling the LLM.
# Deliberately low: in-KB one-word queries ("autocad" 0.27) score below some
# out-of-KB questions ("parking pass" 0.30), so similarity alone can't separate
# them. This gate only drops clearly irrelevant questions (cost/latency saver);
# the strict LLM "supported" flag + code validation make the real decision.
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.20"))
MAX_QUESTION_CHARS = 1000
# Hybrid search: candidates pulled from each of vector + keyword search, fused with
# Reciprocal Rank Fusion (k=60 is the standard constant).
CANDIDATES = 10
RRF_K = 60
# Policy articles always passed to the LLM. KB-003 holds the P1 rule
# ("phone ext. 4357"), which must apply even when retrieval doesn't surface it.
PINNED_DOCS = [d.strip() for d in os.getenv("PINNED_DOCS", "KB-003").split(",") if d.strip()]
# Public demo protection: if ACCESS_CODE is set, the web UI asks for it once.
# RATE_LIMIT = questions allowed per visitor (IP) per 10 minutes.
ACCESS_CODE = os.getenv("ACCESS_CODE", "").strip()
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "30"))
CACHE_SIZE = 256           # identical questions are answered from cache (keyed on KB version)

# --- Paths ------------------------------------------------------------------
KB_DIR = ROOT / "kb"
LOG_FILE = ROOT / "logs" / "queries.jsonl"
FEEDBACK_FILE = ROOT / "logs" / "feedback.jsonl"
