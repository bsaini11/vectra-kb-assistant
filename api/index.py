"""Vercel entry point. Vercel's Python runtime serves a BaseHTTPRequestHandler class named
`handler`; we reuse the same Handler as the local server, so the app is identical.
Vercel sets VERCEL=1, which switches config.SERVERLESS on (Pinecone + in-memory keyword search).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import Handler as handler  # noqa: E402,F401
