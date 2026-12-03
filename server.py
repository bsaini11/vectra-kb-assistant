"""Tiny web UI for the demo (Python standard library only).

  python server.py            -> http://localhost:8000
  On Vercel the same Handler is served by api/index.py.

GET  /             -> static/index.html
GET  /api/kb       -> KB library: every article, its status, chunks indexed, skip reason, backend
POST /api/answer   -> {"question": "...", "history": [...]} -> answer() + sources + trace
POST /api/feedback -> {"rating": "up"|"down", "question": ...} -> logs/feedback.jsonl (masked)

Public demo protection: if ACCESS_CODE is set, POSTs need the X-Access-Code header, and each
visitor (IP) may ask RATE_LIMIT questions per 10 minutes.
"""
import hmac
import json
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import frontmatter

import config
import kb_memory
from assistant import answer_with_trace
from db import connect
from ingest import skip_reason
from pii import mask_pii

PORT = int(os.getenv("PORT", "8000"))   # set PORT in .env if 8000 is busy
INDEX = config.ROOT / "static" / "index.html"


def kb_docs() -> dict[str, dict]:
    """Front-matter of every KB file, keyed by doc_id."""
    docs = {}
    for f in sorted(config.KB_DIR.glob("*.md")):
        post = frontmatter.load(f)
        m = post.metadata
        docs[m["doc_id"]] = {
            "doc_id": m["doc_id"], "title": m["title"], "status": m["status"],
            "effective_date": str(m["effective_date"]),
            "skip_reason": skip_reason(m, post.content),
        }
    return docs


DOCS = kb_docs()


def kb_library() -> dict:
    """KB articles with live chunk counts from the index, plus pipeline settings."""
    if config.SERVERLESS:
        counts = kb_memory.doc_chunk_counts()
    else:
        with connect() as conn:
            counts = dict(conn.execute(
                "SELECT doc_id, count(*) FROM kb_chunks GROUP BY doc_id").fetchall())
    docs = [{**d, "chunks": counts.get(d["doc_id"], 0)} for d in DOCS.values()]
    return {
        "docs": docs,
        "chat_model": config.CHAT_MODEL, "embed_model": config.EMBED_MODEL,
        "vector_backend": config.VECTOR_BACKEND,
        "threshold": config.SIM_THRESHOLD, "top_k": config.TOP_K,
        "keyword_search": "in-memory BM25" if config.SERVERLESS else "Postgres full-text",
        "access_required": bool(config.ACCESS_CODE),
    }


# Per-visitor question limit (per process; on serverless each warm instance keeps its own).
_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def over_limit(ip: str) -> bool:
    now = time.time()
    with _hits_lock:
        q = _hits[ip]
        while q and now - q[0] > 600:
            q.popleft()
        if len(q) >= config.RATE_LIMIT:
            return True
        q.append(now)
        return False


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/kb":
            try:
                self._json(kb_library())
            except Exception:
                self._json({"error": "database unavailable"}, 503)
        else:
            self._send(404, b"Not found", "text/plain")

    def _body(self) -> dict:
        length = min(int(self.headers.get("Content-Length", 0)), 20_000)
        data = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    def _client_ip(self) -> str:
        fwd = self.headers.get("X-Forwarded-For", "")
        return fwd.split(",")[0].strip() or self.client_address[0]

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in ("/api/answer", "/api/feedback"):
            return self._send(404, b"Not found", "text/plain")
        if config.ACCESS_CODE and not hmac.compare_digest(
                self.headers.get("X-Access-Code", "").encode(), config.ACCESS_CODE.encode()):
            return self._json({"error": "access_code_required"}, 401)
        try:
            body = self._body()
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "bad request"}, 400)

        if path == "/api/answer":
            if over_limit(self._client_ip()):
                return self._json({"error": "rate_limited"}, 429)
            return self._answer(body)
        return self._feedback(body)

    def _answer(self, body: dict) -> None:
        question = str(body.get("question", ""))
        history = [str(h)[:500] for h in body.get("history", []) if isinstance(h, str)][-3:]
        result, trace = answer_with_trace(question, history)
        self._json({
            **result,
            "sources": [
                {"doc_id": d, "title": DOCS.get(d, {}).get("title", d),
                 "effective_date": DOCS.get(d, {}).get("effective_date", "")}
                for d in result["citations"]
            ],
            "trace": {
                "masked_question": trace["masked_question"],
                "retrieved": [{"doc_id": d, "section": s, "score": sc, "via": via}
                              for d, s, sc, via in trace["retrieved"]],
                "event": trace["event"],
                "cached": trace["cached"],
                "follow_up": trace.get("follow_up", False),
                "best_score": trace.get("best_score"),
                "vector_backend": trace.get("vector_backend"),
                "timings": trace.get("timings") or {},
                "latency_ms": trace["latency_ms"],
                "threshold": config.SIM_THRESHOLD,
            },
        })

    def _feedback(self, body: dict) -> None:
        """Thumbs up/down from the UI, stored masked. Feeds the regression test set."""
        rating = body.get("rating")
        if rating not in ("up", "down"):
            return self._json({"error": "rating must be up or down"}, 400)
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rating": rating,
            "question": mask_pii(str(body.get("question", ""))[:1000]),
            "citations": [str(c)[:20] for c in body.get("citations", [])][:10],
            "abstained": bool(body.get("abstained")),
            "event": str(body.get("event") or "")[:40],
        }
        if config.SERVERLESS:  # read-only filesystem: goes to the host's log viewer
            print(json.dumps({"type": "feedback", **record}, ensure_ascii=False), flush=True)
        else:
            config.FEEDBACK_FILE.parent.mkdir(exist_ok=True)
            with open(config.FEEDBACK_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._json({"ok": True})

    def log_message(self, fmt: str, *args) -> None:
        pass  # queries are already logged (masked) by assistant.py


def warm_up() -> None:
    """Open the Pinecone connection at start-up so the first employee doesn't pay ~3 s."""
    if config.VECTOR_BACKEND == "pinecone":
        try:
            import pinecone_store
            pinecone_store.get_index().describe_index_stats()
        except Exception:
            pass  # retrieval falls back to pgvector if Pinecone stays unreachable


if __name__ == "__main__":
    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Vectra IT assistant on http://localhost:{PORT} (vector search: {config.VECTOR_BACKEND})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
