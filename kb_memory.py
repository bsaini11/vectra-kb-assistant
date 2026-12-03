"""In-memory KB for serverless hosting (Vercel), where no Postgres runs.

Locally, Postgres keeps the chunk text, the full-text keyword index and the KB version.
On Vercel there is no database, so this module rebuilds the same things in memory from
the ./kb files at cold start, using exactly the same ingestion policy and chunking
(ingest.load_chunks): only status=current, KB-002/KB-099 skipped, tables never split.

- Vector search still runs in Pinecone (the vectors were loaded by ingest.py).
- Keyword search is BM25 over the chunks, the in-memory equivalent of Postgres
  full-text search. It exists for exact tokens embeddings blur: ZT-401, 0x80070005.
At 13 chunks this takes about a millisecond. A large KB would use a hosted Postgres
(e.g. Neon) via DB_URL instead.
"""
import hashlib
import math
import re
from collections import Counter
from functools import lru_cache

import config
from ingest import load_chunks

STOP = set("""a an and are as at be but by can do does for from has have how i if in into is it
its me my no not of on or our so than that the their then there these they this to was we were
what when where which who why will with you your""".split())


def _stem(word: str) -> str:
    """Tiny suffix stripper so 'locked'/'locks' match 'lock' (like Postgres' english stemmer)."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)] + repl
    return word


def tokens(text: str) -> list[str]:
    """Lower-case terms; hyphenated codes are kept whole AND split (zt-401 -> zt-401, zt, 401)."""
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        parts = [tok] + (tok.split("-") if "-" in tok else [])
        out += [_stem(p) for p in parts if p not in STOP]
    return out


@lru_cache(maxsize=1)
def _kb() -> dict:
    chunks, _ = load_chunks()
    docs = [Counter(tokens(c.content)) for c in chunks]
    df = Counter(t for d in docs for t in d)
    return {
        "chunks": chunks,
        "docs": docs,
        "lens": [sum(d.values()) for d in docs],
        "df": df,
        "avg_len": sum(sum(d.values()) for d in docs) / max(len(docs), 1),
        # Same idea as ingest.py's md5 over (id || content): changes whenever the KB changes.
        "version": hashlib.md5("".join(c.chunk_id + c.content for c in
                                       sorted(chunks, key=lambda c: c.chunk_id)).encode()).hexdigest(),
    }


def size() -> int:
    return len(_kb()["chunks"])


def version() -> str:
    return _kb()["version"]


def topics() -> list[str]:
    return sorted({c.title for c in _kb()["chunks"]})


def doc_chunk_counts() -> dict[str, int]:
    return dict(Counter(c.doc_id for c in _kb()["chunks"]))


def _row(c, score: float) -> tuple:
    """Same tuple shape as the SQL rows: (id, doc_id, title, section, effective_date, content, score)."""
    return (c.chunk_id, c.doc_id, c.title, c.section, c.effective_date, c.content, score)


def pinned(doc_ids: list[str]) -> list[tuple]:
    return [_row(c, 0.0) for c in _kb()["chunks"] if c.doc_id in doc_ids]


def keyword_search(query: str, limit: int, vector_scores: dict[str, float]) -> list[tuple]:
    """BM25 ranking (k1=1.2, b=0.75). Each row carries the chunk's vector score for display."""
    kb, q = _kb(), set(tokens(query))
    n, ranked = len(kb["chunks"]), []
    for c, d, length in zip(kb["chunks"], kb["docs"], kb["lens"]):
        s = 0.0
        for t in q & d.keys():
            idf = math.log(1 + (n - kb["df"][t] + 0.5) / (kb["df"][t] + 0.5))
            s += idf * d[t] * 2.2 / (d[t] + 1.2 * (0.25 + 0.75 * length / kb["avg_len"]))
        if s > 0:
            ranked.append((s, c))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return [_row(c, vector_scores.get(c.chunk_id, 0.0)) for _, c in ranked[:limit]]
