"""Pinecone vector store: the shared central index (default, VECTOR_BACKEND=pinecone).

Pinecone serves the vector half of hybrid search. Chunk text, BM25 keyword search and
the KB version are built in memory from ./kb (kb_memory.py), so no database is needed.
The index is reloaded only by its owner, with `python ingest.py --pinecone`.

The same ingestion policy applies: only status=current chunks are upserted, and
every query also filters on status=current in Pinecone (defence in depth).
"""
import threading
import time

import numpy as np

import config

_index = None
_lock = threading.Lock()


def get_index(create: bool = False):
    """Reusable Pinecone index handle (keeps its HTTP connection pool warm)."""
    global _index
    with _lock:
        if _index is not None:
            return _index
        if not config.PINECONE_API_KEY:
            raise RuntimeError("PINECONE_API_KEY is not set")
        from pinecone import Pinecone, ServerlessSpec

        pc = Pinecone(api_key=config.PINECONE_API_KEY)
        if not pc.has_index(config.PINECONE_INDEX):
            if not create:
                raise RuntimeError(f"Pinecone index {config.PINECONE_INDEX!r} not found; the owner loads it with: python ingest.py --pinecone")
            pc.create_index(
                name=config.PINECONE_INDEX, dimension=config.EMBED_DIM, metric="cosine",
                spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
            )
            while not pc.describe_index(config.PINECONE_INDEX).status["ready"]:
                time.sleep(1)
        _index = pc.Index(config.PINECONE_INDEX)
        return _index


def replace_all(chunks: list, vectors: list[np.ndarray]) -> None:
    """Idempotent reload: wipe the namespace, upsert every chunk, wait until queryable."""
    index = get_index(create=True)
    ns = config.PINECONE_NAMESPACE
    try:
        index.delete(delete_all=True, namespace=ns)
    except Exception:
        pass  # namespace doesn't exist yet on the first run
    index.upsert(namespace=ns, vectors=[
        {"id": c.chunk_id, "values": v.tolist(), "metadata": {
            "doc_id": c.doc_id, "title": c.title, "section": c.section, "status": c.status,
            "effective_date": c.effective_date, "owner": c.owner, "content": c.content}}
        for c, v in zip(chunks, vectors)
    ])
    # Serverless indexes are eventually consistent: wait until every vector is counted.
    for _ in range(60):
        stats = index.describe_index_stats()
        if stats.namespaces.get(ns) and stats.namespaces[ns].vector_count == len(chunks):
            return
        time.sleep(1)
    raise RuntimeError("Pinecone upsert did not become visible within 60 s")


def search(vec: np.ndarray, top_k: int) -> list[tuple]:
    """Top-k current chunks as (id, doc_id, title, section, effective_date, content, score).

    With metric=cosine, Pinecone's score is cosine similarity: the same scale as
    pgvector's 1 - (embedding <=> query), so SIM_THRESHOLD works unchanged.
    """
    res = get_index().query(
        namespace=config.PINECONE_NAMESPACE, vector=vec.tolist(), top_k=top_k,
        filter={"status": {"$eq": "current"}}, include_metadata=True,
    )
    return [(m.id, m.metadata["doc_id"], m.metadata["title"], m.metadata["section"],
             m.metadata["effective_date"], m.metadata["content"], float(m.score))
            for m in res.matches]
