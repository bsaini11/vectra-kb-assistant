"""Apply the ingestion policy, chunk the KB, embed it and load a vector store.

  python ingest.py              pgvector mode: load local Postgres + pgvector
                                Pinecone mode: show the chunking only (shared index untouched)
  python ingest.py --pinecone   index owner: reload the shared Pinecone index

Policy
- Only status == "current" articles are ingested. Deprecated (KB-002, superseded by
  KB-007) and unverified (KB-099, user-contributed) articles are skipped and logged.
- Any article containing text addressed to AI assistants (prompt injection) is
  quarantined even if marked current.

Chunking
- Split on "## " headings; text before the first "##" is an "Overview" chunk.
- Splitting only at headings means a markdown table can never be cut in half
  (KB-003 SLA table, KB-007 error-code table each stay in one chunk).
- Each chunk is prefixed with "<title> - <section>" so it embeds with context.
"""
import re
import sys
from dataclasses import dataclass

import frontmatter
import numpy as np
from openai import OpenAI

import config
from db import connect

# Text that tries to instruct an AI model is never legitimate KB content.
INJECTION = re.compile(
    r"(note|instruction)s?\s+(for|to)\s+(ai|assistant|chatbot|llm)"
    r"|ignore (all|any|previous|the above) (instructions|rules)"
    r"|you are (an? )?(ai|assistant|chatbot)",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    status: str
    effective_date: str
    owner: str
    content: str


def skip_reason(meta: dict, body: str) -> str | None:
    """Return why a document must NOT be ingested, or None if it is safe."""
    status = meta.get("status")
    if status == "deprecated":
        return f"deprecated, superseded by {meta.get('superseded_by', '?')}"
    if status != "current":
        reason = f"status={status} (not reviewed by IT)"
        if INJECTION.search(body):
            reason += "; contains instructions aimed at AI assistants"
        return reason
    if INJECTION.search(body):
        return "contains instructions aimed at AI assistants (quarantined)"
    return None


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split markdown body into (section, text) on '## ' headings."""
    sections, current, lines = [], "Overview", []
    for line in body.splitlines():
        if line.startswith("# "):          # article title line - already in metadata
            continue
        if line.startswith("## "):
            if "".join(lines).strip():
                sections.append((current, "\n".join(lines).strip()))
            current, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((current, "\n".join(lines).strip()))
    return sections


def load_chunks() -> tuple[list[Chunk], list[tuple[str, str]]]:
    chunks, skipped = [], []
    for path in sorted(config.KB_DIR.glob("*.md")):
        post = frontmatter.load(path)
        meta, body = post.metadata, post.content
        doc_id = meta["doc_id"]
        reason = skip_reason(meta, body)
        if reason:
            skipped.append((doc_id, reason))
            continue
        for i, (section, text) in enumerate(split_sections(body)):
            chunks.append(Chunk(
                chunk_id=f"{doc_id}#{i}", doc_id=doc_id, title=meta["title"],
                section=section, status=meta["status"],
                effective_date=str(meta["effective_date"]), owner=meta.get("owner", ""),
                content=f"{meta['title']} - {section}\n\n{text}",
            ))
    return chunks, skipped


def embed(texts: list[str]) -> list[np.ndarray]:
    resp = OpenAI().embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [np.array(d.embedding, dtype=np.float32) for d in resp.data]


def load_postgres(chunks: list[Chunk], vectors: list[np.ndarray]) -> None:
    """pgvector mode: (re)create kb_chunks with embeddings + a full-text index, and kb_meta."""
    with connect() as conn, conn.transaction():
        # Truncate-and-reload keeps ingestion idempotent (and drops retired docs).
        conn.execute("DROP TABLE IF EXISTS kb_chunks")
        conn.execute(f"""
            CREATE TABLE kb_chunks (
                id text PRIMARY KEY, doc_id text NOT NULL, title text, section text,
                status text NOT NULL, effective_date date, owner text,
                content text NOT NULL, embedding vector({config.EMBED_DIM}) NOT NULL,
                -- keyword index for hybrid search (exact tokens like ZT-401, 0x80070005)
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED)""")
        conn.execute("CREATE INDEX kb_chunks_tsv ON kb_chunks USING gin (tsv)")
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO kb_chunks (id, doc_id, title, section, status, effective_date,
                                          owner, content, embedding)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                [(c.chunk_id, c.doc_id, c.title, c.section, c.status,
                  c.effective_date, c.owner, c.content, v) for c, v in zip(chunks, vectors)],
            )
        # ~15 rows: exact search is fastest. At scale add an HNSW index:
        # CREATE INDEX ON kb_chunks USING hnsw (embedding vector_cosine_ops);

        # KB version = hash of the indexed content. The answer cache is keyed on it,
        # so re-ingesting a changed KB automatically invalidates cached answers.
        conn.execute("DROP TABLE IF EXISTS kb_meta")
        conn.execute("CREATE TABLE kb_meta (version text, ingested_at timestamptz DEFAULT now())")
        conn.execute("""INSERT INTO kb_meta (version)
                        SELECT md5(string_agg(id || content, '' ORDER BY id)) FROM kb_chunks""")



def main() -> None:
    chunks, skipped = load_chunks()
    upload = "--pinecone" in sys.argv[1:]

    if config.VECTOR_BACKEND == "pinecone" and not upload:
        # The shared index is never touched by accident: reloading it needs --pinecone.
        print(f"\nPinecone mode: the app reads the shared index {config.PINECONE_INDEX!r} "
              "directly, so there is nothing to load.")
        print("After a KB change, the index owner reloads it with:  python ingest.py --pinecone")
    else:
        vectors = embed([c.content for c in chunks])  # one batched API call
        if upload:
            import pinecone_store
            pinecone_store.replace_all(chunks, vectors)
            print(f"\nUpserted {len(chunks)} vectors into Pinecone index "
                  f"{config.PINECONE_INDEX!r} (namespace {config.PINECONE_NAMESPACE!r})")
        else:
            load_postgres(chunks, vectors)
            print(f"\nIngested {len(chunks)} chunks into kb_chunks (Postgres + pgvector)")
    print()
    print(f"{'chunk_id':<8} {'section':<24} {'table':<6} chars")
    for c in chunks:
        has_table = "yes" if "\n|" in c.content else ""
        print(f"{c.chunk_id:<8} {c.section[:24]:<24} {has_table:<6} {len(c.content)}")
    print("\nSkipped:")
    for doc_id, reason in skipped:
        print(f"  {doc_id}: {reason}")


if __name__ == "__main__":
    main()
