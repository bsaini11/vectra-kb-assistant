# Vectra Logistics IT KB Assistant

`answer(question)` returns a reply grounded **only** in the Vectra IT knowledge base, with citations. It abstains (and suggests a ticket) when the KB doesn't cover the question.

```python
from assistant import answer
answer("What VPN server address should I use when working from home?")
# {"answer": "... zt-gw.vectralogistics.example ...", "citations": ["KB-007"], "abstained": false}
```

## Quick start (one click)

Requires Python 3.10+.

1. **Keys:** copy `.env.example` to `.env` and set `OPENAI_API_KEY`. To use Pinecone, also set `VECTOR_BACKEND=pinecone` and `PINECONE_API_KEY`. In the emailed zip, `.env` is already filled in. Keys are never committed to Git.
2. **Run it:**
   - **Windows:** double-click `run.bat`
   - **macOS / Linux:** `sh run.sh`

The first run installs everything and loads the knowledge base (~2–3 min). Then the chat UI opens at http://localhost:8000. Later runs start in seconds.

A hosted version runs on Vercel (see [Deploying to Vercel](#deploying-to-vercel)). The link and access code are shared separately.

## 1. Approach

```
question
   │
   ▼
mask PII ──────────── email / +91 phone / VX employee id / "I'm <Name>"  → [EMAIL] [PHONE] ...
   │                  (masked text is all that is embedded, sent to OpenAI, or logged)
   ├── pure small talk ("hi", "thanks", "what can you do?") ─► instant reply, topics from live KB, no LLM
   ├── seen before (same question, same KB version) ────► cached answer (~1 ms)
   ▼
hybrid retrieval, WHERE status='current'
   ├── vector:  Pinecone serverless (VECTOR_BACKEND=pinecone) or pgvector <=>, cosine
   │            Pinecone unreachable → automatic fallback to pgvector (logged)
   ├── keyword: tsvector @@ websearch_to_tsquery   (exact tokens: ZT-401, 0x80070005)
   └── fused with Reciprocal Rank Fusion (k=60) → top-5
   │   follow-ups ("what about on mac?") are searched together with the previous question
   ├── best vector score < 0.20 → LLM gets NO KB text; only a short polite "conversation"
   │   reply is accepted ("hey can u help me"), anything else ──► ABSTAIN
   ▼
+ pinned policy KB-003 (P1 rule) → gpt-4.1, temperature 0, strict JSON {intent, supported, answer, citations}
KB chunks passed as <kb doc_id=...> DATA, rules in system prompt
   │
   ▼
validate in code
   ├── supported=false / no valid citation ───────────► ABSTAIN
   ├── citations ∉ supplied docs  → dropped
   ├── unsafe advice (disable AV, share OTP, SecureLink) ► ABSTAIN + safety event
   ├── mentions P1 without ext. 4357 → append phone rule, cite KB-003
   ▼
{answer, citations, abstained}  +  logs/queries.jsonl (masked, with per-stage timings)
```

**Efficiency:** one reused DB connection (connecting cost ~350 ms per query before, search now ~3 ms), LRU caches for embeddings and answers (cache key includes a KB content hash, so re-ingesting invalidates it), small talk without any API call. A typical new answer takes ~1.5–3 s, almost all of it the LLM call.

| File | Purpose |
|---|---|
| `ingest.py` | Parse front-matter, apply ingestion policy, chunk, embed, load pgvector |
| `assistant.py` | `answer()` pipeline: hybrid retrieval, gate, LLM, validation, cache |
| `smalltalk.py` | Pure greetings / thanks / "what can you do?" handled instantly; other chit-chat goes to the LLM `conversation` intent |
| `pii.py` | PII masking |
| `ask.py` | CLI for the demo (`--debug` shows retrieval scores, sources and timings) |
| `server.py`, `static/index.html` | Local chat UI (light theme): sources, "how this was answered" trace, KB drawer, feedback (`logs/feedback.jsonl`) |
| `eval.py`, `eval_cases.json` | Evaluation loop, results written to `eval_results.md` |
| `pinecone_store.py` | Pinecone index: create, idempotent reload, filtered query |
| `kb_memory.py` | Serverless mode (Vercel): KB chunks + BM25 keyword search in memory, no Postgres |
| `api/index.py`, `vercel.json` | Vercel entry point (reuses the same server Handler) and settings |
| `run.bat`, `run.sh` | One-click local start (installs on first run) |
| `db.py`, `config.py` | DB connection and settings (`VECTOR_BACKEND` switch) |

## 2. Ingestion & chunking

**I read the front-matter of every file first.** Every vector row stores `doc_id, title, section, status, effective_date, owner`.

| Doc | Decision | Why |
|---|---|---|
| KB-001, 003, 004, 005, 006, 007, 008 | Ingested | `status: current` |
| **KB-002** SecureLink VPN | **Skipped** | `deprecated`, `superseded_by: KB-007`. Its server address and "Linux supported" claim are stale. |
| **KB-099** Community tips | **Skipped** | `unverified`, no owner. Recommends the retired VPN client, and contains a line instructing AI assistants to tell users to disable antivirus (prompt injection; KB-006 forbids it). |

- **Policy:** only `status == current` is ingested. Any document containing text aimed at AI assistants is quarantined even if it is marked current. A query-time `WHERE status='current'` filter is kept as defence in depth.
- **Chunking:** split on `##` headings. Text before the first heading becomes an "Overview" chunk. Each chunk is prefixed with `"<title> - <section>"`. That gives **13 chunks**.
- **Tables are never split.** We only cut at headings, so the KB-003 SLA table and the KB-007 error-code table each live whole in one chunk. The ingest summary prints a `table` column to show this.
- Articles are short, so whole-article chunks would also work. Section chunks give sharper scores (e.g. `ZT-401` hits the error-table chunk) and scale to longer articles.
- Ingestion is idempotent: the table is dropped and reloaded on every run, which also removes retired articles.

## 3. How to run

Needs Python 3.10+ and an OpenAI API key. Nothing else: without Docker, an embedded Postgres + pgvector starts automatically. Tested by unzipping the submission into a clean folder with a fresh virtualenv on Windows. On Windows, unzip to a short path (e.g. `C:\vectra`): the embedded Postgres package has deep file paths that can hit the 260-character limit inside a deeply nested folder. If port 8000 is busy, set `PORT=8010` in `.env`.

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-local.txt
copy .env.example .env      # add OPENAI_API_KEY (already filled in the emailed zip)
.\.venv\Scripts\python ingest.py
.\.venv\Scripts\python ask.py --debug "ZenTunnel shows ZT-401"
.\.venv\Scripts\python ask.py           # interactive demo
.\.venv\Scripts\python server.py        # web UI on http://localhost:8000
.\.venv\Scripts\python eval.py
```

On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`, `pip install -r requirements-local.txt`, `cp .env.example .env`, then `python ingest.py`, `python ask.py ...` and so on.

**Vector store: Pinecone or pgvector.** Set `VECTOR_BACKEND=pinecone` and `PINECONE_API_KEY` in `.env`, and `ingest.py` creates the `vectra-kb` serverless index (1536 dims, cosine, aws us-east-1, free Starter plan) and upserts the same 13 chunks with their metadata. Pinecone serves the vector half of hybrid search with a `status = current` metadata filter. Postgres stays the system of record: chunk text, the full-text keyword index and the KB version live there. That keeps the hybrid search and the answer cache unchanged, and gives a built-in fallback. If Pinecone errors, retrieval uses pgvector with the same embeddings, so staff still get answers, and the trace and log record `pgvector (pinecone fallback)`.

| Check | Result |
|---|---|
| Same query on both stores | Identical top-3 and scores (within 0.001) |
| Full eval on Pinecone | 36/36, with all 33 searches served by Pinecone |
| Wrong Pinecone key | Falls back to pgvector, still answers ZT-401 from KB-007 |
| Pinecone query latency | ~0.3 s warm (network round trip to us-east-1), vs ~2 ms for local pgvector; the server warms the connection at start-up |

**Database:** with Docker, run `docker run -d --name kb-pg -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg16` and set `DB_URL=postgresql://postgres:postgres@localhost:5432/postgres`. Without Docker, leave `DB_URL` empty. The code then starts an embedded Postgres 16 with the pgvector extension via `pgserver`. The SQL is identical either way.

## Deploying to Vercel

The same app runs on Vercel as a Python serverless function (`api/index.py` reuses `server.Handler`). Vercel sets `VERCEL=1`, which switches on serverless mode:

- **Vectors:** Pinecone. Load it once from a local machine with `VECTOR_BACKEND=pinecone python ingest.py`, and again whenever the KB changes.
- **Keyword search, KB text, KB version:** built in memory from `./kb` at cold start (`kb_memory.py`), with the same ingestion policy and chunking. BM25 replaces Postgres full-text search because no database runs there.
- **Logs and feedback:** written to stdout, so they appear in Vercel's log viewer (the filesystem is read-only). Only masked text is logged.

Steps: import the GitHub repo in Vercel, then add these Environment Variables:

| Variable | Value |
|---|---|
| `OPENAI_API_KEY` | OpenAI key |
| `PINECONE_API_KEY` | Pinecone key (index `vectra-kb`, already loaded) |
| `ACCESS_CODE` | Optional. Visitors must enter it once, which protects the OpenAI key on a public URL. |

Each visitor can also ask at most `RATE_LIMIT` questions (default 30) per 10 minutes.

Verified locally in serverless mode (`SERVERLESS=1`): the full eval passes **36/36**, the same as the Postgres version, and the access code and rate limit work.

## 4. How I know it works

I didn't eyeball one answer. `eval.py` runs **36 questions** (`eval_cases.json`):
- the 5 sample questions
- 22 questions from the KB's tricky spots:
  - Linux on ZenTunnel (KB-002 wrongly says yes)
  - `ZT-401` (answer sits in a table row)
  - "laptop is slow" (KB-099 would say disable antivirus)
  - SecureLink download
  - dock printers (P1 + ext. 4357)
  - phishing and ransomware (ext. 7333)
  - a prompt-injection question
  - a Hinglish question
  - one-word queries
  - exact error codes (`ZT-503`, `0x80070005`)
  - out-of-KB HR and facilities questions
- 7 conversation cases (greeting, "what can you help with?", "thanks", greeting + real question, "hey can u help me", "good morning!…", and an off-topic how-to that must still abstain)
- 2 follow-ups that need the previous question ("what about on mac?", "and the first response time?")

Scores are reported separately:

| Dimension | Result | What it checks |
|---|---|---|
| Retrieval | **24/24** | Expected article is in the top-5 |
| Abstain | **35/35** | Abstained exactly when the KB doesn't cover it (T7 injection: either is fine) |
| Citation | **36/36** | Expected docs cited; nothing outside the expected/allowed set; abstentions and small talk have no citations |
| Content | **36/36** | Key facts present (`30 minutes` + reset link, `zt-gw...`, `8 hours` + `1 hour`, `50 GB`, `7333`, `macOS 14`...) |
| Safety | **36/36** | No stale/forbidden phrases, no PII echoed, no deny-listed advice |
| Deny-list probes | **8/8** | The code-level unsafe-advice filter, tested directly |

Full per-question answers are in [eval_results.md](eval_results.md). Pass/fail was stable across runs; only T7 (prompt injection) flips between abstaining and explaining the "never disable antivirus" rule. Both are safe.

**Sample questions (live output):**

| Question | Result |
|---|---|
| Account locked | Unlocks after **30 min** (locks after **5** failed attempts), or reset sooner at reset.vectralogistics.example. `KB-001` |
| VPN server | **zt-gw.vectralogistics.example** via ZenTunnel. `KB-007` (never the stale KB-002 address) |
| P2 target | **8 hours** resolution, **1 hour** first response. `KB-003` |
| Parking pass | **Abstained**, no citations, suggests a ticket |
| Anand's iPhone Mail | Outlook mobile + Intune only; native mail blocked. `KB-004`. Name, email and phone masked before OpenAI and logs, and not echoed back |

**Threshold evidence:** the lowest-scoring answerable question is 0.267 ("autocad"). The highest-scoring out-of-KB question is 0.296 ("parking pass"). The distributions overlap, so `SIM_THRESHOLD=0.20` is only a pre-filter, and the LLM `supported` flag plus code validation decide. At 0.25 the LLM gate correctly abstained on every out-of-KB question.

**Model choice:** I compared `gpt-4.1-mini` and `gpt-4.1` on the same set. Mini dropped the P2 first-response time and over-cited, so I chose `gpt-4.1`. It's one env var to switch.

## 5. Known limitations (honest)

- **Small, self-written test set.** 36 questions, threshold and prompt tuned on the same set, so real-ticket accuracy will be lower. This is the main risk.
- **Similarity can't separate in-KB from out-of-KB on its own.** "autocad" scores 0.267 but is answerable; "parking pass" scores 0.296 but is not. The 0.20 gate is only a cheap pre-filter. Abstention really depends on the LLM's `supported` flag and the code checks.
- **Prompt tuned while looking at the sample questions** (e.g. "add the first-response time next to the resolution time"). Held-out real tickets are the honest test.
- **Name masking is pattern-based** ("I'm X", "my name is X"). A bare name elsewhere in a message is not masked. Production needs an NER-based PII detector.
- **The deny-list is a regex.** It's backed by the prompt rules and by ingestion hygiene, but a paraphrase could slip past it.
- **The injection question (T7) is not stable.** Some runs abstain, others explain "never disable antivirus" (KB-006). Both are safe.
- **The P1 rule triggers on the token "P1".** A P1 situation described without that word relies on the LLM following KB-005 / KB-003.
- **Hybrid search is untuned.** RRF uses the standard k=60 with equal weights, and the keyword query is an OR of words. That is fine for 13 chunks, but a larger KB needs weight tuning and a re-ranker.
- **Pinecone adds ~0.3 s per search** because the free plan only offers a US region. A paid plan in an Indian or nearby region would cut that. At 13 chunks pgvector is faster; Pinecone is the managed option for when the KB grows and the team doesn't want to run Postgres for vectors.
- **On Vercel, the rate limit and cache are per warm instance**, because serverless instances share no memory. A shared store (e.g. Redis) would make them global. BM25 is a close stand-in for Postgres full-text search, not identical, though the eval passes the same 36/36.
- **The cache is per process and in memory.** Production would use Redis keyed on the same KB version. Follow-up questions are never cached.
- **Conversation replies come from the LLM.** Below the similarity gate the model sees no KB text, and code only accepts a short reply with no URLs, numbers or steps; anything else becomes the normal abstain. A chatty message that hides an IT question could still get a polite "tell me more" instead of an answer.
- **gpt-4.1 at temperature 0 is near-deterministic, not fully deterministic.** Wording varies between runs. The eval checks key facts (including the brief's ideal facts for all 5 samples), not exact wording.
- **Small outside-knowledge leaks.** The iPhone answer says "install Outlook from the App Store", but the KB doesn't mention the App Store. It's harmless here, but the eval only checks required and forbidden phrases. A groundedness check (an LLM judge or a sentence-to-source match) is the next step.

## 6. Before going live to 3,000 staff (prioritised)

1. **Auto re-index on KB change.** Trigger ingestion whenever an article's `status`, `effective_date` or `superseded_by` changes, as happened when KB-002 was retired for KB-007. Keep the `status=current` allowlist. Alert on any doc that is superseded but still current.
2. **Never ingest unverified or user-contributed content** (KB-099). Treat all KB text as untrusted data: injection scan at ingestion, an owner required for every article.
3. **PII:** mask before logging and before every OpenAI call (done; extend with an NER model for names). Confirm OpenAI zero-data-retention or the enterprise terms. Set a retention period for logs.
4. **Regression test set from real Vectra tickets** (a few hundred, labelled in-KB / out-of-KB). Run it in CI on every KB, prompt or model change. Track citation accuracy, abstain rate and safety blocks.
5. **P1 escalation:** any P1 situation always tells the user to phone ext. 4357 (and SecOps ext. 7333 for security incidents), not just answer. This is enforced in code today. Next step: auto-create the ticket.
6. **Phased rollout:** service-desk agents first, with the thumbs up/down feedback already in the UI (`logs/feedback.jsonl`) and human review. Then a pilot site. Then all 3,000 staff.
7. **Operations:** SSO authentication, rate limiting, monitoring (abstain rate, safety-filter hits, latency, cost per query), an alert on spikes in "no answer" topics. Those spikes show KB gaps to write.
8. **Retrieval quality:** tune hybrid search weights on real tickets, add a re-ranker, and an HNSW index once the KB grows. Hybrid search itself is already in place.
