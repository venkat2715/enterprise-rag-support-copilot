# Enterprise RAG + AI Support Copilot

A runnable, local-first portfolio project: a FastAPI service that ingests a
support knowledge base, answers questions with **citations** (and refuses
when it isn't confident), triages support tickets, and drafts replies that
a human must **approve** before they can be sent.

> **Honest scope note:** this is a demo/local project. It has no production
> users and no production metrics. Ticket triage is transparent rule-based
> keyword scoring (not a trained ML model), answer generation is extractive
> (assembled from retrieved source sentences, not an LLM), and the default
> embedder is a local deterministic hashing embedder. The interfaces are
> designed so each of those can be swapped for a real model/service. The
> evaluation numbers below describe the tiny bundled sample only.

## Features

- **Document ingestion + chunking** — JSON ingest (`POST /documents`) or
  `.txt`/`.md` upload (`POST /documents/upload`); paragraph-aware chunking
  with overlap (`app/chunking.py`).
- **Embeddings with a local fallback** — deterministic signed-hashing TF
  embedder, no API key or model download needed; optional
  OpenAI-compatible provider via env (`app/embeddings.py`).
- **Hybrid retrieval** — keyword (IDF-weighted overlap) + semantic
  (embedding cosine) with weighted score fusion; every hit exposes its
  keyword, semantic, and fused scores (`app/retrieval.py`).
- **Cited answers + refusal** — `POST /answer` returns an extractive answer
  with citations to source chunks, or *"I don't know…"* when retrieval
  confidence is below the threshold (`app/answering.py`).
- **Ticket triage** — category, priority, and escalation detection with
  human-readable reasons for every decision (`app/triage.py`).
- **Draft replies with human approval** — `POST /drafts` creates a grounded
  draft in `pending` state; only an admin can `approve` (optionally with
  edited text) or `reject` it. Decided drafts cannot be re-decided.
- **RBAC via API keys** — `viewer` (query/read) < `agent` (triage/drafts)
  < `admin` (ingest/approve/delete), via the `X-API-Key` header.
- **Offline evaluation** — `scripts/evaluate.py` reports recall@k,
  citation presence, and refusal accuracy on `data/eval_dataset.jsonl`.
- **Tests, Docker, CI** — pytest suite (23 tests), `Dockerfile`,
  `docker-compose.yml`, GitHub Actions workflow.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        A[Support agent UI / curl]
    end
    A -->|X-API-Key| API[FastAPI app<br/>app/main.py]
    API --> AUTH[RBAC<br/>app/auth.py]
    API --> ING[Ingestion + chunking<br/>app/chunking.py]
    ING --> EMB[Embedder<br/>local hashing / OpenAI-compatible]
    EMB --> STORE[(In-memory store<br/>docs · chunks · drafts)]
    API --> RET[Hybrid retrieval<br/>keyword + semantic fusion]
    RET --> STORE
    RET --> ANS[Answering<br/>citations + refusal]
    API --> TRI[Triage<br/>category · priority · escalation]
    TRI --> DRAFT[Draft reply<br/>pending → approved/rejected]
    RET --> DRAFT
```

See [docs/architecture.md](docs/architecture.md) for module-by-module
detail and the production migration path.

## Setup and run

Requires Python 3.11+.

```bash
cd enterprise-rag-support-copilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + pytest/httpx
cp .env.example .env                  # demo keys; edit if you like
uvicorn app.main:app --reload
```

The five sample docs in `data/sample_docs/` are loaded on startup.
Interactive API docs: http://127.0.0.1:8000/docs

With Docker:

```bash
docker compose up --build
```

Demo API keys (local only — override via env, see `.env.example`):
`admin-demo-key`, `agent-demo-key`, `viewer-demo-key`.

## API examples

Ingest a document (admin):

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "X-API-Key: admin-demo-key" -H "Content-Type: application/json" \
  -d '{"title": "VPN Setup", "content": "Install the VPN client from the IT portal, then sign in with your company email and approve the MFA prompt."}'
```

Upload a markdown file (admin):

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -H "X-API-Key: admin-demo-key" -F "file=@data/sample_docs/password-reset.md"
```

Ask a question (viewer and above) — answer includes citations:

```bash
curl -X POST http://127.0.0.1:8000/answer \
  -H "X-API-Key: viewer-demo-key" -H "Content-Type: application/json" \
  -d '{"query": "How do I reset my password?"}'
```

Ask something outside the knowledge base — it refuses instead of guessing:

```bash
curl -X POST http://127.0.0.1:8000/answer \
  -H "X-API-Key: viewer-demo-key" -H "Content-Type: application/json" \
  -d '{"query": "Who won the football match last night?"}'
# {"answer": "I don't know — ...", "citations": [], "refused": true, ...}
```

Classify a ticket (agent and above):

```bash
curl -X POST http://127.0.0.1:8000/tickets/classify \
  -H "X-API-Key: agent-demo-key" -H "Content-Type: application/json" \
  -d '{"subject": "Production down", "body": "Complete outage, all users cannot login."}'
```

Create a draft reply, then approve it (agent creates, admin approves):

```bash
curl -X POST http://127.0.0.1:8000/drafts \
  -H "X-API-Key: agent-demo-key" -H "Content-Type: application/json" \
  -d '{"subject": "Forgot password", "body": "I forgot my password and cannot sign in."}'

curl -X POST http://127.0.0.1:8000/drafts/<draft_id>/approve \
  -H "X-API-Key: admin-demo-key" -H "Content-Type: application/json" \
  -d '{"note": "Looks good"}'
```

## Tests and evaluation

```bash
python -m pytest -q        # 23 tests: ingestion, retrieval+citations,
                           # classification, approval flow, RBAC, refusal
python scripts/evaluate.py # recall@3, citation presence, refusal accuracy
```

On the bundled sample (5 docs, 11 eval queries) the evaluator currently
reports recall@3 = 9/9, citation presence = 9/9, refusal accuracy = 2/2.
That is a sanity check on a tiny hand-written set, **not** a production
quality claim.

## Design tradeoffs

- **Local hashing embedder vs. trained embeddings.** The default needs no
  key, no download, and is deterministic (reproducible tests, fully
  offline). The cost: it matches shared vocabulary only — no synonym or
  semantic generalisation. `EMBEDDING_PROVIDER=openai` switches to any
  OpenAI-compatible `/v1/embeddings` endpoint without code changes.
- **Extractive answers vs. LLM generation.** Answers are stitched from
  retrieved source sentences, so every claim is traceable to a citation and
  hallucination is structurally impossible. The cost: less fluent, no
  synthesis across sources. An LLM could be added behind
  `app/answering.py`, constrained to the same retrieved chunks.
- **Rule-based triage vs. ML classifier.** Keyword scoring is transparent
  (every decision lists matched signals), needs no labelled data, and is
  easy to tune. The cost: brittle to phrasing it hasn't seen. The
  `classify_ticket` interface is the seam for a fine-tuned model.
- **In-memory store vs. database.** Zero-setup and inspectable; state is
  lost on restart and search is a linear scan. Fine for a demo; the store
  interface maps onto Postgres+pgvector or a vector DB for scale.
- **API-key RBAC vs. real identity.** Simple role separation for a demo;
  production would use OIDC/SSO with per-user identity and audit logs.
- **Refusal threshold.** `CONFIDENCE_THRESHOLD` (default 0.12) trades
  coverage for safety: higher means more "I don't know", fewer wrong
  answers. On the sample set, answerable queries score ~0.54–0.73 and
  out-of-scope queries score ≤0.03, so the gap is wide.

## Roadmap

- Persistent store (Postgres + pgvector) and incremental re-indexing
- Real embedding model option (e.g. sentence-transformers) + reranker
- LLM answer synthesis constrained to retrieved chunks, with citation
  verification
- Trained ticket classifier once labelled tickets exist; keep rule-based
  reasons as an explanation fallback
- OIDC auth, per-tenant knowledge bases, audit log for approvals
- Feedback loop: agent edits/rejections captured as evaluation data
- Streaming responses and a small agent-facing UI

## Project layout

```
app/            FastAPI app: auth, chunking, embeddings, retrieval,
                answering, triage, store, schemas, config
data/           sample_docs/ (5 help-centre docs) + eval_dataset.jsonl
scripts/        evaluate.py — offline retrieval evaluation
tests/          pytest suite (ingestion, retrieval, triage, drafts, RBAC)
docs/           architecture.md
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```
