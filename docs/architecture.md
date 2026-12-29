# Architecture

Local demo architecture for the Enterprise RAG + AI Support Copilot.
Everything runs in one FastAPI process with in-memory state; each module
below is a seam where a production system would substitute a real service.

## Request flow

```mermaid
sequenceDiagram
    participant C as Client (agent/admin/viewer)
    participant API as FastAPI (app/main.py)
    participant Auth as RBAC (app/auth.py)
    participant Store as In-memory store
    participant Ret as Hybrid retrieval
    participant Ans as Answering / drafts

    C->>API: POST /documents (admin key)
    API->>Auth: require admin
    API->>Store: chunk + embed + store
    C->>API: POST /answer (viewer key)
    API->>Ret: keyword + semantic search
    Ret->>Store: all chunks
    Ret-->>Ans: scored chunks
    Ans-->>C: cited answer, or refusal if low confidence
    C->>API: POST /drafts (agent key)
    API->>Ans: triage + grounded draft (pending)
    C->>API: POST /drafts/{id}/approve (admin key)
    API->>Store: pending → approved (409 if already decided)
```

## Modules

| Module | Responsibility | Production substitute |
|---|---|---|
| `app/main.py` | HTTP routes, wiring, sample-doc bootstrap | Same, behind a gateway |
| `app/auth.py` | API-key → role (`viewer`/`agent`/`admin`), 401/403 | OIDC/SSO, per-user identity, audit log |
| `app/config.py` | Env-based settings, demo-key defaults | Secret manager |
| `app/chunking.py` | Paragraph-aware chunking with overlap | Structure-aware parsing (HTML/PDF), semantic chunking |
| `app/embeddings.py` | Local hashing embedder; OpenAI-compatible provider | Trained embedding model (hosted or self-hosted) |
| `app/store.py` | In-memory documents/chunks/drafts | Postgres + pgvector / Qdrant; durable draft queue |
| `app/retrieval.py` | IDF keyword + cosine semantic, weighted fusion | BM25 + ANN index, cross-encoder reranker |
| `app/answering.py` | Extractive cited answers, refusal, draft replies | LLM synthesis constrained to retrieved chunks |
| `app/triage.py` | Rule-based category/priority/escalation with reasons | Fine-tuned classifier + rules as guardrails |
| `app/schemas.py` | Pydantic request/response models | Same |
| `scripts/evaluate.py` | Recall@k, citation presence, refusal accuracy | CI quality gate on a larger labelled set |

## Key decisions

**Hybrid retrieval with inspectable scores.** Keyword overlap catches exact
terms (error codes, product names); embedding cosine catches broader term
distribution. Fusion is a fixed weighted sum (0.6 semantic / 0.4 keyword)
and every hit returns all three scores, so ranking behaviour can be
debugged without a black box. At demo scale search is a linear scan over
chunks; the scoring code is unchanged if an ANN index supplies candidates.

**Confidence-gated answering.** The top fused score is the confidence. Below
`CONFIDENCE_THRESHOLD` (default 0.12) the API returns a refusal with no
citations rather than a best-effort guess. This is the main guardrail
against confident wrong answers, and the threshold is env-tunable.

**Human approval as a state machine.** Drafts are `pending → approved |
rejected`, decided exactly once (second decision returns 409), and only by
an admin. Approval can carry edited text, which is the natural place to
capture agent corrections as future training/evaluation data. Nothing in
this service sends email; "approved" means cleared for a human/system to
send.

**Honest labelling.** Triage responses include
`method: "rule-based keyword scoring (not a trained ML model)"` and the
matched signals. The README states plainly that there are no production
users or metrics. Portfolio honesty is a feature: a reviewer can see
exactly what is real (retrieval, citations, RBAC, workflow, tests, CI) and
what is a placeholder for a model.

## Data

- `data/sample_docs/` — five hand-written help-centre articles (password
  reset, billing/refunds, SSO/SAML, API rate limits, data export), loaded
  on startup.
- `data/eval_dataset.jsonl` — 11 labelled queries (9 answerable with an
  expected source document, 2 out-of-scope that must be refused) used by
  `scripts/evaluate.py`.

## Scaling path

1. Swap `Store` for Postgres+pgvector; keep chunk/embedding shapes.
2. Move ingestion to a queue with incremental re-indexing and doc versioning.
3. Replace the hashing embedder with a trained model; re-tune the refusal
   threshold on a larger labelled eval set.
4. Add a reranker and, optionally, LLM synthesis with citation verification.
5. Replace API keys with OIDC; add per-tenant isolation and audit logging.
