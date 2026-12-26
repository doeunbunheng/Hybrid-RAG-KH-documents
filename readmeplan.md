# 5-Day Build Plan: Frontend, Backend, and Docker Compose

**Repository:** https://github.com/doeunbunheng/Hybrid-RAG-KH-documents  
**Timeline:** 5 days starting today, Day 1 = Sat 26 Dec 2026 through Day 5 = Wed 30 Dec 2026.  
**Team assumption:** 4-person team. If the team is smaller, merge QA into Backend/Frontend; if larger, add a dedicated evaluation-dashboard developer.

## 1. Goal and Scope

Replace the current Streamlit-only demo with a deployable full-stack application while preserving the existing Python retrieval, answer generation, and saved evaluation results.

### In scope

- React + Vite + TypeScript frontend with Khmer question input, method selector, answer display, citations, and saved evaluation dashboard.
- FastAPI backend wrapping the existing `src/retrieve.py` and `src/answer.py` modules.
- Docker Compose stack with frontend, backend, and Ollama services.
- Configurable Ollama URL, model names, cache paths, and CORS.
- Healthchecks, persistent model/embedding volumes, and clean-start instructions.
- Regression verification for the existing frozen benchmark and independent teacher-plan split.

### Out of scope for this sprint

- Milvus, PostgreSQL, Redis, or Kubernetes.
- Changing the existing Streamlit app or replacing the frozen benchmark.
- New model training or retrieval algorithm changes.
- Public production hosting and authentication.

### Files that must not be edited

- `evaluation/comparison-questions.jsonl`
- `evaluation/heldout-questions.jsonl`
- `data/pilot/heldout-ocr-passages.jsonl`
- `evaluation/results/final-comparison.json`
- Existing saved regression reports and the frozen 24-passage/50-question split.

## 2. Target Architecture

```text
Browser
  |
  v
frontend (React + Vite + TypeScript, served by Nginx on :8080)
  |  /api/* proxy
  v
backend (FastAPI on :8000)
  |-- wraps src/retrieve.py and src/answer.py
  |-- serves saved evaluation results
  |-- calls Ollama at http://ollama:11434
  v
ollama container
  |-- bge-m3
  |-- gemma4:e2b
  |-- optional qwen2.5:3b
```

The existing Streamlit app and evaluation dashboard remain available during the migration. The new stack is built alongside them and becomes the primary demo after acceptance.

## 3. Target Repository Layout

```text
backend/
├── Dockerfile
├── requirements.txt
└── app/
    ├── main.py
    ├── settings.py
    ├── schemas.py
    └── services/
        ├── rag.py
        └── evaluation.py

frontend/
├── Dockerfile
├── nginx.conf
├── package.json
└── src/
    ├── App.tsx
    ├── api/client.ts
    ├── components/
    │   ├── AskForm.tsx
    │   ├── AnswerCard.tsx
    │   ├── CitationList.tsx
    │   └── MetricsTable.tsx
    └── pages/
        ├── AskPage.tsx
        └── EvaluationPage.tsx

docker-compose.yml
docker-compose.gpu.yml
.env.example
.dockerignore
readmeplan.md
```

## 4. API Contract

Agree on this contract before frontend and backend work in parallel.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Backend and Ollama availability |
| `POST /api/v1/ask` | Ask a Khmer question using the selected retrieval method |
| `POST /api/v1/retrieve` | Return ranked passages only |
| `GET /api/v1/evaluation/summary` | Return metrics from saved evaluation JSON files |
| `GET /api/v1/evaluation/questions/{dataset}` | Optional: review saved per-question results |

### `POST /api/v1/ask`

Request:

```json
{
  "question": "តើកំណែទម្រង់ទី៥ ផ្តោតលើការងារអ្វី?",
  "method": "hybrid",
  "top_k": 2
}
```

Response:

```json
{
  "answer": "ការងារអធិការកិច្ច។",
  "abstained": false,
  "method": "hybrid",
  "model": "gemma4:e2b",
  "citations": [
    {
      "passage_id": "pilot-005",
      "document_id": "education-strategic-plan",
      "document_title": "Education Strategic Plan 2024–2028",
      "pdf_page": 12,
      "source_url": "https://...",
      "text": "..."
    }
  ],
  "retrieved_passage_ids": ["pilot-005"],
  "latency_ms": 420
}
```

API behavior:

- Blank question: `422` with validation details.
- Ollama unavailable: `503` with a clear error message.
- Unsupported question: `200` with `abstained: true` and the Khmer abstention text.
- Never expose raw exceptions or local file paths in API responses.
- Keep response field names stable so frontend mocks and tests remain valid.

### Backend configuration

Move runtime settings into environment variables with local-development defaults:

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
LLM_MODEL=gemma4:e2b
EMBED_MODEL=bge-m3
TOP_K=2
CORS_ORIGINS=http://localhost:5173,http://localhost:8080
EMBEDDING_CACHE_DIR=data/processed/bge-m3
RERANKER_CACHE_DIR=data/processed/bge-reranker
```

`src/retrieve.py` and `src/answer.py` currently use local Ollama URLs directly; update them to accept configuration without breaking existing CLI defaults.

## 5. Docker Compose Specification

### Services

| Service | Build/image | Port | Notes |
|---|---|---:|---|
| `frontend` | `frontend/Dockerfile` (Node build then Nginx) | `8080:80` | Proxies `/api` to `backend:8000` |
| `backend` | `backend/Dockerfile` (Python slim + Uvicorn) | `8000:8000` optional | Contains reviewed JSONL data and saved evaluation results |
| `ollama` | `ollama/ollama` | `11434:11434` optional | Internal network by default; persistent model volume |
| `ollama-init` | `ollama/ollama` one-shot | none | Waits for Ollama and pulls required models |

### Volumes

- `ollama_data:/root/.ollama`
- `embedding_cache:/app/data/processed/bge-m3`
- `reranker_cache:/app/data/processed/bge-reranker`

### Compose requirements

- `backend` depends on `ollama` being healthy.
- `ollama-init` uses the same model volume and pulls `bge-m3` and `gemma4:e2b`; `qwen2.5:3b` is optional for baseline comparison.
- Set `OLLAMA_HOST` inside `ollama-init` so the CLI reaches the `ollama` service.
- Add healthchecks for `backend` and `ollama`; use `restart: unless-stopped` for long-running services.
- Add `docker-compose.gpu.yml` as an optional override for NVIDIA GPU environments; CPU is the default.
- Keep `ollama` internal unless debugging; document `docker compose logs` and health commands.
- Remove model-cache volumes explicitly with `docker compose down -v` only when a full reset is intended.

## 6. Team Roles

| Role | Suggested owner | Main responsibility |
|---|---|---|
| M1 — Backend/RAG | `@backend` | FastAPI, reusable retrieval/generation service, validation, API tests |
| M2 — Frontend | `@frontend` | React/Vite UI, Khmer UX, answer/citations, evaluation dashboard |
| M3 — DevOps/Docker | `@devops` | Dockerfiles, Compose, Ollama, volumes, Nginx, healthchecks |
| M4 — QA/Data | `@qa` | Baseline/regression tests, frozen-data protection, E2E checks, documentation |

Replace the role placeholders with teammate names before sharing the plan.

## 7. Immediate Start Plan (First 15 Minutes)

1. Confirm PR #3 (`bunheng` into `main`) is merged and everyone pulls the latest `main`.
2. Create working branches:
   - `feat/backend-api`
   - `feat/frontend-app`
   - `feat/docker-compose`
   - `test/fullstack-qa`
3. M1 posts the final API response examples in the team chat.
4. M2 starts frontend screens using mock JSON; do not wait for backend.
5. M3 starts Dockerfiles and Compose scaffolding; do not wait for finished backend.
6. M4 runs the baseline validation and test suite, then shares the initial QA report.

## 8. Five-Day Timeline

### Day 1 — Today, Sat 26 Dec: Foundation and contracts

| Role | Tasks | Deliverable |
|---|---|---|
| M1 Backend | Scaffold FastAPI; add `/health`; define Pydantic schemas; start wrapping existing retrieval/answer functions; add environment settings; create backend requirements | API runs locally; Swagger available at `/docs` |
| M2 Frontend | Scaffold React + Vite + TypeScript; build Ask page layout, question form, method selector, answer card, and mock citation list | Frontend renders with mock response |
| M3 DevOps | Create backend/frontend Dockerfiles; add Ollama service and named volumes; create Compose skeleton, `.env.example`, and `.dockerignore`; validate with `docker compose config` | Compose config is valid |
| M4 QA | Run baseline checks (`validate_dataset.py`, unit tests, `compileall`); write acceptance checklist; inspect saved evaluation JSON schema; confirm frozen files untouched | Baseline report and test checklist shared |

**End-of-day checkpoint:** `/health` responds; React mock UI runs; Compose config validates; team agrees API contract.

### Day 2 — Tomorrow, Sun 27 Dec: End-to-end Ask flow

| Role | Tasks | Deliverable |
|---|---|---|
| M1 Backend | Implement real `/api/v1/retrieve` and `/api/v1/ask`; wire lexical/BGE/hybrid methods; expand citations; handle abstention, validation, and Ollama errors; add mocked API tests | Real API works locally with Ollama |
| M2 Frontend | Connect real API; add loading, error, empty, and abstention states; citation accordion with page/source link; Khmer labels and responsive layout | User can ask a question and inspect citations |
| M3 DevOps | Complete multi-stage Dockerfiles; add healthchecks and startup ordering; persist embedding/reranker/model caches; run backend container with Ollama | Backend container is healthy through Compose |
| M4 QA | Test answerable/unsupported questions; check page numbers and source links; verify invalid-input behavior; compare against existing Streamlit behavior | QA report with defects logged |

**End-of-day checkpoint:** Ask **តើកំណែទម្រង់ទី៥ ផ្តោតលើការងារអ្វី?** through the frontend and see an answer with a PDF page 12 citation.

### Day 3 — Mon 28 Dec: Evaluation dashboard and full Compose integration

| Role | Tasks | Deliverable |
|---|---|---|
| M1 Backend | Add `/api/v1/evaluation/summary`; safely read frozen and teacher-plan result JSON; optionally add per-question review endpoint; ensure no model call is needed for evaluation views | Evaluation data served by API |
| M2 Frontend | Add `/evaluation` page with retrieval metrics, answer-pipeline metrics, question-type counts, and saved-report review; mobile check | Dashboard numbers match saved JSON |
| M3 DevOps | Add Nginx `/api` proxy; configure CORS; mount caches; add optional GPU override; add model-pull init service; test frontend → Nginx → backend | All three services communicate in Compose |
| M4 QA | Run integration checks across all methods; compare dashboard numbers with source JSON; test model-pull behavior and memory/CPU limits | Integration checklist updated |

**End-of-day checkpoint:** `docker compose up --build` starts frontend, backend, and Ollama; Ask and Evaluation pages work.

### Day 4 — Tue 29 Dec: Hardening and clean-machine verification

| Role | Tasks | Deliverable |
|---|---|---|
| M1 Backend | Fix E2E bugs; add request timeouts, input size limits, structured logging, and graceful Ollama-down responses; rerun API tests | Stable API behavior |
| M2 Frontend | Polish loading/error/empty states, accessibility, Khmer typography, source/about modal, and final responsive layout | Demo-ready UI |
| M3 DevOps | Clean rebuild test: `docker compose down -v`, then `docker compose up --build -d`; verify initialization, healthchecks, volumes, and restart policies; document commands | Reproducible clean setup |
| M4 QA | Run full regression: dataset validation, all tests, `compileall`, and fresh teacher-plan check using `--output` so saved reports are not overwritten; verify frozen files unchanged | Release-candidate QA sign-off |

**End-of-day checkpoint:** Clean-volume Compose rebuild works and the regression suite passes.

### Day 5 — Wed 30 Dec: Release, documentation, and final presentation

| Role | Tasks | Deliverable |
|---|---|---|
| M1 Backend | Final bug fixes only; update README sections for backend, API, environment, and troubleshooting | Backend documentation complete |
| M2 Frontend | Final demo flows, screenshots, and browser checks for Khmer text and citation display | Final UI demo ready |
| M3 DevOps | Final Compose runbook, GPU/CPU instructions, backup/reset notes, and release tag | Reproducible Compose release |
| M4 QA | Final acceptance checklist, smoke tests, security check, and artifact collection | Signed-off QA results |
| Team | 30-minute demo rehearsal; merge final fix PRs; freeze new feature requests | Final release and presentation |

**End-of-day checkpoint:** Final stack is merged, tagged, documented, and demonstrated end to end.

## 9. Acceptance Checklist / Definition of Done

- [ ] `git clone` + `.env` setup + `docker compose up --build -d` starts the stack.
- [ ] Frontend is available at `http://localhost:8080`.
- [ ] `GET /health` reports backend and Ollama status.
- [ ] Asking the page-12 reform question returns a Khmer answer with page 12 citation.
- [ ] Unsupported questions return the Khmer abstention response.
- [ ] `lexical`, `bge-ollama`, `hybrid`, and `hybrid-rerank` methods work through the API.
- [ ] `/evaluation` matches saved frozen and teacher-plan metrics.
- [ ] Blank input returns `422`; Ollama outage returns friendly `503`.
- [ ] `evaluation/validate_dataset.py` passes both splits.
- [ ] Existing unit tests plus new backend tests pass.
- [ ] `python -m compileall app.py src evaluation` passes.
- [ ] Frozen datasets and reports are unchanged.
- [ ] README includes local, Docker, GPU, reset, and troubleshooting instructions.
- [ ] No PDFs, `.venv`, model weights, or secrets are committed or unnecessarily copied into images.

## 10. Testing Commands

Run from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe evaluation\validate_dataset.py
.\.venv\Scripts\python.exe -m unittest discover -s evaluation
.\.venv\Scripts\python.exe -m compileall -q app.py src evaluation
```

Existing baseline expected results:

- Validation prints `24 frozen passages, 50 questions` and `16 teacher-plan passages, 20 questions`.
- Offline test suite currently passes 27 tests (new API/E2E tests will increase this).
- Compile check exits successfully.

With Ollama running and `bge-m3`, `gemma4:e2b`, and optionally `qwen2.5:3b` installed:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m streamlit run evaluation\dashboard.py
.\.venv\Scripts\python.exe evaluation\teacher_plan_comparison.py --answers --output teacher-plan-check.json
```

Do not overwrite `evaluation/results/teacher-plan-fresh.json` during verification.

## 11. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Ollama models take a long time to download on first start | Use persistent `ollama_data` volume; document first-run wait; cache images in team environment |
| Gemma generation is slow on CPU | Keep model configurable; test one question at a time; provide GPU override; keep Qwen fallback |
| Reranker or embeddings download inside container | Mount persistent cache volumes and document first-run behavior |
| Frontend/backend contract drift | Freeze the schema on Day 1; use mock JSON and shared examples |
| Accidental modification of frozen benchmark files | M4 reviews diffs before merge; add a checklist item to PR template |
| Docker Compose works on one laptop only | Day 4 clean-volume rebuild test on a second machine/account if possible |
| Scope creep from Milvus/PostgreSQL/auth | Explicitly out of scope for this 5-day sprint; record as future work |

## 12. Daily Ritual

- **Morning (15 min):** each owner states yesterday’s progress, today’s task, blockers.
- **Midday (10 min):** API/UI contract sync between M1 and M2.
- **End of day (15 min):** demo the checkpoint, update task board, log defects.
- One PR per feature branch; at least one teammate review before merge.
