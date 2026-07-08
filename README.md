# CLAIMOS AI — Autonomous Death-Claim Intelligence

> **ICICI Prudential Life** · One upload → OCR, structured extraction, cross-document
> verification, face match, a 7-agent fraud engine, policy reasoning (RAG), an
> explainable decision and a downloadable PDF report — fully automatic.

CLAIMOS turns a folder of messy claim documents (PDFs, scans, photos) into a
defensible, **explainable** settlement recommendation. A claims officer uploads
the documents once; the backend runs the entire pipeline in parallel worker
threads and the dashboard streams every stage live — ending in an IRDAI-style
**Explainability Report (PDF)**.

---

## ✨ Highlights

- **One-shot automation** — upload → OCR → extraction → validation → cross-doc →
  face → **fraud** → **policy** → decision, with no manual API calls in between.
- **Branded dashboard** — ICICI-Prudential palette, **light & dark** themes,
  live 8-phase pipeline, KPI gauges, evidence tables, fraud/policy verdicts.
- **Explainable PDF report** — generated server-side (reportlab) from the result.
- **Cross-document verification** — canonical field map; honorific/"Late"-prefix
  aware name matching; masked-Aadhaar last-4 matching; *missing ≠ mismatch*.
- **Graceful failure everywhere** — missing OCR/face/Ollama/keys never crash the
  pipeline; they surface as explicit, debuggable states.
- **62 connection tests** proving every stage-to-stage handoff (offline, no keys).

---

## 🧠 The pipeline (planned 8 phases → what's implemented)

```
Phase 1  Claim Intake            upload · dedup · registration            [done] implemented
Phase 2  Document Intelligence   RapidOCR/Tesseract/Nanonets · classify   [done] implemented
         Structured Extraction   HuggingFace->OpenAI · 4-key JSON fields  [done] implemented
Phase 3  Verification            validation rules · cross-document map     [done] implemented
         Face Verification       claimant photo vs photo-ID (DeepFace)     [done] implemented*
Phase 4  Fraud & Risk            7 agents — rings, early-claim, non-disc.  [done] implemented
Phase 5  Policy Reasoning (RAG)  clause retrieval · waiting period         [done] implemented**
Phase 6  Autonomous Decision     APPROVE / PARTIAL / REJECT / ESCALATE     [done] implemented
Phase 8  Audit & Explainability  audit log · Explainability Report (PDF)   [done] implemented
```
`*` Face needs `deepface` (optional; degrades to manual review).
`**` Policy needs Ollama + a FAISS index (see [Deployment](#-full-pipeline-deployment)).

Trust-governance and graceful-failure are cross-cutting: every external call is
`retry -> fallback -> reduced confidence -> escalate`.

---

## 🏗️ Architecture (real runtime)

```
frontend/ (React + Vite + Tailwind)                 api/ (FastAPI)
  POST /v1/claims/pipeline/start  ----------------> claims.py
  GET  /v1/claims/pipeline/{id}   (poll)             |- OCR > LLM > Validation worker queues
  GET  /v1/claims/pipeline/{id}/report.pdf           |- cross_document_verification (canonical map)
                                                     |- next_step_claim_case_payload (normalized)
                                                     '- auto-trigger (background thread)
                                                   fraud_bridge.py
                                                     |- fraud_pipeline/  (7-agent package)
                                                     '- policy_agent/    (LangGraph + RAG, Ollama)
```

The full backend design, data-preservation guarantees and error contracts are in
**[ARCHITECTURE_AND_RUNBOOK.md](ARCHITECTURE_AND_RUNBOOK.md)**.

---

## 📂 Project structure

```
Test_repo-/
├── api/                  # FastAPI backend (the runtime)
│   ├── main.py           #   app + router mounting
│   ├── routers/
│   │   ├── claims.py     #   upload · OCR/LLM/validation workers · cross-doc · payload · report.pdf
│   │   └── fraud_bridge.py #  normalize -> fraud -> policy (resilient, provider-aware)
│   ├── face_verification.py
│   ├── validation_rules.py
│   ├── report.py         #   Explainability Report (PDF) builder
│   └── cross_verify_field_map*.json   # canonical cross-document field maps
├── fraud_pipeline/       # 7-agent fraud intelligence (importable package)
├── policy_agent/         # LangGraph policy orchestrator + RAG (importable package)
├── frontend/             # React dashboard (light/dark, recharts, lucide, radix)
├── tests/                # 62 connection/integration tests (offline)
├── scripts/e2e_smoke.py  # manual fraud+policy smoke
├── Dockerfile · frontend/Dockerfile · docker-compose.yml
├── legacy/               # archived original design scaffold (NOT runtime)
└── NEXT_STEP/            # reference copies (NOT runtime — see REFERENCE_ONLY.md)
```

---

## 🚀 Quick start (local dev)

**Prerequisites:** Python 3.11+, Node 18+.

```bash
# 1) Backend  (lean + fast — recommended for running/testing)
pip install -r requirements-runtime.txt pytest pytest-asyncio
#   Full set incl. face verification (heavy TensorFlow):  pip install -r requirement.txt
cp .env.example .env                       # fill in keys you have (optional to start)
uvicorn api.main:app --port 8001 --reload  # -> http://127.0.0.1:8001/docs

# 2) Frontend (new terminal)
cd frontend
npm install
npm run dev                                # -> http://localhost:3000 (proxies /v1 -> :8001)
```

Open **http://localhost:3000**, upload documents, watch the pipeline run, and
download the Explainability Report. Toggle light/dark from the header.

> No keys yet? It still runs OCR -> extraction -> fraud and shows each missing
> dependency explicitly (Ollama/keys/face) instead of failing.

---

## 🐳 Full-pipeline deployment

```bash
docker compose up --build
#  frontend -> http://localhost:3000
#  backend  -> http://localhost:8001/docs
#  ollama   -> http://localhost:11434
```

To enable **policy reasoning** end-to-end (once containers are up):

```bash
# pull the local models the policy agent uses
docker compose exec ollama ollama pull llama3.2
docker compose exec ollama ollama pull nomic-embed-text

# rebuild the policy FAISS index (repo ships index.faiss but NOT index.pkl)
docker compose exec backend python -m policy_agent.rag_pipeline --build
```

To enable **face verification**, add `deepface tf-keras retina-face` to the
backend image (excluded from `requirements-runtime.txt` for fast, small builds).

---

## 🔌 Providers & environment (no hidden fallbacks)

**All three parts are configured in one `.env`** (copy from `.env.example`).
Provider decisions are **logged** and returned in result metadata.

| Part / Stage | Primary | Fallback | Key(s) |
|---|---|---|---|
| 1 · OCR | RapidOCR | Tesseract (`OCR_FALLBACK_ENABLED`) | — |
| 1 · Claim-form OCR | Nanonets | local (`NANONETS_CLAIM_FORM_FALLBACK_LOCAL`) | `NANO_OCR_APIKEY` |
| 1 · Extraction LLM | HuggingFace (`ENABLE_HUGGINGFACE`) | OpenAI (`CLOUD_FALLBACK_TO_OPENAI`) | `HF_API_KEY_1..5`, `OPENAI_API_KEY` |
| 2 · Fraud LLM | Gemini (`LLM_MODE=HYBRID`) + Ollama local | math/rule engine (`LLM_MODE=disabled`) | `GEMINI_API_KEY` |
| 3 · Policy LLM + RAG | Ollama `llama3.2` + `nomic-embed-text` | explicit error | — (local) |
| Face | DeepFace `Facenet512` | manual review | — |

Logs: `[LLM DECISION] provider=... model=...`, `[LLM FALLBACK] ...`,
`[OCR FALLBACK] from=rapidocr to=tesseract`, `[BRIDGE] claim=... stage=... provider=...`.

---

## 🔭 Key API endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/claims/pipeline/start` | Upload `files[]` + `doc_types[]`; creates a batch |
| `GET` | `/v1/claims/pipeline/{batch_id}` | Poll full batch (docs, cross-doc, face, analysis) |
| `GET` | `/v1/claims/pipeline/{batch_id}/report.pdf` | Download the Explainability Report |
| `POST` | `/v1/claims/analyze/fraud` | Run fraud only on a claim payload |
| `POST` | `/v1/claims/analyze/full` | Fraud + policy (resilient: preserves fraud if policy fails) |
| `GET` | `/health`, `/docs` | Health + Swagger |

---

## ✅ Testing

```bash
pip install pytest pytest-asyncio          # already in requirement.txt
python -m pytest tests/ -q                 # 62 tests, fully offline (fakes for OCR/LLM/Ollama/face)
```

Coverage proves every connection: upload->OCR queue, OCR->extraction->validation,
docs->cross-document verification (honorific/Late/PAN/Aadhaar/missing!=mismatch),
data-preservation, next_step->fraud->policy->analysis_result->polling, the report
PDF, and error/dependency-missing states. See the map in
[ARCHITECTURE_AND_RUNBOOK.md](ARCHITECTURE_AND_RUNBOOK.md).

---

## 🎬 Demo tips (for judges)

- **Live run:** upload a claim form + Aadhaar + PAN (+ a claimant photo) and watch
  the 8-phase rail, KPI gauges and cross-doc mismatch detection populate, then
  click **Download Explainability Report**.
- **Instant sample (dev server only):** in the browser console run
  `__claimosDemo(sampleBatch)` to render a fully-populated result without waiting.
- **Theme:** toggle light/dark from the header — both are brand-aligned.

---

## ⚠️ Known limitations

- **In-memory batch state** — a backend restart loses in-flight batches
  (persistence intentionally not added; code is structured for it).
- **Policy** requires Ollama + a complete FAISS index (`index.pkl` must be
  rebuilt) — otherwise it returns an explicit `policy_index_missing` /
  `ollama_unreachable` state and the fraud result is still shown.
- **Face** requires `deepface` (+TensorFlow); absent -> manual review.

---

## 🧰 Tech stack

FastAPI · LangGraph · LangChain · Ollama · FAISS · RapidOCR/Tesseract/Nanonets ·
HuggingFace/OpenAI · DeepFace · reportlab · React 18 · Vite · Tailwind ·
Recharts · Radix UI · lucide-react.
