# CLAIMOS AI — Architecture & Runbook

This document describes the **end-to-end runtime**, how the stages connect, the
provider/dependency strategy, how to run it live, and the known limitations. It
reflects the structure/integration cleanup: the proven business logic (OCR, JSON
extraction, validation, cross-document verification, face verification, fraud,
policy) is **unchanged**; the wiring around it was cleaned and tested.

---

## 1. End-to-end flow

A user uploads documents once. The backend then runs the full chain automatically:

```
POST /v1/claims/pipeline/start  (files + doc_types)
   │
   ├─► batch created (in-memory)  ──►  OCR_QUEUE
   │
   ▼  (background worker threads, independent stages)
 OCR worker ──ocr_result──► LLM_QUEUE
   │
 LLM worker ──extracted_data──► VALIDATION_QUEUE
   │
 Validation worker ──► doc.status = success | validation_error | failed
   │
   ▼  (recompute_pipeline_batch_locked, on every doc update)
 cross-document verification (stage1 + stage2, canonical map driven)
 next_step_claim_case_payload (normalized, original JSON preserved)
   │
   ▼  when ALL docs terminal AND face verification ready AND AUTO_FRAUD_ANALYSIS
 _run_fraud_and_policy_background  (daemon thread)
   │
   └─► api/routers/fraud_bridge.run_full_analysis_sync
          normalize → FraudPipeline (7 agents) → Policy orchestrator (LangGraph)
          │
          ▼
        batch["analysis_result"] = { fraud_result, policy_decision_report,
                                      policy_final_status, detailed_summary,
                                      audit_log, meta, [policy_error] }

GET /v1/claims/pipeline/{batch_id}  ──► full batch (polled by the frontend)
```

Face verification runs **independently** in its own worker/queue (`FACE_QUEUE`)
and never blocks document extraction.

### Key modules

| Concern | Location |
|---|---|
| App startup / router mount | `api/main.py` |
| Upload + all stage workers + queues + batch state | `api/routers/claims.py` |
| Cross-document verification + canonical map | `api/routers/claims.py`, `api/cross_verify_field_map*.json` |
| next_step normalized payload builder | `api/routers/claims.py` `_build_next_step_claim_case_payload` |
| Face verification | `api/face_verification.py` |
| Validation rules | `api/validation_rules.py` |
| Fraud ↔ Policy bridge (auto-trigger entrypoint) | `api/routers/fraud_bridge.py` |
| Fraud pipeline (7 agents) | `fraud_pipeline/` (root package) |
| Policy orchestrator (LangGraph + RAG) | `policy_agent/` (root package) |
| Frontend upload + polling + render | `frontend/src/App.tsx` |

---

## 2. What changed in the cleanup (logic preserved)

1. **NEXT_STEP removed from runtime.** Proven unreferenced (no imports, no
   `sys.path`). See `NEXT_STEP/REFERENCE_ONLY.md`. Dead commented sys.path-hack
   code removed from `claims.py`.
2. **Policy is now a real package.** `policy_agent/orchestrator.py` uses
   package-relative imports (`from .state import …`) instead of bare
   `from state import …`; the bridge imports `policy_agent.orchestrator` /
   `policy_agent.mock_data` directly — **no `sys.path.insert`, no cwd hack**.
3. **Stable imports from project root.** `fraud_pipeline` and `policy_agent`
   added to `pyproject.toml` `packages`.
4. **Resilient fraud/policy bridge.** A policy failure (Ollama down, FAISS index
   missing, model/API-key issues) **no longer discards the fraud result**. The
   fraud result is preserved and the policy failure is reported with an explicit
   category (`classify_policy_error`). Structured logs include claim id + stage +
   provider.
5. **Frontend waits for analysis.** The poll loop now waits for the background
   fraud/policy analysis to finish (bounded) and renders a Fraud & Policy section,
   handling running/completed/error/null safely.
6. **Domain fix:** `"Late"` / `"Smt"` added to name honorifics so a deceased
   written "Late Shri X" on the death certificate matches "X" on the claim form
   (previously a false cross-document mismatch).

---

## 3. Provider & dependency strategy (made visible)

Provider decisions are logged and surfaced in result metadata — no hidden
fallback. Configure via `.env` (copy from `.env.example`).

### OCR
- **Primary:** RapidOCR (`rapidocr-onnxruntime`). **Fallback:** Tesseract
  (`OCR_FALLBACK_ENABLED=true`, needs the Tesseract binary installed).
  Log: `[OCR FALLBACK] from=rapidocr to=tesseract reason=…`.
- **Claim forms:** Nanonets OCR (`NANONETS_CLAIM_FORM_OCR_ENABLED`,
  `NANONETS_CLAIM_FORM_FALLBACK_LOCAL`). Verify the claim-form path specifically —
  it requires a Nanonets API key (`NANO_OCR_APIKEY` / `NANONETS_API_KEY` /
  `NANONETS_OCR_API_KEY`).
- If RapidOCR is not installed the legacy `/ocr` endpoint returns a clear
  `500 "RapidOCR is not installed…"`; the pipeline marks the doc `failed` with the
  error rather than crashing the server.

### LLM extraction
- **Primary:** Hugging Face (`ENABLE_HUGGINGFACE=true`, `HUGGINGFACE_MODEL`,
  round-robin `HF_API_KEY_1..5`). **Fallback:** OpenAI
  (`CLOUD_FALLBACK_TO_OPENAI=true`, `FALLBACK_OPENAI_MODEL`).
  Logs: `[LLM DECISION] provider=… model=…`, `[LLM FALLBACK] provider=openai …`,
  `[LLM ROUTER] provider=none (no API key configured)`.
  Result metadata: `llm_provider`, `llm_model`, `llm_fallback_used`,
  `llm_fallback_reason`.

### Face verification
- DeepFace (`FACE_VERIFY_MODEL=Facenet512`, `FACE_VERIFY_DETECTOR_BACKEND=retinaface`).
  If `deepface` is not installed → status `dependency_missing`, decision
  `MANUAL_REVIEW`, exact import error included. **Never crashes the pipeline.**

### Policy
- **Ollama** is required: `ChatOllama` (model `POLICY_LLM_MODEL`/`LOCAL_LLM_MODEL`,
  default `llama3.2`) + `OllamaEmbeddings` (`nomic-embed-text`), plus a FAISS index
  at `policy_agent/faiss_policy_index/`. Bridge metadata exposes
  `meta.policy_provider = "ollama:<model>"`.
- Missing-dependency errors are **explicit** (`classify_policy_error`):
  `ollama_unreachable`, `policy_index_missing`, `policy_model_missing`,
  `api_key_missing`.

---

## 4. Running it

### Tests (no external services required)
```bash
pip install -r requirement.txt          # or: poetry install
python -m pytest tests/ -q
```
The connection tests fake OCR/LLM/Ollama/face, so they run fully offline.

### Backend (live)
```bash
cp .env.example .env       # fill in keys you intend to use
uvicorn api.main:app --host 127.0.0.1 --port 8001 --reload
```
- Swagger: `http://127.0.0.1:8001/docs`
- If the fraud/policy deps or `policy_agent` import fail, the bridge is disabled
  at startup (`[FRAUD BRIDGE] disabled at startup: …`) and the upload pipeline
  still runs OCR/extraction/validation.

### Frontend
```bash
cd frontend && npm install && npm run dev    # Vite dev server (proxy to :8001)
# production: npm run build  → frontend/dist
```

### Enabling a full live fraud + policy run
1. **Ollama:** install + run, then
   `ollama pull llama3.2 && ollama pull nomic-embed-text`.
2. **Policy FAISS index:** the repo ships `index.faiss` but **not** `index.pkl`
   (required by `FAISS.load_local`). Rebuild both:
   `python -m policy_agent.rag_pipeline --build` (needs Ollama embeddings).
3. **LLM keys:** set Hugging Face and/or OpenAI keys in `.env`.
4. Set `AUTO_FRAUD_ANALYSIS=true` (default).

---

## 5. Batch polling response (frontend contract)

`GET /v1/claims/pipeline/{batch_id}` returns:

```jsonc
{
  "batch_id": "...", "status": "processing|completed",
  "counts": { "total", "success", "failed", "validation_error",
              "ocr_queue", "llm_queue", "validation_queue", "face_queue" },
  "docs": [ { "doc_id", "doc_type", "status", "stage",
              "result": { "pages": [...raw OCR...],
                          "extracted_data": {...structured JSON...},
                          ...validation merged... },
              "errorMsg" } ],
  "face_verification": { "status", "decision", "review_flags",
                         "document_results": [ { "face_preview", ... } ], "error" },
  "cross_document_verification": { "decision", "overall_match_score",
                                   "field_results": [ { "field_id", "field_label",
                                     "kind", "status", "evidence": [...] } ] },
  "cross_document_verification_stage2": { ... },
  "next_step_claim_case_payload": { ...normalized, original 4-key fields preserved... },
  "analysis_result": { "status": "running|completed|error",
                       "fraud_result": {...}, "policy_decision_report": {...},
                       "policy_final_status": "...", "detailed_summary": "...",
                       "audit_log": [...], "meta": {...}, "policy_error": "...?",
                       "error": "...?" }
}
```

Per-document original extraction (four-key `{value, ocr_confidence,
extraction_confidence, source_text}`, `LowConfidenceFields`, `UnmappedFields`,
`validation_flags`, raw page OCR) is preserved under `docs[].result.extracted_data`
and `docs[].result.pages`. The `next_step_claim_case_payload` is a *derived*
normalized view for fraud/policy and intentionally simpler — it does not destroy
the original.

---

## 6. Known limitations

- **In-memory batch state.** `PIPELINE_BATCHES` is a process-local dict. A backend
  restart loses in-flight/finished batches. Persistence was intentionally **not**
  added (per brief). The code is structured to add it later (single choke point:
  `PIPELINE_BATCHES` + `recompute_pipeline_batch_locked`).
- **Policy FAISS `index.pkl` absent** in the repo → rebuild required (see §4).
- **Heavy optional deps** (RapidOCR/Tesseract, DeepFace/TensorFlow, Ollama) degrade
  gracefully with explicit errors when absent; they are not required to boot.
- **`opencv-python` vs `opencv-python-headless`:** either provides `cv2`. Headless
  is recommended for servers.

---

## 7. Test coverage map (stage connections)

`tests/` proves each handoff with fakes (offline):

| Connection | Test |
|---|---|
| upload → batch + OCR queue | `test_pipeline_e2e_connection.py::test_upload_creates_batch_and_enqueues_ocr` |
| OCR → extraction → validation → success | `…::test_full_pipeline_reaches_success_with_all_stages` |
| docs → cross-document verification | `test_cross_document_verification.py` (name/honorific/Late/PAN/Aadhaar/missing≠mismatch) |
| completed → next_step (no data loss) | `test_data_preservation.py` |
| next_step → fraud → policy → analysis_result | `test_bridge_connection.py`, `test_recompute_autotrigger.py` |
| analysis_result → polling response | `test_batch_response_shape.py` |
| face dependency-missing / skipped | `test_pipeline_e2e_connection.py` |
| doc_type CSV/alias intake | `test_doc_type_normalization.py` |
| error states (ocr crash, reupload, count mismatch, policy down) | across the above |
