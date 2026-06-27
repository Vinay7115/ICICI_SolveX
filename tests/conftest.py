"""
tests/conftest.py
─────────────────────────────────────────────────────────────────────────────
Real, executable pytest fixtures for the CLAIMOS connection / integration tests.

Design
------
The document pipeline (api/routers/claims.py) runs OCR → JSON extraction →
validation in background worker threads, then builds cross-document
verification, the next_step claim payload, and auto-triggers fraud+policy.

To prove every *connection* without depending on real OCR engines, real LLM
providers, Ollama, or face models, we install **deterministic fakes** for the
four heavy stage functions at session scope. Each uploaded "file" is a small
JSON spec describing exactly what that document should OCR/extract to, so each
test fully controls per-document behaviour through its inputs:

    {
      "ocr_text": "<raw ocr text>",
      "extracted_data": { ...four-key fields... },
      "force": null | "ocr_empty" | "ocr_fail" | "extract_fail"
               | "extract_reupload" | "validation_error"
    }

Because the fakes are pure, fast and deterministic, and every test waits for the
batch to reach a terminal state before finishing, the shared worker threads
never observe a half-drained queue or a reverted patch.
"""
from __future__ import annotations

import io
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import pytest

# Make sure auto fraud/policy analysis does not fire real Ollama during most
# tests; individual tests opt in by patching the bridge.
os.environ.setdefault("AUTO_FRAUD_ANALYSIS", "false")
os.environ.setdefault("FACE_VERIFY_STAGE1_ENABLED", "true")

import api.routers.claims as claims  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from api.main import app  # noqa: E402


# ---------------------------------------------------------------------------
# Field / document factories
# ---------------------------------------------------------------------------

def field(value: Any, ocr_confidence: float = 95.0,
          extraction_confidence: float = 0.92,
          source_text: Optional[str] = None) -> Dict[str, Any]:
    """Build a canonical four-key extraction field object."""
    return {
        "value": value,
        "ocr_confidence": ocr_confidence,
        "extraction_confidence": extraction_confidence,
        "source_text": source_text if source_text is not None else f"...{value}...",
    }


def doc_spec(extracted_data: Dict[str, Any],
             ocr_text: str = "raw ocr text",
             force: Optional[str] = None) -> bytes:
    """Serialise a per-document spec to upload bytes."""
    return json.dumps({
        "ocr_text": ocr_text,
        "extracted_data": extracted_data,
        "force": force,
    }).encode("utf-8")


def _decode_spec(file_bytes: bytes) -> Dict[str, Any]:
    try:
        return json.loads(bytes(file_bytes).decode("utf-8"))
    except Exception:
        return {"ocr_text": "", "extracted_data": {}, "force": None}


# ---------------------------------------------------------------------------
# Deterministic fakes for the four heavy stage functions
# ---------------------------------------------------------------------------

def _fake_process_document_ocr_only(file_bytes: bytes, filename: str,
                                    doc_type: str, request_id: str) -> Dict[str, Any]:
    spec = _decode_spec(file_bytes)
    if spec.get("force") == "ocr_fail":
        raise RuntimeError("FAKE_OCR_CRASH")
    pages: List[Dict[str, Any]] = []
    if spec.get("force") != "ocr_empty":
        pages = [{
            "page": 1,
            "raw_text": spec.get("ocr_text", ""),
            "engine": "fake",
            "ocr_confidence": 95.0,
        }]
    return {
        "success": True,
        "doc_type": doc_type,
        "filename": filename,
        "pages": pages,
        "global_metrics": {"total_pages": len(pages), "ocr_confidence": 95.0},
        "pipeline_metrics": {"ocr_ms": 1},
        "ocr_provider_metadata": {"engine": "fake"},
        "raw_ocr": spec.get("ocr_text", ""),
    }


def _fake_run_json_extraction_from_pages(doc_type: str, pages_result: List[Dict[str, Any]],
                                         filename: str, request_id: str,
                                         validate_output: bool = True,
                                         **kwargs) -> Dict[str, Any]:
    # The spec rides along in the page raw_text via the OCR fake; recover it from
    # the originating upload by re-reading the page text is lossy, so instead we
    # stash the spec on the first page. Simpler: the OCR fake preserved ocr_text,
    # and the test encodes extracted_data there as JSON when needed. We instead
    # look it up from the per-request registry.
    spec = _REQUEST_SPECS.get(request_id, {})
    if spec.get("force") == "extract_fail":
        raise RuntimeError("FAKE_LLM_TIMEOUT")
    if spec.get("force") == "extract_reupload":
        return {
            "success": False,
            "status": "REUPLOAD_REQUIRED",
            "doc_type": doc_type,
            "message": "Document not recognized (fake).",
            "extracted_data": None,
        }
    return {
        "success": True,
        "doc_type": doc_type,
        "extracted_data": spec.get("extracted_data", {}),
        "llm_provider": "fake",
        "llm_model": "fake-model",
        "llm_fallback_used": False,
        "llm_fallback_reason": None,
        "pipeline_metrics": {"llm_ms": 1},
    }


def _fake_validate_document(doc_type: str, extracted_data: Dict[str, Any]) -> Dict[str, Any]:
    # Honour a forced validation error encoded into the extracted data.
    if isinstance(extracted_data, dict) and extracted_data.get("__force_validation_error__"):
        return {
            "status": "REUPLOAD_REQUIRED",
            "error_type": "MISSING_CRITICAL_FIELDS",
            "missing_fields": ["DeathCertificate.Registration.RegistrationNumber"],
            "message": "Critical fields missing (fake).",
        }
    return {"status": "OK"}


# Per-request spec registry so the extraction fake can recover the doc spec.
_REQUEST_SPECS: Dict[str, Dict[str, Any]] = {}

# Wrap OCR fake to also register the spec under the request id.
def _registering_ocr(file_bytes: bytes, filename: str, doc_type: str, request_id: str) -> Dict[str, Any]:
    _REQUEST_SPECS[request_id] = _decode_spec(file_bytes)
    return _fake_process_document_ocr_only(file_bytes, filename, doc_type, request_id)


@pytest.fixture(scope="session", autouse=True)
def _install_stage_fakes():
    """Install deterministic fakes for all heavy stage functions for the session."""
    originals = {
        "process_document_ocr_only": claims.process_document_ocr_only,
        "run_json_extraction_from_pages": claims.run_json_extraction_from_pages,
        "validate_document": claims.validate_document,
    }
    claims.process_document_ocr_only = _registering_ocr
    claims.run_json_extraction_from_pages = _fake_run_json_extraction_from_pages
    claims.validate_document = _fake_validate_document
    yield
    for name, fn in originals.items():
        setattr(claims, name, fn)


@pytest.fixture(autouse=True)
def _reset_pipeline_state():
    """Clear in-memory batches and drain queues between tests."""
    _drain_all()
    claims.PIPELINE_BATCHES.clear()
    _REQUEST_SPECS.clear()
    yield
    _drain_all()
    claims.PIPELINE_BATCHES.clear()
    _REQUEST_SPECS.clear()


def _drain_all() -> None:
    for q in (claims.OCR_QUEUE, claims.LLM_QUEUE, claims.VALIDATION_QUEUE, claims.FACE_QUEUE):
        try:
            while True:
                q.get_nowait()
                q.task_done()
        except Exception:
            pass


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# Helpers exposed to tests
# ---------------------------------------------------------------------------

def upload_files(specs: List[Tuple[str, str, bytes]]):
    """specs: list of (doc_type, filename, spec_bytes) → multipart files + doc_types form.

    httpx multipart needs raw bytes (not BytesIO) and repeated form fields are
    sent as a list value under the single ``doc_types`` key.
    """
    files = [("files", (fname, b, "application/octet-stream")) for (_, fname, b) in specs]
    data = {"doc_types": [dtype for (dtype, _, _) in specs]}
    return files, data


def wait_for_pipeline(client: TestClient, batch_id: str,
                      timeout: float = 12.0, require_analysis: bool = False) -> Dict[str, Any]:
    """Poll the batch until docs are terminal (and optionally analysis done)."""
    deadline = time.time() + timeout
    last: Dict[str, Any] = {}
    while time.time() < deadline:
        resp = client.get(f"/v1/claims/pipeline/{batch_id}")
        last = resp.json()
        status_done = last.get("status") == "completed"
        face = last.get("face_verification") or {}
        face_done = (not face.get("enabled")) or claims.is_face_status_terminal(face.get("status"))
        analysis = last.get("analysis_result")
        analysis_done = (not require_analysis) or (
            isinstance(analysis, dict) and analysis.get("status") in {"completed", "error"}
        )
        if status_done and face_done and analysis_done:
            return last
        time.sleep(0.05)
    return last


@pytest.fixture()
def make_batch():
    """
    Factory that builds a completed in-memory batch directly (no threads) for
    unit-testing recompute/cross-doc/next_step/auto-trigger connections.
    """
    def _make(docs: List[Dict[str, Any]], *, batch_id: str = "TESTBATCH",
              face_enabled: bool = False, face_status: str = "skipped") -> Dict[str, Any]:
        doc_map: Dict[str, Any] = {}
        for i, d in enumerate(docs):
            did = d.get("doc_id") or f"d{i}"
            doc_map[did] = {
                "doc_id": did,
                "request_id": did[:6],
                "doc_type": d["doc_type"],
                "filename": d.get("filename", f"{did}.png"),
                "status": d.get("status", "success"),
                "stage": "done",
                "result": {
                    "success": d.get("status", "success") == "success",
                    "doc_type": d["doc_type"],
                    "extracted_data": d.get("extracted_data", {}),
                    "pages": [{"raw_text": d.get("ocr_text", f"raw ocr {did}")}],
                    "global_metrics": {"total_pages": 1},
                },
                "errorMsg": d.get("errorMsg"),
                "created_at": 0, "updated_at": 0, "completed_at": 0,
            }
        batch = {
            "batch_id": batch_id, "status": "processing",
            "created_at": 0, "updated_at": 0, "workers": {}, "counts": {},
            "docs": doc_map,
            "face_verification": {
                "enabled": face_enabled,
                "status": face_status,
                "decision": "MANUAL_REVIEW" if face_enabled else "NOT_APPLICABLE",
            },
        }
        claims.PIPELINE_BATCHES[batch_id] = batch
        return batch
    return _make
