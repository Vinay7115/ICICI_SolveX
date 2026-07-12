"""
pipeline_store.py
-----------------
Firestore-backed persistence layer for the OCR pipeline batch state.

WHY THIS EXISTS:
  Cloud Run is a stateless, auto-scaling environment. Storing batch state in a
  plain Python dict (PIPELINE_BATCHES) causes "Pipeline batch not found" errors
  whenever a polling request lands on a different instance from the one that
  ran POST /pipeline/start, or when the instance restarts mid-batch.

  This module replaces the in-memory dict with Firestore so that every instance
  reads and writes shared, durable state.

DESIGN DECISIONS:
  - Every pipeline batch is a single Firestore document:
      Collection: "pipeline_batches"
      Document ID: batch_id (uuid4 hex)
  - Subdocuments (docs, face_verification, etc.) are nested fields, NOT
    separate sub-collections. This keeps reads cheap (one .get() call).
  - All concurrent writes use Firestore Transactions to prevent races between
    worker threads (OCR, LLM, validation, face) that update the same batch.
  - Each document has an "expires_at" field used by a Firestore TTL policy
    to auto-delete completed batches after 7 days (free, server-side).
  - The in-memory OCR_QUEUE / LLM_QUEUE / VALIDATION_QUEUE / FACE_QUEUE
    remain unchanged — they carry heavy file bytes between threads on the
    SAME instance. Only the status/progress metadata goes into Firestore.
"""

import os
import time
import datetime
import logging
from typing import Any, Dict, Optional

from google.cloud import firestore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client initialisation
# ---------------------------------------------------------------------------
# Cloud Run: credentials are automatically provided via the service account.
# Local dev: uses `gcloud auth application-default login` — no JSON key needed.
# ---------------------------------------------------------------------------

_FIRESTORE_CLIENT: Optional[firestore.Client] = None

def _get_client() -> firestore.Client:
    """Return a shared Firestore client (lazy singleton)."""
    global _FIRESTORE_CLIENT
    if _FIRESTORE_CLIENT is None:
        project_id = os.getenv("GCP_PROJECT_ID")
        _FIRESTORE_CLIENT = firestore.Client(project=project_id)
        logger.info("[PipelineStore] Firestore client initialised project=%s", project_id)
    return _FIRESTORE_CLIENT


COLLECTION = "pipeline_batches"
TTL_DAYS   = 7  # documents older than this are auto-deleted by Firestore TTL policy


def _batch_ref(batch_id: str) -> firestore.DocumentReference:
    return _get_client().collection(COLLECTION).document(batch_id)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_batch(batch_id: str, batch_dict: Dict[str, Any]) -> None:
    """
    Persist a newly created batch to Firestore.
    Called once from POST /pipeline/start after building the initial state.
    """
    # Attach a TTL timestamp so Firestore auto-deletes after 7 days.
    expires_at = datetime.datetime.utcnow() + datetime.timedelta(days=TTL_DAYS)
    batch_dict["expires_at"] = expires_at

    _batch_ref(batch_id).set(batch_dict)
    logger.info("[PipelineStore] Batch created batch_id=%s", batch_id)


def get_batch(batch_id: str) -> Optional[Dict[str, Any]]:
    """
    Read the full batch document from Firestore.
    Returns the dict or None if not found.
    """
    doc = _batch_ref(batch_id).get()
    if not doc.exists:
        return None
    return doc.to_dict()


def update_doc_status(batch_id: str, doc_id: str, **updates) -> None:
    """
    Atomically update a single document's fields inside the batch.
    Uses a Firestore Transaction so concurrent worker threads cannot
    overwrite each other's progress.

    `updates` are the same kwargs that update_pipeline_doc() accepted, e.g.:
        status="ocr_running", stage="ocr"
        status="success", result={...}, completed_at=time.time()
    """
    client = _get_client()
    ref    = _batch_ref(batch_id)
    updates["updated_at"] = time.time()

    @firestore.transactional
    def _txn(transaction: firestore.Transaction) -> None:
        snapshot = ref.get(transaction=transaction)
        if not snapshot.exists:
            logger.warning("[PipelineStore] update_doc_status: batch not found batch_id=%s", batch_id)
            return

        data = snapshot.to_dict()
        docs: Dict[str, Any] = data.get("docs", {})

        if doc_id not in docs:
            logger.warning("[PipelineStore] update_doc_status: doc not found doc_id=%s batch_id=%s", doc_id, batch_id)
            return

        docs[doc_id].update(updates)
        docs[doc_id]["updated_at"] = time.time()

        transaction.update(ref, {
            "docs": docs,
            "updated_at": time.time(),
        })

    transaction = client.transaction()
    _txn(transaction)


def update_face_verification(batch_id: str, **updates) -> None:
    """
    Atomically update the face_verification sub-dict inside the batch.
    """
    client = _get_client()
    ref    = _batch_ref(batch_id)
    updates["updated_at"] = time.time()

    @firestore.transactional
    def _txn(transaction: firestore.Transaction) -> None:
        snapshot = ref.get(transaction=transaction)
        if not snapshot.exists:
            logger.warning("[PipelineStore] update_face_verification: batch not found batch_id=%s", batch_id)
            return

        data   = snapshot.to_dict()
        current = data.get("face_verification") or {}
        current.update(updates)
        current["updated_at"] = time.time()

        transaction.update(ref, {
            "face_verification": current,
            "updated_at": time.time(),
        })

    transaction = client.transaction()
    _txn(transaction)


def update_analysis_result(batch_id: str, analysis_result: Dict[str, Any]) -> None:
    """
    Write the fraud + policy analysis result directly to Firestore.
    Called by _run_fraud_and_policy_background() once the analysis finishes.
    No transaction needed here since this field is only ever written once.
    """
    _batch_ref(batch_id).update({
        "analysis_result": analysis_result,
        "updated_at": time.time(),
    })
    logger.info("[PipelineStore] Analysis result written batch_id=%s", batch_id)


def atomic_mark_analysis_running(batch_id: str, running_state: Dict[str, Any]) -> bool:
    """
    Atomically checks if analysis_result is None. If so, sets it to running_state
    and returns True. If it's already set (by another thread/worker), returns False.
    This guarantees the background thread is only spawned exactly once per batch.
    """
    client = _get_client()
    ref    = _batch_ref(batch_id)

    @firestore.transactional
    def _txn(transaction: firestore.Transaction) -> bool:
        snapshot = ref.get(transaction=transaction)
        if not snapshot.exists:
            return False
            
        data = snapshot.to_dict()
        if data.get("analysis_result") is not None:
            return False  # Already triggered by another thread
            
        transaction.update(ref, {
            "analysis_result": running_state,
            "updated_at": time.time(),
        })
        return True

    transaction = client.transaction()
    return _txn(transaction)

