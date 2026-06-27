"""
Data-preservation tests.

The instruction is explicit: do not lose information from OCR or extracted JSON.
The original extraction (four-key fields, OCR confidence, extraction confidence,
source_text, low-confidence fields, unmapped fields, validation flags, raw OCR)
must survive end-to-end. A *simpler* normalized payload may be derived for
fraud/policy, but it must not destroy or flatten the original.
"""
from __future__ import annotations

import api.routers.claims as claims
from tests.conftest import field, doc_spec, upload_files, wait_for_pipeline


RICH_EXTRACTION = {
    "document_type": "DeathCertificate",
    "ocr_confidence": 88.5,
    "Deceased": {
        "Name": field("Late Shri Hari Nagpal", ocr_confidence=88.5, extraction_confidence=0.91,
                      source_text="Name: Late Shri Hari Nagpal"),
        "DateOfDeath": field("01/01/2024", ocr_confidence=72.0, extraction_confidence=0.6),  # low confidence
    },
    "Registration": {"RegistrationNumber": field("DR-2024-001")},
    "LowConfidenceFields": ["Deceased.DateOfDeath"],
    "UnmappedFields": [
        {"key": "IssuingAuthority", "value": "Municipal Corp",
         "ocr_confidence": 80, "extraction_confidence": 0.7, "source_text": "Issued by Municipal Corp"}
    ],
    "validation_flags": ["SOME_FLAG"],
}


def test_pipeline_preserves_full_original_extraction(client):
    """OCR→extraction→validation→storage must keep the ORIGINAL extracted JSON intact."""
    files, data = upload_files([
        ("DEATH_CERTIFICATE", "death.json", doc_spec(RICH_EXTRACTION, ocr_text="DEATH CERTIFICATE Late Shri Hari Nagpal")),
    ])
    batch_id = client.post("/v1/claims/pipeline/start", files=files, data=data).json()["batch_id"]
    final = wait_for_pipeline(client, batch_id)

    doc = final["docs"][0]
    extracted = doc["result"]["extracted_data"]

    # four-key field objects preserved verbatim
    assert extracted["Deceased"]["Name"]["value"] == "Late Shri Hari Nagpal"
    assert extracted["Deceased"]["Name"]["ocr_confidence"] == 88.5
    assert extracted["Deceased"]["Name"]["extraction_confidence"] == 0.91
    assert extracted["Deceased"]["Name"]["source_text"] == "Name: Late Shri Hari Nagpal"

    # low-confidence + unmapped + validation flags all preserved (not flattened away)
    assert extracted["LowConfidenceFields"] == ["Deceased.DateOfDeath"]
    assert extracted["UnmappedFields"][0]["key"] == "IssuingAuthority"
    assert extracted["validation_flags"] == ["SOME_FLAG"]

    # raw OCR text preserved at page level
    assert doc["result"]["pages"][0]["raw_text"].startswith("DEATH CERTIFICATE")


def test_next_step_payload_keeps_four_key_structure_and_raw_ocr(make_batch):
    """The derived next_step payload keeps the four-key field objects and raw OCR text."""
    batch = make_batch([
        {"doc_type": "DEATH_CERTIFICATE", "extracted_data": RICH_EXTRACTION,
         "ocr_text": "DEATH CERTIFICATE Late Shri Hari Nagpal"},
    ], face_enabled=False)
    claims.recompute_pipeline_batch_locked(batch)

    nsp = batch["next_step_claim_case_payload"]
    sub = nsp["submitted_documents"][0]
    # four-key structure intact in the normalized payload
    name = sub["extracted_entities"]["Deceased"]["Name"]
    assert set(name.keys()) == {"value", "ocr_confidence", "extraction_confidence", "source_text"}
    assert name["value"] == "Late Shri Hari Nagpal"
    # raw OCR text carried into the payload
    assert "Late Shri Hari Nagpal" in sub["ocr_text"]
    # original full extraction still available on the batch doc (nothing destroyed)
    assert batch["docs"]["d0"]["result"]["extracted_data"]["LowConfidenceFields"] == ["Deceased.DateOfDeath"]


def test_ocr_confidence_scores_aggregated_in_payload(make_batch):
    batch = make_batch([
        {"doc_type": "DEATH_CERTIFICATE", "extracted_data": RICH_EXTRACTION},
    ], face_enabled=False)
    claims.recompute_pipeline_batch_locked(batch)
    nsp = batch["next_step_claim_case_payload"]
    # ocr_confidence_scores per doc_type present (a normalized 0-1 ratio)
    assert nsp["ocr_confidence_scores"]
    score = list(nsp["ocr_confidence_scores"].values())[0]
    assert 0.0 <= score <= 1.0
