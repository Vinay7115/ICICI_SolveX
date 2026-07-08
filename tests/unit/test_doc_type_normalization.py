"""
Doc-type intake normalization tests (Swagger CSV, aliases, stage routing).

These guard the upload entrypoint's tolerance for messy client input, which the
instruction calls out explicitly (Swagger sends doc_types as CSV; clients send
PascalCase / spaced variants).
"""
from __future__ import annotations

import api.routers.claims as claims


def test_csv_doc_types_are_split():
    out = claims.normalize_doc_type_list(["DEATH_CERTIFICATE,AADHAAR_CARD,PAN_CARD"])
    assert out == ["DEATH_CERTIFICATE", "AADHAAR_CARD", "PAN_CARD"]


def test_mixed_list_and_csv():
    out = claims.normalize_doc_type_list(["DEATH_CERTIFICATE", "AADHAAR_CARD,PAN_CARD"])
    assert out == ["DEATH_CERTIFICATE", "AADHAAR_CARD", "PAN_CARD"]


def test_pascalcase_alias_canonicalized():
    assert claims.canonicalize_doc_type("DeathCertificate") == "DEATH_CERTIFICATE"
    assert claims.canonicalize_doc_type("AadhaarCard") == "AADHAAR_CARD"
    assert claims.canonicalize_doc_type("PANCard") == "PAN_CARD"
    assert claims.canonicalize_doc_type("ElectronicPayoutModeApplication") == "PAYOUT_MANDATE_FORM"
    assert claims.canonicalize_doc_type("PayoutMandateForm") == "PAYOUT_MANDATE_FORM"


def test_spacing_and_case_tolerated():
    assert claims.canonicalize_doc_type("  death certificate ") == "DEATH_CERTIFICATE"
    assert claims.canonicalize_doc_type("aadhaar card") == "AADHAAR_CARD"


def test_stage_classification():
    assert claims.is_stage1_internal_doc_type("AADHAAR_CARD") is True
    assert claims.is_stage1_internal_doc_type("PAYOUT_MANDATE_FORM") is True
    assert claims.is_stage1_internal_doc_type("FIR") is False
    assert claims.is_stage2_internal_doc_type("FIR") is True
    assert claims.is_stage2_internal_doc_type("AADHAAR_CARD") is False


def test_unknown_doc_type_preserved_not_crashing():
    # Unknown types should pass through (canonicalized form) without raising.
    result = claims.canonicalize_doc_type("SOME_NEW_DOC")
    assert isinstance(result, str) and result
