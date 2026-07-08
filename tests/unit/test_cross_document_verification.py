"""
Cross-document verification connection + rule tests.

Covers the instruction's explicit requirements:
  • canonical field mapping drives comparison (no random look-alike matches)
  • honorific / partial-name handling
  • masked Aadhaar matching on last-4
  • PAN mismatch detection
  • "missing field is NOT the same as mismatch"
  • evidence record completeness (field_id, path, value, normalized, source_text, confidence)
"""
from __future__ import annotations

import api.routers.claims as claims


def field(v, oc=95, ec=0.92):
    return {"value": v, "ocr_confidence": oc, "extraction_confidence": ec, "source_text": f"...{v}..."}


def _recompute(make_batch, docs):
    batch = make_batch(docs, face_enabled=False)
    claims.recompute_pipeline_batch_locked(batch)
    cdv = batch["cross_document_verification"]
    by_id = {fr["field_id"]: fr for fr in cdv.get("field_results", [])}
    return cdv, by_id


# ── canonical mapping + name honorifics ───────────────────────────────────
def test_claimant_name_matches_across_docs_with_honorifics(make_batch):
    docs = [
        {"doc_type": "CLAIMANT_STATEMENT_FORM",
         "extracted_data": {"document_type": "ClaimantStatementForm", "Claimant": {"Name": field("Mr Vinod")}}},
        {"doc_type": "AADHAAR_CARD",
         "extracted_data": {"document_type": "AadhaarCard", "Person": {"FullName": field("Vinod")}}},
    ]
    _, by_id = _recompute(make_batch, docs)
    assert by_id["claimant.name"]["status"] == "match"
    # evidence carries everything the instruction requires
    ev = by_id["claimant.name"]["evidence"][0]
    for key in ("doc_type", "path", "value", "normalized_value", "source_text",
                "ocr_confidence", "extraction_confidence", "confidence_score"):
        assert key in ev, f"evidence missing {key}"
    assert ev["path"] == "Claimant.Name"


def test_pan_mismatch_detected(make_batch):
    docs = [
        {"doc_type": "CLAIMANT_STATEMENT_FORM",
         "extracted_data": {"document_type": "ClaimantStatementForm", "Claimant": {"PAN": field("ABCDE1234F")}}},
        {"doc_type": "PAN_CARD",
         "extracted_data": {"document_type": "PANCard", "Identifiers": {"PANNumber": field("ABCDE9999F")}}},
    ]
    cdv, by_id = _recompute(make_batch, docs)
    assert by_id["claimant.pan_number"]["status"] == "mismatch"
    assert cdv["mismatched_fields_count"] >= 1


def test_payout_mandate_bank_and_contact_match(make_batch):
    docs = [
        {"doc_type": "CLAIMANT_STATEMENT_FORM",
         "extracted_data": {"document_type": "ClaimantStatementForm",
                            "Claimant": {"MobileNumber": field("9876543210"), "EmailId": field("vinod@example.com")},
                            "Bank": {"AccountHolderName": field("Vinod Sain"),
                                     "AccountNumber": field("123456789012"),
                                     "BankName": field("ABC Bank"),
                                     "BranchName": field("Jaipur"),
                                     "IFSCCode": field("ABCD0001234"),
                                     "MICRCode": field("302002001"),
                                     "AccountType": field("Savings")}}},
        {"doc_type": "PAYOUT_MANDATE_FORM",
         "extracted_data": {"document_type": "ElectronicPayoutModeApplication",
                            "Proposer": {"MobileNumber": field("9876543210"), "EmailId": field("vinod@example.com")},
                            "Bank": {"AccountHolderName": field("Vinod Sain"),
                                     "AccountNumber": field("123456789012"),
                                     "BankName": field("ABC Bank"),
                                     "BranchName": field("Jaipur"),
                                     "IFSCCode": field("ABCD0001234"),
                                     "MICRCode": field("302002001"),
                                     "AccountType": field("Savings")}}},
    ]
    _, by_id = _recompute(make_batch, docs)
    assert by_id["claimant.mobile_number"]["status"] == "match"
    assert by_id["claimant.email_id"]["status"] == "match"
    assert by_id["bank.account_holder_name"]["status"] == "match"
    assert by_id["bank.account_number"]["status"] == "match"
    assert by_id["bank.ifsc_code"]["status"] == "match"


def test_single_document_field_is_insufficient_not_mismatch(make_batch):
    """A field present in only ONE document cannot be a mismatch (missing ≠ mismatch)."""
    docs = [
        {"doc_type": "CLAIMANT_STATEMENT_FORM",
         "extracted_data": {"document_type": "ClaimantStatementForm",
                            "Claimant": {"Name": field("Vinod")},
                            "LifeAssured": {"Name": field("Hari Nagpal")}}},
        {"doc_type": "AADHAAR_CARD",
         "extracted_data": {"document_type": "AadhaarCard", "Person": {"FullName": field("Vinod")}}},
    ]
    _, by_id = _recompute(make_batch, docs)
    # life_assured.name only exists on the claim form → cannot cross-verify
    assert by_id["life_assured.name"]["status"] == "insufficient_evidence"
    assert by_id["life_assured.name"]["status"] != "mismatch"


def test_masked_aadhaar_matches_on_last_four(make_batch):
    docs = [
        {"doc_type": "AADHAAR_CARD",
         "extracted_data": {"document_type": "AadhaarCard",
                            "Identifiers": {"MaskedAadhaarNumber": field("XXXX XXXX 1234")}}},
        {"doc_type": "PASSPORT",
         "extracted_data": {"document_type": "Passport",
                            "Identifiers": {"AadhaarNumber": field("9999 8888 1234")}}},
    ]
    _, by_id = _recompute(make_batch, docs)
    assert by_id["claimant.aadhaar_number"]["status"] == "match"


def test_life_assured_name_mismatch_across_claim_and_death_cert(make_batch):
    docs = [
        {"doc_type": "CLAIMANT_STATEMENT_FORM",
         "extracted_data": {"document_type": "ClaimantStatementForm", "LifeAssured": {"Name": field("Hari Nagpal")}}},
        {"doc_type": "DEATH_CERTIFICATE",
         "extracted_data": {"document_type": "DeathCertificate", "Deceased": {"Name": field("Suresh Kumar")}}},
    ]
    _, by_id = _recompute(make_batch, docs)
    assert by_id["life_assured.name"]["status"] == "mismatch"


# ── name normalisation rule unit tests (the instruction's explicit examples) ─
def _nname(v):
    return claims._normalize_for_cross_compare(v, "name")


def test_honorifics_stripped():
    assert _nname("Mr Vinod") == _nname("Vinod")
    assert _nname("Shri Vinod") == _nname("Vinod")
    assert _nname("Smt Sunita") == _nname("Sunita")


def test_late_prefix_stripped_for_deceased_name():
    """Death certificates write 'Late Shri <Name>'; the claim form writes '<Name>'.
    These must cross-verify as the same person, not a mismatch."""
    assert _nname("Late Shri Hari Nagpal") == _nname("Hari Nagpal")


def test_late_prefix_matches_across_documents(make_batch):
    docs = [
        {"doc_type": "CLAIMANT_STATEMENT_FORM",
         "extracted_data": {"document_type": "ClaimantStatementForm",
                            "LifeAssured": {"Name": field("Hari Nagpal")}}},
        {"doc_type": "DEATH_CERTIFICATE",
         "extracted_data": {"document_type": "DeathCertificate",
                            "Deceased": {"Name": field("Late Shri Hari Nagpal")}}},
    ]
    _, by_id = _recompute(make_batch, docs)
    assert by_id["life_assured.name"]["status"] == "match"


def test_partial_name_not_equal_to_full_name():
    # "Vinod" vs "Vinod Sain" must NOT be an exact match
    assert _nname("Vinod") != _nname("Vinod Sain")
    # "Hari" vs "Hari Nagpal" must NOT be silently accepted
    assert _nname("Hari") != _nname("Hari Nagpal")


def test_surname_preserved_not_dropped():
    # normalisation must not strip surnames into a false match
    assert _nname("Vinod Sain") == "vinod sain"


# ── Aadhaar matcher unit tests ────────────────────────────────────────────
def test_aadhaar_full_match_and_mismatch():
    assert claims._aadhaar_values_match("9999 8888 1234", "999988881234") is True
    assert claims._aadhaar_values_match("9999 8888 1234", "9999 8888 9999") is False


def test_aadhaar_masked_match():
    assert claims._aadhaar_values_match("XXXX XXXX 1234", "9999 8888 1234") is True
    assert claims._aadhaar_values_match("XXXX XXXX 0000", "9999 8888 1234") is False


# ── mapping-missing path is reported, not silently matched ─────────────────
def test_no_stage1_docs_reports_skipped(make_batch):
    docs = [
        {"doc_type": "FIR",
         "extracted_data": {"document_type": "FirstInformationReport", "FIR": {"FIRNumber": field("123/2024")}}},
    ]
    batch = make_batch(docs, face_enabled=False)
    claims.recompute_pipeline_batch_locked(batch)
    cdv = batch["cross_document_verification"]
    # No Stage-1 identity docs → stage1 cross-verify is explicitly skipped, not faked
    assert cdv["status"] in ("skipped", "no_comparison")
