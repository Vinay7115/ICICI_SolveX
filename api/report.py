"""
report.py
---------
Phase-8 Explainability Report (PDF) for a completed claim batch.

Builds a branded, IRDAI-style explainability document from the public batch dict
(the same shape returned by GET /v1/claims/pipeline/{batch_id}):
summary · per-document extraction · cross-document contradictions · face
verification · fraud findings · policy decision + citations · audit trail.

reportlab is imported lazily so the API still boots if it is not installed; the
router converts a missing dependency into a clear 503 with install guidance.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class ReportDependencyError(RuntimeError):
    """Raised when the PDF engine (reportlab) is unavailable."""


# ── small helpers ───────────────────────────────────────────────────────────
def _titlecase(s: Any) -> str:
    return str(s or "").replace("_", " ").replace(".", " ").strip().title()


def _pct(v: Any, digits: int = 0) -> str:
    try:
        n = float(v)
    except (TypeError, ValueError):
        return "—"
    if n != n:  # NaN
        return "—"
    val = n * 100 if n <= 1 else n
    return f"{val:.{digits}f}%"


def _avg_ocr_confidence(docs: List[Dict[str, Any]]) -> Optional[float]:
    vals: List[float] = []
    for d in docs:
        res = d.get("result") or {}
        ed = res.get("extracted_data") or {}
        gm = res.get("global_metrics") or {}
        c = ed.get("ocr_confidence", gm.get("ocr_confidence"))
        try:
            n = float(c)
        except (TypeError, ValueError):
            continue
        if n > 0:
            vals.append(n * 100 if n <= 1 else n)
    return sum(vals) / len(vals) if vals else None


def build_claim_report_pdf(batch: Dict[str, Any]) -> bytes:
    """Render the explainability report and return PDF bytes."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
        )
    except Exception as exc:  # pragma: no cover - exercised only without reportlab
        raise ReportDependencyError(
            f"PDF engine unavailable ({exc}). Install with `pip install reportlab`."
        ) from exc

    ORANGE = colors.HexColor("#F1641E")
    MAROON = colors.HexColor("#8E1B3F")
    INK = colors.HexColor("#1A1614")
    MUTE = colors.HexColor("#6B6460")
    LINE = colors.HexColor("#E7DED9")
    SOFT = colors.HexColor("#FBF6F2")
    GREEN = colors.HexColor("#1E9E63")
    RED = colors.HexColor("#D6322C")
    AMBER = colors.HexColor("#D98A0B")

    def tone(label: str):
        u = str(label or "").upper()
        if any(k in u for k in ("APPROVE", "MATCH", "LOW", "COMPLETED")):
            return GREEN
        if any(k in u for k in ("REJECT", "NO_MATCH", "HIGH", "CRITICAL", "ERROR", "FAIL")):
            return RED
        if any(k in u for k in ("PARTIAL", "REVIEW", "ESCALATE", "INVESTIGATE", "MISMATCH", "MISSING")):
            return AMBER
        return MUTE

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=INK, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, textColor=MAROON, spaceBefore=12, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, textColor=INK, leading=13, alignment=TA_LEFT)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=MUTE, leading=11)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11)
    cell_b = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

    docs = batch.get("docs") or []
    cdv = batch.get("cross_document_verification") or {}
    face = batch.get("face_verification") or {}
    ar = batch.get("analysis_result") or {}
    fraud = ar.get("fraud_result") or {}
    counts = batch.get("counts") or {}
    batch_id = str(batch.get("batch_id") or "—")
    now = datetime.now(timezone.utc).strftime("%d %b %Y · %H:%M UTC")

    story: List[Any] = []

    # ── header band ──────────────────────────────────────────────────────────
    title_tbl = Table(
        [[Paragraph("<b>CLAIMOS&nbsp;AI</b>", ParagraphStyle("brand", parent=h1, textColor=colors.white, fontSize=16)),
          Paragraph("Explainability Report", ParagraphStyle("br", parent=body, textColor=colors.white, alignment=2, fontSize=11))]],
        colWidths=[100 * mm, 70 * mm],
    )
    title_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ORANGE),
        ("LINEBELOW", (0, 0), (-1, -1), 3, MAROON),
        ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [title_tbl, Spacer(1, 4)]
    story.append(Paragraph(
        f"ICICI Prudential Life · Autonomous Death-Claim Assessment &nbsp;|&nbsp; Claim ID "
        f"<b>{batch_id}</b> &nbsp;|&nbsp; Generated {now}", small))
    story += [Spacer(1, 6), HRFlowable(width="100%", thickness=0.6, color=LINE), Spacer(1, 8)]

    # ── decision banner ──────────────────────────────────────────────────────
    policy_status = ar.get("policy_final_status") or ("ERROR" if ar.get("policy_error") else "PENDING")
    fraud_rec = fraud.get("final_recommendation") or "—"
    banner = Table(
        [[Paragraph("FINAL POLICY DECISION", ParagraphStyle("k", parent=small, textColor=colors.white)),
          Paragraph(f"<b>{_titlecase(policy_status)}</b>", ParagraphStyle("v", parent=body, textColor=colors.white, fontSize=13)),
          Paragraph("FRAUD RECOMMENDATION", ParagraphStyle("k2", parent=small, textColor=colors.white)),
          Paragraph(f"<b>{_titlecase(fraud_rec)}</b>", ParagraphStyle("v2", parent=body, textColor=colors.white, fontSize=13))]],
        colWidths=[42 * mm, 43 * mm, 42 * mm, 43 * mm],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), tone(policy_status)),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [banner, Spacer(1, 4)]

    # ── KPI summary ──────────────────────────────────────────────────────────
    avg_ocr = _avg_ocr_confidence(docs)
    trust = (fraud.get("trust_analysis") or {}).get("overall_trust_score")
    risk = (fraud.get("fraud_analysis") or {}).get("fraud_risk_score")
    kpi_rows = [[
        Paragraph("Documents", small), Paragraph("OCR Conf.", small), Paragraph("Cross-Doc Match", small),
        Paragraph("Trust Score", small), Paragraph("Fraud Risk", small), Paragraph("Mismatches", small),
    ], [
        Paragraph(f"<b>{counts.get('success', 0)}/{counts.get('total', len(docs))}</b>", cell),
        Paragraph(f"<b>{_pct(avg_ocr)}</b>", cell),
        Paragraph(f"<b>{_pct(cdv.get('overall_match_score'))}</b>", cell),
        Paragraph(f"<b>{_pct(trust)}</b>", cell),
        Paragraph(f"<b>{_pct(risk)}</b>", cell),
        Paragraph(f"<b>{cdv.get('mismatched_fields_count', len(cdv.get('mismatched_fields') or []))}</b>", cell),
    ]]
    kpi = Table(kpi_rows, colWidths=[28 * mm] * 6)
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("GRID", (0, 0), (-1, -1), 0.5, LINE),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [Spacer(1, 8), kpi]

    # ── detailed summary ─────────────────────────────────────────────────────
    if ar.get("detailed_summary"):
        story += [Paragraph("Decision Summary", h2), Paragraph(str(ar["detailed_summary"]), body)]

    # ── per-document extraction ──────────────────────────────────────────────
    story.append(Paragraph("Document Intelligence", h2))
    drows = [[Paragraph("Document", cell_b), Paragraph("Status", cell_b), Paragraph("Low-conf", cell_b), Paragraph("Key fields", cell_b)]]
    for d in docs:
        res = d.get("result") or {}
        ed = res.get("extracted_data") or {}
        low = ed.get("LowConfidenceFields") or []
        keys = [k for k, v in ed.items() if isinstance(v, dict) and "value" in v and v.get("value")][:4]
        st = str(d.get("status") or "")
        drows.append([
            Paragraph(_titlecase(d.get("doc_type")), cell),
            Paragraph(f'<font color="#{tone(st).hexval()[2:]}"><b>{_titlecase(st)}</b></font>', cell),
            Paragraph(str(len(low)), cell),
            Paragraph(", ".join(_titlecase(k) for k in keys) or "—", cell),
        ])
    dt = Table(drows, colWidths=[42 * mm, 30 * mm, 20 * mm, 78 * mm])
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("GRID", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(dt)

    # ── cross-document verification ──────────────────────────────────────────
    story.append(Paragraph("Cross-Document Verification", h2))
    field_results = [r for r in (cdv.get("field_results") or []) if r.get("status") in ("match", "mismatch")]
    if not field_results:
        story.append(Paragraph(cdv.get("reason") or "No decisive cross-document comparisons were available.", small))
    else:
        crows = [[Paragraph("Field", cell_b), Paragraph("Result", cell_b), Paragraph("Evidence (document → value)", cell_b)]]
        for r in field_results:
            ev = "<br/>".join(
                f'{_titlecase(e.get("doc_type"))}: <b>{e.get("value")}</b>' for e in (r.get("evidence") or [])
            )
            crows.append([
                Paragraph(r.get("field_label") or _titlecase(r.get("field_id")), cell),
                Paragraph(f'<font color="#{tone(r.get("status")).hexval()[2:]}"><b>{_titlecase(r.get("status"))}</b></font>', cell),
                Paragraph(ev or "—", cell),
            ])
        ct = Table(crows, colWidths=[45 * mm, 25 * mm, 100 * mm])
        ct.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("GRID", (0, 0), (-1, -1), 0.5, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(ct)

    # ── face verification ────────────────────────────────────────────────────
    if face.get("enabled"):
        story.append(Paragraph("Face Verification", h2))
        if face.get("status") == "dependency_missing":
            story.append(Paragraph("Face model dependency missing — routed to manual review (pipeline not blocked).", small))
        else:
            story.append(Paragraph(
                f"Decision: <b>{_titlecase(face.get('decision'))}</b> · Confidence: "
                f"<b>{face.get('overall_confidence', '—')}%</b> · Model: {face.get('model', 'Facenet512')} · "
                f"Flags: {', '.join(face.get('review_flags') or []) or 'None'}", body))

    # ── fraud findings ───────────────────────────────────────────────────────
    story.append(Paragraph("Fraud & Risk Intelligence", h2))
    if fraud:
        story.append(Paragraph(
            f"Recommendation: <b>{_titlecase(fraud.get('final_recommendation'))}</b> · "
            f"Fraud risk: <b>{_pct(risk)}</b> · Trust: <b>{_pct(trust)}</b> · "
            f"Escalation: <b>{'Yes' if fraud.get('escalation_required') else 'No'}</b>", body))
        signals = []
        for key in ("external_verification", "early_claim_analysis", "non_disclosure_analysis", "conflict_resolution", "graph_analysis"):
            v = fraud.get(key) or {}
            act = v.get("recommended_action") or v.get("resolved_action")
            if act:
                signals.append(f"{_titlecase(key)}: {_titlecase(act)}")
        if signals:
            story.append(Paragraph(" · ".join(signals), small))
    else:
        story.append(Paragraph("Fraud analysis not available.", small))

    # ── policy decision ──────────────────────────────────────────────────────
    story.append(Paragraph("Policy Reasoning & Decision", h2))
    if ar.get("policy_error"):
        story.append(Paragraph(f"<b>Policy dependency unavailable.</b> {ar['policy_error']}", small))
    else:
        story.append(Paragraph(f"Final status: <b>{_titlecase(policy_status)}</b>", body))
        cites = _collect_citations(ar.get("policy_decision_report"))
        if cites:
            story.append(Paragraph("Cited clauses:", small))
            for c in cites[:6]:
                story.append(Paragraph(f"• {c}", small))
    if ar.get("meta", {}).get("policy_provider"):
        story.append(Paragraph(f"Provider: {ar['meta']['policy_provider']}", small))

    # ── audit trail ──────────────────────────────────────────────────────────
    audit = ar.get("audit_log") or []
    if audit:
        story.append(Paragraph("Audit Trail", h2))
        for i, entry in enumerate(audit[:12], 1):
            txt = entry if isinstance(entry, str) else (entry.get("message") or entry.get("node") or str(entry))
            story.append(Paragraph(f"{i}. {txt}", small))

    # ── footer note ──────────────────────────────────────────────────────────
    story += [
        Spacer(1, 10), HRFlowable(width="100%", thickness=0.6, color=LINE), Spacer(1, 4),
        Paragraph(
            "This report is generated by the CLAIMOS autonomous assessment pipeline with append-only audit "
            "logging and full traceability for IRDAI compliance. Confidence and trust metrics are model "
            "estimates and must be reviewed by an authorised claims officer before final settlement.", small),
    ]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
        title=f"CLAIMOS Explainability Report {batch_id}", author="CLAIMOS AI",
    )
    doc.build(story)
    return buf.getvalue()


def _collect_citations(report: Any) -> List[str]:
    out: List[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if any(t in k.lower() for t in ("citation", "clause", "reference")) and isinstance(v, (str, list)):
                    for x in ([v] if isinstance(v, str) else v):
                        if isinstance(x, str) and x.strip():
                            out.append(x.strip())
                else:
                    walk(v)
        elif isinstance(node, list):
            for it in node:
                walk(it)

    walk(report)
    return out
