from datetime import datetime, timezone
import hashlib
import uuid
from app.schemas import ReportRequest, ReportResponse

UAE_EMERGENCY_CONTACTS = [
    {
        "authority_en": "Dubai Police eCrime Platform",
        "authority_ar": "منصة الجرائم الإلكترونية - شرطة دبي",
        "contact": "ecrime.ae / 901",
    },
    {
        "authority_en": "Abu Dhabi Police Aman Service",
        "authority_ar": "خدمة أمان - شرطة أبوظبي",
        "contact": "8002626 (800 AMAN)",
    },
    {
        "authority_en": "UAE Ministry of Interior Digital Crime",
        "authority_ar": "وزارة الداخلية الإماراتية - الجرائم الرقمية",
        "contact": "moi.gov.ae / 999",
    },
]


def create_authority_report(req: ReportRequest) -> ReportResponse:
    now_iso = datetime.now(timezone.utc).isoformat()
    short_uuid = uuid.uuid4().hex[:8].upper()
    report_id = f"KLS-UAE-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{short_uuid}"

    evidence_hash = req.sha256_hash or hashlib.sha256(f"{report_id}:{req.kind}:{req.verdict}".encode()).hexdigest()

    pct_str = f"{int(round((req.fake_probability or 0.85) * 100))}%"

    return ReportResponse(
        report_id=report_id,
        status="prepared_for_submission",
        submitted_at=now_iso,
        channel_name_en="UAE Cybercrime & Digital Trust Reporting Gateway (Prototype)",
        channel_name_ar="بوابة الإبلاغ عن الجرائم الإلكترونية والثقة الرقمية في الإمارات (نموذج أولي)",
        emergency_contacts=UAE_EMERGENCY_CONTACTS,
        evidence_hash=evidence_hash,
        summary_en=(
            f"Forensic Incident Package {report_id} prepared for {req.kind.upper()} item "
            f"(Verdict: {req.verdict.upper()}, AI/Manipulation Estimate: {pct_str}, SHA-256: {evidence_hash[:16]}...)."
        ),
        summary_ar=(
            f"تم تجهيز ملف البلاغ الجنائي الرقمي رقم {report_id} لملف من نوع {req.kind} "
            f"(النتيجة: {req.verdict}، تقدير التلاعب: {pct_str})."
        ),
    )

