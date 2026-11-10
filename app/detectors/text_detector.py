import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from app.config import settings
from app.detectors.model_registry import registry
from app.schemas import Signal

# Common AI-generated boilerplate & formal LLM transition phrases (English & Arabic)
AI_PHRASE_PATTERNS_EN = [
    r"\bdelve into\b",
    r"\bit is important to note\b",
    r"\bplease be advised\b",
    r"\bkindly be informed\b",
    r"\brest assured\b",
    r"\bdear valued (customer|user|client)\b",
    r"\bfurthermore\b",
    r"\bmoreover\b",
    r"\bin conclusion\b",
    r"\bas an ai\b",
    r"\bi hope this message finds you well\b",
    r"\bimmediate attention is required\b",
    r"\bfailure to comply\b",
    r"\bverify your account immediately\b",
]

AI_PHRASE_PATTERNS_AR = [
    r"عزيزي العميل",
    r"يرجى العلم بأنه",
    r"نود إخطاركم",
    r"نحيطكم علماً",
    r"في الختام",
    r"علاوة على ذلك",
    r"بالإضافة إلى ذلك",
    r"نأمل أن تصلكم رسالتنا",
    r"يرجى اتخاذ الإجراء اللازم فوراً",
    r"تجنباً لإيقاف الخدمة",
]

# Scam / Impersonation / Urgency patterns (English & Arabic, UAE-aware)
SCAM_PATTERNS: List[Tuple[str, str, float]] = [
    # Family / Relative emergency impersonation
    (r"\b(new number|lost my phone|phone broke|dropped my phone)\b", "Relative 'new number / broken phone' impersonation", 0.45),
    (r"\b(send money|transfer money|urgent transfer|need cash|wire me)\b", "Urgent money transfer request", 0.50),
    (r"\b(can't talk right now|text only|do not call|don't call)\b", "Avoidance of voice verification call", 0.40),
    (r"(رقمي الجديد|ضاع جوالي|انكسر جوالي|تلفوني خربان)", "انتحال صفة قريب (رقم جديد / هاتف معطل)", 0.48),
    (r"(حول لي مبلغ|أرسل لي فلوس|محتاج مبلغ ضروري|تحويل فوري)", "طلب تحويل مالي عاجل", 0.52),
    (r"(لا تتصل|كلمني واتساب فقط|ما أقدر أرد مكالمة)", "تهرب من التحقق عبر المكالمة الصوتية", 0.42),
    # UAE Authority / Bank / OTP spoofing
    (r"\b(uae\s*pass|emirates\s*id|icp|mohre|central\s*bank|dubai\s*police|abu\s*dhabi\s*police)\b", "UAE official authority / identity reference", 0.35),
    (r"\b(account (suspended|blocked|frozen)|card blocked|update your kyc|emirates id expired)\b", "Account suspension / KYC scare tactic", 0.52),
    (r"\b(otp|verification code|one-time password|cvv|pin code)\b", "Request for secret OTP / banking code", 0.55),
    (r"(الهوية الإماراتية|المركزي الإماراتي|شرطة دبي|شرطة أبوظبي|الهوية الرقمية)", "إشارة لجهة رسمية أو هوية رقمية", 0.35),
    (r"(تم إيقاف حسابك|تجميد حسابك|تحديث البيانات|انتهاء صلاحية الهوية|حظر البطاقة)", "تهديد بإيقاف الحساب أو طلب تحديث بيانات", 0.52),
    (r"(رمز التحقق|كود التفعيل|الرقم السري|بيانات البطاقة)", "طلب رمز التحقق السري (OTP)", 0.55),
    # Delivery / Prize / Crypto lures
    (r"\b(delivery fee|customs fee|unclaimed package|won a prize|gift card|usdt|bitcoin)\b", "Delivery fee / prize / crypto lure", 0.45),
    (r"(رسوم التوصيل|رسوم جمركية|ربحت جائزة|تأكيد استلام الشحنة)", "خدعة رسوم التوصيل أو الجوائز الوهمية", 0.45),
]

SUSPICIOUS_URL_SHORTENERS = [
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "is.gd",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
    "ow.ly",
]


def _detect_language(text: str) -> str:
    arabic_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    if arabic_chars > latin_chars * 0.4 and arabic_chars >= 4:
        return "ar"
    return "en"


def _compute_stylometry_and_burstiness(text: str, lang: str) -> Dict[str, Any]:
    """
    Statistical linguistic analysis for AI-generated messages:
      - Sentence burstiness (CV of sentence word counts): humans write with mixed short & long bursts;
        LLMs write with uniform medium-length sentences.
      - Token entropy & vocabulary uniformity
      - Known AI boilerplate phrase matches (English & Arabic)
    """
    cleaned = text.strip()
    sentences = [s.strip() for s in re.split(r"[.!?\n؟।]+", cleaned) if len(s.strip()) > 2]
    words = re.findall(r"\w+", cleaned.lower())
    word_count = len(words)

    if len(sentences) >= 2:
        sent_lengths = [len(re.findall(r"\w+", s)) for s in sentences]
        mean_len = float(np.mean(sent_lengths)) + 1e-5
        std_len = float(np.std(sent_lengths))
        burstiness_cv = std_len / mean_len
    else:
        burstiness_cv = 0.42

    # Low burstiness (< 0.28) across multiple sentences is characteristic of LLM output
    if len(sentences) >= 2 and burstiness_cv < 0.28:
        burstiness_ai_score = min(0.88, 0.62 + (0.28 - burstiness_cv) * 1.2)
    elif len(sentences) >= 3 and burstiness_cv < 0.38:
        burstiness_ai_score = 0.56
    else:
        burstiness_ai_score = 0.22

    # Check AI boilerplate phrases
    lower_text = cleaned.lower()
    matched_ai_phrases: List[str] = []
    for pat in AI_PHRASE_PATTERNS_EN:
        m = re.search(pat, lower_text)
        if m:
            matched_ai_phrases.append(m.group(0))
    for pat in AI_PHRASE_PATTERNS_AR:
        m = re.search(pat, cleaned)
        if m:
            matched_ai_phrases.append(m.group(0))

    phrase_boost = min(0.65, len(matched_ai_phrases) * 0.24)

    # Punctuation & em-dash / structured bullet density (common in LLM messages)
    structured_markers = len(re.findall(r"(—|–|•|\n\d+\.|\*\*)", cleaned))
    structure_boost = min(0.30, structured_markers * 0.10)

    stylometry_score = min(0.96, max(0.08, burstiness_ai_score + phrase_boost + structure_boost))

    return {
        "stylometry_ai_score": round(float(stylometry_score), 4),
        "burstiness_cv": round(float(burstiness_cv), 4),
        "word_count": word_count,
        "sentence_count": len(sentences),
        "matched_ai_phrases": matched_ai_phrases,
    }


def _run_hf_text_ai_detector(text: str) -> Optional[float]:
    bundle = registry.get_text_ai_model()
    if bundle is None:
        return None
    tokenizer, model = bundle
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        inputs = {k: v.to(registry.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

        id2label = getattr(model.config, "id2label", {}) or {}
        fake_prob = 0.0
        matched = False
        for idx, p in enumerate(probs):
            label = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
            if any(k in label for k in ["fake", "ai", "chatgpt", "generated", "machine", "label_0"]):
                # In openai-community/roberta-base-openai-detector, index 0 is 'Fake'
                if label == "label_0" and "openai" not in settings.hf_text_ai_model.lower():
                    continue
                fake_prob += float(p)
                matched = True
        if not matched and len(probs) >= 2:
            fake_prob = float(probs[0])
        return round(float(min(0.99, max(0.01, fake_prob))), 4)
    except Exception:
        return None


def _analyze_scam_and_links(text: str, sender: Optional[str] = None) -> Dict[str, Any]:
    lower_text = text.lower()
    matched_tactics: List[str] = []
    risk_sum = 0.08

    for pattern, description, weight in SCAM_PATTERNS:
        if re.search(pattern, lower_text, flags=re.IGNORECASE):
            matched_tactics.append(description)
            risk_sum += weight

    # Extract URLs
    urls = re.findall(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", text, flags=re.IGNORECASE)
    suspicious_links: List[str] = []
    for u in urls:
        u_low = u.lower()
        if any(sh in u_low for sh in SUSPICIOUS_URL_SHORTENERS):
            suspicious_links.append(f"{u} (shortened link)")
            risk_sum += 0.35
        elif re.search(r"https?://\d+\.\d+\.\d+\.\d+", u_low):
            suspicious_links.append(f"{u} (raw IP address)")
            risk_sum += 0.45
        elif u_low.startswith("http://"):
            suspicious_links.append(f"{u} (unencrypted HTTP)")
            risk_sum += 0.25
        elif any(tld in u_low for tld in [".xyz", ".top", ".click", ".buzz", ".loan", ".work", "-uae", "uaepass-"]):
            suspicious_links.append(f"{u} (suspicious domain)")
            risk_sum += 0.42
        else:
            suspicious_links.append(u)
            risk_sum += 0.15

    # Urgency exclamation / ALL CAPS pressure
    caps_words = re.findall(r"\b[A-Z]{4,}\b", text)
    if len(caps_words) >= 2 or text.count("!") >= 3:
        matched_tactics.append("High-pressure urgency punctuation / capitalization")
        risk_sum += 0.18

    scam_score = round(float(min(0.98, max(0.06, risk_sum))), 4)
    return {
        "scam_risk_score": scam_score,
        "matched_tactics": matched_tactics,
        "urls_found": urls,
        "suspicious_links": suspicious_links,
        "sender_provided": sender,
    }


def analyze_text_message(text: str, sender: Optional[str] = None) -> Tuple[List[Signal], Dict[str, Any]]:
    """
    Analyzes a text message (WhatsApp / SMS / Email / Social DM) for:
      1. AI-generated / Deepfake text authorship (`text` signal)
      2. Scam, impersonation, urgency & malicious link tactics (`scam` signal)
    """
    lang = _detect_language(text)
    stylo = _compute_stylometry_and_burstiness(text, lang)
    hf_score = _run_hf_text_ai_detector(text)
    scam_res = _analyze_scam_and_links(text, sender=sender)

    models_used: List[str] = []
    if hf_score is not None:
        models_used.append(settings.hf_text_ai_model)
        # For Arabic text, weight stylometry + Arabic AI phrase detection higher since RoBERTa is English-trained
        if lang == "ar":
            ai_score = round(0.30 * hf_score + 0.70 * stylo["stylometry_ai_score"], 4)
        else:
            ai_score = round(0.55 * hf_score + 0.45 * stylo["stylometry_ai_score"], 4)
    else:
        ai_score = stylo["stylometry_ai_score"]
    models_used.append("Burstiness & Bilingual Stylometry (EN+AR)")

    # If the message is an AI-crafted scam template, correlate AI score slightly with formal scam templates
    if scam_res["scam_risk_score"] >= 0.70 and len(stylo["matched_ai_phrases"]) >= 1:
        ai_score = max(ai_score, 0.78)

    if ai_score >= 0.62:
        text_status = "flag"
        text_en = (
            f"Linguistic & neural detectors indicate this message was likely written by AI "
            f"({int(ai_score * 100)}% AI authorship score; low burstiness CV={stylo['burstiness_cv']:.2f})."
        )
        text_ar = (
            f"تشير النماذج اللغوية والعصبية إلى أن هذه الرسالة مكتوبة بالذكاء الاصطناعي على الأرجح "
            f"({int(ai_score * 100)}% مؤشر التوليد الآلي)."
        )
    elif ai_score <= 0.35:
        text_status = "ok"
        text_en = "Sentence rhythm, burstiness, and phrasing look naturally human-written."
        text_ar = "يبدو إيقاع الجمل وتنوع الكلمات مكتوبًا بشكل بشري طبيعي."
    else:
        text_status = "unknown"
        text_en = "Short or mixed phrasing; could not conclusively determine if AI-written."
        text_ar = "نص قصير أو مختلط؛ لا يمكن الجزم ما إذا كان مكتوبًا بالذكاء الاصطناعي."

    scam_score = scam_res["scam_risk_score"]
    if scam_score >= 0.60:
        scam_status = "flag"
        tactics_str = "; ".join(scam_res["matched_tactics"][:3])
        scam_en = f"High-risk social engineering / scam patterns detected: {tactics_str}."
        scam_ar = f"تم رصد أنماط احتيال أو هندسة اجتماعية عالية الخطورة: {tactics_str}."
    elif scam_score <= 0.30:
        scam_status = "ok"
        scam_en = "No known impersonation, OTP harvesting, or malicious link patterns detected."
        scam_ar = "لم يتم رصد أنماط انتحال صفة أو طلب رموز سرية أو روابط مشبوهة."
    else:
        scam_status = "unknown"
        scam_en = "Contains mildly urgent wording or external links; verify the sender before acting."
        scam_ar = "تحتوي الرسالة على عبارات استعجال أو روابط؛ تحقق من المرسل قبل التصرف."

    text_sig = Signal(
        key="text",
        status=text_status,  # type: ignore[arg-type]
        score=ai_score,
        confidence=round(min(0.95, 0.58 + abs(ai_score - 0.5) * 0.68), 3),
        model=" + ".join(models_used),
        summary_en=text_en,
        summary_ar=text_ar,
        details={
            "ai_generated_score": ai_score,
            "hf_roberta_score": hf_score,
            "language_detected": lang,
            **stylo,
        },
    )

    scam_sig = Signal(
        key="scam",
        status=scam_status,  # type: ignore[arg-type]
        score=scam_score,
        confidence=round(min(0.97, 0.65 + abs(scam_score - 0.5) * 0.65), 3),
        model="UAE Bilingual Scam & Phishing Inspector",
        summary_en=scam_en,
        summary_ar=scam_ar,
        details=scam_res,
    )

    forensics_payload = {
        "text": {
            "language_detected": lang,
            "ai_generated_score": ai_score,
            "hf_roberta_score": hf_score,
            **stylo,
            **scam_res,
        }
    }
    return [text_sig, scam_sig], forensics_payload

