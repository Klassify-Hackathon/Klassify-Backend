import math
from typing import Dict, List, Optional, Tuple
from app.config import settings
from app.schemas import (
    C2PAResult,
    Explanations,
    FusionBreakdown,
    Kind,
    LocalizedExplanation,
    Signal,
    Verdict,
)


def clip_prob(p: float, low: float = 0.02, high: float = 0.98) -> float:
    return max(low, min(high, float(p)))


def log_odds(p: float) -> float:
    p_c = clip_prob(p)
    return math.log(p_c / (1.0 - p_c))


def sigmoid(s: float) -> float:
    if s >= 0:
        z = math.exp(-s)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(s)
        return z / (1.0 + z)


def fuse_signals(
    kind: Kind,
    signals: List[Signal],
    c2pa: C2PAResult,
) -> Tuple[Verdict, FusionBreakdown]:
    """
    Implements the exact KLASSIFY Weighted Log-Odds Fusion & Rule Engine:
      l_i = ln(p_i / (1 - p_i))          clipped to [0.02, 0.98]
      S   = Σ w_i * l_i                  renormalized across active signals
      P   = 1 / (1 + e^-S)

    Rules:
      - Valid "AI-generated" C2PA Content Credential overrides P >= 0.92 (verdict = 'fake')
      - Valid hardware camera / newsroom C2PA credential lowers log-odds
      - Missing metadata changes nothing (status='unknown' excluded from weighted sum)
      - P >= 0.75 -> 'fake'
      - P <= 0.25 and at least two signals agree (or all active signals <= 0.30) -> 'ok'
      - Otherwise, or if active core signals differ by > 0.40 -> 'unsure'
    """
    base_weights: Dict[str, float] = {
        "visual": settings.weight_video_visual if kind == "video" else 0.75,
        "voice": settings.weight_audio_voice if kind == "video" else 0.80,
        "meta": settings.weight_metadata,
        "text": settings.weight_text_ai,
        "scam": settings.weight_text_scam,
    }

    # Filter signals that actually produced a score (missing metadata changes nothing!)
    scored_signals: List[Tuple[Signal, float]] = []
    for sig in signals:
        if sig.score is not None and sig.status != "unknown":
            w = base_weights.get(sig.key, 0.25)
            scored_signals.append((sig, w))

    total_w = sum(w for _, w in scored_signals)
    normalized_weights: Dict[str, float] = {}

    if total_w > 0:
        s_val = 0.0
        for sig, w in scored_signals:
            norm_w = w / total_w
            normalized_weights[sig.key] = round(norm_w, 3)
            s_val += norm_w * log_odds(sig.score)  # type: ignore[arg-type]
        p_final = sigmoid(s_val)
    else:
        s_val = 0.0
        p_final = 0.50

    # Check spread / disagreement across non-metadata primary signals
    primary_scores = [
        sig.score for sig, _ in scored_signals if sig.key != "meta" and sig.score is not None
    ]
    if len(primary_scores) >= 2:
        spread = max(primary_scores) - min(primary_scores)
    elif len(scored_signals) >= 2:
        all_scores = [sig.score for sig, _ in scored_signals if sig.score is not None]
        spread = max(all_scores) - min(all_scores)
    else:
        spread = 0.0

    disagreement_triggered = spread > settings.disagreement_delta
    c2pa_override: Optional[str] = None

    # Rule 1: C2PA Content Credential overrides
    if c2pa.present and c2pa.valid:
        if c2pa.is_ai_generated is True:
            p_final = max(p_final, 0.95)
            s_val = log_odds(p_final)
            c2pa_override = f"Verified C2PA AI Content Credential ({c2pa.generator_tool or c2pa.issuer or 'AI Generator'})"
            disagreement_triggered = False
        elif c2pa.trusted_capture:
            # Valid camera or newsroom credential lowers suspicion
            s_val -= 1.25
            p_final = sigmoid(s_val)
            c2pa_override = f"Verified C2PA Authentic Capture Credential ({c2pa.issuer or 'Trusted Hardware/Publisher'})"

    # Rule 2: Explicit metadata AI watermark / generator tag override
    meta_sig = next((s for s in signals if s.key == "meta"), None)
    if meta_sig and meta_sig.status == "flag" and (meta_sig.score or 0.0) >= 0.90:
        p_final = max(p_final, 0.88)
        s_val = log_odds(p_final)
        if not c2pa_override:
            c2pa_override = "Embedded AI Generator signature detected in file container/metadata"
        disagreement_triggered = False

    # Rule 3: High scam risk in text messages always flags 'fake'
    scam_sig = next((s for s in signals if s.key == "scam"), None)
    if scam_sig and scam_sig.status == "flag" and (scam_sig.score or 0.0) >= 0.80:
        p_final = max(p_final, 0.86)
        s_val = log_odds(p_final)
        disagreement_triggered = False

    # Determine Verdict
    ok_signals_count = sum(1 for s in signals if s.status == "ok")
    flag_signals_count = sum(1 for s in signals if s.status == "flag")

    if p_final >= settings.fake_threshold and not disagreement_triggered:
        verdict: Verdict = "fake"
    elif p_final >= 0.82:
        # Very strong fake evidence overrides mild disagreement
        verdict = "fake"
    elif disagreement_triggered:
        verdict = "unsure"
    elif p_final <= settings.ok_threshold and (ok_signals_count >= 2 or (flag_signals_count == 0 and ok_signals_count >= 1)):
        verdict = "ok"
    else:
        verdict = "unsure"

    # Calibrate user-facing confidence (never 100% — capped at 98% per Klassify ethics rules)
    dist_from_center = abs(p_final - 0.5) * 2.0  # [0, 1]
    confidence_pct = int(round(55 + 43 * dist_from_center))
    if verdict == "unsure":
        confidence_pct = min(confidence_pct, 68)
    confidence_pct = max(50, min(98, confidence_pct))

    breakdown = FusionBreakdown(
        fake_probability=round(p_final, 4),
        confidence_percent=confidence_pct,
        log_odds_sum=round(s_val, 4),
        max_signal_spread=round(spread, 4),
        disagreement_triggered=disagreement_triggered,
        c2pa_override=c2pa_override,
        weights_used=normalized_weights,
    )
    return verdict, breakdown


def build_explanations(
    kind: Kind,
    verdict: Verdict,
    signals: List[Signal],
    fusion: FusionBreakdown,
) -> Explanations:
    flagged_en = [s.summary_en for s in signals if s.status == "flag" and s.summary_en]
    flagged_ar = [s.summary_ar for s in signals if s.status == "flag" and s.summary_ar]

    pct = int(round(fusion.fake_probability * 100))

    if verdict == "fake":
        en_exp = LocalizedExplanation(
            headline="Likely fake or AI-generated",
            summary=(
                "Multiple forensic and AI detectors found strong signs of synthetic generation, "
                "voice cloning, or manipulation. Do not trust this content or act on urgent requests."
            ),
            technical_summary=(
                f"Fused manipulation probability: {pct}% (log-odds S={fusion.log_odds_sum:+.2f}). "
                + (" ".join(flagged_en) if flagged_en else "Anomalies detected across primary signals.")
            ),
            recommended_actions=[
                "Do not send money, share OTP codes, or tap any links.",
                "Call the person back on a trusted phone number you already know.",
                "Ask a personal verification question or family safe word.",
                "Report the content to protect others in the community.",
            ],
        )
        ar_exp = LocalizedExplanation(
            headline="مزيّف أو مصنوع بالذكاء الاصطناعي على الأرجح",
            summary=(
                "رصدت نماذج الفحص الجنائي والذكاء الاصطناعي علامات قوية على التوليد الآلي أو استنساخ الصوت أو التلاعب. "
                "لا تثق بهذا المحتوى ولا تستجب لأي طلب عاجل."
            ),
            technical_summary=(
                f"احتمالية التلاعب المدمجة: {pct}% (معامل اللوغاريتم S={fusion.log_odds_sum:+.2f}). "
                + (" ".join(flagged_ar) if flagged_ar else "تم رصد مؤشرات غير طبيعية في الفحص.")
            ),
            recommended_actions=[
                "لا ترسل أموالًا ولا تشارك رموز التحقق (OTP) ولا تضغط على أي رابط.",
                "اتصل بالشخص مباشرة على رقم هاتف موثوق تعرفه مسبقًا.",
                "اطرح سؤالًا شخصيًا أو استخدم كلمة السر العائلية للتحقق.",
                "أبلغ عن هذا المحتوى لحماية الآخرين في المجتمع.",
            ],
        )
    elif verdict == "unsure":
        en_exp = LocalizedExplanation(
            headline="Not sure — mixed or inconclusive signals",
            summary=(
                "Some checks looked normal while others raised caution, or heavy compression (such as WhatsApp forwarding) "
                "masked fine details. Treat this content with caution and verify independently."
            ),
            technical_summary=(
                f"Fused manipulation probability: {pct}% (signal spread={fusion.max_signal_spread:.2f}). "
                + ("Signals disagreed by >0.40, triggering cautious verdict. " if fusion.disagreement_triggered else "")
                + (" ".join(flagged_en) if flagged_en else "")
            ),
            recommended_actions=[
                "Do not act in a hurry or under emotional pressure.",
                "Verify the message through a second independent channel (direct phone call).",
                "Ask a question only the real person would know.",
            ],
        )
        ar_exp = LocalizedExplanation(
            headline="غير متأكدين — إشارات متباينة أو غير حاسمة",
            summary=(
                "بدت بعض الفحوصات طبيعية بينما أظهرت أخرى مؤشرات تستدعي الحذر، أو أن ضغط الملف (مثل إعادة التوجيه في واتساب) "
                "أخفى التفاصيل الدقيقة. تعامل بحذر وتحقق بطريقة مستقلة."
            ),
            technical_summary=(
                f"احتمالية التلاعب المدمجة: {pct}% (تباين الإشارات={fusion.max_signal_spread:.2f}). "
                + (" ".join(flagged_ar) if flagged_ar else "")
            ),
            recommended_actions=[
                "لا تتصرف على عجل أو تحت ضغط عاطفي.",
                "تحقق من الرسالة عبر قناة ثانية مستقلة (مكالمة هاتفية مباشرة).",
                "اسأل سؤالًا لا يعرف إجابته إلا الشخص الحقيقي.",
            ],
        )
    else:
        en_exp = LocalizedExplanation(
            headline="No signs of manipulation found",
            summary=(
                "Our local AI detectors and forensic checks did not find signs of synthetic editing or voice cloning. "
                "Remember: this is an estimate and does not guarantee 100% authenticity."
            ),
            technical_summary=(
                f"Fused manipulation probability: {pct}% (log-odds S={fusion.log_odds_sum:+.2f}). "
                "Independent signals agreed within normal authentic thresholds."
            ),
            recommended_actions=[
                "Still confirm any money transfer or sensitive request by phone.",
                "Agree on a family safe word for urgent situations.",
            ],
        )
        ar_exp = LocalizedExplanation(
            headline="لم نجد علامات تلاعب",
            summary=(
                "لم تعثر نماذج الذكاء الاصطناعي والفحص الجنائي على علامات تلاعب أو توليد اصطناعي. "
                "تذكّر: هذه النتيجة تقديرية ولا تضمن الأصالة بنسبة 100%."
            ),
            technical_summary=(
                f"احتمالية التلاعب المدمجة: {pct}% (معامل اللوغاريتم S={fusion.log_odds_sum:+.2f}). "
                "اتفقت الإشارات المستقلة ضمن النطاق الطبيعي."
            ),
            recommended_actions=[
                "ما زال عليك التأكد هاتفيًا من أي طلب لتحويل الأموال.",
                "اتفقوا على كلمة سر عائلية للحالات الطارئة.",
            ],
        )

    return Explanations(en=en_exp, ar=ar_exp)

