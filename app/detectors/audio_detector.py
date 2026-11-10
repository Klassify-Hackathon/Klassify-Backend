import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import signal as sp_signal
from app.config import settings
from app.detectors.model_registry import registry
from app.schemas import AudioSegmentScore, Signal

SAMPLE_RATE = 16000


def _extract_16k_mono_wav(file_path: Path) -> Optional[np.ndarray]:
    """
    Uses ffmpeg with restricted protocol whitelist and -nostdin to convert any audio or video track
    to 16kHz mono 16-bit PCM WAV safely.
    """
    with tempfile.TemporaryDirectory(prefix="klassify_audio_") as tmpdir:
        wav_path = Path(tmpdir) / "audio_16k.wav"
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe,crypto,data",
                "-i",
                str(file_path.resolve()),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                str(wav_path),
            ],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 200:
            return None

        try:
            with wave.open(str(wav_path), "rb") as wf:
                n_frames = wf.getnframes()
                if n_frames < 800:
                    return None
                raw_bytes = wf.readframes(n_frames)
                pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                return pcm
        except Exception:
            return None


def _compute_acoustic_dsp_forensics(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, float]:
    if len(waveform) < sr // 2:
        return {
            "dsp_combined_score": 0.35,
            "spectral_flatness_anomaly": 0.30,
            "hf_vocoder_shelf_anomaly": 0.30,
            "silence_floor_anomaly": 0.30,
            "modulation_regularity_anomaly": 0.30,
        }

    peak = float(np.max(np.abs(waveform))) + 1e-6
    norm_wav = waveform / peak

    freqs, _, zxx = sp_signal.stft(norm_wav, fs=sr, nperseg=512, noverlap=256)
    mag = np.abs(zxx) + 1e-8
    power = mag ** 2
    frame_rms = np.sqrt(np.mean(power, axis=0))

    voiced_mask = frame_rms >= 0.012
    voiced_mag = mag[:, voiced_mask] if np.sum(voiced_mask) >= 4 else mag
    voiced_power = power[:, voiced_mask] if np.sum(voiced_mask) >= 4 else power
    voiced_rms = frame_rms[voiced_mask] if np.sum(voiced_mask) >= 4 else frame_rms

    geom_mean = np.exp(np.mean(np.log(voiced_mag), axis=0))
    arith_mean = np.mean(voiced_mag, axis=0) + 1e-8
    flatness = geom_mean / arith_mean
    mean_flatness = float(np.mean(flatness))
    std_flatness = float(np.std(flatness))

    if std_flatness < 0.045:
        flat_anomaly = min(0.94, 0.72 + (0.045 - std_flatness) * 6.0)
    elif mean_flatness < 0.025 or mean_flatness > 0.45:
        flat_anomaly = 0.72
    else:
        flat_anomaly = max(0.10, min(0.50, 0.32 - (std_flatness - 0.06) * 1.4))

    speech_band = voiced_power[(freqs >= 300) & (freqs <= 3500), :]
    hf_band = voiced_power[(freqs >= 5500) & (freqs <= 7800), :]
    speech_energy = float(np.mean(speech_band)) + 1e-9
    hf_energy = float(np.mean(hf_band))
    hf_ratio = hf_energy / speech_energy

    if hf_ratio < 0.0005 or hf_ratio > 0.25:
        hf_anomaly = 0.82
    elif hf_ratio < 0.0018:
        hf_anomaly = 0.62
    else:
        hf_anomaly = 0.16

    dead_digital_frames = float(np.mean(frame_rms < 1e-4))
    low_room_frames = float(np.mean((frame_rms >= 1e-4) & (frame_rms < 0.012)))

    if dead_digital_frames > 0.10 and low_room_frames < 0.04:
        silence_anomaly = 0.86
    elif dead_digital_frames == 0.0 and float(np.std(frame_rms)) < 0.02:
        silence_anomaly = 0.88
    else:
        silence_anomaly = 0.16

    voiced_rms_std = float(np.std(voiced_rms) / (np.mean(voiced_rms) + 1e-6))
    if voiced_rms_std < 0.18:
        mod_anomaly = min(0.92, 0.74 + (0.18 - voiced_rms_std) * 1.2)
    else:
        mod_anomaly = max(0.12, min(0.42, 0.40 - (voiced_rms_std - 0.22) * 0.5))

    dsp_score = (
        0.30 * flat_anomaly
        + 0.25 * hf_anomaly
        + 0.25 * silence_anomaly
        + 0.20 * mod_anomaly
    )

    return {
        "dsp_combined_score": round(float(dsp_score), 4),
        "spectral_flatness_anomaly": round(float(flat_anomaly), 4),
        "hf_vocoder_shelf_anomaly": round(float(hf_anomaly), 4),
        "silence_floor_anomaly": round(float(silence_anomaly), 4),
        "modulation_regularity_anomaly": round(float(mod_anomaly), 4),
    }


def _run_hf_audio_classifier(waveform: np.ndarray, bundle: Optional[Tuple[Any, Any]]) -> Optional[float]:
    if bundle is None:
        return None
    extractor, model = bundle
    try:
        chunk = waveform[: SAMPLE_RATE * 10]
        inputs = extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        inputs = {k: v.to(registry.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

        id2label = getattr(model.config, "id2label", {}) or {}
        fake_prob = 0.0
        matched = False
        for idx, p in enumerate(probs):
            label = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
            if any(k in label for k in ["fake", "spoof", "deepfake", "synthetic", "ai", "clone", "generated"]):
                fake_prob += float(p)
                matched = True
        if not matched and len(probs) >= 2:
            fake_prob = float(probs[0])
        return round(float(min(0.99, max(0.01, fake_prob))), 4)
    except Exception:
        return None


def analyze_audio_stream(file_path: Path, is_video_container: bool = False) -> Tuple[Optional[Signal], Dict[str, Any]]:
    waveform = _extract_16k_mono_wav(file_path)
    if waveform is None:
        if is_video_container:
            sig = Signal(
                key="voice",
                status="unknown",
                score=None,
                confidence=0.0,
                model="Wav2Vec2-AASIST + Acoustic DSP",
                summary_en="No audible voice track detected in this video; audio score excluded from fusion.",
                summary_ar="لم يتم العثور على مسار صوتي في هذا الفيديو؛ تم استبعاد الصوت من الحساب.",
                details={"has_audio_stream": False},
            )
            return sig, {"audio": {"has_audio_stream": False}}
        else:
            sig = Signal(
                key="voice",
                status="unknown",
                score=None,
                confidence=0.0,
                model="Wav2Vec2-AASIST + Acoustic DSP",
                summary_en="Audio file was too short or could not be decoded.",
                summary_ar="الملف الصوتي قصير جدًا أو تعذر فك ترميزه.",
                details={"has_audio_stream": False},
            )
            return sig, {"audio": {"has_audio_stream": False}}

    duration_sec = round(len(waveform) / float(SAMPLE_RATE), 2)
    dsp_metrics = _compute_acoustic_dsp_forensics(waveform, SAMPLE_RATE)
    hf_bundle = registry.get_audio_deepfake_model()
    hf_full_score = _run_hf_audio_classifier(waveform, hf_bundle)

    seg_len = SAMPLE_RATE * 2
    n_segs = min(8, max(1, int(np.ceil(len(waveform) / seg_len))))
    segments: List[AudioSegmentScore] = []
    for i in range(n_segs):
        start_idx = i * seg_len
        end_idx = min(len(waveform), (i + 1) * seg_len)
        sub_wav = waveform[start_idx:end_idx]
        if len(sub_wav) < SAMPLE_RATE // 3:
            continue
        sub_dsp = _compute_acoustic_dsp_forensics(sub_wav, SAMPLE_RATE)["dsp_combined_score"]
        sub_hf = _run_hf_audio_classifier(sub_wav, hf_bundle) if hf_bundle is not None else None
        seg_score = round(0.60 * sub_hf + 0.40 * sub_dsp, 4) if sub_hf is not None else sub_dsp
        segments.append(
            AudioSegmentScore(
                segment_index=i,
                start_sec=round(start_idx / SAMPLE_RATE, 2),
                end_sec=round(end_idx / SAMPLE_RATE, 2),
                fake_score=seg_score,
                flagged=seg_score >= 0.62,
            )
        )

    models_used: List[str] = []
    if hf_full_score is not None:
        models_used.append(settings.hf_audio_deepfake_model)
        final_voice_score = round(0.55 * hf_full_score + 0.45 * dsp_metrics["dsp_combined_score"], 4)
    else:
        final_voice_score = dsp_metrics["dsp_combined_score"]
    models_used.append("Acoustic Spectral/Prosody DSP (EN+AR)")

    if final_voice_score >= 0.65:
        status = "flag"
        summary_en = (
            f"Voice analysis detected synthetic vocoder or voice-cloning patterns "
            f"({int(final_voice_score * 100)}% spoof probability)."
        )
        summary_ar = (
            f"رصد فحص الصوت أنماط استنساخ صوتي أو توليد اصطناعي ({int(final_voice_score * 100)}% احتمالية التزييف)."
        )
    elif final_voice_score <= 0.35:
        status = "ok"
        summary_en = "Voice acoustics, natural breath pauses, and harmonic spectrum appear human."
        summary_ar = "بدت الخصائص الصوتية، وفواصل التنفس الطبيعية، والطيف الترددي طبيعية وبشرية."
    else:
        status = "unknown"
        summary_en = "Voice note has heavy background noise or compression; treat urgent requests with caution."
        summary_ar = "تحتوي الرسالة الصوتية على ضوضاء أو ضغط عالٍ؛ تعامل مع الطلبات العاجلة بحذر."

    details = {
        "has_audio_stream": True,
        "duration_sec": duration_sec,
        "voice_fake_score": final_voice_score,
        "hf_wav2vec2_score": hf_full_score,
        **dsp_metrics,
        "segment_scores": [s.model_dump() for s in segments],
        "models_used": models_used,
    }

    sig = Signal(
        key="voice",
        status=status,  # type: ignore[arg-type]
        score=final_voice_score,
        confidence=round(min(0.95, 0.60 + abs(final_voice_score - 0.5) * 0.68), 3),
        model=" + ".join(models_used),
        summary_en=summary_en,
        summary_ar=summary_ar,
        details=details,
    )
    return sig, {"audio": details}
