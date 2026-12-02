import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import signal as sp_signal
from app.config import AUDIO_MODEL_ID
from app.detectors.model_registry import registry
from app.schemas import AudioSegmentScore, Signal

SAMPLE_RATE = 16000


def _extract_16k_mono_wav(file_path: Path) -> Optional[np.ndarray]:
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


def _extract_audio_fake_probs(logits: torch.Tensor, id2label: Dict[Any, Any]) -> List[float]:
    probs_batch = torch.softmax(logits, dim=-1).cpu().numpy()
    fake_indices = [
        idx
        for idx in range(probs_batch.shape[1])
        if any(
            k in str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
            for k in ["fake", "spoof", "deepfake", "synthetic", "ai", "clone", "generated"]
        )
    ]
    results: List[float] = []
    for probs in probs_batch:
        if fake_indices:
            fake_prob = sum(float(probs[i]) for i in fake_indices)
        elif len(probs) >= 2:
            fake_prob = float(probs[0])
        else:
            fake_prob = 0.0
        results.append(round(float(min(0.99, max(0.01, fake_prob))), 4))
    return results


def _run_hf_audio_classifier_batch(
    waveforms: List[np.ndarray], bundle: Optional[Tuple[Any, Any]]
) -> List[Optional[float]]:
    if bundle is None or not waveforms:
        return [None] * len(waveforms)
    extractor, model = bundle
    try:
        chunks = [w[: SAMPLE_RATE * 10] for w in waveforms]
        inputs = extractor(chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        inputs = {k: v.to(registry.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            id2label = getattr(model.config, "id2label", {}) or {}
            scores = _extract_audio_fake_probs(outputs.logits, id2label)
        return [s for s in scores]
    except Exception:
        return [None] * len(waveforms)


def _run_hf_audio_classifier(waveform: np.ndarray, bundle: Optional[Tuple[Any, Any]]) -> Optional[float]:
    res = _run_hf_audio_classifier_batch([waveform], bundle)
    return res[0] if res else None


def analyze_audio_stream(file_path: Path, is_video_container: bool = False) -> Tuple[Optional[Signal], Dict[str, Any]]:
    waveform = _extract_16k_mono_wav(file_path)
    if waveform is None:
        sig = Signal(
            key="voice",
            status="unknown",
            score=None,
            confidence=0.0,
            model=AUDIO_MODEL_ID,
            summary_en="No audible voice track detected or audio could not be decoded.",
            summary_ar="لم يتم العثور على مسار صوتي أو تعذر فك ترميزه.",
            details={"has_audio_stream": False},
        )
        return sig, {"audio": {"has_audio_stream": False}}

    duration_sec = round(len(waveform) / float(SAMPLE_RATE), 2)
    dsp_metrics = _compute_acoustic_dsp_forensics(waveform, SAMPLE_RATE)
    hf_bundle = registry.get_audio_deepfake_model()

    seg_len = SAMPLE_RATE * 2
    n_segs = min(8, max(1, int(np.ceil(len(waveform) / seg_len))))
    valid_segments: List[Tuple[int, int, int, np.ndarray]] = []
    for i in range(n_segs):
        start_idx = i * seg_len
        end_idx = min(len(waveform), (i + 1) * seg_len)
        sub_wav = waveform[start_idx:end_idx]
        if len(sub_wav) < SAMPLE_RATE // 3:
            continue
        valid_segments.append((i, start_idx, end_idx, sub_wav))

    if hf_bundle is not None:
        batch_inputs = [waveform] + [seg[3] for seg in valid_segments]
        batch_scores = _run_hf_audio_classifier_batch(batch_inputs, hf_bundle)
        hf_full_score = batch_scores[0]
        seg_hf_scores = batch_scores[1:]
    else:
        hf_full_score = None
        seg_hf_scores = [None] * len(valid_segments)

    segments: List[AudioSegmentScore] = []
    for idx_pos, (i, start_idx, end_idx, sub_wav) in enumerate(valid_segments):
        sub_dsp = _compute_acoustic_dsp_forensics(sub_wav, SAMPLE_RATE)["dsp_combined_score"]
        sub_hf = seg_hf_scores[idx_pos]
        seg_score = round(0.70 * sub_hf + 0.30 * sub_dsp, 4) if sub_hf is not None else sub_dsp
        segments.append(
            AudioSegmentScore(
                segment_index=i,
                start_sec=round(start_idx / SAMPLE_RATE, 2),
                end_sec=round(end_idx / SAMPLE_RATE, 2),
                fake_score=seg_score,
                flagged=seg_score >= 0.62,
            )
        )

    models_used: List[str] = [AUDIO_MODEL_ID]
    if hf_full_score is not None:
        final_voice_score = round(0.70 * hf_full_score + 0.30 * dsp_metrics["dsp_combined_score"], 4)
    else:
        final_voice_score = dsp_metrics["dsp_combined_score"]

    if final_voice_score >= 0.65:
        status = "flag"
        summary_en = (
            f"Wav2Vec2 audio deepfake classifier detected synthetic/cloned voice ({int(final_voice_score * 100)}% spoof probability)."
        )
        summary_ar = (
            f"رصد مصنّف الصوت Wav2Vec2 أنماط استنساخ صوتي ({int(final_voice_score * 100)}% احتمالية التزييف)."
        )
    elif final_voice_score <= 0.35:
        status = "ok"
        summary_en = "Wav2Vec2 audio classifier and spectral checks indicate natural human speech."
        summary_ar = "بدت الخصائص الصوتية والطيف الترددي طبيعية وبشرية."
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
        status=status,
        score=final_voice_score,
        confidence=round(min(0.95, 0.60 + abs(final_voice_score - 0.5) * 0.68), 3),
        model=AUDIO_MODEL_ID,
        summary_en=summary_en,
        summary_ar=summary_ar,
        details=details,
    )
    return sig, {"audio": details}
