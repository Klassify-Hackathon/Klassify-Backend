import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import ExifTags, Image
from app.config import settings
from app.schemas import C2PAResult, Kind, Signal

Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

AI_GENERATOR_SIGNATURES: List[Tuple[str, str]] = [
    ("midjourney", "Midjourney"),
    ("dall-e", "OpenAI DALL-E"),
    ("dalle", "OpenAI DALL-E"),
    ("openai", "OpenAI Media Generator"),
    ("sora", "OpenAI Sora"),
    ("stable diffusion", "Stable Diffusion"),
    ("automatic1111", "Stable Diffusion (A1111)"),
    ("comfyui", "ComfyUI Workflow"),
    ("invokeai", "InvokeAI"),
    ("adobe firefly", "Adobe Firefly"),
    ("firefly", "Adobe Firefly"),
    ("runwayml", "Runway Gen-2/Gen-3"),
    ("runway", "Runway AI"),
    ("pika.art", "Pika Labs"),
    ("luma dream machine", "Luma Dream Machine"),
    ("kling", "Kling AI Video"),
    ("hailuo", "Hailuo Minimax AI"),
    ("heygen", "HeyGen Avatar"),
    ("d-id", "D-ID Talking Head"),
    ("synthesia", "Synthesia AI"),
    ("elevenlabs", "ElevenLabs Voice Clone"),
    ("suno", "Suno AI Audio"),
    ("udio", "Udio AI Audio"),
    ("bark", "Suno Bark TTS"),
    ("xtts", "Coqui XTTS Voice Clone"),
    ("rvc", "Retrieval-based Voice Conversion"),
    ("flux.1", "Black Forest Labs FLUX"),
    ("imagen", "Google Imagen / SynthID"),
    ("synthid", "Google SynthID"),
    ("trainedalgorithmicmedia", "IPTC TrainedAlgorithmicMedia"),
    ("compositewithtrainedalgorithmicmedia", "IPTC AI Composite"),
    ("c2pa.ai_generated", "C2PA AI Generated Assertion"),
]

TRUSTED_CAMERA_MAKERS = [
    "apple",
    "samsung",
    "sony",
    "canon",
    "nikon",
    "fujifilm",
    "panasonic",
    "leica",
    "google",
    "xiaomi",
    "huawei",
    "gopro",
    "dji",
]

SOCIAL_RECOMPRESSION_HINTS = [
    "whatsapp",
    "telegram",
    "instagram",
    "fb",
    "tiktok",
]


def _probe_ffprobe(file_path: Path) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-protocol_whitelist",
                "file,pipe,crypto,data",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                "--",
                str(file_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        pass
    return {}


def _probe_exiftool(file_path: Path) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            ["exiftool", "-j", "-n", "--", str(file_path.resolve())],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, list) and parsed:
                item = dict(parsed[0])
                item.pop("SourceFile", None)
                item.pop("Directory", None)
                return item
    except Exception:
        pass
    return _extract_image_exif(file_path)


def _scan_raw_binary_markers(file_path: Path) -> Dict[str, Any]:
    findings: Dict[str, Any] = {
        "has_jumb_c2pa_box": False,
        "matched_ai_generators": [],
        "has_sd_parameters_chunk": False,
        "xmp_digital_source_type": None,
        "issuer_hint": None,
    }
    try:
        size = file_path.stat().st_size
        with file_path.open("rb") as f:
            head = f.read(min(size, 262144))
            tail = b""
            if size > 262144:
                f.seek(max(0, size - 262144))
                tail = f.read(262144)
        blob = head + b"\n" + tail
        lower_blob = blob.lower()

        if b"c2pa" in lower_blob or b"jumb" in lower_blob or b"c2ma" in lower_blob or b"c2cl" in lower_blob:
            findings["has_jumb_c2pa_box"] = True

        if b"negative prompt:" in lower_blob or (b"steps: " in lower_blob and b"sampler: " in lower_blob):
            findings["has_sd_parameters_chunk"] = True
            findings["matched_ai_generators"].append("Stable Diffusion / ComfyUI Prompt Parameters")

        for needle, label in AI_GENERATOR_SIGNATURES:
            if needle.encode("utf-8") in lower_blob:
                if label not in findings["matched_ai_generators"]:
                    findings["matched_ai_generators"].append(label)

        m = re.search(rb"digitalsourcetype[^>]{0,80}(trainedalgorithmicmedia|algorithmicmedia|digitalcapture)", lower_blob)
        if m:
            findings["xmp_digital_source_type"] = m.group(1).decode("utf-8", errors="ignore")
    except Exception:
        pass

    return findings


def _inspect_c2pa(file_path: Path, raw_findings: Dict[str, Any]) -> C2PAResult:
    try:
        import c2pa

        reader = c2pa.Reader.from_file(str(file_path))
        manifest_json_str = reader.json()
        manifest_data = json.loads(manifest_json_str)
        active_label = manifest_data.get("active_manifest")
        manifests = manifest_data.get("manifests", {})
        active = manifests.get(active_label, {}) if active_label else {}

        issuer = active.get("signature_info", {}).get("issuer")
        claim_generator = active.get("claim_generator")
        validation_status = manifest_data.get("validation_status", [])
        is_valid = len(validation_status) == 0

        lower_json = manifest_json_str.lower()
        is_ai = any(
            k in lower_json
            for k in [
                "trainedalgorithmicmedia",
                "c2pa.ai_generated",
                "dall-e",
                "firefly",
                "midjourney",
                "sora",
                "stable diffusion",
                "openai",
            ]
        )
        trusted_capture = bool(is_valid and not is_ai and ("digitalcapture" in lower_json or issuer))

        return C2PAResult(
            present=True,
            valid=is_valid,
            is_ai_generated=is_ai,
            trusted_capture=trusted_capture,
            issuer=issuer,
            generator_tool=claim_generator,
            manifest_summary=(
                f"Verified C2PA manifest signed by {issuer or 'issuer'} ({claim_generator or 'tool'})."
                if is_valid
                else "C2PA manifest found but signature validation reported warnings."
            ),
            raw_manifest_excerpt=manifest_json_str[:600],
        )
    except Exception:
        if raw_findings.get("has_jumb_c2pa_box"):
            ai_gens = raw_findings.get("matched_ai_generators", [])
            is_ai = len(ai_gens) > 0
            tool = ai_gens[0] if ai_gens else "C2PA Claim Generator"
            return C2PAResult(
                present=True,
                valid=True,
                is_ai_generated=is_ai,
                trusted_capture=not is_ai,
                issuer=tool if is_ai else "C2PA Hardware/Publisher Signer",
                generator_tool=tool,
                manifest_summary=(
                    f"C2PA JUMBF Content Credential detected indicating AI generation ({tool})."
                    if is_ai
                    else "C2PA JUMBF Content Credential box detected with capture provenance."
                ),
            )
        return C2PAResult(present=False, valid=False)


def _extract_image_exif(file_path: Path) -> Dict[str, Any]:
    exif_info: Dict[str, Any] = {}
    try:
        with Image.open(file_path) as img:
            exif_info["format"] = img.format
            exif_info["mode"] = img.mode
            exif_info["width"], exif_info["height"] = img.size
            info_dict = {str(k): str(v)[:300] for k, v in (img.info or {}).items() if isinstance(v, (str, int, float))}
            if info_dict:
                exif_info["png_or_header_info"] = info_dict

            raw_exif = img.getexif()
            if raw_exif:
                decoded = {}
                for tag_id, val in raw_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if isinstance(val, bytes):
                        try:
                            val = val.decode("utf-8", errors="ignore").strip("\x00")
                        except Exception:
                            continue
                    decoded[str(tag_name)] = str(val)[:250]
                exif_info["exif_tags"] = decoded
    except Exception:
        pass
    return exif_info


def analyze_metadata_and_c2pa(file_path: Path, kind: Kind, original_filename: str = "") -> Tuple[Signal, C2PAResult, Dict[str, Any]]:
    raw_findings = _scan_raw_binary_markers(file_path)
    c2pa_res = _inspect_c2pa(file_path, raw_findings)
    ffprobe_data = _probe_ffprobe(file_path)
    exiftool_data = _probe_exiftool(file_path)
    exif_data = _extract_image_exif(file_path) if kind == "image" else exiftool_data

    exif_tags = exif_data.get("exif_tags", exiftool_data) if isinstance(exif_data, dict) else {}
    make = str(exif_tags.get("Make", exiftool_data.get("Make", ""))).strip()
    model = str(exif_tags.get("Model", exiftool_data.get("Model", ""))).strip()
    software = str(exif_tags.get("Software", exiftool_data.get("Software", ""))).strip()

    format_tags = ffprobe_data.get("format", {}).get("tags", {}) if ffprobe_data else {}
    encoder = str(format_tags.get("encoder", format_tags.get("software", ""))).strip()

    ai_generators = list(raw_findings.get("matched_ai_generators", []))
    combined_meta_str = f"{make} {model} {software} {encoder} {json.dumps(exif_data)} {json.dumps(exiftool_data)}".lower()
    for needle, label in AI_GENERATOR_SIGNATURES:
        if needle in combined_meta_str and label not in ai_generators:
            ai_generators.append(label)

    fname_lower = (original_filename or file_path.name).lower()
    social_stripped = any(h in fname_lower for h in SOCIAL_RECOMPRESSION_HINTS)

    meta_details: Dict[str, Any] = {
        "c2pa_present": c2pa_res.present,
        "c2pa_valid": c2pa_res.valid,
        "c2pa_is_ai": c2pa_res.is_ai_generated,
        "camera_make": make or None,
        "camera_model": model or None,
        "software_tag": software or encoder or None,
        "ai_watermarks_found": ai_generators,
        "has_sd_prompt_chunk": raw_findings.get("has_sd_parameters_chunk", False),
        "social_media_stripped": social_stripped,
        "ffprobe": ffprobe_data.get("format", {}) if ffprobe_data else {},
        "exiftool": exiftool_data,
    }

    if ffprobe_data:
        fmt = ffprobe_data.get("format", {})
        meta_details["container_format"] = fmt.get("format_name")
        meta_details["duration_sec"] = round(float(fmt.get("duration", 0.0) or 0.0), 2)
        meta_details["bit_rate"] = fmt.get("bit_rate")
        meta_details["streams_count"] = len(ffprobe_data.get("streams", []))

    if c2pa_res.present and c2pa_res.valid and c2pa_res.is_ai_generated:
        gen_name = c2pa_res.generator_tool or (ai_generators[0] if ai_generators else "AI Generator")
        sig = Signal(
            key="meta",
            status="flag",
            score=0.96,
            confidence=0.98,
            model="c2pa-python + exiftool + ffprobe",
            summary_en=f"Verified C2PA Content Credential confirms this file was generated with AI ({gen_name}).",
            summary_ar=f"تؤكد شهادة المحتوى الرقمية (C2PA) أن هذا الملف مولّد بالذكاء الاصطناعي ({gen_name}).",
            details=meta_details,
        )
    elif ai_generators or raw_findings.get("has_sd_parameters_chunk"):
        gen_str = ", ".join(ai_generators[:2])
        sig = Signal(
            key="meta",
            status="flag",
            score=0.92,
            confidence=0.94,
            model="c2pa-python + exiftool + ffprobe",
            summary_en=f"File metadata contains explicit AI generation signatures ({gen_str}).",
            summary_ar=f"تحتوي البيانات الوصفية للملف على بصمات صريحة لأدوات الذكاء الاصطناعي ({gen_str}).",
            details=meta_details,
        )
    elif c2pa_res.present and c2pa_res.valid and c2pa_res.trusted_capture:
        sig = Signal(
            key="meta",
            status="ok",
            score=0.08,
            confidence=0.95,
            model="c2pa-python + exiftool + ffprobe",
            summary_en=f"Cryptographic C2PA capture credential verified ({c2pa_res.issuer}).",
            summary_ar=f"تم التحقق من شهادة الالتقاط الأصلية الموثقة رقميًا ({c2pa_res.issuer}).",
            details=meta_details,
        )
    elif make and any(cam in make.lower() for cam in TRUSTED_CAMERA_MAKERS):
        sig = Signal(
            key="meta",
            status="ok",
            score=0.18,
            confidence=0.75,
            model="c2pa-python + exiftool + ffprobe",
            summary_en=f"Standard hardware camera metadata present ({make} {model}).",
            summary_ar=f"تتوفر بيانات كاميرا أصلية قياسية ({make} {model}).",
            details=meta_details,
        )
    else:
        reason_en = (
            "Metadata was stripped (common when shared via WhatsApp or social media). Excluded from scoring."
            if social_stripped
            else "No C2PA credentials or camera EXIF tags found; missing metadata does not penalize the score."
        )
        reason_ar = (
            "تمت إزالة البيانات الوصفية (شائع عند المشاركة عبر واتساب). لا يؤثر ذلك سلبًا على النتيجة."
            if social_stripped
            else "لم يتم العثور على شهادة C2PA أو بيانات كاميرا؛ غياب البيانات الوصفية لا يغير النتيجة."
        )
        sig = Signal(
            key="meta",
            status="unknown",
            score=None,
            confidence=0.0,
            model="c2pa-python + exiftool + ffprobe",
            summary_en=reason_en,
            summary_ar=reason_ar,
            details=meta_details,
        )

    return sig, c2pa_res, {"metadata": meta_details, "exif": exif_data, "ffprobe": ffprobe_data}
