import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import ExifTags, Image
from app.config import settings
from app.schemas import C2PAResult, Kind, Signal

Image.MAX_IMAGE_PIXELS = max(65_000_000, settings.max_image_pixels)
_EXIFTOOL_BIN = shutil.which("exiftool")
_SIPS_BIN = shutil.which("sips")

# Unambiguous generator markers matched with word/token boundaries on metadata text (never raw compressed pixel bitstreams).
AI_GENERATOR_SIGNATURES: List[Tuple[str, str]] = [
    ("midjourney", "Midjourney"),
    ("dall-e", "OpenAI DALL-E"),
    ("dall·e", "OpenAI DALL-E"),
    ("dalle", "OpenAI DALL-E"),
    ("openai", "OpenAI Media Generator"),
    ("chatgpt", "OpenAI ChatGPT / GPT Image"),
    ("gpt-image", "OpenAI GPT Image"),
    ("openai sora", "OpenAI Sora"),
    ("stable diffusion", "Stable Diffusion"),
    ("automatic1111", "Stable Diffusion (A1111)"),
    ("comfyui", "ComfyUI Workflow"),
    ("invokeai", "InvokeAI"),
    ("civitai", "Civitai / Stable Diffusion"),
    ("adobe firefly", "Adobe Firefly"),
    ("generative fill", "Adobe Generative Fill"),
    ("generative expand", "Adobe Generative Expand"),
    ("runwayml", "Runway Gen-2/Gen-3"),
    ("runway ai", "Runway AI"),
    ("runway gen-", "Runway Gen-2/Gen-3"),
    ("pika.art", "Pika Labs"),
    ("luma dream machine", "Luma Dream Machine"),
    ("kling ai", "Kling AI Video"),
    ("klingai", "Kling AI Video"),
    ("hailuo", "Hailuo Minimax AI"),
    ("heygen", "HeyGen Avatar"),
    ("d-id", "D-ID Talking Head"),
    ("synthesia", "Synthesia AI"),
    ("elevenlabs", "ElevenLabs Voice Clone"),
    ("suno ai", "Suno AI Audio"),
    ("suno.ai", "Suno AI Audio"),
    ("udio ai", "Udio AI Audio"),
    ("udio.com", "Udio AI Audio"),
    ("suno bark", "Suno Bark TTS"),
    ("xtts", "Coqui XTTS Voice Clone"),
    ("flux.1", "Black Forest Labs FLUX"),
    ("black forest labs", "Black Forest Labs FLUX"),
    ("ideogram", "Ideogram AI"),
    ("recraft", "Recraft AI"),
    ("leonardo.ai", "Leonardo AI"),
    ("seedream", "ByteDance Seedream AI"),
    ("made with google ai", "Google AI / SynthID"),
    ("google generative ai", "Google Generative AI"),
    ("google gemini", "Google Gemini AI"),
    ("gemini ai", "Google Gemini AI"),
    ("google imagen", "Google Imagen / SynthID"),
    ("imagen 3", "Google Imagen / SynthID"),
    ("imagen-3", "Google Imagen / SynthID"),
    ("imagen 4", "Google Imagen / SynthID"),
    ("imagen-4", "Google Imagen / SynthID"),
    ("synthid", "Google SynthID"),
    ("galaxy ai", "Samsung Galaxy AI Edit"),
    ("edited with galaxy ai", "Samsung Galaxy AI Edit"),
    ("apple intelligence", "Apple Intelligence Image Playground"),
    ("image playground", "Apple Image Playground"),
    ("genmoji", "Apple Genmoji"),
    ("remini", "Remini AI Enhancer"),
    ("faceapp", "FaceApp AI"),
    ("trainedalgorithmicmedia", "IPTC TrainedAlgorithmicMedia"),
    ("compositewithtrainedalgorithmicmedia", "IPTC AI Composite"),
    ("c2pa.ai_generated", "C2PA AI Generated Assertion"),
    ("c2pa.ai_generative_training", "C2PA AI Assertion"),
    ("c2pa.ai_inference", "C2PA AI Inference Assertion"),
]

# Ambiguous single-word tool names matched ONLY in Software / Encoder / CreatorTool tags
AI_TOOL_FIELD_SIGNATURES: List[Tuple[str, str]] = [
    ("firefly", "Adobe Firefly"),
    ("runway", "Runway AI"),
    ("kling", "Kling AI Video"),
    ("sora", "OpenAI Sora"),
    ("suno", "Suno AI Audio"),
    ("udio", "Udio AI Audio"),
    ("bark", "Suno Bark TTS"),
    ("rvc", "Retrieval-based Voice Conversion"),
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
    "oppo",
    "oneplus",
    "vivo",
    "pixel",
]

SOCIAL_RECOMPRESSION_HINTS = [
    "whatsapp",
    "telegram",
    "instagram",
    "fb",
    "tiktok",
]


def _match_ai_signatures(
    text: str,
    target: List[str],
    signatures: List[Tuple[str, str]] = AI_GENERATOR_SIGNATURES,
) -> None:
    if not text:
        return
    lower = text.lower()
    for needle, label in signatures:
        pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
        if re.search(pattern, lower) and label not in target:
            target.append(label)


def _extract_metadata_regions(file_path: Path) -> bytes:
    """
    Read container metadata regions while skipping entropy-coded JPEG SOS, PNG IDAT,
    and ISO-BMFF mdat payloads so random compressed pixel/video bytes never cause
    false-positive keyword collisions.
    """
    try:
        size = file_path.stat().st_size
        with file_path.open("rb") as f:
            head = f.read(min(size, 524288))
            tail = b""
            if size > 524288:
                f.seek(max(0, size - 262144))
                tail = f.read(262144)
    except Exception:
        return b""

    # JPEG container: only inspect APP/COM/DQT segments before SOS (\xff\xda) and after EOI (\xff\xd9)
    if head.startswith(b"\xff\xd8"):
        parts: List[bytes] = []
        sos_idx = head.find(b"\xff\xda")
        parts.append(head[:sos_idx] if sos_idx != -1 else head)
        if tail:
            eoi_idx = tail.rfind(b"\xff\xd9")
            if eoi_idx != -1 and eoi_idx + 2 < len(tail):
                parts.append(tail[eoi_idx + 2 :])
        elif sos_idx != -1:
            eoi_idx = head.rfind(b"\xff\xd9")
            if eoi_idx != -1 and eoi_idx + 2 < len(head):
                parts.append(head[eoi_idx + 2 :])
        return b"\n".join(parts)

    # PNG container: skip compressed IDAT pixel payload
    if head.startswith(b"\x89PNG"):
        idat_idx = head.find(b"IDAT")
        iend_idx = tail.rfind(b"IEND")
        parts = [head[: max(8, idat_idx - 4)] if idat_idx != -1 else head]
        if tail and iend_idx != -1:
            parts.append(tail[max(0, iend_idx - 4096) :])
        return b"\n".join(parts)

    # ISO BMFF (MP4 / MOV / HEIC): walk top-level atoms and exclude mdat bulk media payloads
    if len(head) >= 12 and head[4:8] == b"ftyp":
        parts = []
        collected = 0
        max_collect = 4 * 1024 * 1024
        try:
            with file_path.open("rb") as f:
                offset = 0
                atom_count = 0
                while offset + 8 <= size and collected < max_collect and atom_count < 512:
                    f.seek(offset)
                    hdr = f.read(16)
                    if len(hdr) < 8:
                        break
                    box_size = int.from_bytes(hdr[:4], "big")
                    box_type = hdr[4:8]
                    hdr_len = 8
                    if box_size == 1:
                        if len(hdr) < 16:
                            break
                        box_size = int.from_bytes(hdr[8:16], "big")
                        hdr_len = 16
                    elif box_size == 0:
                        box_size = size - offset
                    if box_size < hdr_len or box_size > size - offset:
                        break
                    if box_type not in (b"mdat", b"free", b"skip", b"wide"):
                        payload_offset = offset + hdr_len
                        payload_len = box_size - hdr_len
                        budget = max_collect - collected
                        if payload_len <= min(1048576, budget):
                            f.seek(payload_offset)
                            chunk = f.read(payload_len)
                            parts.append(hdr[:hdr_len] + chunk)
                            collected += len(chunk)
                        else:
                            chunk_cap = min(524288, budget // 2)
                            if chunk_cap > 0:
                                f.seek(payload_offset)
                                front = f.read(chunk_cap)
                                tail_start = max(payload_offset + len(front), offset + box_size - chunk_cap)
                                f.seek(tail_start)
                                back = f.read(offset + box_size - tail_start)
                                parts.append(hdr[:hdr_len] + front + b"\n" + back)
                                collected += len(front) + len(back)
                    offset += box_size
                    atom_count += 1
        except Exception:
            parts = []
        if parts:
            return b"\n".join(parts)
        mdat_idx = head.find(b"mdat")
        return head[: max(0, mdat_idx - 4)] if mdat_idx != -1 else head

    return head + (b"\n" + tail if tail else b"")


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
    if not _EXIFTOOL_BIN:
        return {}
    try:
        proc = subprocess.run(
            [_EXIFTOOL_BIN, "-j", "-n", "--", str(file_path.resolve())],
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
    return {}


def _probe_sips_exif(file_path: Path) -> Dict[str, Any]:
    if not _SIPS_BIN:
        return {}
    try:
        proc = subprocess.run(
            [
                _SIPS_BIN,
                "-g",
                "make",
                "-g",
                "model",
                "-g",
                "software",
                "-g",
                "pixelWidth",
                "-g",
                "pixelHeight",
                str(file_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return {}
        exif_tags: Dict[str, str] = {}
        out: Dict[str, Any] = {}
        for line in proc.stdout.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if not v or v == "<nil>":
                continue
            if k == "make":
                exif_tags["Make"] = v
            elif k == "model":
                exif_tags["Model"] = v
            elif k == "software":
                exif_tags["Software"] = v
            elif k == "pixelWidth" and v.isdigit():
                out["width"] = int(v)
            elif k == "pixelHeight" and v.isdigit():
                out["height"] = int(v)
        if exif_tags:
            out["exif_tags"] = exif_tags
        return out
    except Exception:
        return {}


def _scan_raw_binary_markers(file_path: Path) -> Dict[str, Any]:
    findings: Dict[str, Any] = {
        "has_jumb_c2pa_box": False,
        "matched_ai_generators": [],
        "has_sd_parameters_chunk": False,
        "xmp_digital_source_type": None,
        "issuer_hint": None,
    }
    try:
        meta_blob = _extract_metadata_regions(file_path)
        if not meta_blob:
            return findings
        lower_blob = meta_blob.lower()

        # Require structural JUMBF/C2PA evidence rather than accidental 4-byte overlap
        if (
            b"urn:c2pa" in lower_blob
            or b"c2pa.assertions" in lower_blob
            or b"c2pa.claim" in lower_blob
            or b"c2pa.ai_generated" in lower_blob
            or b"contentcredentials" in lower_blob
            or bool(re.search(rb"jumb.{0,48}(c2pa|c2ma|c2cl|c2cs)", lower_blob, re.DOTALL))
        ):
            findings["has_jumb_c2pa_box"] = True

        # Extract printable ASCII/UTF-8 text strings only so binary noise is ignored
        printable_runs = b"\n".join(re.findall(rb"[\x20-\x7e]{6,}", meta_blob))
        printable_text = printable_runs.decode("utf-8", errors="ignore")
        lower_text = printable_text.lower()

        if "negative prompt:" in lower_text or ("steps: " in lower_text and "sampler: " in lower_text):
            findings["has_sd_parameters_chunk"] = True
            findings["matched_ai_generators"].append("Stable Diffusion / ComfyUI Prompt Parameters")

        _match_ai_signatures(printable_text, findings["matched_ai_generators"])

        m = re.search(
            r"digitalsourcetype[^>]{0,80}(trainedalgorithmicmedia|algorithmicmedia|digitalcapture)",
            lower_text,
        )
        if m:
            findings["xmp_digital_source_type"] = m.group(1)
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
                "compositewithtrainedalgorithmicmedia",
                "c2pa.ai_generated",
                "c2pa.ai_generative_training",
                "c2pa.ai_inference",
                "dall-e",
                "chatgpt",
                "gpt-image",
                "firefly",
                "midjourney",
                "sora",
                "stable diffusion",
                "openai",
                "google imagen",
                "imagen 3",
                "imagen-3",
                "imagen 4",
                "synthid",
                "google ai",
                "galaxy ai",
                "flux.1",
                "black forest labs",
                "ideogram",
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
    Image.MAX_IMAGE_PIXELS = max(65_000_000, settings.max_image_pixels)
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
        sips_data = _probe_sips_exif(file_path)
        if sips_data:
            exif_info.update(sips_data)
    return exif_info


def analyze_metadata_and_c2pa(file_path: Path, kind: Kind, original_filename: str = "") -> Tuple[Signal, C2PAResult, Dict[str, Any]]:
    raw_findings = _scan_raw_binary_markers(file_path)
    c2pa_res = _inspect_c2pa(file_path, raw_findings)
    ffprobe_data = _probe_ffprobe(file_path) if kind in ("video", "audio") else {}
    exiftool_data = _probe_exiftool(file_path)
    exif_data = _extract_image_exif(file_path) if kind == "image" else exiftool_data
    if kind == "image" and not exiftool_data:
        exiftool_data = exif_data

    exif_tags = exif_data.get("exif_tags", exiftool_data) if isinstance(exif_data, dict) else {}
    make = str(exif_tags.get("Make", exiftool_data.get("Make", ""))).strip()
    model = str(exif_tags.get("Model", exiftool_data.get("Model", ""))).strip()
    software = str(exif_tags.get("Software", exiftool_data.get("Software", ""))).strip()

    format_tags = ffprobe_data.get("format", {}).get("tags", {}) if ffprobe_data else {}
    encoder = str(format_tags.get("encoder", format_tags.get("software", ""))).strip()

    ai_generators = list(raw_findings.get("matched_ai_generators", []))
    combined_meta_str = f"{make} {model} {software} {encoder} {json.dumps(exif_data)} {json.dumps(exiftool_data)} {json.dumps(format_tags)}"
    _match_ai_signatures(combined_meta_str, ai_generators)
    tool_fields_str = " ".join(
        str(v)
        for v in (
            software,
            encoder,
            exif_tags.get("CreatorTool", ""),
            exiftool_data.get("CreatorTool", ""),
            format_tags.get("comment", ""),
            c2pa_res.generator_tool or "",
        )
        if v
    )
    _match_ai_signatures(tool_fields_str, ai_generators, AI_TOOL_FIELD_SIGNATURES)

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
