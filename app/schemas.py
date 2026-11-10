from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

Kind = Literal["video", "image", "audio", "text"]
Verdict = Literal["fake", "unsure", "ok"]
SignalKey = Literal["meta", "visual", "voice", "text", "scam"]
SignalStatus = Literal["flag", "ok", "unknown"]
ReportChannel = Literal["uae_ecrime", "tdra", "aman", "moi"]


class Signal(BaseModel):
    key: SignalKey
    status: SignalStatus
    score: Optional[float] = Field(default=None)
    confidence: float = Field(default=0.0)
    model: str = Field(default="heuristic")
    summary_en: str = Field(default="")
    summary_ar: str = Field(default="")
    details: Dict[str, Any] = Field(default_factory=dict)


class C2PAResult(BaseModel):
    present: bool = False
    valid: bool = False
    is_ai_generated: Optional[bool] = None
    trusted_capture: bool = False
    issuer: Optional[str] = None
    generator_tool: Optional[str] = None
    manifest_summary: str = "No C2PA Content Credentials manifest found."
    raw_manifest_excerpt: Optional[str] = None


class FrameScore(BaseModel):
    frame_index: int
    timestamp_sec: float
    fake_score: float
    deepfake_score: float
    ai_gen_score: float
    ela_score: float
    flagged: bool


class AudioSegmentScore(BaseModel):
    segment_index: int
    start_sec: float
    end_sec: float
    fake_score: float
    flagged: bool


class FusionBreakdown(BaseModel):
    fake_probability: float
    confidence_percent: int
    log_odds_sum: float
    max_signal_spread: float = 0.0
    disagreement_triggered: bool = False
    c2pa_override: Optional[str] = None
    weights_used: Dict[str, float] = Field(default_factory=dict)
    formula: str = "P = 1 / (1 + exp(-Σ w_i · ln(p_i / (1 - p_i))))"


class LocalizedExplanation(BaseModel):
    headline: str
    summary: str
    technical_summary: str
    recommended_actions: List[str]


class Explanations(BaseModel):
    en: LocalizedExplanation
    ar: LocalizedExplanation


class PrivacyAttestation(BaseModel):
    file_deleted: bool = True
    zero_retention: bool = True
    compute_device: str = "cpu"
    sha256_hash: str = ""


class AnalyzeResponse(BaseModel):
    verdict: Verdict
    signals: List[Signal]
    kind: Kind
    fake_probability: float
    confidence: float
    fusion: FusionBreakdown
    c2pa: C2PAResult
    forensics: Dict[str, Any] = Field(default_factory=dict)
    explanation: Explanations
    processing_time_ms: float
    privacy: PrivacyAttestation


class TextAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=20000)
    sender: Optional[str] = Field(default=None, max_length=128)
    lang: Literal["en", "ar", "auto"] = "auto"


class ReportRequest(BaseModel):
    verdict: Verdict
    kind: Kind
    sha256_hash: Optional[str] = Field(default=None, max_length=128, pattern=r"^[a-fA-F0-9]{0,64}$")
    fake_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    notes: Optional[str] = Field(default=None, max_length=1000)
    channel: ReportChannel = Field(default="uae_ecrime")
    consent_granted: bool = True


class ReportResponse(BaseModel):
    report_id: str
    status: str
    submitted_at: str
    channel_name_en: str
    channel_name_ar: str
    emergency_contacts: List[Dict[str, str]]
    evidence_hash: str
    summary_en: str
    summary_ar: str


class SampleItem(BaseModel):
    id: str
    title_en: str
    title_ar: str
    description_en: str
    description_ar: str
    kind: Kind
    expected_verdict: Verdict
    badge: str


class DeepfakeImageResponse(BaseModel):
    """
    Response for POST /deepfake/image — direct classification from the
    MLTest.ipynb deepfake-vs-real image model.
    """
    prediction: Literal["Fake", "Real"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    fake_probability: float = Field(..., ge=0.0, le=1.0)
    verdict: Verdict
    model: str
    compute_device: str
    processing_time_ms: float
    privacy: PrivacyAttestation


class FramePrediction(BaseModel):
    frame_index: int
    timestamp_seconds: float
    prediction: Literal["Fake", "Real"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    fake_probability: float = Field(..., ge=0.0, le=1.0)


class DeepfakeVideoResponse(BaseModel):
    """
    Response for POST /deepfake/video — per-frame chunk scores plus a single
    aggregated verdict (mean fake probability across sampled frames).
    """
    prediction: Literal["Fake", "Real"]
    verdict: Verdict
    mean_fake_probability: float = Field(..., ge=0.0, le=1.0)
    max_fake_probability: float = Field(..., ge=0.0, le=1.0)
    fake_frames: int = Field(..., ge=0)
    real_frames: int = Field(..., ge=0)
    total_frames: int = Field(..., ge=1)
    video_fps: float
    sample_interval_seconds: float
    frames: List[FramePrediction]
    model: str
    compute_device: str
    processing_time_ms: float
    privacy: PrivacyAttestation


class DeepfakeSegment(BaseModel):
    segment_index: int
    start_seconds: float
    prediction: Literal["AIVoice", "HumanVoice"]
    ai_probability: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class DeepfakeAudioResponse(BaseModel):
    """
    Response for POST /deep_fake_audio — chunked classification with the
    AudioModeTest model. The simple yes/no answer is `is_real_voice`:
    mean AI probability <= 0.50 means real (true); above that, fake (false).
    """
    prediction: Literal["Fake", "Real"]
    is_real_voice: bool
    mean_ai_probability: float = Field(..., ge=0.0, le=1.0)
    max_ai_probability: float = Field(..., ge=0.0, le=1.0)
    ai_segments: int = Field(..., ge=0)
    human_segments: int = Field(..., ge=0)
    total_segments: int = Field(..., ge=1)
    duration_seconds: float
    segment_seconds: float
    segments: List[DeepfakeSegment]
    model: str
    compute_device: str
    processing_time_ms: float
    privacy: PrivacyAttestation
