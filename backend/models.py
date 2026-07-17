"""Plain dataclasses passed between pipeline steps.

No HTTP/JSON-framework imports here on purpose -- these are the shapes any
frontend (web, CLI, notebook) works with when calling backend.pipeline directly.
Every dataclass is a plain dataclass, so `dataclasses.asdict()` is enough for
the API layer to serialize them to JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

FlagReason = str  # "check terminology" | "check tone" | "idiom may not translate" | None


@dataclass
class Segment:
    start: float
    end: float
    speaker: str
    original_text: str
    translated_text: str | None = None
    flag: FlagReason | None = None


@dataclass
class GlossaryTerm:
    term: str
    translation: str


@dataclass
class TranscriptResult:
    segments: list[Segment]


@dataclass
class GlossaryResult:
    terms: list[GlossaryTerm]


@dataclass
class StyleGuidance:
    """Context Advisor's output -- classifies content type/audience/tone from
    the transcript BEFORE translation, so the Translator can match register to
    actual purpose (formal HR content vs. a punchy ad vs. an instructional
    course) instead of translating every video the same generic way.
    """

    content_type: str
    target_audience: str
    tone: str
    style_notes: str


@dataclass
class TranslationResult:
    segments: list[Segment]


@dataclass
class QAResult:
    segments: list[Segment]
    clean_count: int
    flagged_count: int


@dataclass
class DubbingResult:
    # In "clone" voice_mode: speaker label (e.g. "Speaker 1") -> ElevenLabs
    # Instant Voice Clone id, one clone per distinct speaker. In "male"/
    # "female" voice_mode: a single entry keyed "All speakers" -> one shared
    # ElevenLabs Voice Library voice id used for the whole video, see
    # dispatcher.py.
    voice_ids: dict[str, str]
    video_path: Path
    status: str
    # "clone" (default, per-speaker cloning) | "male" | "female" (whole video
    # voiced in one shared ElevenLabs Voice Library voice instead)
    voice_mode: str = "clone"
    # segment index -> its own cut clip (sliced from combined_audio_paths[speaker]),
    # used by audio_assembly.py to place/mix each segment at its video timestamp
    clip_paths: dict[int, Path] = field(default_factory=dict)
    # speaker label -> that speaker's text-to-speech-with-timestamps synthesis
    # covering all of THEIR segments in one call, kept around so Verification
    # can transcribe it ONCE per speaker instead of once per segment
    combined_audio_paths: dict[str, Path] = field(default_factory=dict)
    # segment index -> (start, end) seconds WITHIN
    # combined_audio_paths[that segment's speaker] (not video time) -- the
    # character-alignment-derived boundaries used both to cut clip_paths and
    # to bucket Verification's transcription per segment
    segment_audio_windows: dict[int, tuple[float, float]] = field(default_factory=dict)
    # segment index -> the group label key used in voice_ids/combined_audio_paths
    # for that segment. In "clone" voice_mode this equals the segment's own
    # `speaker` field (one group per real speaker); in "male"/"female" mode
    # every segment maps to the single "All speakers" key instead.
    # Verification MUST use this, not re-derive a group from `speaker` --
    # they diverge in preset voice_mode (see backend/verification.py).
    segment_group: dict[int, str] = field(default_factory=dict)
    # True if the original video's background music/ambience (via ElevenLabs
    # stem-separation) was mixed into the final output instead of being
    # discarded along with the original dialogue. Always True for a real
    # (non-demo) run; False in demo mode, where no real separation happens.
    background_preserved: bool = False
    # "elevenlabs" (default) | "web" (free, edge-tts, zero ElevenLabs calls
    # -- no cloning, no background preservation, no Verification either).
    # Verification.py checks this to skip its ElevenLabs Speech-to-Text call
    # entirely when "web", to keep that mode's "no ElevenLabs call" promise.
    tts_engine: str = "elevenlabs"


@dataclass
class VerificationSegment:
    index: int
    expected_text: str  # our QA-approved translated_text -- what we submitted
    actual_text: str  # ElevenLabs' own stored transcript for this dub -- what it actually voiced
    matched: bool


@dataclass
class VerificationResult:
    """Deterministic, code-only check (NOT a Kimi/LLM step on purpose --
    text-equality is a matching problem, not a reasoning problem, and using
    an LLM to judge "do these match" would make the proof itself less
    trustworthy, not more) that the words ElevenLabs actually voiced are the
    words our QA-approved translation said. Closes the loop claimed in
    REQUIREMENTS.md section 8 with evidence instead of just an architectural promise.
    """

    matched_count: int
    mismatched_count: int
    segments: list[VerificationSegment]
    note: str = ""


@dataclass
class PipelineResult:
    target_lang: str
    llm_provider: str  # which provider ran glossary/context_advisor/translator/qa (steps
                        # 2-5): "kimi" | "gemini" -- Transcriber (step 1) always runs on
                        # Gemini regardless of this value, see transcriber.py
    transcript: TranscriptResult
    glossary: GlossaryResult
    style_guidance: StyleGuidance
    translation: TranslationResult
    qa: QAResult
    dubbing: DubbingResult
    verification: VerificationResult


@dataclass
class StepProgress:
    step: str
    state: str  # "active" | "done" | "error"
    preview: str = ""


ProgressCallback = Optional[Callable[[StepProgress], None]]
