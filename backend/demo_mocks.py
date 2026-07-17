"""Mocked agent outputs used when settings.demo_mode is True.

Lets the full pipeline + UI be exercised with zero API keys, per
REQUIREMENTS.md §5.4. Each agents/*.py function checks settings.demo_mode
first and calls the matching mock_* function here instead of a real API.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from backend.models import (
    DubbingResult,
    GlossaryResult,
    GlossaryTerm,
    QAResult,
    Segment,
    StyleGuidance,
    TranscriptResult,
    TranslationResult,
    VerificationResult,
    VerificationSegment,
)

# Real API calls take real time; without a fake delay here every step would
# resolve within milliseconds and the frontend's active/spinner/timer UI
# would never actually be visible during demo-mode rehearsal.
_STEP_DELAY_S = {
    "transcriber": 1.5,
    "glossary": 0.8,
    "context_advisor": 1.0,
    "translator": 1.6,
    "qa": 1.1,
    "dispatcher": 2.5,  # real ElevenLabs dubbing is the slowest step
    "verification": 0.8,
}


def mock_transcript() -> TranscriptResult:
    time.sleep(_STEP_DELAY_S["transcriber"])
    return TranscriptResult(
        segments=[
            Segment(start=0.0, end=3.2, speaker="Speaker 1", original_text="Welcome to the onboarding module."),
            Segment(start=3.2, end=7.5, speaker="Speaker 1", original_text="Today we'll cover our core product, Ekiden Cloud."),
            Segment(start=7.5, end=11.0, speaker="Speaker 1", original_text="Let's dive right in and hit the ground running."),
        ]
    )


def mock_glossary() -> GlossaryResult:
    time.sleep(_STEP_DELAY_S["glossary"])
    return GlossaryResult(terms=[GlossaryTerm(term="Ekiden Cloud", translation="エキデン クラウド")])


def mock_style_guidance() -> StyleGuidance:
    time.sleep(_STEP_DELAY_S["context_advisor"])
    return StyleGuidance(
        content_type="Corporate training / onboarding",
        target_audience="New employees",
        tone="Professional but warm, moderately formal",
        style_notes="Use clear instructional phrasing; avoid casual slang. This is not "
        "an advertisement -- keep the tone informative, not persuasive.",
    )


def mock_translation(transcript: TranscriptResult) -> TranslationResult:
    time.sleep(_STEP_DELAY_S["translator"])
    translations = [
        "オンボーディングモジュールへようこそ。",
        "本日は、私たちのコア製品であるエキデン クラウドについてご紹介します。",
        "早速始めましょう。",
    ]
    segments = [
        Segment(
            start=seg.start,
            end=seg.end,
            speaker=seg.speaker,
            original_text=seg.original_text,
            translated_text=translations[i] if i < len(translations) else seg.original_text,
        )
        for i, seg in enumerate(transcript.segments)
    ]
    return TranslationResult(segments=segments)


def mock_qa(translation: TranslationResult) -> QAResult:
    time.sleep(_STEP_DELAY_S["qa"])
    flags = [None, None, "idiom may not translate"]
    segments = [
        Segment(
            start=seg.start,
            end=seg.end,
            speaker=seg.speaker,
            original_text=seg.original_text,
            translated_text=seg.translated_text,
            flag=flags[i] if i < len(flags) else None,
        )
        for i, seg in enumerate(translation.segments)
    ]
    flagged = sum(1 for s in segments if s.flag)
    return QAResult(segments=segments, clean_count=len(segments) - flagged, flagged_count=flagged)


def mock_dubbing(
    video_path: Path, output_dir: Path, target_lang: str, voice_mode: str = "clone", tts_engine: str = "elevenlabs"
) -> DubbingResult:
    """No real dubbing in demo mode -- copy the original video as a stand-in result."""
    time.sleep(_STEP_DELAY_S["dispatcher"])
    output_path = output_dir / f"demo_dubbed_{target_lang}_{video_path.name}"
    shutil.copyfile(video_path, output_path)
    voice_ids = (
        {"Speaker 1": "demo-mock"} if voice_mode == "clone" else {"All speakers": f"demo-mock-{voice_mode}"}
    )
    return DubbingResult(
        voice_ids=voice_ids, video_path=output_path, status="dubbed", voice_mode=voice_mode, tts_engine=tts_engine
    )


def mock_verification(qa: QAResult) -> VerificationResult:
    """No real ElevenLabs transcript to fetch in demo mode -- report every
    segment as matched (there's nothing to actually check against)."""
    time.sleep(_STEP_DELAY_S["verification"])
    segments = [
        VerificationSegment(
            index=i,
            expected_text=seg.translated_text or "",
            actual_text=seg.translated_text or "",
            matched=True,
        )
        for i, seg in enumerate(qa.segments)
    ]
    return VerificationResult(
        matched_count=len(segments),
        mismatched_count=0,
        segments=segments,
        note="Demo mode -- not a real ElevenLabs check",
    )
