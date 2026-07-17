"""Step 1: Transcriber -- extract timestamped, speaker-labeled transcript. No translation."""

from __future__ import annotations

from pathlib import Path

from backend import audio_assembly, demo_mocks, llm_provider
from backend.config import settings
from backend.elevenlabs_client import speech_to_text
from backend.models import Segment, TranscriptResult
from backend.prompts import TRANSCRIBER_STRUCTURE_PROMPT, TRANSCRIBER_VIDEO_PROMPT


def _parse_segments(data: dict) -> list[Segment]:
    return [
        Segment(
            start=float(s["start"]),
            end=float(s["end"]),
            speaker=s.get("speaker", "Speaker 1"),
            original_text=s["original_text"],
        )
        for s in data.get("segments", [])
    ]


def transcribe(video_path: Path) -> TranscriptResult:
    """Always transcribes via Gemini Vertex AI, unconditionally -- independent
    of the Kimi/Gemini switch that governs the other 4 reasoning steps, and
    NOT gated by ALLOW_PROVIDER_SWITCH (see CLAUDE.md). Requires Gemini/Vertex
    credentials to be valid on every non-demo run, even when the other 4
    steps are running on Kimi.
    """
    if settings.demo_mode:
        return demo_mocks.mock_transcript()

    if settings.use_audio_fallback:
        raw_transcript = speech_to_text(video_path)
        data = llm_provider.complete_json(TRANSCRIBER_STRUCTURE_PROMPT, raw_transcript, provider="gemini")
    else:
        # gemini_client.transcribe_video() hardcodes mime_type="video/mp4" --
        # normalize to MP4/H.264/AAC first so that label is actually true,
        # instead of sending Gemini raw bytes from whatever container/codec
        # the user uploaded. No-ops (returns video_path unchanged) if the
        # source already qualifies.
        normalized_path = video_path.with_name(video_path.stem + "_gemini_input.mp4")
        normalized_path = audio_assembly.ensure_h264_aac_mp4(video_path, normalized_path)
        try:
            data = llm_provider.transcribe_video(TRANSCRIBER_VIDEO_PROMPT, normalized_path)
        finally:
            if normalized_path != video_path:
                normalized_path.unlink(missing_ok=True)

    return TranscriptResult(segments=_parse_segments(data))
