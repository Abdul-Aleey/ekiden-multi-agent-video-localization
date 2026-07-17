"""Step 4: Translator -- translate every segment using the glossary and
Context Advisor's style guidance, preserving timing.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from backend import demo_mocks, llm_provider
from backend.config import settings
from backend.models import GlossaryResult, Segment, StyleGuidance, TranscriptResult, TranslationResult
from backend.prompts import TRANSLATOR_PROMPT


def translate(
    transcript: TranscriptResult,
    glossary: GlossaryResult,
    style: StyleGuidance,
    target_lang: str,
    provider: str,
) -> TranslationResult:
    if settings.demo_mode:
        return demo_mocks.mock_translation(transcript)

    user_content = json.dumps(
        {
            "target_lang": target_lang,
            "glossary": [asdict(t) for t in glossary.terms],
            "style_guidance": asdict(style),
            "segments": [asdict(s) for s in transcript.segments],
        },
        ensure_ascii=False,
    )
    data = llm_provider.complete_json(TRANSLATOR_PROMPT, user_content, provider=provider)
    segments = [
        Segment(
            start=float(s["start"]),
            end=float(s["end"]),
            speaker=s.get("speaker", "Speaker 1"),
            original_text=s["original_text"],
            translated_text=s["translated_text"],
        )
        for s in data.get("segments", [])
    ]
    return TranslationResult(segments=segments)
