"""Step 3: Context Advisor -- classifies content type/audience/tone from the
transcript BEFORE translation happens, so the Translator can match register to
the content's actual purpose instead of translating every video the same
generic way. Pure Kimi/Gemini reasoning -- no ElevenLabs involvement.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from backend import demo_mocks, llm_provider
from backend.config import settings
from backend.models import StyleGuidance, TranscriptResult
from backend.prompts import CONTEXT_ADVISOR_PROMPT


def analyze_context(transcript: TranscriptResult, target_lang: str, provider: str) -> StyleGuidance:
    if settings.demo_mode:
        return demo_mocks.mock_style_guidance()

    user_content = json.dumps(
        {"target_lang": target_lang, "segments": [asdict(s) for s in transcript.segments]},
        ensure_ascii=False,
    )
    data = llm_provider.complete_json(CONTEXT_ADVISOR_PROMPT, user_content, provider=provider)
    return StyleGuidance(
        content_type=data.get("content_type", ""),
        target_audience=data.get("target_audience", ""),
        tone=data.get("tone", ""),
        style_notes=data.get("style_notes", ""),
    )
