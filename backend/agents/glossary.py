"""Step 2: Glossary -- lock consistent target-language renderings for brand/technical terms."""

from __future__ import annotations

import json
from dataclasses import asdict

from backend import demo_mocks, llm_provider
from backend.config import settings
from backend.models import GlossaryResult, GlossaryTerm, TranscriptResult
from backend.prompts import GLOSSARY_PROMPT


def build_glossary(transcript: TranscriptResult, target_lang: str, provider: str) -> GlossaryResult:
    if settings.demo_mode:
        return demo_mocks.mock_glossary()

    user_content = json.dumps(
        {"target_lang": target_lang, "segments": [asdict(s) for s in transcript.segments]},
        ensure_ascii=False,
    )
    data = llm_provider.complete_json(GLOSSARY_PROMPT, user_content, provider=provider)
    terms = [GlossaryTerm(term=t["term"], translation=t["translation"]) for t in data.get("terms", [])]
    return GlossaryResult(terms=terms)
