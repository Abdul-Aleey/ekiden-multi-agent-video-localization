"""Step 4: QA Reviewer -- independently re-check the Translator's output, flag issues."""

from __future__ import annotations

import json
from dataclasses import asdict

from backend import demo_mocks, llm_provider
from backend.config import settings
from backend.models import QAResult, Segment, TranslationResult
from backend.prompts import QA_PROMPT


def qa_review(translation: TranslationResult, target_lang: str, provider: str) -> QAResult:
    if settings.demo_mode:
        return demo_mocks.mock_qa(translation)

    user_content = json.dumps(
        {"target_lang": target_lang, "segments": [asdict(s) for s in translation.segments]},
        ensure_ascii=False,
    )
    data = llm_provider.complete_json(QA_PROMPT, user_content, provider=provider)
    segments = [
        Segment(
            start=float(s["start"]),
            end=float(s["end"]),
            speaker=s.get("speaker", "Speaker 1"),
            original_text=s["original_text"],
            translated_text=s["translated_text"],
            flag=s.get("flag"),
        )
        for s in data.get("segments", [])
    ]
    flagged = sum(1 for s in segments if s.flag)
    return QAResult(segments=segments, clean_count=len(segments) - flagged, flagged_count=flagged)
