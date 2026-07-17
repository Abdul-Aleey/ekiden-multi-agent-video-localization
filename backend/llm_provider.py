"""Picks the LLM backend (Kimi or Gemini) per request.

Every agents/*.py module calls complete_json()/transcribe_video() from here
instead of importing kimi_client or gemini_client directly, so swapping
backends never touches agent code. ElevenLabs (Dispatcher) is untouched by
this switch.

Safety valve for the live demo: when settings.allow_provider_switch is False
(the default), resolve_provider() always returns "kimi" no matter what
LLM_PROVIDER or a per-request override say -- see CLAUDE.md.

Note: resolve_provider() only ever governs Glossary/Context Advisor/
Translator/QA Reviewer (steps 2-5). Transcriber (step 1) calls
transcribe_video() with a hardcoded "gemini" directly from
agents/transcriber.py and never goes through resolve_provider() at all --
it always runs on Gemini, even when allow_provider_switch is False.
"""

from __future__ import annotations

from pathlib import Path

from backend import gemini_client, kimi_client
from backend.config import settings

VALID_PROVIDERS = ("kimi", "gemini")


def resolve_provider(requested: str | None = None) -> str:
    if not settings.allow_provider_switch:
        return "kimi"
    if requested in VALID_PROVIDERS:
        return requested
    return settings.llm_provider if settings.llm_provider in VALID_PROVIDERS else "kimi"


def complete_json(system_prompt: str, user_content: str, *, provider: str) -> dict:
    if provider == "gemini":
        return gemini_client.call_gemini(system_prompt, user_content)
    return kimi_client.call_kimi(system_prompt, user_content)


def transcribe_video(system_prompt: str, video_path: Path) -> dict:
    return gemini_client.transcribe_video(system_prompt, video_path)
