"""Gemini (Vertex AI or plain API key) client -- a stand-in LLM provider for
testing the real (non-mocked) reasoning pipeline before Kimi credentials
arrive at hackathon check-in. Mirrors the EXACT auth pattern proven working
in the sibling kurasu-ai project (backend/agents/common.py GlobalGemini):

    Client(vertexai=True, location="global")   # no explicit `project=`

No `project` kwarg is passed on purpose, matching that working reference --
the client library auto-detects the project from the Cloud Run runtime
environment (or local gcloud ADC) itself. An earlier version of this file
passed `project=settings.google_cloud_project` explicitly, which kurasu-ai's
working code never does; that deviation is believed to have caused live
"Name or service not known" DNS failures and has been removed.

gemini-3.x models are only served from Vertex AI's `global` location, not a
regional one (e.g. `asia-northeast1`) -- a region-scoped location fails to
resolve/serve these models entirely. GOOGLE_CLOUD_LOCATION defaults to
"global" for that reason.

Not used for the Dispatcher step -- ElevenLabs Dubbing stays fixed regardless
of LLM_PROVIDER.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from google.genai import Client, types

from backend.audio_assembly import get_duration_seconds
from backend.config import settings
from backend.json_utils import strip_json_fence

# The google-genai SDK has an undocumented, widely-reported effective ~60s
# request timeout (HttpOptions.timeout defaults to None, which resolves to a
# short underlying default -- see https://github.com/googleapis/python-genai
# issues #911/#1330 and the Google AI dev forum thread on the same symptom:
# "Server disconnected" after ~60s). Real, not hypothetical -- this is
# exactly the failure shape reported live against a real ~50s video upload
# (looked "stuck", was actually a premature client-side timeout, not the
# pipeline hanging). Fixed the same way audio_assembly.py's ffmpeg timeouts
# were: scale with content duration instead of trusting a short SDK default.
_TEXT_TIMEOUT_MS = 120_000  # 2 min flat -- text-only calls (Glossary/Context/Translator/QA)
                            # have no content-duration concept the way video does
_VIDEO_TIMEOUT_FLOOR_MS = 180_000  # 3 min floor, well above the ~60s SDK default
_VIDEO_TIMEOUT_MS_PER_CONTENT_SECOND = 4_000  # scales further for longer videos


def _video_timeout_ms(video_path: Path) -> int:
    try:
        duration_s = get_duration_seconds(video_path)
    except Exception:
        return _VIDEO_TIMEOUT_FLOOR_MS
    return max(_VIDEO_TIMEOUT_FLOOR_MS, int(duration_s * _VIDEO_TIMEOUT_MS_PER_CONTENT_SECOND))


class GeminiAPIError(Exception):
    """Raised for any Gemini API failure, with a plain-language message."""


@lru_cache(maxsize=1)
def _client() -> Client:
    if settings.google_genai_use_vertexai:
        # No `project=` on purpose -- matches kurasu-ai's working GlobalGemini
        # exactly. The client library auto-detects the project from the
        # Cloud Run runtime (or local gcloud ADC) instead.
        return Client(vertexai=True, location=settings.google_cloud_location)
    return Client(vertexai=False, api_key=settings.google_api_key)


def _models_to_try() -> list[str]:
    models = [settings.gemini_model]
    if settings.gemini_fallback_model and settings.gemini_fallback_model != settings.gemini_model:
        models.append(settings.gemini_fallback_model)
    return models


def _generate_with_fallback(contents, config=None):
    """Try settings.gemini_model first, falling back to
    settings.gemini_fallback_model if the primary one isn't available in this
    project/region/API surface. Returns (response, model_used, fell_back).

    Client construction itself (e.g. missing ADC credentials) is inside the
    per-model try/except too, not just the generate_content call -- a client
    construction failure should be caught and reported the same way as any
    other per-model failure, not crash uncaught.
    """
    last_exc: Exception | None = None
    for i, model in enumerate(_models_to_try()):
        try:
            client = _client()
            resp = client.models.generate_content(model=model, contents=contents, config=config)
            return resp, model, i > 0
        except Exception as exc:
            last_exc = exc
            continue
    raise GeminiAPIError(f"All Gemini models failed ({', '.join(_models_to_try())}): {last_exc}")


def _parse_json_response(resp) -> dict:
    text = resp.text
    if text is None:
        raise GeminiAPIError(f"Gemini returned no text (candidates: {resp.candidates})")
    cleaned = strip_json_fence(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GeminiAPIError(f"Gemini response was not valid JSON: {cleaned[:500]}") from exc


def call_gemini(system_prompt: str, user_content: str) -> dict:
    settings.require_gemini()
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        http_options=types.HttpOptions(timeout=_TEXT_TIMEOUT_MS),
    )
    try:
        resp, _model, _fell_back = _generate_with_fallback(user_content, config)
    except GeminiAPIError:
        raise
    except Exception as exc:
        raise GeminiAPIError(f"Gemini call failed: {exc}") from exc
    return _parse_json_response(resp)


def transcribe_video(system_prompt: str, video_path: Path) -> dict:
    settings.require_gemini()
    video_part = types.Part.from_bytes(data=video_path.read_bytes(), mime_type="video/mp4")
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        http_options=types.HttpOptions(timeout=_video_timeout_ms(video_path)),
    )
    try:
        resp, _model, _fell_back = _generate_with_fallback(
            [video_part, types.Part(text="Transcribe this video.")], config
        )
    except GeminiAPIError:
        raise
    except Exception as exc:
        raise GeminiAPIError(f"Gemini video transcription failed: {exc}") from exc
    return _parse_json_response(resp)


def check_connection() -> tuple[bool, str]:
    """Minimal real call to verify Vertex AI / API-key auth actually works,
    and which of GEMINI_MODEL / GEMINI_FALLBACK_MODEL is actually reachable.

    Deliberately doesn't use settings.require_gemini() -- that no-ops in demo
    mode, but this check is meant to test real connectivity regardless of
    DEMO_MODE.
    """
    if not settings.google_genai_use_vertexai and not settings.google_api_key:
        return False, "GOOGLE_API_KEY not set (required when GOOGLE_GENAI_USE_VERTEXAI=false)"

    mode = "Vertex AI" if settings.google_genai_use_vertexai else "API key"
    try:
        _resp, model_used, fell_back = _generate_with_fallback("ping")
    except GeminiAPIError as exc:
        return False, str(exc)

    if fell_back:
        return True, f"Connected via {mode} (model={model_used} -- {settings.gemini_model} was NOT reachable, using fallback)"
    return True, f"Connected via {mode} (model={model_used})"
