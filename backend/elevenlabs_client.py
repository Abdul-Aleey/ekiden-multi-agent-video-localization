"""ElevenLabs API wrapper: Voice Cloning + Text-to-Speech (the localization
engine, "Option B") + Speech-to-Text (verification + fallback transcription).

ElevenLabs' Dubbing Studio product (dubbing_studio=true + the render/poll
workflow this module used to wrap) turned out to require Enterprise-only
closed-beta access -- confirmed live 2026-07-17 via a 401
"no_dubbing_api_access" on the render step, not fixable via API key
permissions. This module now bypasses that product entirely: clone the
source speaker's voice once (Instant Voice Cloning), synthesize the WHOLE
QA-approved script in a SINGLE Text-to-Speech-with-timestamps call (not one
call per segment -- character-level alignment in the response tells
backend/dispatcher.py exactly where each segment's text landed in the
combined audio, so it can cut per-segment clips itself via ffmpeg), and let
backend/audio_assembly.py place/mux the results locally. Both calls are
ungated and validated against the real API.

search_shared_voices()/add_shared_voice() (added 2026-07-17) are an
alternative to cloning: dispatcher.py's "male"/"female" voice_mode looks up
a stock voice from ElevenLabs' community Voice Library instead of cloning
one of the source speakers, for a whole-video generic voice rather than
per-speaker identity. Confirmed live against the real API 2026-07-17 (search
returned 205 real male + 124 real female Japanese candidates; full
search->pick->add->synthesize->delete path exercised end-to-end).

separate_stems() (added 2026-07-17) preserves background music/ambience:
the original mux replaced the WHOLE source audio track with just the new
dub, discarding any background sound along with the original dialogue.
Confirmed live: POST /v1/music/stem-separation (stem_variation_id=
"two_stems_v1") returns a ZIP containing exactly "vocals.mp3" and
"instrumental.mp3" -- only the instrumental stem is kept (the vocals stem is
the original dialogue, already being replaced by the new dub).
"""

from __future__ import annotations

import base64
import io
import zipfile
import time
from pathlib import Path

import httpx

from backend.config import settings

BASE_URL = "https://api.elevenlabs.io/v1"


class ElevenLabsAPIError(Exception):
    """Raised for any ElevenLabs API failure, with a plain-language message."""


def _headers() -> dict:
    return {"xi-api-key": settings.elevenlabs_api_key}


def _raise_for_status(resp: httpx.Response, action: str) -> None:
    if resp.status_code < 400:
        return
    if resp.status_code == 401:
        # Include the response body -- ElevenLabs' 401s are often specific
        # (e.g. "missing the permission dubbing_read") not just "bad key",
        # and hiding that detail behind a generic message makes diagnosing
        # scoped-key permission gaps much harder than it needs to be.
        raise ElevenLabsAPIError(
            f"ElevenLabs rejected the key (401) during {action} -- check ELEVENLABS_API_KEY "
            f"permissions: {resp.text[:500]}"
        )
    if resp.status_code == 402:
        raise ElevenLabsAPIError(f"ElevenLabs: insufficient credits (402) during {action}")
    if resp.status_code == 403:
        raise ElevenLabsAPIError(f"ElevenLabs: plan doesn't include this feature (403) during {action}")
    if resp.status_code == 429:
        raise ElevenLabsAPIError(f"ElevenLabs rate limit hit (429) during {action} -- retry with backoff")
    raise ElevenLabsAPIError(f"ElevenLabs error {resp.status_code} during {action}: {resp.text[:500]}")


def clone_voice(sample_path: Path, name: str) -> str:
    """POST /v1/voices/add (Instant Voice Cloning) -- clones the source
    speaker's voice from an audio sample so TTS can speak the translation in
    (approximately) the same voice. Validated live 2026-07-17. Returns voice_id.

    timeout=120s, not the original 60s -- extract_speaker_sample() can
    produce up to 60s of sample audio (its own max_seconds default), and a
    flat timeout sized that close to the content it's uploading is exactly
    the same class of bug found and fixed in gemini_client.py's SDK timeout
    (a real ~50s video plausibly needing more than 60s total for upload +
    ElevenLabs' own clone processing, not just network latency).
    """
    settings.require_elevenlabs()
    with open(sample_path, "rb") as f:
        files = {"files": (sample_path.name, f, "audio/mpeg")}
        data = {"name": name}
        try:
            resp = httpx.post(f"{BASE_URL}/voices/add", headers=_headers(), data=data, files=files, timeout=120.0)
        except httpx.RequestError as exc:
            raise ElevenLabsAPIError(f"Could not reach ElevenLabs to clone voice: {exc}") from exc
    _raise_for_status(resp, "voice clone")
    body = resp.json()
    voice_id = body.get("voice_id")
    if not voice_id:
        raise ElevenLabsAPIError(f"ElevenLabs voice clone did not return a voice_id: {body}")
    return voice_id


def delete_voice(voice_id: str) -> None:
    """DELETE /v1/voices/{id} -- best-effort cleanup after a pipeline run so
    Instant Voice Cloning slots (limited on lower ElevenLabs tiers) don't fill
    up across repeated demo/rehearsal runs. A failure here shouldn't fail the
    pipeline, so it's swallowed rather than raised.
    """
    settings.require_elevenlabs()
    try:
        httpx.delete(f"{BASE_URL}/voices/{voice_id}", headers=_headers(), timeout=30.0)
    except httpx.RequestError:
        pass


def text_to_speech_with_timestamps(
    voice_id: str, text: str, *, model_id: str = "eleven_multilingual_v2", language_code: str | None = None
) -> tuple[bytes, dict]:
    """POST /v1/text-to-speech/{voice_id}/with-timestamps -- synthesizes the
    WHOLE combined script in one call and returns character-level alignment
    alongside the audio, so the caller can slice per-segment clips out of one
    file instead of paying for one TTS round trip per segment. Response
    shape confirmed against ElevenLabs' own docs (not guessed):
    `{audio_base64, alignment: {characters, character_start_times_seconds,
    character_end_times_seconds}, normalized_alignment: {...}}`. `alignment`
    (not `normalized_alignment`) is used since it maps 1:1 to the exact text
    submitted, matching the caller's own character-offset bookkeeping.

    `language_code` (ISO 639-1, e.g. "ja"/"en") is passed straight through as
    `dispatcher.py`'s `target_lang` -- per ElevenLabs' own docs this "enforces
    a language for the model," which for cross-lingual voice cloning (cloning
    a source-language speaker and having the clone speak the target language)
    is the documented lever for getting natural target-language pronunciation
    instead of an ambiguous/mixed accent. Not a guaranteed fix -- ElevenLabs'
    own docs flag Japanese/Korean/Mandarin cross-lingual output as good but
    occasionally showing synthetic prosody a native speaker would notice, and
    that's a perceptual judgment no code change or automated check here can
    make; only a native/fluent speaker listening to the actual output can
    confirm it sounds natural.
    """
    settings.require_elevenlabs()
    payload = {"text": text, "model_id": model_id}
    if language_code:
        payload["language_code"] = language_code
    try:
        resp = httpx.post(
            f"{BASE_URL}/text-to-speech/{voice_id}/with-timestamps",
            headers={**_headers(), "Content-Type": "application/json"},
            json=payload,
            timeout=180.0,
        )
    except httpx.RequestError as exc:
        raise ElevenLabsAPIError(f"Could not reach ElevenLabs text-to-speech-with-timestamps: {exc}") from exc
    _raise_for_status(resp, "text-to-speech-with-timestamps")
    body = resp.json()
    alignment = body.get("alignment")
    if not alignment or "audio_base64" not in body:
        raise ElevenLabsAPIError(f"ElevenLabs with-timestamps response missing expected fields: {list(body.keys())}")
    audio_bytes = base64.b64decode(body["audio_base64"])
    return audio_bytes, alignment


def search_shared_voices(gender: str, language: str | None = None, page_size: int = 100) -> list[dict]:
    """GET /v1/shared-voices -- searches ElevenLabs' community Voice Library
    for a stock voice, used by dispatcher.py's "male"/"female" preset voice
    modes (as an alternative to per-speaker Instant Voice Cloning). Confirmed
    against ElevenLabs' own docs 2026-07-17 (not guessed): response shape
    `{voices: [{voice_id, public_owner_id, name, gender, language, accent,
    age, category, use_case, ...}], has_more, total_count}`.

    `gender`/`language` are passed through as query params on a best-effort
    basis -- ElevenLabs' docs don't specify the exact expected casing/format
    for either (the one example shown uses "Female" for gender; language has
    no documented example at all), so the caller should NOT rely on the
    server having filtered correctly and must re-check `gender`/`language`
    on each returned voice itself before picking one.
    """
    settings.require_elevenlabs()
    params = {"gender": gender, "page_size": page_size}
    if language:
        params["language"] = language
    try:
        resp = httpx.get(f"{BASE_URL}/shared-voices", headers=_headers(), params=params, timeout=30.0)
    except httpx.RequestError as exc:
        raise ElevenLabsAPIError(f"Could not reach ElevenLabs shared-voices search: {exc}") from exc
    _raise_for_status(resp, "shared-voices search")
    return resp.json().get("voices", [])


def add_shared_voice(public_owner_id: str, voice_id: str, new_name: str) -> str:
    """POST /v1/voices/add/{public_owner_id}/{voice_id} -- adds a Voice
    Library voice (found via search_shared_voices()) to this account, so its
    voice_id becomes usable in text_to_speech_with_timestamps() exactly like
    a cloned voice. Returns the voice_id now present in this account (per
    ElevenLabs' docs, the same id passed in).
    """
    settings.require_elevenlabs()
    try:
        resp = httpx.post(
            f"{BASE_URL}/voices/add/{public_owner_id}/{voice_id}",
            headers={**_headers(), "Content-Type": "application/json"},
            json={"new_name": new_name},
            timeout=30.0,
        )
    except httpx.RequestError as exc:
        raise ElevenLabsAPIError(f"Could not reach ElevenLabs to add shared voice: {exc}") from exc
    _raise_for_status(resp, "add shared voice")
    body = resp.json()
    added_voice_id = body.get("voice_id")
    if not added_voice_id:
        raise ElevenLabsAPIError(f"ElevenLabs add-shared-voice did not return a voice_id: {body}")
    return added_voice_id


def separate_stems(audio_bytes: bytes, filename: str = "audio.mp3") -> bytes:
    """POST /v1/music/stem-separation (stem_variation_id="two_stems_v1") --
    splits the ORIGINAL video's full audio track into vocals + instrumental
    stems, so background music/ambience can be preserved in the final dub
    instead of being discarded entirely along with the original dialogue.
    Confirmed live 2026-07-17: response is a ZIP containing exactly
    "vocals.mp3" and "instrumental.mp3" -- only the instrumental bytes are
    returned here (the vocals stem is the original dialogue, already being
    replaced by the new dub, so there's no use for it).
    """
    settings.require_elevenlabs()
    files = {"file": (filename, io.BytesIO(audio_bytes), "audio/mpeg")}
    data = {"stem_variation_id": "two_stems_v1"}
    try:
        resp = httpx.post(
            f"{BASE_URL}/music/stem-separation", headers=_headers(), files=files, data=data, timeout=180.0
        )
    except httpx.RequestError as exc:
        raise ElevenLabsAPIError(f"Could not reach ElevenLabs stem-separation: {exc}") from exc
    _raise_for_status(resp, "stem separation")
    try:
        with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
            return archive.read("instrumental.mp3")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ElevenLabsAPIError(f"ElevenLabs stem-separation response wasn't the expected ZIP shape: {exc}") from exc


def transcribe_audio_bytes(audio_bytes: bytes, filename: str = "clip.mp3") -> tuple[str, list[dict]]:
    """POST /v1/speech-to-text on raw audio bytes already in memory -- used by
    backend/verification.py to confirm the synthesized dub audio actually
    says what the QA-approved translation said. Returns (full_text, words)
    where words is ElevenLabs' own word-level timing
    (`[{text, start, end, type}, ...]`) -- lets a SINGLE transcription of the
    whole combined dub audio be bucketed back into per-segment text for
    diffing, instead of needing one STT call per segment.
    """
    settings.require_elevenlabs()
    files = {"file": (filename, io.BytesIO(audio_bytes), "audio/mpeg")}
    data = {"model_id": "scribe_v1"}
    try:
        resp = httpx.post(f"{BASE_URL}/speech-to-text", headers=_headers(), data=data, files=files, timeout=120.0)
    except httpx.RequestError as exc:
        raise ElevenLabsAPIError(f"Could not reach ElevenLabs speech-to-text: {exc}") from exc
    _raise_for_status(resp, "speech-to-text")
    body = resp.json()
    text = body.get("text") or ""
    words = [w for w in body.get("words", []) if w.get("type") == "word"]
    return text, words


def speech_to_text(video_path: Path) -> str:
    """Fallback transcription path (USE_AUDIO_FALLBACK=true). Returns raw transcript text."""
    settings.require_elevenlabs()

    with open(video_path, "rb") as video_file:
        files = {"file": (video_path.name, video_file, "video/mp4")}
        data = {"model_id": "scribe_v1"}
        try:
            resp = httpx.post(f"{BASE_URL}/speech-to-text", headers=_headers(), data=data, files=files, timeout=120.0)
        except httpx.RequestError as exc:
            raise ElevenLabsAPIError(f"Could not reach ElevenLabs speech-to-text: {exc}") from exc

    _raise_for_status(resp, "speech-to-text")
    body = resp.json()
    # Response shape unverified against live docs (TECHNICAL_FLOW.md §7) --
    # try the documented field, fall back to raw text.
    return body.get("text") or str(body)


def check_connection() -> tuple[bool, str]:
    """GET /v1/user -- a free account-info call, doesn't spend credits, just
    verifies the key is valid. Deliberately doesn't use
    settings.require_elevenlabs() -- that no-ops in demo mode, but this check
    is meant to test real connectivity regardless of DEMO_MODE.

    A scoped-down key (e.g. only Dubbing + Speech-to-Text permissions, per
    REQUIREMENTS.md §9 -- the recommended, more secure setup) legitimately
    gets a 401 "missing_permissions" / user_read here even though the key
    itself is perfectly valid for what this app actually needs. That specific
    response is treated as success, not a real auth failure.
    """
    if not settings.elevenlabs_api_key:
        return False, "ELEVENLABS_API_KEY not set in .env"

    try:
        resp = httpx.get(f"{BASE_URL}/user", headers=_headers(), timeout=15.0)
    except httpx.RequestError as exc:
        return False, f"Could not reach ElevenLabs: {exc}"

    if resp.status_code == 401:
        try:
            detail = resp.json().get("detail", {})
        except ValueError:
            detail = {}
        if detail.get("status") == "missing_permissions":
            return True, "Connected (key is scoped -- no user_read permission, which is fine for Dubbing)"
        return False, "401 Unauthorized -- check ELEVENLABS_API_KEY"
    if resp.status_code >= 400:
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    return True, "Connected"
