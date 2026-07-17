"""edge-tts client -- a free, no-API-key text-to-speech alternative to
ElevenLabs, using Microsoft Edge's online neural voices (the same ones
behind Edge's "Read Aloud" feature). Used only when the user selects
tts_engine="web" in dispatcher.py -- makes ZERO ElevenLabs calls, by design
(that's the whole point of this option): no voice cloning, no background
sound preservation (both are ElevenLabs-only features), no Verification
(no ElevenLabs Speech-to-Text call either).

Unofficial/reverse-engineered wrapper around Microsoft's internal service,
not a publicly documented or supported API -- could in principle break
without notice if Microsoft changes the underlying service. Confirmed live
2026-07-17: real audio bytes (concatenated streamed MP3 chunks form a
valid, ffmpeg-readable file) and real WordBoundary timing events.

Voice selection uses SentenceBoundary's simpler-looking 1:1-per-segment
promise -- REJECTED after live testing proved it silently produces MORE
boundary events than input segments whenever a segment happens to contain
more than one sentence (a realistic case for a longer translated line),
which would misalign every segment after that point. WordBoundary (finer
granularity, always in original text order) is used instead, matched back
to segment boundaries via backend/dispatcher.py's own text-position
tracking -- see _map_words_to_segment_windows() there.
"""

from __future__ import annotations

import asyncio

import edge_tts

# Confirmed live 2026-07-17 against edge_tts.list_voices(): Japanese has
# exactly 2 voices (one male, one female -- unambiguous, no search needed
# unlike ElevenLabs' dynamic Voice Library lookup). English (US) has 17;
# picked two of Microsoft's flagship, natural-sounding neural voices for a
# consistent "professional, informational" tone, matching the same spirit
# as the ElevenLabs preset voice picks in dispatcher.py.
VOICE_MAP: dict[str, dict[str, str]] = {
    "ja": {"male": "ja-JP-KeitaNeural", "female": "ja-JP-NanamiNeural"},
    "en": {"male": "en-US-GuyNeural", "female": "en-US-JennyNeural"},
}

# offset/duration from edge-tts are in 100-nanosecond units ("ticks") --
# confirmed live and cross-checked against edge-tts's own documentation.
TICKS_PER_SECOND = 10_000_000


class EdgeTTSError(Exception):
    """Raised for any edge-tts synthesis failure."""


def resolve_voice(target_lang: str, gender: str) -> str:
    try:
        return VOICE_MAP[target_lang][gender]
    except KeyError as exc:
        raise EdgeTTSError(
            f"No edge-tts voice mapped for target_lang={target_lang!r} gender={gender!r} "
            f"-- supported: {VOICE_MAP}"
        ) from exc


def synthesize_with_word_boundaries(text: str, voice: str) -> tuple[bytes, list[dict]]:
    """Synthesizes `text` in ONE call (no per-segment round trips), returning
    (audio_bytes, word_events) where word_events is
    [{"offset": <ticks>, "duration": <ticks>, "text": <word text>}, ...] in
    original text order.
    """

    async def _run() -> tuple[bytes, list[dict]]:
        communicate = edge_tts.Communicate(text, voice, boundary="WordBoundary")
        audio_chunks: list[bytes] = []
        word_events: list[dict] = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                word_events.append({"offset": chunk["offset"], "duration": chunk["duration"], "text": chunk["text"]})
        return b"".join(audio_chunks), word_events

    try:
        return asyncio.run(_run())
    except Exception as exc:
        raise EdgeTTSError(f"edge-tts synthesis failed: {exc}") from exc
