"""Step 6: Dispatcher -- NOT a Kimi call. Synthesizes the QA-approved
translation and assembles/muxes it onto the source video.

Two tts_engine behaviors, selected by the caller (added 2026-07-17):
- "elevenlabs" (default): everything below in this docstring, UNCHANGED
  from before tts_engine existed -- see _dispatch_dubbing_elevenlabs().
- "web": a free alternative with ZERO ElevenLabs calls, using Microsoft
  Edge's free neural TTS voices (backend/edge_tts_client.py) instead --
  see _dispatch_dubbing_web(). Only voice_mode="male"/"female" are valid
  here (edge-tts has no voice cloning capability at all); the whole video
  is always treated as one group, same as ElevenLabs' "male"/"female" mode.
  No background sound preservation (ElevenLabs stem-separation only) and no
  Verification (ElevenLabs Speech-to-Text only) in this mode either -- both
  are skipped entirely to keep this mode's "no ElevenLabs call" promise.

Two voice_mode behaviors (tts_engine="elevenlabs" only -- "web" only offers
"male"/"female"):
- "clone" (default): one voice is cloned PER DISTINCT SPEAKER (not one voice
  for the whole video), sampled from just that speaker's own segments (via
  their real start/end timestamps, not a blind first-N-seconds grab that
  risks capturing a different speaker). Each speaker's non-empty QA-approved
  lines are then joined into ONE combined script and synthesized in a SINGLE
  Text-to-Speech-with-timestamps call -- so a 2-speaker video makes 2 clone
  calls + 2 TTS calls, not 1 clone + 1 TTS (loses per-speaker identity) or
  1 clone + N TTS (one round trip per segment).
- "male"/"female": no cloning at all -- ALL speakers' segments are joined
  into ONE combined script and voiced in a single shared ElevenLabs Voice
  Library voice (see _resolve_preset_voice()), so the whole video sounds
  like one consistent narrator regardless of how many speakers the
  Transcriber identified.

Character-level alignment in each Text-to-Speech-with-timestamps response
tells us exactly where each segment landed in the (per-speaker or whole-
video) combined audio, so per-segment clips are cut ourselves via ffmpeg
(backend/audio_assembly.py::cut_audio_clip) instead of paying for a
separate round trip per segment.

Background music/ambience preservation (added 2026-07-17, always on for
real runs, independent of voice_mode): the original mux replaced the WHOLE
source audio track with just the new dub, discarding background sound along
with the original dialogue. Now the source video's full original audio is
extracted (audio_assembly.py::extract_full_audio) and run through ONE
ElevenLabs stem-separation call (elevenlabs_client.py::separate_stems) to
get just the instrumental stem, which audio_assembly.py::assemble_and_mux
mixes in at its own natural volume (no ducking) alongside the new dub
clips. One extra ElevenLabs call per pipeline run, independent of speaker
or segment count -- same flat-call-count philosophy as everything else in
this file.

ElevenLabs' Dubbing Studio product (dubbing_studio=true + the render/poll
workflow this file used to orchestrate) turned out to require Enterprise-only
closed-beta access ("no_dubbing_api_access", confirmed live 2026-07-17) --
this bypasses that product entirely in favor of the plain, ungated Voice
Cloning + Text-to-Speech APIs, with timeline assembly and muxing done locally
via ffmpeg (backend/audio_assembly.py).

`on_progress`, if given, is called repeatedly with StepProgress(step=
"dispatcher", state="active", preview=<what's happening right now>) so a
caller can show live sub-step visibility instead of just "dispatcher:
active" for however long the whole step takes.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend import demo_mocks, edge_tts_client
from backend.audio_assembly import assemble_and_mux, cut_audio_clip, extract_full_audio, extract_speaker_sample
from backend.config import settings
from backend.elevenlabs_client import (
    add_shared_voice,
    clone_voice,
    delete_voice,
    search_shared_voices,
    separate_stems,
    text_to_speech_with_timestamps,
)
from backend.models import DubbingResult, ProgressCallback, QAResult, StepProgress

VALID_VOICE_MODES = ("clone", "male", "female")
# "elevenlabs" (default, unchanged behavior) | "web" (free, edge-tts, zero
# ElevenLabs calls -- see _dispatch_dubbing_web())
VALID_TTS_ENGINES = ("elevenlabs", "web")

# Soft preference, not a hard filter -- picked from whatever
# search_shared_voices() actually returns for the requested gender, so a
# missing/differently-worded use_case never causes zero results. Order
# matters: checked in order, first match wins.
_PREFERRED_USE_CASE_HINTS = ("informative", "narrat", "advertisement", "social_media")


def _safe_slug(text: str, max_len: int = 30) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "-", text)[:max_len]


def _group_segments_by_speaker(qa: QAResult) -> dict[str, list[int]]:
    """Segment indices with non-empty translated_text, grouped by speaker,
    each list in original chronological order. Used for voice_mode="clone"."""
    groups: dict[str, list[int]] = {}
    for i, seg in enumerate(qa.segments):
        if (seg.translated_text or "").strip():
            groups.setdefault(seg.speaker, []).append(i)
    return groups


def _group_segments_single(qa: QAResult) -> dict[str, list[int]]:
    """All non-empty segments as ONE group, in chronological order -- used
    for voice_mode="male"/"female", where the whole video is dubbed in a
    single shared stock voice regardless of how many distinct speakers the
    Transcriber identified.
    """
    indices = [i for i, seg in enumerate(qa.segments) if (seg.translated_text or "").strip()]
    return {"All speakers": indices} if indices else {}


class ElevenLabsNoMatchError(Exception):
    """Raised when no Voice Library candidate matches the requested gender at all."""


def _pick_shared_voice(voices: list[dict], gender: str, target_lang: str) -> dict:
    """`search_shared_voices()`'s gender/language query params aren't
    guaranteed to have actually filtered server-side (see that function's
    docstring), so re-check both here rather than trusting the response was
    already narrowed. Prefers, in order: gender+language match with a
    professional/informative-sounding use_case > gender+language match >
    gender-only match (cross-lingual TTS already handles a voice speaking a
    language it wasn't native-trained on, same as cloned voices do via
    `language_code=` in text_to_speech_with_timestamps).
    """
    gender_matches = [v for v in voices if (v.get("gender") or "").strip().lower() == gender.lower()]
    if not gender_matches:
        raise ElevenLabsNoMatchError(f"No ElevenLabs Voice Library voices found for gender={gender!r}")

    def language_match(v: dict) -> bool:
        # Confirmed live 2026-07-17: verified_languages is a list of dicts
        # (each with its own "language" key), NOT a list of plain language
        # code strings as originally assumed.
        lang = (v.get("language") or "").strip().lower()
        verified = [str(entry.get("language", "")).strip().lower() for entry in (v.get("verified_languages") or [])]
        return target_lang.lower() in (lang, *verified) or lang.startswith(target_lang.lower())

    def use_case_score(v: dict) -> int:
        use_case = (v.get("use_case") or "").lower()
        for rank, hint in enumerate(reversed(_PREFERRED_USE_CASE_HINTS)):
            if hint in use_case:
                return rank + 1
        return 0

    def score(v: dict) -> tuple[bool, int, bool]:
        return (language_match(v), use_case_score(v), v.get("category") == "professional")

    return max(gender_matches, key=score)


def _resolve_preset_voice(voice_mode: str, target_lang: str, video_stem: str) -> tuple[str, str]:
    """Looks up and adds a stock ElevenLabs voice for voice_mode ("male" |
    "female") to this account, so it can be used in
    text_to_speech_with_timestamps() exactly like a cloned voice. Returns
    (voice_id, display_name). Not yet exercised against the live ElevenLabs
    API -- verify with a real key before relying on it for a demo.

    Real, not hypothetical, failure mode this guards against: ElevenLabs'
    `language` query param format is undocumented (see search_shared_voices()),
    so a mismatched format could cause the server to filter out every real
    candidate even though the Voice Library genuinely has plenty of
    `voice_mode`-gender voices. If the language-filtered search comes back
    with zero gender matches, retry once with the language filter dropped
    entirely (gender-only query, broadest possible net) before concluding
    there's really nothing to use.
    """
    voices = search_shared_voices(gender=voice_mode, language=target_lang)
    try:
        chosen = _pick_shared_voice(voices, voice_mode, target_lang)
    except ElevenLabsNoMatchError:
        voices = search_shared_voices(gender=voice_mode, language=None)
        chosen = _pick_shared_voice(voices, voice_mode, target_lang)
    display_name = chosen.get("name", voice_mode)
    voice_id = add_shared_voice(
        chosen["public_owner_id"], chosen["voice_id"], new_name=f"ekiden-{video_stem}-{voice_mode}-{target_lang}"
    )
    return voice_id, display_name


def _build_combined_text_and_offsets(qa: QAResult, indices: list[int]) -> tuple[str, dict[int, tuple[int, int]]]:
    """Joins the given segments' translated_text (already known non-empty)
    with a single "\\n" separator, tracking each segment's [start_char,
    end_char) range within the combined string. After synthesis, those same
    offsets index into ElevenLabs' character-level alignment to find where
    each segment's audio starts/ends inside that speaker's combined file.
    """
    parts: list[str] = []
    offsets: dict[int, tuple[int, int]] = {}
    cursor = 0
    for i in indices:
        text = qa.segments[i].translated_text.strip().replace("\n", " ")
        start_char = cursor
        end_char = cursor + len(text)
        offsets[i] = (start_char, end_char)
        parts.append(text)
        cursor = end_char + 1  # +1 for the "\n" separator before the next segment
    return "\n".join(parts), offsets


def dispatch_dubbing(
    qa: QAResult, video_path: Path, target_lang: str, on_progress: ProgressCallback = None,
    voice_mode: str = "clone", tts_engine: str = "elevenlabs",
) -> DubbingResult:
    """Routes to the ElevenLabs path (_dispatch_dubbing_elevenlabs(),
    unchanged from before tts_engine existed) or the free "TTS (Web)" path
    (_dispatch_dubbing_web(), zero ElevenLabs calls). Validation and the
    demo_mode short-circuit are centralized here so neither implementation
    needs to repeat them.
    """
    if tts_engine not in VALID_TTS_ENGINES:
        raise ValueError(f"Unknown tts_engine {tts_engine!r} -- expected one of {VALID_TTS_ENGINES}")
    if voice_mode not in VALID_VOICE_MODES:
        raise ValueError(f"Unknown voice_mode {voice_mode!r} -- expected one of {VALID_VOICE_MODES}")
    if tts_engine == "web" and voice_mode == "clone":
        raise ValueError(
            "voice_mode='clone' is not supported with tts_engine='web' -- TTS (Web) only offers "
            "'male'/'female' preset voices, since edge-tts has no voice cloning capability at all"
        )

    if settings.demo_mode:
        return demo_mocks.mock_dubbing(
            video_path, settings.output_dir, target_lang, voice_mode=voice_mode, tts_engine=tts_engine
        )

    def sub_progress(message: str) -> None:
        if on_progress is not None:
            on_progress(StepProgress(step="dispatcher", state="active", preview=message))

    if tts_engine == "web":
        return _dispatch_dubbing_web(qa, video_path, target_lang, voice_mode, sub_progress)
    return _dispatch_dubbing_elevenlabs(qa, video_path, target_lang, voice_mode, sub_progress)


def _dispatch_dubbing_elevenlabs(
    qa: QAResult, video_path: Path, target_lang: str, voice_mode: str, sub_progress,
) -> DubbingResult:
    """voice_mode="clone" (default): one ElevenLabs Instant Voice Clone per
    distinct speaker. voice_mode="male"/"female": skips cloning entirely,
    groups ALL speakers' segments into ONE combined script, and voices the
    WHOLE video in a single shared ElevenLabs Voice Library voice looked up
    via _resolve_preset_voice() -- so a multi-speaker video sounds like one
    consistent narrator instead of each speaker's own cloned voice.

    Behavior is UNCHANGED from before tts_engine existed -- this is the
    exact same code that used to be dispatch_dubbing()'s body, just moved
    under a new name so dispatch_dubbing() can route to it or to
    _dispatch_dubbing_web() instead.
    """
    groups = _group_segments_by_speaker(qa) if voice_mode == "clone" else _group_segments_single(qa)
    if not groups:
        raise ValueError("No translated segments to dub -- QA result had no non-empty translated_text")

    clip_dir = settings.output_dir / "clips" / f"{video_path.stem}_{target_lang}"
    clip_dir.mkdir(parents=True, exist_ok=True)

    video_stem = _safe_slug(video_path.stem)
    voice_ids: dict[str, str] = {}
    combined_audio_paths: dict[str, Path] = {}
    clip_paths: dict[int, Path] = {}
    segment_audio_windows: dict[int, tuple[float, float]] = {}
    segment_group: dict[int, str] = {}
    clips: list[tuple[float, Path]] = []

    try:
        for group_label, indices in groups.items():
            group_slug = _safe_slug(group_label)
            for i in indices:
                segment_group[i] = group_label

            if voice_mode == "clone":
                sub_progress(f"Extracting voice sample for {group_label}...")
                speaker_times = [(qa.segments[i].start, qa.segments[i].end) for i in indices]
                sample_path = extract_speaker_sample(
                    video_path, speaker_times, clip_dir / f"{group_slug}_sample.mp3", clip_dir
                )
                sub_progress(f"Cloning voice for {group_label}...")
                voice_id = clone_voice(sample_path, name=f"ekiden-{video_stem}-{group_slug}-{target_lang}")
            else:
                sub_progress(f"Looking up a {voice_mode} ElevenLabs voice for the whole video...")
                voice_id, voice_name = _resolve_preset_voice(voice_mode, target_lang, video_stem)
                sub_progress(f"Using ElevenLabs voice '{voice_name}' for the whole video...")
            voice_ids[group_label] = voice_id

            combined_text, offsets = _build_combined_text_and_offsets(qa, indices)
            sub_progress(f"Synthesizing {group_label}'s lines in one call ({len(combined_text)} characters)...")
            audio_bytes, alignment = text_to_speech_with_timestamps(voice_id, combined_text, language_code=target_lang)
            combined_audio_path = clip_dir / f"{group_slug}_combined.mp3"
            combined_audio_path.write_bytes(audio_bytes)
            combined_audio_paths[group_label] = combined_audio_path

            char_starts = alignment["character_start_times_seconds"]
            char_ends = alignment["character_end_times_seconds"]

            for n, i in enumerate(indices, start=1):
                start_char, end_char = offsets[i]
                audio_start = char_starts[start_char]
                audio_end = char_ends[end_char - 1]
                segment_audio_windows[i] = (audio_start, audio_end)

                sub_progress(f"Cutting clip {n}/{len(indices)} for {group_label}...")
                clip_path = clip_dir / f"seg_{i}.mp3"
                cut_audio_clip(combined_audio_path, audio_start, audio_end, clip_path)
                clip_paths[i] = clip_path
                clips.append((qa.segments[i].start, clip_path))

        # Segments were processed one group at a time, so `clips` is not
        # necessarily in overall video-chronological order yet -- required
        # by assemble_and_mux's overlap-avoidance logic.
        clips.sort(key=lambda c: c[0])

        sub_progress("Extracting original audio for background preservation...")
        full_audio_path = clip_dir / "full_audio.mp3"
        extract_full_audio(video_path, full_audio_path)

        sub_progress("Separating vocals/background via ElevenLabs stem separation...")
        instrumental_bytes = separate_stems(full_audio_path.read_bytes())
        background_path = clip_dir / "background.mp3"
        background_path.write_bytes(instrumental_bytes)

        output_path = settings.output_dir / f"dubbed_{target_lang}_{video_path.stem}.mp4"
        assemble_and_mux(
            video_path, clips, output_path, sub_progress=sub_progress, background_audio_path=background_path
        )
    finally:
        for group_label, voice_id in voice_ids.items():
            sub_progress(f"Cleaning up voice for {group_label}...")
            delete_voice(voice_id)  # best-effort -- IVC/added-voice slots are limited on lower tiers

    return DubbingResult(
        voice_ids=voice_ids,
        video_path=output_path,
        status="dubbed",
        clip_paths=clip_paths,
        combined_audio_paths=combined_audio_paths,
        segment_audio_windows=segment_audio_windows,
        segment_group=segment_group,
        voice_mode=voice_mode,
        background_preserved=True,
        tts_engine="elevenlabs",
    )


def _map_words_to_segment_windows(
    combined_text: str, offsets: dict[int, tuple[int, int]], word_events: list[dict]
) -> dict[int, tuple[float, float]]:
    """Reconstructs each segment's (start, end) window in the edge-tts
    synthesized audio's own timeline. edge-tts's WordBoundary events arrive
    in original text order but only carry the word's own text + audio
    timing, not a character-offset into what we sent -- so each word's text
    is matched against combined_text via a forward-scanning cursor (matches
    always occur in order, confirmed live 2026-07-17), and whichever
    segment's [start_char, end_char) range (from
    _build_combined_text_and_offsets) contains that match position gets the
    word's audio time range folded into its running min/max.

    SentenceBoundary mode (simpler-looking, ~1:1 with segments) was tested
    live and rejected: it silently produces MORE boundary events than input
    segments whenever a segment contains more than one sentence (a realistic
    case for a longer translated line), which would misalign every segment
    after that point.
    """
    ordered_segments = sorted(offsets.items(), key=lambda kv: kv[1][0])

    windows: dict[int, list[float]] = {}
    cursor = 0
    for word in word_events:
        text = word["text"]
        pos = combined_text.find(text, cursor)
        if pos == -1:
            # Shouldn't normally happen -- edge-tts's own word text should
            # always be a substring of what we sent, in order. Skip rather
            # than crash the whole synthesis on one unmatched word.
            continue
        cursor = pos + len(text)
        word_start_s = word["offset"] / edge_tts_client.TICKS_PER_SECOND
        word_end_s = (word["offset"] + word["duration"]) / edge_tts_client.TICKS_PER_SECOND

        for i, (start_char, end_char) in ordered_segments:
            if start_char <= pos < end_char:
                if i not in windows:
                    windows[i] = [word_start_s, word_end_s]
                else:
                    windows[i][0] = min(windows[i][0], word_start_s)
                    windows[i][1] = max(windows[i][1], word_end_s)
                break

    return {i: (w[0], w[1]) for i, w in windows.items()}


def _dispatch_dubbing_web(
    qa: QAResult, video_path: Path, target_lang: str, voice_mode: str, sub_progress,
) -> DubbingResult:
    """Free alternative to the ElevenLabs path -- makes ZERO ElevenLabs
    calls. `voice_mode` must already be "male" or "female" (validated by
    dispatch_dubbing()) -- edge-tts has no voice cloning capability at all.
    The whole video is always treated as ONE group (same shape as
    ElevenLabs' "male"/"female" mode, via _group_segments_single()), voiced
    in a fixed Microsoft Edge neural voice (edge_tts_client.VOICE_MAP). No
    background sound preservation (ElevenLabs stem-separation only) -- the
    output video's audio is the dub clips alone.
    """
    groups = _group_segments_single(qa)
    if not groups:
        raise ValueError("No translated segments to dub -- QA result had no non-empty translated_text")
    indices = groups["All speakers"]

    clip_dir = settings.output_dir / "clips" / f"{video_path.stem}_{target_lang}"
    clip_dir.mkdir(parents=True, exist_ok=True)

    voice = edge_tts_client.resolve_voice(target_lang, voice_mode)
    sub_progress(f"Using free web voice '{voice}' for the whole video...")

    combined_text, offsets = _build_combined_text_and_offsets(qa, indices)
    sub_progress(f"Synthesizing all lines in one free call ({len(combined_text)} characters)...")
    audio_bytes, word_events = edge_tts_client.synthesize_with_word_boundaries(combined_text, voice)
    combined_audio_path = clip_dir / "web_combined.mp3"
    combined_audio_path.write_bytes(audio_bytes)

    segment_audio_windows = _map_words_to_segment_windows(combined_text, offsets, word_events)

    clip_paths: dict[int, Path] = {}
    clips: list[tuple[float, Path]] = []
    segment_group: dict[int, str] = {}
    for n, i in enumerate(indices, start=1):
        segment_group[i] = "All speakers"
        if i not in segment_audio_windows:
            raise ValueError(f"Segment {i} had no words matched in the edge-tts synthesis -- cannot cut its clip")
        audio_start, audio_end = segment_audio_windows[i]

        sub_progress(f"Cutting clip {n}/{len(indices)}...")
        clip_path = clip_dir / f"seg_{i}.mp3"
        cut_audio_clip(combined_audio_path, audio_start, audio_end, clip_path)
        clip_paths[i] = clip_path
        clips.append((qa.segments[i].start, clip_path))

    clips.sort(key=lambda c: c[0])

    output_path = settings.output_dir / f"dubbed_{target_lang}_{video_path.stem}.mp4"
    assemble_and_mux(video_path, clips, output_path, sub_progress=sub_progress)

    return DubbingResult(
        voice_ids={"All speakers": voice},
        video_path=output_path,
        status="dubbed",
        clip_paths=clip_paths,
        combined_audio_paths={"All speakers": combined_audio_path},
        segment_audio_windows=segment_audio_windows,
        segment_group=segment_group,
        voice_mode=voice_mode,
        background_preserved=False,
        tts_engine="web",
    )
