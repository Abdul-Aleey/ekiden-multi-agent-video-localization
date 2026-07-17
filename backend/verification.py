"""Step 7: Closed-loop verification -- NOT a Kimi/LLM step, deliberately.

Makes ONE ElevenLabs Speech-to-Text call per SPEAKER on that speaker's
combined synthesized dub audio (not one call per segment -- a 2-speaker
video makes 2 STT calls, not N) and uses ElevenLabs' own word-level timing in
each response to bucket the transcription back into per-segment text,
reusing the exact character-alignment-derived windows the Dispatcher computed
when cutting per-segment clips (`DubbingResult.segment_audio_windows`,
`DubbingResult.combined_audio_paths`). Each segment's bucketed text is then
diffed against `translated_text`, to prove the words actually spoken match
what the agent chain approved -- with evidence, not just the architectural
claim that "we sent the QA-approved text" guarantees it.

This is plain code on purpose: whether two strings match is a deterministic
matching problem, not a reasoning problem. Asking an LLM to judge "do these
match" would make the proof itself less trustworthy, not more -- same reason
backend/dispatcher.py isn't a Kimi agent either.

Trade-off vs. the earlier per-clip-STT design: bucketing by word midpoint is
slightly less precise right at segment boundaries (STT's own word timing is
an independent measurement from the TTS alignment used to cut the windows,
so the two don't line up frame-for-frame) -- acceptable since this step's
job is catching a genuinely wrong/garbled segment, not adjudicating a
single boundary word, and it cuts Verification from one ElevenLabs call per
segment to exactly one call per pipeline run.

Matching is fuzzy (similarity ratio), not exact equality -- two real issues
found live with Japanese content: (1) ElevenLabs' STT returns one "word"
entry per CHARACTER for Japanese (it doesn't tokenize into space-separated
words the way English does), so naively joining with " " produced spurious
spaces between every character; fixed by stripping ALL whitespace, not just
collapsing it. (2) An embedded Latin acronym in the translation ("LEAP",
inside Japanese brackets) is necessarily SPOKEN as its Japanese phonetic
transliteration ("リープ") -- a genuinely correct dub, not an error, but the
literal characters will never match a Latin-script comparison. No text
normalization can fix a real pronunciation transformation, so exact equality
was replaced with a similarity-ratio threshold: confirmed live that a
same-content segment differing only by that one transliterated acronym
scores ~0.93, while the mock test's deliberately wrong segment scores near
0 -- comfortably separated by the 0.85 threshold used here.
"""

from __future__ import annotations

import difflib
import re

from backend import demo_mocks
from backend.config import settings
from backend.elevenlabs_client import transcribe_audio_bytes
from backend.models import DubbingResult, ProgressCallback, QAResult, StepProgress, VerificationResult, VerificationSegment

_MATCH_THRESHOLD = 0.85
_PUNCTUATION_RE = re.compile(r"[\s　「」『』【】〈〉《》,.!?！？、。:：;；\"'()（）]+")


def _normalize(text: str) -> str:
    """Strips ALL whitespace (not just collapses it -- CJK text has none
    naturally, and per-character STT "words" would otherwise leave spurious
    spaces between every character) and punctuation that's never spoken
    aloud, so comparison focuses on actual spoken content.
    """
    return _PUNCTUATION_RE.sub("", text)


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _bucket_words_by_window(words: list[dict], windows: dict[int, tuple[float, float]]) -> dict[int, str]:
    """Assigns each transcribed word to the segment whose (start, end) window
    (in the combined synthesized audio's own timeline) contains the word's
    midpoint, then joins each segment's words back into text, in order. The
    last window (by start time) absorbs any word past its own end -- STT's
    trailing silence detection can run slightly past where TTS's own
    alignment said the last character ended.
    """
    ordered = sorted(windows.items(), key=lambda kv: kv[1][0])
    buckets: dict[int, list[tuple[float, str]]] = {i: [] for i in windows}
    for word in words:
        mid = (word["start"] + word["end"]) / 2
        for pos, (i, (start, end)) in enumerate(ordered):
            is_last = pos == len(ordered) - 1
            if start <= mid < end or (is_last and mid >= start):
                buckets[i].append((word["start"], word["text"]))
                break
    return {i: " ".join(text for _, text in sorted(entries)) for i, entries in buckets.items()}


def verify_dub_integrity(
    qa: QAResult, dubbing: DubbingResult, target_lang: str, on_progress: ProgressCallback = None
) -> VerificationResult:
    if settings.demo_mode:
        return demo_mocks.mock_verification(qa)

    if dubbing.tts_engine == "web":
        # tts_engine="web" makes ZERO ElevenLabs calls by design (that's the
        # whole point of the free option) -- Verification's only mechanism
        # is an ElevenLabs Speech-to-Text call, so it's skipped entirely
        # here rather than silently reporting fake results or breaking that
        # promise to make one anyway.
        return VerificationResult(
            matched_count=0,
            mismatched_count=0,
            segments=[],
            note="Verification skipped -- TTS (Web) mode doesn't use ElevenLabs, so no "
            "Speech-to-Text call is made, to keep this mode's \"no ElevenLabs call\" guarantee.",
        )

    if not dubbing.combined_audio_paths or not dubbing.segment_audio_windows:
        return VerificationResult(matched_count=0, mismatched_count=0, segments=[], note="No synthesized audio to verify")

    # Group segment indices by dubbing.segment_group -- the ACTUAL grouping
    # dispatcher.py used for synthesis, not the segment's own `speaker` field.
    # Those two only coincide in voice_mode="clone" (one group per real
    # speaker); in "male"/"female" voice_mode every segment's `speaker` is
    # still e.g. "Speaker 1"/"Speaker 2" from the Transcriber, but they were
    # ALL synthesized together under one shared "All speakers" key -- using
    # `seg.speaker` here would look up a key that doesn't exist in
    # combined_audio_paths for every real speaker, silently skip every
    # segment (empty actual_by_segment), and flag everything as mismatched.
    # Real bug, found live 2026-07-17.
    indices_by_group: dict[str, list[int]] = {}
    for i in range(len(qa.segments)):
        if i in dubbing.segment_audio_windows and i in dubbing.segment_group:
            indices_by_group.setdefault(dubbing.segment_group[i], []).append(i)

    actual_by_segment: dict[int, str] = {}
    for group_label, indices in indices_by_group.items():
        combined_audio_path = dubbing.combined_audio_paths.get(group_label)
        if combined_audio_path is None:
            continue
        if on_progress is not None:
            on_progress(StepProgress(step="verification", state="active", preview=f"Transcribing {group_label}'s dub audio (ElevenLabs Speech-to-Text)..."))
        _, words = transcribe_audio_bytes(combined_audio_path.read_bytes(), filename=combined_audio_path.name)
        windows = {i: dubbing.segment_audio_windows[i] for i in indices}
        actual_by_segment.update(_bucket_words_by_window(words, windows))

    if on_progress is not None:
        on_progress(StepProgress(step="verification", state="active", preview="Comparing transcription against QA-approved translation..."))

    segments = []
    matched = 0
    for i, seg in enumerate(qa.segments):
        if i not in dubbing.segment_audio_windows:
            continue
        expected = (seg.translated_text or "").strip()
        actual = actual_by_segment.get(i, "")
        is_match = _similarity(_normalize(expected), _normalize(actual)) >= _MATCH_THRESHOLD
        if is_match:
            matched += 1
        segments.append(VerificationSegment(index=i, expected_text=expected, actual_text=actual, matched=is_match))

    return VerificationResult(
        matched_count=matched,
        mismatched_count=len(segments) - matched,
        segments=segments,
    )
