"""Assembles per-segment TTS clips into a single audio track and muxes it
onto the source video, replacing the original audio track entirely.

Each clip is placed at its original segment start time, UNLESS its real
synthesized duration would still be playing when the next segment's original
line was supposed to start -- in that case later clips are pushed later by
exactly the overrun (see `_resolve_shifted_starts`), so two lines never
overlap. If that pushes the total dub past the source video's own length,
the video is extended with a SINGLE held-frame freeze appended after its
natural end (see `_pad_video_at_end`), covering the total accumulated
overrun in one place. An earlier version inserted a separate local freeze at
each individual overrun boundary instead of one at the end -- reverted after
live testing showed multiple small freezes scattered through the video read
as "stuck"/choppy, while one clean pause at the end looked better, even
though it means audio can drift out of exact visual sync for segments after
the first overrun. Accepted trade-off: this pipeline is explicitly
"timing-aware, not frame-perfect" per REQUIREMENTS.md.

Direct ffmpeg subprocess calls throughout, not pydub's `AudioSegment.from_file`
-- that needs ffprobe, which the bundled `imageio_ffmpeg` binary doesn't
include (confirmed live: FileNotFoundError on ffprobe).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Plain string callback, not backend.models.ProgressCallback -- this module
# has no business knowing about pipeline steps/StepProgress, only about
# reporting "here's what I'm doing right now" one line at a time. Callers
# (backend/dispatcher.py) adapt this into whatever their own progress
# reporting needs.
SubProgress = Optional[Callable[[str], None]]


def _report(sub_progress: SubProgress, message: str) -> None:
    if sub_progress is not None:
        sub_progress(message)


class AudioAssemblyError(Exception):
    """Raised for any ffmpeg extraction/assembly/mux failure."""


# Probes (metadata reads, single-frame grabs) never legitimately involve
# decoding/encoding real video content, so a short fixed timeout is fine
# regardless of video length. Real encode operations are NOT given a fixed
# cap -- how long they legitimately take scales with both how much content
# they're processing and how constrained the CPU is (confirmed live: a real
# ~500s run on Cloud Run was normal, not stuck, for what would be seconds
# locally). `_encode_timeout()` scales the allowance with the actual
# duration of content being encoded instead of guessing a fixed number.
# Both still exist purely so a genuinely STUCK ffmpeg invocation eventually
# fails loudly with a clear error instead of hanging forever with zero
# diagnostic -- confirmed live: none of these subprocess calls previously
# had any timeout at all.
_PROBE_TIMEOUT_S = 30
_ENCODE_SECONDS_PER_CONTENT_SECOND = 20  # generous multiplier for slow/constrained CPUs
_ENCODE_TIMEOUT_FLOOR_S = 60

# Cap on how much an overrunning clip gets sped up (pitch-preserving) to
# close the gap toward its original window, before giving up and letting the
# remainder fall through to the shift/end-freeze fallback below. Lowered
# from 1.3x to 1.1x after live testing -- 1.3x (30% faster) sounded
# noticeably rushed, not just brisk. Not a value ffmpeg or ElevenLabs
# prescribes, just what sounded acceptable in practice.
_MAX_SPEEDUP = 1.1


def _encode_timeout(content_duration_s: float) -> int:
    return max(_ENCODE_TIMEOUT_FLOOR_S, int(content_duration_s * _ENCODE_SECONDS_PER_CONTENT_SECOND))


def _run_ffmpeg(args: list[str], *, action: str, timeout: int) -> None:
    try:
        result = subprocess.run([FFMPEG, "-y", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise AudioAssemblyError(
            f"ffmpeg timed out after {timeout}s during {action} -- likely stuck or asked to "
            f"produce something unreasonably long (check for a bad duration/offset calculation upstream)"
        ) from exc
    if result.returncode != 0:
        raise AudioAssemblyError(f"ffmpeg failed during {action}: {result.stderr[-1000:]}")


def extract_speaker_sample(
    video_path: Path,
    segments: list[tuple[float, float]],
    out_path: Path,
    work_dir: Path,
    *,
    max_seconds: float = 60.0,
) -> Path:
    """Extracts and concatenates audio from just THIS speaker's own segments
    (start, end pairs, already in chronological order) -- not a blind
    first-N-seconds grab, which risks capturing a DIFFERENT speaker's voice
    if they aren't the first to talk in a multi-speaker video. Stops
    accumulating once `max_seconds` of sample audio has been gathered.
    """
    pieces: list[Path] = []
    total = 0.0
    for i, (start, end) in enumerate(segments):
        if total >= max_seconds:
            break
        piece_end = min(end, start + (max_seconds - total))
        if piece_end - start < 0.05:
            continue
        piece_path = work_dir / f"{out_path.stem}_piece_{i}.mp3"
        _run_ffmpeg(
            ["-i", str(video_path), "-ss", str(start), "-to", str(piece_end), "-vn", "-acodec", "libmp3lame", str(piece_path)],
            action=f"speaker sample piece extraction ({start}-{piece_end}s)",
            timeout=_encode_timeout(piece_end - start),
        )
        pieces.append(piece_path)
        total += piece_end - start

    if not pieces:
        raise AudioAssemblyError(f"No usable audio found to build a voice sample for {out_path.stem}")

    concat_inputs: list[str] = []
    concat_labels: list[str] = []
    for i, piece in enumerate(pieces):
        concat_inputs += ["-i", str(piece)]
        concat_labels.append(f"[{i}:a]")
    filter_complex = f"{''.join(concat_labels)}concat=n={len(pieces)}:v=0:a=1[aout]"
    _run_ffmpeg(
        [*concat_inputs, "-filter_complex", filter_complex, "-map", "[aout]", "-acodec", "libmp3lame", str(out_path)],
        action="speaker sample concat",
        timeout=_encode_timeout(total),
    )
    return out_path


def cut_audio_clip(source_path: Path, start: float, end: float, out_path: Path) -> Path:
    """Extracts [start, end) seconds from `source_path` into its own file --
    used to split ElevenLabs' single combined text-to-speech-with-timestamps
    synthesis (one call for the whole script) into individual per-segment
    clips using the character-alignment-derived boundaries computed by
    `backend/dispatcher.py`.
    """
    _run_ffmpeg(
        ["-i", str(source_path), "-ss", str(start), "-to", str(end), "-acodec", "libmp3lame", str(out_path)],
        action=f"audio clip cut ({start}-{end}s)",
        timeout=_encode_timeout(end - start),
    )
    return out_path


def extract_full_audio(video_path: Path, out_path: Path) -> Path:
    """Extracts the WHOLE original audio track (no time bounds) -- used as
    input to ElevenLabs' stem-separation (backend/elevenlabs_client.py
    separate_stems()) so background music/ambience can be preserved in the
    final mix instead of being discarded entirely along with the original
    dialogue.
    """
    duration = get_duration_seconds(video_path)
    _run_ffmpeg(
        ["-i", str(video_path), "-vn", "-acodec", "libmp3lame", str(out_path)],
        action="full audio track extraction",
        timeout=_encode_timeout(duration),
    )
    return out_path


def _speed_up_clip(clip_path: Path, factor: float, out_path: Path, original_duration: float) -> Path:
    """Pitch-preserving time-stretch via ffmpeg's `atempo` filter -- speeds
    up playback by `factor` (e.g. 1.2 = 20% faster) without raising pitch,
    unlike naively resampling. `atempo`'s single-instance range is 0.5-2.0,
    comfortably covering every factor this pipeline ever requests (capped at
    `_MAX_SPEEDUP`).
    """
    _run_ffmpeg(
        ["-i", str(clip_path), "-filter:a", f"atempo={factor}", "-acodec", "libmp3lame", str(out_path)],
        action=f"clip speed-up ({factor:.2f}x)",
        timeout=_encode_timeout(original_duration),
    )
    return out_path


def get_duration_seconds(media_path: Path) -> float:
    """Parses "Duration: HH:MM:SS.ss" from ffmpeg's stderr -- no ffprobe binary
    is available (see module docstring), so this is the only way to learn a
    synthesized clip's real length.
    """
    result = subprocess.run([FFMPEG, "-i", str(media_path)], capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", result.stderr)
    if not match:
        raise AudioAssemblyError(f"Could not parse duration from ffmpeg output for {media_path}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


_ACCEPTABLE_CONTAINERS = (".mp4", ".mov")


def _probe_codecs(video_path: Path) -> tuple[str, str]:
    """Parses the video/audio codec names off ffmpeg -i's stream-info lines
    (no ffprobe binary available, see module docstring), e.g. ("h264", "aac").
    Empty string for a stream that isn't present/parseable.
    """
    result = subprocess.run([FFMPEG, "-i", str(video_path)], capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S)
    video_match = re.search(r"Stream #\d+:\d+.*?: Video:\s*(\w+)", result.stderr)
    audio_match = re.search(r"Stream #\d+:\d+.*?: Audio:\s*(\w+)", result.stderr)
    return (video_match.group(1) if video_match else "", audio_match.group(1) if audio_match else "")


def ensure_h264_aac_mp4(video_path: Path, out_path: Path) -> Path:
    """Re-encodes to an MP4 container with H.264 video + AAC audio if the
    source isn't already one. Needed because `gemini_client.py
    transcribe_video()` hardcodes `mime_type="video/mp4"` on every upload
    regardless of the source's real container/codec -- an unconverted
    `.mov`, or an `.mp4` carrying HEVC/VP9, would be sent to Gemini
    mislabeled rather than erroring. Skips the re-encode (returns
    `video_path` unchanged) if the source already qualifies, so the common
    case (most uploads are already MP4/H.264/AAC) pays no re-encode cost.
    """
    video_codec, audio_codec = _probe_codecs(video_path)
    if video_path.suffix.lower() in _ACCEPTABLE_CONTAINERS and video_codec == "h264" and audio_codec in ("aac", ""):
        return video_path

    duration = get_duration_seconds(video_path)
    _run_ffmpeg(
        ["-i", str(video_path), "-c:v", "libx264", "-c:a", "aac", str(out_path)],
        action="normalize video to H.264/AAC MP4 for Gemini",
        timeout=_encode_timeout(duration),
    )
    return out_path


def _get_fps(video_path: Path) -> str:
    """Parses "<N> fps" from ffmpeg's stderr stream-info line, so freeze
    clips (image2video, defaults to 25fps otherwise) match the source
    video's own frame rate for a clean concat.
    """
    result = subprocess.run([FFMPEG, "-i", str(video_path)], capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S)
    match = re.search(r"(\d+(?:\.\d+)?)\s*fps", result.stderr)
    return match.group(1) if match else "25"


def _resolve_shifted_starts(
    clips: list[tuple[float, Path]], video_duration: float, *, min_gap: float = 0.03, sub_progress: SubProgress = None
) -> tuple[list[tuple[float, Path]], float]:
    """Clips are assumed to already be in chronological (original start)
    order. For each clip, compares its real synthesized duration against the
    time window until the next segment's ORIGINAL start (or the end of the
    video, for the last segment).

    Where a clip overruns its window, it's first sped up (pitch-preserving,
    capped at `_MAX_SPEEDUP`) to close as much of the gap as possible without
    sounding rushed -- only the overrun that's LEFT AFTER that gets pushed
    onto every later clip, so two clips never overlap and a clip only shifts
    if an earlier one actually overran.

    Returns (clips with shifted start times -- and, for any clip that was
    sped up, a replacement clip_path pointing at the sped-up file, total
    accumulated overrun seconds -- handed to `_pad_video_at_end` as a single
    number, not a list of individual freeze points).
    """
    shifted: list[tuple[float, Path]] = []
    cumulative_shift = 0.0
    for i, (original_start, clip_path) in enumerate(clips):
        next_original_start = clips[i + 1][0] if i + 1 < len(clips) else video_duration
        window = max(0.0, next_original_start - original_start)
        duration = get_duration_seconds(clip_path)
        # A single QA-approved segment's clip running this long almost
        # certainly means something upstream computed a wrong duration/offset
        # (e.g. a bad character-alignment index) rather than a genuinely slow
        # line -- fail fast with the actual numbers instead of silently
        # asking ffmpeg to build/hold an implausibly long freeze clip.
        if duration > 120.0:
            raise AudioAssemblyError(
                f"Clip {clip_path.name} measured at {duration:.1f}s, which is implausible for a single "
                f"QA-approved segment -- likely a bad duration/offset calculation upstream, not a real overrun."
            )

        if duration > window > 0:
            ideal_factor = duration / window
            factor = min(ideal_factor, _MAX_SPEEDUP)
            if factor > 1.01:  # not worth a re-encode for a near-1.0x nudge
                _report(sub_progress, f"Segment ran long -- speeding up {factor:.2f}x to close the gap...")
                sped_path = clip_path.with_name(clip_path.stem + "_sped.mp3")
                _speed_up_clip(clip_path, factor, sped_path, duration)
                clip_path = sped_path
                duration = get_duration_seconds(clip_path)

        shifted.append((original_start + cumulative_shift, clip_path))
        overrun = duration - window
        if overrun > 0:
            cumulative_shift += overrun + min_gap
    return shifted, cumulative_shift


def _pad_video_at_end(
    video_path: Path, total_freeze_duration: float, video_duration: float, out_path: Path, work_dir: Path,
    sub_progress: SubProgress = None,
) -> Path:
    """Extends the video by `total_freeze_duration` seconds via a single
    held-frame freeze appended after its own natural end.

    Re-encodes the whole video first into a known-good file, then grabs a
    real last frame from THAT file via -sseof (seek-from-end-of-file, based
    on the demuxer's actual content) rather than seeking near the ORIGINAL
    video's own declared duration -- a video's reported Duration metadata
    can exceed its actual last decodable frame (confirmed live), so seeking
    close to it is unreliable regardless of how much buffer is used; seeking
    into a file we just created ourselves is exact.
    """
    _report(sub_progress, "Extending video to cover timing overrun...")

    full_copy = work_dir / "full_video.mp4"
    _run_ffmpeg(
        ["-i", str(video_path), "-c:v", "libx264", "-an", str(full_copy)],
        action="full video re-encode",
        timeout=_encode_timeout(video_duration),
    )

    frame_path = work_dir / "last_frame.png"
    _run_ffmpeg(
        ["-sseof", "-0.2", "-i", str(full_copy), "-update", "1", "-vframes", "1", str(frame_path)],
        action="last frame extraction",
        timeout=_PROBE_TIMEOUT_S,
    )
    if not frame_path.exists():
        raise AudioAssemblyError("last frame extraction reported success but wrote no file")

    fps = _get_fps(video_path)
    freeze_path = work_dir / "end_freeze.mp4"
    _run_ffmpeg(
        [
            "-loop", "1", "-i", str(frame_path),
            "-t", str(total_freeze_duration), "-r", fps,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(freeze_path),
        ],
        action=f"end freeze clip ({total_freeze_duration}s)",
        timeout=_encode_timeout(total_freeze_duration),
    )

    _report(sub_progress, "Appending freeze to end of video...")
    filter_complex = "[0:v][1:v]concat=n=2:v=1:a=0[vout]"
    _run_ffmpeg(
        ["-i", str(full_copy), "-i", str(freeze_path), "-filter_complex", filter_complex, "-map", "[vout]", "-an", "-c:v", "libx264", str(out_path)],
        action="video end-freeze concat",
        timeout=_encode_timeout(video_duration + total_freeze_duration),
    )
    return out_path


def assemble_and_mux(
    video_path: Path, clips: list[tuple[float, Path]], output_path: Path, sub_progress: SubProgress = None,
    background_audio_path: Path | None = None,
) -> Path:
    """`clips` is a list of (original_start_time_seconds, clip_path) pairs --
    one per QA-approved segment with non-empty translated text, in
    chronological order. Overrun points are resolved first (see
    `_resolve_shifted_starts` -- overrunning clips are sped up, capped, to
    close the gap before any remaining overrun pushes later clips out) so no
    two clips ever overlap and the video never runs out mid-line; clips are
    then placed via ffmpeg's `adelay` filter and mixed into one track
    (normalize=0, since clips no longer overlap -- amix's default
    normalization would otherwise quietly divide volume by clip count), and
    the source video's audio track is replaced with the result.

    `background_audio_path`, if given, is the ORIGINAL video's instrumental
    stem (backend/elevenlabs_client.py separate_stems(), called by
    dispatcher.py) -- mixed in at its own natural/original volume (no
    ducking, normalize=0 still applies to the whole mix) starting at t=0, so
    background music/ambience survives in the final dub instead of being
    discarded along with the original dialogue. It spans the ORIGINAL
    video's timeline 1:1 with no time-shift; amix's `duration=longest`
    automatically pads it with silence if the dub timeline runs longer
    (e.g. the video was extended by `_pad_video_at_end` below) -- same
    accepted trade-off as segments after the first overrun drifting out of
    exact visual sync (see "Timing and overlap handling" in CLAUDE.md).
    """
    if not clips:
        raise AudioAssemblyError("No TTS clips to assemble -- QA result had no translated segments")

    _report(sub_progress, "Measuring source video and synthesized clip durations...")
    video_duration = get_duration_seconds(video_path)
    clips, total_overrun = _resolve_shifted_starts(clips, video_duration, sub_progress=sub_progress)
    total_duration = video_duration + total_overrun

    inputs: list[str] = []
    filter_parts: list[str] = []
    labels: list[str] = []
    for i, (start, clip_path) in enumerate(clips):
        inputs += ["-i", str(clip_path)]
        delay_ms = max(0, round(start * 1000))
        filter_parts.append(f"[{i}:a]adelay={delay_ms}:all=1[a{i}]")
        labels.append(f"[a{i}]")

    num_mix_inputs = len(clips)
    if background_audio_path is not None:
        inputs += ["-i", str(background_audio_path)]
        labels.append(f"[{num_mix_inputs}:a]")
        num_mix_inputs += 1

    filter_parts.append(f"{''.join(labels)}amix=inputs={num_mix_inputs}:duration=longest:normalize=0[aout]")
    filter_complex = ";".join(filter_parts)

    _report(sub_progress, f"Building audio timeline from {len(clips)} clip(s)...")
    assembled_audio = output_path.with_name(output_path.stem + "_audio.wav")
    _run_ffmpeg(
        [*inputs, "-filter_complex", filter_complex, "-map", "[aout]", str(assembled_audio)],
        action="audio timeline assembly",
        timeout=_encode_timeout(total_duration),
    )

    # The common case: nothing overran, so the source video is used as-is,
    # unmodified, and the final mux below is a fast stream copy.
    mux_video_path = video_path
    work_dir: Path | None = None
    if total_overrun > 0:
        _report(sub_progress, f"Segment(s) ran {total_overrun:.1f}s longer than their original window -- extending video...")
        work_dir = output_path.parent / (output_path.stem + "_freeze_work")
        work_dir.mkdir(parents=True, exist_ok=True)
        stretched_video = output_path.with_name(output_path.stem + "_stretched.mp4")
        mux_video_path = _pad_video_at_end(
            video_path, total_overrun, video_duration, stretched_video, work_dir, sub_progress=sub_progress
        )

    _report(sub_progress, "Muxing final video...")
    _run_ffmpeg(
        [
            "-i", str(mux_video_path), "-i", str(assembled_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac",
            str(output_path),
        ],
        action="video mux",
        timeout=_encode_timeout(total_duration),
    )
    assembled_audio.unlink(missing_ok=True)
    if total_overrun > 0:
        mux_video_path.unlink(missing_ok=True)
        shutil.rmtree(work_dir, ignore_errors=True)
    return output_path
