"""Thin FastAPI adapter over backend.pipeline. No business logic here --
every endpoint just translates HTTP <-> the plain-Python pipeline API.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from api import jobs
from backend import elevenlabs_client, gemini_client, kimi_client, llm_provider
from backend.config import PROJECT_ROOT, settings
from backend.dispatcher import VALID_TTS_ENGINES, VALID_VOICE_MODES
from backend.models import PipelineResult, Segment, StepProgress
from backend.pipeline import run_pipeline

app = FastAPI(title="Ekiden Video Localization API")


def _segment_dict(seg: Segment) -> dict:
    return {
        "start": seg.start,
        "end": seg.end,
        "speaker": seg.speaker,
        "original_text": seg.original_text,
        "translated_text": seg.translated_text,
        "flag": seg.flag,
    }


def _serialize_result(result: PipelineResult) -> dict:
    return {
        "target_lang": result.target_lang,
        "llm_provider": result.llm_provider,
        "transcript": {"segments": [_segment_dict(s) for s in result.transcript.segments]},
        "glossary": {"terms": [{"term": t.term, "translation": t.translation} for t in result.glossary.terms]},
        "style_guidance": {
            "content_type": result.style_guidance.content_type,
            "target_audience": result.style_guidance.target_audience,
            "tone": result.style_guidance.tone,
            "style_notes": result.style_guidance.style_notes,
        },
        "translation": {"segments": [_segment_dict(s) for s in result.translation.segments]},
        "qa": {
            "segments": [_segment_dict(s) for s in result.qa.segments],
            "clean_count": result.qa.clean_count,
            "flagged_count": result.qa.flagged_count,
        },
        "dubbing": {
            "voice_ids": result.dubbing.voice_ids,
            "status": result.dubbing.status,
            "voice_mode": result.dubbing.voice_mode,
            "tts_engine": result.dubbing.tts_engine,
            "background_preserved": result.dubbing.background_preserved,
            "video_url": f"/media/outputs/{result.dubbing.video_path.name}",
        },
        "verification": {
            "matched_count": result.verification.matched_count,
            "mismatched_count": result.verification.mismatched_count,
            "note": result.verification.note,
            "segments": [
                {
                    "index": s.index,
                    "expected_text": s.expected_text,
                    "actual_text": s.actual_text,
                    "matched": s.matched,
                }
                for s in result.verification.segments
            ],
        },
    }


def _serialize_job(job: jobs.Job) -> dict:
    return {
        "id": job.id,
        "status": job.status,
        "steps": job.steps,
        "error": job.error,
        "original_video_url": f"/media/uploads/{job.video_filename}",
        "result": _serialize_result(job.result) if job.result else None,
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "demo_mode": settings.demo_mode,
        "allow_provider_switch": settings.allow_provider_switch,
        "default_llm_provider": llm_provider.resolve_provider(),
        "transcriber_provider": "gemini",  # always Gemini, unconditionally -- see transcriber.py
    }


@app.post("/pipeline/run")
async def start_pipeline(
    file: UploadFile = File(...),
    target_lang: str = Form(...),
    llm_provider_choice: str | None = Form(None, alias="llm_provider"),
    voice_mode: str = Form("clone"),
    tts_engine: str = Form("elevenlabs"),
) -> dict:
    if voice_mode not in VALID_VOICE_MODES:
        raise HTTPException(status_code=422, detail=f"voice_mode must be one of {VALID_VOICE_MODES}")
    if tts_engine not in VALID_TTS_ENGINES:
        raise HTTPException(status_code=422, detail=f"tts_engine must be one of {VALID_TTS_ENGINES}")
    if tts_engine == "web" and voice_mode == "clone":
        raise HTTPException(
            status_code=422,
            detail="voice_mode='clone' is not supported with tts_engine='web' -- choose 'male' or 'female'",
        )

    job = jobs.create_job(target_lang, video_filename="")
    provider = llm_provider.resolve_provider(llm_provider_choice)

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_filename = f"{job.id}{suffix}"
    video_path = settings.upload_dir / video_filename
    video_path.write_bytes(await file.read())
    job.video_filename = video_filename

    def on_progress(p: StepProgress) -> None:
        jobs.update_step(job.id, p.step, p.state, p.preview)

    def worker() -> None:
        try:
            result = run_pipeline(
                video_path, target_lang, on_progress=on_progress, requested_provider=provider,
                voice_mode=voice_mode, tts_engine=tts_engine,
            )
            jobs.set_completed(job.id, result)
        except Exception as exc:  # surfaced to the UI via job.error, not a stack trace
            jobs.set_failed(job.id, str(exc))

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job.id, "llm_provider": provider, "voice_mode": voice_mode, "tts_engine": tts_engine}


@app.get("/connections/status")
async def connections_status() -> dict:
    """On-demand real connectivity check for Kimi, Gemini/Vertex AI, and
    ElevenLabs -- each makes a minimal live call, not just a "key is set"
    check. Not called automatically (costs a few tokens/a request each time),
    only when the frontend's "Test connections" button is clicked.
    """
    (kimi_ok, kimi_detail), (gemini_ok, gemini_detail), (eleven_ok, eleven_detail) = await asyncio.gather(
        asyncio.to_thread(kimi_client.check_connection),
        asyncio.to_thread(gemini_client.check_connection),
        asyncio.to_thread(elevenlabs_client.check_connection),
    )
    return {
        "kimi": {"connected": kimi_ok, "detail": kimi_detail},
        "gemini": {"connected": gemini_ok, "detail": gemini_detail},
        "elevenlabs": {"connected": eleven_ok, "detail": eleven_detail},
    }


@app.get("/pipeline/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return _serialize_job(job)


# Mounted last so the API routes above take precedence over the catch-all static mount.
app.mount("/media/uploads", StaticFiles(directory=settings.upload_dir), name="uploads")
app.mount("/media/outputs", StaticFiles(directory=settings.output_dir), name="outputs")
app.mount("/", StaticFiles(directory=PROJECT_ROOT / "frontend", html=True), name="frontend")
