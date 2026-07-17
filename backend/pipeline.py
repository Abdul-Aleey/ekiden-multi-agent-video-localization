"""Pure orchestration of the 7-step pipeline. Zero HTTP/web imports.

This is the reusable API surface: any frontend (web, CLI, notebook, Electron)
can drive the whole thing with:

    from backend.pipeline import run_pipeline
    result = run_pipeline(Path("video.mp4"), target_lang="ja")

`voice_mode` ("clone" default | "male" | "female") and `tts_engine`
("elevenlabs" default | "web") are passed straight through to
dispatch_dubbing() -- see backend/dispatcher.py for what each does.

`on_progress`, if given, is called after each step starts/finishes so a caller
(e.g. the FastAPI adapter in api/server.py) can surface live progress without
this module knowing anything about HTTP, jobs, or polling.
"""

from __future__ import annotations

from pathlib import Path

from backend import llm_provider as llm_provider_module
from backend.agents.context_advisor import analyze_context
from backend.agents.glossary import build_glossary
from backend.agents.qa_reviewer import qa_review
from backend.agents.transcriber import transcribe
from backend.agents.translator import translate
from backend.dispatcher import dispatch_dubbing
from backend.models import PipelineResult, ProgressCallback, StepProgress
from backend.verification import verify_dub_integrity

STEPS = ("transcriber", "glossary", "context_advisor", "translator", "qa", "dispatcher", "verification")


def _notify(on_progress: ProgressCallback, step: str, state: str, preview: str = "") -> None:
    if on_progress is not None:
        on_progress(StepProgress(step=step, state=state, preview=preview))


def run_pipeline(
    video_path: Path,
    target_lang: str,
    on_progress: ProgressCallback = None,
    requested_provider: str | None = None,
    voice_mode: str = "clone",
    tts_engine: str = "elevenlabs",
) -> PipelineResult:
    video_path = Path(video_path)
    # Transcriber always runs on Gemini Vertex AI (see transcriber.py) --
    # resolve_provider() below only governs the remaining 4 reasoning steps.
    provider = llm_provider_module.resolve_provider(requested_provider)

    def step(name: str, fn, *args):
        _notify(on_progress, name, "active")
        try:
            result = fn(*args)
        except Exception as exc:
            _notify(on_progress, name, "error", str(exc))
            raise
        return result

    transcript = step("transcriber", transcribe, video_path)
    _notify(on_progress, "transcriber", "done", f"{len(transcript.segments)} segments")

    glossary = step("glossary", build_glossary, transcript, target_lang, provider)
    _notify(on_progress, "glossary", "done", f"{len(glossary.terms)} terms")

    style = step("context_advisor", analyze_context, transcript, target_lang, provider)
    _notify(on_progress, "context_advisor", "done", style.content_type)

    translation = step("translator", translate, transcript, glossary, style, target_lang, provider)
    _notify(on_progress, "translator", "done", f"{len(translation.segments)} segments translated")

    qa = step("qa", qa_review, translation, target_lang, provider)
    _notify(on_progress, "qa", "done", f"{qa.clean_count} clean / {qa.flagged_count} flagged")

    dubbing = step("dispatcher", dispatch_dubbing, qa, video_path, target_lang, on_progress, voice_mode, tts_engine)
    _notify(on_progress, "dispatcher", "done", dubbing.status)

    verification = step("verification", verify_dub_integrity, qa, dubbing, target_lang, on_progress)
    _notify(on_progress, "verification", "done", f"{verification.matched_count}/{len(verification.segments)} matched")

    return PipelineResult(
        target_lang=target_lang,
        llm_provider=provider,
        transcript=transcript,
        glossary=glossary,
        style_guidance=style,
        translation=translation,
        qa=qa,
        dubbing=dubbing,
        verification=verification,
    )
