"""Loads .env once and exposes a single typed `settings` object.

This is the only file that should read environment variables directly --
everything else imports `settings` from here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    demo_mode: bool
    llm_provider: str  # "kimi" | "gemini" -- kimi is the hackathon-mandatory target;
                        # gemini is a stand-in for testing the real pipeline before Kimi
                        # creds arrive (see CLAUDE.md). ElevenLabs Dispatcher is unaffected.
    allow_provider_switch: bool  # false (default) = frontend has no toggle and every
                                  # request is forced to "kimi" regardless of LLM_PROVIDER.
                                  # true = frontend shows a per-run Kimi/Gemini dropdown.
                                  # Keep false for the actual hackathon demo -- see CLAUDE.md.
    kimi_api_base: str
    kimi_api_key: str
    kimi_model: str
    gemini_model: str
    gemini_fallback_model: str  # tried if gemini_model isn't available in this project/region
    google_genai_use_vertexai: bool
    google_cloud_project: str
    google_cloud_location: str  # "global" by default -- gemini-3.x models are global-only,
                                 # a regional location (e.g. asia-northeast1) fails to serve them
    google_api_key: str
    elevenlabs_api_key: str
    use_audio_fallback: bool
    upload_dir: Path
    output_dir: Path

    def require_kimi(self) -> None:
        if self.demo_mode:
            return
        if not self.kimi_api_base or not self.kimi_api_key:
            raise RuntimeError(
                "KIMI_API_BASE / KIMI_API_KEY missing from .env and DEMO_MODE=false. "
                "Either set DEMO_MODE=true or fill in the Kimi credentials."
            )

    def require_gemini(self) -> None:
        if self.demo_mode:
            return
        # No GOOGLE_CLOUD_PROJECT check for the Vertex path -- gemini_client.py
        # deliberately doesn't pass `project=` to the Client, matching
        # kurasu-ai's working GlobalGemini exactly; the project is
        # auto-detected from the runtime (Cloud Run) or local gcloud ADC.
        if not self.google_genai_use_vertexai and not self.google_api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY missing from .env (needed when GOOGLE_GENAI_USE_VERTEXAI=false)."
            )

    def require_elevenlabs(self) -> None:
        if self.demo_mode:
            return
        if not self.elevenlabs_api_key:
            raise RuntimeError(
                "ELEVENLABS_API_KEY missing from .env and DEMO_MODE=false. "
                "Either set DEMO_MODE=true or fill in the ElevenLabs key."
            )


def _load_settings() -> Settings:
    upload_dir = PROJECT_ROOT / "uploads"
    output_dir = PROJECT_ROOT / "outputs"
    upload_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    return Settings(
        demo_mode=_bool("DEMO_MODE", True),
        llm_provider=os.getenv("LLM_PROVIDER", "kimi").strip().lower(),
        allow_provider_switch=_bool("ALLOW_PROVIDER_SWITCH", False),
        kimi_api_base=os.getenv("KIMI_API_BASE", "").rstrip("/"),
        kimi_api_key=os.getenv("KIMI_API_KEY", ""),
        kimi_model=os.getenv("KIMI_MODEL", "moonshotai/kimi-k2.7-code"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash"),
        google_genai_use_vertexai=_bool("GOOGLE_GENAI_USE_VERTEXAI", True),
        google_cloud_project=os.getenv("GOOGLE_CLOUD_PROJECT", ""),
        google_cloud_location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", ""),
        use_audio_fallback=_bool("USE_AUDIO_FALLBACK", False),
        upload_dir=upload_dir,
        output_dir=output_dir,
    )


settings = _load_settings()
