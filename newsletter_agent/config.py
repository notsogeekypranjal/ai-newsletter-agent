"""Settings, read from .env once and passed down as a dataclass."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALID_PROVIDERS = ("gemini", "mock")

# The issue length the brief asks for. The critic and the writer both use it.
MIN_ITEMS = 5
MAX_ITEMS = 7


@dataclass
class Settings:
    """Runtime configuration.

    provider:  "gemini" calls the real API, "mock" runs the same pipeline with a
               deterministic local writer. Mock is the default when there is no key.
    offline:   skip the network and read the bundled article snapshot.
    """

    provider: str = "mock"
    api_key: str | None = None
    model: str = "gemini-2.5-flash"
    offline: bool = False

    # How hard the self-critique step is allowed to push.
    min_score: int = 7
    max_revisions: int = 2
    max_human_rounds: int = 2

    # Research settings.
    lookback_days: int = 10
    max_candidates: int = 16
    min_relevance: int = 2

    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "output")

    @property
    def using_mock(self) -> bool:
        return self.provider == "mock"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        """Build settings from .env plus explicit overrides.

        Overrides win, so the CLI and the Streamlit app can change the mode
        without touching the environment.
        """
        load_dotenv(PROJECT_ROOT / ".env")

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
        requested = (os.getenv("NEWSLETTER_PROVIDER") or "").strip().lower()
        provider = requested or ("gemini" if api_key else "mock")
        offline_env = (os.getenv("NEWSLETTER_OFFLINE") or "").strip().lower()
        offline = offline_env in {"1", "true", "yes"}

        settings = cls(
            provider=provider,
            api_key=api_key,
            model=os.getenv("GEMINI_MODEL") or cls.model,
            offline=offline,
            output_dir=Path(os.getenv("NEWSLETTER_OUTPUT_DIR") or cls().output_dir),
        )

        for name, value in overrides.items():
            if value is not None:
                if not hasattr(settings, name):
                    raise ValueError(f"Unknown setting: {name}")
                setattr(settings, name, value)

        settings.validate()
        return settings

    def validate(self) -> None:
        if self.provider not in VALID_PROVIDERS:
            raise ValueError(
                f"provider must be one of {VALID_PROVIDERS}, got {self.provider!r}"
            )
        if self.provider == "gemini" and not self.api_key:
            raise ValueError(
                "provider is 'gemini' but no API key was found. Set GEMINI_API_KEY "
                "in .env, or leave NEWSLETTER_PROVIDER empty to run in mock mode."
            )
        if self.max_revisions < 0:
            raise ValueError("max_revisions cannot be negative")
