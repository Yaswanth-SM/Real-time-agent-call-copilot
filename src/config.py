"""Central configuration for Ziro AI Real-Time Agent Call Copilot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("ZIRO_GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    sentence_transformer_model: str = os.getenv("ZIRO_ST_MODEL", "all-MiniLM-L6-v2").strip()
    chroma_dir: Path = Path(os.getenv("ZIRO_CHROMA_DIR", str(BASE_DIR / ".chroma_db")))
    sop_file: Path = BASE_DIR / "data" / "sops" / "ziro_support_sops.json"
    sop_similarity_threshold: float = float(os.getenv("ZIRO_SOP_SIMILARITY_THRESHOLD", "0.30"))
    target_latency_ms: float = float(os.getenv("ZIRO_TARGET_LATENCY_MS", "1500"))
    max_context_turns: int = int(os.getenv("ZIRO_MAX_CONTEXT_TURNS", "6"))
    tier1_refund_limit_usd: float = 50.0


def get_config() -> AppConfig:
    """Return fresh configuration reading current environment variables."""
    return AppConfig(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("ZIRO_GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        sentence_transformer_model=os.getenv("ZIRO_ST_MODEL", "all-MiniLM-L6-v2").strip(),
        chroma_dir=Path(os.getenv("ZIRO_CHROMA_DIR", str(BASE_DIR / ".chroma_db"))),
        sop_file=BASE_DIR / "data" / "sops" / "ziro_support_sops.json",
        sop_similarity_threshold=float(os.getenv("ZIRO_SOP_SIMILARITY_THRESHOLD", "0.30")),
        target_latency_ms=float(os.getenv("ZIRO_TARGET_LATENCY_MS", "1500")),
        max_context_turns=int(os.getenv("ZIRO_MAX_CONTEXT_TURNS", "6")),
        tier1_refund_limit_usd=50.0,
    )
