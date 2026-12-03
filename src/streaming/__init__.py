"""Streaming & WebSocket STT integration interfaces."""

from src.streaming.websocket_adapter import (
    TranscriptStreamSource,
    WebSocketSTTAdapter,
    parse_stt_payload,
)

__all__ = [
    "TranscriptStreamSource",
    "WebSocketSTTAdapter",
    "parse_stt_payload",
]
