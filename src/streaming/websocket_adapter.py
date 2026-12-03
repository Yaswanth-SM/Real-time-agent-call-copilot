"""WebSocket Speech-to-Text (STT) adapter interface for live call audio pipelines."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import websockets

from src.engine.processor import EventDrivenCopilotProcessor
from src.models import ConversationState, ProcessedTurn, SpeakerType, TranscriptChunkEvent


def parse_stt_payload(raw: str | dict[str, Any]) -> TranscriptChunkEvent:
    """Validate and normalize an incoming STT JSON frame into a TranscriptChunkEvent."""
    data = json.loads(raw) if isinstance(raw, str) else dict(raw)
    raw_speaker = str(data.get("speaker", "Customer")).strip().lower()
    speaker: SpeakerType = "Agent" if raw_speaker in ("agent", "rep", "support", "1") else "Customer"
    text = str(data.get("text", "")).strip()
    if not text:
        raise ValueError("STT payload 'text' cannot be empty.")

    kwargs: dict[str, Any] = {
        "speaker": speaker,
        "text": text,
        "is_final": bool(data.get("is_final", True)),
        "source": "websocket_stt",
    }
    if data.get("chunk_id"):
        kwargs["chunk_id"] = str(data["chunk_id"])
    if data.get("timestamp"):
        kwargs["timestamp"] = str(data["timestamp"])
    return TranscriptChunkEvent(**kwargs)


class TranscriptStreamSource(ABC):
    """Abstract interface for any real-time transcript stream source (WebSocket, simulator, etc.)."""

    @abstractmethod
    def stream_chunks(self) -> AsyncIterator[TranscriptChunkEvent]:
        """Yield TranscriptChunkEvent objects as they arrive."""


class WebSocketSTTAdapter(TranscriptStreamSource):
    """Connects to a WebSocket STT gateway (e.g., Deepgram, AssemblyAI, WhisperLive).

    Expected JSON frame schema from the STT gateway:
    {
        "chunk_id": "optional-id",
        "speaker": "Customer" | "Agent",
        "text": "transcribed utterance",
        "is_final": true,
        "timestamp": "14:22:05"
    }
    """

    def __init__(self, ws_url: str, max_messages: int | None = None) -> None:
        self.ws_url = ws_url
        self.max_messages = max_messages

    async def stream_chunks(self) -> AsyncIterator[TranscriptChunkEvent]:
        count = 0
        async with websockets.connect(self.ws_url) as websocket:
            async for raw_message in websocket:
                if isinstance(raw_message, bytes):
                    raw_message = raw_message.decode("utf-8")
                event = parse_stt_payload(raw_message)
                yield event
                count += 1
                if self.max_messages is not None and count >= self.max_messages:
                    break

    async def pipe_to_processor(
        self,
        processor: EventDrivenCopilotProcessor,
        state: ConversationState,
        simulate_api_failure: bool = False,
    ) -> list[ProcessedTurn]:
        """Stream live WebSocket frames into the async event queue and process incrementally."""
        processed: list[ProcessedTurn] = []
        async for event in self.stream_chunks():
            await processor.enqueue_event(event)
            batch = await processor.drain_queue(
                state=state,
                simulate_api_failure=simulate_api_failure,
            )
            processed.extend(batch)
        return processed
