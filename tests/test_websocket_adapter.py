"""Tests for the WebSocket STT adapter and local WebSocket round-trip."""

import asyncio
import json

import websockets

from src.engine.processor import EventDrivenCopilotProcessor
from src.llm.gemini_copilot import GeminiCopilot
from src.models import ConversationState
from src.rag.sop_store import SOPStore
from src.streaming.websocket_adapter import WebSocketSTTAdapter, parse_stt_payload


def test_parse_stt_payload_normalizes_speaker_and_source() -> None:
    ev = parse_stt_payload(
        json.dumps(
            {
                "chunk_id": "ws-101",
                "speaker": "agent",
                "text": "Thank you for calling Ziro Digital Support.",
                "is_final": True,
                "timestamp": "12:00:01",
            }
        )
    )
    assert ev.chunk_id == "ws-101"
    assert ev.speaker == "Agent"
    assert ev.source == "websocket_stt"


def test_websocket_stt_adapter_streams_into_processor() -> None:
    async def run_roundtrip() -> ConversationState:
        frames = [
            json.dumps(
                {
                    "chunk_id": "ws-1",
                    "speaker": "Agent",
                    "text": "Thank you for calling Ziro Digital Support. Please note this call may be recorded for quality assurance.",
                    "is_final": True,
                }
            ),
            json.dumps(
                {
                    "chunk_id": "ws-2",
                    "speaker": "Customer",
                    "text": "My package delivery is 5 days late and delayed!",
                    "is_final": True,
                }
            ),
        ]

        async def handler(websocket):
            for frame in frames:
                await websocket.send(frame)

        processor = EventDrivenCopilotProcessor(
            sop_store=SOPStore(in_memory=True),
            gemini_copilot=GeminiCopilot(api_key=""),
        )
        state = ConversationState()

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            adapter = WebSocketSTTAdapter(f"ws://127.0.0.1:{port}", max_messages=2)
            processed = await adapter.pipe_to_processor(
                processor=processor,
                state=state,
                simulate_api_failure=True,
            )
            assert len(processed) == 2

        return state

    state = asyncio.run(run_roundtrip())
    assert len(state.turns) == 2
    assert state.recording_disclosure_given is True
    assert any(s.sop_id == "SOP-005" for s in state.active_sops)
