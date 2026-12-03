"""Tests for event processor, intent schema validation, safe failure, and latency."""

import asyncio

from src.engine.processor import EventDrivenCopilotProcessor
from src.llm.gemini_copilot import GeminiCopilot, _GeminiStructuredPayload
from src.models import ConversationState, TranscriptChunkEvent
from src.rag.sop_store import SOPStore
from src.scenarios import SCENARIOS


def _make_processor(api_key: str = "") -> EventDrivenCopilotProcessor:
    return EventDrivenCopilotProcessor(
        sop_store=SOPStore(in_memory=True),
        gemini_copilot=GeminiCopilot(api_key=api_key),
        target_latency_ms=1500.0,
    )


def test_structured_intent_payload_validation() -> None:
    payload = _GeminiStructuredPayload(
        intent="Refund Request",
        emotion="Frustrated",
        urgency="High",
        issue="Delayed Delivery",
        recommended_action="Verify customer identity first",
        suggested_response="I understand your frustration. Let me verify your details first.",
        mandatory_disclosure="Approved refunds are returned within 5 to 7 business days.",
        escalation_required=False,
        confidence=0.91,
    )
    assert payload.intent == "Refund Request"
    assert payload.confidence == 0.91


def test_incremental_processing_deduplicates_and_tracks_metrics() -> None:
    processor = _make_processor()
    state = ConversationState()

    ev1 = TranscriptChunkEvent(chunk_id="c1", speaker="Customer", text="I was charged twice for my subscription.")
    ev2 = TranscriptChunkEvent(
        chunk_id="c2",
        speaker="Agent",
        text="Thank you for calling Ziro Digital Support. Please note that this call may be recorded and monitored for quality assurance.",
    )

    t1 = processor.process_event_sync(ev1, state, simulate_api_failure=True)
    t2 = processor.process_event_sync(ev2, state, simulate_api_failure=True)
    dup = processor.process_event_sync(ev1, state, simulate_api_failure=True)

    assert t1 is not None and t2 is not None and dup is None
    assert len(state.turns) == 2
    assert t1.metrics.reprocessed_prior_turns == 0
    assert t1.metrics.sop_retrieval_ms > 0.0
    assert t1.metrics.total_response_ms > 0.0
    assert t2.metrics.sop_cache_hit is True
    assert state.recording_disclosure_given is True


def test_unknown_policy_triggers_safe_failure() -> None:
    processor = _make_processor(api_key="dummy-not-called")
    state = ConversationState()

    ev = TranscriptChunkEvent(
        speaker="Customer",
        text="Can you refund me in Bitcoin for an expired hardware dongle under HIPAA BAA?",
    )
    processor.process_event_sync(ev, state)

    rec = state.latest_recommendation
    assert rec is not None
    assert rec.safe_failure_triggered is True
    assert rec.human_intervention_required is True
    assert "No verified SOP found" in rec.recommended_action
    assert state.lifecycle_status == "Requires human review"


def test_gemini_api_failure_sets_failed_status_and_preserves_sops() -> None:
    processor = _make_processor(api_key="fake-key")
    state = ConversationState()

    ev = TranscriptChunkEvent(speaker="Customer", text="I was charged twice and want a refund.")
    turn = processor.process_event_sync(ev, state, simulate_api_failure=True)

    assert turn is not None
    assert turn.metrics.api_success is False
    assert state.processing_failure_count == 1
    assert state.lifecycle_status == "Failed"
    rec = state.latest_recommendation
    assert rec is not None
    assert rec.safe_failure_triggered is True
    assert rec.relevant_sops[0].sop_id == "SOP-002"


def test_async_queue_drains_missing_verification_scenario() -> None:
    async def run() -> ConversationState:
        processor = _make_processor()
        state = ConversationState()
        for ev in SCENARIOS["missing_verification"].to_events():
            await processor.enqueue_event(ev)
        processed = await processor.drain_queue(state, simulate_api_failure=True)
        assert len(processed) == 3
        return state

    final_state = asyncio.run(run())
    assert any(a.rule_id == "COMP-002" for a in final_state.compliance_alerts)
