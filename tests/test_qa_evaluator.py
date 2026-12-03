"""Tests for auto-generated post-call summary and disposition codes."""

from src.compliance.monitor import ComplianceMonitor
from src.engine.processor import EventDrivenCopilotProcessor
from src.engine.qa_evaluator import QAEvaluator
from src.llm.gemini_copilot import GeminiCopilot
from src.models import ConversationState, ProcessedTurn, TranscriptChunkEvent, TurnMetrics
from src.rag.sop_store import SOPStore
from src.scenarios import SCENARIOS


def _run_scenario(key: str) -> ConversationState:
    processor = EventDrivenCopilotProcessor(
        sop_store=SOPStore(in_memory=True),
        gemini_copilot=GeminiCopilot(api_key=""),
    )
    state = ConversationState(is_simulated_scenario=True, scenario_name=key)
    for ev in SCENARIOS[key].to_events():
        processor.process_event_sync(ev, state, simulate_api_failure=True)
    return state


def test_post_call_summary_and_disposition_for_normal_and_non_compliant_calls() -> None:
    s_norm = _run_scenario("normal")
    r_norm = QAEvaluator().build_post_call_report(s_norm)
    assert r_norm.total_turns == 5
    assert r_norm.missed_verification_steps == []
    assert r_norm.overall_quality_score >= 90
    assert "SOP-002" in r_norm.sops_used
    assert r_norm.disposition_code

    s_ang = _run_scenario("angry_delayed")
    r_ang = QAEvaluator().build_post_call_report(s_ang)
    assert r_ang.escalation_status is True
    assert r_ang.disposition_code == "ESC-SUPERVISOR"


def test_pending_compliance_disposition_on_missing_verification() -> None:
    state = ConversationState()
    monitor = ComplianceMonitor()

    ev1 = TranscriptChunkEvent(speaker="Customer", text="I need a $35 refund.")
    monitor.evaluate_turn(ev1, turn_number=1, state=state)
    state.turns.append(
        ProcessedTurn(
            turn_number=1,
            event=ev1,
            metrics=TurnMetrics(turn_number=1, chunk_id=ev1.chunk_id, speaker="Customer"),
        )
    )

    ev2 = TranscriptChunkEvent(speaker="Agent", text="Sure, I will process your $35 refund now.")
    res = monitor.evaluate_turn(ev2, turn_number=2, state=state)
    state.turns.append(
        ProcessedTurn(
            turn_number=2,
            event=ev2,
            metrics=TurnMetrics(turn_number=2, chunk_id=ev2.chunk_id, speaker="Agent"),
            alerts_triggered=res.alerts,
        )
    )

    report = QAEvaluator().build_post_call_report(state)
    assert any("Two-Factor" in step for step in report.missed_verification_steps)
    assert report.disposition_code == "PENDING-COMPLIANCE"
