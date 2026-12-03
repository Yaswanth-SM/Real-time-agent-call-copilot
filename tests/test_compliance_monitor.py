"""Tests for deterministic mid-call compliance rules and duplicate suppression."""

from src.compliance.monitor import ComplianceMonitor
from src.models import ConversationState, TranscriptChunkEvent


def test_missing_identity_verification_flags_comp002_and_resolves_after_2fa() -> None:
    monitor = ComplianceMonitor()
    state = ConversationState()

    c1 = TranscriptChunkEvent(speaker="Customer", text="Hi, I need a $35 refund for a duplicate charge.")
    monitor.evaluate_turn(c1, turn_number=1, state=state)
    assert state.identity_verified is False

    a1 = TranscriptChunkEvent(speaker="Agent", text="No problem, I will process your $35 refund right away.")
    res = monitor.evaluate_turn(a1, turn_number=2, state=state)
    assert any(a.rule_id == "COMP-002" and a.severity_color == "Red" for a in res.alerts)

    # Duplicate re-evaluation on another unverified turn must not double-count COMP-002
    a2 = TranscriptChunkEvent(speaker="Agent", text="Yes, I am processing your $35 refund now.")
    res2 = monitor.evaluate_turn(a2, turn_number=3, state=state)
    assert not any(a.rule_id == "COMP-002" for a in res2.alerts)
    assert sum(1 for a in state.compliance_alerts if a.rule_id == "COMP-002") == 1

    # Once customer supplies 2FA factors, COMP-002 auto-resolves
    c2 = TranscriptChunkEvent(speaker="Customer", text="My email is devon@ziro.digital and billing ZIP is 94107.")
    monitor.evaluate_turn(c2, turn_number=4, state=state)
    assert state.identity_verified is True
    assert all(a.resolution_status == "Resolved" for a in state.compliance_alerts if a.rule_id == "COMP-002")


def test_unauthorized_refund_promise_triggers_comp003_and_escalation() -> None:
    monitor = ComplianceMonitor(tier1_refund_limit_usd=50.0)
    state = ConversationState()

    c1 = TranscriptChunkEvent(
        speaker="Customer",
        text="My email is jordan@acme.io and billing ZIP is 94107. Please refund $250.",
    )
    monitor.evaluate_turn(c1, turn_number=1, state=state)
    assert state.identity_verified is True

    a1 = TranscriptChunkEvent(
        speaker="Agent",
        text="Thanks for verifying. I will approve your $250 refund today.",
    )
    res = monitor.evaluate_turn(a1, turn_number=2, state=state)
    assert any(a.rule_id == "COMP-003" and a.severity_color == "Red" for a in res.alerts)
    assert res.escalation_recommended is True
