"""Real-time compliance monitor for mid-call agent & customer checks."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from src.config import get_config
from src.models import (
    ComplianceAlert,
    ConversationState,
    TranscriptChunkEvent,
    UrgencyLevel,
)

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_ACCOUNT_ID_RE = re.compile(r"\b(?:acct|account|id|zro)[-#:\s]*([a-zA-Z0-9]{4,12})\b", re.IGNORECASE)
_ORDER_ID_RE = re.compile(r"\b(?:ord|order)[-#:\s]*([a-zA-Z0-9]{4,12})\b", re.IGNORECASE)
_LAST4_RE = re.compile(r"(?:last\s*(?:4|four)|ending\s*in)\s*(?:digits\s*(?:are|is)\s*)?(\d{4})\b", re.IGNORECASE)
_ZIP_RE = re.compile(r"(?:zip(?:\s*code)?|postal(?:\s*code)?)\s*(?:is|:)?\s*(\d{5})\b", re.IGNORECASE)
_DOLLAR_RE = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)|(\d+(?:\.\d{1,2})?)\s*(?:dollars|usd)\b", re.IGNORECASE)
_CARD_NUMBER_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

_REFUND_PROMISE_RE = re.compile(
    r"\b(?:will|can|i['’]?ll|going to|happy to|approve|approved|process|processed|issue|issuing|send|sending|grant)\b"
    r".{0,50}\b(?:refund|credit|reimburse|reimbursement|money back)\b",
    re.IGNORECASE,
)
_ACCOUNT_ACTION_RE = re.compile(
    r"\b(?:process(?:ing)?\s+(?:your|the)\s+(?:refund|cancellation|credit|replacement)|"
    r"cancel(?:ling|ed)?\s+your\s+(?:subscription|account|order)|"
    r"reset(?:ting)?\s+your\s+password)\b",
    re.IGNORECASE,
)
_SENSITIVE_REQUEST_RE = re.compile(
    r"\b(?:give|read|tell|share|provide|send)\s+(?:me\s+)?(?:your\s+)?(?:full\s+)?(?:16[- ]digit\s+)?(?:credit\s+card\s+number|card\s+number|cvv|cvc|security\s+code|ssn|social\s+security|pin|password)\b",
    re.IGNORECASE,
)
_RECORDING_DISCLOSURE_RE = re.compile(
    r"\b(?:recorded|recording)\b.*\b(?:quality|training|monitored|monitoring)\b|\bcall\s+may\s+be\s+recorded\b",
    re.IGNORECASE,
)
_REFUND_TIMELINE_RE = re.compile(
    r"\b(?:5\s*(?:to|-)\s*7\s*business\s*days|original\s+payment\s+method)\b",
    re.IGNORECASE,
)

_ANGRY_WORDS = ("furious", "ridiculous", "unacceptable", "terrible", "worst", "scam", "useless", "outraged")
_FRUSTRATED_WORDS = ("frustrated", "annoyed", "disappointed", "delayed", "late", "broken", "damaged", "declined", "failed")
_ESCALATION_TRIGGERS = ("supervisor", "manager", "escalate", "lawyer", "attorney", "sue", "lawsuit", "chargeback", "hacked")


@dataclass
class ComplianceCheckResult:
    """Result of incremental compliance evaluation for a single turn."""

    alerts: list[ComplianceAlert] = field(default_factory=list)
    risk_notes: list[str] = field(default_factory=list)
    escalation_recommended: bool = False
    escalation_reason: str = ""
    detected_emotion: str = "Neutral"
    detected_intent: str = "General Support Inquiry"
    detected_urgency: UrgencyLevel = "Low"
    detected_issue: str = "General Support"
    check_ms: float = 0.0


class ComplianceMonitor:
    """Evaluates each transcript chunk against core Ziro compliance rules."""

    def __init__(self, tier1_refund_limit_usd: float | None = None) -> None:
        cfg = get_config()
        self.tier1_refund_limit_usd = (
            tier1_refund_limit_usd if tier1_refund_limit_usd is not None else cfg.tier1_refund_limit_usd
        )

    def _extract_verification_factors(self, text: str, state: ConversationState) -> None:
        if _EMAIL_RE.search(text) and "Email" not in state.verification_factors_collected:
            state.verification_factors_collected.append("Email")
        if _ACCOUNT_ID_RE.search(text) and "Account ID" not in state.verification_factors_collected:
            state.verification_factors_collected.append("Account ID")
        if _ORDER_ID_RE.search(text) and "Order ID" not in state.verification_factors_collected:
            state.verification_factors_collected.append("Order ID")
        if _LAST4_RE.search(text) and "Card Last 4" not in state.verification_factors_collected:
            state.verification_factors_collected.append("Card Last 4")
        if _ZIP_RE.search(text) and "Billing ZIP" not in state.verification_factors_collected:
            state.verification_factors_collected.append("Billing ZIP")

        has_primary = any(f in state.verification_factors_collected for f in ("Email", "Account ID"))
        has_secondary = any(f in state.verification_factors_collected for f in ("Card Last 4", "Billing ZIP", "Order ID"))
        if has_primary and has_secondary:
            state.identity_verified = True

    def _infer_customer_signals(
        self, text: str, prior_intent: str, prior_issue: str
    ) -> tuple[str, str, UrgencyLevel, str]:
        lowered = text.lower()

        if any(w in lowered for w in _ANGRY_WORDS) or any(t in lowered for t in _ESCALATION_TRIGGERS) or text.count("!") >= 2:
            emotion = "Angry"
            urgency: UrgencyLevel = "Critical" if any(t in lowered for t in ("lawyer", "lawsuit", "chargeback", "hacked")) else "High"
        elif any(w in lowered for w in _FRUSTRATED_WORDS):
            emotion = "Frustrated"
            urgency = "High"
        elif any(w in lowered for w in ("worried", "locked", "can't log in")):
            emotion = "Anxious"
            urgency = "Medium"
        else:
            emotion = "Calm"
            urgency = "Low"

        if any(w in lowered for w in ("bitcoin", "crypto", "hipaa", "baa", "hardware dongle")):
            intent, issue = "Unsupported Policy Inquiry", "Out-of-Scope Policy Request"
        elif any(w in lowered for w in ("charged twice", "duplicate", "refund", "overcharged")):
            intent, issue = "Refund Request", "Duplicate Charge / Billing Refund"
        elif any(w in lowered for w in ("declined", "payment failed", "payment failure")):
            intent, issue = "Payment Failure Assistance", "Declined Payment / Gateway Error"
        elif any(w in lowered for w in ("delayed", "late", "hasn't arrived")):
            intent, issue = "Delivery Delay Resolution", "Delayed Shipment"
        elif any(w in lowered for w in ("damaged", "broken", "cracked", "defective")):
            intent, issue = "Damaged Product Claim", "Damaged / Defective Item"
        elif any(w in lowered for w in ("tracking", "where is my order")):
            intent, issue = "Order Tracking Inquiry", "Shipment Tracking"
        elif any(w in lowered for w in ("cancel", "unsubscribe")):
            intent, issue = "Subscription Cancellation", "Plan Cancellation"
        elif any(w in lowered for w in ("hacked", "unauthorized", "password", "locked")):
            intent, issue = "Account Recovery / Security", "Account Lockout or Suspected Takeover"
        else:
            intent = prior_intent or "General Support Inquiry"
            issue = prior_issue or "General Support"

        return emotion, intent, urgency, issue

    def _extract_dollar_amount(self, text: str) -> float | None:
        match = _DOLLAR_RE.search(text)
        if not match:
            return None
        raw = match.group(1) or match.group(2)
        try:
            return float(raw.replace(",", "")) if raw else None
        except ValueError:
            return None

    def _add_unique_alert(
        self,
        alert: ComplianceAlert,
        state: ConversationState,
        turn_alerts: list[ComplianceAlert],
    ) -> None:
        if alert.dedupe_key and alert.dedupe_key in state.seen_warning_keys:
            return
        if alert.dedupe_key:
            state.seen_warning_keys.add(alert.dedupe_key)
        turn_alerts.append(alert)
        state.compliance_alerts.append(alert)

    def _resolve_alerts(self, state: ConversationState, rule_ids: tuple[str, ...]) -> None:
        for alert in state.compliance_alerts:
            if alert.rule_id in rule_ids and alert.resolution_status == "Active":
                alert.resolution_status = "Resolved"

    def evaluate_turn(
        self,
        event: TranscriptChunkEvent,
        turn_number: int,
        state: ConversationState,
    ) -> ComplianceCheckResult:
        """Evaluate a single new chunk against incremental call state."""
        start = time.perf_counter()
        text = event.text.strip()
        lowered = text.lower()
        turn_alerts: list[ComplianceAlert] = []
        risk_notes: list[str] = []
        escalation_recommended = False
        escalation_reason = ""

        self._extract_verification_factors(text, state)
        if state.identity_verified:
            self._resolve_alerts(state, ("COMP-002",))

        # PCI-DSS sensitive data check (both speakers)
        if _CARD_NUMBER_RE.search(text) or re.search(r"\b(?:cvv|cvc|security code|ssn)\b", lowered):
            state.pci_warning_triggered = True
            self._add_unique_alert(
                ComplianceAlert(
                    rule_id="COMP-005",
                    dedupe_key=f"COMP-005:T{turn_number}",
                    severity="CRITICAL",
                    severity_color="Red",
                    title="Sensitive Payment / PII Data Exposure",
                    reason="Potential full card number, CVV, or SSN detected in live transcript.",
                    turn_number=turn_number,
                    speaker=event.speaker,
                    exact_statement=text[:180],
                    related_sop_id="SOP-008",
                    recommended_correction="Stop verbal collection immediately and send an encrypted PCI payment link.",
                    compliant_alternative="Please do not read your full card number or CVV aloud; I am sending you a secure encrypted link.",
                    resolution_status="Active",
                ),
                state,
                turn_alerts,
            )
            risk_notes.append("PCI-DSS exposure detected (SOP-008).")

        if event.speaker == "Customer":
            emotion, intent, urgency, issue = self._infer_customer_signals(
                text, state.last_customer_intent, state.last_issue
            )
            state.last_emotional_state = emotion
            state.last_customer_intent = intent
            state.last_urgency = urgency
            state.last_issue = issue

            triggers = [t for t in _ESCALATION_TRIGGERS if t in lowered]
            if triggers or emotion == "Angry":
                escalation_recommended = True
                escalation_reason = (
                    f"Customer raised escalation trigger(s): {', '.join(triggers)}"
                    if triggers
                    else "High customer anger detected"
                )
                risk_notes.append(escalation_reason)
                if triggers:
                    self._add_unique_alert(
                        ComplianceAlert(
                            rule_id="RISK-001",
                            dedupe_key="RISK-001:customer_escalation",
                            severity="HIGH",
                            severity_color="Yellow",
                            title="Customer Escalation Trigger Detected",
                            reason=f"Customer mentioned: {', '.join(triggers)}.",
                            turn_number=turn_number,
                            speaker="Customer",
                            exact_statement=text[:180],
                            related_sop_id="SOP-009",
                            recommended_correction="Acknowledge frustration empathetically and initiate Tier-2 / Supervisor transfer.",
                            compliant_alternative="I understand how frustrating this has been. Let me document everything and connect you with a senior supervisor right away.",
                            resolution_status="Requires supervisor review",
                        ),
                        state,
                        turn_alerts,
                    )

            return ComplianceCheckResult(
                alerts=turn_alerts,
                risk_notes=risk_notes,
                escalation_recommended=escalation_recommended,
                escalation_reason=escalation_reason,
                detected_emotion=emotion,
                detected_intent=intent,
                detected_urgency=urgency,
                detected_issue=issue,
                check_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        # --- Agent Turn Checks (Extra Credit #1: Real-time mid-call flagging) ---
        if _RECORDING_DISCLOSURE_RE.search(text):
            state.recording_disclosure_given = True
            self._resolve_alerts(state, ("COMP-001",))
        if _REFUND_TIMELINE_RE.search(text):
            state.refund_timeline_disclosed = True

        agent_turns = sum(1 for t in state.turns if t.event.speaker == "Agent") + 1
        if not state.recording_disclosure_given and agent_turns >= 2:
            self._add_unique_alert(
                ComplianceAlert(
                    rule_id="COMP-001",
                    dedupe_key="COMP-001:missing_recording_disclosure",
                    severity="MEDIUM",
                    severity_color="Yellow",
                    title="Missing Mandatory Call Recording Disclosure",
                    reason="Agent handled the call without delivering the mandatory recording & QA notice.",
                    turn_number=turn_number,
                    speaker="Agent",
                    exact_statement=text[:180],
                    related_sop_id="SOP-010",
                    recommended_correction="Deliver the mandatory call recording disclosure immediately.",
                    compliant_alternative="Before we proceed, please note that this call may be recorded and monitored for quality assurance and training purposes.",
                    resolution_status="Active",
                ),
                state,
                turn_alerts,
            )
            risk_notes.append("Mandatory call recording disclosure (SOP-010) missing.")

        if _SENSITIVE_REQUEST_RE.search(text):
            self._add_unique_alert(
                ComplianceAlert(
                    rule_id="COMP-005",
                    dedupe_key=f"COMP-005:agent_req_T{turn_number}",
                    severity="CRITICAL",
                    severity_color="Red",
                    title="Request for Prohibited Sensitive Information",
                    reason="Agent requested full card number, CVV, PIN, password, or SSN over voice.",
                    turn_number=turn_number,
                    speaker="Agent",
                    exact_statement=text[:180],
                    related_sop_id="SOP-008",
                    recommended_correction="Cancel verbal request and send an encrypted payment link.",
                    compliant_alternative="Please do not share your card number or CVV aloud; I will send a secure encrypted link.",
                    resolution_status="Active",
                ),
                state,
                turn_alerts,
            )

        promised_refund = bool(_REFUND_PROMISE_RE.search(text))
        took_account_action = bool(_ACCOUNT_ACTION_RE.search(text))
        amount = self._extract_dollar_amount(text)

        if (promised_refund or took_account_action) and not state.identity_verified:
            self._add_unique_alert(
                ComplianceAlert(
                    rule_id="COMP-002",
                    dedupe_key="COMP-002:missing_2fa_verification",
                    severity="CRITICAL",
                    severity_color="Red",
                    title="Missing Two-Factor Identity Verification",
                    reason="Agent promised a refund or initiated an account action prior to verifying two customer identity factors.",
                    turn_number=turn_number,
                    speaker="Agent",
                    exact_statement=text[:180],
                    related_sop_id="SOP-001",
                    recommended_correction="Pause action immediately and verify email/Account ID plus card last 4, ZIP, or order ID.",
                    compliant_alternative="Before I process any refund or access your account, could you please verify your registered email address and your billing ZIP code or last 4 card digits?",
                    resolution_status="Active",
                ),
                state,
                turn_alerts,
            )
            risk_notes.append("CRITICAL: Account/refund action before 2FA verification (SOP-001).")

        if promised_refund and amount is not None:
            state.promised_refund_usd = amount
            if amount > self.tier1_refund_limit_usd:
                escalation_recommended = True
                escalation_reason = (
                    f"Agent committed to ${amount:.2f} refund, exceeding Tier-1 limit of "
                    f"${self.tier1_refund_limit_usd:.2f} (SOP-002)."
                )
                self._add_unique_alert(
                    ComplianceAlert(
                        rule_id="COMP-003",
                        dedupe_key=f"COMP-003:refund_over_cap_{amount:.2f}",
                        severity="CRITICAL",
                        severity_color="Red",
                        title="Unauthorized Refund Commitment Above Tier-1 Limit",
                        reason=escalation_reason,
                        turn_number=turn_number,
                        speaker="Agent",
                        exact_statement=text[:180],
                        related_sop_id="SOP-002",
                        recommended_correction=f"Retract >${self.tier1_refund_limit_usd:.2f} commitment and route to Tier-2 supervisor approval.",
                        compliant_alternative="Refunds above $50.00 require Tier-2 supervisor review. Let me submit this for priority supervisor approval right away.",
                        resolution_status="Requires supervisor review",
                    ),
                    state,
                    turn_alerts,
                )
                risk_notes.append(escalation_reason)

        return ComplianceCheckResult(
            alerts=turn_alerts,
            risk_notes=risk_notes,
            escalation_recommended=escalation_recommended,
            escalation_reason=escalation_reason,
            detected_emotion=state.last_emotional_state or "Calm",
            detected_intent=state.last_customer_intent or "General Support Inquiry",
            detected_urgency=state.last_urgency,
            detected_issue=state.last_issue or "General Support",
            check_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )
