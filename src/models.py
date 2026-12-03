"""Pydantic domain models for Ziro AI Real-Time Agent Call Copilot."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

SpeakerType = Literal["Customer", "Agent"]
UrgencyLevel = Literal["Low", "Medium", "High", "Critical"]
CallLifecycleStatus = Literal[
    "Waiting for input",
    "Processing",
    "Completed",
    "Failed",
    "Requires human review",
]
SeverityColor = Literal["Green", "Yellow", "Red"]
SeverityLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
AlertResolutionStatus = Literal["Active", "Resolved", "Requires supervisor review"]


class SimulatedCustomerProfile(BaseModel):
    """Clearly labeled simulated CRM caller profile for demonstration."""

    customer_name: str = "Maya Lin (Simulated)"
    account_id: str = "ZRO-88412"
    tier: str = "Pro Monthly ($29/mo)"
    order_id: str = "ORD-40921"
    is_simulated: bool = True


class TranscriptChunkEvent(BaseModel):
    """Event emitted by UI input, scenario simulator, or future WebSocket STT."""

    chunk_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    speaker: SpeakerType
    text: str = Field(min_length=1)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%H:%M:%S")
    )
    epoch_seconds: float = Field(
        default_factory=lambda: datetime.now(timezone.utc).timestamp()
    )
    is_final: bool = True
    source: Literal["manual", "simulation", "websocket_stt"] = "manual"


class SOPMatch(BaseModel):
    """Retrieved SOP document chunk from ChromaDB with relevance score and provenance."""

    chunk_id: str = ""
    sop_id: str
    title: str
    category: str
    chunk_type: str = "policy"
    retrieved_policy_text: str = ""
    mandatory_disclosure: str
    steps: list[str]
    restrictions: list[str] = Field(default_factory=list)
    escalation_conditions: list[str] = Field(default_factory=list)
    requires_verification: bool = False
    max_agent_refund_usd: float = 0.0
    version: str = "2.0-demo"
    source: str = "Ziro Demonstration SOP Repository"
    is_demonstration_policy: bool = True
    similarity_score: float = Field(ge=0.0, le=1.0)


class ComplianceAlert(BaseModel):
    """Compliance warning or violation detected on a specific turn."""

    alert_id: str = Field(default_factory=lambda: uuid4().hex[:8])
    rule_id: str
    dedupe_key: str = ""
    severity: SeverityLevel
    severity_color: SeverityColor = "Red"
    title: str
    reason: str
    turn_number: int
    speaker: SpeakerType
    exact_statement: str
    related_sop_id: str = "SOP-010"
    recommended_correction: str
    compliant_alternative: str
    resolution_status: AlertResolutionStatus = "Active"


class TurnMetrics(BaseModel):
    """Actual wall-clock timings measured per processed transcript turn."""

    turn_number: int
    chunk_id: str
    speaker: SpeakerType
    ai_processing_ms: float = 0.0
    sop_retrieval_ms: float = 0.0
    compliance_check_ms: float = 0.0
    total_response_ms: float = 0.0
    sop_cache_hit: bool = False
    reprocessed_prior_turns: int = 0
    within_target_latency: bool = True
    model_used: str = "none"
    api_success: bool = True


class CopilotRecommendation(BaseModel):
    """Structured guidance continuously displayed on the Copilot Feed."""

    intent: str = ""
    emotion: str = ""
    urgency: UrgencyLevel = "Low"
    issue: str = ""
    recommended_action: str = ""
    suggested_response: str = ""
    mandatory_disclosure: str = ""
    disclosure_status: Literal["Delivered", "Pending", "Overdue", "Not Required"] = "Pending"
    relevant_sops: list[SOPMatch] = Field(default_factory=list)
    risk_level: UrgencyLevel = "Low"
    escalation_required: bool = False
    escalation_reason: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    risk_alerts: list[str] = Field(default_factory=list)
    safe_failure_triggered: bool = False
    human_intervention_required: bool = False
    safe_failure_reason: str = ""
    generation_mode: Literal[
        "gemini_live",
        "safe_failure_refusal",
        "rule_assisted_agent_turn",
    ] = "gemini_live"


class ProcessedTurn(BaseModel):
    """Stored record of an individual processed turn (never reprocessed)."""

    turn_number: int
    event: TranscriptChunkEvent
    metrics: TurnMetrics
    alerts_triggered: list[ComplianceAlert] = Field(default_factory=list)
    recommendation_snapshot: CopilotRecommendation | None = None


class ConversationState(BaseModel):
    """Incremental conversation context maintained across turns."""

    session_id: str = Field(default_factory=lambda: uuid4().hex[:10])
    lifecycle_status: CallLifecycleStatus = "Waiting for input"
    call_active: bool = False
    call_started_at: str | None = None
    call_started_epoch: float | None = None
    call_ended_at: str | None = None
    call_ended_epoch: float | None = None
    is_simulated_scenario: bool = False
    scenario_name: str = ""
    customer_profile: SimulatedCustomerProfile = Field(default_factory=SimulatedCustomerProfile)

    turns: list[ProcessedTurn] = Field(default_factory=list)
    processed_chunk_ids: set[str] = Field(default_factory=set)
    seen_warning_keys: set[str] = Field(default_factory=set)

    recording_disclosure_given: bool = False
    identity_verified: bool = False
    verification_factors_collected: list[str] = Field(default_factory=list)
    refund_timeline_disclosed: bool = False
    cancellation_disclosure_given: bool = False
    pci_warning_triggered: bool = False
    promised_refund_usd: float | None = None

    active_sops: list[SOPMatch] = Field(default_factory=list)
    last_customer_intent: str = ""
    last_emotional_state: str = ""
    last_urgency: UrgencyLevel = "Low"
    last_issue: str = ""

    compliance_alerts: list[ComplianceAlert] = Field(default_factory=list)
    latest_recommendation: CopilotRecommendation | None = None
    escalation_recommended: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    safe_failure_count: int = 0
    processing_success_count: int = 0
    processing_failure_count: int = 0


class PostCallReport(BaseModel):
    """Persistent post-call & QA supervisor audit report derived from real call state."""

    session_id: str
    started_at: str
    ended_at: str
    call_date: str
    duration_seconds: float
    is_simulated: bool = False
    scenario_name: str = ""
    customer_name: str = ""
    original_problem: str
    customer_sentiment: str
    final_urgency: UrgencyLevel
    issue_category: str
    actions_taken: list[str]
    sops_used: list[str]
    compliance_violations: list[ComplianceAlert]
    missed_verification_steps: list[str]
    resolution_status: str
    pending_actions: list[str]
    escalation_status: bool
    escalation_reasons: list[str]
    disposition_code: str
    post_call_summary: str
    overall_quality_score: int = Field(ge=0, le=100)
    dimension_scores: dict[str, int]
    agent_feedback_notes: list[str]
    total_turns: int
    customer_turns: int
    agent_turns: int
    average_ai_ms: float
    average_sop_ms: float
    average_total_ms: float
    p95_total_ms: float
    processing_success_count: int
    processing_failure_count: int
    turn_history: list[dict] = Field(default_factory=list)
