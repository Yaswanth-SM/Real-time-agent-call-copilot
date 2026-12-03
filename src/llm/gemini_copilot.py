"""Async Gemini Copilot generator with structured JSON output, retries, and safe-failure."""

from __future__ import annotations

import asyncio
import json
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from src.config import get_config
from src.models import (
    ConversationState,
    CopilotRecommendation,
    SOPMatch,
    UrgencyLevel,
)


class _GeminiStructuredPayload(BaseModel):
    """Strict structured JSON schema validated on every Gemini response."""

    intent: str = Field(description="Concise customer intent, e.g. 'Refund Request'.")
    emotion: str = Field(description="Customer emotional state: Calm, Frustrated, Angry, or Anxious.")
    urgency: UrgencyLevel = Field(description="Urgency level: Low, Medium, High, or Critical.")
    issue: str = Field(description="Specific product or policy issue summary.")
    recommended_action: str = Field(description="Concise imperative next action for the agent.")
    suggested_response: str = Field(description="Exact policy-grounded response script for the agent.")
    mandatory_disclosure: str = Field(description="Mandatory compliance disclosure from retrieved SOPs.")
    escalation_required: bool = Field(description="True if supervisor/Tier-2 escalation is required.")
    escalation_reason: str = Field(default="", description="Reason for escalation when required.")
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence between 0.0 and 1.0.")
    risk_alerts: list[str] = Field(default_factory=list, description="Short risk or compliance notes.")


class GeminiCopilot:
    """Generates real-time SOP-grounded guidance using Gemini, or fails safely."""

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        cfg = get_config()
        self.api_key = api_key if api_key is not None else cfg.gemini_api_key
        self.model_name = model_name or cfg.gemini_model

    def _disclosure_status(self, state: ConversationState, primary_sop: SOPMatch | None) -> str:
        if not primary_sop:
            return "Not Required"
        if primary_sop.sop_id == "SOP-010":
            return "Delivered" if state.recording_disclosure_given else "Overdue"
        if primary_sop.sop_id == "SOP-002":
            return "Delivered" if state.refund_timeline_disclosed else "Pending"
        if primary_sop.sop_id == "SOP-001":
            return "Delivered" if state.identity_verified else "Pending"
        return "Delivered" if state.recording_disclosure_given else "Pending"

    def build_unknown_policy_refusal(
        self,
        reason: str,
        state: ConversationState,
    ) -> CopilotRecommendation:
        """Safe Failure B & D: Refuse unsupported policy generation when no verified SOP matches."""
        return CopilotRecommendation(
            intent=state.last_customer_intent or "Unsupported Policy Inquiry",
            emotion=state.last_emotional_state or "Neutral",
            urgency="High",
            issue=state.last_issue or "Out-of-Scope / Unverified Policy",
            recommended_action="No verified SOP found. Please consult a supervisor before making any commitment.",
            suggested_response=(
                "I want to make sure you receive accurate, verified guidance on this request. "
                "Because I do not have an approved policy covering this specific scenario, "
                "let me connect you with a supervisor who can assist directly."
            ),
            mandatory_disclosure="Do not speculate or invent policies outside verified SOP documents.",
            disclosure_status="Not Required",
            relevant_sops=[],
            risk_level="High",
            escalation_required=True,
            escalation_reason=reason,
            confidence=0.0,
            risk_alerts=[
                "No verified SOP found. Please consult a supervisor.",
                "Safe-Failure Refusal: AI intentionally refused to fabricate unsupported policy advice.",
            ],
            safe_failure_triggered=True,
            human_intervention_required=True,
            safe_failure_reason=reason,
            generation_mode="safe_failure_refusal",
        )

    def build_api_failure_safe_response(
        self,
        error_detail: str,
        sops: list[SOPMatch],
        state: ConversationState,
        risk_notes: list[str],
    ) -> CopilotRecommendation:
        """Safe Failure C: Fail explicitly on Gemini API failure and surface manual SOP lookup."""
        primary_sop = sops[0] if sops else None
        mandatory_disc = (
            primary_sop.mandatory_disclosure
            if primary_sop
            else "Deliver call recording notice (SOP-010) and complete 2-factor verification (SOP-001) before account actions."
        )
        alerts = [f"Gemini API Failure: {error_detail}", *risk_notes]

        return CopilotRecommendation(
            intent=state.last_customer_intent or "AI Analysis Unavailable",
            emotion=state.last_emotional_state or "Unknown",
            urgency=state.last_urgency or "Medium",
            issue=state.last_issue or (primary_sop.title if primary_sop else "Manual SOP Lookup Required"),
            recommended_action=(
                f"AI service unavailable. Follow retrieved {primary_sop.sop_id} ({primary_sop.title}) manually or escalate to a supervisor."
                if primary_sop
                else "AI service unavailable and no SOP matched. Consult a supervisor manually."
            ),
            suggested_response=(
                "[AI ANALYSIS FAILED — SAFE-FAILURE MODE] Live AI generation is unavailable. "
                "Review the retrieved SOP steps and mandatory disclosure on the right, or consult a supervisor."
            ),
            mandatory_disclosure=mandatory_disc,
            disclosure_status=self._disclosure_status(state, primary_sop),
            relevant_sops=sops,
            risk_level="High",
            escalation_required=True,
            escalation_reason=f"Gemini API failure ({error_detail})",
            confidence=0.0,
            risk_alerts=alerts,
            safe_failure_triggered=True,
            human_intervention_required=True,
            safe_failure_reason=error_detail,
            generation_mode="safe_failure_refusal",
        )

    def _build_prompt(
        self,
        latest_text: str,
        sops: list[SOPMatch],
        state: ConversationState,
        risk_notes: list[str],
        max_context_turns: int,
    ) -> str:
        recent_turns = state.turns[-max_context_turns:]
        history_lines = [
            f"Turn {t.turn_number} ({t.event.speaker}): {t.event.text}"
            for t in recent_turns
        ]
        history_block = "\n".join(history_lines) if recent_turns else "(Opening turn)"

        sop_blocks = []
        for sop in sops:
            steps_text = "\n  ".join(f"{idx + 1}. {step}" for idx, step in enumerate(sop.steps))
            restrict_text = "; ".join(sop.restrictions) if sop.restrictions else "None"
            sop_blocks.append(
                f"[{sop.sop_id}] {sop.title} (Category: {sop.category}, Similarity: {sop.similarity_score:.2f})\n"
                f"Policy Text: {sop.retrieved_policy_text}\n"
                f"Mandatory Disclosure: {sop.mandatory_disclosure}\n"
                f"Requires 2FA Verification: {sop.requires_verification} | Tier-1 Refund Cap: ${sop.max_agent_refund_usd:.2f}\n"
                f"Restrictions: {restrict_text}\n"
                f"Required Steps:\n  {steps_text}"
            )
        sop_context = "\n\n".join(sop_blocks)
        alerts_block = "\n".join(f"- {n}" for n in risk_notes) if risk_notes else "- None"

        return (
            "You are Ziro AI, a real-time customer support call copilot.\n"
            "STRICT GROUNDING RULES:\n"
            "1. Ground ALL advice strictly in the retrieved demonstration SOP documents below.\n"
            "2. If identity_verified is False and any SOP requires verification, recommended_action MUST require 2-factor verification (email/Account ID + card last 4/ZIP/order ID) BEFORE any refund or account processing.\n"
            "3. Never promise refunds above $50.00 USD without escalation_required=true.\n"
            "4. Never promise guaranteed delivery dates without verified carrier confirmation.\n"
            "5. Keep suggested_response natural, empathetic, and ready to read aloud.\n\n"
            f"CALL STATE:\n"
            f"- Recording disclosure given: {state.recording_disclosure_given}\n"
            f"- Identity verified (2FA): {state.identity_verified} (factors: {state.verification_factors_collected})\n"
            f"- Refund timeline disclosed: {state.refund_timeline_disclosed}\n"
            f"- Promised refund USD: {state.promised_refund_usd}\n\n"
            f"RECENT CONTEXT WINDOW:\n{history_block}\n\n"
            f"LATEST CUSTOMER UTTERANCE:\n{latest_text}\n\n"
            f"COMPLIANCE & RISK SIGNALS:\n{alerts_block}\n\n"
            f"RETRIEVED SOP DOCUMENTS:\n{sop_context}\n"
        )

    def _is_retryable_error(self, exc: Exception) -> bool:
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
            return True
        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            return code in (429, 500, 502, 503, 504)
        return False

    async def generate_recommendation(
        self,
        latest_text: str,
        sops: list[SOPMatch],
        state: ConversationState,
        risk_notes: list[str],
        escalation_from_rules: bool = False,
        escalation_reason_from_rules: str = "",
        simulate_api_failure: bool = False,
        timeout_seconds: float = 8.0,
        max_retries: int = 1,
    ) -> tuple[CopilotRecommendation, float, str, bool]:
        """Generate grounded CopilotRecommendation asynchronously.

        Returns (recommendation, ai_ms, model_used, api_success).
        """
        start = time.perf_counter()

        if simulate_api_failure:
            ai_ms = round((time.perf_counter() - start) * 1000.0, 2)
            rec = self.build_api_failure_safe_response(
                error_detail="Simulated Gemini API outage (503 Service Unavailable).",
                sops=sops,
                state=state,
                risk_notes=risk_notes,
            )
            return rec, ai_ms, "safe_failure_simulated", False

        if not self.api_key:
            ai_ms = round((time.perf_counter() - start) * 1000.0, 2)
            rec = self.build_api_failure_safe_response(
                error_detail="GEMINI_API_KEY is not configured.",
                sops=sops,
                state=state,
                risk_notes=risk_notes,
            )
            return rec, ai_ms, "safe_failure_no_key", False

        cfg = get_config()
        prompt = self._build_prompt(
            latest_text=latest_text,
            sops=sops,
            state=state,
            risk_notes=risk_notes,
            max_context_turns=cfg.max_context_turns,
        )

        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                client = genai.Client(api_key=self.api_key)
                config = types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=380,
                    response_mime_type="application/json",
                    response_schema=_GeminiStructuredPayload,
                )
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=timeout_seconds,
                )
                ai_ms = round((time.perf_counter() - start) * 1000.0, 2)

                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError("Empty response returned by Gemini API.")

                payload = _GeminiStructuredPayload.model_validate(json.loads(raw_text))
                primary_sop = sops[0] if sops else None

                merged_risks = list(dict.fromkeys([*risk_notes, *payload.risk_alerts]))
                merged_escalation = bool(escalation_from_rules or payload.escalation_required)
                merged_esc_reason = escalation_reason_from_rules or payload.escalation_reason

                # Safe Failure A: Enforce 2FA verification before any refund recommendation
                if (
                    primary_sop
                    and primary_sop.requires_verification
                    and not state.identity_verified
                    and "verif" not in payload.recommended_action.lower()
                ):
                    payload.recommended_action = (
                        f"Verify 2-factor customer identity (SOP-001) before proceeding: {payload.recommended_action}"
                    )

                risk_level: UrgencyLevel = (
                    "Critical"
                    if merged_escalation and payload.urgency == "Critical"
                    else ("High" if merged_escalation else payload.urgency)
                )

                rec = CopilotRecommendation(
                    intent=payload.intent,
                    emotion=payload.emotion,
                    urgency=payload.urgency,
                    issue=payload.issue,
                    recommended_action=payload.recommended_action,
                    suggested_response=payload.suggested_response,
                    mandatory_disclosure=(
                        payload.mandatory_disclosure
                        or (primary_sop.mandatory_disclosure if primary_sop else "")
                    ),
                    disclosure_status=self._disclosure_status(state, primary_sop),
                    relevant_sops=sops,
                    risk_level=risk_level,
                    escalation_required=merged_escalation,
                    escalation_reason=merged_esc_reason,
                    confidence=round(payload.confidence, 2),
                    risk_alerts=merged_risks,
                    safe_failure_triggered=False,
                    human_intervention_required=False,
                    safe_failure_reason="",
                    generation_mode="gemini_live",
                )
                return rec, ai_ms, self.model_name, True

            except Exception as exc:
                last_error = exc
                if attempt < max_retries and self._is_retryable_error(exc):
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                break

        ai_ms = round((time.perf_counter() - start) * 1000.0, 2)
        error_msg = f"{type(last_error).__name__}: {last_error}" if last_error else "Unknown Gemini error"
        if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
            error_msg = f"API Quota Exhausted (429): {last_error}"
        rec = self.build_api_failure_safe_response(
            error_detail=error_msg,
            sops=sops,
            state=state,
            risk_notes=risk_notes,
        )
        return rec, ai_ms, "safe_failure_api_error", False
