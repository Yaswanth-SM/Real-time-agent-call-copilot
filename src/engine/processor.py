"""Event-driven incremental transcript processor with async queue and lifecycle tracking."""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

from src.compliance.monitor import ComplianceCheckResult, ComplianceMonitor
from src.config import get_config
from src.llm.gemini_copilot import GeminiCopilot
from src.models import (
    ConversationState,
    CopilotRecommendation,
    ProcessedTurn,
    TranscriptChunkEvent,
    TurnMetrics,
)
from src.rag.sop_store import SOPRetrievalResult, SOPStore

_PURE_VERIFICATION_RE = re.compile(
    r"(?:@|last\s*(?:4|four)|ending\s*in\s*\d{4}|zip(?:\s*code)?\s*\d{5}|account\s*(?:id|number))",
    re.IGNORECASE,
)
_NEW_ISSUE_HINTS = (
    "refund",
    "cancel",
    "declined",
    "payment",
    "delayed",
    "late",
    "damaged",
    "broken",
    "tracking",
    "outage",
    "hacked",
    "lawyer",
    "supervisor",
    "bitcoin",
    "crypto",
    "hipaa",
    "hardware",
)


class EventDrivenCopilotProcessor:
    """Processes incoming TranscriptChunkEvents incrementally without full reprocessing."""

    def __init__(
        self,
        sop_store: SOPStore | None = None,
        compliance_monitor: ComplianceMonitor | None = None,
        gemini_copilot: GeminiCopilot | None = None,
        target_latency_ms: float | None = None,
    ) -> None:
        cfg = get_config()
        self.sop_store = sop_store or SOPStore()
        self.compliance_monitor = compliance_monitor or ComplianceMonitor()
        self.gemini_copilot = gemini_copilot or GeminiCopilot()
        self.target_latency_ms = (
            target_latency_ms if target_latency_ms is not None else cfg.target_latency_ms
        )
        self.event_queue: asyncio.Queue[TranscriptChunkEvent] = asyncio.Queue()
        self._listeners: list[Callable[[ProcessedTurn], Awaitable[None] | None]] = []

    def add_listener(self, callback: Callable[[ProcessedTurn], Awaitable[None] | None]) -> None:
        """Register an async or sync subscriber notified immediately after each chunk completes."""
        self._listeners.append(callback)

    async def enqueue_event(self, event: TranscriptChunkEvent) -> None:
        """Push a transcript chunk event onto the async processing queue."""
        await self.event_queue.put(event)

    async def drain_queue(
        self,
        state: ConversationState,
        simulate_api_failure: bool = False,
    ) -> list[ProcessedTurn]:
        """Asynchronously consume and process all queued transcript events in FIFO order."""
        results: list[ProcessedTurn] = []
        while not self.event_queue.empty():
            event = await self.event_queue.get()
            try:
                turn = await self.process_event(
                    event=event,
                    state=state,
                    simulate_api_failure=simulate_api_failure,
                )
                if turn is not None:
                    results.append(turn)
            finally:
                self.event_queue.task_done()
        return results

    def _is_pure_verification_reply(self, text: str, state: ConversationState) -> bool:
        if not state.active_sops:
            return False
        lowered = text.lower()
        has_verif_token = bool(_PURE_VERIFICATION_RE.search(text))
        introduces_new_issue = any(hint in lowered for hint in _NEW_ISSUE_HINTS)
        return has_verif_token and not introduces_new_issue

    def _update_agent_turn_recommendation(
        self,
        state: ConversationState,
        comp: ComplianceCheckResult,
    ) -> CopilotRecommendation:
        prior = state.latest_recommendation
        active_sops = list(state.active_sops)
        primary_sop = active_sops[0] if active_sops else None
        mandatory_disc = (
            primary_sop.mandatory_disclosure
            if primary_sop
            else (
                prior.mandatory_disclosure
                if prior and prior.mandatory_disclosure
                else "Thank you for calling Ziro Digital Support. Please note that this call may be recorded and monitored for quality assurance and training purposes."
            )
        )

        if primary_sop:
            disc_status = self.gemini_copilot._disclosure_status(state, primary_sop)
        elif state.recording_disclosure_given:
            disc_status = "Delivered"
        else:
            disc_status = "Pending"

        red_alerts = [a for a in comp.alerts if a.severity_color == "Red"]
        ambig_alerts = [a for a in comp.alerts if a.rule_id == "COMP-AMB"]

        if red_alerts:
            top = red_alerts[0]
            return CopilotRecommendation(
                intent=state.last_customer_intent or (prior.intent if prior else "Compliance Remediation"),
                emotion=state.last_emotional_state or (prior.emotion if prior else "Neutral"),
                urgency="High" if top.severity == "HIGH" else "Critical",
                issue=state.last_issue or (prior.issue if prior else top.title),
                recommended_action=f"CORRECTION ({top.rule_id}): {top.recommended_correction}",
                suggested_response=top.compliant_alternative,
                mandatory_disclosure=mandatory_disc,
                disclosure_status=disc_status,
                relevant_sops=active_sops,
                risk_level="Critical" if top.severity == "CRITICAL" else "High",
                escalation_required=bool(state.escalation_recommended or comp.escalation_recommended),
                escalation_reason=comp.escalation_reason or "; ".join(state.escalation_reasons),
                confidence=1.0,
                risk_alerts=list(dict.fromkeys([*(prior.risk_alerts if prior else []), *comp.risk_notes])),
                safe_failure_triggered=prior.safe_failure_triggered if prior else False,
                human_intervention_required=bool(
                    (prior.human_intervention_required if prior else False)
                    or top.rule_id in ("COMP-003", "COMP-007")
                ),
                safe_failure_reason=prior.safe_failure_reason if prior else "",
                generation_mode="rule_assisted_agent_turn",
            )

        if ambig_alerts:
            amb = ambig_alerts[0]
            return CopilotRecommendation(
                intent=state.last_customer_intent or (prior.intent if prior else "Ambiguous Commitment Check"),
                emotion=state.last_emotional_state or (prior.emotion if prior else "Neutral"),
                urgency="Medium",
                issue=state.last_issue or (prior.issue if prior else amb.title),
                recommended_action="SUPERVISOR REVIEW RECOMMENDED: Clarify commitment using approved policy language.",
                suggested_response=amb.compliant_alternative,
                mandatory_disclosure=mandatory_disc,
                disclosure_status=disc_status,
                relevant_sops=active_sops,
                risk_level="Medium",
                escalation_required=True,
                escalation_reason=amb.reason,
                confidence=0.65,
                risk_alerts=list(dict.fromkeys([*(prior.risk_alerts if prior else []), *comp.risk_notes])),
                safe_failure_triggered=False,
                human_intervention_required=True,
                safe_failure_reason=amb.reason,
                generation_mode="rule_assisted_agent_turn",
            )

        if prior:
            updated_action = prior.recommended_action
            if state.identity_verified and "verif" in updated_action.lower() and primary_sop:
                updated_action = f"Identity verified. Continue executing {primary_sop.sop_id} ({primary_sop.title}) steps."
            return prior.model_copy(
                update={
                    "recommended_action": updated_action,
                    "disclosure_status": disc_status,
                    "risk_alerts": list(dict.fromkeys([*prior.risk_alerts, *comp.risk_notes])),
                    "escalation_required": bool(state.escalation_recommended or prior.escalation_required),
                }
            )

        return CopilotRecommendation(
            intent="Call Opening",
            emotion="Neutral",
            urgency="Low",
            issue="Awaiting Customer Inquiry",
            recommended_action="Listen to the customer's issue and verify identity (SOP-001) before account actions.",
            suggested_response="Thank you for calling Ziro Digital Support. Please note that this call may be recorded and monitored for quality assurance and training purposes. How can I assist you today?",
            mandatory_disclosure=mandatory_disc,
            disclosure_status=disc_status,
            relevant_sops=active_sops,
            risk_level="Low",
            escalation_required=state.escalation_recommended,
            escalation_reason="; ".join(state.escalation_reasons),
            confidence=1.0,
            risk_alerts=comp.risk_notes,
            generation_mode="rule_assisted_agent_turn",
        )

    async def process_event(
        self,
        event: TranscriptChunkEvent,
        state: ConversationState,
        simulate_api_failure: bool = False,
    ) -> ProcessedTurn | None:
        """Process a single new chunk asynchronously, never reprocessing prior turns."""
        if not event.is_final:
            return None
        if not event.text.strip():
            raise ValueError("Transcript chunk text cannot be empty.")
        if event.chunk_id in state.processed_chunk_ids:
            return None

        if not state.call_active:
            state.call_active = True
        if state.call_started_at is None:
            now = datetime.now(timezone.utc)
            state.call_started_at = now.strftime("%Y-%m-%d %H:%M:%S UTC")
            state.call_started_epoch = time.time()

        state.lifecycle_status = "Processing"
        turn_start = time.perf_counter()
        turn_number = len(state.turns) + 1

        # 1. Incremental deterministic compliance check on the new chunk only
        comp_result = self.compliance_monitor.evaluate_turn(
            event=event,
            turn_number=turn_number,
            state=state,
        )
        if comp_result.escalation_recommended:
            state.escalation_recommended = True
            if comp_result.escalation_reason and comp_result.escalation_reason not in state.escalation_reasons:
                state.escalation_reasons.append(comp_result.escalation_reason)

        sop_retrieval_ms = 0.0
        ai_processing_ms = 0.0
        sop_cache_hit = False
        model_used = "rule_engine"
        api_success = True

        # 2. Incremental routing: Agent turns reuse SOP context; Customer turns run RAG + Gemini
        if event.speaker == "Agent":
            sop_cache_hit = bool(state.active_sops)
            recommendation = self._update_agent_turn_recommendation(
                state=state,
                comp=comp_result,
            )
            state.processing_success_count += 1
            if recommendation.human_intervention_required or any(
                a.resolution_status == "Requires supervisor review" for a in comp_result.alerts
            ):
                state.lifecycle_status = "Requires human review"
            else:
                state.lifecycle_status = "Completed"
        else:
            if self._is_pure_verification_reply(event.text, state):
                sop_cache_hit = True
                retrieval = SOPRetrievalResult(
                    matches=state.active_sops,
                    best_score=max((s.similarity_score for s in state.active_sops), default=1.0),
                    is_known_policy=True,
                    unknown_policy_reason="",
                    retrieval_ms=0.0,
                )
            else:
                retrieval = self.sop_store.retrieve(event.text, top_k=3)
                sop_retrieval_ms = retrieval.retrieval_ms

            if not retrieval.is_known_policy:
                state.active_sops = []
                state.escalation_recommended = True
                if retrieval.unknown_policy_reason not in state.escalation_reasons:
                    state.escalation_reasons.append(retrieval.unknown_policy_reason)
                recommendation = self.gemini_copilot.build_unknown_policy_refusal(
                    reason=retrieval.unknown_policy_reason,
                    state=state,
                )
                state.safe_failure_count += 1
                state.processing_success_count += 1
                model_used = "safe_failure_unknown_policy"
                state.lifecycle_status = "Requires human review"
            else:
                state.active_sops = retrieval.matches
                recommendation, ai_processing_ms, model_used, api_success = (
                    await self.gemini_copilot.generate_recommendation(
                        latest_text=event.text,
                        sops=retrieval.matches,
                        state=state,
                        risk_notes=comp_result.risk_notes,
                        escalation_from_rules=comp_result.escalation_recommended,
                        escalation_reason_from_rules=comp_result.escalation_reason,
                        simulate_api_failure=simulate_api_failure,
                    )
                )
                if api_success:
                    state.processing_success_count += 1
                    state.last_customer_intent = recommendation.intent
                    state.last_emotional_state = recommendation.emotion
                    state.last_urgency = recommendation.urgency
                    state.last_issue = recommendation.issue
                    state.lifecycle_status = (
                        "Requires human review"
                        if recommendation.escalation_required
                        else "Completed"
                    )
                else:
                    state.processing_failure_count += 1
                    state.safe_failure_count += 1
                    state.lifecycle_status = "Failed"

                if recommendation.escalation_required:
                    state.escalation_recommended = True
                    if (
                        recommendation.escalation_reason
                        and recommendation.escalation_reason not in state.escalation_reasons
                    ):
                        state.escalation_reasons.append(recommendation.escalation_reason)

        total_ms = round((time.perf_counter() - turn_start) * 1000.0, 2)
        metrics = TurnMetrics(
            turn_number=turn_number,
            chunk_id=event.chunk_id,
            speaker=event.speaker,
            ai_processing_ms=ai_processing_ms,
            sop_retrieval_ms=sop_retrieval_ms,
            compliance_check_ms=comp_result.check_ms,
            total_response_ms=total_ms,
            sop_cache_hit=sop_cache_hit,
            reprocessed_prior_turns=0,
            within_target_latency=total_ms <= self.target_latency_ms,
            model_used=model_used,
            api_success=api_success,
        )

        processed = ProcessedTurn(
            turn_number=turn_number,
            event=event,
            metrics=metrics,
            alerts_triggered=comp_result.alerts,
            recommendation_snapshot=recommendation,
        )

        state.processed_chunk_ids.add(event.chunk_id)
        state.turns.append(processed)
        state.latest_recommendation = recommendation

        for listener in self._listeners:
            maybe_coro = listener(processed)
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

        return processed

    def process_event_sync(
        self,
        event: TranscriptChunkEvent,
        state: ConversationState,
        simulate_api_failure: bool = False,
    ) -> ProcessedTurn | None:
        """Synchronous wrapper safe inside or outside an active asyncio loop."""
        coro = self.process_event(
            event=event,
            state=state,
            simulate_api_failure=simulate_api_failure,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
