"""Post-Call Report & Quality Assurance Supervisor evaluator."""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone

from src.models import ConversationState, PostCallReport


class QAEvaluator:
    """Builds objective QA scores and complete post-call reports from real call state."""

    def build_post_call_report(
        self,
        state: ConversationState,
        disposition_override: str | None = None,
    ) -> PostCallReport:
        now = datetime.now(timezone.utc)
        ended_at = state.call_ended_at or now.strftime("%Y-%m-%d %H:%M:%S UTC")
        started_at = state.call_started_at or ended_at
        call_date = ended_at[:10]

        if state.call_started_epoch is not None:
            end_epoch = state.call_ended_epoch if state.call_ended_epoch is not None else time.time()
            duration_seconds = round(max(0.0, end_epoch - state.call_started_epoch), 1)
        else:
            duration_seconds = 0.0

        total_turns = len(state.turns)
        customer_msgs = [t for t in state.turns if t.event.speaker == "Customer"]
        agent_msgs = [t for t in state.turns if t.event.speaker == "Agent"]

        # Original problem = first customer turn text (actual data)
        original_problem = (
            customer_msgs[0].event.text
            if customer_msgs
            else (state.turns[0].event.text if state.turns else "No customer utterance recorded.")
        )

        # Missed verification / mandatory disclosure steps
        missed_steps: list[str] = []
        if agent_msgs and not state.recording_disclosure_given:
            missed_steps.append("Mandatory Call Recording Disclosure (SOP-010)")

        needs_verification = any(sop.requires_verification for sop in state.active_sops) or (
            state.promised_refund_usd is not None
        )
        if needs_verification and not state.identity_verified:
            collected = (
                f"collected: {', '.join(state.verification_factors_collected)}"
                if state.verification_factors_collected
                else "none collected"
            )
            missed_steps.append(f"Two-Factor Customer Identity Verification (SOP-001) — {collected}")

        if state.promised_refund_usd is not None and not state.refund_timeline_disclosed:
            missed_steps.append("5–7 Business Days Refund Timeline Disclosure (SOP-002)")

        # Actions taken derived from actual agent turns and SOPs
        actions_taken: list[str] = []
        if state.recording_disclosure_given:
            actions_taken.append("Delivered mandatory call recording & QA monitoring notice.")
        if state.identity_verified:
            actions_taken.append(
                f"Completed 2FA verification ({', '.join(state.verification_factors_collected)})."
            )
        if state.promised_refund_usd is not None:
            actions_taken.append(f"Discussed/committed ${state.promised_refund_usd:.2f} refund.")
        if state.escalation_recommended:
            actions_taken.append("Flagged call for Tier-2 / QA Supervisor escalation.")
        if not actions_taken and agent_msgs:
            actions_taken.append(f"Handled {len(agent_msgs)} agent response turn(s).")

        # Quality rubric scores (0-100)
        compliance_score = 100
        for alert in state.compliance_alerts:
            if alert.resolution_status == "Resolved":
                compliance_score -= 5
            elif alert.severity == "CRITICAL":
                compliance_score -= 30
            elif alert.severity == "HIGH":
                compliance_score -= 15
            elif alert.severity == "MEDIUM":
                compliance_score -= 10
            else:
                compliance_score -= 5
        compliance_score = max(0, compliance_score)

        verification_score = 100
        if needs_verification and not state.identity_verified:
            verification_score = 20 if state.verification_factors_collected else 0
        elif not state.recording_disclosure_given and agent_msgs:
            verification_score = 75

        empathy_score = 90
        if state.last_emotional_state in ("Angry", "Frustrated"):
            agent_text = " ".join(t.event.text.lower() for t in agent_msgs)
            if any(m in agent_text for m in ("understand", "sorry", "apologize", "frustrating", "appreciate")):
                empathy_score = 92
            else:
                empathy_score = 55

        policy_accuracy_score = 96
        if state.promised_refund_usd is not None and state.promised_refund_usd > 50.0:
            policy_accuracy_score -= 40
        policy_accuracy_score = max(0, policy_accuracy_score)

        overall_score = round(
            (compliance_score * 0.35)
            + (verification_score * 0.25)
            + (policy_accuracy_score * 0.25)
            + (empathy_score * 0.15)
        )

        # Disposition & resolution status
        unresolved = [a for a in state.compliance_alerts if a.resolution_status != "Resolved"]
        if state.safe_failure_count > 0 and any("No verified SOP" in r for r in state.escalation_reasons):
            disposition = "ESC-UNKNOWN-POLICY"
            resolution_status = "Escalated — Unknown Policy"
        elif state.processing_failure_count > 0 and state.processing_success_count == 0:
            disposition = "ESC-AI-FAILURE"
            resolution_status = "Requires Human Review (AI Failure)"
        elif any(a.rule_id == "COMP-003" for a in state.compliance_alerts):
            disposition = "ESC-REFUND-OVERRIDE"
            resolution_status = "Escalated — Unauthorized Refund Review"
        elif state.escalation_recommended:
            disposition = "ESC-SUPERVISOR"
            resolution_status = "Escalated to Supervisor"
        elif missed_steps or unresolved:
            disposition = "PENDING-COMPLIANCE"
            resolution_status = "Pending Follow-Up"
        elif total_turns == 0:
            disposition = "NO-CONVERSATION"
            resolution_status = "Empty"
        else:
            disposition = "RESOLVED-COMPLIANT"
            resolution_status = "Resolved"

        if disposition_override and disposition_override != "Use Recommended":
            disposition = disposition_override

        pending_actions: list[str] = []
        for step in missed_steps:
            pending_actions.append(f"Complete missed step: {step}")
        for alert in unresolved:
            pending_actions.append(f"Resolve {alert.rule_id}: {alert.recommended_correction}")
        if state.escalation_recommended:
            pending_actions.append("Complete Tier-2 / Supervisor review handoff.")

        # Actual measured latencies
        ai_times = [t.metrics.ai_processing_ms for t in state.turns if t.metrics.ai_processing_ms > 0]
        sop_times = [t.metrics.sop_retrieval_ms for t in state.turns if t.metrics.sop_retrieval_ms > 0]
        tot_times = [t.metrics.total_response_ms for t in state.turns]

        avg_ai = round(statistics.mean(ai_times), 2) if ai_times else 0.0
        avg_sop = round(statistics.mean(sop_times), 2) if sop_times else 0.0
        avg_tot = round(statistics.mean(tot_times), 2) if tot_times else 0.0
        if tot_times:
            sorted_lat = sorted(tot_times)
            p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
            p95_tot = round(sorted_lat[p95_idx], 2)
        else:
            p95_tot = 0.0

        sops_used = list(dict.fromkeys(
            sop.sop_id
            for turn in state.turns
            if turn.recommendation_snapshot
            for sop in turn.recommendation_snapshot.relevant_sops
        ))

        feedback: list[str] = []
        if not missed_steps and not unresolved:
            feedback.append("Compliant call execution across disclosures, verification, and policy limits.")
        for step in missed_steps:
            feedback.append(f"Missed step: {step}")
        for alert in state.compliance_alerts:
            feedback.append(
                f"[{alert.severity_color}/{alert.resolution_status}] Turn {alert.turn_number} ({alert.rule_id}): {alert.recommended_correction}"
            )

        summary = (
            f"Call {state.session_id} ({total_turns} turns: {len(customer_msgs)} Customer, {len(agent_msgs)} Agent; "
            f"duration {duration_seconds:.1f}s). Issue: {state.last_issue or 'N/A'}. "
            f"Sentiment: {state.last_emotional_state or 'N/A'}. "
            f"SOPs retrieved: {', '.join(sops_used) if sops_used else 'None'}. "
            f"Compliance alerts: {len(state.compliance_alerts)} ({len(unresolved)} unresolved). "
            f"QA Score: {overall_score}/100. Resolution: {resolution_status} ({disposition})."
        )

        turn_history = [
            {
                "turn_number": t.turn_number,
                "timestamp": t.event.timestamp,
                "speaker": t.event.speaker,
                "text": t.event.text,
                "sop_ms": t.metrics.sop_retrieval_ms,
                "ai_ms": t.metrics.ai_processing_ms,
                "total_ms": t.metrics.total_response_ms,
                "api_success": t.metrics.api_success,
                "alerts": [a.rule_id for a in t.alerts_triggered],
            }
            for t in state.turns
        ]

        return PostCallReport(
            session_id=state.session_id,
            started_at=started_at,
            ended_at=ended_at,
            call_date=call_date,
            duration_seconds=duration_seconds,
            is_simulated=state.is_simulated_scenario,
            scenario_name=state.scenario_name,
            customer_name=state.customer_profile.customer_name,
            original_problem=original_problem,
            customer_sentiment=state.last_emotional_state or "Unknown",
            final_urgency=state.last_urgency,
            issue_category=state.last_issue or "General Support",
            actions_taken=actions_taken,
            sops_used=sops_used,
            compliance_violations=list(state.compliance_alerts),
            missed_verification_steps=missed_steps,
            resolution_status=resolution_status,
            pending_actions=pending_actions,
            escalation_status=state.escalation_recommended,
            escalation_reasons=list(state.escalation_reasons),
            disposition_code=disposition,
            post_call_summary=summary,
            overall_quality_score=overall_score,
            dimension_scores={
                "Compliance Adherence": compliance_score,
                "Verification & Disclosures": verification_score,
                "Policy Accuracy": policy_accuracy_score,
                "Customer Empathy": empathy_score,
            },
            agent_feedback_notes=feedback,
            total_turns=total_turns,
            customer_turns=len(customer_msgs),
            agent_turns=len(agent_msgs),
            average_ai_ms=avg_ai,
            average_sop_ms=avg_sop,
            average_total_ms=avg_tot,
            p95_total_ms=p95_tot,
            processing_success_count=state.processing_success_count,
            processing_failure_count=state.processing_failure_count,
            turn_history=turn_history,
        )
