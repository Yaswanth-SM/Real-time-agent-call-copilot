"""Two focused views matching the problem statement: Agent Copilot & QA Supervisor."""

from __future__ import annotations

import html
import json
import time

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.models import ConversationState, PostCallReport
from src.scenarios import SCENARIOS
from src.ui.styles import lifecycle_variant, severity_variant, status_pill


def _dark_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="#0F172A")
        .configure_axis(
            labelColor="#94A3B8",
            titleColor="#CBD5E1",
            gridColor="#1E293B",
            domainColor="#334155",
        )
        .configure_title(color="#F8FAFC")
    )


def _render_copy_button(text: str, key: str) -> None:
    col1, col2 = st.columns([1.1, 2.2])
    with col1:
        if st.button("📋 Copy Response", key=f"copy_btn_{key}", width="stretch"):
            payload = json.dumps(text)
            components.html(
                f"<script>navigator.clipboard && navigator.clipboard.writeText({payload});</script>",
                height=0,
            )
            st.toast("Suggested agent response copied to clipboard.")
    with col2:
        st.caption("Click to copy or use the box icon above.")


def _compute_duration_label(state: ConversationState) -> str:
    if state.call_started_epoch is None:
        return "0s"
    end_ep = state.call_ended_epoch if state.call_ended_epoch is not None else time.time()
    secs = max(0, int(end_ep - state.call_started_epoch))
    mins, rem = divmod(secs, 60)
    return f"{mins}m {rem}s" if mins else f"{rem}s"


# ==============================================================================
# VIEW 1: LIVE AGENT COPILOT (3-COLUMN LAYOUT)
# ==============================================================================
def render_agent_copilot_page(
    state: ConversationState,
    start_call_cb,
    end_call_cb,
    reset_call_cb,
    process_chunk_cb,
) -> None:
    st.markdown(
        f"""
        <div class="ziro-header">
            <div>
                <div class="ziro-title">Ziro AI — Real-Time Agent Call Copilot</div>
                <div class="ziro-sub">Session <code>{html.escape(state.session_id)}</code> • Duration {_compute_duration_label(state)} • {'Demo Preset' if state.is_simulated_scenario else 'Live Call Stream'}</div>
            </div>
            <div>
                {status_pill(state.lifecycle_status, lifecycle_variant(state.lifecycle_status))}
                {status_pill(f"{len(state.turns)} Turns", "purple")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick 3-Preset Demo Bar
    with st.expander("🧪 Quick Demo Presets (Executes Live AI, ChromaDB RAG & Compliance Rules)", expanded=False):
        s_col1, s_col2, s_col3 = st.columns([2.2, 1, 1])
        scen_keys = list(SCENARIOS.keys())
        cur_idx = scen_keys.index(st.session_state.active_scenario_key) if st.session_state.active_scenario_key in scen_keys else 0
        with s_col1:
            selected_key = st.selectbox(
                "Demo Preset",
                options=scen_keys,
                format_func=lambda k: SCENARIOS[k].title,
                index=cur_idx,
                label_visibility="collapsed",
            )
            if selected_key != st.session_state.active_scenario_key:
                st.session_state.active_scenario_key = selected_key
                st.session_state.scenario_step_index = 0
        scen = SCENARIOS[st.session_state.active_scenario_key]
        with s_col2:
            if st.button("▶ Run Demo", width="stretch"):
                reset_call_cb()
                st.session_state.active_scenario_key = scen.key
                active = st.session_state.conversation_state
                active.is_simulated_scenario = True
                active.scenario_name = scen.title
                active.customer_profile = scen.customer_profile
                start_call_cb()
                for ev in scen.to_events():
                    process_chunk_cb(ev.speaker, ev.text, source="simulation", chunk_id=ev.chunk_id)
                st.session_state.scenario_step_index = len(scen.turns)
                st.rerun()
        with s_col3:
            step_idx = st.session_state.scenario_step_index
            if st.button(
                f"⏭ Step Turn ({min(step_idx + 1, len(scen.turns))}/{len(scen.turns)})",
                width="stretch",
                disabled=step_idx >= len(scen.turns),
            ):
                if step_idx == 0:
                    reset_call_cb()
                    st.session_state.active_scenario_key = scen.key
                    active = st.session_state.conversation_state
                    active.is_simulated_scenario = True
                    active.scenario_name = scen.title
                    active.customer_profile = scen.customer_profile
                    start_call_cb()
                ev = scen.to_events()[step_idx]
                process_chunk_cb(ev.speaker, ev.text, source="simulation", chunk_id=ev.chunk_id)
                st.session_state.scenario_step_index = step_idx + 1
                st.rerun()
        st.caption(scen.description)

    col_left, col_mid, col_right = st.columns([1.1, 1.05, 1.0], gap="medium")

    # LEFT: Call Controls, Transcript, Chunk Input
    with col_left:
        cust = state.customer_profile
        c_msgs = sum(1 for t in state.turns if t.event.speaker == "Customer")
        a_msgs = sum(1 for t in state.turns if t.event.speaker == "Agent")

        b_start, b_end, b_reset = st.columns(3)
        with b_start:
            if st.button("▶ Start Call", width="stretch", disabled=state.call_active):
                start_call_cb()
                st.rerun()
        with b_end:
            if st.button("⏹ End Call", width="stretch", disabled=len(state.turns) == 0):
                report = end_call_cb()
                st.session_state.last_completed_report = report
                st.toast(f"Call ended — Disposition: {report.disposition_code}")
                st.rerun()
        with b_reset:
            if st.button("🔄 New Call", width="stretch"):
                reset_call_cb()
                st.rerun()

        st.markdown(
            f"""
            <div class="ziro-card">
                <div class="ziro-label">Call & Caller Info</div>
                <div class="ziro-value" style="font-size:0.86rem;">
                    <b>{html.escape(cust.customer_name)}</b> • <code>{html.escape(cust.account_id)}</code><br/>
                    Messages: <b>{len(state.turns)}</b> ({c_msgs} Customer / {a_msgs} Agent) • Duration: <b>{_compute_duration_label(state)}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="ziro-card"><div class="ziro-label">Live Transcript</div>', unsafe_allow_html=True)
        if not state.turns:
            st.caption("Waiting for first transcript chunk...")
        else:
            bubbles = ['<div class="chat-wrap">']
            for t in state.turns:
                txt = html.escape(t.event.text)
                ts = html.escape(t.event.timestamp)
                ms = f"{t.metrics.total_response_ms:.0f} ms"
                if t.event.speaker == "Customer":
                    bubbles.append(
                        f'<div class="bubble-cust">{txt}</div>'
                        f'<div class="msg-meta">Customer • T{t.turn_number} • {ts} • {ms}</div>'
                    )
                else:
                    bubbles.append(
                        f'<div class="bubble-agent">{txt}</div>'
                        f'<div class="msg-meta" style="text-align:right;">Agent • T{t.turn_number} • {ts} • {ms}</div>'
                    )
            bubbles.append("</div>")
            st.markdown("".join(bubbles), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        with st.form("copilot_chunk_form", clear_on_submit=True):
            speaker = st.radio("Speaker", options=["Customer", "Agent"], horizontal=True)
            msg = st.text_area(
                "Transcript Message",
                placeholder="Type Customer or Agent utterance...",
                height=78,
                label_visibility="collapsed",
            )
            if st.form_submit_button("⚡ Send Transcript Chunk", width="stretch"):
                if not msg.strip():
                    st.warning("Please enter a transcript message.")
                else:
                    if not state.call_active:
                        start_call_cb()
                    process_chunk_cb(speaker=speaker, text=msg, source="manual")
                    st.rerun()

    # CENTER: AI Insights, Next Action, Suggested Response, Latency
    with col_mid:
        rec = state.latest_recommendation
        if not state.turns or rec is None:
            st.markdown(
                """
                <div class="ziro-card ziro-card-blue">
                    <div class="ziro-label">AI Copilot Feed — Waiting for Input</div>
                    <div class="ziro-value">
                        Send a Customer or Agent message to see real-time intent, emotional distress detection,
                        SOP-grounded next actions, and suggested responses.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            if rec.safe_failure_triggered or rec.human_intervention_required:
                st.markdown(
                    f"""
                    <div class="ziro-card ziro-card-red">
                        <div class="ziro-label">🛑 Safe-Failure / Human Review Required</div>
                        <div class="ziro-value">{html.escape(rec.safe_failure_reason or rec.escalation_reason)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            urg_var = {"Low": "green", "Medium": "yellow", "High": "red", "Critical": "red"}.get(rec.urgency, "blue")
            st.markdown(
                f"""
                <div class="ziro-card ziro-card-purple">
                    <div class="ziro-label">Detected Customer Signals</div>
                    <div class="ziro-value">
                        <b>Intent:</b> {html.escape(rec.intent)}<br/>
                        <b>Emotion:</b> {html.escape(rec.emotion)} &nbsp;|&nbsp;
                        <b>Urgency:</b> {status_pill(rec.urgency, urg_var)} &nbsp;|&nbsp;
                        <b>Confidence:</b> {rec.confidence:.2f}<br/>
                        <b>Issue:</b> {html.escape(rec.issue)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="ziro-card ziro-card-blue">
                    <div class="ziro-label">Recommended Next Action</div>
                    <div class="ziro-value">{html.escape(rec.recommended_action)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**💬 Exact Suggested Agent Response**")
            st.code(rec.suggested_response, language=None)
            _render_copy_button(rec.suggested_response, key=f"t{len(state.turns)}")

            latest = state.turns[-1].metrics
            avg_tot = round(sum(t.metrics.total_response_ms for t in state.turns) / len(state.turns), 1)
            st.markdown(
                f"""
                <div class="ziro-card">
                    <div class="ziro-label">Measured Latency (Target &lt; 1500 ms)</div>
                    <div class="ziro-value" style="font-size:0.85rem;">
                        SOP Retrieval: <b>{latest.sop_retrieval_ms:.1f} ms</b> {'(cached)' if latest.sop_cache_hit else ''} •
                        AI Processing: <b>{latest.ai_processing_ms:.1f} ms</b> •
                        Total Turn: <b>{latest.total_response_ms:.1f} ms</b> •
                        Call Avg: <b>{avg_tot:.1f} ms</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # RIGHT: SOP Retrieval, Mandatory Disclosure, Mid-Call Compliance Alerts
    with col_right:
        rec = state.latest_recommendation
        if not state.turns or rec is None:
            st.markdown(
                """
                <div class="ziro-card">
                    <div class="ziro-label">SOP & Compliance Monitor — Empty</div>
                    <div class="ziro-value">Retrieved SOP steps, mandatory disclosures, and mid-call compliance flags will appear here.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            risk_var = {"Low": "green", "Medium": "yellow", "High": "red", "Critical": "red"}.get(rec.risk_level, "blue")
            esc_pill = status_pill("ESCALATE", "red") if state.escalation_recommended else status_pill("Tier-1 OK", "green")
            ver_pill = status_pill("2FA Verified", "green") if state.identity_verified else status_pill("2FA Missing", "red")
            st.markdown(
                f"""
                <div class="ziro-card">
                    <div class="ziro-label">Risk & Verification Status</div>
                    <div class="ziro-value">Risk: {status_pill(rec.risk_level, risk_var)} {esc_pill} {ver_pill}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            disc_var = "green" if rec.disclosure_status == "Delivered" else ("red" if rec.disclosure_status == "Overdue" else "yellow")
            st.markdown(
                f"""
                <div class="ziro-card ziro-card-{'green' if rec.disclosure_status == 'Delivered' else 'yellow'}">
                    <div class="ziro-label">Mandatory Compliance Phrase {status_pill(rec.disclosure_status, disc_var)}</div>
                    <div class="ziro-value" style="font-size:0.86rem;">{html.escape(rec.mandatory_disclosure)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**📘 Retrieved SOP Steps (ChromaDB RAG)**")
            if not rec.relevant_sops:
                st.error("No verified SOP found. Please consult a supervisor.")
            else:
                for sop in rec.relevant_sops:
                    with st.expander(f"{sop.sop_id}: {sop.title} ({sop.similarity_score:.2f})", expanded=True):
                        st.caption(sop.retrieved_policy_text)
                        for i, step in enumerate(sop.steps, 1):
                            st.markdown(f"{i}. {step}")

            st.markdown("**⚠️ Mid-Call Compliance Flags**")
            if not state.compliance_alerts:
                st.success("Compliant — zero active warnings.")
            else:
                for al in state.compliance_alerts:
                    card_cls = "ziro-card-red" if al.severity_color == "Red" else "ziro-card-yellow"
                    st.markdown(
                        f"""
                        <div class="ziro-card {card_cls}">
                            <div class="ziro-label">{html.escape(al.rule_id)} • {html.escape(al.related_sop_id)} • {status_pill(al.resolution_status, severity_variant(al.severity_color))}</div>
                            <div class="ziro-value" style="font-size:0.84rem;">
                                <b>{html.escape(al.title)}</b> (Turn {al.turn_number})<br/>
                                {html.escape(al.reason)}<br/>
                                <i>Say instead:</i> "{html.escape(al.compliant_alternative)}"
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Auto-generated Post-Call Summary & Disposition Code (Extra Credit #2)
    last_report: PostCallReport | None = st.session_state.get("last_completed_report")
    if last_report and last_report.session_id == state.session_id and not state.call_active:
        st.divider()
        st.subheader(f"📄 Auto-Generated Post-Call Summary — Disposition: `{last_report.disposition_code}`")
        st.success(last_report.post_call_summary)
        st.download_button(
            "⬇️ Download Post-Call Report (JSON)",
            data=json.dumps(last_report.model_dump(), indent=2),
            file_name=f"ziro_call_{last_report.session_id}.json",
            mime="application/json",
        )


# ==============================================================================
# VIEW 2: QA SUPERVISOR VIEW
# ==============================================================================
def render_qa_supervisor_page(
    state: ConversationState,
    completed_reports: list[PostCallReport],
    evaluator_fn,
) -> None:
    st.markdown(
        """
        <div class="ziro-header">
            <div>
                <div class="ziro-title">QA Supervisor Review & Post-Call Reports</div>
                <div class="ziro-sub">Inspect conversation transcripts, compliance warnings, missed verification steps, quality scores, and disposition codes.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    records = list(completed_reports)
    if state.turns and all(r.session_id != state.session_id for r in records):
        records.append(evaluator_fn(state))

    if not records:
        st.info("No active or completed calls in this session yet. Run a conversation on Agent Copilot first.")
        return

    ordered = list(reversed(records))
    labels = [
        f"{r.session_id} | {r.disposition_code} | {r.resolution_status} | QA {r.overall_quality_score}/100"
        for r in ordered
    ]
    idx = st.selectbox("Select Call to Inspect", range(len(ordered)), format_func=lambda i: labels[i])
    report = ordered[idx]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("QA Score", f"{report.overall_quality_score}/100")
    k2.metric("Compliance Flags", str(len(report.compliance_violations)))
    k3.metric("Missed Verification", str(len(report.missed_verification_steps)))
    k4.metric("Avg Latency", f"{report.average_total_ms:.1f} ms")
    k5.metric("Disposition", report.disposition_code)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="ziro-card"><div class="ziro-label">Agent Quality Rubric</div>', unsafe_allow_html=True)
        for dim, score in report.dimension_scores.items():
            st.write(f"**{dim}:** {score}/100")
            st.progress(score / 100.0)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="ziro-card"><div class="ziro-label">Missed Verification & Disclosures</div>', unsafe_allow_html=True)
        if not report.missed_verification_steps:
            st.success("All required verification and disclosure steps completed.")
        else:
            for step in report.missed_verification_steps:
                st.error(step)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="ziro-card"><div class="ziro-label">Post-Call Summary & Escalation</div>', unsafe_allow_html=True)
        st.write(f"**Status:** `{report.resolution_status}` | **Sentiment:** {report.customer_sentiment}")
        st.write(f"**SOPs Used:** {', '.join(report.sops_used) if report.sops_used else 'None'}")
        st.text_area("Post-Call Summary", value=report.post_call_summary, height=100, disabled=True)
        if report.escalation_reasons:
            st.warning("Escalation Reasons: " + "; ".join(report.escalation_reasons))
        st.download_button(
            "⬇️ Download QA Report (JSON)",
            data=json.dumps(report.model_dump(), indent=2),
            file_name=f"ziro_qa_{report.session_id}.json",
            mime="application/json",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if report.turn_history:
        st.subheader("📜 Conversation History & Measured Latency")
        df_hist = pd.DataFrame(report.turn_history)
        st.dataframe(df_hist, width="stretch", hide_index=True)

        chart = (
            alt.Chart(df_hist)
            .mark_line(point=alt.OverlayMarkDef(color="#3B82F6", size=60), color="#3B82F6", strokeWidth=2.5)
            .encode(x="turn_number:O", y="total_ms:Q", tooltip=["turn_number", "speaker", "sop_ms", "ai_ms", "total_ms"])
            .properties(height=180, title="Per-Turn Response Time (ms)")
        )
        st.altair_chart(_dark_chart(chart), width="stretch")
