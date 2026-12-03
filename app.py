"""Ziro AI — Real-Time Agent Call Copilot (Streamlined 2-View App)."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import streamlit as st

from src.config import get_config
from src.engine.processor import EventDrivenCopilotProcessor
from src.engine.qa_evaluator import QAEvaluator
from src.llm.gemini_copilot import GeminiCopilot
from src.models import ConversationState, PostCallReport, TranscriptChunkEvent
from src.rag.sop_store import SOPStore
from src.ui.pages import render_agent_copilot_page, render_qa_supervisor_page
from src.ui.styles import inject_theme

st.set_page_config(
    page_title="Ziro AI — Real-Time Agent Call Copilot",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


@st.cache_resource(show_spinner="Initializing ChromaDB & SentenceTransformers SOP Index...")
def get_sop_store() -> SOPStore:
    return SOPStore()


def init_session_state() -> None:
    cfg = get_config()
    if "conversation_state" not in st.session_state:
        st.session_state.conversation_state = ConversationState()
    if "api_key_input" not in st.session_state:
        st.session_state.api_key_input = cfg.gemini_api_key
    if "simulate_api_failure" not in st.session_state:
        st.session_state.simulate_api_failure = False
    if "active_scenario_key" not in st.session_state:
        st.session_state.active_scenario_key = "normal"
    if "scenario_step_index" not in st.session_state:
        st.session_state.scenario_step_index = 0
    if "last_completed_report" not in st.session_state:
        st.session_state.last_completed_report = None
    if "completed_reports" not in st.session_state:
        st.session_state.completed_reports = []


def build_processor() -> EventDrivenCopilotProcessor:
    cfg = get_config()
    copilot = GeminiCopilot(
        api_key=st.session_state.api_key_input.strip(),
        model_name=cfg.gemini_model,
    )
    return EventDrivenCopilotProcessor(
        sop_store=get_sop_store(),
        gemini_copilot=copilot,
        target_latency_ms=cfg.target_latency_ms,
    )


def start_call() -> None:
    state: ConversationState = st.session_state.conversation_state
    state.call_active = True
    state.lifecycle_status = "Waiting for input"
    if state.call_started_at is None:
        state.call_started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        state.call_started_epoch = time.time()


def end_call() -> PostCallReport:
    state: ConversationState = st.session_state.conversation_state
    state.call_active = False
    state.call_ended_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    state.call_ended_epoch = time.time()
    if state.lifecycle_status not in ("Failed", "Requires human review"):
        state.lifecycle_status = "Completed"
    report = QAEvaluator().build_post_call_report(state)
    reports = [r for r in st.session_state.completed_reports if r.session_id != report.session_id]
    reports.append(report)
    st.session_state.completed_reports = reports
    return report


def reset_call() -> None:
    st.session_state.conversation_state = ConversationState()
    st.session_state.scenario_step_index = 0
    st.session_state.last_completed_report = None


def process_chunk(
    speaker: str,
    text: str,
    source: str = "manual",
    chunk_id: str | None = None,
) -> None:
    processor = build_processor()
    kwargs = {"speaker": speaker, "text": text.strip(), "is_final": True, "source": source}
    if chunk_id:
        kwargs["chunk_id"] = chunk_id
    event = TranscriptChunkEvent(**kwargs)
    processor.process_event_sync(
        event=event,
        state=st.session_state.conversation_state,
        simulate_api_failure=st.session_state.simulate_api_failure,
    )


def main() -> None:
    init_session_state()
    get_sop_store()
    state: ConversationState = st.session_state.conversation_state

    with st.sidebar:
        st.markdown("## 🎧 Ziro AI Copilot")
        page = st.radio(
            "Workspace View",
            options=["🎧 Agent Copilot", "🛡️ QA Supervisor"],
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        api_key = st.text_input(
            "Gemini API Key",
            value=st.session_state.api_key_input,
            type="password",
            help="Loaded from .env. Leave blank or toggle failure below to test Safe-Failure Mode.",
        )
        st.session_state.api_key_input = api_key
        st.session_state.simulate_api_failure = st.checkbox(
            "Simulate Gemini API Failure",
            value=st.session_state.simulate_api_failure,
        )

        st.divider()
        st.caption(f"Session: `{state.session_id}` | State: **{state.lifecycle_status}**")
        st.caption(f"Turns: **{len(state.turns)}** | Flags: **{len(state.compliance_alerts)}**")

    if page == "🎧 Agent Copilot":
        render_agent_copilot_page(
            state=state,
            start_call_cb=start_call,
            end_call_cb=end_call,
            reset_call_cb=reset_call,
            process_chunk_cb=process_chunk,
        )
    else:
        render_qa_supervisor_page(
            state=state,
            completed_reports=st.session_state.completed_reports,
            evaluator_fn=QAEvaluator().build_post_call_report,
        )


if __name__ == "__main__":
    main()
