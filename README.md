# Ziro AI — Real-Time Agent Call Copilot

An event-driven **Real-Time Agent Call Copilot** and **QA Supervisor** application built with **Streamlit**, **ChromaDB**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, and **Google Gemini (`google-genai`)**.

---

## Problem & Solution

New customer service agents lose time searching SOP documents during live calls, leading to long hold times, inconsistent compliance disclosures, and high Average Handling Time (AHT).

Ziro AI solves this with:
- **Chunked Turn-by-Turn Processing (`Customer` / `Agent`):** Event-driven `asyncio.Queue` processor + `WebSocketSTTAdapter` interface (`src/streaming/websocket_adapter.py`).
- **Real-Time Intent & Distress Detection:** Uses Google Gemini (`gemini-3.5-flash-lite`) structured JSON output to detect customer intent, emotional distress, urgency, issue, next-step hints, and exact agent phrasing.
- **Instant Vector SOP Retrieval:** Indexes 10 demonstration SOPs (30 semantic chunks) in ChromaDB using `all-MiniLM-L6-v2` to surface exact approved steps and mandatory disclosures.
- **Extra Credit #1 — Mid-Call Compliance Flagging:** Flags non-compliant agent statements in real time before the call ends (e.g., missing 2FA identity verification `COMP-002`, missing recording disclosure `COMP-001`, unauthorized `>$50` refunds `COMP-003`, PCI-DSS leaks `COMP-005`).
- **Extra Credit #2 — Auto Post-Call Summary & Disposition Code:** Clicking **End Call** generates a complete post-call summary, disposition code, and QA rubric score automatically.

---

## Project Structure

```text
d:\Ziro\
├── app.py                              # Streamlit entry point (Agent Copilot & QA Supervisor)
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── .streamlit/config.toml              # Dark-navy Streamlit theme
├── data/sops/ziro_support_sops.json    # 10 demonstration SOP documents
├── src/
│   ├── config.py                       # Environment configuration
│   ├── models.py                       # Pydantic domain & telemetry models
│   ├── scenarios.py                    # 3 quick demo call presets
│   ├── rag/
│   │   ├── embeddings.py               # SentenceTransformers embedder for ChromaDB
│   │   └── sop_store.py                # SOP chunking, ChromaDB retrieval & safe gating
│   ├── compliance/monitor.py           # Real-time mid-call compliance rules
│   ├── llm/gemini_copilot.py           # Async Gemini client + Safe-Failure fallback
│   ├── engine/
│   │   ├── processor.py                # Event-driven incremental chunk processor
│   │   └── qa_evaluator.py             # Auto post-call summary & QA scorer
│   ├── streaming/websocket_adapter.py  # WebSocket STT stream interface
│   └── ui/
│       ├── styles.py                   # Dark-navy SaaS CSS & status badges
│       └── pages.py                    # Agent Copilot & QA Supervisor views
└── tests/                              # Automated pytest suite
```

---

## Setup & Run

```bash
pip install -r requirements.txt
cp .env.example .env   # Add your GEMINI_API_KEY
streamlit run app.py --server.port 8503
```

---

## Run Tests

```bash
pytest -v
```

---

## Safe Failure Behavior

- **Unknown / Low-Confidence Policy (`< 0.30`):** Refuses to invent policy and displays `"No verified SOP found. Please consult a supervisor."`
- **Missing 2FA Verification:** Blocks/warns against refund commitments until 2-factor verification is completed (`COMP-002`).
- **Gemini API Failure / Missing Key:** Sets call state to `Failed`, withholds unverified AI text, and surfaces retrieved SOP steps for manual lookup.
