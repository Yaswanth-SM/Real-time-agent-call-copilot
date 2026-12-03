"""Tests for ChromaDB + SentenceTransformers SOP chunking, retrieval, and safe gating."""

from src.rag.sop_store import SOPStore


def test_known_policy_queries_retrieve_exact_sops_and_text() -> None:
    store = SOPStore(in_memory=True)

    refund_res = store.retrieve("I was charged twice for my subscription and want a refund")
    assert refund_res.is_known_policy is True
    assert refund_res.matches
    assert refund_res.matches[0].sop_id == "SOP-002"
    assert refund_res.matches[0].retrieved_policy_text
    assert refund_res.retrieval_ms > 0.0

    delay_res = store.retrieve("My package delivery is 5 days late and delayed")
    assert delay_res.is_known_policy is True
    assert any(m.sop_id == "SOP-005" for m in delay_res.matches)


def test_unknown_policy_returns_safe_message() -> None:
    store = SOPStore(in_memory=True)

    crypto_res = store.retrieve(
        "Can I get a refund in Bitcoin cryptocurrency for an expired hardware dongle under HIPAA BAA?"
    )
    assert crypto_res.is_known_policy is False
    assert crypto_res.matches == []
    assert "No verified SOP found. Please consult a supervisor." in crypto_res.unknown_policy_reason

    unrelated_res = store.retrieve("What is the weather forecast in Tokyo tomorrow morning?")
    assert unrelated_res.is_known_policy is False
    assert unrelated_res.matches == []
