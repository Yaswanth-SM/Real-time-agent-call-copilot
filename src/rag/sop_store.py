"""ChromaDB-backed SOP RAG pipeline with document chunking and SentenceTransformers."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from src.config import get_config
from src.models import SOPMatch
from src.rag.embeddings import ZiroSentenceTransformerEF

_OUT_OF_SCOPE_TOPICS: tuple[str, ...] = (
    "bitcoin",
    "crypto",
    "cryptocurrency",
    "ethereum",
    "hardware dongle",
    "hipaa",
    "baa",
    "subpoena",
    "court order",
)


@dataclass
class SOPRetrievalResult:
    """Output of a single ChromaDB semantic SOP lookup."""

    matches: list[SOPMatch]
    best_score: float
    is_known_policy: bool
    unknown_policy_reason: str
    retrieval_ms: float


class SOPStore:
    """Indexes chunked SOP documents in ChromaDB and retrieves top policy matches."""

    COLLECTION_NAME = "ziro_support_sop_chunks_v2"

    def __init__(
        self,
        sop_file: Path | None = None,
        persist_dir: Path | None = None,
        in_memory: bool = False,
        similarity_threshold: float | None = None,
    ) -> None:
        cfg = get_config()
        self.sop_file = sop_file or cfg.sop_file
        self.persist_dir = persist_dir or cfg.chroma_dir
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else cfg.sop_similarity_threshold
        )

        chroma_settings = Settings(anonymized_telemetry=False)
        if in_memory:
            self._client = chromadb.EphemeralClient(settings=chroma_settings)
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=chroma_settings,
            )

        self._embedding_fn = ZiroSentenceTransformerEF(model_name=cfg.sentence_transformer_model)
        self._sops_by_id: dict[str, dict[str, Any]] = {}
        self._chunk_count: int = 0
        self._collection = self._initialize_collection()

    def _load_sop_records(self) -> list[dict[str, Any]]:
        with open(self.sop_file, "r", encoding="utf-8") as fh:
            records: list[dict[str, Any]] = json.load(fh)
        self._sops_by_id = {item["sop_id"]: item for item in records}
        return records

    def _chunk_sop_record(self, sop: dict[str, Any]) -> list[dict[str, Any]]:
        """Split each SOP into 3 focused chunks (overview, steps, restrictions)."""
        sop_id = sop["sop_id"]
        title = sop["title"]
        category = sop["category"]
        steps = sop.get("required_steps", [])
        restrictions = sop.get("restrictions", [])
        escalations = sop.get("escalation_conditions", [])
        policy_text = sop.get("policy_text", "")
        disclosure = sop.get("mandatory_disclosure", "")

        return [
            {
                "chunk_id": f"{sop_id}::overview",
                "chunk_type": "Policy Overview",
                "document": f"{sop_id} — {title} ({category}). {policy_text}",
                "policy_excerpt": policy_text,
            },
            {
                "chunk_id": f"{sop_id}::steps",
                "chunk_type": "Required Steps & Disclosure",
                "document": f"{sop_id} — {title} Steps: {' '.join(steps)} Disclosure: {disclosure}",
                "policy_excerpt": f"Steps: {' | '.join(steps)}\nDisclosure: {disclosure}",
            },
            {
                "chunk_id": f"{sop_id}::restrictions",
                "chunk_type": "Restrictions & Escalation",
                "document": f"{sop_id} — {title} Restrictions: {' '.join(restrictions)} Escalation: {' '.join(escalations)}",
                "policy_excerpt": f"Restrictions: {' | '.join(restrictions)}\nEscalation: {' | '.join(escalations)}",
            },
        ]

    def _initialize_collection(self) -> Any:
        records = self._load_sop_records()
        all_chunks = [c for rec in records for c in self._chunk_sop_record(rec)]
        self._chunk_count = len(all_chunks)
        fingerprint = hashlib.sha256(
            json.dumps(records, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        try:
            existing = self._client.get_collection(
                name=self.COLLECTION_NAME,
                embedding_function=self._embedding_fn,
            )
            meta = existing.metadata or {}
            if existing.count() == len(all_chunks) and meta.get("corpus_fingerprint") == fingerprint:
                return existing
            self._client.delete_collection(name=self.COLLECTION_NAME)
        except Exception:
            try:
                self._client.delete_collection(name=self.COLLECTION_NAME)
            except Exception:
                pass

        collection = self._client.create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine", "corpus_fingerprint": fingerprint},
        )
        collection.add(
            ids=[c["chunk_id"] for c in all_chunks],
            documents=[c["document"] for c in all_chunks],
            metadatas=[
                {
                    "sop_id": c["chunk_id"].split("::")[0],
                    "chunk_type": c["chunk_type"],
                    "policy_excerpt": c["policy_excerpt"],
                }
                for c in all_chunks
            ],
        )
        return collection

    def _build_sop_match(
        self,
        rec: dict[str, Any],
        chunk_id: str,
        chunk_type: str,
        policy_excerpt: str,
        score: float,
    ) -> SOPMatch:
        return SOPMatch(
            chunk_id=chunk_id,
            sop_id=rec["sop_id"],
            title=rec["title"],
            category=rec["category"],
            chunk_type=chunk_type,
            retrieved_policy_text=policy_excerpt or rec.get("policy_text", ""),
            mandatory_disclosure=rec.get("mandatory_disclosure", ""),
            steps=rec.get("required_steps", []),
            restrictions=rec.get("restrictions", []),
            escalation_conditions=rec.get("escalation_conditions", []),
            requires_verification=bool(rec.get("requires_verification", False)),
            max_agent_refund_usd=float(rec.get("max_agent_refund_usd", 0.0)),
            version=rec.get("version", "2.0-demo"),
            source=rec.get("source", "Ziro Demonstration SOP Repository"),
            is_demonstration_policy=bool(rec.get("is_demonstration_policy", True)),
            similarity_score=score,
        )

    def retrieve(self, query_text: str, top_k: int = 3) -> SOPRetrievalResult:
        """Query ChromaDB chunks, deduplicate by SOP ID, and gate unknown policies."""
        start = time.perf_counter()
        cleaned_query = (query_text or "").strip()
        if not cleaned_query:
            return SOPRetrievalResult(
                matches=[],
                best_score=0.0,
                is_known_policy=False,
                unknown_policy_reason="No verified SOP found. Please consult a supervisor.",
                retrieval_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        lowered = cleaned_query.lower()
        out_of_scope = [term for term in _OUT_OF_SCOPE_TOPICS if term in lowered]

        n_results = min(max(top_k * 3, 6), max(1, self._chunk_count))
        try:
            raw = self._collection.query(
                query_texts=[cleaned_query],
                n_results=n_results,
                include=["distances", "metadatas"],
            )
        except NotFoundError:
            # Recover automatically if .chroma_db was rebuilt while cached in memory.
            self._collection = self._initialize_collection()
            raw = self._collection.query(
                query_texts=[cleaned_query],
                n_results=n_results,
                include=["distances", "metadatas"],
            )

        best_by_sop: dict[str, SOPMatch] = {}
        best_score = 0.0
        for cid, dist, meta in zip(
            raw.get("ids", [[]])[0],
            raw.get("distances", [[]])[0],
            raw.get("metadatas", [[]])[0],
        ):
            score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            best_score = max(best_score, score)
            sop_id = (meta or {}).get("sop_id", cid.split("::")[0])
            rec = self._sops_by_id.get(sop_id)
            if not rec or out_of_scope or score < self.similarity_threshold:
                continue
            existing = best_by_sop.get(sop_id)
            if existing is None or score > existing.similarity_score:
                best_by_sop[sop_id] = self._build_sop_match(
                    rec=rec,
                    chunk_id=cid,
                    chunk_type=(meta or {}).get("chunk_type", "Policy Overview"),
                    policy_excerpt=(meta or {}).get("policy_excerpt", rec.get("policy_text", "")),
                    score=score,
                )

        matches = sorted(best_by_sop.values(), key=lambda m: m.similarity_score, reverse=True)[:top_k]
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if out_of_scope or not matches:
            return SOPRetrievalResult(
                matches=[],
                best_score=best_score,
                is_known_policy=False,
                unknown_policy_reason="No verified SOP found. Please consult a supervisor.",
                retrieval_ms=elapsed_ms,
            )

        return SOPRetrievalResult(
            matches=matches,
            best_score=best_score,
            is_known_policy=True,
            unknown_policy_reason="",
            retrieval_ms=elapsed_ms,
        )
