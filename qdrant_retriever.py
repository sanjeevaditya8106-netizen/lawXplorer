import base64
import json
import os
import uuid
import requests
import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType
)
from sentence_transformers import SentenceTransformer

DEFAULT_PRECEDENTS = [
    {
        "id": "case_001",
        "text": "Procedure established by law depriving personal liberty under Article 21 must be fair, just, and reasonable, not arbitrary, fanciful, or oppressive. Articles 14, 19, and 21 are mutually inclusive.",
        "metadata": {
            "case_name": "Maneka Gandhi v. Union of India",
            "citation": "(1978) 1 SCC 248",
            "topic": "Fundamental Rights",
            "citator_status": "ACTIVE PRECEDENT"
        }
    },
    {
        "id": "case_002",
        "text": "Narrow interpretation holding that Articles 19, 21, and 22 operate in mutually exclusive silos and that any enacted statutory procedure satisfies Article 21.",
        "metadata": {
            "case_name": "A.K. Gopalan v. State of Madras",
            "citation": "AIR 1950 SC 27",
            "topic": "Fundamental Rights",
            "citator_status": "OVERRULED by Maneka Gandhi (1978)"
        }
    },
    {
        "id": "case_003",
        "text": "Parliament's amending power under Article 368 is not unlimited; it cannot alter or destroy the Basic Structure of the Constitution, including judicial review, federalism, and secularism.",
        "metadata": {
            "case_name": "Kesavananda Bharati v. State of Kerala",
            "citation": "(1973) 4 SCC 225",
            "topic": "Constitutional Amendments",
            "citator_status": "ACTIVE PRECEDENT"
        }
    },
    {
        "id": "case_004",
        "text": "The Right to Privacy is protected as an intrinsic part of the right to life and personal liberty under Article 21 and as a part of the freedoms guaranteed by Part III of the Constitution.",
        "metadata": {
            "case_name": "Justice K.S. Puttaswamy (Retd.) v. Union of India",
            "citation": "(2017) 10 SCC 1",
            "topic": "Fundamental Rights",
            "citator_status": "ACTIVE PRECEDENT"
        }
    },
    {
        "id": "case_005",
        "text": "Every agreement by which anyone is restrained from exercising a lawful profession, trade, or business of any kind is to that extent void under Section 27 of the Indian Contract Act, 1872.",
        "metadata": {
            "case_name": "Percept D'Mark (India) Pvt. Ltd. v. Zaheer Khan",
            "citation": "(2006) 4 SCC 227",
            "topic": "Contract & Commercial Law",
            "citator_status": "ACTIVE PRECEDENT"
        }
    }
]


def _to_qdrant_uuid(raw_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(raw_id).strip()))


class LawXplorerQdrantStore:
    def __init__(self, collection_name="legal_precedents", seed_file="data/precedents.json"):
        self.collection_name = collection_name
        self.seed_file = seed_file
        self.embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.vector_size = 384

        self.client = QdrantClient(path="./lawxplorer_qdrant_local")
        self.storage_mode = "Qdrant Embedded (Git-Backed)"

        self._ensure_collection()

        if self.count() == 0:
            if os.path.exists(self.seed_file):
                with open(self.seed_file, "r", encoding="utf-8") as f:
                    self.add_precedents(json.load(f), sync_github=False)
            else:
                self.add_precedents(DEFAULT_PRECEDENTS, sync_github=False)

    def _ensure_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE)
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="topic",
                field_schema=PayloadSchemaType.KEYWORD
            )

    def count(self) -> int:
        return self.client.count(collection_name=self.collection_name, exact=True).count

    def add_precedents(self, records: list, sync_github: bool = True) -> bool:
        if not records:
            return False

        # Enrich embedded text with Case Name and Topic so short keyword queries match reliably
        enriched_texts = [
            f"{r['metadata'].get('case_name', '')} | {r['metadata'].get('topic', '')}: {r['text']}"
            for r in records
        ]
        vectors = self.embed_model.encode(enriched_texts, normalize_embeddings=True).tolist()

        points = []
        for r, vec in zip(records, vectors):
            payload = {
                "raw_id": r["id"],
                "text": r["text"],
                **r["metadata"]
            }
            points.append(
                PointStruct(
                    id=_to_qdrant_uuid(r["id"]),
                    vector=vec,
                    payload=payload
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        if sync_github:
            return self._sync_to_github(f"Upsert precedent(s): {', '.join([r['id'] for r in records])}")
        return True

    def delete_precedent(self, raw_id: str, sync_github: bool = True) -> bool:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=[_to_qdrant_uuid(raw_id)]
        )
        if sync_github:
            return self._sync_to_github(f"Delete precedent: {raw_id}")
        return True

    def get_all_records(self) -> list:
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=500,
            with_payload=True,
            with_vectors=False
        )
        records = []
        for pt in points:
            p = pt.payload or {}
            records.append({
                "ID": p.get("raw_id", str(pt.id)),
                "Case Name": p.get("case_name", ""),
                "Citation": p.get("citation", ""),
                "Topic": p.get("topic", ""),
                "Status": p.get("citator_status", ""),
                "Holding / Summary": p.get("text", "")
            })
        return records

    def _export_seed_format(self) -> list:
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=500,
            with_payload=True,
            with_vectors=False
        )
        exported = []
        for pt in points:
            p = pt.payload or {}
            exported.append({
                "id": p.get("raw_id", str(pt.id)),
                "text": p.get("text", ""),
                "metadata": {
                    "case_name": p.get("case_name", ""),
                    "citation": p.get("citation", ""),
                    "topic": p.get("topic", ""),
                    "citator_status": p.get("citator_status", "")
                }
            })
        return exported

    def _sync_to_github(self, commit_message: str) -> bool:
        token = st.secrets.get("GITHUB_TOKEN", os.environ.get("GITHUB_TOKEN", "")).strip()
        repo = st.secrets.get("GITHUB_REPO", os.environ.get("GITHUB_REPO", "sanjeevaditya8106-netizen/lawXplorer")).strip()
        branch = st.secrets.get("GITHUB_BRANCH", "main").strip()

        if not token or not repo:
            return False

        api_url = f"https://api.github.com/repos/{repo}/contents/{self.seed_file}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"
        }

        try:
            get_resp = requests.get(api_url, headers=headers, params={"ref": branch}, timeout=15)
            sha = get_resp.json().get("sha") if get_resp.status_code == 200 else None

            records = self._export_seed_format()
            encoded = base64.b64encode(json.dumps(records, indent=2, ensure_ascii=False).encode("utf-8")).decode("utf-8")

            payload = {"message": commit_message, "content": encoded, "branch": branch}
            if sha:
                payload["sha"] = sha

            put_resp = requests.put(api_url, headers=headers, json=payload, timeout=15)
            return put_resp.status_code in (200, 201)
        except Exception:
            return False

    def query_precedents(self, query: str, n_results: int = 3, topic_filter: str = None, min_similarity: float = 0.25) -> list:
        query_vec = self.embed_model.encode([query], normalize_embeddings=True).tolist()[0]

        query_filter = None
        if topic_filter and topic_filter != "Other":
            query_filter = Filter(
                must=[FieldCondition(key="topic", match=MatchValue(value=topic_filter))]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=query_filter,
            limit=n_results,
            with_payload=True
        )

        matches = []
        for hit in response.points:
            sim_score = round(float(hit.score), 4)
            if sim_score >= min_similarity:
                p = hit.payload or {}
                matches.append({
                    "id": p.get("raw_id", str(hit.id)),
                    "text": p.get("text", ""),
                    "metadata": {
                        "case_name": p.get("case_name", ""),
                        "citation": p.get("citation", ""),
                        "topic": p.get("topic", ""),
                        "citator_status": p.get("citator_status", "")
                    },
                    "similarity_score": sim_score
                })
        return matches
