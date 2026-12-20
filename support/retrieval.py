import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from support.db import DATA

POLICY = Path(__file__).with_name("policies.md")
EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
POLICY_TOPICS = {
    "REF": r"\brefunds?\b",
    "CAN": r"\bcancel(?:l?ation|led|ed)?\b",
    "RET": r"\breturns?\b",
    "WAR": r"\bwarrant(?:y|ies)\b",
}


def tokens(string):
    return re.findall(r"[a-z0-9]+", string.lower())


def configured_search(retriever, query):
    topics = [prefix for prefix, pattern in POLICY_TOPICS.items() if re.search(pattern, query, re.I)]
    return retriever.search(
        query,
        k=int(os.getenv("RETRIEVAL_TOP_K", "4")),
        mode=os.getenv("RETRIEVAL_MODE", "bm25"),
        threshold=float(os.getenv("RETRIEVAL_THRESHOLD", "0")),
        rerank_k=int(os.getenv("RERANK_TOP_K", "12")),
        id_prefix=topics[0] + "-" if len(topics) == 1 else None,
    )


def load(paths, size=100, overlap=15):
    if not 0 <= overlap < size:
        raise ValueError("Chunk overlap must be smaller than chunk size")
    seen = set()
    for path in paths:
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            raw = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            raw = path.read_text(encoding="utf-8-sig")
        metadata = {"title": path.stem, "version": "1", "effective": ""}
        if raw.startswith("---\n"):
            _, header, raw = raw.split("---", 2)
            metadata.update(dict(line.split(": ", 1) for line in header.splitlines() if ": " in line))
        sections = re.split(r"(?m)^#{1,6} ", raw)
        for section in sections:
            heading, _, content = section.strip().partition("\n")
            words = content.split() or heading.split()
            for offset in range(0, len(words), size - overlap):
                excerpt = " ".join(words[offset:offset + size])
                digest = hashlib.sha256(excerpt.encode()).hexdigest()
                if digest not in seen:
                    seen.add(digest)
                    yield {**metadata, "id": heading.split()[0], "source": path.name, "section": heading, "text": excerpt, "hash": digest}
                if offset + size >= len(words):
                    break


class Retriever:
    def __init__(self, paths=None, semantic=False):
        self.docs = list(load(paths or [POLICY], int(os.getenv("CHUNK_SIZE", "100")), int(os.getenv("CHUNK_OVERLAP", "15"))))
        self.docs = [doc for doc in self.docs if doc["effective"] <= "2026-06-01"]
        self.words = [tokens(doc["section"] + " " + doc["text"]) for doc in self.docs]
        self.sparse = BM25Okapi(self.words)
        self.encoder = self.index = self.cross = None
        if semantic:
            self.initialize_dense()

    def initialize_dense(self):
        os.environ.setdefault("HF_HOME", str(DATA / "models"))
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(int(os.getenv("SEMANTIC_THREADS", "2")))
        self.encoder = SentenceTransformer(EMBEDDING, device="cpu")
        DATA.mkdir(parents=True, exist_ok=True)
        cache = DATA / "embedding-cache.json"
        vectors = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        keys = [hashlib.sha256((EMBEDDING + doc["section"] + doc["hash"]).encode()).hexdigest() for doc in self.docs]
        missing = {key: doc["section"] + " " + doc["text"] for key, doc in zip(keys, self.docs) if key not in vectors}
        if missing:
            encoded = self.encoder.encode(list(missing.values()), normalize_embeddings=True)
            vectors.update(zip(missing, encoded.tolist()))
            cache.write_text(json.dumps(vectors), encoding="utf-8")
        manifest = DATA / "index-metadata.json"
        index_path = DATA / "policies.faiss"
        serialized = json.dumps(self.docs)
        if index_path.exists() and manifest.exists() and manifest.read_text(encoding="utf-8") == serialized:
            self.index = faiss.read_index(str(index_path))
        else:
            matrix = np.asarray([vectors[key] for key in keys], dtype="float32")
            self.index = faiss.IndexFlatIP(matrix.shape[1])
            self.index.add(matrix)
            faiss.write_index(self.index, str(index_path))
            manifest.write_text(serialized, encoding="utf-8")

    @lru_cache(maxsize=512)
    def dense_ranking(self, query):
        vector = self.encoder.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(vector, len(self.docs))
        return tuple((int(i), float(s)) for i, s in zip(indices[0], scores[0]))

    @lru_cache(maxsize=512)
    def reranked(self, query, ordered, include_heading=False):
        from sentence_transformers import CrossEncoder
        if self.cross is None:
            self.cross = CrossEncoder(RERANKER, device="cpu")
        passages = [
            f"{self.docs[i]['section']}\n{self.docs[i]['text']}" if include_heading else self.docs[i]["text"]
            for i in ordered
        ]
        scores = self.cross.predict([(query, passage) for passage in passages], show_progress_bar=False)
        return tuple(i for _, i in sorted(zip(scores, ordered), reverse=True))

    def search(self, query, k=4, mode="bm25", filters=None, threshold=0.0, rerank_k=12, id_prefix=None):
        query = re.sub(r"\b(send back|money back|stop order)\b", lambda m: {"send back": "return", "money back": "refund", "stop order": "cancel"}[m.group()], query.lower())
        candidates = {}
        sparse = self.sparse.get_scores(tokens(query))
        rankings = []
        if mode in {"bm25", "hybrid", "rerank", "rerank_heading", "rerank_blend"}:
            rankings.append([(i, float(sparse[i])) for i in np.argsort(-sparse) if sparse[i] > threshold])
        if mode in {"dense", "hybrid", "rerank", "rerank_heading", "rerank_blend"}:
            if self.index is None:
                raise ValueError("Semantic retrieval requires the optional model dependencies")
            rankings.append([(i, s) for i, s in self.dense_ranking(query) if s > threshold])
        for ranking in rankings:
            rank = 0
            for i, score in ranking:
                if id_prefix and not self.docs[i]["id"].startswith(id_prefix):
                    continue
                if filters and any(self.docs[i].get(key) != value for key, value in filters.items()):
                    continue
                rank += 1
                candidates[i] = candidates.get(i, 0) + (score if len(rankings) == 1 else 1 / (60 + rank))
        ordered = sorted(candidates, key=candidates.get, reverse=True)
        if mode.startswith("rerank") and ordered:
            shortlist = tuple(ordered[:rerank_k])
            reranked = self.reranked(query, shortlist, mode != "rerank")
            if mode == "rerank_blend":
                scores = {index: 1 / rank for rank, index in enumerate(shortlist, 1)}
                for rank, index in enumerate(reranked, 1):
                    scores[index] += 0.25 / rank
                reranked = sorted(shortlist, key=scores.get, reverse=True)
            ordered = reranked
        unique = {}
        for i in ordered:
            doc = self.docs[i]
            unique.setdefault((doc["source"], doc["id"]), {**doc, "score": candidates[i]})
        return list(unique.values())[:k]

    def policy(self, identifier):
        return [doc for doc in self.docs if doc["id"] == identifier]

