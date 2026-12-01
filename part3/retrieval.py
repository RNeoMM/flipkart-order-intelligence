import torch
from pathlib import Path
from functools import lru_cache
import json
import warnings

import numpy as np


ROOT = Path(__file__).resolve().parent

KB_PATH = ROOT / "data" / "policy_kb.json"
EVAL_PATH = ROOT / "data" / "retrieval_eval.json"

KB = json.loads(KB_PATH.read_text())

MODEL_NAME = "all-MiniLM-L6-v2"
THRESHOLD = 0.30


class Retriever:

    def __init__(self):

        self.kb = KB
        self.backend = None

        self.chunks = [
            document["text"].strip()
            for document in self.kb
        ]

        self.parents = [
            document["id"]
            for document in self.kb
        ]

        self.titles = [
            document["title"]
            for document in self.kb
        ]

        self.documents = [
            f"{title}. {text}"
            for title, text in zip(
                self.titles,
                self.chunks,
            )
        ]

        if not self.documents:
            raise ValueError(
                "Knowledge base is empty."
            )

        try:
            self.initialize_semantic_search()

        except (ImportError, OSError, RuntimeError) as error:

            warnings.warn(
                f"Semantic retrieval unavailable: {error}. "
                "Using TF-IDF fallback."
            )

            self.initialize_tfidf()


    def initialize_semantic_search(self):

        import faiss

        from sentence_transformers import (
            SentenceTransformer,
        )

        self.model = SentenceTransformer(
            MODEL_NAME
        )

        embeddings = self.model.encode(
            self.documents,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.emb = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        self.index = faiss.IndexFlatIP(
            self.emb.shape[1]
        )

        self.index.add(self.emb)

        self.backend = "sentence-transformers+faiss"


    def initialize_tfidf(self):

        from sklearn.feature_extraction.text import (
            TfidfVectorizer,
        )

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )

        self.mat = self.vectorizer.fit_transform(
            self.documents
        )

        self.backend = "tfidf"


    def format_hit(self, index, score):

        return {
            "doc_id": self.parents[index],
            "title": self.titles[index],
            "chunk": self.chunks[index],
            "score": float(score),
            "backend": self.backend,
        }


    def search(self, query, k=3):

        if not isinstance(query, str):
            raise ValueError(
                "Query must be a string."
            )

        query = query.strip()

        if not query or k <= 0:
            return []

        k = min(k, len(self.documents))

        if self.backend == "sentence-transformers+faiss":

            embedding = self.model.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            embedding = np.ascontiguousarray(
                embedding,
                dtype=np.float32,
            )

            scores, indices = self.index.search(
                embedding,
                k,
            )

            return [
                self.format_hit(index, score)
                for index, score in zip(
                    indices[0],
                    scores[0],
                )
                if index >= 0
            ]

        vector = self.vectorizer.transform(
            [query]
        )

        scores = (
            self.mat @ vector.T
        ).toarray().ravel()

        indices = np.argsort(-scores)[:k]

        return [
            self.format_hit(
                index,
                scores[index],
            )
            for index in indices
        ]


    def grounded_search(
        self,
        query,
        k=3,
        threshold=THRESHOLD,
    ):

        hits = self.search(query, k)

        return [
            hit
            for hit in hits
            if hit["score"] >= threshold
        ]


@lru_cache(maxsize=1)
def get_retriever():

    return Retriever()


def evaluate_retrieval():

    pairs = json.loads(
        EVAL_PATH.read_text()
    )

    retriever = get_retriever()

    rows = []

    for item in pairs:

        hits = retriever.search(
            item["query"],
            k=3,
        )

        retrieved_docs = list(
            dict.fromkeys(
                hit["doc_id"]
                for hit in hits
            )
        )

        relevant = set(item["relevant"])

        correct = len(
            set(retrieved_docs) & relevant
        )

        precision = correct / 3

        recall = (
            correct / len(relevant)
            if relevant
            else 0.0
        )

        reciprocal_rank = next(
            (
                1 / rank
                for rank, doc_id in enumerate(
                    retrieved_docs,
                    start=1,
                )
                if doc_id in relevant
            ),
            0.0,
        )

        rows.append({
            "query": item["query"],
            "retrieved_docs": retrieved_docs,
            "relevant": item["relevant"],
            "precision_at_3": precision,
            "recall_at_3": recall,
            "reciprocal_rank": reciprocal_rank,
        })

    return rows
