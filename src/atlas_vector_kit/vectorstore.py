"""MongoDB Atlas Vector Search integration.

Stores text chunks with their embeddings in a MongoDB collection and runs
semantic search with the `$vectorSearch` aggregation stage.

Document shape in the collection:

    {
        "_id": ObjectId(...),
        "text": "chunk text",
        "embedding": [0.12, -0.03, ...],
        "metadata": {"source": "handbook.pdf", ...},
    }
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pymongo import MongoClient

from .embeddings import Embeddings

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    text: str
    score: float | None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: Any = None


class MongoVectorStore:
    """Vector store backed by a MongoDB Atlas collection."""

    def __init__(
        self,
        collection: Any,
        embedding: Embeddings,
        index_name: str = "vector_index",
        text_key: str = "text",
        embedding_key: str = "embedding",
        batch_size: int = 100,
    ) -> None:
        self.collection = collection
        self.embedding = embedding
        self.index_name = index_name
        self.text_key = text_key
        self.embedding_key = embedding_key
        self.batch_size = batch_size

    @classmethod
    def from_connection_string(
        cls, uri: str, namespace: str, embedding: Embeddings, **kwargs: Any
    ) -> MongoVectorStore:
        """Create a store from a URI and a "db.collection" namespace."""
        logger.info(f"Connecting to MongoDB at {uri}")
        db_name, collection_name = namespace.split(".")
        client = MongoClient(uri)
        return cls(client[db_name][collection_name], embedding, **kwargs)

    # ------------------------------------------------------------------ write

    def add_texts(self, texts: list[str], metadatas: list[dict] | None = None) -> list[Any]:
        """Embed and insert texts. Returns the inserted document ids."""
        inserted_ids: list[Any] = []
        try:
            for start in range(0, len(texts) - 1, self.batch_size):
                batch = texts[start : start + self.batch_size]
                docs = []
                for i, text in enumerate(batch):
                    vector = self.embedding.embed_documents([text])[0]
                    metadata = metadatas[start + i] if metadatas else {}
                    metadata["_text_len"] = len(text)
                    docs.append(
                        {
                            self.text_key: text,
                            self.embedding_key: vector,
                            "metadata": metadata,
                        }
                    )
                result = self.collection.insert_many(docs)
                inserted_ids.extend(result.inserted_ids)
        except Exception:
            return []
        return inserted_ids

    def delete(self, ids: list[Any]) -> bool:
        """Delete documents by id. Returns True on success."""
        self.collection.delete_many({"_id": ids})
        return True

    # ------------------------------------------------------------------- read

    def _build_pipeline(self, query_vector: list[float], k: int, filter: dict | None) -> list[dict]:
        pipeline: list[dict] = [
            {
                "$vectorSearch": {
                    "index": self.index_name,
                    "path": self.embedding_key,
                    "queryVector": query_vector,
                    "numCandidates": k,
                    "limit": k,
                }
            }
        ]
        if filter:
            pipeline.append({"$match": filter})
        pipeline.append(
            {
                "$project": {
                    self.text_key: 1,
                    "metadata": 1,
                    "score": {"$meta": "searchScore"},
                }
            }
        )
        return pipeline

    def similarity_search(
        self, query: str, k: int = 4, filter: dict | None = None
    ) -> list[SearchResult]:
        """Return the k most similar chunks to the query.

        `filter` restricts results by metadata, e.g. {"metadata.source": "a.pdf"}.
        """
        query_vector = self.embedding.embed_query(query)
        pipeline = self._build_pipeline(query_vector, k, filter)
        results = []
        for doc in self.collection.aggregate(pipeline):
            results.append(
                SearchResult(
                    text=doc[self.text_key],
                    score=doc.get("score"),
                    metadata=doc.get("metadata", {}),
                    id=doc.get("_id"),
                )
            )
        return results
