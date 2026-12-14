"""An in-memory stand-in for a MongoDB Atlas collection.

It supports the small subset of the pymongo Collection API this project uses,
including a `$vectorSearch` aggregation stage that behaves like Atlas:

* `numCandidates` must be >= `limit`, otherwise Atlas returns an error.
* `filter` is a PRE-filter: it is applied before the nearest-neighbour search.
* The similarity score is exposed via `{"$meta": "vectorSearchScore"}`.
* Scores are cosine similarity normalised to [0, 1]: (1 + cosine) / 2.

This file is test infrastructure. It is considered correct.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from bson import ObjectId
from pymongo.errors import OperationFailure


def _get_path(doc: dict, path: str) -> Any:
    current: Any = doc
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _matches(doc: dict, query: dict) -> bool:
    for key, condition in query.items():
        value = _get_path(doc, key)
        if isinstance(condition, dict) and "$in" in condition:
            if value not in condition["$in"]:
                return False
        elif isinstance(condition, dict) and "$eq" in condition:
            if value != condition["$eq"]:
                return False
        elif value != condition:
            return False
    return True


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InsertManyResult:
    def __init__(self, inserted_ids: list[Any]) -> None:
        self.inserted_ids = inserted_ids


class DeleteResult:
    def __init__(self, deleted_count: int) -> None:
        self.deleted_count = deleted_count


class UpdateResult:
    def __init__(self, matched_count: int, upserted_id: Any = None) -> None:
        self.matched_count = matched_count
        self.upserted_id = upserted_id


class FakeAtlasCollection:
    def __init__(self, name: str = "documents") -> None:
        self.name = name
        self._docs: list[dict] = []
        self.insert_calls = 0
        self.fail_next_insert = False

    # --- writes -----------------------------------------------------------

    def insert_many(self, documents: list[dict]) -> InsertManyResult:
        self.insert_calls += 1
        if self.fail_next_insert:
            self.fail_next_insert = False
            raise OperationFailure("simulated network error during insert_many")
        ids = []
        for doc in documents:
            stored = copy.deepcopy(doc)
            stored.setdefault("_id", ObjectId())
            if any(d["_id"] == stored["_id"] for d in self._docs):
                raise OperationFailure(f"E11000 duplicate key error: _id {stored['_id']!r}")
            self._docs.append(stored)
            ids.append(stored["_id"])
        return InsertManyResult(ids)

    def replace_one(self, filter: dict, replacement: dict, upsert: bool = False) -> UpdateResult:
        for i, doc in enumerate(self._docs):
            if _matches(doc, filter):
                new_doc = copy.deepcopy(replacement)
                new_doc["_id"] = doc["_id"]
                self._docs[i] = new_doc
                return UpdateResult(matched_count=1)
        if upsert:
            new_doc = copy.deepcopy(replacement)
            if "_id" in filter and not isinstance(filter["_id"], dict):
                new_doc["_id"] = filter["_id"]
            new_doc.setdefault("_id", ObjectId())
            self._docs.append(new_doc)
            return UpdateResult(matched_count=0, upserted_id=new_doc["_id"])
        return UpdateResult(matched_count=0)

    def delete_many(self, filter: dict) -> DeleteResult:
        before = len(self._docs)
        self._docs = [d for d in self._docs if not _matches(d, filter)]
        return DeleteResult(before - len(self._docs))

    # --- reads ------------------------------------------------------------

    def count_documents(self, filter: dict) -> int:
        return sum(1 for d in self._docs if _matches(d, filter))

    def find(self, filter: dict | None = None) -> list[dict]:
        return [copy.deepcopy(d) for d in self._docs if _matches(d, filter or {})]

    def aggregate(self, pipeline: list[dict]) -> list[dict]:
        results: list[dict] = [copy.deepcopy(d) for d in self._docs]
        for i, stage in enumerate(pipeline):
            ((op, spec),) = stage.items()
            if op == "$vectorSearch":
                if i != 0:
                    raise OperationFailure("$vectorSearch must be the first stage")
                results = self._vector_search(results, spec)
            elif op == "$match":
                results = [d for d in results if _matches(d, spec)]
            elif op == "$limit":
                results = results[:spec]
            elif op == "$project":
                results = [self._project(d, spec) for d in results]
            else:
                raise OperationFailure(f"Unsupported stage in fake: {op}")
        return results

    def _vector_search(self, docs: list[dict], spec: dict) -> list[dict]:
        for key in ("index", "path", "queryVector", "numCandidates", "limit"):
            if key not in spec:
                raise OperationFailure(f"$vectorSearch requires '{key}'")
        if spec["numCandidates"] < spec["limit"]:
            raise OperationFailure("numCandidates must be greater than or equal to limit")
        if spec.get("filter"):
            docs = [d for d in docs if _matches(d, spec["filter"])]
        scored = []
        for d in docs:
            vector = _get_path(d, spec["path"])
            if vector is None:
                continue
            d["__score"] = (1 + _cosine(spec["queryVector"], vector)) / 2
            scored.append(d)
        scored.sort(key=lambda d: d["__score"], reverse=True)
        return scored[: spec["limit"]]

    @staticmethod
    def _project(doc: dict, spec: dict) -> dict:
        out: dict = {}
        include_id = spec.get("_id", 1)
        for key, rule in spec.items():
            if key == "_id":
                continue
            if isinstance(rule, dict) and "$meta" in rule:
                out[key] = doc.get("__score") if rule["$meta"] == "vectorSearchScore" else None
            elif rule in (1, True):
                value = _get_path(doc, key)
                if value is not None:
                    out[key] = value
        if include_id:
            out["_id"] = doc["_id"]
        return out
