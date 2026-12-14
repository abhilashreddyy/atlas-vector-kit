import pytest

from atlas_vector_kit import FakeAtlasCollection, FakeEmbeddings, MongoVectorStore

DOCS = [
    ("MongoDB stores data as flexible JSON-like documents.", {"source": "mongodb.md"}),
    ("Atlas Vector Search finds documents by semantic similarity.", {"source": "mongodb.md"}),
    ("Python lists are ordered and mutable sequences.", {"source": "python.md"}),
    ("Python dictionaries map keys to values.", {"source": "python.md"}),
    ("A vector index makes similarity search on embeddings fast.", {"source": "mongodb.md"}),
    ("Unit tests should be small, fast and independent.", {"source": "testing.md"}),
]


@pytest.fixture
def store():
    return MongoVectorStore(collection=FakeAtlasCollection(), embedding=FakeEmbeddings())


@pytest.fixture
def loaded_store(store):
    texts = [t for t, _ in DOCS]
    metadatas = [dict(m) for _, m in DOCS]
    store.add_texts(texts, metadatas)
    return store


def test_add_texts_returns_one_id_per_text(store):
    ids = store.add_texts(["alpha", "beta", "gamma"])
    assert len(ids) == 3
    assert store.collection.count_documents({}) == 3


def test_add_single_text(store):
    ids = store.add_texts(["only one chunk"])
    assert len(ids) == 1
    assert store.collection.count_documents({}) == 1


def test_inserts_are_batched(store):
    store.batch_size = 2
    store.add_texts(["a", "b", "c", "d"])
    assert store.collection.insert_calls == 2
    assert store.collection.count_documents({}) == 4


def test_search_on_empty_collection_returns_nothing(store):
    assert store.similarity_search("anything") == []


def test_search_returns_most_similar_first(loaded_store):
    results = loaded_store.similarity_search("vector search similarity", k=2)
    assert len(results) == 2
    assert "Vector Search" in results[0].text or "vector index" in results[0].text


def test_scores_are_returned_and_sorted(loaded_store):
    results = loaded_store.similarity_search("python dictionaries", k=3)
    scores = [r.score for r in results]
    assert all(s is not None for s in scores), "every result should carry a similarity score"
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_filter_restricts_results_to_source(loaded_store):
    # The query is about vectors, but we only want chunks from python.md.
    # python.md has 2 chunks, so asking for k=2 must return both of them.
    results = loaded_store.similarity_search(
        "vector search similarity", k=2, filter={"metadata.source": "python.md"}
    )
    assert len(results) == 2
    assert {r.metadata["source"] for r in results} == {"python.md"}
