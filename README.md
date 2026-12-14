# atlas-vector-kit

A small Python integration between a RAG (Retrieval-Augmented Generation) app and
MongoDB Atlas Vector Search. It stores text chunks with their embeddings in a MongoDB
collection and runs semantic search with the `$vectorSearch` aggregation stage.

This is a practice repo for a pair programming interview. It runs fully offline:
tests and the demo use `FakeAtlasCollection` (an in-memory stand-in for an Atlas
collection) and `FakeEmbeddings` (deterministic, no API key).

## Requirements

- Python **3.12** (supported range: 3.11 to 3.13; 3.14+ is not supported)
- [uv](https://docs.astral.sh/uv/) 0.5 or newer
- Optional: [just](https://just.systems/) for the shortcut commands

The Python version is pinned in `.python-version`. uv reads it and downloads
Python 3.12 automatically if you don't have it. Your system Python is not used.

## Setup

```bash
git clone <your fork of this repo>
cd atlas-vector-kit
uv sync --frozen          # or: just install
```

This creates `.venv/` with Python 3.12 and installs the exact versions from `uv.lock`.

To use the environment in an IDE (PyCharm, VS Code), point the interpreter at
`.venv/bin/python`.

## Run the tests

```bash
uv run pytest             # or: just test
```

## Run the demo

```bash
uv run python examples/demo.py    # or: just demo
```

## Lint

```bash
uv run ruff check .       # or: just lint
```

## Project layout

```
src/atlas_vector_kit/
    vectorstore.py   MongoVectorStore: add_texts, delete, similarity_search
    embeddings.py    Embeddings protocol + FakeEmbeddings
    fake_atlas.py    FakeAtlasCollection (test infrastructure, assumed correct)
tests/               pytest unit tests
examples/demo.py     end-to-end example
TASKS.md             the interview exercise
```

## How `$vectorSearch` works in Atlas (short version)

- It must be the **first** stage of the aggregation pipeline.
- `numCandidates` is how many nearest neighbours Atlas considers before returning
  the top `limit`. It must be `>= limit`; a common rule of thumb is 10 to 20 times `limit`.
- `filter` inside `$vectorSearch` is a **pre-filter**: it narrows the documents
  before the nearest-neighbour search. Fields used in it must be indexed as `filter`
  fields in the vector index.
- The similarity score is read with `{"$meta": "vectorSearchScore"}`.

## Contributing

Use the fork and pull request workflow: fork, create a branch, commit, push to your
fork, open a pull request. Run `uv run pytest` and `uv run ruff check .` before
opening a PR.
