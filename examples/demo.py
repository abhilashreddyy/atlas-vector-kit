"""Ingest a few chunks into the fake Atlas collection and run searches.

Run with:  uv run python examples/demo.py
"""

from atlas_vector_kit import FakeAtlasCollection, FakeEmbeddings, MongoVectorStore

CHUNKS = [
    ("Employees get 20 days of paid leave per year.", {"source": "handbook.pdf", "page": 3}),
    ("Leave requests must be approved by your manager.", {"source": "handbook.pdf", "page": 4}),
    ("The VPN must be used on public Wi-Fi.", {"source": "security.pdf", "page": 1}),
    ("Passwords are rotated every 90 days.", {"source": "security.pdf", "page": 2}),
    ("Expense reports are due by the 5th of each month.", {"source": "finance.pdf", "page": 7}),
]


def main() -> None:
    store = MongoVectorStore(collection=FakeAtlasCollection(), embedding=FakeEmbeddings())

    ids = store.add_texts([t for t, _ in CHUNKS], [m for _, m in CHUNKS])
    print(f"Inserted {len(ids)} chunks")

    print("\nQuery: 'how many days of leave do I get?'")
    for r in store.similarity_search("how many days of leave do I get?", k=3):
        print(f"  score={r.score}  [{r.metadata.get('source')}] {r.text}")

    print("\nQuery: 'password policy' (only security.pdf)")
    results = store.similarity_search(
        "password policy", k=2, filter={"metadata.source": "security.pdf"}
    )
    for r in results:
        print(f"  score={r.score}  [{r.metadata.get('source')}] {r.text}")
    print(f"  -> got {len(results)} of 2 requested results")


if __name__ == "__main__":
    main()
