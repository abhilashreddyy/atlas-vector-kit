# Pair programming exercise (60 minutes)

You are joining the team that maintains `atlas-vector-kit`. A user has reported that
"search sometimes returns nothing, and scores are always empty." Work through the
parts below with your pair. Think out loud, ask questions, and agree on a plan
before changing code. Using an AI assistant is fine if you say so and share your screen.

## Part 0: Setup (about 5 minutes)

Fork the repo, clone your fork, follow the README to install, and run the tests and
the demo. Tell your pair what you see.

## Part 1: Code review (about 15 minutes)

Review `src/atlas_vector_kit/vectorstore.py` as if it were a pull request from a
teammate. Treat `fake_atlas.py` as correct.

- List the issues you find: correctness bugs, error handling, performance,
  API design, security, and anything else you would flag in a real review.
- Rank them: which would you block the PR on, and which are follow-ups?

## Part 2: Fix (about 20 minutes)

Make the failing tests pass with the smallest reasonable changes. For each fix,
explain the root cause before you edit. Do not change `fake_atlas.py` or weaken
the tests.

## Part 3: Feature (about 15 minutes)

Users re-run ingestion when a document changes, and today that creates duplicate
chunks. Add optional `ids` to `add_texts`:

```python
store.add_texts(texts, metadatas, ids=["handbook.pdf:0", "handbook.pdf:1"])
```

- When `ids` are given, re-running `add_texts` with the same ids must update the
  existing documents instead of inserting duplicates.
- When `ids` are not given, keep the current behaviour.
- Add tests for the new behaviour.
- Discuss the trade-offs of your approach (round trips, atomicity, partial failure).

## Part 4: Wrap up (about 5 minutes)

Commit on a branch, push to your fork, and open a pull request against **your own
fork's** `main`. Summarise what you changed, what you'd do next, and any risks.
