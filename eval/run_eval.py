"""Measure retrieval quality: hit-rate@k and MRR against eval/questions.json.

Usage:  python -m eval.run_eval
"""
import json
from pathlib import Path

from app.rag import RagIndex

K = 4


def main() -> None:
    index = RagIndex()
    if not index.load():
        index.build("data/docs")
        index.save()

    cases = json.loads((Path(__file__).parent / "questions.json").read_text())
    hits, rr_total = 0, 0.0
    for case in cases:
        results = index.search(case["question"], k=K)
        sources = [r["source"] for r in results]
        if case["expected_source"] in sources:
            hits += 1
            rr_total += 1 / (sources.index(case["expected_source"]) + 1)
        else:
            print(f"MISS: {case['question']!r} -> {sources}")

    n = len(cases)
    print(f"\nhit-rate@{K}: {hits}/{n} = {hits / n:.0%}")
    print(f"MRR@{K}:      {rr_total / n:.3f}")


if __name__ == "__main__":
    main()
