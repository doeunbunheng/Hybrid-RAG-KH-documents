"""Compare lexical, dense, and hybrid retrieval without running answer generation."""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retrieve import evidence_rank, rank, read_jsonl


def summarize(pairs):
    rows = []
    ranks: list[int] = []
    for question, results in pairs:
        if not question["answerable"]:
            continue
        position = evidence_rank(question, results)
        if position is not None:
            ranks.append(position)
        rows.append({
            "question_id": question["question_id"],
            "rank": position,
            "top_5": [{"id": p["passage_id"], "score": round(score, 6)}
                      for p, score in results[:5]],
        })
    n = len(rows)
    if not n:
        raise ValueError("At least one labeled answerable question is required")
    return {
        "metrics": {
            "answerable": n,
            "hit_at_1_count": ranks.count(1),
            "hit_at_5_count": sum(r <= 5 for r in ranks),
            "mrr": sum(1 / r for r in ranks) / n,
            "ndcg_at_5": sum(1 / math.log2(r + 1) for r in ranks if r <= 5) / n,
        },
        "questions": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", choices=("bge", "bge-ollama"), default="bge-ollama")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    pilot = ROOT / "data/pilot"
    evaluation = ROOT / "evaluation"
    combined = read_jsonl(pilot / "passages.jsonl") + read_jsonl(pilot / "reviewed-ocr-passages.jsonl")
    passages = combined + read_jsonl(pilot / "heldout-ocr-passages.jsonl")
    initial = read_jsonl(evaluation / "questions.jsonl") + read_jsonl(evaluation / "ocr-questions.jsonl")
    questions = initial + read_jsonl(evaluation / "heldout-questions.jsonl")
    ids = {p["passage_id"] for p in combined}
    if len({p["passage_id"] for p in passages}) != len(passages):
        parser.error("Duplicate passage ID")
    report = {}
    backends = ["lexical", args.dense]
    if args.dense == "bge-ollama":
        backends.append("hybrid")
    for backend in backends:
        rankings = rank(passages, [q["question"] for q in questions], backend, args.local_only)
        # Pairwise cosine scores do not depend on the other candidates.
        subsets = {"combined": [], "heldout": [], "pooled": []}
        for i, (q, results) in enumerate(zip(questions, rankings, strict=True)):
            first = i < len(initial)
            subset = [(p, score) for p, score in results if (p["passage_id"] in ids) == first]
            subsets["combined" if first else "heldout"].append((q, subset))
            subsets["pooled"].append((q, results))
        report[backend] = {}
        for name, pairs in subsets.items():
            result = summarize(pairs)
            report[backend][name] = result
            print(backend, name, result["metrics"], flush=True)
    path = evaluation / "results" / f"retrieval-{args.dense}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
