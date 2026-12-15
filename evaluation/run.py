"""Run the Khmer pilot and save per-question evidence for review."""

import argparse
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from answer import ABSTAIN, generate, asks_for_number, numbers
from retrieve import BACKENDS, evidence_rank, rank, read_jsonl, select_context


def normalize(text):
    return unicodedata.normalize("NFC", text).strip().rstrip("។.!?").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="lexical")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/results/pilot.json")
    parser.add_argument("--passages", type=Path, nargs="+", help="Reviewed passage JSONL files.")
    parser.add_argument("--questions", type=Path, nargs="+", help="Evaluation question JSONL files.")
    parser.add_argument("--expansion", type=Path, help="JSONL with parent_passage_id and full text.")
    parser.add_argument("--top-k", type=int, default=3, help="Passages supplied to the answer model.")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    passage_files = args.passages or [ROOT / "data/pilot/passages.jsonl"]
    question_files = args.questions or [ROOT / "evaluation/questions.jsonl"]
    passages = [record for path in passage_files for record in read_jsonl(path)]
    questions = [record for path in question_files for record in read_jsonl(path)]
    expansions = (
        {record["parent_passage_id"]: record for record in read_jsonl(args.expansion)}
        if args.expansion else {}
    )
    if not passages or not questions:
        parser.error("Provide at least one passage and one question.")
    if len({row["passage_id"] for row in passages}) != len(passages):
        parser.error("Passage IDs must be unique across input files.")
    if len({row["question_id"] for row in questions}) != len(questions):
        parser.error("Question IDs must be unique across input files.")
    records: list[dict[str, Any]] = []
    try:
        rankings = rank(passages, [item["question"] for item in questions], args.backend)
        for item, results in zip(questions, rankings):
            retrieved = [
                expansions.get(passage["passage_id"], passage)
                for passage in select_context(item["question"], results, args.top_k)
            ]
            answer, citations = generate(args.model, item["question"], retrieved)
            answerable = item["answerable"]
            expected = numbers(item["reference_answer"]) if answerable and asks_for_number(item["question"]) else set()
            records.append({
                "reference_numbers_present": expected <= numbers(answer) if expected else None,
                **item,
                "evidence_rank": evidence_rank(item, results) if answerable else None,
                "generated_answer": answer,
                "retrieved_passage_ids": [passage["passage_id"] for passage in retrieved],
                "cited_passage_ids": [passage["passage_id"] for passage in citations],
                "cited_reference_evidence": (
                    evidence_rank(item, [(passage, 0) for passage in citations]) is not None
                    if answerable else None
                ),
                "exact_answer_match": (
                    normalize(answer) == normalize(item["reference_answer"])
                    if answerable else None
                ),
                "abstained": answer == ABSTAIN and not citations,
            })
    except (ImportError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Pilot evaluation failed: {error}\n")

    supported = [row for row in records if row["answerable"]]
    unsupported = [row for row in records if not row["answerable"]]
    numeric = [row for row in supported if row["reference_numbers_present"] is not None]
    metrics = {
        "numeric_questions": len(numeric),
        "reference_numbers_present_count": sum(row["reference_numbers_present"] for row in numeric),
        "answerable_questions": len(supported),
        "unanswerable_questions": len(unsupported),
        "hit_at_1_count": sum(row["evidence_rank"] == 1 for row in supported),
        "mrr": (
            sum(1 / row["evidence_rank"] for row in supported if row["evidence_rank"]) / len(supported)
            if supported else None
        ),
        "exact_answer_match_count": sum(row["exact_answer_match"] for row in supported),
        "cited_reference_evidence_count": sum(row["cited_reference_evidence"] for row in supported),
        "correct_abstention_count": sum(row["abstained"] for row in unsupported),
    }
    report = {
        "backend": args.backend, "model": args.model, "passage_count": len(passages), "top_k": args.top_k,
        "metrics": metrics, "questions": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
