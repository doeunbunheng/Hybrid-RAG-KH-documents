"""Evaluate retrieval and grounded answers on the independent teacher-plan split."""

import argparse
import json
from time import perf_counter

from validate_dataset import HERE, key, teacher_plan_dataset
from compare import METHODS, answer_metrics, fingerprint, retrieval_metrics
from answer import ABSTAIN, generate, generate_baseline
from retrieve import rank, select_context

GEMMA = "gemma4:e2b"
QWEN = "qwen2.5:3b"


def answer_record(question_id, answer, sources, context, seconds):
    return {
        "question_id": question_id,
        "answer": answer,
        "citations": [s["passage_id"] for s in sources],
        "retrieved_passage_ids": [p["passage_id"] for p in context],
        "abstained": key(answer) == key(ABSTAIN),
        "seconds": round(seconds, 4),
    }


def evaluate_answers(model, method, questions, lookup, ranked_ids, baseline=False):
    outputs = []
    for q, ids in zip(questions, ranked_ids, strict=True):
        lookup_pairs = [(lookup[pid], 0.0) for pid in ids]
        context = select_context(q["question"], lookup_pairs, 2)
        start = perf_counter()
        run = generate_baseline if baseline else generate
        answer, sources = run(model, q["question"], context)
        outputs.append(answer_record(q["question_id"], answer, sources, context, perf_counter() - start))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", action="store_true", help="Run grounded extraction and baseline generation")
    parser.add_argument("--gemma-methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--qwen-methods", nargs="*", choices=METHODS, default=["hybrid"])
    parser.add_argument("--output", default="teacher-plan-fresh.json")
    args = parser.parse_args()

    passages, questions = teacher_plan_dataset()
    lookup = {p["passage_id"]: p for p in passages}
    texts = [q["question"] for q in questions]
    path = HERE / "results" / args.output
    path.parent.mkdir(exist_ok=True, parents=True)
    report = {
        "dataset": "evaluation/teacher-plan-questions.jsonl",
        "corpus": "data/pilot/teacher-plan-reviewed-passages.jsonl",
        "question_ids": [q["question_id"] for q in questions],
        "passages": len(passages),
        "questions_sha256": fingerprint(questions),
        "corpus_sha256": fingerprint(passages),
        "retrieval": {},
        "generation": {},
    }

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        tmp.replace(path)

    save()
    for method in METHODS:
        start = perf_counter()
        rankings = rank(passages, texts, method)
        elapsed = perf_counter() - start
        ids = [[p["passage_id"] for p, _ in rows] for rows in rankings]
        report["retrieval"][method] = {
            "metrics": retrieval_metrics(questions, ids),
            "batch_seconds": round(elapsed, 3),
            "ranked_ids": ids,
        }
        print(method, report["retrieval"][method]["metrics"], flush=True)
        save()
    if not args.answers:
        return

    for method in args.gemma_methods:
        rows = report["retrieval"][method]["ranked_ids"]
        outputs = evaluate_answers(GEMMA, method, questions, lookup, rows)
        metrics = answer_metrics(questions, outputs, True)
        name = f"extract-{method}-{GEMMA.replace(':', '-')}"
        report["generation"][name] = {
            "model": GEMMA, "method": method, "mode": "extract", "context_size": 2,
            "metrics": metrics, "outputs": outputs,
        }
        print(name, metrics, flush=True)
        save()

    for method in args.qwen_methods:
        rows = report["retrieval"][method]["ranked_ids"]
        outputs = evaluate_answers(QWEN, method, questions, lookup, rows, baseline=True)
        metrics = answer_metrics(questions, outputs, True)
        name = f"baseline-{method}-{QWEN.replace(':', '-')}"
        report["generation"][name] = {
            "model": QWEN, "method": method, "mode": "baseline", "context_size": 2,
            "metrics": metrics, "outputs": outputs,
        }
        print(name, metrics, flush=True)
        save()


if __name__ == "__main__":
    main()
