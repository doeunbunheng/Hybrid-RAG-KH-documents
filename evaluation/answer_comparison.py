"""Replay frozen retrieval results to isolate changes to the answer pipeline."""

import argparse
import json
from time import perf_counter

from compare import HERE, answer_metrics, dataset, fingerprint, key
from answer import ABSTAIN, generate
from retrieve import select_context


def evaluate(model, method):
    passages, questions = dataset()
    baseline = json.loads((HERE / "results/final-comparison.json").read_text(encoding="utf8"))
    if (baseline["questions_sha256"] != fingerprint(questions)
            or baseline["corpus_sha256"] != fingerprint(passages)):
        raise ValueError("Dataset differs from the saved benchmark")
    lookup = {p["passage_id"]: p for p in passages}
    rows = baseline["retrieval"][method]["ranked_ids"]
    outputs = []
    for q, ids in zip(questions, rows, strict=True):
        start = perf_counter()
        ranked = [(lookup[pid], 0.0) for pid in ids]
        context = select_context(q["question"], ranked, 2)
        answer, sources = generate(model, q["question"], context)
        outputs.append({"question_id": q["question_id"], "answer": answer,
                        "citations": [s["passage_id"] for s in sources],
                        "retrieved_passage_ids": [p["passage_id"] for p in context],
                        "abstained": key(answer) == key(ABSTAIN),
                        "seconds": round(perf_counter() - start, 4)})
    metrics = answer_metrics(questions, outputs, True)
    result = dict(model=model, method=method, context_size=2, metrics=metrics, outputs=outputs,
                  questions_sha256=fingerprint(questions), corpus_sha256=fingerprint(passages))
    path = HERE / "results" / f"extract-{method}-{model.replace(':', '-')}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(model, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["hybrid", "lexical", "bge-ollama", "hybrid-rerank"],
                        default="hybrid")
    parser.add_argument("--models", nargs="+", choices=["qwen2.5:3b", "gemma4:e2b"],
                        default=["qwen2.5:3b", "gemma4:e2b"])
    args = parser.parse_args()
    for model in args.models:
        evaluate(model, args.method)
