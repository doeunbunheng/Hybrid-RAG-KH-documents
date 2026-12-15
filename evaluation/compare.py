"""Compare pooled retrieval and answer generation on the final Khmer split."""

import argparse
import hashlib
import json
import math
from collections import Counter
from statistics import mean
from time import perf_counter

from validate_dataset import HERE, dataset, key
from answer import ABSTAIN, ask_text, generate_baseline, numbers
from retrieve import rank

MODEL = "qwen2.5:3b"
METHODS = ("lexical", "bge-ollama", "hybrid", "hybrid-rerank")


def gold(q):
    return {e["passage_id"] for e in q["evidence"]}


def retrieval_metrics(questions, rankings):
    scores = []
    for q, ids in zip(questions, rankings, strict=True):
        relevant = gold(q)
        if not relevant:
            continue
        ranks = [i for i, pid in enumerate(ids, 1) if pid in relevant]
        hits = [r for r in ranks if r <= 5]
        ideal = sum(1 / math.log2(i + 2) for i in range(min(5, len(relevant))))
        scores.append({
            "hit@1": int(1 in ranks), "hit@5": int(bool(hits)),
            "recall@5": len(hits) / len(relevant),
            "mrr": 1 / ranks[0] if ranks else 0,
            "ndcg@5": sum(1 / math.log2(r + 1) for r in hits) / ideal,
            "all_evidence@2": int(relevant <= set(ids[:2])),
        })
    return {name: round(mean(row[name] for row in scores), 5) for name in scores[0]}


def char_f1(a, b):
    x, y = key(a), key(b)
    return 2 * sum((Counter(x) & Counter(y)).values()) / max(1, len(x) + len(y))


def answer_metrics(questions, outputs, grounded):
    pairs = list(zip(questions, outputs, strict=True))
    supported = [(q, r) for q, r in pairs if q["answerable"]]
    return {
        "char_f1": round(mean(char_f1(q["reference_answer"], r["answer"]) if not r["abstained"]
                              else 0 for q, r in supported), 4),
        "exact_match": sum(key(q["reference_answer"]) == key(r["answer"]) for q, r in supported),
        "numeric_coverage": sum(numbers(q["reference_answer"]) <= numbers(r["answer"])
                                for q, r in supported if q["question_type"] == "numerical"),
        "all_gold_cited": sum(gold(q) <= set(r["citations"]) for q, r in supported) if grounded else None,
        "false_abstentions": sum(r["abstained"] for _, r in supported),
        "correct_abstentions": sum(r["abstained"] for q, r in pairs if not q["answerable"]),
        "unsupported_answers": sum(not r["abstained"] for q, r in pairs if not q["answerable"]),
        "mean_generation_seconds": round(mean(r["seconds"] for r in outputs), 3),
    }


def fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def rescore(report, passages, questions):
    """Recompute scores without another inference pass, preserving raw outputs."""
    if report["question_ids"] != [q["question_id"] for q in questions]:
        raise ValueError("Question order or IDs changed")
    for name, records in (("questions", questions), ("corpus", passages)):
        digest = fingerprint(records)
        if report.setdefault(name + "_sha256", digest) != digest:
            raise ValueError(f"Changed {name}")
    report["dataset"] = "evaluation/comparison-questions.jsonl"
    for run in report["retrieval"].values():
        run["metrics"] = retrieval_metrics(questions, run["ranked_ids"])
    for method, run in report["generation"].items():
        for row in run["outputs"]:
            row["abstained"] = key(row["answer"]) == key(ABSTAIN)
        run["metrics"] = answer_metrics(questions, run["outputs"], method != "llm-only")


def run_answer(q, context):
    start = perf_counter()
    if context:
        answer, sources = generate_baseline(MODEL, q, context)
    else:
        answer = ask_text(MODEL, "Answer in one Khmer sentence. If you lack sufficient information, "
                          f"return exactly {ABSTAIN}\nQuestion: {q}")
        sources = []
    return {"answer": answer, "citations": [p["passage_id"] for p in sources],
            "abstained": key(answer) == key(ABSTAIN), "seconds": round(perf_counter() - start, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", action="store_true", help="Also run local Qwen generation")
    parser.add_argument("--rescore", metavar="REPORT", help="Read a saved report from evaluation/results")
    parser.add_argument("--output", help="Output filename under evaluation/results")
    args = parser.parse_args()
    passages, questions = dataset()
    lookup = {p["passage_id"]: p for p in passages}
    texts = [q["question"] for q in questions]
    report = {"question_ids": [q["question_id"] for q in questions], "passages": len(passages),
              "retrieval": {}, "generation": {}}
    default = "comparison-rerun.json" if args.answers else "retrieval-rerun.json"
    path = HERE / "results" / (args.output or default)
    path.parent.mkdir(exist_ok=True, parents=True)

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        tmp.replace(path)

    if args.rescore:
        report = json.loads((path.parent / args.rescore).read_text(encoding="utf8"))
        rescore(report, passages, questions)
        save()
        return

    rescore(report, passages, questions)

    for method in METHODS:
        start = perf_counter()
        rankings = rank(passages, texts, method)
        elapsed = perf_counter() - start
        ids = [[p["passage_id"] for p, _ in rows] for rows in rankings]
        metrics = retrieval_metrics(questions, ids)
        report["retrieval"][method] = {"metrics": metrics, "batch_seconds": round(elapsed, 3),
                                       "ranked_ids": ids}
        print(method, metrics, flush=True)
    save()
    if not args.answers:
        return
    report.update(model=MODEL, context_size=2)
    cache = {}
    for method in ("llm-only", *METHODS):
        outputs = []
        for i, q in enumerate(texts):
            ids = () if method == "llm-only" else tuple(report["retrieval"][method]["ranked_ids"][i][:2])
            if (q, ids) not in cache:
                cache[q, ids] = run_answer(q, [lookup[pid] for pid in ids])
            outputs.append(cache[q, ids])
        metrics = answer_metrics(questions, outputs, method != "llm-only")
        report["generation"][method] = {"metrics": metrics, "outputs": outputs}
        print(method, metrics, flush=True)
        save()


if __name__ == "__main__":
    main()
