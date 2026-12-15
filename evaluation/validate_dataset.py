"""Check the final question split against the fixed pooled corpus."""

from collections import Counter
from pathlib import Path
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from retrieve import read_jsonl

COUNTS = {"factual": 12, "paraphrased": 12, "numerical": 10, "multi-evidence": 6, "unanswerable": 10}


def key(text):
    return "".join(unicodedata.normalize("NFC", text).split()).strip("?។。.")


def dataset():
    folder = HERE.parent / "data/pilot"
    passages = [p for name in ("passages", "reviewed-ocr-passages", "heldout-ocr-passages")
                for p in read_jsonl(folder / (name + ".jsonl"))]
    lookup = {p["passage_id"]: p for p in passages}
    if len(lookup) != len(passages):
        raise ValueError("Duplicate passage ID")
    old = [q for name in ("questions", "ocr-questions", "heldout-questions")
           for q in read_jsonl(HERE / (name + ".jsonl"))]
    seen = {key(q["question"]) for q in old}
    ids = {q["question_id"] for q in old}
    questions = read_jsonl(HERE / "comparison-questions.jsonl")
    if Counter(q["question_type"] for q in questions) != COUNTS:
        raise ValueError("Unexpected question distribution")
    for q in questions:
        ident, text = q["question_id"], key(q["question"])
        if not ident or not text or ident in ids or text in seen:
            raise ValueError(f"Duplicate or empty question: {ident}")
        ids.add(ident)
        seen.add(text)
        count = {"unanswerable": 0, "multi-evidence": 2}.get(q["question_type"], 1)
        evidence = q["evidence"]
        if (q["answerable"] is not bool(count) or bool(q["reference_answer"]) != bool(count)
                or len(evidence) != count or len({e["passage_id"] for e in evidence}) != count):
            raise ValueError(f"Invalid evidence count or answer: {ident}")
        for e in evidence:
            p = lookup[e["passage_id"]]
            if (any(p[k] != e[k] for k in ("pdf_page", "document_id"))
                    or not e["supporting_excerpt"] or e["supporting_excerpt"] not in p["text"]):
                raise ValueError(f"Evidence mismatch: {ident}")
    return passages, questions


if __name__ == "__main__":
    passages, questions = dataset()
    print(len(passages), "passages,", len(questions), "questions,", COUNTS)
