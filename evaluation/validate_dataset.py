"""Check the frozen split and the independent teacher-plan split against their corpora."""

from collections import Counter
from pathlib import Path
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from retrieve import read_jsonl

COUNTS = {"factual": 12, "paraphrased": 12, "numerical": 10, "multi-evidence": 6, "unanswerable": 10}
FRESH_COUNTS = {"factual": 6, "paraphrased": 3, "numerical": 6, "multi-evidence": 2, "unanswerable": 3}
OLD_PASSAGE_FILES = ("passages", "reviewed-ocr-passages", "heldout-ocr-passages")
OLD_QUESTION_FILES = ("questions", "ocr-questions", "heldout-questions")


def key(text):
    return "".join(unicodedata.normalize("NFC", text).split()).strip("?។。.")


def _passages(folder, names):
    passages = [p for name in names for p in read_jsonl(folder / (name + ".jsonl"))]
    lookup = {p["passage_id"]: p for p in passages}
    if len(lookup) != len(passages):
        raise ValueError("Duplicate passage ID")
    return passages, lookup


def _validate(passages, lookup, questions, counts, ids, seen, reject_question_echo=False):
    if Counter(q["question_type"] for q in questions) != counts:
        raise ValueError("Unexpected question distribution")
    for q in questions:
        ident, text = q["question_id"], key(q["question"])
        if not ident or not text or ident in ids or text in seen:
            raise ValueError(f"Duplicate or empty question: {ident}")
        if reject_question_echo and key(q["reference_answer"]) and key(q["reference_answer"]) in text:
            raise ValueError(f"Reference answer echoes question: {ident}")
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


def dataset():
    folder = HERE.parent / "data/pilot"
    passages, lookup = _passages(folder, OLD_PASSAGE_FILES)
    old_questions = [q for name in OLD_QUESTION_FILES for q in read_jsonl(HERE / (name + ".jsonl"))]
    questions = read_jsonl(HERE / "comparison-questions.jsonl")
    _validate(passages, lookup, questions, COUNTS,
              {q["question_id"] for q in old_questions}, {key(q["question"]) for q in old_questions})
    return passages, questions


def teacher_plan_dataset():
    frozen_passages, frozen_questions = dataset()
    old_questions = [q for name in OLD_QUESTION_FILES for q in read_jsonl(HERE / (name + ".jsonl"))]
    passages, lookup = _passages(HERE.parent / "data/pilot", ("teacher-plan-reviewed-passages",))
    fresh_questions = read_jsonl(HERE / "teacher-plan-questions.jsonl")
    previous = [*old_questions, *frozen_questions]
    ids = {q["question_id"] for q in previous}
    seen = {key(q["question"]) for q in previous}
    passage_ids = {p["passage_id"] for p in frozen_passages}
    if passage_ids & set(lookup) or len({p["text"] for p in passages}) != len(passages):
        raise ValueError("Duplicate or colliding passage")
    _validate(passages, lookup, fresh_questions, FRESH_COUNTS, ids, seen, reject_question_echo=True)
    return passages, fresh_questions


if __name__ == "__main__":
    passages, questions = dataset()
    print(len(passages), "frozen passages,", len(questions), "questions,", COUNTS)
    passages, questions = teacher_plan_dataset()
    print(len(passages), "teacher-plan passages,", len(questions), "questions,", FRESH_COUNTS)
