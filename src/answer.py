"""Generate Khmer answers from retrieved passages using a local Ollama model."""

import argparse
import json
import re
import unicodedata
from urllib.request import Request, urlopen

from retrieve import ROOT, rank, read_jsonl


ABSTAIN = "រកមិនឃើញភស្តុតាងគ្រប់គ្រាន់ក្នុងឯកសារដើម្បីឆ្លើយសំណួរនេះទេ។"


def normalize(text):
    return re.sub(
        r"[\s\u200b\u200c\u200d\ufeff។.!?]",
        "",
        unicodedata.normalize("NFC", text),
    )


def echoes_question(answer, question):
    normalized = normalize(answer)
    return len(normalized) >= 3 and normalized in normalize(question)


def generate(model, question, passages):
    evidence = {passage["passage_id"]: passage for passage in passages}
    prompt = (
        "Answer the Khmer question using only the facts stated in the passages. "
        "Return JSON with keys answer, citations, and answerable. "
        "Write the answer as one complete Khmer sentence that directly answers the question, "
        "ending with the Khmer full stop ។ Do not simply repeat the question. "
        "If the question asks for an explanation or definition and the passages only name the topic, "
        "or if the passages cannot answer the question, set answerable to false, return an empty answer, "
        "and return empty citations. "
        "Citations must be a list of passage IDs that directly support the answer.\n"
        + json.dumps({
            "question": question,
            "passages": {key: value["text"] for key, value in evidence.items()},
        }, ensure_ascii=False)
    )
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({
            "model": model, "prompt": prompt, "format": "json",
            "stream": False, "options": {"temperature": 0, "num_predict": 512},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        payload = json.load(response)
    try:
        result = json.loads(payload["response"])
    except (KeyError, json.JSONDecodeError):
        return ABSTAIN, []
    if not isinstance(result, dict) or result.get("answerable") is False:
        return ABSTAIN, []
    answer = result.get("answer")
    citations = result.get("citations")
    if (
        not isinstance(answer, str) or not answer.strip()
        or not isinstance(citations, list) or not citations
        or any(not isinstance(key, str) or key not in evidence for key in citations)
    ):
        return ABSTAIN, []
    answer = answer.strip()
    if not re.search(r"[\u1780-\u17B3]", answer) or echoes_question(answer, question):
        return ABSTAIN, []
    return answer, [evidence[key] for key in dict.fromkeys(citations)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--question", help="Answer one Khmer question.")
    inputs.add_argument("--pilot", action="store_true", help="Run all five pilot questions.")
    parser.add_argument("--backend", choices=("bge", "lexical"), default="lexical")
    parser.add_argument("--model", default="qwen2.5:3b")
    args = parser.parse_args()
    question = args.question
    if not args.pilot and question is None:
        question = input("Khmer question: ")
    if not args.pilot and not question.strip():
        parser.error("Enter a nonblank Khmer question.")
    questions = (
        [item["question"] for item in read_jsonl(ROOT / "evaluation/questions.jsonl")]
        if args.pilot else [question]
    )
    passages = read_jsonl(ROOT / "data/pilot/passages.jsonl")
    try:
        rankings = rank(passages, questions, args.backend)
        for question, results in zip(questions, rankings):
            answer, sources = generate(args.model, question, [passage for passage, _ in results[:3]])
            print(f"\n{question}\n{answer}", flush=True)
            for passage in sources:
                print(f"- {passage['document_title']}, PDF page {passage['pdf_page']}")
                print(f"  {passage['text']}\n  {passage['source_url']}")
    except (ImportError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not generate a pilot answer: {error}\n")


if __name__ == "__main__":
    main()
