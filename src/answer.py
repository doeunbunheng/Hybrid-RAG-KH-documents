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


KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
NUMBER_RE = re.compile(r"[0-9]+(?:[\s,.\u00a0]*[0-9]+)*")
NUMERIC_CUES = ("ប៉ុន្មាន", "ចំនួន", "ភាគរយ")
NUMERIC_RETRY = (
    "The passages state a number that answers this question. Do not set answerable to false. "
    "Answer with that number and cite the passage that states it."
)
UNSUPPORTED_RETRY = (
    "The previous answer used a number that does not appear in the passages. "
    "Answer again using only numbers copied exactly from the passages, or set answerable to false."
)
RANGE_RETRY = (
    "The question asks for a range. Include both the starting and ending values from the passage."
)


def numbers(text):
    text = unicodedata.normalize("NFC", text).translate(KHMER_DIGITS)
    return {re.sub(r"\D", "", token) for token in NUMBER_RE.findall(text)}


def asks_for_range(question):
    return "ប៉ុន្មាន" in question and "ពី" in question and ("មក" in question or "ទៅ" in question)


def asks_for_number(question):
    return any(cue in question for cue in NUMERIC_CUES)


def build_prompt(question, evidence, instruction=""):
    return (
        "Answer the Khmer question using only the facts stated in the passages. "
        "Return JSON with keys answer, citations, and answerable. "
        "Write the answer as one complete Khmer sentence that directly answers the question, "
        "ending with the Khmer full stop ។ Do not simply repeat the question. "
        "For questions that ask for a number, count, percentage, date, or range, copy every relevant "
        "number exactly from the passages. Do not round, reorder, or invent digits. "
        "For a range, include both the starting and ending values and their years if stated. "
        "A passage that states the requested count is sufficient evidence; do not set answerable to "
        "false when the requested number appears in a passage. "
        "If the question asks for an explanation or definition and the passages only name the topic, "
        "or if the passages cannot answer the question, set answerable to false, return an empty answer, "
        "and return empty citations. "
        "Citations must be a list of passage IDs that directly support the answer. "
        + (instruction + " " if instruction else "")
        + "\n"
        + json.dumps({
            "question": question,
            "passages": {key: value["text"] for key, value in evidence.items()},
        }, ensure_ascii=False)
    )


def ask_model(model, question, evidence, instruction=""):
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({
            "model": model, "prompt": build_prompt(question, evidence, instruction),
            "format": "json", "stream": False,
            "options": {"temperature": 0, "num_predict": 512},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        payload = json.load(response)
    try:
        return json.loads(payload["response"])
    except (KeyError, json.JSONDecodeError):
        return None


def ask_text(model, prompt):
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({
            "model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": 0, "num_predict": 256},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        payload = json.load(response)
    return payload.get("response", "").strip()


def extract_answer(model, question, passages):
    prompt = (
        "Copy the shortest complete Khmer sentence from the passages that contains the answer "
        "to the question. Return only that sentence, exactly as written, with no JSON and no extra text.\n"
        + json.dumps({
            "question": question,
            "passages": {passage["passage_id"]: passage["text"] for passage in passages},
        }, ensure_ascii=False)
    )
    quote = ask_text(model, prompt).strip().strip('"“”«»')
    if (
        not quote or not re.search(r"[\u1780-\u17B3]", quote)
        or not numbers(quote) or echoes_question(quote, question)
    ):
        return None
    for passage in passages:
        for candidate in (quote, quote.rstrip("។.!?。 \n")):
            position = passage["text"].find(candidate)
            if not candidate or position == -1:
                continue
            start = max(
                passage["text"].rfind("។", 0, position),
                passage["text"].rfind("\n", 0, position),
            )
            end = passage["text"].find("។", position + len(candidate))
            if end != -1:
                sentence = passage["text"][start + 1:end + 1].strip()
                if len(sentence) <= 500 and not echoes_question(sentence, question):
                    return sentence, [passage]
            return candidate, [passage]
    return None


def parse_result(result, evidence, question):
    if not isinstance(result, dict) or result.get("answerable") is False:
        return None
    answer = result.get("answer")
    citations = result.get("citations")
    if (
        not isinstance(answer, str) or not answer.strip()
        or not isinstance(citations, list) or not citations
        or any(not isinstance(key, str) or key not in evidence for key in citations)
    ):
        return None
    answer = answer.strip()
    if not re.search(r"[\u1780-\u17B3]", answer) or echoes_question(answer, question):
        return None
    return answer, [evidence[key] for key in dict.fromkeys(citations)]


MONEY_UNITS = {
    "ដុល្លារ": r"ដុល្លារ|USD|\$",
    "រៀល": r"រៀល|KHR|៛",
}


def matching_money_passages(question, passages):
    """Require the requested currency and explicit years in the same passage."""
    units = [pattern for pattern in MONEY_UNITS.values() if re.search(pattern, question, re.I)]
    if not units or not asks_for_number(question):
        return passages
    years = re.findall(r"ឆ្នាំ(?:សិក្សា)?\s*([0-9]{4})", question.translate(KHMER_DIGITS))
    return [
        passage for passage in passages
        if all(re.search(pattern, passage["text"], re.I) for pattern in units)
        and set(years) <= numbers(passage["text"])
    ]


def direct_headcount(question, passages):
    """Copy a unique source sentence when the question fills a single count slot."""
    parts = normalize(question).removeprefix("តើ").split("ប៉ុន្មាននាក់")
    if len(parts) != 2 or min(map(len, parts)) < 6 or numbers(question):
        return None
    subject, action = parts
    pattern = re.compile(re.escape(subject) + r"(?:ជាង|ប្រមាណ|ចំនួន)?[០-៩0-9,]+នាក់")
    matches = []
    for passage in passages:
        context = normalize(passage["text"])
        for sentence in re.findall(r"[^។\n]+។", passage["text"]):
            text = normalize(sentence)
            match = pattern.match(text)
            if not match:
                continue
            predicate = text[match.end():].removesuffix("នេះ")
            if len(predicate) >= 6 and action.startswith(predicate):
                detail = action[len(predicate):]
                if detail in context:
                    matches.append((sentence.strip(), [passage]))
    return matches[0] if len(matches) == 1 else None


def generate(model, question, passages):
    passages = matching_money_passages(question, passages)
    if not passages:
        return ABSTAIN, []
    direct = direct_headcount(question, passages)
    if direct:
        return direct
    evidence = {passage["passage_id"]: passage for passage in passages}
    evidence_numbers = set().union(*(numbers(passage["text"]) for passage in passages))
    result = ask_model(model, question, evidence)
    parsed = parse_result(result, evidence, question) if result is not None else None
    if parsed is None:
        if asks_for_number(question) and evidence_numbers:
            result = ask_model(model, question, evidence, NUMERIC_RETRY)
            parsed = parse_result(result, evidence, question) if result is not None else None
        if parsed is None:
            fallback = (
                extract_answer(model, question, passages)
                if asks_for_number(question) and evidence_numbers else None
            )
            if fallback:
                return fallback
            return ABSTAIN, []
        answer, citations = parsed
    else:
        answer, citations = parsed
        answer_numbers = numbers(answer)
        unsupported = answer_numbers - evidence_numbers
        incomplete_range = asks_for_range(question) and len(answer_numbers) < 2
        if unsupported or incomplete_range:
            instruction = UNSUPPORTED_RETRY if unsupported else RANGE_RETRY
            result = ask_model(model, question, evidence, instruction)
            parsed = parse_result(result, evidence, question) if result is not None else None
            if parsed is None:
                fallback = (
                    extract_answer(model, question, passages)
                    if asks_for_number(question) and evidence_numbers else None
                )
                if fallback:
                    return fallback
                return ABSTAIN, []
            answer, citations = parsed
    answer_numbers = numbers(answer)
    if (
        answer_numbers - evidence_numbers
        or (asks_for_range(question) and len(answer_numbers) < 2)
    ):
        fallback = (
            extract_answer(model, question, passages)
            if asks_for_number(question) and evidence_numbers else None
        )
        if fallback:
            return fallback
        return ABSTAIN, []
    return answer, citations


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
