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
NUMBER_RE = re.compile(r"[0-9]{1,3}(?:[ ,.\u00a0\u202f][0-9]{3})+(?![0-9])(?:[,.][0-9]+)?|[0-9]+(?:[,.][0-9]+)?")
NUMERIC_CUES = ("ប៉ុន្មាន", "ចំនួន", "ភាគរយ")
NUMERIC_RETRY = (
    "Check whether the cited passage directly states the requested quantity and unit. If not, set answerable to false. Otherwise, "
    "Answer with that number and cite the passage that states it."
)
UNSUPPORTED_RETRY = (
    "The previous answer used a number that does not appear in the passages. "
    "Answer again using only numbers copied exactly from the passages, or set answerable to false."
)
RANGE_RETRY = (
    "The question asks for a range. Include both the starting and ending values from the passage."
)


def numeric_tokens(text, percentages=False):
    """Parse Khmer grouping and decimal separators without losing decimal places."""
    text = unicodedata.normalize("NFC", text).translate(KHMER_DIGITS).replace("\u200b", "")
    for match in NUMBER_RE.finditer(text):
        if percentages and not re.match(r"\s*(?:ភាគរយ|%)", text[match.end():]):
            continue
        token = re.sub(r"\s", "", match.group())
        # The corpus uses three-digit groups for thousands and shorter decimal fractions.
        token = re.sub(r"[,.](?=[0-9]{3}(?:[,.]|$))", "", token)
        yield token.replace(",", ".")


def numbers(text):
    return set(numeric_tokens(text))


def asks_for_range(question):
    return bool(re.search(r"ពី\s*ប៉ុន្មាន.*(?:មក|ទៅ|ដល់).*ប៉ុន្មាន", question))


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


def numeric_issue(question, answer, citations):
    texts = [source["text"] for source in citations]
    values = numbers(answer)
    if values - set().union(*(numbers(text) for text in texts)):
        return UNSUPPORTED_RETRY
    if not asks_for_number(question):
        return None
    if not values or "ប៉ុន្មាន" in answer:
        return NUMERIC_RETRY
    if "ភាគរយ" in question or "%" in question:
        rates = list(numeric_tokens(answer, percentages=True))
        if asks_for_range(question) and len(rates) < 2:
            return RANGE_RETRY
        if not rates or not any(
            rates == source[i:i + len(rates)]
            for text in texts
            for source in [list(numeric_tokens(text, percentages=True))]
            for i in range(len(source))
        ):
            return UNSUPPORTED_RETRY
    elif asks_for_range(question) and len(values) < 2:
        return RANGE_RETRY
    return None


def percentage_sentence(question, passages):
    """Use a unique source sentence when the question names its subject verbatim."""
    if "ប៉ុន្មានភាគរយ" not in question:
        return None
    prefix = normalize(question).removeprefix("តើ").split("ប៉ុន្មានភាគរយ")[0]
    subject = prefix.split("បាន")[0]
    if len(subject) < 10:
        return None
    matches = []
    for passage in passages:
        for sentence in re.findall(r"[^។\n]+។", passage["text"]):
            if not normalize(sentence).startswith(subject) or not numbers(question) <= numbers(sentence):
                continue
            if len(list(numeric_tokens(sentence, percentages=True))) != (2 if asks_for_range(question) else 1):
                continue
            if not asks_for_range(question):
                tail = normalize(question).split("ប៉ុន្មានភាគរយ")[-1]
                if not tail or tail not in normalize(sentence):
                    continue
            elif any(word in question and word not in sentence for word in ("កើន", "ថយ")):
                continue
            matches.append((sentence.strip(), [passage]))
    return matches[0] if len(matches) == 1 else None


def generate(model, question, passages):
    passages = matching_money_passages(question, passages)
    if not passages:
        return ABSTAIN, []
    direct = direct_headcount(question, passages) or percentage_sentence(question, passages)
    if direct and not numeric_issue(question, *direct):
        return direct
    evidence = {passage["passage_id"]: passage for passage in passages}
    numeric = asks_for_number(question) and any(numbers(p["text"]) for p in passages)
    instruction = ""
    for _ in range(2):
        parsed = parse_result(ask_model(model, question, evidence, instruction), evidence, question)
        if parsed:
            instruction = numeric_issue(question, *parsed)
            if not instruction:
                return parsed
        elif numeric:
            instruction = NUMERIC_RETRY
        else:
            break
    if numeric:
        fallback = extract_answer(model, question, passages)
        if fallback and not numeric_issue(question, *fallback):
            return fallback
    return ABSTAIN, []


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
