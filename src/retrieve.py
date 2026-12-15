"""Rank Khmer passages and check the supporting evidence in the pilot."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("bge", "bge-ollama", "hybrid", "hybrid-rerank", "lexical")


def ollama_vectors(texts, batch_size=8):
    """Embed locally without transmitting passages to a remote service."""
    import numpy as np

    rows = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        request = Request(
            "http://127.0.0.1:11434/api/embed",
            data=json.dumps({"model": "bge-m3", "input": batch, "truncate": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=180) as response:
            vectors = json.load(response)["embeddings"]
        if len(vectors) != len(batch):
            raise ValueError("Ollama returned an incomplete embedding batch")
        rows.extend(vectors)
    matrix = np.asarray(rows, dtype=np.float32)
    if matrix.shape != (len(texts), 1024) or not np.isfinite(matrix).all():
        raise ValueError("Expected finite 1024-dimensional BGE-M3 embeddings")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("BGE-M3 returned a zero vector")
    return matrix / norms


def passage_vectors(texts, cache_dir=None):
    """Reuse a passage matrix only for the same ordered texts and installed model."""
    import numpy as np

    with urlopen("http://127.0.0.1:11434/api/tags", timeout=15) as response:
        models = json.load(response)["models"]
    digest = next((m["digest"] for m in models if m["name"] in ("bge-m3:latest", "bge-m3")), None)
    if not digest:
        raise ValueError("Install the local embedding model with 'ollama pull bge-m3'.")
    key = hashlib.sha256(json.dumps([digest, texts]).encode()).hexdigest()
    folder = cache_dir or ROOT / "data/processed/bge-m3"
    path = folder / f"{key}.npy"
    if path.exists():
        matrix = np.load(path, allow_pickle=False)
        if matrix.shape == (len(texts), 1024) and np.allclose(np.linalg.norm(matrix, axis=1), 1):
            return matrix
    matrix = ollama_vectors(texts)
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        np.save(temp, matrix, allow_pickle=False)
    Path(temp.name).replace(path)
    return matrix


def fuse_rankings(lexical, dense):
    """Average per-query min-max normalized lexical and dense scores."""
    def normalized(results):
        scores = [score for _, score in results]
        low, high = min(scores), max(scores)
        if high == low:
            return [0.0] * len(scores)
        return [(score - low) / (high - low) for score in scores]

    dense_scores = {passage["passage_id"]: score for passage, score in dense}
    lexical_ids = {passage["passage_id"] for passage, _ in lexical}
    if (
        len(dense_scores) != len(dense)
        or len(lexical_ids) != len(lexical)
        or set(dense_scores) != lexical_ids
    ):
        raise ValueError("Rankings have different passage IDs")
    dense_normalized = dict(zip(dense_scores, normalized(dense)))
    fused = [
        (
            passage,
            0.5 * lexical_score + 0.5 * dense_normalized[passage["passage_id"]],
            lexical_score,
            dense_scores[passage["passage_id"]],
        )
        for (passage, _), lexical_score in zip(lexical, normalized(lexical))
    ]
    fused.sort(key=lambda row: (-row[1], -row[2], -row[3]))
    return [(passage, score) for passage, score, _, _ in fused]


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


def requested_reforms(question):
    """Return distinct numbered reform references in question order."""
    q = unicodedata.normalize("NFC", question).translate(KHMER_DIGITS)
    if "កំណែទម្រង់" not in q:
        return []
    return list(dict.fromkeys(re.findall(
        r"(?:កំណែទម្រង់|និង|នឹង|,|និងកំណែទម្រង់)ទី\s*(\d+)", q
    )))


def select_context(question, ranked, limit):
    """Choose answer passages and resolve explicitly named numbered reforms."""
    ranked = list(ranked)
    if limit < 1:
        return []
    ids = requested_reforms(question)
    if not ids:
        return [passage for passage, _ in ranked[:limit]]
    chosen = []
    for ident in ids[:limit]:
        pattern = re.compile(r"កំណែទម្រង់ទី\s*" + re.escape(ident) + r"(?!\d)")
        match = None
        for passage, _ in ranked:
            if (
                all(passage is not other for other in chosen)
                and pattern.search(
                    unicodedata.normalize("NFC", passage["text"]).translate(KHMER_DIGITS)
                )
            ):
                match = passage
                break
        if match is None:
            return []
        chosen.append(match)
    for passage, _ in ranked:
        if len(chosen) >= limit:
            break
        if all(passage is not other for other in chosen):
            chosen.append(passage)
    return chosen[:limit]


def rank(passages, questions, backend="bge", local_only=False):
    import numpy as np

    texts = [passage["text"] for passage in passages] + questions
    if backend == "bge":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("BAAI/bge-m3", local_files_only=local_only)
        vectors = model.encode(texts, normalize_embeddings=True)
    elif backend == "bge-ollama":
        vectors = np.vstack((passage_vectors(texts[:len(passages)]), ollama_vectors(questions)))
    elif backend == "hybrid-rerank":
        from rerank import rerank

        candidates = rank(passages, questions, "hybrid", local_only)
        return [rerank(q, rows) for q, rows in zip(questions, candidates, strict=True)]
    elif backend == "hybrid":
        lexical = rank(passages, questions, "lexical", local_only)
        dense = rank(passages, questions, "bge-ollama", local_only)
        return [fuse_rankings(a, b) for a, b in zip(lexical, dense, strict=True)]
    elif backend == "lexical":
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.preprocessing import normalize

        counts = []
        for text in texts:
            clean = re.sub(r"[^\w\u1780-\u17ff]", "", unicodedata.normalize("NFC", text))
            counts.append(Counter(clean[i:i + 3] for i in range(len(clean) - 2)))
        vectors = normalize(DictVectorizer().fit_transform(counts)).toarray()
    else:
        raise ValueError(f"Unknown retrieval backend: {backend}")

    scores = vectors[len(passages):] @ vectors[:len(passages)].T
    return [
        [(passages[index], float(row[index])) for index in np.argsort(-row, kind="stable")]
        for row in scores
    ]


def evidence_rank(question, results):
    for position, (passage, _) in enumerate(results, 1):
        if (
            passage["document_id"] == question["document_id"]
            and passage["pdf_page"] == question["pdf_page"]
            and question["supporting_excerpt"] in passage["text"]
        ):
            return position
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=Path, nargs="+", default=[ROOT / "data/pilot/passages.jsonl"])
    parser.add_argument("--questions", type=Path, nargs="+", default=[ROOT / "evaluation/questions.jsonl"])
    parser.add_argument("--question", help="Rank passages for one custom question.")
    parser.add_argument("--backend", choices=BACKENDS, default="bge")
    parser.add_argument("--local-only", action="store_true", help="Use cached BGE-M3 files.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    passages = [record for path in args.passages for record in read_jsonl(path)]
    questions = (
        [{"question": args.question}]
        if args.question is not None
        else [record for path in args.questions for record in read_jsonl(path)]
    )
    if not passages or not questions or any(not item["question"].strip() for item in questions):
        parser.error("Provide at least one passage and one nonblank question.")

    try:
        rankings = rank(passages, [item["question"] for item in questions], args.backend, args.local_only)
    except (ImportError, OSError, ValueError, KeyError) as error:
        print(f"Could not load {args.backend} retrieval: {error}", file=sys.stderr)
        return 1

    answerable_ranks = []
    for item, results in zip(questions, rankings):
        print(f"\n{item['question']}")
        for position, (passage, score) in enumerate(results[:args.top_k], 1):
            print(f"  {position}. {score:.4f} | {passage['document_title']} | PDF page {passage['pdf_page']}")
            print(f"     {passage['text']}")
        if item.get("answerable"):
            position = evidence_rank(item, results)
            answerable_ranks.append(position)
            print(f"  Verified evidence rank: {position or 'missing'}")
        elif item.get("answerable") is False:
            print("  Unanswerable pilot question. Abstention is evaluated during answer generation.")
    if answerable_ranks:
        total = len(answerable_ranks)
        hits = sum(position == 1 for position in answerable_ranks)
        mrr = sum(1 / position for position in answerable_ranks if position) / total
        print(f"\nHit@1: {hits}/{total} | MRR: {mrr:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
