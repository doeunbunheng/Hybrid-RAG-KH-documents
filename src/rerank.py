"""Local BGE cross-encoder. Run this file once to install the pinned weights."""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np

MODEL = "onnx-community/bge-reranker-v2-m3-ONNX"
REVISION = "6f5ff65298512715a1e669753bc754d2bc8f367b"
FOLDER = Path(__file__).resolve().parents[1] / "data/processed/bge-reranker"
FILES = {
    "tokenizer.json": "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
    "onnx/model_int8.onnx": "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
}


def verify(download=False):
    for name, digest in FILES.items():
        path = FOLDER / Path(name).name
        if not path.exists() and download:
            FOLDER.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=180) as response, tmp.open("wb") as stream:
                copyfileobj(response, stream)
            with tmp.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {name}")
            tmp.replace(path)
        if not path.exists():
            raise FileNotFoundError("Run python src/rerank.py to download the BGE reranker")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {path}")


@lru_cache(maxsize=1)
def load():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    verify()
    tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(FOLDER / "model_int8.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def rerank(question, rows, depth=5):
    """Rescore the shortlist only. Tail scores remain first-stage scores."""
    if depth < 1:
        raise ValueError("depth must be positive")
    if not rows:
        return []
    tokenizer, session = load()
    candidates = rows[:depth]
    pairs = tokenizer.encode_batch([(question, p["text"]) for p, _ in candidates])
    inputs = {"input_ids": np.array([x.ids for x in pairs], dtype=np.int64),
              "attention_mask": np.array([x.attention_mask for x in pairs], dtype=np.int64)}
    scores = session.run(["logits"], inputs)[0].reshape(-1)
    if len(scores) != len(candidates) or not np.isfinite(scores).all():
        raise ValueError("Invalid reranker scores")
    ranked = [(p, float(score)) for (p, _), score in zip(candidates, scores, strict=True)]
    return sorted(ranked, key=lambda row: -row[1]) + rows[depth:]


if __name__ == "__main__":
    verify(download=True)
    print("BGE reranker files verified.")
