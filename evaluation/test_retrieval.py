"""Offline checks for cosine ranking, local vector reuse and retrieval scoring."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from retrieval import summarize
import retrieve


def response(payload):
    return io.BytesIO(json.dumps(payload).encode())


class RetrievalTests(unittest.TestCase):
    @patch("retrieve.urlopen")
    def test_batched_normalization(self, api):
        api.side_effect = [response({"embeddings": [[v] + [0] * 1023]}) for v in (3, -2)]
        vectors = retrieve.ollama_vectors(["first", "second"], batch_size=1)
        np.testing.assert_allclose(vectors[:, 0], [1, -1])

    @patch("retrieve.urlopen")
    def test_invalid_embedding(self, api):
        for rows in ([], [[1]], [[0] * 1024], [[float("nan")] * 1024]):
            api.return_value = response({"embeddings": rows})
            with self.assertRaises(ValueError):
                retrieve.ollama_vectors(["x"])

    @patch("retrieve.ollama_vectors")
    @patch("retrieve.urlopen")
    def test_cache_tracks_order_and_model(self, api, encode):
        api.side_effect = [
            response({"models": [{"name": "bge-m3:latest", "digest": digest}]})
            for digest in ("a", "a", "a", "b")
        ]
        encode.return_value = np.eye(2, 1024, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            for texts in (["a", "b"], ["a", "b"], ["b", "a"], ["b", "a"]):
                retrieve.passage_vectors(texts, Path(directory))
        self.assertEqual(encode.call_count, 3)

    @patch("retrieve.ollama_vectors", return_value=np.array([[0, 1]]))
    @patch("retrieve.passage_vectors", return_value=np.array([[1, 0], [0, 1], [1, 0]]))
    def test_ranking_and_stable_ties(self, passages, questions):
        rows = [{"text": t} for t in "abc"]
        results = retrieve.rank(rows, ["q"], "bge-ollama")[0]
        self.assertEqual([p["text"] for p, _ in results], ["b", "a", "c"])

    def test_hybrid_fusion_balances_both_rankings(self):
        rows = [{"passage_id": text, "text": text} for text in "abc"]
        lexical = [(rows[0], 1.0), (rows[1], 0.9), (rows[2], 0.0)]
        dense = [(rows[1], 0.9), (rows[2], 1.0), (rows[0], 0.0)]
        fused = retrieve.fuse_rankings(lexical, dense)
        self.assertEqual([p["passage_id"] for p, _ in fused], ["b", "a", "c"])
        self.assertAlmostEqual(fused[0][1], 0.9)

    def test_hybrid_fusion_breaks_ties_with_lexical_order(self):
        rows = [{"passage_id": text, "text": text} for text in "ab"]
        fused = retrieve.fuse_rankings(
            [(rows[0], 1.0), (rows[1], 0.0)],
            [(rows[1], 1.0), (rows[0], 0.0)],
        )
        self.assertEqual([p["passage_id"] for p, _ in fused], ["a", "b"])

    def test_context_resolves_requested_reforms(self):
        rows = [
            {"passage_id": "other", "text": "អត្ថបទផ្សេង។"},
            {"passage_id": "reform-10", "text": "កំណែទម្រង់ទី១០៖ ការវាយតម្លៃ។"},
            {"passage_id": "reform-11", "text": "កំណែទម្រង់ទី១១៖ កីឡា។"},
        ]
        ranked = [(row, 1.0) for row in rows]
        question = "តើកំណែទម្រង់ទី១០ និងទី១១ ខុសគ្នាត្រង់ណា?"
        self.assertEqual(retrieve.select_context(question, ranked, 2), rows[1:])
        self.assertEqual(retrieve.select_context(question, ranked[0:2], 2), [])
        self.assertEqual(retrieve.select_context("តើមានអ្វី?", ranked, 1), rows[:1])
        self.assertEqual(retrieve.select_context(question, ranked, 3), rows[1:] + rows[:1])

    def test_missing_evidence_and_unanswerable(self):
        q = dict(answerable=True, question_id="q", document_id="a", pdf_page=1, supporting_excerpt="b")
        results = [(dict(document_id="a", pdf_page=1, text=t, passage_id=t), 1) for t in "ab"]
        metrics = summarize([(q, results), (q, []), ({"answerable": False}, [])])["metrics"]
        self.assertEqual(metrics["answerable"], 2)
        self.assertEqual(metrics["hit_at_5_count"], 1)
        self.assertEqual(metrics["mrr"], 0.25)


if __name__ == "__main__":
    unittest.main()
