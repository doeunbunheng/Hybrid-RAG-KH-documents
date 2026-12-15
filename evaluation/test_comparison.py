"""Offline tests for the 50-question benchmark and reranker."""

import unittest
from unittest.mock import patch
import numpy as np

from compare import answer_metrics, char_f1, retrieval_metrics
from rerank import rerank
from validate_dataset import dataset, key
from answer import ABSTAIN


class ComparisonTests(unittest.TestCase):
    def test_abstention_punctuation(self):
        self.assertEqual(key(ABSTAIN), key(ABSTAIN.rstrip("។") + "。"))

    def test_labels(self):
        passages, questions = dataset()
        self.assertEqual((len(passages), len(questions)), (24, 50))
        self.assertEqual(sum(len(q["evidence"]) for q in questions), 46)

    def test_multi_target_recall(self):
        questions = [{"evidence": [{"passage_id": "a"}, {"passage_id": "b"}]}, {"evidence": []}]
        scores = retrieval_metrics(questions, [list("acdefb"), []])
        self.assertEqual(scores["hit@5"], 1)
        self.assertEqual(scores["recall@5"], .5)
        self.assertEqual(scores["all_evidence@2"], 0)
        self.assertAlmostEqual(scores["ndcg@5"], .61315, places=5)

    @patch("rerank.load")
    def test_shortlist_limits_and_ties(self, load):
        tokenizer, session = load.return_value.tokenizer, load.return_value.session
        load.return_value = tokenizer, session
        tokenizer.encode_batch.return_value = []
        session.run.return_value = [np.array([[1], [3], [3]])]
        rows = [({"text": t}, 0) for t in "abcd"]
        result = rerank("q", rows, depth=3)
        self.assertEqual([p["text"] for p, _ in result], list("bcad"))
        self.assertEqual(result[-1], rows[-1])
        session.run.return_value = [np.array([[np.nan]])]
        with self.assertRaises(ValueError):
            rerank("q", rows, depth=1)

    def test_partial_citation(self):
        _, qs = dataset()
        q = qs[34]
        out = dict(answer=q["reference_answer"], citations=[q["evidence"][0]["passage_id"]],
                   abstained=False, seconds=1)
        scores = answer_metrics([q], [out], True)
        self.assertEqual(scores["all_gold_cited"], 0)
        self.assertEqual(scores["char_f1"], 1)
        self.assertEqual(char_f1("ក ខ។", "កខ"), 1)


if __name__ == "__main__":
    unittest.main()
