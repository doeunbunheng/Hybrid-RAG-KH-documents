"""Offline checks for the independent teacher-plan split and saved report."""

import json
import unittest

from compare import answer_metrics, fingerprint, retrieval_metrics
from validate_dataset import FRESH_COUNTS, HERE, dataset, teacher_plan_dataset


class TeacherPlanTests(unittest.TestCase):
    def test_fresh_split_and_separation(self):
        passages, questions = teacher_plan_dataset()
        self.assertEqual((len(passages), len(questions)), (16, 20))
        self.assertEqual(sum(len(q["evidence"]) for q in questions), 19)
        self.assertEqual(sum(q["question_type"] == "unanswerable" for q in questions), 3)
        self.assertEqual(sum(q["question_type"] == "multi-evidence" for q in questions), 2)
        frozen_passages, frozen_questions = dataset()
        self.assertFalse({p["passage_id"] for p in passages}
                         & {p["passage_id"] for p in frozen_passages})
        self.assertFalse({q["question_id"] for q in questions}
                         & {q["question_id"] for q in frozen_questions})
        self.assertFalse({q["question"] for q in questions}
                         & {q["question"] for q in frozen_questions})

    def test_saved_report_matches_split(self):
        passages, questions = teacher_plan_dataset()
        report = json.loads((HERE / "results/teacher-plan-fresh.json").read_text(encoding="utf8"))
        self.assertEqual(report["questions_sha256"], fingerprint(questions))
        self.assertEqual(report["corpus_sha256"], fingerprint(passages))
        self.assertEqual(report["question_ids"], [q["question_id"] for q in questions])
        self.assertEqual(report["passages"], len(passages))
        self.assertEqual(set(report["retrieval"]),
                         {"lexical", "bge-ollama", "hybrid", "hybrid-rerank"})
        for run in report["retrieval"].values():
            self.assertEqual(run["metrics"], retrieval_metrics(questions, run["ranked_ids"]))
        self.assertIn("extract-hybrid-gemma4-e2b", report["generation"])
        for run in report["generation"].values():
            self.assertEqual(run["metrics"], answer_metrics(questions, run["outputs"], True))


if __name__ == "__main__":
    unittest.main()
