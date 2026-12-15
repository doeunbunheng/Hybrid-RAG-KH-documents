"""Offline regression checks for Khmer numeric evidence."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import answer


class GroundingTests(unittest.TestCase):
    def test_units_location_and_grade(self):
        self.assertFalse(answer.compatible("តើវគ្គមានប៉ុន្មានថ្ងៃ?", "មាន ៣០ នាក់។"))
        self.assertTrue(answer.compatible("តើវគ្គមានប៉ុន្មានថ្ងៃ?", "មាន ៣ ថ្ងៃ។"))
        self.assertTrue(answer.compatible("តើមានខេត្តចំនួនប៉ុន្មាន?", "ខេត្តចំនួន ៦។"))
        self.assertFalse(answer.compatible("តើខេត្តកំពតមានប៉ុន្មានភាគរយ?", "ទូទាំងប្រទេស ៨ ភាគរយ។"))
        self.assertFalse(answer.compatible("គណិតវិទ្យាថ្នាក់ទី២", "អំណានថ្នាក់ទី២។"))

    @patch("answer.choose_sentence", return_value=0)
    def test_comparison_requires_both_headings(self, choose):
        question = "តើកំណែទម្រង់ទី១ និងទី២ ខុសគ្នាដូចម្តេច?"
        rows = [{"passage_id": str(i), "text": f"កំណែទម្រង់ទី{i}៖ ការអប់រំ"} for i in (10, 2, 1)]
        self.assertEqual(answer.generate("offline", question, rows[:2]), (answer.ABSTAIN, []))
        choose.assert_not_called()
        context = answer.demo_context(question, [(p, 1) for p in rows], 2)
        text, sources = answer.generate("offline", question, context)
        self.assertEqual(sources, [rows[2], rows[1]])
        self.assertEqual(text, f"[1] {rows[2]['text']}\n\n[2] {rows[1]['text']}")

    @patch("answer.urlopen")
    def test_selector_rejects_invalid_indices(self, request):
        import io
        import json
        for value in (0, -1, 2, True, "1", None):
            payload = {"response": json.dumps({"sentence": value})}
            request.return_value = io.BytesIO(json.dumps(payload).encode())
            self.assertIsNone(answer.choose_sentence("offline", "q", ["a"]))

    @classmethod
    def setUpClass(cls):
        cls.questions = {
            row["question_id"]: row
            for row in answer.read_jsonl(answer.ROOT / "evaluation/heldout-questions.jsonl")
        }
        cls.passages = answer.read_jsonl(answer.ROOT / "data/pilot/heldout-ocr-passages.jsonl")

    @patch("answer.ask_model", side_effect=AssertionError("unexpected model call"))
    def test_training_count_keeps_qualifier_and_source(self, model):
        row = self.questions["heldout-001"]
        text, cited = answer.generate("offline", row["question"], self.passages)
        self.assertEqual([p["passage_id"] for p in cited], [row["passage_id"]])
        self.assertIn(text, cited[0]["text"])
        self.assertIn("ជាង ១៤ ០០០ នាក់", text)

    @patch("answer.ask_model", side_effect=AssertionError("unexpected model call"))
    def test_unsupported_budget(self, model):
        question = self.questions["heldout-010"]["question"]
        self.assertEqual(answer.generate("offline", question, self.passages), (answer.ABSTAIN, []))

    def test_currency_and_year_must_coincide(self):
        question = "តើថវិកាឆ្នាំ២០២៤ មានប៉ុន្មានដុល្លារ?"
        rows = [{"text": text} for text in (
            "ឆ្នាំ២០២៤ មាន ៥ រៀល។", "ឆ្នាំ២០២៣ មាន ៥ ដុល្លារ។", "ឆ្នាំ2024 មាន ៥ USD។"
        )]
        self.assertEqual(answer.matching_money_passages(question, rows), rows[2:])

    def test_decimal_and_grouping(self):
        self.assertEqual(answer.numbers("៧,៩ និង ៧៩"), {"7.9", "79"})
        self.assertEqual(answer.numbers("១៤ ០០០ និង 1,441"), {"14000", "1441"})
        self.assertEqual(answer.numbers("៣១,៨៦%"), {"31.86"})

    def test_percentage_sentence_preserves_years(self):
        question = "តើអត្រាគង់វង្សបានកើនឡើងពីប៉ុន្មានភាគរយ ទៅប៉ុន្មានភាគរយ?"
        text = "អត្រាគង់វង្សកើនឡើងពី ១០ ភាគរយ នៅឆ្នាំ២០២០ ដល់ ២០ ភាគរយ នៅឆ្នាំ២០២១។"
        rows = [{"text": text}]
        self.assertEqual(answer.percentage_sentence(question, rows), (text, rows))

    def test_percentage_order_and_years(self):
        question = "តើអត្រាកើនពីប៉ុន្មានភាគរយ ដល់ប៉ុន្មានភាគរយ?"
        sources = [{"text": "ឆ្នាំ២០២០ មាន ១០ ភាគរយ ដល់ ២០ ភាគរយ។"}]
        self.assertIsNone(answer.numeric_issue(question, "១០% ដល់ ២០%", sources))
        for bad in ("ឆ្នាំ២០២០ មាន ១០%", "២០% ដល់ ១០%", "១០% ដល់ ២០២០%"):
            self.assertTrue(answer.numeric_issue(question, bad, sources))

    @patch("answer.extract_answer", return_value=None)
    @patch("answer.ask_model")
    def test_uncited_number_rejected_on_both_attempts(self, model, extract):
        rows = [{"passage_id": "a", "text": "មាន ៥ នាក់។"},
                {"passage_id": "b", "text": "មាន ៨ នាក់។"}]
        model.return_value = {"answerable": True, "answer": "មាន ៨ នាក់។", "citations": ["a"]}
        self.assertEqual(answer.generate_baseline("offline", "តើមានប៉ុន្មាននាក់?", rows), (answer.ABSTAIN, []))
        self.assertEqual(model.call_count, 2)

    def test_ambiguous_and_unrelated_counts(self):
        question = "តើសិស្សានុសិស្សប៉ុន្មាននាក់បានចូលរួមប្រឡង?"
        rows = [{"text": f"សិស្សានុសិស្ស {n} នាក់ បានចូលរួមប្រឡង។"} for n in (20, 30)]
        self.assertIsNone(answer.direct_headcount(question, rows))
        self.assertIsNone(answer.direct_headcount(question.replace("ប្រឡង", "ប្រជុំ"), rows[:1]))


if __name__ == "__main__":
    unittest.main()
