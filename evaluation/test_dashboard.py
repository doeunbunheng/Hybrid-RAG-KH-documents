"""Smoke tests for the saved-results evaluation dashboard."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

DASHBOARD = str(Path(__file__).with_name("dashboard.py"))


class DashboardTests(unittest.TestCase):
    def test_dashboard_loads_and_reviews_question(self):
        app = AppTest.from_file(DASHBOARD, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, [item.value for item in app.exception])
        self.assertEqual([title.value for title in app.title], ["Khmer education policy RAG evaluation"])
        self.assertEqual(len(app.selectbox[0].options), 50)
        self.assertGreaterEqual(len(app.get("vega_lite_chart")), 3)

        app.selectbox(key="review-question").select("final-038").run()
        self.assertEqual(len(app.exception), 0, [item.value for item in app.exception])
        self.assertEqual(app.selectbox(key="review-question").value, "final-038")

        app.selectbox(key="review-question").select("final-041").run()
        self.assertEqual(len(app.exception), 0, [item.value for item in app.exception])
        self.assertEqual(app.selectbox(key="review-question").value, "final-041")


if __name__ == "__main__":
    unittest.main()
