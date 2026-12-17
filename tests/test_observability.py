import unittest
from types import SimpleNamespace

from src.llm_utils import response_text


class ResponseTextTests(unittest.TestCase):
    def test_returns_plain_text_unchanged(self):
        self.assertEqual(response_text("Recommendation"), "Recommendation")

    def test_extracts_text_from_message(self):
        message = SimpleNamespace(content="Recommendation")
        self.assertEqual(response_text(message), "Recommendation")

    def test_joins_text_content_blocks(self):
        message = SimpleNamespace(content=[
            {"type": "text", "text": "Good "},
            {"type": "text", "text": "recommendation"},
        ])
        self.assertEqual(response_text(message), "Good recommendation")


if __name__ == "__main__":
    unittest.main()
