import unittest

from server.text import clean_transcript


class TranscriptTextTests(unittest.TestCase):
    def test_cleans_dev_terms_and_whitespace(self):
        self.assertEqual(
            clean_transcript("  ئەی پی ئای\nو کۆمیت بکە  "),
            "API و commit بکە",
        )

    def test_preserves_sorani_words(self):
        self.assertEqual(clean_transcript("دەنگوباست چۆنە؟"), "دەنگوباست چۆنە؟")

    def test_normalizes_arabic_keyboard_heh(self):
        self.assertEqual(clean_transcript("هەموو باشه"), "ھەموو باشە")


if __name__ == "__main__":
    unittest.main()
