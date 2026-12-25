import unittest

from deng.diff import diff_words, format_clock, format_take


class DiffAndFormatTests(unittest.TestCase):
    def test_identical_text_has_zero_changes(self):
        result = diff_words("دەباشە بڕۆ برا", "دەباشە بڕۆ برا")
        self.assertEqual(result.changes, 0)
        self.assertEqual(result.removed, [])
        self.assertEqual(result.added, [])

    def test_counts_word_replacements_in_sorani(self):
        result = diff_words("دەم ئەسر بڕۆ برا", "دەباشە بڕۆ برا")
        self.assertEqual(result.changes, 2)
        self.assertEqual(result.removed, ["دەم", "ئەسر"])
        self.assertEqual(result.added, ["دەباشە"])

    def test_caps_display_samples_while_counting_full_total(self):
        before = " ".join(f"w{i}" for i in range(20))
        after = " ".join(f"x{i}" for i in range(20))
        result = diff_words(before, after, sample_limit=5)
        self.assertEqual(result.changes, 20)
        self.assertEqual(len(result.removed), 5)
        self.assertEqual(len(result.added), 5)

    def test_formats_clock_and_take_id(self):
        self.assertEqual(format_clock(0.0), "0:00.0")
        self.assertEqual(format_clock(4.8), "0:04.8")
        self.assertEqual(format_clock(72.34), "1:12.3")
        self.assertEqual(format_clock(-3.0), "0:00.0")
        self.assertEqual(format_take(0), "0000")
        self.assertEqual(format_take(12), "0012")
        self.assertEqual(format_take(-1), "0000")


if __name__ == "__main__":
    unittest.main()
