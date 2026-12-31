import unittest

from reviewlens.text_cleaning import clean_text


class TextCleaningTests(unittest.TestCase):
    def test_removes_html_and_normalizes_case(self):
        self.assertEqual(clean_text("<b>GREAT</b> movie!"), "great movie")

    def test_decodes_html_entities(self):
        self.assertEqual(clean_text("Tom &amp; Jerry"), "tom jerry")

    def test_handles_non_string_values(self):
        self.assertEqual(clean_text(None), "")

    def test_collapses_whitespace(self):
        self.assertEqual(clean_text("  very   good  "), "very good")


if __name__ == "__main__":
    unittest.main()
