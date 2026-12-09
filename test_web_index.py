"""The Studio page is a single HTML file; these tests guard its shell."""
import pathlib
import unittest

INDEX = pathlib.Path(__file__).with_name("web") / "index.html"
APP_JS = pathlib.Path(__file__).with_name("web") / "app.js"


class StudioPageTests(unittest.TestCase):
    def setUp(self):
        self.page = INDEX.read_text(encoding="utf-8")

    def test_page_has_a_title_and_the_script_files(self):
        self.assertIn("<title>Neural Network Studio</title>", self.page)
        self.assertIn("data.js", self.page)
        self.assertIn("app.js", self.page)

    def test_tabs_are_buttons_with_aria_state(self):
        self.assertEqual(self.page.count('role="tab"'), 4)
        self.assertIn('role="tablist"', self.page)
        self.assertIn('aria-selected="true"', self.page)

    def test_errors_are_announced(self):
        self.assertIn('role="alert"', self.page)
        self.assertIn('aria-live="assertive"', self.page)

    def test_focus_and_reduced_motion_are_handled(self):
        self.assertIn(":focus-visible", self.page)
        self.assertIn("prefers-reduced-motion", self.page)

    def test_tab_script_updates_aria_selected(self):
        self.assertIn("aria-selected", APP_JS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
