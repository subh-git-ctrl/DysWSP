"""Exercise the formal exposure gate without model inference."""
from types import SimpleNamespace
import unittest

from dystopian_wsp.formal import exposure_audit


class ExposureAuditTests(unittest.TestCase):
    def setUp(self):
        self.dataset = SimpleNamespace(prompts=[
            SimpleNamespace(prompt_id="dev-1", family_id="exposed", text="development only"),
            SimpleNamespace(prompt_id="held-1", family_id="held", text="Fresh text."),
        ])
        self.splits = {"development": ["dev-1"], "held_out": ["held-1"]}

    def audit(self, family, text):
        return exposure_audit(self.dataset, self.splits, {"exposure_records": {"phase": {
            "prompts": [{"family_id": family, "text": text}],
        }}})

    def test_allows_development_exposure_and_counts_holdout(self):
        report = self.audit("exposed", "development only")
        self.assertEqual(report["held_out_cases"], 1)
        self.assertEqual(report["family_overlap"], [])
        self.assertEqual(report["normalized_text_overlap"], [])

    def test_rejects_family_overlap_even_with_different_text(self):
        with self.assertRaisesRegex(ValueError, "overlap prior development"):
            self.audit("held", "unrelated text")

    def test_rejects_case_and_whitespace_normalized_text_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap prior development"):
            self.audit("exposed", "  FRESH\n  TEXT.  ")
