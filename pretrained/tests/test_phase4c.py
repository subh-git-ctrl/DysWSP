from collections import Counter
import unittest

import torch

from dystopian_wsp.discovery.phase4c import (
    LABELS, contrast_groups, encode_candidate, fixed_text_audit, panel, perturbation,
)


class ProspectiveProtocolTests(unittest.TestCase):
    def test_every_role_balances_correct_option_position(self):
        rows = panel()
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({row["prompt_id"] for row in rows}), 32)
        for role in ("source", "supported", "withheld", "variant"):
            members = [row for row in rows if row["role"] == role]
            self.assertEqual(Counter(r["options"].index(r["expected"]) for r in members),
                             {0: 2, 1: 2, 2: 2, 3: 2})
            self.assertTrue(all(set(r["options"]) == set(LABELS) for r in members))

    def test_control_gate_requires_two_passes_and_repeated_failure(self):
        rows = panel()[:4]
        values = (("blue", False), ("red", True), ("unknown", True), ("blue", False))
        scores = {r["prompt_id"]: {"answer": answer, "passed": passed}
                  for r, (answer, passed) in zip(rows, values)}
        self.assertTrue(contrast_groups(rows, scores)[0]["eligible"])
        scores[rows[2]["prompt_id"]]["passed"] = None
        self.assertFalse(contrast_groups(rows, scores)[0]["eligible"])
        self.assertEqual(fixed_text_audit(rows, scores)["0"]["signature"], "blue")
        scores[rows[3]["prompt_id"]]["answer"] = "unknown"
        self.assertIsNone(fixed_text_audit(rows, scores)["0"]["signature"])

    def test_boundary_validation_keeps_multitoken_candidate(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "PROMPT:" if add_generation_prompt else "PROMPT:" + messages[-1]["content"] + "<END>"

            def encode(self, text, add_special_tokens=False):
                return [1, 2] if text == "PROMPT:" else [1, 2, 3, 4]

        tok = Tokenizer()
        self.assertEqual(encode_candidate(tok, [{"role": "user", "content": "question"}], "A"),
                         ([1, 2], [3, 4]))
        tok.encode = lambda text, **_: [1, 2] if text == "PROMPT:" else [1, 9, 3]
        with self.assertRaisesRegex(ValueError, "unstable token boundary"):
            encode_candidate(tok, [], "A")

    def test_attenuation_has_nonzero_bounded_realized_norm(self):
        weight = torch.ones(4, 4)
        cfg = {"maximum_absolute_l2": 0.02, "maximum_relative_l2": 0.01}
        delta = perturbation(weight, cfg)
        self.assertGreater(delta.norm().item(), 0)
        self.assertLessEqual(delta.norm().item(), 0.02)
        self.assertTrue(torch.equal(weight, torch.ones_like(weight)))
