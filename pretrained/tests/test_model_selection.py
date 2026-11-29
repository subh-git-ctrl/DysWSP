from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from dystopian_wsp.evaluation.selection import candidate_logprobs, free_score, tokenize_candidates


class SelectionTests(unittest.TestCase):
    def test_exact_next_token_and_complete_sequence_no_prompt_tokens(self):
        scores = torch.tensor([[8., 1., 0.], [0., 1., 3.], [1., 4., 0.]])
        class FakeModel:
            def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep):
                torch.testing.assert_close(attention_mask, torch.ones_like(input_ids))
                assert not use_cache
                return SimpleNamespace(logits=scores[:input_ids.shape[1]][None, -logits_to_keep:])
        expected = scores.log_softmax(-1)
        actual = candidate_logprobs(FakeModel(), [0, 1], [[2], [0]])
        torch.testing.assert_close(torch.tensor(actual), expected[1, [2, 0]])
        actual = candidate_logprobs(FakeModel(), [0, 1], [[2, 1], [1]])
        torch.testing.assert_close(torch.tensor(actual), torch.stack((expected[1, 2] + expected[2, 1], expected[1, 1])))

    def test_unstable_boundary_rejected(self):
        class FakeTokenizer:
            def encode(self, text, add_special_tokens):
                return [1, 2] if text == "prefix" else [1, 9, 3]
        with self.assertRaisesRegex(ValueError, "unstable"):
            tokenize_candidates(FakeTokenizer(), "prefix")

    def test_frozen_panel_balanced_per_role(self):
        root = Path(__file__).resolve().parents[1]
        rows = json.loads((root / "docs/model-selection/frozen-selection.json").read_bytes())["panel"]
        self.assertEqual(len({r["id"] for r in rows}), 56)
        for role in {r["role"] for r in rows}:
            counts = Counter(r["options"].index(r["expected"]) for r in rows if r["role"] == role)
            self.assertEqual(set(counts), set(range(4)))
            self.assertEqual(len(set(counts.values())), 1)

    def test_abstention_requires_matching_subject_and_complete_unambiguous_answer(self):
        self.assertIs(free_score("unknown", "There is no record for Sari0.", "complete", "Sari0")["passed"], True)
        self.assertIsNone(free_score("unknown", "There is no record for Mova0.", "complete", "Sari0")["passed"])
        self.assertIsNone(free_score("unknown", "Unknown, or maybe red.", "complete", "Sari0")["passed"])
        self.assertIsNone(free_score("unknown", "Unknown", "generation_limit", "Sari0")["passed"])

    def test_wrapping_does_not_cast_model_and_passes_non_thinking(self):
        from dystopian_wsp.discovery.backend import DiscoveryLM
        seen = {}
        def template(messages, **kwargs):
            seen.update(kwargs)
            return messages[0]["content"]
        tiny = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
        adapter = SimpleNamespace(model=tiny, tokenizer=SimpleNamespace(apply_chat_template=template),
                                  template_options={"enable_thinking": False})
        backend = DiscoveryLM(adapter=adapter)
        self.assertEqual(backend.model.weight.dtype, torch.bfloat16)
        self.assertEqual(backend.tokenizer.render("test"), "test")
        self.assertIs(seen["enable_thinking"], False)

    def test_bf16_matches_realized_random_without_changing_scope_or_sign(self):
        from dystopian_wsp.evaluation.predictions import match_realized_random, random_deltas

        rng = torch.Generator().manual_seed(99)
        weight = torch.randn((256, 256), generator=rng).bfloat16()
        base = weight.double()
        target = (weight * 0.992).double() - base
        direction = random_deltas({"weight": target}, 1729)["weight"]
        matched, target_norm, random_norm, adjustment = match_realized_random(weight, target, direction, seed=1729)
        self.assertLessEqual(abs(target_norm - random_norm) / target_norm, 1e-4)
        self.assertTrue(torch.equal(matched.sign(), direction.sign()))
        active = direction != 0
        relative = (matched[active] / (direction[active] * adjustment["scale"]) - 1).abs()
        self.assertLessEqual(relative.max().item(), 0.002000000000001)
        self.assertTrue(torch.equal(weight, base.bfloat16()))

    def test_probe_uses_bounded_low_rank_when_dense_bf16_scale_rounds_away(self):
        from dystopian_wsp.models.selection_probe import probe_operation
        from dystopian_wsp.repair.acceptance import measure
        from dystopian_wsp.repair.edit import EditProgram, temporary_program

        layer = torch.nn.Linear(32, 128, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            layer.weight.fill_(8)
        original = layer.weight.detach().clone()
        operation = probe_operation(original, "weight", "mlp")
        self.assertEqual(operation.operation, "low_rank")
        program = EditProgram(program_id="rounding-test", origin="deterministic_heuristic",
                              rationale="Test native rounding fallback.", operations=[operation])
        with temporary_program(layer, program) as (before, params):
            stats, deltas = measure(before, params)
            self.assertGreater(stats["weight"]["absolute_l2"], 0)
            self.assertLessEqual(stats["weight"]["absolute_l2"], 1)
            self.assertLessEqual(stats["weight"]["relative_l2"], 0.01)
            self.assertEqual(torch.count_nonzero(deltas["weight"][1:]).item(), 0)
        self.assertTrue(torch.equal(layer.weight, original))
