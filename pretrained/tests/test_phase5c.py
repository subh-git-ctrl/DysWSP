import json
from types import SimpleNamespace
import unittest

import torch

from dystopian_wsp.discovery.phase5c import DOCS, validate_group
from dystopian_wsp.discovery.phase5c_stages import answer_tokens, assert_no_reserved_overlap, logp
from dystopian_wsp.repair.localize import Component, intervention_hooks


class Phase5CTest(unittest.TestCase):
    def test_real_selected_groups_replay_without_any_model_call(self):
        panel = json.loads((DOCS / "model-selection/frozen-selection.json").read_bytes())["panel"]
        ledger = json.loads((DOCS / "model-selection/smol17-benchmark.json").read_bytes())["free_records"]
        for group, wrong in ((3, "unknown"), (5, "green"), (7, "unknown")):
            records = validate_group([r for r in panel if r["group"] == group], ledger)
            self.assertEqual(records["source"]["answer"], wrong)
            self.assertEqual(records["variant"]["answer"], wrong)
        altered = dict(ledger, **{"ms-03-source": dict(ledger["ms-03-source"], raw="yellow")})
        with self.assertRaisesRegex(ValueError, "replay"):
            validate_group([r for r in panel if r["group"] == 3], altered)

    def test_sequence_scoring_retains_gradient_at_bf16_intervention(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = torch.nn.Identity()

            def forward(self, input_ids, attention_mask, logits_to_keep, use_cache):
                torch.testing.assert_close(attention_mask, torch.ones_like(input_ids))
                self.use_cache = use_cache
                vector = torch.tensor([[[2., 3.], [0., 1.], [3., 2.]]], dtype=torch.bfloat16)
                return SimpleNamespace(logits=self.block(vector)[:, -logits_to_keep:])

        model = TinyModel()
        point = torch.tensor([1., 2.], requires_grad=True)
        site = Component(0, "block", model.block, None)
        backend = SimpleNamespace(model=model)
        with intervention_hooks([site], 1, replacement=point):
            actual = logp(backend, [1, 1], [1, 0])
        expected = point.log_softmax(-1)[1] + torch.tensor([3., 2.]).log_softmax(-1)[0]
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.count_nonzero(point.grad))
        self.assertFalse(model.use_cache)
        self.assertFalse(model.block._forward_hooks)

    def test_answer_suffix_requires_full_prompt_prefix(self):
        backend = SimpleNamespace(raw_tokenizer=SimpleNamespace(
            encode=lambda text, add_special_tokens: [4, 5, 6] if text.endswith("valid") else [9, 5, 6]))
        self.assertEqual(answer_tokens(backend, "context", [4, 5], "valid"), [6])
        with self.assertRaisesRegex(ValueError, "boundary"):
            answer_tokens(backend, "context", [4, 5], "broken")


    def test_reserved_family_or_exact_text_is_rejected_before_any_call(self):
        reserved = json.loads((DOCS / "model-selection/reserved-holdout.json").read_bytes())["prompts"][0]
        for row in ({"family": reserved["family_id"], "text": "new text"},
                    {"family": "new-family", "text": reserved["text"].upper()}):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                assert_no_reserved_overlap([row])

    def test_cached_final_token_gradient_matches_fp32_full_margin(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from transformers import LlamaConfig, LlamaForCausalLM

        from dystopian_wsp.common.artifacts import ArtifactStore
        from dystopian_wsp.discovery.latent import SAE
        from dystopian_wsp.discovery.phase5c_stages import synthesize

        class Tokenizer:
            def encode(self, text, add_special_tokens):
                suffix = {"context": [], "contextblue": [3], "contextgreen": [4]}
                return [1, 2] + suffix[text]

            def apply_chat_template(self, *args, **kwargs):
                return [1, 2]

        torch.manual_seed(1729)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=16,
                                           intermediate_size=32, num_hidden_layers=2,
                                           num_attention_heads=2)).eval().requires_grad_(False)
        backend = SimpleNamespace(model=model, raw_tokenizer=Tokenizer(),
                                  tokenizer=SimpleNamespace(render=lambda text: "context"))
        latent = SAE(16, 20).eval().requires_grad_(False)
        source = torch.randn(16)
        with TemporaryDirectory() as output:
            result = synthesize(ArtifactStore(Path(output)),
                                {"search": {"proposals_per_group_layer": 3}},
                                backend, 0, {"id": "test-source", "text": "question", "expected": "blue"},
                                "green", latent, source, torch.stack([source]), {"cycle": 5, "distance": 5})
        self.assertAlmostEqual(result["cached_minus_full_margin"], 0.0, places=6)
        self.assertEqual(result["forwards"], 10)
        self.assertTrue(all(p["gradient_norm"] > 0 for p in result["proposals"]))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(model.model.layers[0]._forward_hooks)
