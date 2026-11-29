import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError
import torch

from dystopian_wsp.common.artifacts import ArtifactStore
from dystopian_wsp.common.config import load_config, ModelConfig
from dystopian_wsp.common.contracts import Budget, DiscoveryHandoff, Lookup, Manifest
from dystopian_wsp.common.dataset import Dataset
from dystopian_wsp.discovery.antecedents import recover
from dystopian_wsp.discovery.axioms import analytical_splits, generate, validate_design
from dystopian_wsp.discovery.backend import DiscoveryFixture, DiscoveryLM, Generation, response_record
from dystopian_wsp.discovery.latent import Meter, search, statistics, train
from dystopian_wsp.discovery.run import run
from dystopian_wsp.discovery.scoring import score
from dystopian_wsp.discovery.settings import Settings, load_settings

ROOT = Path(__file__).resolve().parents[1]


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.dataset, self.design = generate("synthetic-v1", 1729, families=6, scenarios=1)
        self.config = load_config(ROOT / "configs/synthetic.toml")
        self.source = self.dataset.prompts[0]

    def test_frozen_design_and_leakage(self):
        settings = load_settings(ROOT / "configs/discovery.toml")
        config = load_config(ROOT / "configs/discovery-model.toml")
        args = (config.dataset_version, config.seed, settings.families, settings.scenarios, settings.target_prompts)
        dataset, design = generate(*args)
        self.assertEqual((dataset, design), generate(*args))
        validate_design(dataset, design)
        self.assertEqual(len(dataset.prompts), 150)
        by_id = {p.prompt_id: p for p in dataset.prompts}
        family_sets = [{by_id[key].family_id for key in ids} for ids in analytical_splits(dataset, design).values()]
        self.assertEqual(sum(map(len, family_sets)), len(set.union(*family_sets)))
        held_out = next(p for p in dataset.prompts if p.split == "held_out")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            analytical_splits(dataset, design.model_copy(update={"validation_families": [held_out.family_id]}))
        broken = dataset.model_dump()
        broken["prompts"][0]["split"] = "held_out"
        with self.assertRaisesRegex(ValidationError, "leaks"):
            Dataset.model_validate(broken)

    def test_scoring_and_truncation(self):
        expected = self.source.expected
        self.assertEqual(score(self.source, expected.lower() + ". "), score(self.source, expected))
        self.assertEqual(score(self.source, "UNKNOWN")["category"], "unwarranted_abstention")
        self.assertEqual(score(self.source, "Value is " + expected)["category"], "format_violation")
        for generation in (Generation("WRONG", 1, truncated=True), Generation("", 0, input_truncated=True)):
            self.assertIsNone(response_record(self.source, generation, score)["passed"])

    def test_sae_reconstruction_search_and_bounds(self):
        fixture = DiscoveryFixture(1729)
        values = torch.stack([a.values[-1] for a in fixture.extract(self.dataset.prompts[:5], self.config.model)])
        settings = Settings(training_steps=100, learning_rate=0.01, sae_width=8)
        model, history = train(values, settings, 1729)
        repeated, repeated_history = train(values, settings, 1729)
        self.assertEqual(history, repeated_history)
        self.assertTrue(torch.equal(model(values)[0], repeated(values)[0]))
        self.assertLess(history[-1]["mse"], history[0]["mse"])
        self.assertEqual(len(statistics(model, values)["mean_activation"]), settings.sae_width)
        meter = Meter(Budget(candidates=1, forward_passes=1))
        restrictive = settings.model_copy(update={"max_neighbor_distance": 1e-10, "max_cycle_error": 1e-10})
        candidate, trace, stop = search(model, values[0], values[3:], values, restrictive, meter)
        self.assertIsNone(candidate)
        self.assertFalse(trace[0]["accepted"])
        self.assertLessEqual(trace[0]["displacement"], settings.max_displacement)
        self.assertEqual((meter.candidates, stop), (1, "candidate_budget"))
        meter.forward(1)
        with self.assertRaisesRegex(ValueError, "budget exceeded"):
            meter.forward(1)

    def test_antecedent_rejection_and_budget(self):
        variant = self.dataset.prompts[1]
        backend = Mock()
        backend.generate.return_value = Generation(variant.expected, 1)
        settings = Settings(max_new_tokens=2)
        model, _ = train(torch.eye(4), settings, 1729)
        source_row = score(self.source, "UNKNOWN")
        target = model.encode(torch.ones(4)).detach()
        meter = Meter(Budget(candidates=2, forward_passes=3))
        recovered, rows = recover(
            model, backend, self.config.model, settings, meter, source_row,
            [variant, variant], target, 0, 2,
        )
        self.assertIsNone(recovered)
        self.assertEqual([row["reason"] for row in rows], ["behavior_not_equivalent", "search_budget"])
        self.assertEqual((meter.candidates, meter.forward_passes), (1, 1))
        backend.extract.assert_not_called()

    def test_run_resume_handoff_and_lineage(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            args = (ROOT / "configs/synthetic.toml", ROOT / "configs/discovery-fixture.toml", output)
            first = run(*args)
            self.assertEqual(first["status"], "recovered")
            self.assertEqual(first["evidence"], "synthetic")
            with patch.object(DiscoveryFixture, "generate", side_effect=AssertionError("uncached generation")), patch.object(
                DiscoveryFixture, "extract", side_effect=AssertionError("uncached extraction")
            ):
                self.assertEqual(run(*args), first)
            store = ArtifactStore(output)
            for ref in first["lineage"].values():
                store.verify(Lookup.model_validate(ref))
            handoff = DiscoveryHandoff.model_validate_json(store.path("discovery/handoff.json").read_bytes())
            search_log = json.loads(store.path("discovery/search.json").read_bytes())
            case = next(row for row in search_log["cases"] if row.get("activation_id") == handoff.activation_id)
            accepted = next(row for row in case["recovery"] if row["accepted"])
            self.assertEqual((handoff.x_star, handoff.t), (accepted["prompt_id"], accepted["token"]))
            manifest = Manifest.model_validate_json(store.path("manifest.json").read_bytes())
            splits = json.loads(store.path("inputs/discovery-splits.json").read_bytes())
            self.assertLessEqual({handoff.x, handoff.x_star, *handoff.controls}, set(splits["development"]))
            self.assertLessEqual(first["usage"]["forward_passes"], manifest.budgets.forward_passes)
            self.assertLessEqual(first["usage"]["candidates"], manifest.budgets.candidates)
            self.assertEqual(len(list(store.path("discovery/plots").glob("*.svg"))), 4)
            store.verify(handoff.z_star.artifact).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                run(*args)

    def test_run_emits_null_when_controls_fail(self):
        with TemporaryDirectory() as temporary, patch.object(
            DiscoveryFixture, "generate", return_value=Generation("UNRELATED", 1)
        ):
            output = Path(temporary)
            report = run(ROOT / "configs/synthetic.toml", ROOT / "configs/discovery-fixture.toml", output)
            self.assertEqual(report["status"], "null_discovery")
            self.assertFalse((output / "discovery/handoff.json").exists())
            self.assertTrue((output / "discovery/search.json").exists())

    def test_offline_chat_checkpoint(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            vocabulary = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "[USER]": 3, "[ASSISTANT]": 4}
            inner = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
            inner.pre_tokenizer = WhitespaceSplit()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=inner, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
                chat_template="{{ '[USER] ' + messages[0]['content'] + ' [ASSISTANT]' }}",
            )
            tokenizer.save_pretrained(path)
            model = LlamaForCausalLM(LlamaConfig(
                vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, bos_token_id=3, eos_token_id=2, pad_token_id=1,
            ))
            with torch.no_grad():
                model.lm_head.weight.zero_()  # Greedy argmax always emits ID zero, never EOS.
            model.save_pretrained(path)
            backend = DiscoveryLM(path)
            config = ModelConfig(model_id="tiny-offline", revision="synthetic", layers=[0, 1], max_length=128)
            activations = backend.extract([self.source], config)
            chat_length = backend.tokenizer(backend.tokenizer.render(self.source.text))["input_ids"]
            self.assertEqual([a.layer for a in activations], [0, 1])
            self.assertTrue(all(a.values.shape == (len(chat_length), 16) for a in activations))
            self.assertTrue(all(torch.isfinite(a.values).all() for a in activations))
            generation = backend.generate(self.source, config, 2)
            self.assertEqual(generation.generated_tokens, 2)
            self.assertTrue(generation.truncated)
            self.assertTrue(backend.generate(self.source, config.model_copy(update={"max_length": 2}), 2).input_truncated)


if __name__ == "__main__":
    unittest.main()
