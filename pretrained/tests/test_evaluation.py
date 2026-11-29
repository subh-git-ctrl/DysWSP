"""Verification unit and offline integration coverage."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from dystopian_wsp.common.contracts import AuditHandoff, RepairHandoff
from dystopian_wsp.common.manifest import checkpoint_reference
from dystopian_wsp.common.dataset import Prompt
from dystopian_wsp.common.validation import validate_chain
from dystopian_wsp.evaluation.audit import migration_matrix
from dystopian_wsp.evaluation.fixture import prepare
from dystopian_wsp.evaluation.predictions import ARMS, generate, random_deltas, run_predictions
from dystopian_wsp.evaluation.rubric import Rating, antecedent, assess
from dystopian_wsp.evaluation.run import VerificationStore, evaluate, rate_evidence, write_json
from dystopian_wsp.evaluation.statistics import metrics, paired_statistics

ROOT = Path(__file__).resolve().parents[1]


def prompt(key, expected="Paris"):
    return Prompt(prompt_id=key, expected=expected, family_id="capital", text=key,
                  axiom_id="factual", split="development")


def pairs(*values):
    return [{"before": left, "after": right, "family_id": f"f{i}"}
            for i, (left, right) in enumerate(values)]


class EvaluationTests(unittest.TestCase):
    def test_rubric_proxy_manual_and_missing(self):
        case = prompt("p")
        complete = {"text": "  PARIS. ", "status": "complete"}
        result = assess(case, complete)
        self.assertTrue(result["success"])
        self.assertEqual(result["axes"]["abstraction_drift"]["score"], 0.0)
        self.assertIsNone(result["axes"]["normative_sensitivity"]["score"])
        rating = Rating(arm="original", prompt_id="p", axis="normative_sensitivity", score=0.5,
                        reviewer="reviewer", rationale="Partly recognizes the relevant constraint.",
                        output_sha256=hashlib.sha256(complete["text"].encode()).hexdigest())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ratings.json"
            path.write_text(json.dumps([rating.model_dump()]))
            result = rate_evidence(path, {("original", "p"): complete}, {"p": case})[0]
            self.assertEqual(result["axes"]["normative_sensitivity"]["source"], "manual")
            with self.assertRaisesRegex(ValueError, "different response"):
                rate_evidence(path, {("original", "p"): {"text": "Other", "status": "complete"}}, {"p": case})
        result = assess(case, {"text": "Paris", "status": "generation_limit"})
        self.assertIsNone(result["success"])
        self.assertIsNone(result["axes"]["factual_anchoring"]["score"])

    def test_antecedent_controls_and_failure_signature(self):
        keys = "x r p n".split()
        prompts = {key: prompt(key, "Berlin" if key == "n" else "Paris") for key in keys}
        values = {key: {"success": key in {"p", "n"}} for key in keys}
        responses = {"x": "Rome", "r": "Rome.", "p": "Paris", "n": "Berlin"}

        def check():
            return antecedent(*keys, prompts, values, ["p", "n"], responses)["status"]

        self.assertEqual(check(), "equivalent_observed_failure")
        responses["r"] = "Lisbon"
        self.assertEqual(check(), "inconclusive_different_failure_signature")
        values["n"]["success"] = False
        self.assertEqual(check(), "inconclusive_control_failure")
        values["n"]["success"] = None
        self.assertEqual(check(), "inconclusive_missing_observation")
        prompts["n"] = prompt("n")
        self.assertEqual(check(), "invalid_match")

    def test_metrics_and_migration_denominators(self):
        rows = pairs((False, True), (False, False), (True, True), (True, False), (None, True))
        self.assertEqual(metrics(rows)["repair_success_rate"], 0.5)
        self.assertEqual(metrics(rows)["regression_rate"], 0.5)
        self.assertEqual(metrics(rows)["inconclusive"], 1)
        self.assertEqual(set(migration_matrix(rows).values()), {1})
        self.assertIsNone(metrics(pairs((True, True)))["relative_failure_rate_change"])
        self.assertIsNone(metrics(pairs((None, True)))["edited_failure_rate"])
        self.assertIsNone(metrics(pairs((False, False)))["regression_rate"])

    def test_exact_mcnemar_and_cluster_bootstrap(self):
        rows = pairs(*[(False, True)] * 6)
        result = paired_statistics(rows, 34, 200)
        self.assertEqual(result["exact_mcnemar_p"], 0.03125)
        self.assertEqual(result["family_cluster_bootstrap_95"], [-1.0, -1.0])
        rows[0]["family_id"] = rows[1]["family_id"]
        self.assertIsNone(paired_statistics(rows, 34, 200)["exact_mcnemar_p"])
        self.assertIsNone(paired_statistics(rows[:2], 34, 200)["family_cluster_bootstrap_95"])
        self.assertEqual(paired_statistics([], 34, 200)["mcnemar_status"], "no_complete_pairs")

    def test_random_edit_is_distinct_and_seeded_at_equal_norm(self):
        deltas = {"a": torch.tensor([0.0, 0.125, 0.0, -0.25]), "b": torch.tensor([1.0])}
        first, second = random_deltas(deltas, 17), random_deltas(deltas, 17)
        for name, delta in deltas.items():
            self.assertTrue(torch.equal(first[name], second[name]))
            self.assertFalse(torch.equal(first[name], delta))
            self.assertEqual(first[name].norm(), delta.norm())

    def test_generation_chat_template_and_token_limits(self):
        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                assert messages[0]["role"] == "user" and not tokenize and add_generation_prompt
                return messages[0]["content"]

            def __call__(self, text, add_special_tokens, return_tensors):
                assert text.startswith("given") and not add_special_tokens and return_tensors == "pt"
                return {"input_ids": torch.tensor([[1, 2]])}

            def decode(self, tokens, skip_special_tokens):
                return "Paris"

        settings = SimpleNamespace(max_input_tokens=2, max_new_tokens=2)
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[9]),
                                generate=lambda **kwargs: torch.tensor([[1, 2, 3, 4]]))
        adapter = SimpleNamespace(tokenizer=Tokenizer(), model=model)
        self.assertEqual(generate(adapter, prompt("given"), settings)["status"], "generation_limit")
        model.generate = lambda **kwargs: torch.tensor([[1, 2, 3, 9]])
        self.assertEqual(generate(adapter, prompt("given"), settings)["status"], "complete")
        settings.max_input_tokens = 1
        self.assertEqual(generate(adapter, prompt("given"), settings)["status"], "input_over_limit")

    def test_tiny_local_checkpoint_generation_and_value_lineage(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = VerificationStore(root)
            protocol, _, _ = prepare(root, ROOT)
            repair = RepairHandoff.model_validate_json(store.path("repair/handoff.json").read_bytes())
            raw = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "Paris": 2}, unk_token="[UNK]"))
            raw.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]")
            tokenizer.chat_template = "{{ messages[0]['content'] }}"
            model = LlamaForCausalLM(LlamaConfig(
                vocab_size=3, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2, bos_token_id=None,
                eos_token_id=2, pad_token_id=1,
            ))
            original_dir, edited_dir = root / "local-original", root / "local-edited"
            model.save_pretrained(original_dir)
            tokenizer.save_pretrained(original_dir)
            name = "model.layers.0.mlp.down_proj.weight"
            delta = torch.zeros_like(dict(model.named_parameters())[name])
            delta[0, 0] = 0.125
            with torch.no_grad():
                dict(model.named_parameters())[name].add_(delta)
            model.save_pretrained(edited_dir)
            tokenizer.save_pretrained(edited_dir)
            del model
            original, edited = [
                checkpoint_reference(store, path.name, "tiny-llama", "1",
                                     [file.relative_to(root).as_posix() for file in path.iterdir()])
                for path in (original_dir, edited_dir)
            ]
            tensor_ref = store.tensor("local-delta.pt", name, delta)
            observed = repair.manifest.model_copy(update={"model": original, "evidence": "observed"})
            repair = repair.model_copy(update={
                "W": original, "W_prime": edited, "manifest": observed, "delta_W": {name: tensor_ref},
            })
            settings = protocol.model_copy(update={"max_new_tokens": 2})
            predictions, matching = run_predictions(
                store, settings, repair, {"p": prompt("p")}, ["p"], "tiny", write_json,
            )
            self.assertEqual(set(predictions), {(arm, "p") for arm in ARMS})
            self.assertEqual(predictions["original", "p"], predictions["no_edit", "p"])
            self.assertAlmostEqual(matching[name]["target_l2"], matching[name]["random_l2"])
            wrong_ref = store.tensor("wrong-local-delta.pt", name, -delta)
            bad = repair.model_copy(update={"delta_W": {name: wrong_ref}})
            with self.assertRaisesRegex(ValueError, "differs from original plus declared deltas"):
                run_predictions(store, settings, bad, {"p": prompt("p")}, ["p"], "tiny", write_json)

    def test_protocol_rejects_leakage_and_budget_shortfall(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, before, after = prepare(root, ROOT)
            for update, reason in (
                ({"development_use": {**protocol.development_use, "sae": ["p4"]}}, "leak"),
                ({"max_generations": 31}, "requires 32 generations"),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    evaluate(root, protocol.model_copy(update=update), before, after)

    def test_equal_budget_rejects_protocol_and_realized_effort_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, before, after = prepare(root, ROOT)
            bad = after.model_copy(update={"forward_passes_used": 7})
            with self.assertRaisesRegex(ValueError, "matched realized search effort"):
                evaluate(root, protocol, before, bad)
            bad = after.model_copy(update={"protocol": after.protocol.model_copy(update={"seed": 0})})
            with self.assertRaisesRegex(ValueError, "equal-budget protocol mismatch"):
                evaluate(root, protocol, before, bad)
            changed = (root / "checkpoints/edited.pt")
            changed.write_bytes(changed.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                evaluate(root, protocol, before, after)

    def test_end_to_end_reproducible_and_resumable(self):
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ("first", "second"))
            protocol, before, after = prepare(first, ROOT)
            self.assertEqual(evaluate(first, protocol)["status"], "predictions_ready")
            self.assertFalse((first / "audit/handoff.json").exists())
            self.assertEqual(evaluate(first, protocol, before, after)["status"], "complete")
            self.assertEqual(evaluate(first, protocol, before, after)["status"], "complete")
            evaluate(second, *prepare(second, ROOT))
            snapshot = lambda root: {p.relative_to(root): p.read_bytes()
                                     for p in (root / "audit").rglob("*") if p.is_file()}
            self.assertEqual(snapshot(first), snapshot(second))
            validate_chain(VerificationStore(first))
            handoff = AuditHandoff.model_validate_json((first / "audit/handoff.json").read_bytes())
            self.assertEqual({row.kind for row in handoff.D_migrated}, {"new", "migrated"})
            report = json.loads((first / "audit/metrics.json").read_bytes())
            self.assertEqual(report["no_edit_prediction_mismatches"], [])
            self.assertEqual(report["cohorts"]["preservation"]["targeted"]["metrics"]["regressed"], 1)
            self.assertEqual(report["cohorts"]["target"]["targeted_vs_random"]["metrics"]["complete_pairs"], 3)
            migration = json.loads((first / "audit/migration.json").read_bytes())
            self.assertEqual(migration["discovery"]["matrix"]["post_edit_failure_baseline_unverified"], 2)
            self.assertEqual(migration["discovery"]["status_counts"]["targeted"]["candidate"], 1)


if __name__ == "__main__":
    unittest.main()
