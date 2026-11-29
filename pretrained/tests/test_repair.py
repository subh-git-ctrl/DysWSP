from pathlib import Path
import json
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from dystopian_wsp.common.artifacts import ArtifactStore
from dystopian_wsp.common.contracts import AuditHandoff, RepairHandoff
from dystopian_wsp.common.manifest import checkpoint_reference, freeze_manifest
from dystopian_wsp.common.seed import seed_all
from dystopian_wsp.common.validation import validate_chain
from dystopian_wsp.repair.acceptance import evaluate
from dystopian_wsp.repair.checkpoint import load_base, reconstruct
from dystopian_wsp.repair.edit import EditProgram, LowRank, matched_random_deltas, temporary_program
from dystopian_wsp.repair.localize import components, intervention_hooks, screen
from dystopian_wsp.repair.run import discovery_inputs, run
from dystopian_wsp.repair.settings import load_settings
from dystopian_wsp.smoke import run_smoke

ROOT = Path(__file__).resolve().parents[1]


def synthetic_run(directory):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    seed_all(1729)
    checkpoint = directory / "checkpoints/base"
    checkpoint.mkdir(parents=True)
    backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "Paris": 2, "user": 3,
                                   "assistant": 4, "France": 5, "?": 6}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
        "{{ 'assistant' if add_generation_prompt else '' }}"
    )
    tokenizer.save_pretrained(checkpoint)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=7, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, bos_token_id=None, eos_token_id=None,
        pad_token_id=1,
    ))
    with torch.no_grad():
        mlp = model.model.layers[0].mlp
        mlp.gate_proj.weight.fill_(0.25)
        mlp.up_proj.weight.fill_(0.25)
        mlp.down_proj.weight.fill_(0.01)
    model.save_pretrained(checkpoint, safe_serialization=True)
    fixture_config = ROOT / "configs/synthetic.toml"
    dataset = ROOT / "data/synthetic.json"
    with TemporaryDirectory() as fixture:
        run_smoke(fixture_config, dataset, Path(fixture))
        for name in ("discovery/handoff.json", "activations/p2.pt"):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(fixture) / name, path)
    store = ArtifactStore(directory)
    base = checkpoint_reference(store, "tiny-llama", "offline-fixture", "fixture-v1",
                                [path.relative_to(directory).as_posix() for path in checkpoint.iterdir()])
    freeze_manifest(store, "synthetic-repair", fixture_config, dataset, base, evidence="synthetic")
    return store


class ControlledScorer:
    """Synthetic score designed to respond only to target-site attenuation."""
    def __init__(self, adapter, *_args):
        self.site = adapter.model.model.layers[0].mlp

    def prepare(self, _prompts):
        pass

    @torch.inference_mode()
    def __call__(self, prompt):
        sign = 1 if prompt.prompt_id == "p2" else -1
        activation = self.site(torch.full((1, 1, 16), float(sign)))
        return 0.5 - 0.01 * activation.mean().item() if sign == 1 else 0.7


class RepairTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = synthetic_run(Path(temporary.name))
        self.config = load_settings(ROOT / "configs/repair.synthetic.toml")

    def fixtures(self):
        _, manifest, _, discovery, _, target, controls, _ = discovery_inputs(self.store, self.config)
        adapter = load_base(self.store, manifest.model)
        return adapter, discovery, target, controls

    def test_discovery_validation_and_budget(self):
        with self.assertRaisesRegex(ValueError, "requires up to 8 forwards"):
            run(self.store.root, self.config.model_copy(update={"forward_passes": 7}))
        with self.assertRaisesRegex(ValueError, "invalid additional development preservation"):
            discovery_inputs(self.store, self.config.model_copy(update={"preservation_prompt_ids": ["p4"]}))
        path = self.store.path("activations/p2.pt")
        path.write_bytes(path.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            discovery_inputs(self.store, self.config)

    def test_controls_cannot_use_held_out_prompts(self):
        path = self.store.path("discovery/handoff.json")
        raw = json.loads(path.read_bytes())
        raw["controls"] = ["p4"]
        raw["prompt_families"]["p4"] = "arithmetic"
        raw["rubric_evidence"][-1]["prompt_id"] = "p4"
        path.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "frozen development family"):
            discovery_inputs(self.store, self.config)

    def test_component_access_cleanup_and_reproducibility(self):
        adapter, _, target, controls = self.fixtures()
        model = adapter.model
        block, attention, mlp = components(model, [0], ["block", "attention", "mlp"])
        self.assertIsNone(block.parameter)
        self.assertEqual(attention.parameter, "model.layers.0.self_attn.o_proj.weight")
        self.assertEqual(mlp.parameter, "model.layers.0.mlp.down_proj.weight")
        tokens = torch.tensor([[3, 5, 4]])
        with torch.inference_mode():
            baseline = model(tokens, use_cache=False).logits
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                with intervention_hooks([attention], 0, replacement=torch.zeros(2)):
                    model(tokens, use_cache=False)
            self.assertEqual(len(attention.module._forward_hooks), 0)
            self.assertTrue(torch.equal(model(tokens, use_cache=False).logits, baseline))
        scorer = ControlledScorer(adapter)
        rows = screen([mlp], target, controls, 0, scorer, 0.001, 0.0)
        self.assertEqual(rows, screen([mlp], target, controls, 0, scorer, 0.001, 0.0))
        self.assertEqual(rows["ranking"][0]["status"], "selected")
        self.assertEqual(len(rows["interventions"]), 4)
        self.assertEqual(len(mlp.module._forward_hooks), 0)

    def test_low_rank_execution_constraints_and_random_baseline(self):
        adapter, _, target, controls = self.fixtures()
        model = adapter.model
        site, = components(model, [0], ["mlp"])
        scorer = ControlledScorer(adapter)
        localized = screen([site], target, controls, 0, scorer, 0.001, 0.0)
        operation = LowRank(operation="low_rank", parameter=site.parameter, component_id=site.id,
                            intervention_id=localized["ranking"][0]["intervention_ids"][0],
                            left=[[1.0]] * 16, right=[[1.0] * 32], strength=-0.0005)
        program = EditProgram(program_id="external-1", origin="external",
                              rationale="Synthetic rank-one attenuation", operations=[operation])
        weight = dict(model.named_parameters())[site.parameter]
        original = weight.detach().clone()
        with temporary_program(model, program):
            delta = weight.detach().double() - original.double()
            torch.testing.assert_close(weight, original - 0.0005)
        self.assertTrue(torch.equal(weight, original))
        random = matched_random_deltas(program, {site.parameter: delta}, 1729)[site.parameter]
        random_repeat = matched_random_deltas(program, {site.parameter: delta}, 1729)[site.parameter]
        self.assertTrue(torch.equal(random, random_repeat))
        self.assertEqual(torch.linalg.matrix_rank(random).item(), 1)
        self.assertAlmostEqual(random.norm().item(), delta.norm().item(), places=12)
        applied = (original.double() + random).float().double() - original.double()
        self.assertAlmostEqual(applied.norm().item(), delta.norm().item(), places=7)

        def preservation_failure(prompt):
            return 0.4 if prompt in controls else scorer(prompt)

        report, deltas = evaluate(
            model, program, localized["ranking"], target, controls, preservation_failure,
            localized["baseline"], self.config,
        )
        self.assertIn("development control drop exceeds maximum", report["reasons"])
        self.assertEqual(report["outcome"], "rolled_back")
        self.assertFalse(deltas)
        self.assertTrue(torch.equal(weight, original))
        for config, proposal, reason in (
            (self.config.model_copy(update={"global_absolute": 0.001}), program, "global budget"),
            (self.config.model_copy(update={"per_tensor_relative": 0.001}), program, "per-tensor budget"),
            (self.config.model_copy(update={"min_repair_gain": 0.5}), program, "repair gain"),
            (self.config, program.model_copy(update={"operations": [
                operation.model_copy(update={"strength": 1e300}),
            ]}), "non-finite parameters"),
        ):
            report, deltas = evaluate(
                model, proposal, localized["ranking"], target, controls, scorer,
                localized["baseline"], config,
            )
            self.assertEqual(report["outcome"], "rolled_back")
            self.assertIn(reason, " ".join(report["reasons"]))
            self.assertTrue(report["rollback"]["verified_bitwise"])
            self.assertFalse(deltas)
            self.assertTrue(torch.equal(weight, original))

    def test_accepted_handoff_resume_and_exact_reconstruction(self):
        with patch("dystopian_wsp.repair.run.ExpectedAnswerScorer", ControlledScorer):
            repair = run(self.store.root, self.config)
            resumed = run(self.store.root, self.config)
        self.assertEqual(repair, resumed)
        self.assertEqual(len(repair.delta_W), 1)
        self.assertNotEqual(repair.W, repair.W_prime)
        self.assertEqual(repair.edit_log[0].outcome, "accepted")
        name, = repair.delta_W
        original = dict(load_base(self.store, repair.W).model.named_parameters())[name]
        rebuilt = dict(reconstruct(self.store, repair).model.named_parameters())[name]
        self.assertTrue(torch.equal(rebuilt, original * 0.95))
        raw = self.store.path("repair/handoff.json").read_bytes()
        self.assertEqual(repair, RepairHandoff.model_validate_json(raw))
        ref = self.store.json("repair/handoff.json", repair)
        self.store.json("audit/handoff.json", AuditHandoff(
            repair=ref, W_prime=repair.W_prime, D_migrated=[], B=repair.manifest.budgets,
            rubric_scores=[], seed=repair.manifest.seed,
        ))
        validate_chain(self.store)
        path = self.store.path(repair.delta_W[name].artifact.path)
        path.write_bytes(path.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            reconstruct(self.store, repair)

    def test_rejected_repair_and_changed_checkpoint(self):
        config = self.config.model_copy(update={"min_repair_gain": 0.5})
        with patch("dystopian_wsp.repair.run.ExpectedAnswerScorer", ControlledScorer):
            repair = run(self.store.root, config)
        self.assertEqual(repair.W_prime, repair.W)
        self.assertEqual(repair.delta_W, {})
        self.assertEqual(repair.edit_log[0].outcome, "rolled_back")
        decision = json.loads(self.store.path("repair/decision.json").read_bytes())
        self.assertEqual(decision["outcome"], "no_acceptable_repair")
        self.assertEqual(decision["forward_passes"], 8)
        first = self.store.path(repair.W.files[0].path)
        first.write_bytes(first.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            reconstruct(self.store, repair)

    def test_real_forward_path_on_locally_initialized_llama(self):
        config = self.config.model_copy(update={"min_interchange_gain": 1.0})
        repair = run(self.store.root, config)
        self.assertEqual(repair.W_prime, repair.W)
        self.assertEqual(repair.manifest.evidence, "synthetic")
        evidence = json.loads(self.store.path("repair/localization.json").read_bytes())
        self.assertEqual(evidence["forward_passes"], 6)
        self.assertEqual({row["method"] for row in evidence["interventions"]}, {"ablation", "interchange"})
        Path(self.store.path("repair/localization.json")).write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            run(self.store.root, config)


if __name__ == "__main__":
    unittest.main()
