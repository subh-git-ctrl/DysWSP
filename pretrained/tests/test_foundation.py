from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from pydantic import ValidationError
import torch

from dystopian_wsp.common.artifacts import ArtifactStore, digest_file
from dystopian_wsp.common.config import ModelConfig
from dystopian_wsp.common.contracts import AuditHandoff, Budget, Lookup, RepairHandoff, validate_audit
from dystopian_wsp.common.dataset import Dataset, load_dataset
from dystopian_wsp.common.seed import seed_all, stage_seed
from dystopian_wsp.common.validation import validate_chain
from dystopian_wsp.models.adapter import LocalCausalLM
from dystopian_wsp.smoke import run_smoke

ROOT = Path(__file__).resolve().parents[1]


def smoke(output):
    run_smoke(ROOT / "configs/synthetic.toml", ROOT / "data/synthetic.json", output)


class FoundationTests(unittest.TestCase):
    def test_schema_rejects_bad_budgets_and_paths(self):
        for candidates in (0, "1", True):
            with self.subTest(candidates=candidates), self.assertRaises(ValidationError):
                Budget(candidates=candidates, forward_passes=1)
        for path in ("/absolute", "../escape", "a//b", "a/./b", "C:/escape"):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                Lookup(path=path, sha256="0" * 64)

    def test_family_leakage(self):
        raw = load_dataset(ROOT / "data/synthetic.json").model_dump()
        raw["prompts"][0]["split"] = "held_out"
        with self.assertRaisesRegex(ValidationError, "family leaks"):
            Dataset.model_validate(raw)

    def test_cross_stage_schema_constraints(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            smoke(root)
            repair = RepairHandoff.model_validate_json((root / "repair/handoff.json").read_bytes())
            audit = AuditHandoff.model_validate_json((root / "audit/handoff.json").read_bytes())
            validate_audit(audit, repair)
            audit.seed += 1
            with self.assertRaisesRegex(ValueError, "matched budget and frozen seed"):
                validate_audit(audit, repair)
            raw = repair.model_dump()
            raw["epsilon"]["value"] = 0.01
            with self.assertRaisesRegex(ValidationError, "magnitude"):
                RepairHandoff.model_validate(raw)

    def test_artifact_lineage_rejects_tampering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            smoke(root)
            store = ArtifactStore(root)
            target = store.path("discovery/handoff.json")
            target.write_bytes(target.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                validate_chain(store)

    def test_immutable_store(self):
        with TemporaryDirectory() as directory:
            store = ArtifactStore(Path(directory))
            first = store.write("example", b"original")
            self.assertEqual(first, store.write("example", b"original"))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                store.write("example", b"replacement")
            self.assertEqual(store.verify(first).read_bytes(), b"original")

    def test_smoke_reproducibility_and_resume(self):
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ("first", "second"))
            smoke(first)
            smoke(first)
            smoke(second)
            one = {p.relative_to(first): digest_file(p) for p in first.rglob("*") if p.is_file()}
            two = {p.relative_to(second): digest_file(p) for p in second.rglob("*") if p.is_file()}
            self.assertEqual(one, two)

    def test_seed_repeats_across_generators(self):
        def sample():
            seed_all(stage_seed(1729, "discovery"))
            return random.random(), np.random.random(), torch.rand(1).item()

        self.assertEqual(sample(), sample())
        self.assertNotEqual(stage_seed(1729, "discovery"), stage_seed(1729, "repair"))

    def test_local_hf_adapter_extracts_batched_unpadded_activations(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
            ).save_pretrained(checkpoint)
            LlamaForCausalLM(LlamaConfig(
                vocab_size=2, hidden_size=16, intermediate_size=32,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                bos_token_id=None, eos_token_id=None, pad_token_id=1,
            )).save_pretrained(checkpoint, safe_serialization=True)
            config = ModelConfig(model_id="synthetic", revision="1", layers=[1], max_length=16)
            dataset = load_dataset(ROOT / "data/synthetic.json")
            prompts = [dataset.prompts[0], dataset.prompts[-1]]
            result = LocalCausalLM(checkpoint).extract(prompts, config)
            self.assertEqual([(a.prompt_id, a.layer) for a in result], [("p1", 1), ("p4", 1)])
            self.assertEqual([list(a.values.shape) for a in result], [[7, 16], [6, 16]])
            self.assertTrue(all(torch.isfinite(a.values).all() for a in result))


if __name__ == "__main__":
    unittest.main()
