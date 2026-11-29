from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dystopian_wsp.common.artifacts import ArtifactStore
from dystopian_wsp.common.contracts import DiscoveryHandoff
from dystopian_wsp.common.dataset import load_dataset
from dystopian_wsp.common.validation import validate_chain
from dystopian_wsp.evaluation.protocol import Protocol, validate_splits
from dystopian_wsp.pipeline import pipeline, read


CONFIG = Path(__file__).resolve().parents[1] / "configs/experiment.synthetic.toml"


class IntegrationTests(unittest.TestCase):
    def test_actual_stage_chain_resume_split_and_integrity(self):
        with TemporaryDirectory() as directory:
            store = ArtifactStore(Path(directory))
            first = pipeline(CONFIG, None, store.root, "synthetic")
            self.assertEqual((first["discovery"], first["repair"], first["verification"]),
                             ("recovered", "accepted", "complete"))
            validate_chain(store)
            self.assertEqual(pipeline(CONFIG, None, store.root, "synthetic"), first)
            protocol = Protocol.model_validate_json(
                store.path("inputs/verification-protocol.json").read_bytes())
            handoff = DiscoveryHandoff.model_validate_json(
                store.path("discovery/handoff.json").read_bytes())
            prompts = {p.prompt_id: p for p in load_dataset(store.path("inputs/dataset.json")).prompts}
            splits = read(store, "inputs/discovery-splits.json")
            self.assertEqual(len(list(store.path("audit/predictions").glob("*/*.json"))), 4 * len(prompts))
            for partition in ("validation", "held_out"):
                usage = dict(protocol.development_use, sae=[splits[partition][0]])
                with self.assertRaisesRegex(ValueError, "analytical split leakage"):
                    validate_splits(protocol.model_copy(update={"development_use": usage}),
                                    prompts, handoff, splits)
            decision = read(store, "repair/decision.json")
            trial = read(store, decision["trials"][0]["ref"]["path"])
            self.assertTrue(trial["rollback"]["verified_bitwise"])
            self.assertEqual(read(store, "audit/migration.json")["discovery"]["status"],
                             "equal_budget_compared")
            store.path("discovery/search.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                pipeline(CONFIG, None, store.root, "synthetic")

    def test_null_and_rejected_edit_are_explicit_terminal_outcomes(self):
        for old, new, outcome in (
            ("max_neighbor_distance = 5.0", "max_neighbor_distance = 0.000001",
             "blocked_no_recovered_antecedent"),
            ("max_programs = 1", "max_programs = 1\nmin_repair_gain = 0.99",
             "inconclusive_no_accepted_edit"),
        ):
            with self.subTest(outcome=outcome), TemporaryDirectory() as directory:
                root = Path(directory)
                config = root / "config.toml"
                config.write_text(CONFIG.read_text().replace(old, new))
                result = pipeline(config, None, root / "results", "synthetic")
                self.assertEqual(result["verification"], outcome)
                store = ArtifactStore(root / "results")
                self.assertFalse(store.path("audit/handoff.json").exists())
                if outcome == "inconclusive_no_accepted_edit":
                    self.assertEqual(read(store, "repair/trials/0.json")["outcome"], "rolled_back")
                    self.assertTrue(read(store, "repair/trials/0.json")["rollback"]["verified_bitwise"])


if __name__ == "__main__":
    unittest.main()
