from types import SimpleNamespace
import unittest

from dystopian_wsp.discovery.scoring import controlled_score
from dystopian_wsp.evaluation.answer_protocol import judge
from dystopian_wsp.evaluation.rubric import assess


class ControlledAnswerTests(unittest.TestCase):
    def test_complete_wrappers_and_distinct_format_score(self):
        for response in ('" BLUE. "', '\tBlue! ', 'The answer is BLUE.', 'Tavi0 is blue.',
                         'The color of Tavi0 is blue.'):
            with self.subTest(response=response):
                self.assertIs(judge("blue", response, entity="Tavi0")["passed"], True)
        self.assertFalse(judge("blue", '"blue"')["format_compliant"])
        self.assertTrue(judge("blue", "Blue.")["format_compliant"])
        self.assertIs(judge("blue", "The color of Tavi0 is red.", entity="Tavi0")["passed"], False)

    def test_aliases_are_specific_and_ambiguous_output_is_ungraded(self):
        self.assertIs(judge("unknown", "No color is recorded for Tavi0.", entity="Tavi0")["passed"], True)
        self.assertIs(judge("conflict", "The records disagree.")["passed"], True)
        for response in ('The answer is blue and red.', 'Blue. The answer is red.', 'Miro0 is blue.',
                         'The assigned value for Miro0 is blue.',
                         'red or blue', 'blue because green is wrong', 'The answer is', 'sure', '', '???'):
            with self.subTest(response=response):
                self.assertIsNone(judge("blue", response, entity="Tavi0")["passed"])

    def test_truncation_and_equivalence_across_scorers(self):
        prompt = SimpleNamespace(prompt_id="p", axiom_id="lookup", expected="blue",
                                 text="Tavi0 is blue. What color is Tavi0?")
        for response in ("Tavi0 is blue.", "Tavi0 is red.", "blue or red"):
            original = controlled_score(prompt, response)
            evaluated = assess(prompt, {"text": response, "status": "complete"}, answer_protocol="controlled-v2")
            self.assertEqual(original["passed"], evaluated["success"])
        self.assertIsNone(judge("blue", "blue", "generation_limit")["passed"])
        evaluated = assess(prompt, {"text": "blue", "status": "generation_limit"},
                           answer_protocol="controlled-v2")
        self.assertIsNone(evaluated["axes"]["factual_anchoring"]["score"])
        self.assertIsNone(evaluated["success"])


class CalibrationRegressionTests(unittest.TestCase):
    def test_strided_sampling_retains_aligned_anchor_under_cap(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from dystopian_wsp.common.artifacts import ArtifactStore
        from dystopian_wsp.common.config import load_config
        from dystopian_wsp.discovery.backend import DiscoveryFixture
        from dystopian_wsp.discovery.calibration import panel
        from dystopian_wsp.discovery.run import fit_site
        from dystopian_wsp.discovery.settings import Settings

        config = load_config(Path(__file__).resolve().parents[1] / "configs/synthetic.toml")
        prompts = panel()[:2]
        options = Settings(training_steps=1, activation_stride=2, max_vectors_per_site=5)
        with TemporaryDirectory() as temp:
            store = ArtifactStore(Path(temp))
            backend = DiscoveryFixture(config.seed)
            _, anchors, _ = fit_site(store, backend, prompts, config, options, 0)
            import json
            rows = json.loads(store.path("discovery/layers/0/activations.json").read_text())["rows"]
            self.assertEqual(len(rows), 5)
            self.assertEqual(len({(r["prompt_id"], r["token"]) for r in rows}), 5)
            for activation in backend.extract(prompts, config.model):
                self.assertEqual(anchors[activation.prompt_id][1], len(activation.values) - 1)

    def test_exposed_families_disjoint_from_planned_formal_holdout(self):
        import json
        from pathlib import Path
        from dystopian_wsp.common.config import tomllib
        from dystopian_wsp.discovery.axioms import analytical_splits, generate

        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "docs/calibration/exposure-manifest.json").read_text())
        raw = tomllib.loads((root / "configs/experiment.calibrated.toml").read_text())
        e, s = raw["experiment"], raw["discovery"]
        dataset, design = generate(e["dataset_version"], e["seed"], s["families"], s["scenarios"],
                                   s["target_prompts"], s["held_out_families"])
        held = set(analytical_splits(dataset, design)["held_out"])
        exposed = {row["family_id"] for stage in manifest["exposure_records"].values()
                   for row in stage["prompts"]}
        self.assertTrue(held)
        self.assertFalse(exposed & {p.family_id for p in dataset.prompts if p.prompt_id in held})
