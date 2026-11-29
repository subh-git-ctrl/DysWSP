from types import SimpleNamespace
import unittest

import torch

from dystopian_wsp.repair.acceptance import tensor_digest
from dystopian_wsp.repair.edit import EditProgram, LowRank
from dystopian_wsp.repair.phase5d import bounded_program, load_inputs
from dystopian_wsp.repair.phase5d_verification import apply_delta, rejection_reasons


class ControlledEditingTests(unittest.TestCase):
    def test_rank_one_realized_bf16_delta_and_replay(self):
        model = torch.nn.Linear(8, 4, dtype=torch.bfloat16, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.)
        model.requires_grad_(False)
        backend = SimpleNamespace(model=model)
        original = tensor_digest(model.weight)
        program = EditProgram(
            program_id="rank-one", origin="external", rationale="Regression for rounded edit",
            operations=[LowRank(operation="low_rank", parameter="weight", component_id="mlp",
                                intervention_id="local", left=[[1], [0], [0], [0]],
                                right=[[1, 0, 0, 0, 0, 0, 0, 0]], strength=.04)])
        with bounded_program(backend, program, {"max_absolute_l2": 1, "max_relative_l2": .01}) as (detail, update):
            self.assertTrue(detail["bounded"])
            self.assertEqual(detail["changed_entries"], 1)
            self.assertNotEqual(detail["absolute_l2"], .04)
            edited = tensor_digest(model.weight)
        self.assertEqual(tensor_digest(model.weight), original)
        with self.assertRaisesRegex(RuntimeError, "simulate interruption"):
            with apply_delta(model.weight, update, edited):
                self.assertEqual(tensor_digest(model.weight), edited)
                raise RuntimeError("simulate interruption")
        self.assertEqual(tensor_digest(model.weight), original)

    def test_margin_only_and_control_regression_cannot_pass(self):
        p = {"primary": "a", "variant": "b", "support": "c", "withheld": "d",
             "minimum_target_margin_gain": 0., "maximum_control_margin_drop": .5}
        row = {"edit": {"bounded": True}, "target_passes": 0,
               "margin_gain": {"a": 1., "b": 1., "c": 0., "d": -.51}}
        self.assertEqual(rejection_reasons(row, p, None), ["both_target_wordings_did_not_pass"])
        row["target_passes"] = 2
        self.assertEqual(rejection_reasons(row, p, {"d": {"passed": None}}),
                         ["required_case_did_not_pass:d", "matched_control_margin_degraded"])

    def test_frozen_model_evidence_and_reserved_inputs(self):
        p, rows, before, hashes = load_inputs()
        self.assertEqual(before[p["primary"]]["answer"], "green")
        self.assertEqual(before[p["variant"]]["answer"], "green")
        self.assertNotIn(p["validation"][0]["id"], before)
        self.assertEqual(len(p["projections"])*len(p["strengths"]), p["max_trials"])
        self.assertFalse(set(rows) & {r["id"] for r in p["future"]})
        self.assertEqual(len(hashes["protocol.json"]), 64)
