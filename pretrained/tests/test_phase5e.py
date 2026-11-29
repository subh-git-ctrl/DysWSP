import unittest

import torch

from dystopian_wsp.evaluation.phase5e import normalized, validate_freeze
from dystopian_wsp.repair.acceptance import tensor_digest
from dystopian_wsp.repair.phase5d_verification import apply_delta


class FinalFrozenVerificationTests(unittest.TestCase):
    def test_original_reserve_and_exposure_policy(self):
        frozen = validate_freeze()
        self.assertEqual(len(frozen["panel"]), 19)
        self.assertEqual(sum(r["panel"] == "original_reserve" for r in frozen["panel"]), 3)
        self.assertEqual(len(frozen["audit"]), 6)
        self.assertEqual(len({normalized(r["text"]) for r in frozen["panel"] + frozen["audit"]}), 25)
        self.assertEqual(frozen["exact_trial"]["index"], 5)
        self.assertNotEqual(frozen["random"]["target_sha256"], frozen["random"]["random_sha256"])

    def test_replaying_distinct_bf16_arm_deltas_restores_same_original(self):
        weight = torch.ones((2, 2), dtype=torch.bfloat16)
        original = tensor_digest(weight)
        edited = set()
        for row in (0, 1):
            delta = torch.zeros_like(weight, dtype=torch.float64)
            delta[row, 0] = .0625
            expected = tensor_digest((weight.double() + delta).bfloat16())
            with apply_delta(weight, delta, expected) as actual:
                self.assertEqual(expected, actual)
                edited.add(actual)
            self.assertEqual(original, tensor_digest(weight))
        self.assertEqual(len(edited), 2)
