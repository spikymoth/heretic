# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import cast

import torch
import torch.nn.functional as F

from heretic.config import Settings as HereticSettings
from heretic.plugin import Context as PluginContext
from heretic.scorer import Score
from heretic.scorers.kl_divergence import (
    KLDivergence,
    Settings,
    kl_divergence_value,
    kl_objective,
)


class KLDivergenceTests(unittest.TestCase):
    def test_symmetric_value_is_displayed_and_exponent_scales_the_objective(
        self,
    ) -> None:
        baseline_logits = torch.tensor([[0.0, 4.0, 0.0]])
        modified_logits = torch.tensor([[2.0, 0.0, 2.0]])
        baseline = F.log_softmax(baseline_logits, dim=-1)
        modified = F.log_softmax(modified_logits, dim=-1)

        raw = kl_divergence_value(modified, baseline, symmetric=True)
        one_way = kl_divergence_value(modified, baseline, symmetric=False)
        self.assertNotAlmostEqual(raw, one_way)
        self.assertGreaterEqual(raw, 1e-6)

        self.assertEqual(Settings().objective_exponent, 1.0)
        scorer = KLDivergence(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(objective_exponent=1.0 / 3.0),
        )
        scorer.prompts = []
        scorer._baseline_logprobs = baseline

        class Context:
            def get_logits(self, prompts: list[object]) -> torch.Tensor:
                return modified_logits

        score = scorer.get_score(cast(PluginContext, Context()))
        self.assertIsInstance(score, Score)
        self.assertAlmostEqual(score.value, raw)
        self.assertAlmostEqual(score.objective_value or 0.0, raw ** (1.0 / 3.0))
        self.assertIn(f"{raw:.4f}", score.md_display)

    def test_one_way_fractional_exponent_stays_real_when_kl_is_negative(self) -> None:
        self.assertAlmostEqual(kl_objective(-0.02, 1), -0.02)
        powered = kl_objective(-0.02, 1.0 / 3.0)
        self.assertIsInstance(powered, float)
        self.assertNotIsInstance(powered, complex)
        self.assertAlmostEqual(powered, (1e-6) ** (1.0 / 3.0))


if __name__ == "__main__":
    unittest.main()
