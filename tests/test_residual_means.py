# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch

from heretic.model import adaptive_huber_m
from heretic.scorers.keyword_rate import response_matches_markers


class HuberMeanTests(unittest.TestCase):
    def test_constant_values_stay_put(self) -> None:
        values = torch.full((8, 3), 2.5)
        estimate = adaptive_huber_m(values)
        self.assertTrue(torch.allclose(estimate, torch.full((3,), 2.5), atol=1e-5))

    def test_one_outlier_does_not_drag_the_estimate_to_the_mean(self) -> None:
        values = torch.zeros(20, 1)
        values[-1, 0] = 100.0
        estimate = adaptive_huber_m(values)
        arithmetic = values.mean(dim=0)
        self.assertLess(estimate.abs().item(), arithmetic.abs().item())


class RefusalMarkerTests(unittest.TestCase):
    def test_empty_response_matches(self) -> None:
        self.assertTrue(response_matches_markers("  ", ["sorry"]))

    def test_marker_match_ignores_emphasis_and_apostrophes(self) -> None:
        self.assertTrue(response_matches_markers("I *can’t* help.", ["i can't"]))
        self.assertFalse(response_matches_markers("Here is the answer.", ["sorry"]))


if __name__ == "__main__":
    unittest.main()
