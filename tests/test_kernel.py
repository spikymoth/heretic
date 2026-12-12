# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

from heretic.modifiers.abliteration import kernel_weight


class KernelWeightTests(unittest.TestCase):
    def test_peak_and_past_the_zero_distance(self) -> None:
        self.assertEqual(kernel_weight(0.0, 1.2, 4.0, 0.0), 1.2)
        self.assertEqual(kernel_weight(4.0, 1.2, 4.0, 0.5), 0.0)
        self.assertEqual(kernel_weight(5.0, 1.2, 4.0, -0.5), 0.0)
        self.assertEqual(kernel_weight(1.0, 1.2, 0.0, 0.0), 0.0)

    def test_zero_curvature_is_linear(self) -> None:
        self.assertAlmostEqual(kernel_weight(2.0, 1.0, 4.0, 0.0), 0.5)

    def test_positive_curvature_flattens_the_peak(self) -> None:
        linear = kernel_weight(1.0, 1.0, 4.0, 0.0)
        flat = kernel_weight(1.0, 1.0, 4.0, 1.0)
        self.assertGreater(flat, linear)

    def test_negative_curvature_steepens_the_falloff(self) -> None:
        linear = kernel_weight(1.0, 1.0, 4.0, 0.0)
        steep = kernel_weight(1.0, 1.0, 4.0, -1.0)
        self.assertLess(steep, linear)


if __name__ == "__main__":
    unittest.main()
