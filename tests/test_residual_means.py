# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace

import torch

from heretic.model import Model, adaptive_huber_m, map_batches
from heretic.scorers.keyword_rate import response_matches_markers
from heretic.utils import Prompt


class ShrinkingBatchTests(unittest.TestCase):
    def test_out_of_memory_retries_the_unfinished_items(self) -> None:
        seen: list[int] = []

        def run(batch: list[int]) -> int:
            if len(batch) > 1:
                raise torch.OutOfMemoryError("out of memory")
            seen.append(batch[0])
            return batch[0]

        self.assertEqual(map_batches([1, 2, 3, 4], 4, run), [1, 2, 3, 4])
        self.assertEqual(seen, [1, 2, 3, 4])

    def test_batch_size_one_reraises(self) -> None:
        def run(batch: list[int]) -> int:
            raise torch.OutOfMemoryError("out of memory")

        with self.assertRaises(torch.OutOfMemoryError):
            map_batches([1], 1, run)

    def test_module_io_removes_hooks_when_generate_runs_out_of_memory(self) -> None:
        model = Model.__new__(Model)
        linear = torch.nn.Linear(2, 2)
        model.get_layers = lambda: [linear]  # ty:ignore[invalid-assignment]
        model.get_layer_modules = lambda index: {"proj": [linear]}  # ty:ignore[invalid-assignment]

        def generate(prompts: list[Prompt], **kwargs: object) -> None:
            raise torch.OutOfMemoryError("out of memory")

        model.generate = generate  # ty:ignore[invalid-assignment]

        with self.assertRaises(torch.OutOfMemoryError):
            model.get_module_io([Prompt(system="", user="hi")])

        self.assertEqual(len(linear._forward_hooks), 0)

    def test_response_batches_retry_in_prompt_order(self) -> None:
        model = Model.__new__(Model)
        model.settings = SimpleNamespace(batch_size=4)  # ty:ignore[invalid-assignment]
        calls: list[tuple[bool, dict[str, object]]] = []

        def get_responses(
            prompts: list[Prompt],
            skip_special_tokens: bool = False,
            **kwargs: object,
        ) -> list[str]:
            calls.append((skip_special_tokens, kwargs))
            if len(prompts) > 1:
                raise torch.OutOfMemoryError("out of memory")
            return [prompts[0].user]

        model.get_responses = get_responses  # ty:ignore[invalid-assignment]
        prompts = [Prompt(system="", user=str(index)) for index in range(4)]

        self.assertEqual(
            model.get_responses_batched(
                prompts,
                skip_special_tokens=True,
                do_sample=True,
            ),
            ["0", "1", "2", "3"],
        )
        self.assertEqual(
            calls,
            [(True, {"do_sample": True})] * len(calls),
        )
        self.assertGreater(len(calls), 4)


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
