# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch

from heretic.model import massive_activation_dims


def _spiked_hidden_states(device: torch.device) -> tuple[torch.Tensor, ...]:
    """Four layers with one outlier at the first token."""
    layers: list[torch.Tensor] = []
    for _ in range(4):
        layer = torch.ones(1, 2, 16, device=device)
        layer[0, 0, 5] = 1_000_000.0
        layers.append(layer)
    return tuple(layers)


def _layers(
    spikes: dict[int, list[tuple[int, int, float]]], n_layers: int = 8
) -> tuple[torch.Tensor, ...]:
    hidden_states = []
    for layer_index in range(n_layers):
        layer = torch.ones(1, 4, 16)
        for position, dim, value in spikes.get(layer_index, []):
            layer[0, position, dim] = value
        hidden_states.append(layer)
    return tuple(hidden_states)


class MassiveActivationDimTests(unittest.TestCase):
    def test_persistent_outlier_is_reported_on_cpu(self) -> None:
        dims = massive_activation_dims(_spiked_hidden_states(torch.device("cpu")))

        self.assertEqual(dims.tolist(), [5])
        self.assertEqual(dims.device.type, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA or ROCm device")
    def test_persistent_outlier_is_reported_on_gpu(self) -> None:
        dims = massive_activation_dims(_spiked_hidden_states(torch.device("cuda")))

        self.assertEqual(dims.tolist(), [5])
        self.assertEqual(dims.device.type, "cpu")

    def test_spike_at_a_later_position_is_ignored(self) -> None:
        states = _layers({layer: [(1, 5, 1_000_000.0)] for layer in range(8)})

        self.assertEqual(massive_activation_dims(states).tolist(), [])

    def test_single_layer_spike_is_ignored(self) -> None:
        states = _layers({0: [(0, 5, 1_000_000.0)]})

        self.assertEqual(massive_activation_dims(states).tolist(), [])

    def test_two_nonconsecutive_layers_count(self) -> None:
        states = _layers({0: [(0, 5, 1_000_000.0)], 7: [(0, 5, 1_000_000.0)]})

        self.assertEqual(massive_activation_dims(states).tolist(), [5])


if __name__ == "__main__":
    unittest.main()
