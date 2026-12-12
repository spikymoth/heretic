# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import cast

import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from torch import Tensor, nn

from heretic.config import InitOnlySettings
from heretic.model import Model, massive_activation_dims
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as AraSettings


def _spiked_hidden_states() -> tuple[Tensor, ...]:
    """Eight layers, two first-token outliers, so the detector returns both."""
    hidden_states = []
    for _ in range(8):
        layer = torch.ones(1, 4, 16)
        layer[0, 0, 5] = 1_000_000.0
        layer[0, 0, 9] = 1_000_000.0
        hidden_states.append(layer)
    return tuple(hidden_states)


class _Probe:
    """Just enough of a model for ARA to ask which output rows to leave fixed."""

    def __init__(self, modules: dict[str, list[Linear]], hidden_size: int) -> None:
        dims = massive_activation_dims(_spiked_hidden_states())
        self.massive_dims = dims
        self.massive_hidden_size = hidden_size
        self._modules = modules

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Linear]]:
        del layer_index
        return self._modules

    rows_to_freeze = Model.rows_to_freeze


class _Context:
    def __init__(self, model: _Probe) -> None:
        self._model = model

    def get_model(self) -> _Probe:
        return self._model


def _weight(layer: Linear) -> Tensor:
    return cast(Tensor, layer.base_layer.weight)


def _bias(layer: Linear) -> Tensor | None:
    return cast(Tensor | None, layer.base_layer.bias)


def _adapter(layer: Linear, side: str) -> Tensor:
    matrices = layer.lora_A if side == "A" else layer.lora_B
    return cast(Tensor, matrices["default"].weight)


def _lora_linear(d_in: int, d_out: int, rank: int, bias: bool) -> Linear:
    base = nn.Linear(d_in, d_out, bias=bias)
    with torch.no_grad():
        base.weight.normal_()
        if bias:
            cast(Tensor, base.bias).zero_()
    # PEFT trains only the adapter. A base weight that requires grad would
    # put the precomputed input @ W.T product on the autograd graph, and
    # L-BFGS would try to backward through it twice.
    base.weight.requires_grad_(False)
    if bias:
        cast(Tensor, base.bias).requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0, bias="none")
    layer = Linear(base, "default", config, r=rank, lora_alpha=rank)
    _adapter(layer, "A").requires_grad_(True)
    _adapter(layer, "B").requires_grad_(True)
    return layer


def _fit(
    layer: Linear,
    good_input: Tensor,
    bad_input: Tensor,
    *,
    hidden_size: int,
    preserve_row_magnitudes: bool,
) -> None:
    weight = _weight(layer)
    bias = _bias(layer)

    def project(inputs: Tensor) -> Tensor:
        return torch.nn.functional.linear(inputs, weight, bias).detach()

    good_output = project(good_input)
    bad_output = project(bad_input)
    probe = _Probe({"attn.o_proj": [layer]}, hidden_size)
    ara = ARA(
        heretic_settings=InitOnlySettings(model="stub", seed=7),
        settings=AraSettings(
            preserve_row_magnitudes=preserve_row_magnitudes,
            lora_rank=int(_adapter(layer, "A").shape[0]),
            n_optimization_steps=2,
            max_iter=5,
            history_size=5,
            learning_rate=1.0,
        ),
    )
    ara.good_module_io = [{"attn.o_proj": {0: (good_input, good_output)}}]
    ara.bad_module_io = [{"attn.o_proj": {0: (bad_input, bad_output)}}]
    ara.modify_model(
        _Context(probe),  # ty: ignore[invalid-argument-type]
        Parameters(
            start_layer_index=0,
            end_layer_index=1,
            preserve_good_behavior_weight=1.0,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.3,
            neighbor_count=2,
        ),
    )


class AraMassiveActivationTests(unittest.TestCase):
    def test_frozen_rows_stay_at_the_base_output(self) -> None:
        dims = massive_activation_dims(_spiked_hidden_states())
        self.assertEqual(dims.tolist(), [5, 9])

        d_in, d_out, rank, n = 24, 16, 4, 6
        generator = torch.Generator().manual_seed(1)
        good_input = torch.randn(n, d_in, generator=generator)
        bad_input = torch.randn(n, d_in, generator=generator)
        free = torch.ones(d_out, dtype=torch.bool)
        free[dims] = False

        def fitted_adapter(spike_scale: float, preserve: bool) -> tuple[Tensor, Tensor]:
            torch.manual_seed(0)
            layer = _lora_linear(d_in, d_out, rank, bias=True)
            with torch.no_grad():
                _weight(layer)[dims] *= spike_scale
            _fit(
                layer,
                good_input,
                bad_input,
                hidden_size=d_out,
                preserve_row_magnitudes=preserve,
            )
            adapter_b = _adapter(layer, "B").detach()
            with torch.no_grad():
                edited = layer(good_input)
                base = torch.nn.functional.linear(
                    good_input,
                    _weight(layer),
                    _bias(layer),
                )
            self.assertTrue(torch.isfinite(edited).all())
            self.assertEqual(adapter_b[dims].abs().max().item(), 0.0)
            self.assertTrue(
                torch.allclose(edited[:, dims], base[:, dims], atol=0.0, rtol=0.0)
            )
            self.assertGreater(adapter_b[free].abs().max().item(), 0.0)
            return adapter_b[free].clone(), edited[:, free].clone()

        # The spiked columns are left out of the loss, so making them enormous
        # must not change the fit on the other columns. Row-magnitude
        # rescaling is the path that would otherwise move those outputs.
        quiet_b, quiet_out = fitted_adapter(1.0, preserve=True)
        huge_b, huge_out = fitted_adapter(1_000_000.0, preserve=True)
        self.assertTrue(torch.allclose(quiet_b, huge_b, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(quiet_out, huge_out, atol=1e-4, rtol=1e-4))

        unscaled_b, _ = fitted_adapter(1.0, preserve=False)
        scaled_b, _ = fitted_adapter(1_000_000.0, preserve=False)
        self.assertTrue(torch.allclose(unscaled_b, scaled_b, atol=1e-5, rtol=1e-5))

    def test_narrower_projection_is_not_frozen(self) -> None:
        d_in, d_out, rank, n = 24, 7, 4, 6
        generator = torch.Generator().manual_seed(1)
        good_input = torch.randn(n, d_in, generator=generator)
        bad_input = torch.randn(n, d_in, generator=generator)
        layer = _lora_linear(d_in, d_out, rank, bias=False)
        _fit(
            layer,
            good_input,
            bad_input,
            hidden_size=16,
            preserve_row_magnitudes=True,
        )
        adapter_b = _adapter(layer, "B").detach()
        self.assertTrue(torch.isfinite(adapter_b).all())
        self.assertGreater(adapter_b.abs().max().item(), 0.0)
        with torch.no_grad():
            edited = layer(good_input)
            base = torch.nn.functional.linear(good_input, _weight(layer))
        self.assertTrue(torch.isfinite(edited).all())
        self.assertGreater((edited - base).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
