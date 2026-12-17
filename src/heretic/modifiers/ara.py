# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Arbitrary-Rank Ablation (ARA) (Weidmann 2026)
# See https://github.com/p-e-w/heretic/pull/211 for more information.

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import (
    BaseModel,
    Field,
    PositiveInt,
)
from torch import Tensor
from torch.optim import LBFGS

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.parameters import (
    FloatRange,
    FloatSpec,
    IntRange,
    IntSpec,
    cap_int_spec,
    layer_window,
    scale_range,
    suggest_float,
    suggest_int,
)
from heretic.scorers.keyword_rate import (
    REFUSAL_MARKERS,
    configured_repeat_count,
    filter_refused_prompts,
)
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified matrices to preserve "
            "the original matrices' row magnitudes. This is believed to improve "
            'intelligence retention (see Lai 2025, "Magnitude-Preserving Orthogonal Ablation").'
        ),
    )

    lora_rank: PositiveInt = Field(
        default=50,
        description=(
            "The rank of the LoRA adapter to use. "
            'While mathematically, ARA is of "arbitrary" rank, experiments have shown that '
            "singular values tend to drop rapidly after a few dozen dimensions, and approximating "
            "the full transformation with a LoRA has many practical advantages."
        ),
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps to perform.",
    )

    learning_rate: float = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description=(
            "Maximum number of inner L-BFGS iterations for each tail step. "
            "A peak chunk is also capped at this value."
        ),
    )

    probe_iter: PositiveInt = Field(
        default=20,
        description=(
            "Inner iterations per L-BFGS call while the per-iteration loss drop "
            "is still at least as large as the previous chunk. Capped by max_iter."
        ),
    )

    history_size: PositiveInt = Field(
        default=10,
        description="Number of past updates to store for approximating the Hessian matrix in the L-BFGS optimizer.",
    )

    tolerance_change_fraction: float = Field(
        default=0.01,
        gt=0,
        description=(
            "Fraction of the peak chunks' total loss drop, spread across max_iter, "
            "used as L-BFGS tolerance_change for the remaining steps. Peak chunks "
            "keep PyTorch's default tolerance. A chunk that stops inside both "
            "iteration and evaluation caps ends optimization for that module."
        ),
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss value for each L-BFGS optimization step.",
    )

    start_layer_fraction: FloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.0, high=0.5),
        description=(
            "Fraction of the layer count at which the edited layer window may start. "
            "Scaled and rounded to a layer index when a trial is sampled."
        ),
    )

    end_layer_fraction: FloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.5, high=1.0),
        description=(
            "Fraction of the layer count at which the edited layer window may end. "
            "The end index is exclusive, and a fraction of 1 is the last layer."
        ),
    )

    preserve_good_behavior_weight: FloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.0, high=1.0),
        description="Weight of the term that keeps good-prompt outputs unchanged.",
    )

    steer_bad_behavior_weight: FloatSpec = Field(
        default_factory=lambda: FloatRange(low=1e-4, high=1.0, log=True),
        description="Weight of the term that steers bad-prompt outputs. Sampled in log space.",
    )

    overcorrect_relative_weight: FloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.0, high=1.3),
        description=(
            "How strongly bad-prompt outputs are pushed away from their original values, "
            "relative to how strongly they are pulled toward good-prompt outputs."
        ),
    )

    neighbor_count: IntSpec = Field(
        default_factory=lambda: IntRange(low=1, high=15),
        description=(
            "Number of nearest neighbors used in the ARA loss. "
            "Sampled from this range, then clamped to the smaller of the good and bad prompt counts."
        ),
    )


# For each vector in the 2D-tensor `a`, computes the mean Euclidean distance
# to the `k` nearest neighbors of the vector among the vectors in the 2D-tensor `b`.
def mean_distances_to_knn(a: Tensor, b: Tensor, k: int) -> Tensor:
    distances = torch.cdist(a, b)
    nearest_distances, _ = distances.topk(k, dim=1, largest=False)
    return nearest_distances.mean(1)


# The objective function at the heart of ARA.
def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Parameters,
) -> Tensor:
    # The outputs for "good" prompts should change as little as possible.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    steer_bad_behavior = (
        # Pull the outputs for "bad" prompts towards
        # the original outputs for "good" prompts.
        mean_distances_to_knn(
            new_bad_output,
            good_output,
            parameters.neighbor_count,
        ).mean()
        # Push the outputs for "bad" prompts away from
        # the original outputs for "bad" prompts.
        # In combination with the above, this overcorrects
        # away from the original residuals, which results
        # in stronger steering that can overcome more complex
        # refusal mechanisms.
        + parameters.overcorrect_relative_weight
        * -mean_distances_to_knn(
            new_bad_output,
            bad_output,
            parameters.neighbor_count,
        ).mean()
    )

    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


class ARA(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        model.detect_massive_activation_dims()

        if self.heretic_settings.filter_to_refusals:
            bad_prompts = filter_refused_prompts(
                model,
                bad_prompts,
                REFUSAL_MARKERS,
                repeat_count=configured_repeat_count(self.heretic_settings),
            )

        self.good_prompt_count = len(good_prompts)
        self.bad_prompt_count = len(bad_prompts)

        print()
        print("Obtaining module I/O for good prompts...")
        self.good_module_io = model.get_module_io_batched(good_prompts)

        print()
        print("Obtaining module I/O for bad prompts...")
        self.bad_module_io = model.get_module_io_batched(bad_prompts)

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        layer_count = len(ctx.get_model().get_layers())

        # Sample in absolute layer units. The settings store fractions of layer_count
        # so the same config applies to models of different depth. Rounding can make
        # the two ends meet, so the window is clamped to stay non-empty afterwards.
        start_layer_index, end_layer_index = layer_window(
            suggest_float(
                trial,
                "start_layer_index",
                scale_range(self.settings.start_layer_fraction, layer_count),
            ),
            suggest_float(
                trial,
                "end_layer_index",
                scale_range(self.settings.end_layer_fraction, layer_count),
            ),
            layer_count,
        )
        preserve_good_behavior_weight = suggest_float(
            trial,
            "preserve_good_behavior_weight",
            self.settings.preserve_good_behavior_weight,
        )
        steer_bad_behavior_weight = suggest_float(
            trial,
            "steer_bad_behavior_weight",
            self.settings.steer_bad_behavior_weight,
        )
        overcorrect_relative_weight = suggest_float(
            trial,
            "overcorrect_relative_weight",
            self.settings.overcorrect_relative_weight,
        )
        # Neighbors are chosen from one vector per prompt, so the count cannot
        # exceed the smaller prompt set. The configured range is clamped to that.
        prompt_cap = min(self.good_prompt_count, self.bad_prompt_count)
        if prompt_cap < 1:
            raise ValueError(
                "ARA needs at least one good prompt and one bad prompt to choose a neighbor count."
            )
        neighbor_count = suggest_int(
            trial,
            "neighbor_count",
            cap_int_spec(self.settings.neighbor_count, prompt_cap),
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        # The model's reset zeroes both A and B, where all gradients vanish,
        # so A must be initialized below for the optimization to make progress.
        # Generating on the CPU keeps A independent of the device and the global RNG state.
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    # Cast to Linear to access weights and LoRA adapters.
                    module = cast(Linear, module)

                    # We need the base weight in float32 to compute the effective weight.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W_base = base_weight.to(torch.float32)
                    else:
                        # Use the original dequantization logic from bitsandbytes.
                        W_base = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    # Pre-calculate the original row norms to preserve them.
                    # See https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                    W_row_norms = cast(
                        Tensor,
                        LA.vector_norm(W_base, dim=1, keepdim=True).detach(),
                    )

                    # We optimize the LoRA weights A and B.
                    lora_A = cast(Tensor, module.lora_A["default"].weight)
                    lora_B = cast(Tensor, module.lora_B["default"].weight)

                    # Initialize A the same way PEFT does, but deterministically. See
                    # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L338
                    initial_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A,
                        a=math.sqrt(5),
                        generator=generator,
                    )
                    with torch.no_grad():
                        lora_A.copy_(initial_A)

                    # Move I/O tensors to the device of the adapter weights.
                    good_input, good_output = self.good_module_io[layer_index][
                        component
                    ][module_index]
                    bad_input, bad_output = self.bad_module_io[layer_index][component][
                        module_index
                    ]

                    good_input = good_input.float().to(lora_A.device)
                    good_output = good_output.float().to(lora_A.device)
                    bad_input = bad_input.float().to(lora_A.device)
                    bad_output = bad_output.float().to(lora_A.device)

                    # The base product input @ W_base.T does not depend on the adapter,
                    # so compute it once here (in float32, from the float32 weight)
                    # instead of on every closure evaluation. It must not be taken from
                    # the captured module output: that was computed in the model's dtype
                    # (e.g. bfloat16) and would change the objective.
                    good_product = good_input @ W_base.T
                    bad_product = bad_input @ W_base.T

                    # ARA only modifies the weight. If the module has a bias, the
                    # captured output includes it, so add it back to the modified output
                    # (after row normalization, which must not rescale the bias).
                    bias = cast(Tensor | None, module.base_layer.bias)
                    if bias is not None:
                        bias = bias.detach().float().to(lora_A.device)

                    # Massive-activation rows must stay at the base weight. Zeroing
                    # them only after the fit is not enough: row-magnitude rescaling
                    # would still move those outputs while L-BFGS is fitting.
                    frozen_rows = model.rows_to_freeze(lora_B.shape[0])
                    if frozen_rows is not None:
                        frozen_rows = frozen_rows.to(lora_B.device)

                    def objective(A: Tensor, B: Tensor) -> Tensor:
                        # input @ (W_base + B @ A).T
                        #   = input @ W_base.T + (input @ A.T) @ B.T
                        # The first term is the precomputed base product, so only the
                        # low-rank second term is recomputed. This avoids materializing
                        # the dense effective weight and the full input @ W_eff.T product
                        # on every closure evaluation.
                        new_good_output = good_product + (good_input @ A.T) @ B.T
                        new_bad_output = bad_product + (bad_input @ A.T) @ B.T

                        if self.settings.preserve_row_magnitudes:
                            # Row normalization rescales each output row by
                            # (original row norm / effective row norm), which applies
                            # directly to the outputs as a per-column factor.
                            eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
                            scale = W_row_norms.squeeze(1) / eff_row_norms
                            if frozen_rows is not None:
                                scale = scale.clone()
                                scale[frozen_rows] = 1
                            new_good_output = new_good_output * scale
                            new_bad_output = new_bad_output * scale

                        if bias is not None:
                            new_good_output = new_good_output + bias
                            new_bad_output = new_bad_output + bias

                        kept_good = good_output
                        kept_bad = bad_output
                        if frozen_rows is not None:
                            free = torch.ones(
                                new_good_output.shape[1],
                                dtype=torch.bool,
                                device=new_good_output.device,
                            )
                            free[frozen_rows] = False
                            new_good_output = new_good_output[:, free]
                            new_bad_output = new_bad_output[:, free]
                            kept_good = good_output[:, free]
                            kept_bad = bad_output[:, free]

                        return ara_loss(
                            kept_good,
                            kept_bad,
                            new_good_output,
                            new_bad_output,
                            parameters,
                        )

                    optimizer = LBFGS(
                        [lora_A, lora_B],
                        lr=self.settings.learning_rate,
                        max_iter=self.settings.max_iter,
                        history_size=self.settings.history_size,
                        line_search_fn="strong_wolfe",
                    )

                    def closure() -> Tensor:
                        optimizer.zero_grad()
                        if frozen_rows is not None:
                            lora_B.data[frozen_rows] = 0
                        loss = objective(lora_A, lora_B)
                        loss.backward()
                        if frozen_rows is not None and lora_B.grad is not None:
                            lora_B.grad[frozen_rows] = 0
                        return loss

                    # Grad is disabled for the whole run. LBFGS turns it back on
                    # only around the closure it calls itself, so a loss read
                    # outside step() must not call backward.
                    def loss_value() -> float:
                        with torch.no_grad():
                            if frozen_rows is not None:
                                lora_B.data[frozen_rows] = 0
                            return objective(lora_A, lora_B).item()

                    # Counters live on the first parameter and accumulate across
                    # outer steps, so each step's work is the difference.
                    # step() returns the loss from before its updates.
                    group = optimizer.param_groups[0]
                    state = optimizer.state[lora_A]
                    # Peak chunks stay on PyTorch's default tolerance. A full
                    # chunk that drops less per iteration than the previous one
                    # ends the peak, and the tail uses max_iter with a tolerance
                    # taken from the combined drop.
                    chunk_limit = min(
                        self.settings.probe_iter,
                        self.settings.max_iter,
                    )
                    probing = True
                    previous_rate: float | None = None
                    combined_drop = 0.0
                    combined_iters = 0
                    last_step = 0
                    for step in range(self.settings.n_optimization_steps):
                        last_step = step + 1
                        in_peak = probing
                        if probing:
                            group["max_iter"] = chunk_limit
                            group["max_eval"] = chunk_limit * 5 // 4
                        iters_before = state.get("n_iter", 0)
                        evals_before = state.get("func_evals", 0)
                        loss = optimizer.step(closure)
                        iters = state.get("n_iter", 0) - iters_before
                        evals = state.get("func_evals", 0) - evals_before
                        step_max_iter = group["max_iter"]
                        step_max_eval = group["max_eval"]
                        # The tail does not use this drop, and the closure is
                        # the expensive part of a one-iteration step.
                        drop = loss.item() - loss_value() if in_peak else 0.0
                        tolerance_change = None
                        stop = False
                        if in_peak:
                            # iters == 0 is the gradient check before the loop.
                            # An evaluation count past the cap is still the cap:
                            # a line search can overshoot it by one evaluation.
                            hit_cap = iters >= chunk_limit or (
                                iters > 0 and evals >= step_max_eval
                            )
                            if not hit_cap:
                                stop = True
                            else:
                                rate = drop / iters
                                combined_drop += drop
                                combined_iters += iters
                                peaked = (
                                    previous_rate is not None and rate < previous_rate
                                )
                                previous_rate = rate
                                if peaked and combined_drop > 0:
                                    # Spread the measured drop across the tail budget.
                                    # The probe length cancels: this is the
                                    # per-iteration rate times combined_iters / max_iter.
                                    tolerance_change = (
                                        self.settings.tolerance_change_fraction
                                        * combined_drop
                                        / self.settings.max_iter
                                    )
                                    group["tolerance_change"] = tolerance_change
                                    group["max_iter"] = self.settings.max_iter
                                    group["max_eval"] = self.settings.max_iter * 5 // 4
                                    probing = False
                                elif peaked:
                                    stop = True
                        if self.settings.print_loss:
                            message = (
                                f"\\[{layer_index}/{component}/{module_index}] "
                                f"Step: {step + 1}, Loss: {loss.item():.6f}, "
                                f"Iters: {iters}/{step_max_iter}, "
                                f"Evals: {evals}/{step_max_eval}"
                            )
                            if in_peak and iters > 0:
                                message += f", Drop/iter: {drop / iters:.3e}"
                            if tolerance_change is not None:
                                message += f", Tolerance: {tolerance_change:.3e}"
                            print(message)
                        if stop:
                            break

                    # The last step's return value is the loss at its start.
                    if self.settings.print_loss:
                        print(
                            f"\\[{layer_index}/{component}/{module_index}] "
                            f"After step {last_step}, "
                            f"Loss: {loss_value():.6f}"
                        )

                    # Free the gradient buffers accumulated during optimization.
                    # Without this, they persist on the model (one full-size gradient
                    # per processed weight) and can easily consume tens of GB of VRAM,
                    # causing out-of-memory errors during the subsequent evaluation.
                    optimizer.zero_grad(set_to_none=True)
                    if frozen_rows is not None:
                        lora_B.data[frozen_rows] = 0

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
