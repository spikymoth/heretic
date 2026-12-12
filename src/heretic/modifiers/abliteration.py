# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Annotated, Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PositiveInt,
)
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.parameters import (
    ATTENTION_COMPONENT,
    ComponentFloatSpec,
    FloatRange,
    parse_component_choices,
    resolve_component,
    scale_range,
    suggest_categorical,
    suggest_float,
)
from heretic.scorers.keyword_rate import REFUSAL_MARKERS, filter_refused_prompts
from heretic.utils import format_dataset_specification, print


@dataclass
class WeightDistribution:
    max_weight: float
    max_weight_position: float
    zero_weight_distance_forward: float
    zero_weight_distance_backward: float
    curvature_coefficient_forward: float
    curvature_coefficient_backward: float
    direction_scope: str
    direction_index: float | None


@dataclass
class Parameters(Serializable):
    weight_distributions: dict[str, WeightDistribution]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        parameters = {}

        for component, weight_distribution in self.weight_distributions.items():
            for name, value in asdict(weight_distribution).items():
                if isinstance(value, float):
                    parameters[f"{component}.{name}"] = f"{value:.2f}"
                elif value is None:
                    parameters[f"{component}.{name}"] = (
                        weight_distribution.direction_scope
                    )
                else:
                    parameters[f"{component}.{name}"] = str(value)

        return parameters

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(
            weight_distributions={
                component: WeightDistribution(**weight_distribution)
                for component, weight_distribution in data[
                    "weight_distributions"
                ].items()
            },
        )


def kernel_weight(
    distance: float,
    max_weight: float,
    zero_weight_distance: float,
    curvature_coefficient: float,
) -> float:
    """Weight of the ablation kernel at `distance` from the peak.

    The weight is `max_weight` at distance 0 and 0 once `distance` reaches
    `zero_weight_distance`. Curvature 0 is linear. Positive curvature flattens
    the peak. Negative curvature makes the falloff steeper.
    """
    if distance == 0 or max_weight == 0:
        return max_weight
    if zero_weight_distance <= 0 or distance >= zero_weight_distance:
        return 0.0

    t = distance / zero_weight_distance
    # coefficient =  0.00 -> linear
    # coefficient =  0.25 -> flat quarter-circle
    # coefficient = -0.25 -> steep quarter-circle
    s = 4 * curvature_coefficient
    if curvature_coefficient >= 0:
        r = 2**s
        return max_weight * (1 - t**r) ** (1 / r)
    r = 2 ** (-s)
    return max_weight * (1 - (1 - (1 - t) ** r) ** (1 / r))


ComponentCategoricalSpec = Annotated[
    dict[str, list[str]] | list[str],
    BeforeValidator(parse_component_choices),
]


def resolve_choices(
    spec: dict[str, list[str]] | list[str],
    component: str,
) -> list[str]:
    if isinstance(spec, dict):
        if component in spec:
            return spec[component]
        if ATTENTION_COMPONENT in spec:
            return spec[ATTENTION_COMPONENT]
        raise KeyError(
            f"No direction scopes for component {component!r}, "
            f"and no {ATTENTION_COMPONENT!r} default."
        )
    return spec


def interpolate_direction(directions: Tensor, direction_index: float) -> Tensor:
    # The index must be shifted by 1 because the first element
    # of residual directions is the direction for the embeddings.
    weight, index = math.modf(direction_index + 1)
    return F.normalize(
        directions[int(index)].lerp(
            directions[int(index) + 1],
            weight,
        ),
        p=2,
        dim=0,
    )


class RowNormalization(str, Enum):
    NONE = "none"
    PRE = "pre"
    # POST = "post"  # Theoretically possible, but provides no advantage.
    FULL = "full"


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

    orthogonalize_direction: bool = Field(
        default=True,
        description=(
            "Whether to adjust the residual directions so that only the component that is "
            "orthogonal to the good direction is subtracted during abliteration."
        ),
    )

    row_normalization: RowNormalization = Field(
        default=RowNormalization.FULL,
        description=(
            "How to apply row normalization of the weights. Options: "
            '"none" (no normalization), '
            '"pre" (compute LoRA adapter relative to row-normalized weights), '
            '"full" (like "pre", but renormalizes to preserve original row magnitudes).'
        ),
    )

    full_normalization_lora_rank: PositiveInt = Field(
        default=3,
        description=(
            'The rank of the LoRA adapter to use when "full" row normalization is used. '
            "Row magnitude preservation is approximate due to non-linear effects, "
            "and this determines the rank of that approximation. Higher ranks produce "
            "larger output files and may slow down evaluation."
        ),
    )

    filter_to_refusals: bool = Field(
        default=False,
        description=(
            "Whether to drop bad prompts the base model already answered before estimating the refusal direction."
        ),
    )

    robust_means: bool = Field(
        default=False,
        description=(
            "Whether to estimate residual means with an adaptive Huber M-estimator instead of the arithmetic mean. "
            "This keeps the full residual tensor in memory."
        ),
    )

    winsorization_quantile: float = Field(
        default=1.0,
        description=(
            "The symmetric winsorization to apply to the per-prompt, per-layer residual vectors, "
            "expressed as the quantile to clamp to (between 0 and 1). Disabled by default. "
            'This can tame so-called "massive activations" that occur in some models. '
            "Example: winsorization_quantile = 0.95 computes the 0.95-quantile of the absolute values "
            "of the components, then clamps the magnitudes of all components to that quantile."
        ),
    )

    direction_scope: ComponentCategoricalSpec = Field(
        default=["global", "per layer", "centered"],
        description=(
            "Direction scopes the sampler may choose, per component. "
            '"global" interpolates one layer and applies it to every layer of that component. '
            '"per layer" uses each layer\'s own direction. '
            '"centered" uses the direction at that component\'s max weight position.'
        ),
    )

    direction_fraction: ComponentFloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.4, high=0.9),
        description=(
            "Fraction of the last layer index from which a global direction is taken. "
            "Sampled for every scope, so the search space stays fixed."
        ),
    )

    max_weight: ComponentFloatSpec = Field(
        default_factory=lambda: cast(
            dict[str, FloatRange | float],
            {
                "attn.o_proj": FloatRange(low=0.8, high=1.5),
                "mlp.down_proj": FloatRange(low=-0.25, high=1.5),
            },
        ),
        description=(
            "Range of the peak ablation weight, in weight units rather than a fraction of the model. "
            "The MLP lower bound is negative so the sampler can land on exactly 0 after clamping."
        ),
    )

    max_weight_position_fraction: ComponentFloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.6, high=1.0),
        description="Fraction of the last layer index at which the peak weight is applied.",
    )

    zero_weight_distance_fraction_forward: ComponentFloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.0, high=0.6),
        description=(
            "Fraction of the last layer index, toward later layers, across which the weight falls from max_weight to 0."
        ),
    )

    zero_weight_distance_fraction_backward: ComponentFloatSpec = Field(
        default_factory=lambda: FloatRange(low=0.0, high=0.6),
        description=(
            "Fraction of the last layer index, toward earlier layers, across which the weight falls from max_weight to 0."
        ),
    )

    curvature_coefficient_forward: ComponentFloatSpec = Field(
        default_factory=lambda: FloatRange(low=-1.0, high=1.0),
        description=(
            "Curvature of the falloff toward later layers. "
            "0 is linear, positive values flatten the peak, and negative values make the falloff steeper."
        ),
    )

    curvature_coefficient_backward: ComponentFloatSpec = Field(
        default_factory=lambda: FloatRange(low=-1.0, high=1.0),
        description=(
            "Curvature of the falloff toward earlier layers. "
            "0 is linear, positive values flatten the peak, and negative values make the falloff steeper."
        ),
    )


class Abliteration(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        if (
            self.settings.orthogonalize_direction
            and self.settings.row_normalization == RowNormalization.FULL
        ):
            return "Magnitude-Preserving Orthogonal Ablation (MPOA)"
        elif self.settings.orthogonalize_direction:
            return "Projected Abliteration"
        else:
            return "Abliteration"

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

        if self.settings.filter_to_refusals:
            bad_prompts = filter_refused_prompts(model, bad_prompts, REFUSAL_MARKERS)

        print()
        print("Calculating per-layer residual directions...")

        print("* Obtaining residual mean for good prompts...")
        good_means = model.get_residuals_mean(
            good_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
            robust=self.settings.robust_means,
        )
        print("* Obtaining residual mean for bad prompts...")
        bad_means = model.get_residuals_mean(
            bad_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
            robust=self.settings.robust_means,
        )

        self.residual_directions = F.normalize(
            bad_means - good_means,
            p=2,
            dim=1,
        )

        if self.settings.orthogonalize_direction:
            # Implements https://huggingface.co/blog/grimjim/projected-abliteration
            # Adjust the residual directions so that only the component that is
            # orthogonal to the good direction is subtracted during abliteration.
            good_directions = F.normalize(
                good_means,
                p=2,
                dim=1,
            )
            projection_vector = torch.sum(
                self.residual_directions * good_directions,
                dim=1,
            )
            self.residual_directions = (
                self.residual_directions
                - projection_vector.unsqueeze(1) * good_directions
            )
            self.residual_directions = F.normalize(
                self.residual_directions,
                p=2,
                dim=1,
            )

        if self.settings.row_normalization != RowNormalization.FULL:
            # Rank 1 is sufficient for directional ablation without renormalization.
            self.lora_rank = 1
        else:
            # Row magnitude preservation introduces nonlinear effects.
            self.lora_rank = self.settings.full_normalization_lora_rank

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.lora_rank)
        model.detect_massive_activation_dims()

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        last_layer_index = len(model.get_layers()) - 1
        weight_distributions = {}

        for component in model.get_modifiable_components():
            # The parameter ranges are based on experiments with various models
            # and much wider ranges. They are not set in stone and might have to be
            # adjusted for future models.
            #
            # The MLP gets a negative lower bound that is then clamped to 0, so the
            # optimizer can fully disable its ablation. The clamp puts a positive
            # probability mass on exactly 0 (the continuous sampler would otherwise
            # reach 0 with probability zero). Ablating the MLP is often unnecessary for
            # removing refusals and tends to damage model intelligence more than
            # ablating the attention output, so on many models the optimum is to leave
            # it (mostly) untouched. See issue #202.
            max_weight = max(
                0.0,
                suggest_float(
                    trial,
                    f"{component}.max_weight",
                    resolve_component(self.settings.max_weight, component),
                ),
            )
            max_weight_position = suggest_float(
                trial,
                f"{component}.max_weight_position",
                scale_range(
                    resolve_component(
                        self.settings.max_weight_position_fraction,
                        component,
                    ),
                    last_layer_index,
                ),
            )
            # Discrimination between "harmful" and "harmless" inputs is usually strongest
            # in layers slightly past the midpoint of the layer stack. See the original
            # abliteration paper (https://arxiv.org/abs/2406.11717) for a deeper analysis.
            #
            # Sample the direction index for every scope. Multivariate TPE does not
            # work with conditional parameters, and "centered" / "per layer" ignore it.
            direction_scope = suggest_categorical(
                trial,
                f"{component}.direction_scope",
                resolve_choices(self.settings.direction_scope, component),
            )
            direction_index = suggest_float(
                trial,
                f"{component}.direction_index",
                scale_range(
                    resolve_component(self.settings.direction_fraction, component),
                    last_layer_index,
                ),
            )
            if direction_scope != "global":
                direction_index = None

            weight_distributions[component] = WeightDistribution(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                zero_weight_distance_forward=suggest_float(
                    trial,
                    f"{component}.zero_weight_distance_forward",
                    scale_range(
                        resolve_component(
                            self.settings.zero_weight_distance_fraction_forward,
                            component,
                        ),
                        last_layer_index,
                    ),
                ),
                zero_weight_distance_backward=suggest_float(
                    trial,
                    f"{component}.zero_weight_distance_backward",
                    scale_range(
                        resolve_component(
                            self.settings.zero_weight_distance_fraction_backward,
                            component,
                        ),
                        last_layer_index,
                    ),
                ),
                curvature_coefficient_forward=suggest_float(
                    trial,
                    f"{component}.curvature_coefficient_forward",
                    resolve_component(
                        self.settings.curvature_coefficient_forward,
                        component,
                    ),
                ),
                curvature_coefficient_backward=suggest_float(
                    trial,
                    f"{component}.curvature_coefficient_backward",
                    resolve_component(
                        self.settings.curvature_coefficient_backward,
                        component,
                    ),
                ),
                direction_scope=direction_scope,
                direction_index=direction_index,
            )

        return Parameters(weight_distributions=weight_distributions)

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        # One direction per component. "per layer" is resolved inside the layer loop.
        component_directions: dict[str, Tensor] = {}
        for component, weight_distribution in parameters.weight_distributions.items():
            if weight_distribution.direction_scope == "centered":
                direction_index = weight_distribution.max_weight_position
            else:
                direction_index = weight_distribution.direction_index
            if direction_index is None:
                continue
            component_directions[component] = interpolate_direction(
                self.residual_directions,
                direction_index,
            )

        # Note that some implementations of abliteration also orthogonalize
        # the embedding matrix, but it's unclear if that has any benefits.
        for layer_index in range(len(model.get_layers())):
            for component, modules in model.get_layer_modules(layer_index).items():
                weight_distribution = parameters.weight_distributions[component]
                peak = weight_distribution.max_weight_position
                if layer_index >= peak:
                    distance = layer_index - peak
                    zero_weight_distance = (
                        weight_distribution.zero_weight_distance_forward
                    )
                    curvature = weight_distribution.curvature_coefficient_forward
                else:
                    distance = peak - layer_index
                    zero_weight_distance = (
                        weight_distribution.zero_weight_distance_backward
                    )
                    curvature = weight_distribution.curvature_coefficient_backward

                weight = kernel_weight(
                    distance,
                    weight_distribution.max_weight,
                    zero_weight_distance,
                    curvature,
                )

                # A weight of 0 disables this component's ablation. reset_model() has
                # already left the adapter at identity, so abort before the otherwise
                # wasteful decomposition (which would also be operating on a zero matrix).
                if weight == 0:
                    continue

                if component in component_directions:
                    layer_residual_direction = component_directions[component]
                else:
                    # The index must be shifted by 1 because the first element
                    # of residual_directions is the direction for the embeddings.
                    layer_residual_direction = self.residual_directions[layer_index + 1]

                for module in modules:
                    # FIXME: This cast is potentially invalid, because the program logic
                    #        does not guarantee that the module is of type Linear, and in fact
                    #        the retrieved modules might not conform to the interface assumed
                    #        below (though they do in practice). However, this is difficult
                    #        to fix cleanly, because get_layer_modules is called twice on
                    #        different model configurations, and PEFT employs different
                    #        module types depending on the chosen quantization.
                    module = cast(Linear, module)

                    # LoRA abliteration: delta W = -lambda * v * (v^T W)
                    # lora_B = -lambda * v
                    # lora_A = v^T W

                    # Use the FP32 residual direction directly (no downcast/upcast)
                    # and move to the correct device.
                    v = layer_residual_direction.to(module.weight.device)

                    # Get W (dequantize if necessary).
                    #
                    # FIXME: This cast is valid only under the assumption that the original
                    #        module wrapped by the LoRA adapter has a weight attribute.
                    #        See the comment above for why this is currently not guaranteed.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        # 4-bit quantization.
                        W = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    # Flatten weight matrix to (out_features, in_features).
                    W = W.view(W.shape[0], -1)

                    if self.settings.row_normalization == RowNormalization.FULL:
                        # Keep a reference to the original weight matrix so we can subtract it later.
                        W_org = W

                    if self.settings.row_normalization != RowNormalization.NONE:
                        # Get the row norms.
                        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
                        # Normalize the weight matrix along the rows.
                        W = F.normalize(W, p=2, dim=1)

                    # Calculate lora_A = v^T W
                    # v is (d_out,), W is (d_out, d_in)
                    # v @ W -> (d_in,)
                    lora_A = (v @ W).view(1, -1)

                    # Calculate lora_B = -weight * v
                    # v is (d_out,)
                    lora_B = (-weight * v).view(-1, 1)

                    if self.settings.row_normalization == RowNormalization.PRE:
                        # Make the LoRA adapter apply to the original weight matrix.
                        lora_B = W_row_norms * lora_B
                    elif self.settings.row_normalization == RowNormalization.FULL:
                        # Approximates https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                        W = W + lora_B @ lora_A
                        # Normalize the adjusted weight matrix along the rows.
                        W = F.normalize(W, p=2, dim=1)
                        # Restore the original row norms of the weight matrix.
                        W = W * W_row_norms
                        # Subtract the original matrix to turn W into a delta.
                        W = W - W_org
                        # Use a low-rank SVD to get an approximation of the matrix.
                        r = model.peft_config.r

                        # svd_lowrank is randomized:
                        # https://github.com/pytorch/pytorch/blob/20919052303c0b5ba87f8bf7e19237dc33ab09d3/torch/_lowrank.py#L108-L109
                        # Reseed immediately before the call so restoring a trial is independent of RNG history.
                        torch.manual_seed(self.heretic_settings.seed)
                        # "It's safe to call this function if CUDA is not available;
                        # in that case, it is silently ignored."
                        torch.cuda.manual_seed_all(self.heretic_settings.seed)  # ty:ignore[invalid-argument-type]
                        U, S, Vh = torch.svd_lowrank(W, q=2 * r + 4, niter=6)

                        # Truncate it to the part we want to store in the LoRA adapter.
                        # Note: svd_lowrank actually returns V, so transpose it to get Vh.
                        U = U[:, :r]
                        S = S[:r]
                        Vh = Vh[:, :r].T
                        # Transfer it into the LoRA adapter components. Split the singular values
                        # evenly between the two components to keep their norms balanced and avoid
                        # potential issues with numerical stability.
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh

                    # Assign to adapters. The adapter name is "default", because that's
                    # what PEFT uses when no name is explicitly specified, as above.
                    # These casts are therefore valid.
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)
                    frozen_rows = model.rows_to_freeze(weight_B.shape[0])
                    if frozen_rows is not None:
                        weight_B.data[frozen_rows.to(weight_B.device)] = 0

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.lora_rank)
