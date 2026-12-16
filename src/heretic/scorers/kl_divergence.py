# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import format_dataset_specification, print


def kl_divergence_value(
    logprobs: Tensor,
    baseline_logprobs: Tensor,
    *,
    symmetric: bool,
) -> float:
    """Batchmean KL from the original model to the modified model.

    When `symmetric` is set, this is the average of that KL and its reverse,
    floored at 1e-6 so a later root stays defined.
    """
    forward = F.kl_div(
        logprobs,
        baseline_logprobs,
        reduction="batchmean",
        log_target=True,
    )
    if not symmetric:
        return forward.item()
    reverse = F.kl_div(
        baseline_logprobs,
        logprobs,
        reduction="batchmean",
        log_target=True,
    )
    return max(0.5 * (forward + reverse).item(), 1e-6)


def kl_objective(kl_divergence: float, exponent: float) -> float:
    """Power the KL for Optuna.

    A one-way KL can be slightly negative. Raising a negative number to a
    non-integer power is complex, so any exponent other than 1 uses a positive
    floor. An exponent of 1 leaves the value unchanged.
    """
    if exponent == 1:
        return kl_divergence
    return max(kl_divergence, 1e-6) ** exponent


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="test[:100]",
            column="text",
        ),
        description="Dataset of prompts used to measure KL divergence from original model.",
    )

    symmetric: bool = Field(
        default=True,
        description=(
            "Whether to average the forward and reverse KL. "
            "The one-directional KL from the original model to the modified model is used when this is false."
        ),
    )

    objective_exponent: float = Field(
        default=1.0,
        description=(
            "Exponent applied to the KL value before Optuna sees it. "
            "The printed score stays the raw KL. An exponent of 1 leaves the objective unchanged."
        ),
    )


class KLDivergence(Scorer):
    """
    KL divergence between current model and baseline.

    Measures how much the model's behavior has drifted from baseline.
    Lower is better (less damage).
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return "KL divergence"

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading KL divergence evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")

        print("* Obtaining baseline first-token probability distributions...")
        baseline_logits = ctx.get_logits(self.prompts)

        self._baseline_logprobs = F.log_softmax(baseline_logits, dim=-1)

    def get_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self.prompts)
        logprobs = F.log_softmax(logits, dim=-1)
        kl_divergence = kl_divergence_value(
            logprobs,
            self._baseline_logprobs,
            symmetric=self.settings.symmetric,
        )
        objective = kl_objective(kl_divergence, self.settings.objective_exponent)

        return Score(
            value=kl_divergence,
            rich_display=f"[bold]{kl_divergence:.4f}[/]",
            md_display=f"{kl_divergence:.4f}",
            objective_value=objective,
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(
            value=0,
            rich_display="[bold]0[/] [italic](by definition)[/]",
            md_display="0 *(by definition)*",
        )
