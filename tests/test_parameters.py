# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import Annotated, Any, cast

from optuna import Trial
from pydantic import BaseModel, BeforeValidator, ValidationError

from heretic.parameters import (
    CategoricalSpec,
    ComponentFloatSpec,
    FloatRange,
    FloatSpec,
    IntRange,
    IntSpec,
    cap_int_spec,
    floored_distance,
    layer_window,
    parse_component_choices,
    resolve_component,
    scale_range,
    suggest_categorical,
    suggest_float,
    suggest_int,
)
from heretic.utils import format_validation_location


class FakeTrial:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        log: bool = False,
    ) -> float:
        self.calls.append(("float", name, low, high, log))
        return (low + high) / 2

    def suggest_int(self, name: str, low: int, high: int) -> int:
        self.calls.append(("int", name, low, high))
        return low

    def suggest_categorical(self, name: str, choices: list[str]) -> str:
        self.calls.append(("categorical", name, tuple(choices)))
        return choices[0]


class SpecModel(BaseModel):
    value: FloatSpec
    component: ComponentFloatSpec
    choices: CategoricalSpec


class ParameterSpecTests(unittest.TestCase):
    def test_float_range_rejects_inverted_and_nonpositive_log_bounds(self) -> None:
        with self.assertRaisesRegex(ValidationError, "must be <="):
            FloatRange(low=1.0, high=0.0)
        with self.assertRaisesRegex(ValidationError, "must be positive"):
            FloatRange(low=0.0, high=1.0, log=True)

    def test_specs_accept_a_fixed_value_a_range_and_a_component_map(self) -> None:
        parsed = SpecModel.model_validate(
            {
                "value": {"low": 0.4, "high": 0.9},
                "component": {
                    "attn.o_proj": 0.5,
                    "mlp.down_proj": {"low": -0.25, "high": 1.5, "log": False},
                },
                "choices": "global",
            }
        )

        self.assertEqual(parsed.value, FloatRange(low=0.4, high=0.9))
        component = parsed.component
        self.assertIsInstance(component, dict)
        assert isinstance(component, dict)
        self.assertEqual(component["attn.o_proj"], 0.5)
        self.assertEqual(
            component["mlp.down_proj"],
            FloatRange(low=-0.25, high=1.5),
        )
        self.assertEqual(parsed.choices, ["global"])

    def test_suggest_float_skips_the_trial_for_a_fixed_value_and_a_collapsed_range(
        self,
    ) -> None:
        trial = FakeTrial()

        self.assertEqual(suggest_float(cast(Trial, trial), "fixed", 0.25), 0.25)
        collapsed = suggest_float(
            cast(Trial, trial),
            "collapsed",
            FloatRange(low=0.5, high=0.5),
        )
        self.assertEqual(collapsed, 0.5)
        self.assertEqual(trial.calls, [])

    def test_suggest_float_forwards_the_log_flag(self) -> None:
        trial = FakeTrial()
        spec = FloatRange(low=1e-4, high=1.0, log=True)

        self.assertEqual(
            suggest_float(cast(Trial, trial), "weight", spec),
            (1e-4 + 1.0) / 2,
        )
        self.assertEqual(trial.calls, [("float", "weight", 1e-4, 1.0, True)])

    def test_suggest_categorical_skips_a_single_choice(self) -> None:
        trial = FakeTrial()

        self.assertEqual(
            suggest_categorical(cast(Trial, trial), "scope", ["per layer"]),
            "per layer",
        )
        self.assertEqual(trial.calls, [])

        self.assertEqual(
            suggest_categorical(cast(Trial, trial), "scope", ["global", "per layer"]),
            "global",
        )
        self.assertEqual(
            trial.calls,
            [("categorical", "scope", ("global", "per layer"))],
        )

    def test_component_map_falls_back_to_attention(self) -> None:
        spec: dict[str, FloatRange | float] = {
            "attn.o_proj": FloatRange(low=0.8, high=1.5),
            "mlp.down_proj": FloatRange(low=-0.25, high=1.5),
        }

        self.assertEqual(
            resolve_component(spec, "mlp.down_proj"),
            FloatRange(low=-0.25, high=1.5),
        )
        self.assertEqual(
            resolve_component(spec, "some.new_proj"),
            FloatRange(low=0.8, high=1.5),
        )
        self.assertEqual(
            resolve_component(FloatRange(low=0.0, high=1.0), "mlp.down_proj"),
            FloatRange(low=0.0, high=1.0),
        )

    def test_scale_range_keeps_a_fixed_fraction_fixed(self) -> None:
        scaled = scale_range(FloatRange(low=0.4, high=0.9), 10)
        self.assertEqual(scaled, FloatRange(low=4.0, high=9.0))
        self.assertEqual(scale_range(0.5, 10), FloatRange(low=5.0, high=5.0))

    def test_layer_window_is_non_empty_and_treats_one_as_the_stack_end(self) -> None:
        self.assertEqual(layer_window(0.0, 16.0, 32), (0, 16))
        self.assertEqual(layer_window(16.0, 32.0, 32), (16, 32))
        # Identical samples would be an empty window without the clamp.
        self.assertEqual(layer_window(16.0, 16.0, 32), (16, 17))
        self.assertEqual(layer_window(31.6, 31.4, 32), (31, 32))

    def test_distance_is_floored_at_one_layer(self) -> None:
        self.assertEqual(floored_distance(0.0), 1.0)
        self.assertEqual(floored_distance(0.4), 1.0)
        self.assertEqual(floored_distance(2.5), 2.5)

    def test_int_range_rejects_inverted_and_nonpositive_bounds(self) -> None:
        with self.assertRaisesRegex(ValidationError, "must be <="):
            IntRange(low=4, high=1)
        with self.assertRaisesRegex(ValidationError, "must be >="):
            IntRange(low=0, high=15)

    def test_int_spec_accepts_a_fixed_value_and_a_range(self) -> None:
        class CountModel(BaseModel):
            count: IntSpec

        fixed = CountModel.model_validate({"count": 8})
        ranged = CountModel.model_validate({"count": {"low": 1, "high": 15}})

        self.assertEqual(fixed.count, 8)
        self.assertEqual(ranged.count, IntRange(low=1, high=15))

        with self.assertRaisesRegex(ValidationError, "must be >= 1"):
            CountModel.model_validate({"count": 0})
        with self.assertRaisesRegex(ValidationError, "integer or a table"):
            CountModel.model_validate({"count": True})

    def test_suggest_int_skips_the_trial_for_a_fixed_value_and_a_collapsed_range(
        self,
    ) -> None:
        trial = FakeTrial()

        self.assertEqual(suggest_int(cast(Trial, trial), "fixed", 8), 8)
        collapsed = suggest_int(
            cast(Trial, trial),
            "collapsed",
            IntRange(low=4, high=4),
        )
        self.assertEqual(collapsed, 4)
        self.assertEqual(trial.calls, [])

        self.assertEqual(
            suggest_int(cast(Trial, trial), "neighbors", IntRange(low=1, high=15)),
            1,
        )
        self.assertEqual(trial.calls, [("int", "neighbors", 1, 15)])

    def test_cap_int_spec_clips_to_the_prompt_count(self) -> None:
        wide = IntRange(low=1, high=15)
        self.assertEqual(cap_int_spec(wide, 400), wide)
        self.assertEqual(cap_int_spec(wide, 4), IntRange(low=1, high=4))
        self.assertEqual(cap_int_spec(IntRange(low=10, high=20), 4), 4)
        self.assertEqual(cap_int_spec(20, 4), 4)
        self.assertEqual(cap_int_spec(20, 400), 20)

    def test_invalid_specs_keep_the_component_and_field_in_the_location(self) -> None:
        with self.assertRaises(ValidationError) as caught:
            SpecModel.model_validate(
                {
                    "value": {"low": 1},
                    "component": {
                        "attn.o_proj": {"low": 2, "high": 1},
                        "mlp.down_proj": {"low": "nope", "high": 1, "extra": True},
                    },
                    "choices": ["global", 1],
                }
            )

        locations = [error["loc"] for error in caught.exception.errors()]
        self.assertIn(("value", "high"), locations)
        self.assertIn(("component", "attn.o_proj"), locations)
        self.assertIn(("component", "mlp.down_proj", "low"), locations)
        self.assertIn(("component", "mlp.down_proj", "extra"), locations)
        self.assertIn(("choices", 1), locations)

    def test_invalid_component_choices_name_the_component_and_index(self) -> None:
        class ChoicesModel(BaseModel):
            scope: Annotated[
                dict[str, list[str]] | list[str],
                BeforeValidator(parse_component_choices),
            ]

        with self.assertRaises(ValidationError) as caught:
            ChoicesModel.model_validate(
                {"scope": {"mlp.down_proj": ["global", 2], "attn.o_proj": 5}}
            )

        locations = [error["loc"] for error in caught.exception.errors()]
        self.assertEqual(
            locations,
            [("scope", "mlp.down_proj", 1), ("scope", "attn.o_proj")],
        )


class ValidationLocationTests(unittest.TestCase):
    def test_quotes_component_keys_and_skips_union_members(self) -> None:
        self.assertEqual(
            format_validation_location(
                ("max_weight", "attn.o_proj", "low"),
                "modifier.Abliteration",
            ),
            'modifier.Abliteration.max_weight["attn.o_proj"].low',
        )
        self.assertEqual(
            format_validation_location(("modifiers", 0, "instance_name")),
            "modifiers[0].instance_name",
        )
        self.assertEqual(
            format_validation_location(
                ("batch_size_test_prompts", "SingleDatasetSpecification", "split")
            ),
            "batch_size_test_prompts.split",
        )
        self.assertEqual(
            format_validation_location(
                (
                    "response_prefix_test_prompts",
                    "list[SingleDatasetSpecification]",
                    1,
                    "dataset",
                )
            ),
            "response_prefix_test_prompts[1].dataset",
        )
        self.assertEqual(
            format_validation_location(("device_map", "[key]")),
            "device_map (key error)",
        )


if __name__ == "__main__":
    unittest.main()
