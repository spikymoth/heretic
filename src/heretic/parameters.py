# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from typing import Annotated, Any, Self

from optuna import Trial
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    ValidationError,
    model_validator,
)
from pydantic_core import InitErrorDetails

# Component used when a per-component map has no entry for the component being sampled.
ATTENTION_COMPONENT = "attn.o_proj"


class FloatRange(BaseModel):
    """Inclusive range passed to Optuna's `suggest_float`."""

    model_config = ConfigDict(extra="forbid")

    low: float
    high: float
    log: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.low > self.high:
            raise ValueError(f"low ({self.low}) must be <= high ({self.high})")
        if self.log and self.low <= 0:
            raise ValueError(f"low ({self.low}) must be positive when log is true")
        return self


class IntRange(BaseModel):
    """Inclusive range passed to Optuna's `suggest_int`."""

    model_config = ConfigDict(extra="forbid", strict=True)

    low: int
    high: int

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.low > self.high:
            raise ValueError(f"low ({self.low}) must be <= high ({self.high})")
        if self.low < 1:
            raise ValueError(f"low ({self.low}) must be >= 1")
        return self


def _search_error(
    message: str,
    value: Any,
    *location: int | str,
) -> InitErrorDetails:
    return {
        "type": "value_error",
        "loc": location,
        "input": value,
        "ctx": {"error": ValueError(message)},
    }


def _shifted_errors(
    error: ValidationError,
    *prefix: int | str,
) -> list[InitErrorDetails]:
    return [
        {
            "type": detail["type"],
            "loc": (*prefix, *detail["loc"]),
            "input": detail.get("input"),
            "ctx": detail.get("ctx", {}),
        }
        for detail in error.errors()
    ]


def _raise_search_errors(details: list[InitErrorDetails]) -> None:
    raise ValidationError.from_exception_data("SearchSpec", details)


def parse_float_spec(value: Any) -> FloatRange | float:
    if isinstance(value, FloatRange):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        if isinstance(value, dict):
            try:
                return FloatRange.model_validate(value)
            except ValidationError as error:
                # Re-raise so a BeforeValidator keeps `low` / `high` in the location.
                # A ValidationError raised directly is collapsed onto the outer field.
                _raise_search_errors(_shifted_errors(error))
        raise ValueError(
            "A float search spec must be a number or a table with low, high, and log."
        )
    return float(value)


def parse_int_spec(value: Any) -> IntRange | int:
    if isinstance(value, IntRange):
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, dict):
            try:
                return IntRange.model_validate(value)
            except ValidationError as error:
                # Re-raise so a BeforeValidator keeps `low` / `high` in the location.
                _raise_search_errors(_shifted_errors(error))
        raise ValueError(
            "An integer search spec must be an integer or a table with low and high."
        )
    if value < 1:
        raise ValueError(f"integer search spec ({value}) must be >= 1")
    return value


def parse_component_float_spec(
    value: Any,
) -> dict[str, FloatRange | float] | FloatRange | float:
    if isinstance(value, dict) and not {"low", "high", "log"} & value.keys():
        if not value:
            raise ValueError("A per-component search spec must not be empty.")
        parsed: dict[str, FloatRange | float] = {}
        errors: list[InitErrorDetails] = []
        for key, item in value.items():
            name = str(key)
            try:
                parsed[name] = parse_float_spec(item)
            except ValidationError as error:
                errors.extend(_shifted_errors(error, name))
            except ValueError as error:
                errors.append(_search_error(str(error), item, name))
        if errors:
            _raise_search_errors(errors)
        return parsed
    return parse_float_spec(value)


def parse_choices(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        if not value:
            raise ValueError("A choice list must not be empty.")
        choices: list[str] = []
        errors: list[InitErrorDetails] = []
        for index, choice in enumerate(value):
            if isinstance(choice, str):
                choices.append(choice)
            else:
                errors.append(
                    _search_error("Search choices must be strings.", choice, index)
                )
        if errors:
            _raise_search_errors(errors)
        return choices
    raise ValueError("A categorical search spec must be a string or a list of strings.")


def parse_component_choices(value: Any) -> dict[str, list[str]] | list[str]:
    if isinstance(value, dict):
        if not value:
            raise ValueError("A per-component choice list must not be empty.")
        parsed: dict[str, list[str]] = {}
        errors: list[InitErrorDetails] = []
        for key, item in value.items():
            name = str(key)
            try:
                parsed[name] = parse_choices(item)
            except ValidationError as error:
                errors.extend(_shifted_errors(error, name))
            except ValueError as error:
                errors.append(_search_error(str(error), item, name))
        if errors:
            _raise_search_errors(errors)
        return parsed
    return parse_choices(value)


FloatSpec = Annotated[FloatRange | float, BeforeValidator(parse_float_spec)]
IntSpec = Annotated[IntRange | int, BeforeValidator(parse_int_spec)]
ComponentFloatSpec = Annotated[
    dict[str, FloatRange | float] | FloatRange | float,
    BeforeValidator(parse_component_float_spec),
]
CategoricalSpec = Annotated[list[str], BeforeValidator(parse_choices)]


def resolve_component(
    spec: dict[str, FloatRange | float] | FloatRange | float,
    component: str,
) -> FloatRange | float:
    """Return the spec for one component.

    A bare spec applies to every component. A map falls back to the attention
    output projection when the component has no entry of its own.
    """
    if isinstance(spec, dict):
        if component in spec:
            return spec[component]
        if ATTENTION_COMPONENT in spec:
            return spec[ATTENTION_COMPONENT]
        raise KeyError(
            f"No search range for component {component!r}, "
            f"and no {ATTENTION_COMPONENT!r} default."
        )
    return spec


def suggest_float(trial: Trial, name: str, spec: FloatRange | float) -> float:
    """Sample a float, or return a fixed value without consulting the trial.

    Equal endpoints are fixed. Calling `suggest_float` anyway would still create
    a trial parameter, which changes the search space seen by multivariate TPE.
    """
    if not isinstance(spec, FloatRange):
        return float(spec)
    if spec.low == spec.high:
        return spec.low
    return trial.suggest_float(name, spec.low, spec.high, log=spec.log)


def suggest_int(trial: Trial, name: str, spec: IntRange | int) -> int:
    """Sample an int, or return a fixed value without consulting the trial.

    Equal endpoints are fixed. Calling `suggest_int` anyway would still create
    a trial parameter, which changes the search space seen by multivariate TPE.
    """
    if not isinstance(spec, IntRange):
        return int(spec)
    if spec.low == spec.high:
        return spec.low
    return trial.suggest_int(name, spec.low, spec.high)


def cap_int_spec(spec: IntRange | int, cap: int) -> IntRange | int:
    """Clamp both ends of an integer spec into `1 .. cap`.

    A value or range that sits entirely above the cap becomes the fixed cap.
    """
    if cap < 1:
        raise ValueError("neighbor cap must be positive")
    if isinstance(spec, IntRange):
        low = min(spec.low, cap)
        high = min(spec.high, cap)
        if low == high:
            return low
        return IntRange(low=low, high=high)
    return min(spec, cap)


def suggest_categorical(trial: Trial, name: str, choices: list[str]) -> str:
    """Sample a category, or return the only choice without consulting the trial."""
    if not choices:
        raise ValueError(f"{name} has no choices")
    if len(choices) == 1:
        return choices[0]
    return trial.suggest_categorical(name, choices)


def scale_range(spec: FloatRange | float, scale: float) -> FloatRange:
    """Scale a fraction spec into model units. A fixed fraction stays fixed."""
    if not isinstance(spec, FloatRange):
        value = float(spec) * scale
        return FloatRange(low=value, high=value)
    return FloatRange(
        low=spec.low * scale,
        high=spec.high * scale,
        log=spec.log,
    )


def layer_window(start: float, end: float, layer_count: int) -> tuple[int, int]:
    """Turn sampled layer positions into a non-empty half-open window.

    `end` is exclusive. A sampled value at or past `layer_count` is the end of
    the stack. The window is then clamped so `0 <= start < end <= layer_count`.
    """
    if layer_count < 1:
        raise ValueError("layer_count must be positive")

    start_index = _round_layer_index(start, layer_count)
    end_index = _round_layer_index(end, layer_count)
    start_index = min(max(start_index, 0), layer_count - 1)
    end_index = min(max(end_index, start_index + 1), layer_count)
    return start_index, end_index


def _round_layer_index(value: float, layer_count: int) -> int:
    if value >= layer_count:
        return layer_count
    return round(value)


def floored_distance(value: float) -> float:
    """Keep a layer distance from collapsing to nothing."""
    return max(value, 1.0)
