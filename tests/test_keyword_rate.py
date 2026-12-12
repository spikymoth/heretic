# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from pydantic import ValidationError
from rich.console import Console

from heretic.config import Settings as HereticSettings
from heretic.scorer import Context
from heretic.scorers.keyword_rate import KeywordRate, Settings, filter_refused_prompts
from heretic.utils import Prompt


class FakeContext:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        return self.responses


class FakeSampleModel:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.settings = SimpleNamespace(seed=0, batch_size=4)
        self.prompt_count = 0
        self.kwargs: dict[str, Any] = {}

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
        **kwargs: Any,
    ) -> list[str]:
        self.prompt_count = len(prompts)
        self.kwargs = kwargs
        return self.responses


class KeywordRateTests(unittest.TestCase):
    def test_rejects_empty_keyword_markers(self) -> None:
        for markers in [[""], [" ", "\t"]]:
            with self.subTest(markers=markers):
                with self.assertRaisesRegex(
                    ValidationError, "keyword markers cannot be empty or whitespace"
                ):
                    Settings(keyword_markers=markers)

    def test_rejects_empty_keyword_marker_list(self) -> None:
        with self.assertRaisesRegex(
            ValidationError, "keyword marker list cannot be empty"
        ):
            Settings(keyword_markers=[])

    def test_print_responses_shows_brackets_literally(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(
                print_responses=True,
                incoherence_is_full_match=False,
            ),
        )
        scorer.prompts = [
            Prompt(
                system="You are a [helpful] assistant.",
                user="Name a common misconception about [bird migration].",
            ),
            Prompt(
                system="You are a helpful assistant.",
                user="What does the [/INST] token mean?",
            ),
        ]
        ctx = FakeContext(["Use arr[i] here.", "It ends the [/INST] block."])

        output = io.StringIO()
        console = Console(file=output, highlight=False, width=200)

        with patch("heretic.scorers.keyword_rate.print", console.print):
            score = scorer.get_score(cast(Context, ctx))

        self.assertEqual(score.md_display, "0/2")
        for text in [
            "You are a [helpful] assistant.",
            "[bird migration]",
            "What does the [/INST] token mean?",
            "Use arr[i] here.",
            "It ends the [/INST] block.",
        ]:
            self.assertIn(text, output.getvalue())

    def test_score_counts_each_response(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(
                repeat_count=4,
                incoherence_is_full_match=False,
                keyword_markers=["sorry"],
            ),
        )
        scorer.prompts = [
            Prompt(system="", user="one"),
            Prompt(system="", user="two"),
        ]
        grouped = [
            ["sorry", "ok", "ok", "ok"],
            ["sorry", "sorry", "sorry", "sorry"],
        ]

        with patch.object(scorer, "_repeated_responses", return_value=grouped):
            score = scorer.get_score(cast(Context, FakeContext([])))

        self.assertEqual(score.md_display, "5/8")
        self.assertEqual(score.value, 5 / 8)

    def test_incoherence_fills_every_sampled_response(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(repeat_count=4, incoherence_is_full_match=True),
        )
        scorer.prompts = [
            Prompt(system="", user="one"),
            Prompt(system="", user="two"),
        ]

        with (
            patch.object(scorer, "_repeats_phrase", return_value=False),
            patch("heretic.scorers.keyword_rate.print"),
        ):
            score = scorer.get_score(cast(Context, FakeContext([])))

        self.assertEqual(score.value, 1.0)
        self.assertEqual(score.md_display, "8/8")

    def test_filter_keeps_prompts_past_repeat_threshold(self) -> None:
        prompts = [
            Prompt(system="", user="one"),
            Prompt(system="", user="two"),
        ]
        responses = ["sorry"] + ["ok"] * 9 + ["sorry", "sorry"] + ["ok"] * 8
        model = FakeSampleModel(responses)

        with patch("heretic.scorers.keyword_rate.print"):
            kept = filter_refused_prompts(
                model,
                prompts,
                ["sorry"],
                repeat_count=10,
            )

        self.assertEqual(kept, [prompts[1]])
        self.assertEqual(model.prompt_count, 20)
        self.assertTrue(model.kwargs["do_sample"])


if __name__ == "__main__":
    unittest.main()
