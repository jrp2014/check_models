"""Tests for metrics mode selection output paths."""

from __future__ import annotations

import argparse
import ctypes
import functools
import io
import json
import logging
import re
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast
from unittest.mock import patch

import pytest
from rich.console import Console

import check_models
from check_models import (
    FileSafeFormatter,
    GenerationQualityAnalysis,
    PerformanceResult,
    RuntimeDiagnostics,
    StyleAwareRichHandler,
    finalize_execution,
    log_summary,
    print_model_result,
)

if TYPE_CHECKING:  # pragma: no cover - only for type hints
    from collections.abc import Callable, Sequence
    from pathlib import Path


type ExpectedObservationCode = Literal[
    "empty_output",
    "minimal_output",
    "repeated_output",
    "missing_requested_sections",
    "token_cap_truncation",
    "prompt_instruction_echo",
    "unexpected_special_token",
    "thinking_trace_present",
    "thinking_trace_incomplete",
    "no_keyword_overlap",
]


class _StubGeneration:
    """Lightweight object matching attributes used by print_model_result."""

    prompt_tokens: int | None
    prompt_tps: float | None
    generation_tokens: int | None
    generation_tps: float | None
    peak_memory: float | None
    text: str | None

    def __init__(
        self,
        *,
        prompt_tokens: int = 10,
        prompt_tps: float = 100.0,
        generation_tokens: int = 20,
        generation_tps: float = 50.0,
        peak_memory: float = 0.25,
        text: str = "hello",
    ) -> None:
        self.prompt_tokens = prompt_tokens
        self.prompt_tps = prompt_tps
        self.generation_tokens = generation_tokens
        self.generation_tps = generation_tps
        self.peak_memory = peak_memory
        self.text = text


def _build_perf() -> PerformanceResult:
    return PerformanceResult(
        model_name="dummy/model",
        generation=_StubGeneration(),
        success=True,
        generation_time=1.0,
        model_load_time=0.5,
        total_time=1.5,
    )


_FINALIZE_REPORT_PATCHES = (
    "check_models.print_cli_section",
    "check_models.print_version_info",
    "check_models.generate_html_report",
    "check_models.generate_markdown_gallery_report",
    "check_models.save_jsonl_report",
)

_EXPECTED_REPORT_ARTIFACT_LOG_LABELS = (
    "Output Index:",
    "HTML Report:",
    "Gallery Report:",
    "Diagnostics:",
    "JSONL Report:",
)


def _finalisation_args(output_dir: Path) -> argparse.Namespace:
    """Arguments as finalisation receives them: parsed, with the token cap resolved."""
    return check_models._build_cli_parser().parse_args(
        ["--output-dir", str(output_dir), "--max-tokens", str(check_models.DEFAULT_MAX_TOKENS)]
    )


def _finalize_history_stub() -> dict[str, object]:
    return {
        "_type": "run",
        "timestamp": "2026-02-13 00:00:00",
        "model_results": {},
    }


def _run_finalize_with_report_patches(
    *,
    args: argparse.Namespace,
    results: list[PerformanceResult],
    overall_start_time: float,
    environment_logged: bool = False,
) -> None:
    """Run finalization with report writers patched out for path/log assertions."""
    with ExitStack() as stack:
        for patch_target in _FINALIZE_REPORT_PATCHES:
            stack.enter_context(patch(patch_target))
        stack.enter_context(
            patch("check_models.append_history_record", return_value=_finalize_history_stub())
        )
        stack.enter_context(patch("check_models.generate_diagnostics_report", return_value=False))
        stack.enter_context(
            patch("check_models.generate_run_issue_summary_report", return_value=None)
        )
        finalize_execution(
            args=args,
            results=results,
            run_facts=check_models.RunStartFacts(
                library_versions={"mlx": "0.0.0", "mlx-vlm": "0.0.0"},
                system_info={},
                environment_logged=environment_logged,
            ),
            overall_start_time=overall_start_time,
            prompt="test prompt",
            image_path=None,
            metadata=None,
        )


def _assert_logged_paths(messages: list[str], *paths: Path) -> None:
    for path in paths:
        assert any(str(path.resolve()) in message for message in messages)


def _message_index(messages: list[str], label: str) -> int:
    return next(index for index, message in enumerate(messages) if label in message)


def _assert_report_artifact_log_order(messages: list[str]) -> None:
    report_start = _message_index(messages, "Reports successfully generated:")
    report_messages = messages[report_start:]
    positions = [
        _message_index(report_messages, label) for label in _EXPECTED_REPORT_ARTIFACT_LOG_LABELS
    ]
    assert positions == sorted(positions)


def test_console_handler_keeps_repeated_timestamps_visible() -> None:
    """Console logs should timestamp every record, including same-second records."""
    stream = io.StringIO()
    console = Console(
        file=stream,
        width=100,
        no_color=True,
        force_terminal=False,
        markup=False,
        highlight=False,
    )
    with patch.object(check_models, "_make_rich_console", return_value=console):
        handler = check_models._make_console_log_handler(
            level=logging.INFO,
            verbose=False,
            width=100,
        )

    test_logger = logging.getLogger("check-models-rich-timestamp-test")
    old_handlers = test_logger.handlers[:]
    old_level = test_logger.level
    old_propagate = test_logger.propagate
    try:
        test_logger.handlers.clear()
        test_logger.addHandler(handler)
        test_logger.setLevel(logging.INFO)
        test_logger.propagate = False
        test_logger.info("first")
        test_logger.info("second")
    finally:
        test_logger.handlers[:] = old_handlers
        test_logger.setLevel(old_level)
        test_logger.propagate = old_propagate

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("[")
    assert lines[1].startswith("[")
    assert "first" in lines[0]
    assert "second" in lines[1]


def test_console_handler_hides_file_only_records() -> None:
    """Console handler should suppress records tagged for the file log only."""
    stream = io.StringIO()
    console = Console(
        file=stream,
        width=100,
        no_color=True,
        force_terminal=False,
        markup=False,
        highlight=False,
    )
    with patch.object(check_models, "_make_rich_console", return_value=console):
        handler = check_models._make_console_log_handler(
            level=logging.DEBUG,
            verbose=True,
            width=100,
        )

    test_logger = logging.getLogger("check-models-file-only-filter-test")
    old_handlers = test_logger.handlers[:]
    old_level = test_logger.level
    old_propagate = test_logger.propagate
    try:
        test_logger.handlers.clear()
        test_logger.addHandler(handler)
        test_logger.setLevel(logging.DEBUG)
        test_logger.propagate = False
        test_logger.debug("file-only message", extra={"log_destination": "file"})
        test_logger.info("console message")
    finally:
        test_logger.handlers[:] = old_handlers
        test_logger.setLevel(old_level)
        test_logger.propagate = old_propagate

    output = stream.getvalue()
    assert "file-only message" not in output
    assert "console message" in output


def test_verbose_success_is_summary_line_without_metrics_block(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A completed model is one summary line; its figures live in the comparison table."""
    caplog.set_level(logging.INFO)
    res = PerformanceResult(
        model_name="dummy/model",
        generation=_StubGeneration(peak_memory=1.0),
        success=True,
        generation_time=1.0,
        model_load_time=0.5,
        total_time=1.8,
        runtime_diagnostics=RuntimeDiagnostics(
            input_validation_time_s=0.05,
            model_load_time_s=0.5,
            prompt_prep_time_s=0.15,
            decode_time_s=1.0,
            cleanup_time_s=0.1,
            first_token_latency_s=0.3,
            stop_reason="completed",
        ),
    )

    print_model_result(res)

    messages = [record.message for record in caplog.records]
    assert messages[0].startswith("dummy/model: completed")
    for label in ("Performance Metrics:", "Tokens:", "Timing:", "Memory:", "Prompt prep:"):
        assert not any(label in message for message in messages), label
    assert all(message.strip() for message in messages)


def test_print_model_result_does_not_repeat_streamed_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The answer streams live, so the post-run block keeps it out in either mode."""
    caplog.set_level(logging.INFO)
    res = PerformanceResult(
        model_name="dummy/model",
        generation=_StubGeneration(text="Distinct streamed output", generation_tokens=5),
        success=True,
        generation_time=1.0,
        model_load_time=0.5,
        total_time=1.5,
    )

    print_model_result(res)

    messages = [record.message for record in caplog.records]
    assert not any("Generated Text:" in message for message in messages)
    assert not any("Distinct streamed output" in message for message in messages)


def test_print_model_result_keeps_warnings_under_the_summary_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Mechanical warnings still follow a completed model's summary line."""
    caplog.set_level(logging.INFO)
    analysis = GenerationQualityAnalysis(
        is_repetitive=False,
        repeated_token=None,
        missing_sections=["title", "description", "keywords"],
    )
    result = PerformanceResult(
        model_name="dummy/model",
        generation=_StubGeneration(text="- Keywords hint: St Pancras", generation_tokens=32),
        success=True,
        generation_time=1.0,
        model_load_time=0.5,
        total_time=1.5,
        quality_analysis=analysis,
    )

    print_model_result(result)

    messages = [record.message for record in caplog.records]
    assert messages[0].startswith("dummy/model: ")
    assert any("Labelled fields not detected:" in message for message in messages)


def test_log_summary_uses_model_load_time_for_fastest_load(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fastest-load metric should use model_load_time (not legacy load_time attr)."""
    caplog.set_level(logging.INFO)
    results = [
        PerformanceResult(
            model_name="model/slow-load",
            generation=_StubGeneration(generation_tps=10.0, peak_memory=2.0, text="good output"),
            success=True,
            generation_time=1.0,
            model_load_time=3.0,
            total_time=4.0,
        ),
        PerformanceResult(
            model_name="model/fast-load",
            generation=_StubGeneration(generation_tps=9.0, peak_memory=2.2, text="good output"),
            success=True,
            generation_time=1.1,
            model_load_time=0.5,
            total_time=1.6,
        ),
    ]

    log_summary(results)

    assert any(
        "Fastest load: model/fast-load (0.50s)" in record.message for record in caplog.records
    )


def test_log_summary_emits_comparison_table_and_ascii_charts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Summary should include tabulated model comparison and compact metric charts."""
    caplog.set_level(logging.INFO)
    results = [
        PerformanceResult(
            model_name="org/model-a",
            generation=_StubGeneration(generation_tps=35.0, peak_memory=1.2, text="clean output"),
            success=True,
            generation_time=1.0,
            model_load_time=0.4,
            total_time=1.4,
        ),
        PerformanceResult(
            model_name="org/model-b",
            generation=_StubGeneration(generation_tps=20.0, peak_memory=1.5, text="clean output"),
            success=True,
            generation_time=1.3,
            model_load_time=0.7,
            total_time=2.0,
        ),
        PerformanceResult(
            model_name="org/model-c",
            generation=None,
            success=False,
            error_stage="Generation Error",
            error_message="timeout",
            generation_time=0.5,
            model_load_time=0.2,
            total_time=0.7,
        ),
    ]

    with patch.object(check_models, "_log_rich_table") as rich_table:
        log_summary(results)

    messages = "\n".join(record.message for record in caplog.records)
    assert "Model Comparison (current run):" in messages
    assert any(
        call.kwargs["headers"]
        == (
            "#",
            "Model",
            "Result",
            "Val",
            "Load",
            "Prep",
            "First",
            "Remain",
            "Clean",
            "Total",
            "TPS",
            "GB",
        )
        for call in rich_table.call_args_list
    )
    assert "Result: usable, caveats (usable with caveats) or unusable" in messages
    assert "completed" in messages
    assert "usable" in messages
    assert "TPS comparison chart:" in messages
    assert "Efficiency chart (higher is faster overall):" in messages
    assert "Failure stage frequency:" in messages


def test_comparison_result_label_never_reads_a_completed_run_as_a_crash() -> None:
    """One word per model; the old C/X code let "completed, unusable" read as crashed."""
    label = check_models._comparison_result_label
    assessment = check_models.ResultAssessment
    assert label(assessment("completed", "unusable", "none", ("missing_requested_sections",))) == (
        "unusable"
    )
    assert label(assessment("completed", "usable", "none", ())) == "usable"
    assert label(assessment("crashed", "not_evaluated", "actionable_failure", ())) == "crashed"
    assert label(assessment("indeterminate", "not_evaluated", "none", ())) == "no verdict"


def test_log_summary_contextualizes_comparison_and_average_peak_memory(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Summary memory values should use the same detected Metal denominator."""
    caplog.set_level(logging.INFO)
    results = [
        PerformanceResult(
            model_name="org/model-a",
            generation=_StubGeneration(generation_tps=35.0, peak_memory=1.2, text="clean"),
            success=True,
            generation_time=1.0,
            model_load_time=0.4,
            total_time=1.4,
        ),
        PerformanceResult(
            model_name="org/model-b",
            generation=_StubGeneration(generation_tps=20.0, peak_memory=1.5, text="clean"),
            success=True,
            generation_time=1.3,
            model_load_time=0.7,
            total_time=2.0,
        ),
    ]

    with patch("check_models._get_recommended_working_set_bytes", return_value=2_000_000_000):
        log_summary(results)

    messages = "\n".join(record.message for record in caplog.records)
    assert "Recommended working set: 2 GB" in messages
    assert "67.5% of 2 GB recommended working set" in messages


def test_log_summary_single_model_omits_efficiency_chart(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Single-model runs should still show comparison table without cross-model efficiency chart."""
    caplog.set_level(logging.INFO)
    result = PerformanceResult(
        model_name="org/single-model",
        generation=_StubGeneration(generation_tps=15.0, peak_memory=1.1, text="good output"),
        success=True,
        generation_time=1.0,
        model_load_time=0.5,
        total_time=1.5,
    )

    log_summary([result])

    messages = "\n".join(record.message for record in caplog.records)
    assert "Model Comparison (current run):" in messages
    assert "TPS comparison chart:" in messages
    assert "Efficiency chart (higher is faster overall):" not in messages


def test_log_summary_comparison_table_is_one_row_per_model_at_realistic_width(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The persisted performance table should not fold cells into character rows."""
    caplog.set_level(logging.INFO)
    result = PerformanceResult(
        model_name="org/a-realistically-long-model-name-for-width-testing",
        generation=_StubGeneration(generation_tps=15.0, peak_memory=1.1, text="good output"),
        success=True,
        generation_time=1.0,
        model_load_time=0.5,
        total_time=1.5,
        runtime_diagnostics=RuntimeDiagnostics(
            input_validation_time_s=0.12,
            model_load_time_s=0.5,
            prompt_prep_time_s=0.03,
            decode_time_s=1.0,
            cleanup_time_s=0.04,
            first_token_latency_s=0.6,
        ),
    )

    with (
        patch("check_models.get_terminal_width", return_value=100),
        patch.object(check_models, "_log_rich_table") as rich_table,
    ):
        log_summary([result])

    comparison = next(
        call
        for call in rich_table.call_args_list
        if call.kwargs["headers"][0:3] == ("#", "Model", "Result")
    )
    row = comparison.kwargs["rows"][0]
    assert "a-realistically-lo..." in row
    assert all(value in row for value in ("0.12", "0.50", "0.03", "0.60", "0.40", "0.04"))


def test_log_summary_comparison_table_keeps_long_total_on_one_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A three-digit duration must not fold its final digit onto another row."""
    caplog.set_level(logging.INFO)
    result = PerformanceResult(
        model_name="org/slow-model",
        generation=_StubGeneration(generation_tps=4.8, peak_memory=39.94, text="clean output"),
        success=True,
        generation_time=127.88,
        model_load_time=3.49,
        total_time=133.22,
    )

    with patch("check_models.get_terminal_width", return_value=120):
        log_summary([result])

    comparison_lines = [record.getMessage() for record in caplog.records]
    assert any("133.22" in line for line in comparison_lines)


def test_log_summary_reports_execution_and_mechanical_observations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Run summaries should emit facts without semantic scorecards."""
    caplog.set_level(logging.INFO)
    result = PerformanceResult(
        model_name="org/caption-model",
        generation=_StubGeneration(
            generation_tps=42.0,
            peak_memory=1.2,
            text="Two cats resting on a bright pink couch.",
        ),
        success=True,
        generation_time=1.0,
        model_load_time=0.4,
        total_time=1.4,
    )

    log_summary([result])

    messages = "\n".join(record.message for record in caplog.records)
    assert "Execution outcomes: completed=1" in messages
    assert "Mechanical observations: none" in messages
    assert "Cataloging Utility Snapshot:" not in messages
    assert "Metadata baseline:" not in messages
    assert "Best description:" not in messages
    assert "Best keywording:" not in messages


def test_log_summary_uses_cached_axes_and_excludes_unusable_from_highlights(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Completed-unusable output must stay neutral and outside resource rankings."""
    caplog.set_level(logging.INFO)
    usable = PerformanceResult(
        model_name="org/usable",
        generation=_StubGeneration(
            text="A complete usable caption with enough detail.",
            generation_tokens=20,
            generation_tps=20.0,
            peak_memory=2.0,
        ),
        success=True,
        model_load_time=0.5,
        total_time=1.5,
    )
    caveated = PerformanceResult(
        model_name="org/caveated",
        generation=_StubGeneration(
            text="Brief reply",
            generation_tokens=20,
            generation_tps=30.0,
            peak_memory=1.5,
        ),
        success=True,
        model_load_time=0.4,
        total_time=1.2,
    )
    unusable = PerformanceResult(
        model_name="org/unusable",
        generation=_StubGeneration(
            text="",
            generation_tokens=0,
            generation_tps=999.0,
            peak_memory=0.1,
        ),
        success=True,
        model_load_time=0.1,
        total_time=0.2,
    )
    crashed = PerformanceResult(
        model_name="org/crashed",
        generation=None,
        success=False,
        error_message="boom",
    )
    indeterminate = PerformanceResult(
        model_name="org/indeterminate",
        generation=None,
        success=False,
        error_message="Server disconnected without sending a response.",
    )
    results = [usable, caveated, unusable, crashed, indeterminate]
    assessments = {
        "org/usable": check_models.ResultAssessment("completed", "usable", "none", ()),
        "org/caveated": check_models.ResultAssessment(
            "completed",
            "usable_with_caveats",
            "observation_needs_reproduction",
            ("minimal_output",),
        ),
        "org/unusable": check_models.ResultAssessment(
            "completed",
            "unusable",
            "observation_needs_reproduction",
            ("empty_output",),
        ),
        "org/crashed": check_models.ResultAssessment(
            "crashed", "not_evaluated", "actionable_failure", ()
        ),
        "org/indeterminate": check_models.ResultAssessment(
            "indeterminate", "not_evaluated", "none", ()
        ),
    }

    with patch.object(check_models, "_assess_result", side_effect=AssertionError):
        log_summary(results, assessments=assessments)

    messages = "\n".join(record.message for record in caplog.records)
    assert "Execution outcomes: completed=3, crashed=1, indeterminate=1" in messages
    usability_summary = next(
        record.message
        for record in caplog.records
        if record.message.startswith("Usability outcomes:")
    )
    assert all(
        item in usability_summary
        for item in (
            "usable=1",
            "usable_with_caveats=1",
            "unusable=1",
            "not_evaluated=2",
        )
    )
    assert "Maintainer outcomes:" in messages
    # Time to complete the task ranks models; caveated (1.2 s) beats usable
    # (1.5 s) while the unusable row stays out of the highlights entirely.
    assert "Quickest completion: org/caveated (1.20s end-to-end)" in messages
    assert "org/unusable" not in next(m for m in messages.splitlines() if "Quickest" in m)
    assert "Average TPS" not in messages
    assert "tokens/GB" not in messages
    assert "Successful Models" not in messages
    assert "status=OK" not in messages
    assert "org/unusable" in messages
    assert "unusable" in messages


def test_log_summary_lists_every_observation_kind(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Observation summaries must not silently drop lower-frequency kinds."""
    caplog.set_level(logging.INFO)
    observations: tuple[ExpectedObservationCode, ...] = (
        "minimal_output",
        "missing_requested_sections",
        "prompt_instruction_echo",
        "repeated_output",
        "thinking_trace_incomplete",
        "thinking_trace_present",
        "token_cap_truncation",
    )
    results = [
        PerformanceResult(
            model_name=f"org/model-{index}",
            generation=_StubGeneration(text="complete output"),
            success=True,
        )
        for index, _observation in enumerate(observations)
    ]
    assessments = {
        result.model_name: check_models.ResultAssessment(
            "completed",
            "usable_with_caveats",
            "observation_needs_reproduction",
            (observation,),
        )
        for result, observation in zip(results, observations, strict=True)
    }

    log_summary(results, assessments=assessments)

    summary = next(
        record.message
        for record in caplog.records
        if record.message.startswith("Mechanical observations:")
    )
    assert all(f"{observation}=1" in summary for observation in observations)


def test_completed_model_summary_uses_actionability_ordered_tables(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    results = [
        PerformanceResult(
            model_name=model_name,
            generation=_StubGeneration(text="complete output"),
            success=True,
        )
        for model_name in (
            "org/usable",
            "org/z-caveat",
            "org/z-repeated",
            "org/a-missing",
            "org/a-caveat",
        )
    ]
    assessments = {
        "org/usable": check_models.ResultAssessment("completed", "usable", "none", ()),
        "org/z-caveat": check_models.ResultAssessment(
            "completed",
            "usable_with_caveats",
            "observation_needs_reproduction",
            ("minimal_output",),
        ),
        "org/z-repeated": check_models.ResultAssessment(
            "completed",
            "unusable",
            "observation_needs_reproduction",
            ("repeated_output",),
        ),
        "org/a-missing": check_models.ResultAssessment(
            "completed",
            "unusable",
            "observation_needs_reproduction",
            ("missing_requested_sections",),
        ),
        "org/a-caveat": check_models.ResultAssessment(
            "completed",
            "usable_with_caveats",
            "observation_needs_reproduction",
            ("minimal_output",),
        ),
    }

    with patch.object(check_models, "get_terminal_width", return_value=180):
        check_models._log_completed_models_list(results, assessments)

    messages = "\n".join(record.message for record in caplog.records)
    assert "Completed Models (5):" in messages
    assert messages.index("Major concerns (2):") < messages.index("Concerns detected (2):")
    assert messages.index("Concerns detected (2):") < messages.index("No concerns detected (1):")
    # Console summary uses short selector glosses in actionability order.
    assert messages.index("repeated text") < messages.index("labelled fields not detected")
    assert messages.index("org/z-repeated") < messages.index("org/a-missing")
    assert messages.index("org/a-caveat") < messages.index("org/z-caveat")
    assert "very short response" in messages
    assert "| usability=" not in messages
    assert "Maintainer" not in messages
    clean_group = messages[messages.index("No concerns detected (1):") :]
    assert "Observations" not in clean_group


def test_print_model_result_uses_neutral_cached_unusable_assessment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A completed unusable result must not receive generic success styling or OK copy."""
    caplog.set_level(logging.INFO)
    result = PerformanceResult(
        model_name="org/unusable",
        generation=_StubGeneration(text="", generation_tokens=0),
        success=True,
    )
    assessment = check_models.ResultAssessment(
        "completed",
        "unusable",
        "observation_needs_reproduction",
        ("empty_output",),
    )

    print_model_result(result, assessment=assessment)

    summary = " ".join(record.message for record in caplog.records)
    assert "org/unusable: completed, unusable output" in summary
    assert "next step: reproduce natively before reporting" in summary
    assert "status=OK" not in summary
    assert all(
        getattr(record, "style_hint", None) != check_models.LogStyles.SUCCESS
        for record in caplog.records
        if "org/unusable" in record.message
    )


def test_raw_log_keeps_unsanitized_operational_failure_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Publication sanitization must not rewrite the maximalist raw log."""
    caplog.set_level(logging.INFO)
    result = PerformanceResult(
        model_name="org/crashed",
        generation=None,
        success=False,
        error_message="failed at /Users/alice/project/model.py",
    )
    assessment = check_models.ResultAssessment("crashed", "not_evaluated", "actionable_failure", ())

    log_summary([result], assessments={result.model_name: assessment})

    assert "/Users/alice/project/model.py" in "\n".join(record.message for record in caplog.records)


def test_machine_summary_uses_observation_vocabulary() -> None:
    """Automation summaries should label mechanical facts without grading output."""
    result = PerformanceResult(
        model_name="org/caption-model",
        generation=_StubGeneration(),
        success=True,
    )

    assessment = check_models.ResultAssessment(
        "completed",
        "usable_with_caveats",
        "observation_needs_reproduction",
        ("repeated_output", "token_cap_truncation"),
    )
    sentence = check_models._summary_sentence(result, assessment)

    assert "completed, usable output with caveats" in sentence
    assert "observations: repeated_output, token_cap_truncation" in sentence
    assert "quality=" not in sentence


def test_log_summary_failure_uses_only_recorded_failure_facts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Failure summaries must not infer an owner or likely cause."""
    caplog.set_level(logging.INFO)
    result = PerformanceResult(
        model_name="broken/model",
        generation=None,
        success=False,
        failure_phase="decode",
        error_stage="Model Error",
        error_code="MODEL_MLX_VLM_DECODE",
        error_message="generation failed",
        error_type="ValueError",
        root_error_module="builtins",
        error_package="mlx-vlm",
        error_traceback="Traceback (most recent call last):\nValueError: generation failed",
    )

    log_summary([result])

    messages = "\n".join(record.message for record in caplog.records)
    assert (
        "broken/model | phase=decode | stage=Model Error | module=builtins | "
        "package=mlx-vlm | code=MODEL_MLX_VLM_DECODE | traceback=available"
    ) in messages
    assert "module=builtins" in messages
    assert "error=ValueError: generation failed" in messages
    assert "traceback=available" in messages
    assert "owner≈" not in messages
    assert "likely=" not in messages
    assert "generation/integration path" not in messages
    assert "model runtime failure" not in messages


def test_print_model_result_failure_logs_actionable_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Failure output should include package/type and traceback/captured-output sections."""
    caplog.set_level(logging.INFO)
    tb_lines = "\n".join(f"line{i}" for i in range(1, 10))
    result = PerformanceResult(
        model_name="broken/model",
        generation=None,
        success=False,
        error_stage="Model Error",
        error_message="Model loading failed",
        error_type="ValueError",
        error_package="mlx-vlm",
        error_traceback=tb_lines,
        captured_output_on_fail="stdout sample\nstderr sample",
    )

    print_model_result(result, run_index=1, total_runs=1)

    assert any("Error package: mlx-vlm" in record.message for record in caplog.records)
    assert any("Error type: ValueError" in record.message for record in caplog.records)
    assert any("Traceback tail:" in record.message for record in caplog.records)
    assert any("Captured output:" in record.message for record in caplog.records)


def test_file_safe_formatter_strips_ansi() -> None:
    """File formatter should remove ANSI escapes from persisted logs."""
    formatter = FileSafeFormatter("%(message)s")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="\x1b[91mred text\x1b[0m",
        args=(),
        exc_info=None,
    )

    assert formatter.format(record) == "red text"


def test_file_safe_formatter_uses_project_timestamp_shape() -> None:
    """File formatter should use stable second-resolution local timestamps."""
    formatter = FileSafeFormatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt=check_models.LOCAL_TIMESTAMP_FORMAT,
    )
    formatter.converter = time.gmtime
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="plain text",
        args=(),
        exc_info=None,
    )
    record.created = 0.0
    record.msecs = 321.0

    formatted = formatter.format(record)

    assert formatted in {
        "1970-01-01 00:00:00 GMT - INFO - plain text",
        "1970-01-01 00:00:00 UTC - INFO - plain text",
    }


def test_rich_debug_level_label_is_dim() -> None:
    """Only the DEBUG level label should render dim/gray."""
    handler = StyleAwareRichHandler(
        console=Console(file=io.StringIO(), force_terminal=True),
        show_level=True,
        show_time=False,
        show_path=False,
    )
    record = logging.LogRecord(
        name="check_models",
        level=logging.DEBUG,
        pathname=__file__,
        lineno=1,
        msg="debug details",
        args=(),
        exc_info=None,
    )

    level_text = handler.get_level_text(record)

    assert level_text.plain == "DEBUG   "
    assert level_text.spans
    assert str(level_text.spans[0].style) == "dim"


def test_finalize_execution_logs_configured_log_and_env_paths(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Final summary should report the output root's derived log/env paths."""
    caplog.set_level(logging.INFO)
    derived = check_models.ReportOutputPaths.from_root(tmp_path)
    derived.environment.write_text("env", encoding="utf-8")

    args = _finalisation_args(tmp_path)
    result = PerformanceResult(
        model_name="dummy/model",
        generation=_StubGeneration(),
        success=True,
        generation_time=1.0,
        model_load_time=0.5,
        total_time=1.5,
    )

    _run_finalize_with_report_patches(
        args=args,
        results=[result],
        overall_start_time=time.time() - 0.5,
        # This run "wrote" the env log; mere pre-existence no longer counts.
        environment_logged=True,
    )

    messages = [record.message for record in caplog.records]
    _assert_logged_paths(
        messages,
        derived.log,
        derived.environment,
        derived.gallery_markdown,
        derived.diagnostics,
    )
    _assert_report_artifact_log_order(messages)


def test_finalize_execution_rules_off_only_failure_blocks(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Completed models are consecutive lines; a failure's details get a rule."""
    caplog.set_level(logging.INFO)
    args = _finalisation_args(tmp_path)
    results = [
        PerformanceResult(
            model_name="dummy/broken",
            generation=None,
            success=False,
            error_message="boom",
        ),
        PerformanceResult(
            model_name="dummy/first",
            generation=_StubGeneration(text="first result"),
            success=True,
        ),
        PerformanceResult(
            model_name="dummy/second",
            generation=_StubGeneration(text="second result"),
            success=True,
        ),
    ]

    _run_finalize_with_report_patches(
        args=args,
        results=results,
        overall_start_time=time.time() - 0.5,
    )

    messages = [record.message for record in caplog.records]
    broken = _message_index(messages, "[1/3] dummy/broken:")
    first = _message_index(messages, "[2/3] dummy/first:")
    second = _message_index(messages, "[3/3] dummy/second:")
    separators = [
        index
        for index, message in enumerate(messages[broken:second], broken)
        if message and set(message) == {"─"}
    ]

    assert any("boom" in message for message in messages[broken:first])
    assert len(separators) == 1
    assert broken < separators[0] < first
    assert second == first + 1


def test_report_generation_uses_single_artifact_plan(tmp_path: Path) -> None:
    """Report generation should expose one ordered artifact plan for jobs and logs."""
    args = argparse.Namespace(
        output_dir=tmp_path,
    )
    inputs = check_models.ReportGenerationInputs(
        library_versions={"mlx": "0.0.0"},
        prompt="prompt",
        metadata=None,
        overall_time=1.0,
        image_path=None,
        report_context=check_models._build_report_render_context(results=[], prompt="prompt"),
        output_paths=check_models._resolve_report_output_paths(args),
        runtime_fingerprint={},
    )

    artifacts = check_models._build_report_artifacts(inputs)

    assert [artifact.key for artifact in artifacts] == [
        "output_index",
        "html",
        "markdown_gallery",
        "diagnostics",
        "jsonl",
        "log",
        "environment",
        "run_issue_summary",
    ]
    assert [artifact.label.strip() for artifact in artifacts] == [
        "Output Index:",
        "HTML Report:",
        "Gallery Report:",
        "Diagnostics:",
        "JSONL Report:",
        "Log File:",
        "Environment:",
        "Run Issue:",
    ]
    assert all(artifact.path.is_absolute() for artifact in artifacts)
    # diagnostics runs via its dedicated runner; log/environment are produced
    # by the run itself; the jsonl job is supplied by the orchestrator from
    # the in-memory retained run; the output index is built last, from this
    # run's outcomes.
    # the run issue summary is scheduled explicitly after the artifacts it cites.
    joblessly_produced = {
        "diagnostics",
        "log",
        "environment",
        "jsonl",
        "output_index",
        "run_issue_summary",
    }
    assert all(
        artifact.job is not None for artifact in artifacts if artifact.key not in joblessly_produced
    )
    assert all(artifact.job is None for artifact in artifacts if artifact.key in joblessly_produced)


@pytest.mark.parametrize("failing_renderer", ["html", "diagnostics"])
def test_canonical_jsonl_precedes_and_survives_optional_renderer_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    failing_renderer: str,
) -> None:
    """Optional presentation failures must leave canonical JSONL valid and report partial."""
    caplog.set_level(logging.INFO)
    args = argparse.Namespace(
        output_dir=tmp_path,
    )
    result = PerformanceResult(
        model_name="org/model",
        generation=_StubGeneration(
            text="A complete response with enough captured evidence.",
            generation_tokens=20,
        ),
        success=True,
    )
    provenance: check_models.ModelProvenanceRecord = {
        "model": result.model_name,
        "requested_revision": None,
        "resolved_revision": "sha",
        "snapshot_path": "~/.cache/snapshots/sha",
    }
    context = check_models._build_report_render_context(
        results=[result],
        prompt="Describe the image.",
        system_info={},
        model_provenance={result.model_name: provenance},
    )
    paths = check_models._resolve_report_output_paths(args)
    for path in (
        paths.index,
        paths.html,
        paths.gallery_markdown,
        paths.jsonl,
        paths.diagnostics,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    inputs = check_models.ReportGenerationInputs(
        library_versions={"mlx": "0.0.0"},
        prompt="Describe the image.",
        metadata=None,
        overall_time=1.0,
        image_path=None,
        report_context=context,
        output_paths=paths,
        runtime_fingerprint={},
    )
    events: list[str] = []
    real_replace_text = check_models._replace_text_file

    def record_replacements(path: Path, content: str) -> None:
        if path == paths.jsonl and '"_type": "metadata"' in content:
            events.append("jsonl")
        real_replace_text(path, content)

    def fail_renderer(*_args: object, **_kwargs: object) -> None:
        events.append(failing_renderer)
        message = f"synthetic {failing_renderer} failure"
        raise ValueError(message)

    monkeypatch.setattr(check_models, "_replace_text_file", record_replacements)
    monkeypatch.setattr(
        check_models,
        "generate_html_report" if failing_renderer == "html" else "generate_diagnostics_report",
        fail_renderer,
    )

    outcomes = check_models._generate_reports_and_log_outputs(inputs)

    assert events[0] == "jsonl"
    assert failing_renderer in events
    records = [json.loads(line) for line in paths.jsonl.read_text(encoding="utf-8").splitlines()]
    assert records[0]["_type"] == "metadata"
    assert records[1]["_type"] == "result"
    assert records[1]["model"] == result.model_name
    by_key = {outcome.key: outcome for outcome in outcomes}
    assert by_key["jsonl"].succeeded is True
    assert by_key[failing_renderer].succeeded is False
    messages = "\n".join(record.message for record in caplog.records)
    assert "Reports successfully generated" not in messages
    assert "Reports generated with 1 failure" in messages


def test_report_artifact_specs_are_the_metadata_source(tmp_path: Path) -> None:
    """Generated report path, run-json, and dashboard metadata should share specs."""
    args = argparse.Namespace(
        output_dir=tmp_path,
    )
    paths = check_models._resolve_report_output_paths(args)

    inputs = check_models.ReportGenerationInputs(
        library_versions={},
        prompt="p",
        metadata=None,
        overall_time=0.0,
        image_path=None,
        report_context=check_models._build_report_render_context(results=[], prompt="p"),
        output_paths=paths,
    )
    artifacts = check_models._build_report_artifacts(inputs)

    assert tuple(artifact.key for artifact in artifacts) == (
        "output_index",
        "html",
        "markdown_gallery",
        "diagnostics",
        "jsonl",
        "log",
        "environment",
        "run_issue_summary",
    )
    assert {artifact.public_key for artifact in artifacts} == {
        "output_index",
        "results_html",
        "model_gallery",
        "diagnostics",
        "results_jsonl",
        "log",
        "environment",
        "run_issue_summary",
    }


def test_output_index_links_only_retained_artifacts(tmp_path: Path) -> None:
    """The navigation index must not reintroduce retired or conditional artifacts."""
    reports_dir = tmp_path / "reports"
    paths = check_models.ReportOutputPaths(
        index=tmp_path / "index.md",
        html=reports_dir / "results.html",
        gallery_markdown=reports_dir / "model_gallery.md",
        diagnostics=reports_dir / "diagnostics.md",
        jsonl=tmp_path / "results.jsonl",
        log=tmp_path / "check_models.log",
        environment=tmp_path / "environment.log",
    )

    with patch.object(check_models._LinkStyleState, "value", "relative"):
        check_models.generate_output_index_report(
            paths.index,
            artifacts=check_models._build_report_artifacts(
                check_models.ReportGenerationInputs(
                    library_versions={},
                    prompt="p",
                    metadata=None,
                    overall_time=0.0,
                    image_path=None,
                    report_context=check_models._build_report_render_context(
                        results=[], prompt="p"
                    ),
                    output_paths=paths,
                )
            ),
        )

    objective_lines = check_models._wrap_markdown_text(check_models._run_objective_statement(None))
    assert paths.index.read_text(encoding="utf-8").splitlines() == [
        "# Check Models Output Index",
        "",
        "Assessment: Legacy assessment; profile not recorded",
        "",
        *objective_lines,
        "",
        (
            "- [results.html (self-contained page; download to view, GitHub shows its source)]"
            "(reports/results.html)"
        ),
        "- [model_gallery.md](reports/model_gallery.md)",
        "- [diagnostics.md](reports/diagnostics.md)",
        "- [results.jsonl](results.jsonl)",
        "- [check_models.log](check_models.log)",
        "- [environment.log](environment.log)",
    ]


def test_finalize_execution_does_not_read_history_for_current_reports(tmp_path: Path) -> None:
    """Current report statuses must not depend on append-only history."""
    args = _finalisation_args(tmp_path)
    result = PerformanceResult(
        model_name="dummy/model",
        generation=_StubGeneration(text="A complete response."),
        success=True,
    )
    expected = check_models._assess_result(result)

    with patch.object(
        check_models,
        "_load_history_run_records",
        side_effect=AssertionError("current reports must not read history"),
        create=True,
    ):
        _run_finalize_with_report_patches(
            args=args,
            results=[result],
            overall_start_time=time.time() - 0.5,
        )

    assert check_models._assess_result(result) == expected


def test_console_cap_note_is_neutral_without_degradation_evidence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A cap hit warns only when the assessment would also flag truncation."""
    clean_text = "Title: Two boats\n\nDescription: Two boats at sea.\n\nKeywords: boats, sea, sky."
    clean_cap = check_models.analyze_generation_text(
        clean_text,
        generated_tokens=500,
        requested_max_tokens=500,
    )
    assert clean_cap.likely_capped
    assert not clean_cap.token_cap_reasons

    generation = _StubGeneration(text=clean_text, generation_tokens=500)
    with caplog.at_level(logging.INFO, logger=check_models.logger.name):
        check_models._log_success_details(
            PerformanceResult(model_name="m", generation=generation, success=True),
            analysis=clean_cap,
        )

    assert "Output used the full requested token budget" in caplog.text
    assert "reached requested token limit" not in caplog.text

    degraded = check_models.analyze_generation_text(
        "boats boats boats boats boats boats boats boats boats boats boats boats",
        generated_tokens=500,
        requested_max_tokens=500,
    )
    assert degraded.likely_capped
    assert degraded.token_cap_reasons
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=check_models.logger.name):
        check_models._log_success_details(
            PerformanceResult(
                model_name="m",
                generation=_StubGeneration(text="boats boats", generation_tokens=500),
                success=True,
            ),
            analysis=degraded,
        )
    assert "reached requested token limit" in caplog.text


def test_success_details_log_every_quality_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The post-run block must not hide actionable mechanical observations."""
    analysis = GenerationQualityAnalysis(
        is_repetitive=True,
        repeated_token="loop",  # noqa: S106 - generated-text fixture, not a credential
        missing_sections=["keywords"],
        thinking_trace_incomplete=True,
        likely_capped=True,
        token_cap_reasons=["repetition"],
        unexpected_special_tokens=["<bad>"],
    )
    generation = _StubGeneration(text="loop", generation_tokens=500)
    result = PerformanceResult(
        model_name="dummy/model",
        generation=generation,
        success=True,
    )
    expected = (
        "Repetitive: 'loop'",
        "Labelled fields not detected: keywords",
        "Expected thinking trace did not reach a final answer",
        "Output reached requested token limit (500 tokens)",
        "Unexpected special token wrappers: <bad>",
    )

    with caplog.at_level(logging.INFO, logger=check_models.logger.name):
        check_models._log_success_details(result, analysis=analysis)
    messages = "\n".join(record.message for record in caplog.records)

    for message in expected:
        assert message in messages


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="Unix signal timer")
def test_timeout_decorator_retries_after_non_main_thread_call() -> None:
    """A call that cannot install a signal handler must not disable future calls."""
    manager = check_models.TimeoutManager(60)

    @manager
    def timer_active() -> bool:
        return signal.getitimer(signal.ITIMER_REAL)[0] > 0

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert not pool.submit(timer_active).result()
    assert timer_active()
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    with manager, ThreadPoolExecutor(max_workers=1) as pool:
        # SIGALRM is process-wide: a concurrent call that cannot arm a
        # timer must not disarm or attempt to restore the main thread's.
        assert pool.submit(timer_active).result()
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0


class TestSystemTelemetry:
    """System-pressure telemetry must aggregate per-probe and expose gaps."""

    def test_total_probe_failure_yields_zero_count_record(self) -> None:
        """All-None probes still produce a record so the gap is visible."""
        record = check_models._system_telemetry_record_from_probes(
            [check_models._TelemetryProbe(None, None)] * 2, mode="snapshot"
        )

        assert record == {
            "mode": "snapshot",
            "cpu_samples": 0,
            "memory_samples": 0,
            "power_samples": 0,
            "thermal_samples": 0,
        }
        status = check_models._telemetry_status_line(record)
        assert "thermal probe unavailable" in status
        assert "thermal-state probe unavailable" in status
        assert "memory-pressure probe unavailable" in status
        assert "power probe unavailable" in status

    def test_thermal_state_is_aggregated_named_and_marks_throttled_timings(self) -> None:
        """NSProcessInfo thermal state: the worst level and elevated count are kept.

        The pmset CPU speed limit reads unthrottled on Apple Silicon even under
        GPU heat, so the OS thermal state is the throttling signal.
        """
        probes = [check_models._TelemetryProbe(100.0, 1, "ac", 0, state) for state in (0, 1, 2)]
        record = check_models._system_telemetry_record_from_probes(probes, mode="snapshot")
        assert record["thermal_samples"] == 3
        assert record["thermal_state_max"] == 2
        assert record["thermal_elevated_samples"] == 2
        assert "thermal state max serious over 3 sample(s)" in (
            check_models._telemetry_status_line(record)
        )
        note = check_models._telemetry_degradation_note(record)
        assert note is not None
        assert "macOS thermal state reached serious" in note
        assert "; above nominal at 2 of 3 checks (before load and after cleanup)" in note
        assert "speed is left out of timing comparisons" in note
        assert "its output is still recorded and assessed" in note
        assert check_models._telemetry_degrades_timings(record)
        fair = check_models._system_telemetry_record_from_probes(probes[:2], mode="snapshot")
        fair_note = check_models._telemetry_degradation_note(fair)
        assert fair_note is not None
        assert (
            "macOS thermal state reached fair (warm, fans working; macOS is not reducing "
            "performance); above nominal at 1 of 2 checks" in fair_note
        )
        assert "left out" not in fair_note
        # Fair heat is context, not degradation: logged as information.
        assert not check_models._telemetry_degrades_timings(fair)
        both = check_models._system_telemetry_record_from_probes(
            [check_models._TelemetryProbe(100.0, 1, "ac", 0, 1)] * 2, mode="snapshot"
        )
        both_note = check_models._telemetry_degradation_note(both)
        assert both_note is not None
        assert "at both checks (before load and after cleanup)" in both_note
        continuous = check_models._system_telemetry_record_from_probes(
            probes, mode="continuous", interval_s=2.0
        )
        continuous_note = check_models._telemetry_degradation_note(continuous)
        assert continuous_note is not None
        assert "in 2 of 3 readings taken every 2 s during the run" in continuous_note

    @pytest.mark.parametrize(
        ("states", "worst", "above"),
        [
            ((1, 2), "serious", "at both checks"),
            ((0, 2), "serious", "at 1 of 2 checks"),
            ((2, 3), "critical", "at both checks"),
        ],
    )
    def test_worst_thermal_level_is_not_attached_to_the_elevated_count(
        self, states: tuple[int, int], worst: str, above: str
    ) -> None:
        """Regression: fair-then-serious read as "serious ... at both checks"."""
        probes = [check_models._TelemetryProbe(100.0, 1, "ac", 0, state) for state in states]
        record = check_models._system_telemetry_record_from_probes(probes, mode="snapshot")
        note = check_models._telemetry_degradation_note(record)
        assert note is not None
        assert f"macOS thermal state reached {worst} (" in note
        assert f"); above nominal {above} (before load and after cleanup)" in note
        assert f"{worst} ({worst}" not in note
        continuous = check_models._system_telemetry_record_from_probes(
            [*probes, probes[0]], mode="continuous", interval_s=2.0
        )
        continuous_note = check_models._telemetry_degradation_note(continuous)
        assert continuous_note is not None
        assert f"reached {worst} (" in continuous_note
        assert "above nominal in " in continuous_note
        assert "readings taken every 2 s during the run" in continuous_note

    def test_worst_memory_pressure_is_not_attached_to_the_elevated_count(self) -> None:
        """A warning check and a critical check read as "reached critical; above normal at both"."""
        probes = [check_models._TelemetryProbe(100.0, level) for level in (2, 4)]
        record = check_models._system_telemetry_record_from_probes(probes, mode="snapshot")
        note = check_models._telemetry_degradation_note(record)
        assert note is not None
        assert "memory pressure reached critical; above normal at both checks" in note

    def test_system_state_note_is_logged_in_the_models_closing_block(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Warm-only notes are information; slowing states warn; both name the model."""
        probe = check_models._TelemetryProbe
        warm = check_models._system_telemetry_record_from_probes(
            [probe(100.0, 1, "ac", 0, 1)] * 2, mode="snapshot"
        )
        hot = check_models._system_telemetry_record_from_probes(
            [probe(100.0, 1, "ac", 0, 2)] * 2, mode="snapshot"
        )
        result = check_models.PerformanceResult(model_name="org/m", generation=None, success=False)
        with caplog.at_level(logging.INFO, logger=check_models.logger.name):
            check_models._log_system_state_note(replace(result, system_telemetry=warm))
            check_models._log_system_state_note(replace(result, system_telemetry=hot))
            check_models._log_system_state_note(result)
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert records[0][0] == logging.INFO
        assert records[0][1].startswith("System state for org/m: macOS thermal state reached fair")
        assert records[1][0] == logging.WARNING
        assert "System state for org/m: macOS thermal state reached serious" in records[1][1]
        assert len(records) == 2

    def test_thermal_state_reader_degrades_to_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No runtime, a failing call or an unknown level all read as unavailable."""
        monkeypatch.setattr(check_models, "_thermal_state_reader", lambda: None)
        assert check_models._sample_thermal_state() is None
        monkeypatch.setattr(check_models, "_thermal_state_reader", lambda: lambda: 7)
        assert check_models._sample_thermal_state() is None
        monkeypatch.setattr(check_models, "_thermal_state_reader", lambda: lambda: 1)
        assert check_models._sample_thermal_state() == 1

    def test_throttled_models_never_shape_bands_or_ratios(self) -> None:
        """Serious-or-worse thermal rows are excluded like sleep gaps; fair rows are not."""
        assert check_models._history_band_tps_sample({"generation_tps": 50.0}) == 50.0
        assert (
            check_models._history_band_tps_sample({"generation_tps": 50.0, "thermal_state_max": 1})
            == 50.0
        )
        assert (
            check_models._history_band_tps_sample({"generation_tps": 50.0, "thermal_state_max": 2})
            is None
        )

        def row(state: int) -> check_models.JsonlResultRecord:
            return cast(
                "check_models.JsonlResultRecord",
                {
                    "model": f"org/m{state}",
                    "metrics": {"prompt_tps": 100.0, "generation_tps": 50.0},
                    "system_telemetry": {"thermal_state_max": state},
                },
            )

        assert check_models._prefill_tps_ratio(row(0), row(1)) == 1.0
        assert check_models._prefill_tps_ratio(row(2), row(0)) is None
        notes = check_models._run_environment_notes("current", [row(0), row(3)])
        assert any("thermal state during 1 model(s) (org/m3)" in note for note in notes)

    def test_record_aggregates_min_max_and_per_probe_counts(self) -> None:
        """Aggregates keep the throttling floor, pressure ceiling, and counts."""
        record = check_models._system_telemetry_record_from_probes(
            [
                check_models._TelemetryProbe(100.0, 1),
                check_models._TelemetryProbe(62.0, 2),
                check_models._TelemetryProbe(100.0, None),
            ],
            mode="continuous",
            interval_s=1.5,
        )

        assert record == {
            "mode": "continuous",
            "interval_s": 1.5,
            "cpu_samples": 3,
            "memory_samples": 2,
            "cpu_speed_limit_min_pct": 62.0,
            "cpu_throttled_samples": 1,
            "memory_pressure_level_max": 2,
            "memory_pressure_elevated_samples": 1,
            "power_samples": 0,
            "thermal_samples": 0,
        }

    def test_partial_probe_failure_stays_visible(self) -> None:
        """A missing probe is reported as unavailable, never as clean."""
        record = check_models._system_telemetry_record_from_probes(
            [check_models._TelemetryProbe(100.0, None)] * 2, mode="snapshot"
        )

        assert record is not None
        assert record["cpu_samples"] == 2
        assert record["memory_samples"] == 0
        status = check_models._telemetry_status_line(record)
        assert "memory-pressure probe unavailable" in status
        assert "CPU speed limit min 100% over 2 sample(s)" in status
        assert "mode snapshot" in status

    def test_degradation_note_reports_throttle_and_pressure(self) -> None:
        """Throttled CPU and elevated pressure both appear in the note."""
        note = check_models._telemetry_degradation_note(
            {
                "mode": "continuous",
                "cpu_samples": 4,
                "cpu_speed_limit_min_pct": 62.0,
                "cpu_throttled_samples": 2,
                "memory_samples": 4,
                "memory_pressure_level_max": 4,
                "memory_pressure_elevated_samples": 1,
            }
        )

        assert note is not None
        assert "CPU speed limited to 62%" in note
        assert "critical" in note

    def test_degradation_note_none_when_clean(self) -> None:
        """An unthrottled, normal-pressure run produces no note."""
        note = check_models._telemetry_degradation_note(
            {
                "mode": "snapshot",
                "cpu_samples": 2,
                "cpu_speed_limit_min_pct": 100.0,
                "cpu_throttled_samples": 0,
                "memory_samples": 2,
                "memory_pressure_level_max": 1,
                "memory_pressure_elevated_samples": 0,
            }
        )

        assert note is None

    def test_sampler_snapshot_delegates_to_probe_aggregation(self) -> None:
        """The continuous sampler aggregates its probe list with its interval."""
        sampler = check_models._SystemTelemetrySampler(interval_s=1.5)
        sampler._probes.extend(
            [check_models._TelemetryProbe(100.0, 1), check_models._TelemetryProbe(80.0, 2)]
        )

        snapshot = sampler.snapshot()

        assert snapshot is not None
        assert snapshot["mode"] == "continuous"
        assert snapshot["interval_s"] == 1.5
        assert snapshot["cpu_speed_limit_min_pct"] == 80.0

    def test_thermal_sample_parses_pmset_output(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """CPU_Speed_Limit is extracted from pmset -g therm output."""
        monkeypatch.setattr(
            check_models,
            "_run_macos_toolchain_command",
            lambda *_args, **_kwargs: "CPU_Speed_Limit \t= 62\nCPU_Available_CPUs \t= 14",
        )

        assert check_models._sample_thermal_cpu_speed_limit_pct() == 62.0

    def test_stop_during_power_read_keeps_only_completed_readings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stopping in pmset batt must not launch a further pmset for power mode."""
        sampler = check_models._SystemTelemetrySampler(interval_s=60)
        battery_started = threading.Event()

        def command(args: Sequence[str], **_kwargs: object) -> str:
            if args[-1] == "therm":
                return "CPU_Speed_Limit = 72"
            if args[-1] == "batt":
                battery_started.set()
                assert sampler._stop_event.wait(5)
                return "Now drawing from 'Battery Power'"
            return "powermode 1"

        monkeypatch.setattr(check_models, "_run_macos_toolchain_command", command)
        monkeypatch.setattr(check_models, "_sample_memory_pressure_level", lambda: 1)
        monkeypatch.setattr(check_models, "_sample_thermal_state", lambda: 0)
        sampler.start()
        try:
            assert battery_started.wait(5)
        finally:
            sampler.stop()
        record = sampler.snapshot()
        assert record["cpu_speed_limit_min_pct"] == 72
        assert record["on_battery_samples"] == 1
        assert "low_power_samples" not in record

    def test_thermal_sample_treats_no_power_status_as_unthrottled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nominal Apple Silicon thermals report as an unthrottled 100%."""
        monkeypatch.setattr(
            check_models,
            "_run_macos_toolchain_command",
            lambda *_args, **_kwargs: (
                "Note: No thermal warning level has been recorded\n"
                "Note: No performance warning level has been recorded\n"
                "Note: No CPU power status has been recorded"
            ),
        )

        assert check_models._sample_thermal_cpu_speed_limit_pct() == 100.0

    @pytest.mark.parametrize(
        ("status", "size", "expected"), [(0, 4, 2), (-1, 4, None), (0, 1, None)]
    )
    def test_pressure_sample_reads_native_integer_without_spawning(
        self, monkeypatch: pytest.MonkeyPatch, status: int, size: int, expected: int | None
    ) -> None:
        """A failed or short sysctl read must not be counted as normal pressure."""

        def sysctl(
            name: bytes, value: ctypes.c_void_p, length: ctypes.c_void_p, new: object, new_len: int
        ) -> int:
            assert (name, new, new_len) == (b"kern.memorystatus_vm_pressure_level", None, 0)
            ctypes.cast(value, ctypes.POINTER(ctypes.c_int))[0] = 2
            ctypes.cast(length, ctypes.POINTER(ctypes.c_size_t))[0] = size
            return status

        monkeypatch.setattr(check_models.sys, "platform", "darwin")
        with (
            patch.object(ctypes, "CDLL") as library,
            patch.object(
                check_models,
                "_run_macos_toolchain_command",
                side_effect=AssertionError("spawned sysctl"),
            ),
        ):
            library.return_value.sysctlbyname.side_effect = sysctl
            check_models._memory_pressure_reader.cache_clear()
            try:
                assert check_models._sample_memory_pressure_level() == expected
            finally:
                check_models._memory_pressure_reader.cache_clear()

    def test_jsonl_record_carries_system_telemetry(self) -> None:
        """Per-model telemetry lands in the results.jsonl record when present."""
        telemetry: check_models.SystemTelemetryRecord = {
            "mode": "snapshot",
            "cpu_samples": 2,
            "memory_samples": 2,
            "cpu_speed_limit_min_pct": 100.0,
            "cpu_throttled_samples": 0,
        }
        result = check_models.PerformanceResult(
            model_name="org/telemetry",
            generation=None,
            success=False,
            system_telemetry=telemetry,
        )
        assessment = check_models._assess_result(result)

        record = check_models._build_jsonl_result_record(
            result,
            assessment,
            requested_revision=None,
            model_provenance={
                "model": "org/telemetry",
                "requested_revision": None,
                "resolved_revision": "rev",
                "snapshot_path": None,
            },
        )

        assert record["system_telemetry"] == telemetry


def _pmset_stub(*, drawing: str | None, powermode: str | None) -> Callable[..., str | None]:
    """Return a _run_macos_toolchain_command stand-in for the two pmset reads."""

    def _run(command: Sequence[str], **_kwargs: object) -> str | None:
        if tuple(command) == ("/usr/bin/pmset", "-g", "batt"):
            return None if drawing is None else f"Now drawing from '{drawing}'\n -InternalBattery-0"
        if tuple(command) == ("/usr/bin/pmset", "-g"):
            return (
                None
                if powermode is None
                else f"System-wide power settings:\n powermode {powermode}"
            )
        return None

    return _run


def test_power_state_sample_parses_pmset_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Power source and pmset power mode are read from the two sudo-free pmset commands."""
    monkeypatch.setattr(
        check_models,
        "_run_macos_toolchain_command",
        _pmset_stub(drawing="Battery Power", powermode="1"),
    )
    assert check_models._sample_power_state() == ("battery", 1)
    monkeypatch.setattr(
        check_models, "_run_macos_toolchain_command", _pmset_stub(drawing="AC Power", powermode="0")
    )
    assert check_models._sample_power_state() == ("ac", 0)
    monkeypatch.setattr(
        check_models, "_run_macos_toolchain_command", _pmset_stub(drawing=None, powermode=None)
    )
    assert check_models._sample_power_state() == (None, None)


def test_telemetry_record_aggregates_power_per_probe() -> None:
    """Power facts aggregate per probe; a probe without them counts as unavailable."""
    record = check_models._system_telemetry_record_from_probes(
        [
            check_models._TelemetryProbe(100.0, 1),
            check_models._TelemetryProbe(100.0, 1, "battery", 1),
            check_models._TelemetryProbe(100.0, 1, "ac", 0),
        ],
        mode="snapshot",
    )
    assert record["cpu_samples"] == 3
    assert record["power_samples"] == 2
    assert record["on_battery_samples"] == 1
    assert record["low_power_samples"] == 1
    status = check_models._telemetry_status_line(record)
    assert "power: battery for 1 of 2 sample(s)" in status
    assert "low power mode for 1 of 2 sample(s)" in status
    high = check_models._system_telemetry_record_from_probes(
        [check_models._TelemetryProbe(100.0, 1, "ac", 2)], mode="snapshot"
    )
    assert high["low_power_samples"] == 0
    assert "low power" not in check_models._telemetry_status_line(high)
    # Battery power is a recorded fact, never a degradation verdict.
    assert check_models._telemetry_degradation_note(record) is None
    bare = check_models._system_telemetry_record_from_probes(
        [check_models._TelemetryProbe(100.0, 1)], mode="snapshot"
    )
    assert bare["power_samples"] == 0
    assert "power probe unavailable" in check_models._telemetry_status_line(bare)


def test_gpu_utilization_sample_discards_the_stale_first_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each sample takes two ioreg reads and keeps the second: the first can be stale."""
    outputs: list[str | None] = [
        # A stale first read (finished inference) followed by the current one.
        '"PerformanceStatistics" = {"Device Utilization %"=92}',
        (
            '"PerformanceStatistics" = {"Tiler Utilization %"=9,"Device Utilization %"=37}\n'
            '"PerformanceStatistics" = {"Device Utilization %"=5}'
        ),
        '"PerformanceStatistics" = {"Device Utilization %"=0}',
        '"PerformanceStatistics" = {"In use system memory"=1}',
        None,
    ]
    monkeypatch.setattr(check_models, "_GPU_REREAD_DELAY_S", 0.0)
    monkeypatch.setattr(
        check_models, "_run_macos_toolchain_command", lambda *_args, **_kwargs: outputs.pop(0)
    )
    assert check_models._sample_gpu_utilization_pct() == 37
    assert check_models._sample_gpu_utilization_pct() is None
    # An unavailable first read ends the sample without a second one.
    assert check_models._sample_gpu_utilization_pct() is None
    assert outputs == []


def test_telemetry_records_other_processes_on_the_gpu() -> None:
    """Snapshot GPU readings aggregate per probe; zero readings never claim an idle GPU."""
    probe = functools.partial(check_models._TelemetryProbe, 100.0, 1, "ac", 0, 0)
    record = check_models._system_telemetry_record_from_probes(
        [probe(gpu_utilization_pct=0), probe(gpu_utilization_pct=37)], mode="snapshot"
    )
    assert record["gpu_samples"] == 2
    assert record["gpu_utilization_max_pct"] == 37
    assert record["gpu_busy_samples"] == 1
    assert record["gpu_sample_method"] == "reread"
    assert (
        "GPU activity outside harness inference: max 37% at 2 instantaneous check(s); "
        "activity between checks is not observed"
    ) in (check_models._telemetry_status_line(record))
    assert check_models._telemetry_degradation_note(record) == (
        "GPU activity detected outside harness inference (up to 37%) at 1 of 2 checks "
        "(before load and after cleanup)"
    )
    # A recorded fact: it does not by itself exclude the model from timing comparisons.
    assert not check_models._telemetry_degrades_timings(record)
    idle = check_models._system_telemetry_record_from_probes(
        [probe(gpu_utilization_pct=0), probe(gpu_utilization_pct=0)], mode="snapshot"
    )
    assert idle["gpu_busy_samples"] == 0
    assert check_models._telemetry_degradation_note(idle) is None
    # Zero at both instants is stated with its limit, never as an uncontended GPU.
    idle_status = check_models._telemetry_status_line(idle)
    assert "max 0% at 2 instantaneous check(s); activity between checks is not observed" in (
        idle_status
    )
    assert not re.search(r"idle|uncontended|no other", idle_status)
    # Continuous samples overlap inference and never carry a GPU reading.
    unread = check_models._system_telemetry_record_from_probes([probe()], mode="continuous")
    assert "gpu_samples" not in unread

    def result(model: str, telemetry: check_models.SystemTelemetryRecord) -> object:
        return {"model": model, "system_telemetry": telemetry}

    records = cast(
        "list[check_models.JsonlResultRecord]",
        [result("org/a", record), result("org/b", idle), result("org/c", unread)],
    )
    assert check_models._run_environment_notes("current", records) == [
        (
            "current run detected GPU activity outside harness inference at the checks "
            "around 1 of 3 models (up to 37%)"
        )
    ]


def test_gpu_readings_from_before_the_stale_read_fix_are_marked_unreliable() -> None:
    """Records without the reread marker keep their numbers but never claim other GPU work."""
    legacy: check_models.SystemTelemetryRecord = {
        "mode": "snapshot",
        "cpu_samples": 2,
        "memory_samples": 2,
        "gpu_samples": 2,
        "gpu_utilization_max_pct": 99,
        "gpu_busy_samples": 1,
    }
    assert check_models._telemetry_degradation_note(legacy) is None
    status = check_models._telemetry_status_line(legacy)
    assert "GPU reading max 99% at 2 check(s), taken before the 0.17.47 stale-read fix" in status
    assert "outside harness inference" not in status
    records = cast(
        "list[check_models.JsonlResultRecord]",
        [{"model": "org/a", "system_telemetry": legacy}],
    )
    (note,) = check_models._run_environment_notes("current", records)
    assert note.startswith(
        "current run's GPU readings were non-zero around 1 of 1 models (up to 99%), but were "
        "taken before the 0.17.47 stale-read fix"
    )
    assert "not evidence of other GPU work" in note


def test_wall_clock_gap_is_attached_only_beyond_the_threshold() -> None:
    """A sleep mid-model shows as wall time outrunning process time; small drift is ignored."""
    assert (
        check_models._attach_wall_clock_gap(None, wall_elapsed_s=12.0, process_elapsed_s=9.8)
        is None
    )
    slept = check_models._attach_wall_clock_gap(None, wall_elapsed_s=690.9, process_elapsed_s=9.8)
    assert slept == {
        "mode": "off",
        "cpu_samples": 0,
        "memory_samples": 0,
        "wall_clock_gap_s": 681.1,
    }
    original: check_models.SystemTelemetryRecord = {
        "mode": "snapshot",
        "cpu_samples": 2,
        "memory_samples": 2,
    }
    enriched = check_models._attach_wall_clock_gap(
        original, wall_elapsed_s=100.0, process_elapsed_s=10.0
    )
    assert enriched is not None
    assert enriched["wall_clock_gap_s"] == 90.0
    assert "wall_clock_gap_s" not in original
    note = check_models._telemetry_degradation_note(enriched)
    assert note is not None
    assert "wall clock ran 90s ahead of the process clock" in note
    assert "wall-clock gap 90s" in check_models._telemetry_status_line(enriched)
    assert check_models._telemetry_wall_clock_gap(enriched) == 90.0
    assert check_models._telemetry_wall_clock_gap(original) is None


def test_run_start_system_facts_are_reused_not_re_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Facts labelled (run start) keep their run-start values in reports and the summary.

    Regression: the final summary and the reports re-read the system facts at
    the end of the sweep and labelled end-of-run values "(run start)" (power
    read Battery at the top of the log and AC at the bottom).
    """
    monkeypatch.setattr(
        check_models,
        "get_system_characteristics",
        lambda: pytest.fail("finalisation must not re-read the system facts"),
    )
    result = PerformanceResult(model_name="dummy/model", generation=_StubGeneration(), success=True)
    with ExitStack() as stack:
        for patch_target in _FINALIZE_REPORT_PATCHES:
            stack.enter_context(patch(patch_target))
        stack.enter_context(
            patch("check_models.append_history_record", return_value=_finalize_history_stub())
        )
        stack.enter_context(patch("check_models.generate_diagnostics_report", return_value=False))
        stack.enter_context(
            patch("check_models.generate_run_issue_summary_report", return_value=None)
        )
        context_builder = stack.enter_context(
            patch(
                "check_models._build_report_render_context",
                wraps=check_models._build_report_render_context,
            )
        )
        finalize_execution(
            args=_finalisation_args(tmp_path),
            results=[result],
            run_facts=check_models.RunStartFacts(
                library_versions={"mlx": "0.0.0"},
                system_info={"Power Source (run start)": "Battery"},
            ),
            overall_start_time=time.time() - 0.5,
            prompt="test prompt",
        )

    assert context_builder.call_args.kwargs["system_info"] == {
        "Power Source (run start)": "Battery"
    }


def test_standalone_report_context_leaves_missing_system_facts_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A context built without captured facts never measures the system now."""
    monkeypatch.setattr(
        check_models,
        "get_system_characteristics",
        lambda: pytest.fail("reporting must not probe the system"),
    )
    assert check_models._build_report_render_context(results=[], prompt="p").system_info == {}
    assert check_models._build_html_report_context(results=[], prompt="p").system_info == {}


def test_environment_dump_lists_an_editable_install_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: editable installs (dist-info plus checkout on sys.path) were listed twice."""

    class _Dist:
        def __init__(self, name: str, version: str) -> None:
            self.metadata = {"Name": name, "Version": version}

    found = [_Dist("mlx", "0.32.3"), _Dist("mlx", "0.32.3"), _Dist("rich", "15.0.0")]
    found += [_Dist("tokenizers", "1.0"), _Dist("tokenizers", "0.9")]
    monkeypatch.setattr(check_models, "distributions", lambda: found)
    path = tmp_path / "environment.log"
    assert check_models._dump_environment_to_log(path)
    lines = check_models._read_text_file(path).splitlines()
    packages = [line for line in lines if "==" in line and not line.startswith("=")]
    assert packages == ["mlx==0.32.3", "rich==15.0.0", "tokenizers==0.9", "tokenizers==1.0"]
    assert "Total packages: 4" in lines


def test_one_package_at_two_versions_is_an_environment_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two versions of one name decide which code runs; the same version twice does not."""

    class _Dist:
        def __init__(self, name: str, version: str) -> None:
            self.metadata = {"Name": name, "Version": version}

    found = [_Dist("mlx", "0.32.3"), _Dist("mlx", "0.32.3"), _Dist("Mlx_VLM", "0.7.3")]
    found.append(_Dist("mlx-vlm", "0.6.0"))
    monkeypatch.setattr(check_models, "distributions", lambda: found)
    assert check_models._detect_distribution_version_conflicts() == [
        (
            "mlx-vlm is installed at 2 versions (0.6.0, 0.7.3); which one is imported "
            "depends on sys.path order"
        )
    ]
