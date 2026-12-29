"""Mock-based tests for process_image_with_model."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import io
import itertools
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import types
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest
from rich.console import Console
from transformers.processing_utils import ProcessorMixin

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from typing import Any, TextIO

import check_models

OPEN_THINK_MARKER = "<think>"
CLOSE_THINK_MARKER = "</think>"


@pytest.fixture(autouse=True)
def _no_native_mlx_vlm_utils(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep these mocked-runtime tests from importing the real ``mlx_vlm.utils``.

    The prompt-token and prompt-composition diagnostics look it up at run
    time; importing it loads native MLX, which aborts where Metal is
    unavailable. Native coverage belongs in the marked e2e tests.
    """
    monkeypatch.setattr(check_models, "_optional_mlx_vlm_utils_attribute", lambda _name: None)


@dataclass
class _FakeGenerationResult:
    """Minimal stand-in for mlx_vlm GenerationResult."""

    text: str = "Hello world"
    token: object | None = None
    logprobs: object | None = None
    prompt_tokens: int = 50
    generation_tokens: int = 20
    total_tokens: int = 70
    prompt_tps: float = 100.0
    generation_tps: float = 42.0
    peak_memory: float = 1.2
    finish_reason: str | None = None


def _fake_run(
    generation: _FakeGenerationResult | None = None,
    *,
    observations: check_models.StreamObservations | None = None,
) -> check_models._GenerationRun:
    """Wrap a fake upstream result with the harness measurements a real run returns."""
    return check_models._GenerationRun(
        output=cast("Any", generation if generation is not None else _FakeGenerationResult()),
        duration_s=0.0,
        observations=observations
        if observations is not None
        else check_models.StreamObservations(),
        prompt_diagnostics=check_models.PromptDiagnostics(),
        active_memory_gb=0.5,
        cache_memory_gb=0.3,
        model_load_active_memory_gb=None,
        model_weight_buffer_gb=None,
    )


class _FakeModel:
    config: object = object()

    @staticmethod
    def parameters() -> list[object]:
        return []


class _FakeProcessor:
    """Minimal processor satisfying mlx-vlm's typed generation protocol."""

    tokenizer: object = object()
    detokenizer: object = object()


class _FakeLegacyProcessor:
    """Tokenizer-like processor accepted by mlx-vlm's legacy generation path."""

    detokenizer: object = object()

    @staticmethod
    def decode(*_args: object, **_kwargs: object) -> str:
        return ""

    @staticmethod
    def batch_decode(*_args: object, **_kwargs: object) -> list[str]:
        return []


class _FakeStepProcessor(_FakeLegacyProcessor, ProcessorMixin):
    """Callable image processor without an ``image_processor`` attribute."""

    def __init__(self) -> None:
        """Skip ProcessorMixin construction; the preflight needs only interfaces."""

    def __call__(self, *_args: object, **_kwargs: object) -> dict[str, object]:
        return {}


class _FakeMxRuntime:
    """Minimal MLX runtime stand-in for mock-based generation tests."""

    @staticmethod
    def synchronize() -> None:
        return None

    @staticmethod
    def get_active_memory() -> float:
        return 0.0

    @staticmethod
    def get_cache_memory() -> float:
        return 0.0

    @staticmethod
    def get_peak_memory() -> float:
        return 0.0

    @staticmethod
    def eval(_params: object) -> None:
        return None


class _RecordingMxRuntime:
    """MLX runtime stand-in that records synchronization and memory probes."""

    def __init__(self) -> None:
        self.sync_calls = 0
        self.eval_calls = 0
        self.active_calls = 0
        self.cache_calls = 0
        self.peak_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1

    def get_active_memory(self) -> float:
        self.active_calls += 1
        return 0.0

    def get_cache_memory(self) -> float:
        self.cache_calls += 1
        return 0.0

    def get_peak_memory(self) -> float:
        self.peak_calls += 1
        return 0.0

    def eval(self, _params: object) -> None:
        self.eval_calls += 1


class _SequencedMxRuntime(_RecordingMxRuntime):
    """MLX runtime stand-in with deterministic active-memory samples."""

    def __init__(self, active_values: Sequence[float], *, cache_value: float = 0.0) -> None:
        super().__init__()
        self._active_values = tuple(active_values)
        self._cache_value = cache_value

    def get_active_memory(self) -> float:
        self.active_calls += 1
        if not self._active_values:
            return 0.0
        value_index = min(self.active_calls - 1, len(self._active_values) - 1)
        return self._active_values[value_index]

    def get_cache_memory(self) -> float:
        self.cache_calls += 1
        return self._cache_value


def _build_params(image_path: Path) -> check_models.ProcessImageParams:
    """Return default ProcessImageParams for testing."""
    return check_models.ProcessImageParams(  # skylos: ignore[SKY-D213] setting only, no model load
        model_identifier="test/fake-model",
        image_path=str(image_path),
        prompt="Describe this image.",
        max_tokens=50,
        temperature=0.0,
        timeout=30.0,
        verbose=False,
        trust_remote_code=True,
        top_p=1.0,
        min_p=0.0,
        top_k=0,
        repetition_penalty=None,
        repetition_context_size=20,
        lazy=False,
        max_kv_size=None,
        kv_bits=None,
        kv_quant_scheme="uniform",
        kv_group_size=64,
        quantized_kv_start=check_models.DEFAULT_QUANTIZED_KV_START,
    )


class TestProcessImageWithModelMock:
    """Tests using mocked internals to verify process_image_with_model orchestration."""

    def test_success_returns_performance_result(self, test_image: Path) -> None:
        """Successful generation should produce a PerformanceResult with success=True."""
        params = _build_params(test_image)

        with patch.object(
            check_models,
            "_run_model_generation",
            return_value=_fake_run(),
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is True
        assert result.model_name == "test/fake-model"
        assert result.generation is not None
        assert result.quality_analysis is not None
        assert result.runtime_diagnostics is not None
        assert result.runtime_diagnostics.first_token_latency_s == 0.5

    def test_process_records_upstream_generation_entry(self, test_image: Path) -> None:
        """A successful upstream call should retain the deepest entered boundary."""
        params = _build_params(test_image)

        def _run_with_boundaries(
            *_args: object,
            phase_callback: Callable[[str], None],
            **_kwargs: object,
        ) -> check_models._GenerationRun:
            phase_callback("model_load")
            phase_callback("decode")
            return _fake_run()

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=_run_with_boundaries,
        ):
            result = check_models.process_image_with_model(params)

        assert result.upstream_boundary == "generation_started"
        assert result.generation is not None
        assert result.generation.text == "Hello world"

    def test_process_records_upstream_load_failure(self, test_image: Path) -> None:
        """A load exception should retain that upstream loading was entered."""
        params = _build_params(test_image)
        load_error = "loader raised"

        def _fail_during_load(
            *_args: object,
            phase_callback: Callable[[str], None],
            **_kwargs: object,
        ) -> _FakeGenerationResult:
            phase_callback("model_load")
            raise ValueError(load_error)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=_fail_during_load,
        ):
            result = check_models.process_image_with_model(params)

        assert result.upstream_boundary == "load_started"

    def test_process_records_upstream_generation_failure(self, test_image: Path) -> None:
        """A decode exception should retain that upstream generation was entered."""
        params = _build_params(test_image)
        generation_error = "generator raised"

        def _fail_during_generation(
            *_args: object,
            phase_callback: Callable[[str], None],
            **_kwargs: object,
        ) -> _FakeGenerationResult:
            phase_callback("model_load")
            phase_callback("decode")
            raise ValueError(generation_error)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=_fail_during_generation,
        ):
            result = check_models.process_image_with_model(params)

        assert result.upstream_boundary == "generation_started"

    def test_extract_generation_performance_data_uses_generation_result(self) -> None:
        """Performance snapshots should prefer upstream GenerationResult metrics."""
        fake_result = _FakeGenerationResult(
            prompt_tokens=11,
            generation_tokens=7,
            total_tokens=18,
            prompt_tps=22.0,
            generation_tps=33.0,
            peak_memory=4.5,
        )

        metrics = check_models._extract_generation_performance_data(fake_result)

        assert metrics.prompt_tokens == 11
        assert metrics.generation_tokens == 7
        assert metrics.total_tokens == 18
        assert metrics.prompt_tps == 22.0
        assert metrics.generation_tps == 33.0
        assert metrics.peak_memory_gb == 4.5
        assert metrics.first_token_latency_s == 0.5

    def test_load_model_forwards_upstream_load_flags(self, test_image: Path) -> None:
        """Image-relevant mlx-vlm load flags should reach mlx_vlm.utils.load."""
        params = replace(
            _build_params(test_image),
            force_download=True,
            quantize_activations=True,
        )
        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()

        with patch.object(
            check_models,
            "load",
            return_value=(fake_model, fake_processor),
        ) as mock_load:
            model, processor, config = check_models._load_model(params)

        assert model is fake_model
        assert processor is fake_processor
        assert config is fake_model.config
        assert mock_load.call_args.kwargs["force_download"] is True
        assert mock_load.call_args.kwargs["quantize_activations"] is True

    def test_load_model_retries_connectivity_failure_from_local_snapshot(
        self,
        test_image: Path,
        tmp_path: Path,
    ) -> None:
        """A transient Hub read must not block an already-cached model."""
        params = _build_params(test_image)
        snapshot = tmp_path / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()

        with (
            patch.object(
                check_models,
                "load",
                side_effect=[OSError("connection reset by peer"), (fake_model, fake_processor)],
            ) as mock_load,
            patch.object(
                check_models,
                "_resolve_model_snapshot",
                return_value=check_models.ResolvedSnapshot(snapshot, "refs/main"),
            ),
        ):
            model, processor, config = check_models._load_model(params)

        assert model is fake_model
        assert processor is fake_processor
        assert config is fake_model.config
        assert [call.kwargs["path_or_hf_repo"] for call in mock_load.call_args_list] == [
            params.model_identifier,
            str(snapshot),
        ]

    def test_load_model_forwards_the_requested_revision(self, test_image: Path) -> None:
        """A pinned --revision reaches upstream load() unchanged, alongside the model id."""
        params = replace(_build_params(test_image), revision="abc123def456")
        with patch.object(
            check_models, "load", return_value=(_FakeModel(), _FakeProcessor())
        ) as mock_load:
            check_models._load_model(params)
        assert mock_load.call_args.kwargs["path_or_hf_repo"] == params.model_identifier
        assert mock_load.call_args.kwargs["revision"] == "abc123def456"

    @pytest.mark.parametrize(
        ("load_error", "revision", "force_download"),
        [
            (ValueError("unsupported model config"), None, False),
            (OSError("connection reset by peer"), "different-revision", False),
            (OSError("connection reset by peer"), None, True),
        ],
    )
    def test_load_model_does_not_retry_unsafe_local_fallbacks(
        self,
        test_image: Path,
        tmp_path: Path,
        load_error: Exception,
        revision: str | None,
        force_download: bool,
    ) -> None:
        """Only unpinned ordinary connectivity failures may use cached state."""
        params = replace(
            _build_params(test_image),
            revision=revision,
            force_download=force_download,
        )
        snapshot = tmp_path / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)

        with (
            patch.object(check_models, "load", side_effect=load_error) as mock_load,
            patch.object(
                check_models,
                "_resolve_model_snapshot_path",
                return_value=snapshot,
            ),
            pytest.raises(type(load_error), match=str(load_error)),
        ):
            check_models._load_model(params)

        assert mock_load.call_count == 1

    def test_preflight_accepts_custom_image_processor_without_attribute(self) -> None:
        """Native-compatible custom processors need not expose HF internals."""
        check_models._run_model_preflight_validators(
            model_identifier="org/step",
            processor=_FakeStepProcessor(),
            config={"model_type": "step3p7"},
        )

    def test_timeout_returns_failure(self, test_image: Path) -> None:
        """TimeoutError during generation should produce success=False."""
        params = _build_params(test_image)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=TimeoutError("timed out"),
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert result.error_type == "TimeoutError"
        assert result.failure_phase is not None
        assert result.error_code is not None
        assert result.error_signature is not None

    def test_value_error_returns_failure(self, test_image: Path) -> None:
        """ValueError during generation should produce success=False with error info."""
        params = _build_params(test_image)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=ValueError("bad config"),
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert result.error_type == "ValueError"
        assert "bad config" in (result.error_message or "")
        assert result.failure_phase is not None
        assert result.error_code is not None

    def test_os_error_returns_failure(self, test_image: Path) -> None:
        """OSError during generation should produce success=False."""
        params = _build_params(test_image)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=OSError("disk full"),
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert result.error_type == "OSError"
        assert result.failure_phase is not None

    def test_failure_captures_stdout_and_stderr(self, test_image: Path) -> None:
        """Failure result should include captured stdout/stderr text."""
        params = _build_params(test_image)

        def _raise_after_output(*_args: object, **_kwargs: object) -> _FakeGenerationResult:
            sys.stdout.write("stdout marker\n")
            sys.stderr.write("stderr marker\n")
            error_message = "bad config"
            raise ValueError(error_message)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=_raise_after_output,
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert result.captured_output_on_fail is not None
        assert "stdout marker" in result.captured_output_on_fail
        assert "stderr marker" in result.captured_output_on_fail

    def test_failure_capture_omits_self_logged_rich_traceback(
        self,
        test_image: Path,
    ) -> None:
        """Captured stderr should keep tool output but drop our own Rich traceback block."""
        params = _build_params(test_image)

        def _raise_after_rich_log_output(
            *_args: object, **_kwargs: object
        ) -> _FakeGenerationResult:
            sys.stderr.write("Downloading (incomplete total...): 0.00B [00:00, ?B/s]\n")
            sys.stderr.write("[19:36:43] ERROR    Failed to load model org/broken\n")
            sys.stderr.write("╭──────── Traceback (most recent call last) ────────╮\n")
            sys.stderr.write("│ /repo/src/check_models.py:18883 in _run_model_generation │\n")
            sys.stderr.write("╰──────────────────────────────────────────────────╯\n")
            sys.stderr.write("ValueError: Missing 2 parameters\n")
            error_message = "bad config"
            raise ValueError(error_message)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=_raise_after_rich_log_output,
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        captured_output = result.captured_output_on_fail or ""
        assert "Downloading (incomplete total" in captured_output
        assert "Failed to load model org/broken" not in captured_output
        assert "Traceback (most recent call last)" not in captured_output
        assert "_run_model_generation" not in captured_output

    def test_failure_stdout_quality_is_analyzed(self, test_image: Path) -> None:
        """Captured stdout with model-like output should retain quality flags on failures."""
        params = _build_params(test_image)
        decode_error_message = "decode failed"

        def _raise_decode_failed() -> None:
            raise ValueError(decode_error_message)

        def _raise_after_repetitive_output(
            *_args: object,
            **_kwargs: object,
        ) -> _FakeGenerationResult:
            unreachable_message = "unreachable"
            sys.stdout.write(("loop " * 25).strip() + "\n")
            _raise_decode_failed()
            raise AssertionError(unreachable_message)

        with patch.object(
            check_models,
            "_run_model_generation",
            side_effect=_raise_after_repetitive_output,
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert result.quality_analysis is not None
        assert result.quality_analysis.is_repetitive is True

    def test_build_failure_result_helper_preserves_capture(self) -> None:
        """Centralized failure builder should preserve diagnostics fields."""
        result: check_models.PerformanceResult
        try:
            int("not-an-int")
        except ValueError as err:
            result = check_models._build_failure_result(
                model_name="test/fake-model",
                error=err,
                captured_output="=== STDERR ===\ntemplate failure",
            )
        else:  # pragma: no cover - defensive guard for static analysis
            raise AssertionError

        assert result.success is False
        assert result.error_type == "ValueError"
        assert result.failure_phase is None
        assert result.error_stage is not None
        assert result.error_code is not None
        assert result.error_signature is not None
        assert result.error_traceback is not None
        assert "template failure" in (result.captured_output_on_fail or "")

    def test_build_failure_result_preserves_root_exception_identity(self) -> None:
        """Wrapped upstream errors should keep their original exception identity."""
        upstream_message = "upstream shape mismatch"
        wrapper_message = "Model loading failed: upstream shape mismatch"
        upstream_error = RuntimeError(upstream_message)
        wrapper_error = ValueError(wrapper_message)
        wrapper_error.__cause__ = upstream_error

        def _raise_wrapped_error(error: ValueError) -> None:
            raise error

        result: check_models.PerformanceResult
        try:
            _raise_wrapped_error(wrapper_error)
        except ValueError as err:
            result = check_models._build_failure_result(
                model_name="test/fake-model",
                error=err,
                captured_output=None,
            )
        else:  # pragma: no cover - defensive guard for static analysis
            raise AssertionError

        assert result.error_type == "ValueError"
        assert result.root_error_type == "RuntimeError"
        assert result.root_error_module == "builtins"
        assert result.root_error_message == upstream_message

    def test_build_failure_result_preserves_exception_chain_order(self) -> None:
        """Failure narratives should preserve root-to-wrapper exception chronology."""
        index_error = IndexError("token id 999 outside detokenizer table")
        runtime_error = RuntimeError("METAL command buffer out of memory")
        runtime_error.__cause__ = index_error
        wrapped = ValueError("generation failed")
        wrapped.__cause__ = runtime_error

        try:
            raise wrapped
        except ValueError as error:
            result = check_models._build_failure_result(
                model_name="org/model",
                error=error,
                captured_output=None,
            )

        assert [entry.exception_type for entry in result.exception_chain] == [
            "IndexError",
            "RuntimeError",
            "ValueError",
        ]
        assert [entry.message for entry in result.exception_chain] == [
            "token id 999 outside detokenizer table",
            "METAL command buffer out of memory",
            "generation failed",
        ]

    def test_build_failure_result_reuses_one_root_selection_traversal(self) -> None:
        """Failure building should reuse the canonical root selector over one chain walk."""
        root_error = IndexError("bad token")
        wrapper_error = ValueError("generation failed")
        wrapper_error.__cause__ = root_error

        with (
            patch.object(
                check_models,
                "_exception_chain",
                wraps=check_models._exception_chain,
            ) as chain_walk,
            patch.object(
                check_models,
                "_root_cause_exception",
                wraps=check_models._root_cause_exception,
            ) as root_selector,
        ):
            try:
                raise wrapper_error
            except ValueError as error:
                result = check_models._build_failure_result(
                    model_name="org/model",
                    error=error,
                    captured_output=None,
                )

        root_selector.assert_called_once()
        assert chain_walk.call_count == 1
        assert result.root_error_type == "IndexError"
        assert result.root_error_message == "bad token"

    def test_failure_result_preserves_mixed_runtime_exception_modules(self) -> None:
        """A mixed runtime chain retains exact modules without an owner projection."""
        runtime_error = RuntimeError("kIOGPUCommandBufferCallbackErrorOutOfMemory")
        wrapper_error = ValueError("mlx_vlm/generate.py generation failed")
        wrapper_error.__cause__ = runtime_error

        try:
            raise wrapper_error
        except ValueError as error:
            result = check_models._build_failure_result(
                model_name="org/model",
                error=error,
                captured_output=None,
            )

        assert [entry.module for entry in result.exception_chain] == [
            "builtins",
            "builtins",
        ]

    def test_build_failure_result_preserves_quality_fields(self) -> None:
        """Failure builder should carry precomputed quality diagnostics when provided."""
        repeated_phrase = "loop"
        decode_error_message = "decode failed"

        def _raise_decode_failed() -> None:
            raise ValueError(decode_error_message)

        analysis = check_models.GenerationQualityAnalysis(
            is_repetitive=True,
            repeated_token=repeated_phrase,
        )
        result: check_models.PerformanceResult
        try:
            _raise_decode_failed()
        except ValueError as err:
            result = check_models._build_failure_result(
                model_name="test/fake-model",
                error=err,
                captured_output="=== STDOUT ===\nloop loop loop",
                quality_analysis=analysis,
            )
        else:  # pragma: no cover - defensive guard for static analysis
            raise AssertionError

        assert result.quality_analysis is analysis

    def test_build_failure_result_respects_tagged_phase(self) -> None:
        """Failure phase tags should flow into the final result payload."""
        err = check_models._tag_exception_failure_phase(ValueError("decode issue"), "decode")
        result = check_models._build_failure_result(
            model_name="test/fake-model",
            error=err,
            captured_output=None,
        )
        assert result.failure_phase == "decode"
        assert result.error_code is not None
        assert "_DECODE_" in result.error_code

    def test_ensure_generation_runtime_symbols_raises_for_api_drift(self) -> None:
        """Runtime contract drift should fail before model invocation starts."""
        with (
            patch.object(
                check_models,
                "_detect_runtime_api_drift_issues",
                return_value=(
                    "mlx_vlm.generate.generate is missing required keyword parameter(s): verbose.",
                ),
            ),
            pytest.raises(RuntimeError, match="Generation runtime API drift"),
        ):
            check_models._ensure_generation_runtime_symbols()

    def test_run_model_generation_passes_phase1_generate_kwargs(self, test_image: Path) -> None:
        """Phase-1 upstream-compatible CLI params should reach mlx_vlm.generate."""
        params = replace(
            _build_params(test_image),
            min_p=0.15,
            top_k=12,
            prefill_step_size=256,
            resize_shape=(512, 384),
            eos_tokens=("</think>", "\n"),
            skip_special_tokens=True,
            processor_kwargs={"cropping": False, "max_patches": 3},
        )

        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()
        fake_generation = _FakeGenerationResult()

        with (
            patch.object(check_models, "_ensure_generation_runtime_symbols"),
            patch.object(
                check_models,
                "_load_model",
                return_value=(fake_model, fake_processor, None),
            ),
            patch.object(check_models, "_run_model_preflight_validators"),
            patch.object(check_models, "apply_chat_template", return_value="formatted prompt"),
            patch.object(
                check_models, "_generate_with_repetition_guard", return_value=fake_generation
            ) as mock_generate,
            patch.object(check_models, "mx", _FakeMxRuntime()),
        ):
            result = check_models._run_model_generation(params)

        assert result.output is fake_generation
        generate_kwargs = mock_generate.call_args.kwargs
        assert generate_kwargs["prompt"] == "formatted prompt"
        assert generate_kwargs["image"] == str(test_image)
        assert generate_kwargs["min_p"] == 0.15
        assert generate_kwargs["top_k"] == 12
        assert generate_kwargs["prefill_step_size"] == 256
        assert generate_kwargs["resize_shape"] == (512, 384)
        assert generate_kwargs["eos_tokens"] == ["</think>", "\n"]
        assert generate_kwargs["skip_special_tokens"] is True
        assert generate_kwargs["cropping"] is False
        assert generate_kwargs["max_patches"] == 3
        prompt_diagnostics = result.prompt_diagnostics
        assert prompt_diagnostics is not None

    def test_run_model_generation_accepts_legacy_tokenizer_processor(
        self,
        test_image: Path,
    ) -> None:
        """Tokenizer-like legacy processors should reach upstream generation unchanged."""
        params = _build_params(test_image)
        fake_model = _FakeModel()
        fake_processor = _FakeLegacyProcessor()
        fake_generation = _FakeGenerationResult()

        with (
            patch.object(check_models, "_ensure_generation_runtime_symbols"),
            patch.object(
                check_models,
                "_load_model",
                return_value=(fake_model, fake_processor, None),
            ),
            patch.object(check_models, "_run_model_preflight_validators"),
            patch.object(check_models, "apply_chat_template", return_value="formatted prompt"),
            patch.object(
                check_models, "_generate_with_repetition_guard", return_value=fake_generation
            ) as mock_generate,
            patch.object(check_models, "mx", _FakeMxRuntime()),
        ):
            result = check_models._run_model_generation(params)

        assert result.output is fake_generation
        assert mock_generate.call_args.kwargs["processor"] is fake_processor

    def test_run_model_generation_passes_thinking_kwargs(self, test_image: Path) -> None:
        """Thinking-mode flags should reach both chat templating and generation."""
        params = replace(
            _build_params(test_image),
            eos_tokens=(CLOSE_THINK_MARKER,),
            skip_special_tokens=True,
            enable_thinking=True,
            thinking_budget=96,
            thinking_start_token=OPEN_THINK_MARKER,
            thinking_end_token=CLOSE_THINK_MARKER,
        )

        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()
        fake_generation = _FakeGenerationResult()

        with (
            patch.object(check_models, "_ensure_generation_runtime_symbols"),
            patch.object(
                check_models,
                "_load_model",
                return_value=(fake_model, fake_processor, None),
            ),
            patch.object(check_models, "_run_model_preflight_validators"),
            patch.object(
                check_models,
                "apply_chat_template",
                return_value="formatted prompt",
            ) as mock_template,
            patch.object(
                check_models, "_generate_with_repetition_guard", return_value=fake_generation
            ) as mock_generate,
            patch.object(check_models, "mx", _FakeMxRuntime()),
        ):
            result = check_models._run_model_generation(params)

        assert result.output is fake_generation
        assert mock_template.call_args.kwargs["enable_thinking"] is True
        assert mock_template.call_args.kwargs["thinking_budget"] == 96
        assert mock_template.call_args.kwargs["thinking_start_token"] == "<think>"
        assert mock_template.call_args.kwargs["thinking_end_token"] == "</think>"
        generate_kwargs = mock_generate.call_args.kwargs
        assert generate_kwargs["eos_tokens"] == ["</think>"]
        assert generate_kwargs["skip_special_tokens"] is True
        assert generate_kwargs["enable_thinking"] is True
        assert generate_kwargs["thinking_budget"] == 96
        assert generate_kwargs["thinking_start_token"] == "<think>"
        assert generate_kwargs["thinking_end_token"] == "</think>"

    def test_run_model_generation_passes_server_shared_request_kwargs(
        self,
        test_image: Path,
    ) -> None:
        """Server request controls shared with generate() should reach mlx_vlm.generate."""
        params = replace(
            _build_params(test_image),
            seed=0,
            presence_penalty=0.25,
            presence_context_size=32,
            frequency_penalty=0.5,
            frequency_context_size=64,
            logit_bias={42: -1.5, 123: 2.0},
        )

        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()
        fake_generation = _FakeGenerationResult()

        with (
            patch.object(check_models, "_ensure_generation_runtime_symbols"),
            patch.object(
                check_models,
                "_load_model",
                return_value=(fake_model, fake_processor, None),
            ),
            patch.object(check_models, "_run_model_preflight_validators"),
            patch.object(check_models, "apply_chat_template", return_value="formatted prompt"),
            patch.object(
                check_models, "_generate_with_repetition_guard", return_value=fake_generation
            ) as mock_generate,
            patch.object(check_models, "mx", _FakeMxRuntime()),
        ):
            result = check_models._run_model_generation(params)

        assert result.output is fake_generation
        generate_kwargs = mock_generate.call_args.kwargs
        assert generate_kwargs["seed"] == 0
        assert generate_kwargs["presence_penalty"] == 0.25
        assert generate_kwargs["presence_context_size"] == 32
        assert generate_kwargs["frequency_penalty"] == 0.5
        assert generate_kwargs["frequency_context_size"] == 64
        assert generate_kwargs["logit_bias"] == {42: -1.5, 123: 2.0}
        prompt_diagnostics = result.prompt_diagnostics
        assert prompt_diagnostics is not None
        assert prompt_diagnostics.generate_kwargs["seed"] == 0
        assert prompt_diagnostics.generate_kwargs["presence_penalty"] == 0.25
        assert prompt_diagnostics.generate_kwargs["presence_context_size"] == 32
        assert prompt_diagnostics.generate_kwargs["frequency_penalty"] == 0.5
        assert prompt_diagnostics.generate_kwargs["frequency_context_size"] == 64
        assert prompt_diagnostics.generate_kwargs["logit_bias"] == {"42": -1.5, "123": 2.0}
        assert "verbose" not in prompt_diagnostics.generate_kwargs

    def test_run_model_generation_fails_fast_on_generation_errors(
        self,
        test_image: Path,
    ) -> None:
        """Generation errors surface once with decode-phase tagging (no retry loop)."""
        params = _build_params(test_image)
        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()

        with (
            patch.object(check_models, "_ensure_generation_runtime_symbols"),
            patch.object(
                check_models,
                "_load_model",
                return_value=(fake_model, fake_processor, None),
            ),
            patch.object(check_models, "_run_model_preflight_validators"),
            patch.object(check_models, "apply_chat_template", return_value="formatted prompt"),
            patch.object(
                check_models,
                "_generate_with_repetition_guard",
                side_effect=ValueError("bad config"),
            ) as mock_generate,
            patch.object(check_models, "mx", _FakeMxRuntime()),
            pytest.raises(ValueError, match="Model generation failed for test/fake-model"),
        ):
            check_models._run_model_generation(params)

        assert mock_generate.call_count == 1

    def test_run_model_generation_samples_memory_without_local_peak_probe(
        self,
        test_image: Path,
    ) -> None:
        """Generation should sample active/cache memory without a local peak probe."""
        params = _build_params(test_image)
        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()
        fake_generation = _FakeGenerationResult()
        runtime = _RecordingMxRuntime()

        with (
            patch.object(check_models, "_ensure_generation_runtime_symbols"),
            patch.object(
                check_models,
                "_load_model",
                return_value=(fake_model, fake_processor, None),
            ),
            patch.object(check_models, "_run_model_preflight_validators"),
            patch.object(check_models, "apply_chat_template", return_value="formatted prompt"),
            patch.object(
                check_models, "_generate_with_repetition_guard", return_value=fake_generation
            ),
            patch.object(check_models, "mx", runtime),
        ):
            result = check_models._run_model_generation(params)

        assert result.output is fake_generation
        assert runtime.sync_calls == 1
        assert runtime.active_calls == 2
        assert runtime.cache_calls == 1
        assert runtime.peak_calls == 0
        assert runtime.eval_calls == 0

    def test_run_model_generation_records_post_load_active_memory_baseline(
        self,
        test_image: Path,
    ) -> None:
        """Generation should retain a post-load memory baseline for image-density metrics."""
        params = _build_params(test_image)
        fake_model = _FakeModel()
        fake_processor = _FakeProcessor()
        fake_generation = _FakeGenerationResult()
        runtime = _SequencedMxRuntime(
            active_values=(
                2.0 * check_models.DECIMAL_GB,
                4.0 * check_models.DECIMAL_GB,
            ),
            cache_value=3.0 * check_models.DECIMAL_GB,
        )

        with (
            patch.object(check_models, "_ensure_generation_runtime_symbols"),
            patch.object(
                check_models,
                "_load_model",
                return_value=(fake_model, fake_processor, None),
            ),
            patch.object(check_models, "_run_model_preflight_validators"),
            patch.object(check_models, "apply_chat_template", return_value="formatted prompt"),
            patch.object(
                check_models, "_generate_with_repetition_guard", return_value=fake_generation
            ),
            patch.object(check_models, "mx", runtime),
        ):
            result = check_models._run_model_generation(params)

        assert result.output is fake_generation
        assert result.model_load_active_memory_gb == 2.0
        assert result.active_memory_gb == 4.0
        assert result.cache_memory_gb == 3.0
        assert runtime.active_calls == 2

    @pytest.mark.parametrize(
        ("finish_reason", "generation_tokens", "expected"),
        [
            ("stop", 50, "completed"),
            ("length", 20, "max_tokens"),
            (None, 50, "max_tokens"),
        ],
    )
    def test_process_image_with_model_prefers_upstream_finish_reason(
        self,
        test_image: Path,
        finish_reason: str | None,
        generation_tokens: int,
        expected: str,
    ) -> None:
        """Explicit upstream termination should win over the token-count fallback."""
        params = _build_params(test_image)
        fake_result = _FakeGenerationResult(
            generation_tokens=generation_tokens,
            finish_reason=finish_reason,
        )

        with patch.object(
            check_models, "_run_model_generation", return_value=_fake_run(fake_result)
        ):
            result = check_models.process_image_with_model(params)

        assert result.runtime_diagnostics is not None
        assert result.runtime_diagnostics.stop_reason == expected

    def test_process_image_with_model_skips_cleanup_sync_after_success(
        self,
        test_image: Path,
    ) -> None:
        """Cleanup should skip a second synchronize after a successful synced generation."""
        params = _build_params(test_image)
        cleanup_flags: list[bool] = []

        def _record_cleanup(*, synchronize_first: bool = True) -> None:
            cleanup_flags.append(synchronize_first)

        with (
            patch.object(
                check_models,
                "_run_model_generation",
                return_value=_fake_run(),
            ),
            patch.object(check_models, "_cleanup_runtime_resources", side_effect=_record_cleanup),
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is True
        assert cleanup_flags == [False]

    def test_process_image_with_model_keeps_cleanup_sync_on_failure(
        self,
        test_image: Path,
    ) -> None:
        """Cleanup should still synchronize when generation fails before the success barrier."""
        params = _build_params(test_image)
        cleanup_flags: list[bool] = []

        def _record_cleanup(*, synchronize_first: bool = True) -> None:
            cleanup_flags.append(synchronize_first)

        with (
            patch.object(
                check_models,
                "_run_model_generation",
                side_effect=ValueError("bad config"),
            ),
            patch.object(check_models, "_cleanup_runtime_resources", side_effect=_record_cleanup),
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert cleanup_flags == [True]

    @pytest.mark.parametrize("generation_fails", [False, True])
    def test_process_image_with_model_records_post_cleanup_memory_after_every_attempt(
        self,
        test_image: Path,
        *,
        generation_fails: bool,
    ) -> None:
        """Successful and crashed attempts should expose allocator state after cleanup."""
        params = _build_params(test_image)
        runtime = _SequencedMxRuntime(
            active_values=(0.125 * check_models.DECIMAL_GB,),
            cache_value=0.25 * check_models.DECIMAL_GB,
        )
        run_outcome: check_models._GenerationRun | ValueError = (
            ValueError("bad config") if generation_fails else _fake_run()
        )

        with (
            patch.object(check_models, "mx", runtime),
            patch.object(
                check_models,
                "_run_model_generation",
                side_effect=run_outcome if generation_fails else None,
                return_value=None if generation_fails else run_outcome,
            ),
        ):
            result = check_models.process_image_with_model(params)

        assert result.runtime_diagnostics is not None
        assert result.runtime_diagnostics.post_cleanup_active_memory_gb == 0.125
        assert result.runtime_diagnostics.post_cleanup_cache_memory_gb == 0.25

    def test_process_image_logs_teed_console_output_to_file_only(
        self,
        test_image: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Live mlx-vlm stdout should land in the file log without a second console echo."""
        params = _build_params(test_image)
        live_block = (
            "==========\n"
            "Prompt: <image>Describe this image\n"
            "A top-down view of two cats laying on a pink blanket.\n"
            "==========\n"
            "Prompt: 1029 tokens, 915.573 tokens-per-sec\n"
            "Generation: 159 tokens, 5.341 tokens-per-sec\n"
            "Peak memory: 25.836 GB\n"
        )

        def _run_and_print(*_args: object, **_kwargs: object) -> check_models._GenerationRun:
            sys.stdout.write(live_block)
            return _fake_run(
                _FakeGenerationResult(text="A top-down view of two cats laying on a pink blanket.")
            )

        with (
            patch.object(check_models, "_run_model_generation", side_effect=_run_and_print),
            caplog.at_level(logging.DEBUG, logger=check_models.LOGGER_NAME),
        ):
            result = check_models.process_image_with_model(params)

        assert result.success is True
        capture_records = [
            record
            for record in caplog.records
            if "Captured mlx-vlm console output for" in record.getMessage()
        ]
        assert len(capture_records) == 1
        message = capture_records[0].getMessage()
        assert "two cats laying on a pink blanket" in message
        assert "Peak memory: 25.836 GB" in message
        assert getattr(capture_records[0], "log_destination", None) == "file"

    def test_compose_stream_capture_for_file_log_bounds_size(self) -> None:
        """Pathological tee buffers should truncate rather than inflate the log unboundedly."""
        huge = "x" * (check_models.MAX_FILE_STREAM_CAPTURE_CHARS + 50)
        body = check_models._compose_stream_capture_for_file_log(
            stdout_text=huge,
            stderr_text="",
        )
        assert body is not None
        assert "truncated 50 characters for file-log size bound" in body
        assert len(body) < len(huge) + 80

    def test_observation_log_line_uses_readable_labels(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The per-model observation line names findings in words, not internal codes."""
        result = check_models.PerformanceResult(
            model_name="org/m", success=True, generation=_FakeGenerationResult()
        )
        assessment = types.SimpleNamespace(observations=("prompt_hint_echoed",))
        caplog.set_level(logging.INFO, logger=check_models.LOGGER_NAME)
        with (
            patch.object(
                check_models,
                "_populate_result_quality_analysis",
                side_effect=lambda r, **_: replace(
                    r,
                    quality_analysis=check_models.analyze_generation_text("Hello world", 2),
                ),
            ),
            patch.object(check_models, "_assess_result", return_value=assessment),
            patch.object(check_models, "_reproduction_log_line", return_value="REPRO"),
        ):
            check_models._assess_and_log_model_outcome(
                result,
                args=check_models._build_cli_parser().parse_args(["--max-tokens", "10"]),
                prompt="p",
            )
        line = next(
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("Mechanical observations for org/m")
        )
        assert "Output repeats the prompt's own hint text" in line
        assert "prompt_hint_echoed" not in line

    @pytest.mark.parametrize("generation_fails", [False, True])
    def test_model_total_time_ends_after_cleanup_and_before_the_probes(
        self,
        test_image: Path,
        *,
        generation_fails: bool,
    ) -> None:
        """A model's total covers every timed phase, cleanup included, and no probe.

        Regression: the total was taken before cleanup, so a retained record
        showed load, preparation, generation and cleanup summing to more than
        its own total.
        """
        params = _build_params(test_image)
        probe_seconds = 0.25

        def _slow_cleanup(*, synchronize_first: bool = True) -> None:
            del synchronize_first
            time.sleep(0.05)

        def _slow_probe() -> tuple[float | None, float | None]:
            time.sleep(probe_seconds)
            return None, None

        with (
            patch.object(
                check_models,
                "_run_model_generation",
                side_effect=ValueError("bad config") if generation_fails else None,
                return_value=None if generation_fails else _fake_run(),
            ),
            patch.object(check_models, "_cleanup_runtime_resources", side_effect=_slow_cleanup),
            patch.object(check_models, "_sample_post_cleanup_memory_gb", side_effect=_slow_probe),
        ):
            result = check_models.process_image_with_model(params)

        diagnostics = result.runtime_diagnostics
        assert diagnostics is not None
        assert result.total_time is not None
        assert diagnostics.cleanup_time_s is not None
        assert diagnostics.cleanup_time_s >= 0.05
        phase_sum = sum(
            value
            for value in (
                diagnostics.input_validation_time_s,
                diagnostics.model_load_time_s,
                diagnostics.prompt_prep_time_s,
                diagnostics.decode_time_s,
                diagnostics.cleanup_time_s,
            )
            if value is not None
        )
        assert phase_sum <= result.total_time < phase_sum + probe_seconds

    def test_finalize_process_result_preserves_every_non_cleanup_field(
        self, test_image: Path
    ) -> None:
        """Finalization adds cleanup facts and leaves every other diagnostic untouched.

        The field list is enumerated from the dataclass, so a diagnostic added
        later is covered without editing this test.
        """
        cleanup_fields = {
            "cleanup_time_s",
            "post_cleanup_active_memory_gb",
            "post_cleanup_cache_memory_gb",
        }
        distinct: dict[str, Any] = {
            spec.name: ("exception" if spec.name == "stop_reason" else 1.0 + index / 10)
            for index, spec in enumerate(dataclasses.fields(check_models.RuntimeDiagnostics))
        }
        before = check_models.RuntimeDiagnostics(**distinct)
        phase_timer = check_models.PhaseTimer()
        with phase_timer.track("cleanup"):
            pass
        finalized = check_models._finalize_process_result(
            result_payload=check_models.PerformanceResult(
                model_name="test/fake-model",
                success=True,
                generation=_FakeGenerationResult(),
                runtime_diagnostics=before,
            ),
            params=_build_params(test_image),
            phase_timer=phase_timer,
            stop_reason="completed",
            current_phase="cleanup",
            total_start_time=0.0,
            measured_end_time=1.0,
            post_cleanup_active_memory_gb=7.5,
            post_cleanup_cache_memory_gb=8.5,
        )
        after = finalized.runtime_diagnostics
        assert after is not None
        for spec in dataclasses.fields(before):
            if spec.name not in cleanup_fields:
                assert getattr(after, spec.name) == getattr(before, spec.name), spec.name
        # The record's own stop reason wins over the caller's fallback.
        assert after.stop_reason == "exception"
        assert after.cleanup_time_s == phase_timer.duration("cleanup")
        assert (after.post_cleanup_active_memory_gb, after.post_cleanup_cache_memory_gb) == (
            7.5,
            8.5,
        )

    def test_finalize_process_result_preserves_first_token_latency(self, test_image: Path) -> None:
        """Final cleanup should not discard previously derived first-token latency."""
        phase_timer = check_models.PhaseTimer()
        result_payload = check_models.PerformanceResult(
            model_name="test/fake-model",
            success=True,
            generation=_FakeGenerationResult(),
            runtime_diagnostics=check_models.RuntimeDiagnostics(
                input_validation_time_s=0.01,
                model_load_time_s=0.02,
                prompt_prep_time_s=0.03,
                decode_time_s=0.04,
                cleanup_time_s=0.05,
                first_token_latency_s=0.25,
                stop_reason="completed",
            ),
        )

        finalized = check_models._finalize_process_result(
            result_payload=result_payload,
            params=_build_params(test_image),
            phase_timer=phase_timer,
            stop_reason="completed",
            current_phase="cleanup",
            total_start_time=0.0,
            measured_end_time=1.0,
        )

        assert finalized.runtime_diagnostics is not None
        assert finalized.runtime_diagnostics.first_token_latency_s == 0.25


def test_sent_generate_keywords_mirror_the_kwargs_builders(test_image: Path) -> None:
    """The drift-detector contract must equal what the builders actually send."""
    params = replace(
        _build_params(test_image),
        min_p=0.05,
        top_k=40,
        prefill_step_size=2048,
        resize_shape=(448, 448),
        eos_tokens=("<eos>",),
        skip_special_tokens=True,
        enable_thinking=True,
        thinking_budget=128,
        thinking_start_token="<think>",  # noqa: S106 - thinking delimiter, not a credential
        thinking_end_token="</think>",  # noqa: S106 - thinking delimiter, not a credential
        kv_key_bits=8.0,
        kv_value_bits=3.0,
        kv_key_scheme="uniform",
        kv_value_scheme="turboquant",
    )

    sent = check_models._build_generate_kwargs(params)

    assert set(sent) == set(check_models._SENT_GENERATE_KEYWORDS)


def test_disabled_top_k_is_sent_explicitly(test_image: Path) -> None:
    """top_k 0 must reach mlx-vlm, which otherwise fills it from generation_config.json."""
    params = replace(_build_params(test_image), top_k=0)

    sent = check_models._build_generate_kwargs(params)

    assert sent["top_k"] == 0


class TestPerModelIsolationBoundary:
    """process_image_with_model must isolate any per-model exception."""

    def test_unexpected_exception_recorded_as_model_failure(self, test_image: Path) -> None:
        """A TypeError raised inside generation becomes a failure result, not an abort."""
        params = _build_params(test_image)

        def _raise_type_error(*_args: object, **_kwargs: object) -> None:
            msg = "mlx-vlm load returned no generation-compatible processor or tokenizer"
            raise TypeError(msg)

        with patch.object(check_models, "_run_model_generation", side_effect=_raise_type_error):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert result.error_type == "TypeError"
        assert "generation-compatible processor" in (result.error_message or "")
        assert result.error_traceback is not None
        assert result.failure_phase is not None

    def test_arbitrary_exception_class_is_isolated(self, test_image: Path) -> None:
        """Even a custom exception type from a processor is recorded, not propagated."""
        params = _build_params(test_image)

        class ProcessorQuirkError(Exception):
            pass

        def _raise_custom(*_args: object, **_kwargs: object) -> None:
            msg = "unexpected processor state"
            raise ProcessorQuirkError(msg)

        with patch.object(check_models, "_run_model_generation", side_effect=_raise_custom):
            result = check_models.process_image_with_model(params)

        assert result.success is False
        assert result.error_type == "ProcessorQuirkError"

    def test_keyboard_interrupt_propagates(self, test_image: Path) -> None:
        """Operator interrupts must escape the boundary and stop the sweep."""
        params = _build_params(test_image)

        with (
            patch.object(check_models, "_run_model_generation", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            check_models.process_image_with_model(params)

    def test_system_exit_propagates(self, test_image: Path) -> None:
        """SystemExit must escape the boundary and stop the sweep."""
        params = _build_params(test_image)

        with (
            patch.object(check_models, "_run_model_generation", side_effect=SystemExit(3)),
            pytest.raises(SystemExit),
        ):
            check_models.process_image_with_model(params)


# ── Isolated execution (one child interpreter per model) ─────────────────────


class TestIsolatedExecution:
    """The parent must survive a native child crash and round-trip full results."""

    @staticmethod
    def _args(test_image: Path) -> argparse.Namespace:
        parser = check_models._build_cli_parser()
        return parser.parse_args(["--image", str(test_image), "--isolate", "--max-tokens", "5"])

    def test_worker_spec_carries_resolved_params_not_the_cli_namespace(
        self, test_image: Path
    ) -> None:
        """The child gets what the parent resolved, with awkward types intact."""
        args = self._args(test_image)
        params = dataclasses.replace(
            check_models._process_image_params_from_args(
                args, model_identifier="org/m", image_path=test_image, prompt="p"
            ),
            logit_bias={7: -1.5, 12: 2.0},
            resize_shape=(448, 448),
            eos_tokens=("</s>", "<end>"),
            explicit_sampling=frozenset({"top_p", "temperature"}),
            processor_kwargs={"crop": {"size": 2}},
        )
        spec = json.loads(json.dumps(check_models._isolated_worker_spec(args, params)))
        assert "args" not in spec
        restored = check_models._isolated_params_from_spec(spec)
        assert restored == params
        assert isinstance(restored.image_path, Path)
        assert restored.logit_bias is not None
        assert set(restored.logit_bias) == {7, 12}
        assert isinstance(restored.explicit_sampling, frozenset)
        assert restored.resize_shape == (448, 448)
        # A URL input stays a string rather than becoming a Path.
        url_params = dataclasses.replace(params, image_path="https://example.com/cat.jpg")
        url_spec = json.loads(json.dumps(check_models._isolated_worker_spec(args, url_params)))
        assert check_models._isolated_params_from_spec(url_spec).image_path == (
            "https://example.com/cat.jpg"
        )

    def test_performance_result_json_round_trip(self) -> None:
        """Nested dataclasses and a duck-typed generation survive the round trip."""
        diagnostics = check_models.PromptDiagnostics(
            model_type="fake",
            rendered_prompt="p",
            rendered_prompt_token_count=7,
            special_token_ids=(1, 2),
            snapshot_notes=("note",),
            generate_kwargs={"max_tokens": 5},
            declared_reasoning_efforts=("none", "high"),
            reasoning_effort=check_models.ReasoningEffortResolution(
                requested="low",
                fallback="higher",
                status="mapped",
                applied="high",
                template_variables=("reasoning_effort",),
            ),
        )
        result = check_models.PerformanceResult(
            model_name="org/m",
            success=True,
            generation=_FakeGenerationResult(text="hello", prompt_tokens=50, generation_tps=42.0),
            generation_time=1.5,
            assessment_profile="metadata",
            quality_analysis=check_models.analyze_generation_text(
                "hello", 10, assessment_profile="metadata"
            ),
            prompt_diagnostics=diagnostics,
            exception_chain=(
                check_models.FailureException(
                    exception_type="ValueError", module="builtins", message="x"
                ),
            ),
            runtime_diagnostics=check_models.RuntimeDiagnostics(
                stop_reason="completed",
                text_delivery=check_models.TextDelivery(
                    chunks=40, empty_text_chunks=3, longest_empty_text_run=2, final_chunk_chars=5
                ),
            ),
            completed_at="2026-08-23 12:00:00 BST",
        )
        payload = json.loads(json.dumps(check_models._performance_result_to_json(result)))
        restored = check_models._performance_result_from_json(payload)

        assert restored.model_name == "org/m"
        assert restored.success is True
        assert restored.generation is not None
        assert restored.generation.text == "hello"
        assert getattr(restored.generation, "prompt_tokens", None) == 50
        assert getattr(restored.generation, "generation_tps", None) == 42.0
        assert getattr(restored.generation, "missing_field", None) is None
        assert check_models._generation_int_metric(restored.generation, "prompt_tokens") == 50
        assert restored.prompt_diagnostics == diagnostics
        assert restored.exception_chain == result.exception_chain
        assert restored.runtime_diagnostics == result.runtime_diagnostics
        assert restored.generation_time == 1.5
        assert restored.assessment_profile == "metadata"
        assert check_models._assess_result(restored).observations == ("missing_requested_sections",)

    def test_signal_names(self) -> None:
        """Negative and 128+N return codes map to signal names."""
        assert check_models._signal_name_for_returncode(-6) == "SIGABRT"
        assert check_models._signal_name_for_returncode(134) == "SIGABRT"
        assert check_models._signal_name_for_returncode(-11) == "SIGSEGV"
        assert check_models._signal_name_for_returncode(1) is None
        assert check_models._signal_name_for_returncode(0) is None

    def test_oversized_stderr_keeps_unicode_suffix(self, tmp_path: Path) -> None:
        """A noisy child retains its last full characters without following symlinks."""
        path = tmp_path / "stderr.txt"
        with os.fdopen(
            check_models._open_regular_file(path, os.O_WRONLY | os.O_CREAT), "wb"
        ) as log:
            log.seek(17 * 1024 * 1024)
            log.write(("🌲" * 6 + "💥\n").encode())
        assert check_models._read_text_tail(path, 4) == "🌲🌲💥\n"
        link = tmp_path / "link"
        link.symlink_to(path)
        assert check_models._read_text_tail(link, 4) == ""

    def test_worker_publishes_phase_without_overwriting_previous_readers(
        self, test_image: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each phase publication leaves the previous complete record intact."""
        args = self._args(test_image)
        params = check_models._process_image_params_from_args(
            args, model_identifier="org/m", image_path=test_image, prompt="p"
        )
        spec = tmp_path / "spec.json"
        phase_path = tmp_path / "phase.txt"
        check_models._write_text_file(
            spec, json.dumps(check_models._isolated_worker_spec(args, params))
        )
        monkeypatch.setattr(check_models, "_ISOLATION_PHASE_SINK", None)

        def _run_model(params: check_models.ProcessImageParams) -> check_models.PerformanceResult:
            sink = check_models._ISOLATION_PHASE_SINK
            assert sink is not None
            sink("model_load")
            with os.fdopen(
                check_models._open_regular_file(phase_path, os.O_RDONLY), "rb"
            ) as reader:
                sink("decode")
                assert reader.read(100) == b"model_load"
            assert check_models._read_text_file(phase_path) == "decode"
            return check_models.PerformanceResult(
                model_name=params.model_identifier, success=True, generation=None
            )

        monkeypatch.setattr(check_models, "process_image_with_model", _run_model)
        assert check_models._run_isolated_worker(spec) == 0

    @pytest.mark.subprocess
    def test_timeout_closes_descendants_as_well_as_worker(self) -> None:
        """A timed-out worker cannot leave same-group helpers running into the next model."""
        # A descendant reports readiness over stderr, then waits for the test to exit.
        # Closing our observer unblocks it even if cleanup regresses.
        script = (
            "import os, signal, socket\n"
            "if os.fork() == 0:\n"
            "    s = socket.socket(fileno=2)\n"
            "    s.sendall(b'R'); s.recv(1)\n"
            "else:\n"
            "    signal.pause()\n"
        )
        observer, endpoint = socket.socketpair()
        with observer, endpoint:
            with pytest.raises(subprocess.TimeoutExpired):
                check_models._wait_for_isolated_worker(
                    [sys.executable, "-c", script], stderr=endpoint.fileno(), timeout=2.0
                )
            endpoint.close()
            observer.settimeout(1)
            assert observer.recv(1) == b"R"  # The descendant actually started.
            assert observer.recv(1) == b""  # No descendant still holds the worker socket.

    def test_crashed_child_becomes_phase_tagged_failure(self, test_image: Path) -> None:
        """A child dying natively is recorded with the phase it reached, not fatal."""
        args = self._args(test_image)

        def _fake_run(command: list[str], **_: object) -> int:
            worker_dir = Path(command[-1]).parent
            check_models._write_text_file(worker_dir / "phase.txt", "decode")
            return -11

        with patch.object(check_models, "_wait_for_isolated_worker", side_effect=_fake_run):
            result = check_models._run_model_isolated(
                args,
                check_models._process_image_params_from_args(
                    args, model_identifier="org/crasher", image_path=test_image, prompt="p"
                ),
            )

        assert result.success is False
        assert result.failure_phase == "decode"
        assert result.error_type == "IsolatedWorkerCrashError"
        assert result.error_message is not None
        assert "SIGSEGV" in result.error_message
        assert result.upstream_boundary != "not_started"

    def test_successful_child_result_is_returned(self, test_image: Path) -> None:
        """A child that writes a result has it returned verbatim."""
        args = self._args(test_image)
        child_result = check_models.PerformanceResult(
            model_name="org/ok",
            success=True,
            generation=_FakeGenerationResult(text="child says hi"),
            generation_time=0.2,
        )

        def _fake_run(command: list[str], **_: object) -> int:
            worker_dir = Path(command[-1]).parent
            check_models._write_text_file(
                worker_dir / "result.json",
                json.dumps(check_models._performance_result_to_json(child_result)),
            )
            return 0

        with patch.object(check_models, "_wait_for_isolated_worker", side_effect=_fake_run):
            result = check_models._run_model_isolated(
                args,
                check_models._process_image_params_from_args(
                    args, model_identifier="org/ok", image_path=test_image, prompt="p"
                ),
            )
        assert result.success is True
        assert result.generation is not None
        assert result.generation.text == "child says hi"
        assert result.generation_time == 0.2

    def test_timed_out_child_is_terminated_and_classified(self, test_image: Path) -> None:
        """A child that exceeds the model timeout plus grace is a phase-tagged timeout."""
        args = self._args(test_image)

        def _fake_run(command: list[str], **kwargs: object) -> int:
            worker_dir = Path(command[-1]).parent
            check_models._write_text_file(worker_dir / "phase.txt", "model_load")
            deadline = kwargs.get("timeout")
            assert isinstance(deadline, float)
            raise subprocess.TimeoutExpired(command, deadline)

        with patch.object(check_models, "_wait_for_isolated_worker", side_effect=_fake_run):
            result = check_models._run_model_isolated(
                args,
                check_models._process_image_params_from_args(
                    args, model_identifier="org/hang", image_path=test_image, prompt="p"
                ),
            )
        assert result.success is False
        assert result.failure_phase == "model_load"
        assert result.error_type == "IsolatedWorkerTimeoutError"
        assert result.error_message is not None
        assert "exceeded" in result.error_message

    def test_reruns_use_the_selected_execution_boundary(self, test_image: Path) -> None:
        """--rerun-triage must not bypass --isolate."""
        args = self._args(test_image)
        args.rerun_triage = True
        first = check_models.PerformanceResult(model_name="org/m", success=False, generation=None)
        seen: list[dict[str, object]] = []

        def _fake_isolated(
            _args: object, params: check_models.ProcessImageParams
        ) -> check_models.PerformanceResult:
            seen.append({"prompt": params.prompt, "max_tokens": params.max_tokens})
            return check_models.PerformanceResult(
                model_name="org/m", success=True, generation=_FakeGenerationResult(text="rerun ok")
            )

        with (
            patch.object(check_models, "_run_model_isolated", side_effect=_fake_isolated),
            patch.object(
                check_models,
                "process_image_with_model",
                side_effect=AssertionError("bypassed isolation"),
            ),
        ):
            updated = check_models._run_differential_reruns([first], args, test_image)
        assert seen
        assert seen[0]["prompt"] == check_models.TRIAGE_PROMPT
        assert seen[0]["max_tokens"] == check_models.RERUN_TRIAGE_MAX_TOKENS
        assert updated[0].rerun_evidence is not None
        assert updated[0].rerun_evidence.rerun_success is True

    def test_harness_measurements_survive_isolation_beside_the_generation(self) -> None:
        """Harness memory samples cross isolation on the result, not the upstream object."""

        @dataclass
        class _UpstreamLike:
            text: str = "hi"
            prompt_tokens: int = 3

        result = check_models.PerformanceResult(
            model_name="org/m",
            success=True,
            generation=_UpstreamLike(),
            active_memory=0.5,
            cache_memory=0.25,
            runtime_diagnostics=check_models.RuntimeDiagnostics(model_load_active_memory_gb=2.0),
        )
        payload = json.loads(json.dumps(check_models._performance_result_to_json(result)))
        assert payload["generation"] == {"text": "hi", "prompt_tokens": 3}
        restored = check_models._performance_result_from_json(payload)
        assert restored.active_memory == 0.5
        assert restored.cache_memory == 0.25
        assert restored.runtime_diagnostics == result.runtime_diagnostics
        assert getattr(restored.generation, "prompt_tokens", None) == 3

    def test_duck_typed_generation_serialises_its_consumed_fields(self) -> None:
        """A non-dataclass generation (an empty stream) carries the fields reports read."""
        generation = types.SimpleNamespace(text="", finish_reason=None, peak_memory=1.5)
        result = check_models.PerformanceResult(
            model_name="org/m", success=True, generation=cast("Any", generation)
        )
        payload = check_models._performance_result_to_json(result)
        assert payload["generation"] == {"text": "", "peak_memory": 1.5, "finish_reason": None}

    def test_isolated_download_timeout_is_environmental(self, test_image: Path) -> None:
        """A worker deadline that expired mid-download stays indeterminate, not actionable."""
        args = self._args(test_image)

        def _fake_run(command: list[str], **kwargs: object) -> int:
            worker_dir = Path(command[-1]).parent
            check_models._write_text_file(worker_dir / "phase.txt", "model_load")
            check_models._write_text_file(
                worker_dir / "stderr.txt",
                "model-00001-of-00005.safetensors:  37%|███  | 7.4G/20.1G [04:02<07:12, 29.3MB/s]",
            )
            deadline = kwargs.get("timeout")
            assert isinstance(deadline, float)
            raise subprocess.TimeoutExpired(command, deadline)

        with patch.object(check_models, "_wait_for_isolated_worker", side_effect=_fake_run):
            result = check_models._run_model_isolated(
                args,
                check_models._process_image_params_from_args(
                    args, model_identifier="org/coldstart", image_path=test_image, prompt="p"
                ),
            )
        assert result.error_type == "IsolatedWorkerTimeoutError"
        assert check_models._is_download_timeout_failure(result) is True
        assessment = check_models._assess_result(result)
        assert assessment.execution == "indeterminate"
        assert assessment.maintainer_status != "actionable_failure"


class TestImportProbe:
    """The subprocess import probe shields the parent from crashes, not from slowness."""

    def test_rejects_unknown_target_before_spawning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Only the two supported runtime modules have import probes."""
        monkeypatch.delenv(check_models.IMPORT_PROBE_SKIP_ENV, raising=False)
        with patch.object(check_models.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
            with pytest.raises(ValueError, match="Unsupported import probe"):
                check_models._probe_import_runtime(import_target="other", error_prefix="X")
            run.assert_not_called()

    def test_timed_out_probe_is_inconclusive(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A probe that expires under load falls through to the in-process import."""
        monkeypatch.delenv(check_models.IMPORT_PROBE_SKIP_ENV, raising=False)

        def _timeout(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            del kwargs
            raise subprocess.TimeoutExpired(command, 8.0)

        with (
            patch.object(check_models.subprocess, "run", side_effect=_timeout),
            caplog.at_level(logging.WARNING, logger=check_models.LOGGER_NAME),
        ):
            outcome = check_models._probe_import_runtime(
                import_target="mlx_vlm", error_prefix="Core dependency initialization failed:"
            )
        assert outcome is None
        assert any("inconclusive" in record.message for record in caplog.records)

    def test_failed_probe_still_reports_the_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A non-zero exit remains a real, actionable dependency failure."""
        monkeypatch.delenv(check_models.IMPORT_PROBE_SKIP_ENV, raising=False)
        completed = subprocess.CompletedProcess(
            args=["python", "-c", "import mlx_vlm"],
            returncode=1,
            stdout="",
            stderr="ImportError: boom",
        )
        with patch.object(check_models.subprocess, "run", return_value=completed):
            message = check_models._probe_import_runtime(
                import_target="mlx_vlm", error_prefix="Core dependency initialization failed:"
            )
        assert message is not None
        assert "boom" in message

    def test_skip_override_never_spawns_a_probe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The test suite (and embedders) opt out of the probe with one variable."""
        monkeypatch.setenv(check_models.IMPORT_PROBE_SKIP_ENV, "1")
        with patch.object(check_models.subprocess, "run", side_effect=AssertionError("spawned")):
            assert (
                check_models._probe_import_runtime(import_target="mlx_vlm", error_prefix="X")
                is None
            )


_SRC_ROOT = Path(check_models.__file__).resolve().parent
_CLI = str(_SRC_ROOT / "check_models.py")

# Each fake dependency appends one line when it is imported: its name, and
# whether the importing process is a bare probe child (``python -c ...``
# with no further argument) or anything else.
_RECORD_IMPORT = (
    "import os, sys\n"
    "with open(os.environ['FAKE_RUNTIME_IMPORT_LOG'], 'a', encoding='utf-8') as log:\n"
    "    where = 'probe' if sys.argv == ['-c'] else 'in-process'\n"
    "    log.write(f'{__name__} {where}\\n')\n"
)
# Dies as a native crash does: no Python exception, nothing to catch.
# SIGKILL rather than abort(), so that no crash report is written.
_DIE_ON_IMPORT = "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n"
# psutil is an optional extra, so neither state can be taken from the
# environment the tests run in.
_FAKE_PSUTIL = (
    "from types import SimpleNamespace\n"
    "def cpu_count(logical=True):\n    return 8 if logical else 4\n"
    "def virtual_memory():\n"
    "    return SimpleNamespace(total=17_179_869_184, available=8_589_934_592)\n"
    "def swap_memory():\n    return SimpleNamespace(total=0, used=0)\n"
)
_UNIMPORTABLE_PSUTIL = "raise ImportError('psutil is absent in this test')\n"
# What Python raises for a package that is not installed.
_ABSENT_MODULE = "raise ModuleNotFoundError(\"No module named '{name}'\", name='{name}')\n"
_FAKE_WORKING_SET_BYTES = 12_884_901_888
_FAKE_RUNTIME_MODULES = {
    "mlx/__init__.py": "",
    "mlx/core.py": (
        _RECORD_IMPORT
        + "__version__ = '0.0.fake'\n"
        + "def device_info():\n"
        + "    return {'memory_size': 17_179_869_184, "
        + f"'max_recommended_working_set_size': {_FAKE_WORKING_SET_BYTES}}}\n"
    ),
    "mlx_vlm/__init__.py": _RECORD_IMPORT,
    "mlx_vlm/generate.py": "def stream_generate(*args, **kwargs):\n    return iter(())\n",
    "mlx_vlm/prompt_utils.py": "def apply_chat_template(*args, **kwargs):\n    return ''\n",
    "mlx_vlm/utils.py": (
        "GENERATION_CONFIG_DEFAULT_KEYS = ('temperature',)\n"
        "def load(*args, **kwargs):\n    raise RuntimeError('fake runtime loads nothing')\n"
        "def load_image(*args, **kwargs):\n    raise RuntimeError('fake runtime loads nothing')\n"
    ),
    "mlx_vlm/version.py": "__version__ = '0.0.fake'\n",
}
_PROBED_THEN_IMPORTED = [
    "mlx.core probe",
    "mlx.core in-process",
    "mlx_vlm probe",
    "mlx_vlm in-process",
]
_IMPORTED_UNPROBED = ["mlx.core in-process", "mlx_vlm in-process"]


@dataclass(frozen=True)
class _FakeRuntimeRun:
    """What one command did when run against a fake MLX runtime."""

    returncode: int
    output: str
    imports: list[str]


def _run_against_fake_runtime(
    tmp_path: Path,
    command: Sequence[str],
    *,
    dies_on_import: bool = False,
    skip_probe: bool = False,
    replaced_modules: Mapping[str, str] | None = None,
) -> _FakeRuntimeRun:
    """Run a command in a new interpreter that finds fake ``mlx`` and ``mlx_vlm`` first."""
    runtime = tmp_path / "fake-runtime"
    for relative_path, source in (_FAKE_RUNTIME_MODULES | dict(replaced_modules or {})).items():
        module_path = runtime / relative_path
        module_path.parent.mkdir(parents=True, exist_ok=True)
        dies = dies_on_import and relative_path in {"mlx/core.py", "mlx_vlm/__init__.py"}
        check_models._write_text_file(module_path, _DIE_ON_IMPORT if dies else source)
    import_log = tmp_path / "runtime-imports.log"
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in {check_models.IMPORT_PROBE_SKIP_ENV, "PYTHONPATH"}
    }
    env |= {"PYTHONPATH": str(runtime), "FAKE_RUNTIME_IMPORT_LOG": str(import_log)}
    if skip_probe:
        env[check_models.IMPORT_PROBE_SKIP_ENV] = "1"
    completed = subprocess.run(  # noqa: S603 - this interpreter, repo-owned entry points
        [sys.executable, *command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        cwd=_SRC_ROOT,
        env=env,
        timeout=120,
    )
    imports = check_models._read_text_file(import_log).splitlines() if import_log.exists() else []
    return _FakeRuntimeRun(
        returncode=completed.returncode,
        output=" ".join((completed.stdout + completed.stderr).split()),
        imports=imports,
    )


class TestMlxRuntimeBoundary:
    """When MLX is loaded, behind what protection, and who never loads it.

    Each test runs a real entry point in a new interpreter against fake
    ``mlx`` and ``mlx_vlm`` packages that either record their import or kill
    the process as a native crash would.
    """

    def test_a_run_loads_each_dependency_in_a_child_before_itself(self, tmp_path: Path) -> None:
        """A model run probes mlx, imports it, then does the same for mlx-vlm."""
        run = _run_against_fake_runtime(
            tmp_path,
            [_CLI, "--image", str(tmp_path / "absent.jpg"), "--output-dir", str(tmp_path / "out")],
        )
        assert run.returncode == 1, run.output
        assert run.imports == _PROBED_THEN_IMPORTED

    @pytest.mark.parametrize(
        ("arguments", "skip_probe"),
        [
            # No model is invoked, so a crash loses nothing and reports itself.
            (["--dry-run", "--image", "absent.jpg"], False),
            (["-n", "--image", "absent.jpg"], False),
            # The worker is the crash boundary of its parent.
            ([check_models.ISOLATED_WORKER_FLAG, "absent/spec.json"], False),
            # The documented opt-out.
            (["--image", "absent.jpg"], True),
        ],
    )
    def test_no_probe_where_a_crash_loses_nothing(
        self, tmp_path: Path, arguments: list[str], *, skip_probe: bool
    ) -> None:
        """Dry runs, isolated workers and the opt-out import once, unprobed."""
        output_arguments = (
            []
            if arguments[0] == check_models.ISOLATED_WORKER_FLAG
            else ["--output-dir", str(tmp_path / "out")]
        )
        run = _run_against_fake_runtime(
            tmp_path, [_CLI, *arguments, *output_arguments], skip_probe=skip_probe
        )
        assert run.returncode != 0, run.output
        assert run.imports == _IMPORTED_UNPROBED

    def test_a_runtime_that_crashes_on_import_is_reported_not_fatal(self, tmp_path: Path) -> None:
        """The probe turns a native crash into the missing-dependency exit and its report."""
        output_dir = tmp_path / "out"
        image_path = tmp_path / "image.jpg"
        check_models.Image.new("RGB", (32, 32), color=(10, 120, 200)).save(image_path, "JPEG")
        run = _run_against_fake_runtime(
            tmp_path,
            [
                _CLI,
                "--image",
                str(image_path),
                "--models",
                "org/model",
                "--output-dir",
                str(output_dir),
            ],
            dies_on_import=True,
        )
        assert run.returncode == 1, run.output
        died = f"Import probe exited with code {-signal.SIGKILL}"
        assert f"[mlx] {check_models.ERROR_MLX_RUNTIME_INIT} {died}" in run.output
        assert f"[mlx-vlm] {check_models.ERROR_MLX_VLM_RUNTIME_INIT} {died}" in run.output
        assert "no models were run" in run.output
        diagnostics = check_models.ReportOutputPaths.from_root(output_dir).diagnostics
        assert (
            "Required runtime dependencies unavailable: mlx, mlx-vlm"
            in check_models._read_text_file(diagnostics)
        )

    @pytest.mark.parametrize(
        ("replaced_modules", "skip_probe", "reported", "not_reported"),
        [
            pytest.param(
                {"mlx_vlm/utils.py": "def load(*args, **kwargs):\n    return None\n"},
                False,
                f"[mlx-vlm] {check_models.ERROR_MLX_VLM_IMPORT_FAILED} "
                "ImportError: cannot import name 'load_image' from 'mlx_vlm.utils'",
                check_models.ERROR_MLX_VLM_MISSING,
                id="mlx-vlm-moved-a-name-this-script-imports",
            ),
            pytest.param(
                {"mlx_vlm/generate.py": "import a_module_nobody_installed\n"},
                False,
                f"[mlx-vlm] {check_models.ERROR_MLX_VLM_IMPORT_FAILED} "
                "ModuleNotFoundError: No module named 'a_module_nobody_installed'",
                check_models.ERROR_MLX_VLM_MISSING,
                id="a-module-mlx-vlm-needs-is-absent",
            ),
            pytest.param(
                {"mlx_vlm/__init__.py": _ABSENT_MODULE.format(name="mlx_vlm")},
                True,
                f"[mlx-vlm] {check_models.ERROR_MLX_VLM_MISSING}",
                check_models.ERROR_MLX_VLM_IMPORT_FAILED,
                id="mlx-vlm-is-absent",
            ),
            pytest.param(
                {"mlx/core.py": "raise ImportError('libmlx could not be loaded')\n"},
                True,
                f"[mlx] {check_models.ERROR_MLX_IMPORT_FAILED} "
                "ImportError: libmlx could not be loaded",
                check_models.ERROR_MLX_MISSING,
                id="mlx-is-found-and-fails-to-import",
            ),
            pytest.param(
                {"mlx/core.py": _ABSENT_MODULE.format(name="mlx.core")},
                True,
                f"[mlx] {check_models.ERROR_MLX_MISSING}",
                check_models.ERROR_MLX_IMPORT_FAILED,
                id="mlx-is-absent",
            ),
        ],
    )
    def test_a_failed_import_is_called_absent_only_when_the_package_is(
        self,
        tmp_path: Path,
        replaced_modules: dict[str, str],
        reported: str,
        not_reported: str,
        *,
        skip_probe: bool,
    ) -> None:
        """An installed dependency that fails to import is reported with its own error.

        "Not found, please install it" is the wrong repair when mlx-vlm has
        moved a name or one of its own dependencies is absent, and the import
        probe passes in the first two cases, so a run reaches this path.
        """
        image_path = tmp_path / "image.jpg"
        check_models.Image.new("RGB", (32, 32), color=(10, 120, 200)).save(image_path, "JPEG")
        run = _run_against_fake_runtime(
            tmp_path,
            [
                _CLI,
                "--image",
                str(image_path),
                "--models",
                "org/model",
                "--output-dir",
                str(tmp_path / "out"),
            ],
            skip_probe=skip_probe,
            replaced_modules=replaced_modules,
        )
        assert run.returncode == 1, run.output
        assert reported in run.output
        assert not_reported not in run.output
        assert "no models were run" in run.output

    @pytest.mark.parametrize("psutil_importable", [True, False])
    def test_a_run_without_psutil_says_which_facts_it_did_not_read(
        self, tmp_path: Path, *, psutil_importable: bool
    ) -> None:
        """Missing CPU, available-memory and swap facts are stated, not just absent.

        The run completes either way. Without psutil the same sentence is on
        the console, in the record's header and in the run summary.
        """
        output_dir = tmp_path / "out"
        image_path = tmp_path / "image.jpg"
        check_models.Image.new("RGB", (32, 32), color=(10, 120, 200)).save(image_path, "JPEG")
        run = _run_against_fake_runtime(
            tmp_path,
            [
                _CLI,
                "--image",
                str(image_path),
                "--models",
                "org/model",
                "--output-dir",
                str(output_dir),
            ],
            replaced_modules={
                "psutil/__init__.py": _FAKE_PSUTIL if psutil_importable else _UNIMPORTABLE_PSUTIL
            },
        )
        assert run.returncode == 0, run.output
        paths = check_models.ReportOutputPaths.from_root(output_dir)
        header = json.loads(check_models._read_text_file(paths.jsonl).splitlines()[0])
        summary = " ".join(
            check_models._read_text_file(output_dir / "issues" / "run_summary.md").split()
        )
        said = [
            check_models.PSUTIL_UNAVAILABLE_NOTE in run.output,
            check_models.PSUTIL_UNAVAILABLE_NOTE in header.get("preflight_issues", []),
            check_models.PSUTIL_UNAVAILABLE_NOTE in summary,
        ]
        assert said == [not psutil_importable] * len(said)
        system = header["system"]
        recorded = [
            system.get("CPU Cores (Physical)"),
            system.get("CPU Cores (Logical)"),
            system.get("Available Memory (run start)"),
            system.get("Swap Used (run start)"),
        ]
        expected = ["4", "8", "8.0 GB", "0.0 GB of 0.0 GB"] if psutil_importable else [None] * 4
        assert recorded == expected

    def test_an_unprobed_crash_on_import_ends_a_dry_run(self, tmp_path: Path) -> None:
        """The stated cost of not probing a dry run: the crash is the process's own."""
        run = _run_against_fake_runtime(
            tmp_path,
            [_CLI, "--dry-run", "--image", "absent.jpg", "--output-dir", str(tmp_path / "out")],
            dies_on_import=True,
        )
        assert run.returncode == -signal.SIGKILL

    @pytest.mark.parametrize(
        "command",
        [
            ["-c", "import check_models", "not-a-probe"],
            [_CLI, "--help"],
            ["tools/analyze_output_quality.py", "--help"],
            ["-m", "tools.add_accuracy_note", "--help"],
            ["-m", "tools.add_native_repro_note", "--help"],
        ],
    )
    def test_importing_the_script_never_loads_mlx(self, tmp_path: Path, command: list[str]) -> None:
        """Help and the tools that read retained output work where MLX cannot load.

        They do not import numpy either: the script itself has no use for it.
        """
        for dies_on_import in (False, True):
            run = _run_against_fake_runtime(
                tmp_path,
                command,
                dies_on_import=dies_on_import,
                replaced_modules={"numpy/__init__.py": _RECORD_IMPORT},
            )
            assert run.returncode == 0, run.output
            assert run.imports == []

    def test_numpy_version_is_reported_without_importing_numpy(self, tmp_path: Path) -> None:
        """The version table reads numpy's installed metadata, as it does for other packages."""
        run = _run_against_fake_runtime(
            tmp_path,
            [
                "-c",
                "import check_models; print('numpy', check_models.get_library_versions()['numpy'])",
                "not-a-probe",
            ],
            replaced_modules={"numpy/__init__.py": _RECORD_IMPORT},
        )
        assert run.returncode == 0, run.output
        assert f"numpy {importlib.metadata.version('numpy')}" in run.output
        assert run.imports == []

    def test_hub_precheck_reads_the_working_set_from_mlx(self, tmp_path: Path) -> None:
        """A tool that needs a runtime fact loads the runtime itself, unprobed."""
        run = _run_against_fake_runtime(
            tmp_path,
            [
                "-c",
                "from tools import hub_precheck; print(hub_precheck._default_memory_check()[1])",
                "not-a-probe",
            ],
        )
        assert run.returncode == 0, run.output
        assert run.output.endswith(str(_FAKE_WORKING_SET_BYTES))
        assert run.imports == _IMPORTED_UNPROBED

    def test_runtime_smoke_reports_a_runtime_that_crashes_on_import(self, tmp_path: Path) -> None:
        """The smoke check keeps its probe: a crashing dependency is a named failure."""
        run = _run_against_fake_runtime(tmp_path, ["tools/runtime_smoke.py"], dies_on_import=True)
        assert run.returncode == 1, run.output
        assert f"[mlx] {check_models.ERROR_MLX_RUNTIME_INIT} Import probe exited" in run.output


class TestRepetitionGuard:
    """The streaming wrapper reproduces generate() and aborts degenerate loops."""

    @staticmethod
    def _chunks(
        texts: list[str], finish_reason: str | None = "stop"
    ) -> list[types.SimpleNamespace]:
        made = []
        for i, text in enumerate(texts):
            made.append(
                types.SimpleNamespace(
                    text=text,
                    generation_tokens=i + 1,
                    finish_reason=finish_reason if i == len(texts) - 1 else None,
                    prompt_tokens=5,
                    generation_tps=10.0,
                    peak_memory=1.0,
                )
            )
        return made

    def test_detector_requires_sustained_exact_cycle(self) -> None:
        """Prose stays clean; four exact repeats of a unit at the tail trip it."""
        assert check_models._detect_streaming_repetition("normal prose " * 3) is False
        cycle = "boathouse, pond, foliage, "
        assert check_models._detect_streaming_repetition("intro " + cycle * 4) is True

    def test_a_loop_the_detokenizer_holds_back_runs_to_the_cap_with_its_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A held-back loop is not stopped early, so mlx-vlm's finalised text survives.

        Qwen2-VL repeated "<|im_start|>assistant" 265 times on 2026-10-11 with
        every chunk's text empty until upstream's final flush. Stopping by token
        id would discard that flush, the only evidence of the loop.
        """
        cycle = [151644, 77091, 198]
        flushed = "<|im_start|>assistant\n" * 265
        chunks = [
            types.SimpleNamespace(
                text="" if i >= 30 else f"word{i} ",
                token=cycle[i % 3] if i >= 30 else 1000 + i,
                generation_tokens=i + 1,
                finish_reason=None,
                prompt_tokens=5,
                generation_tps=10.0,
                peak_memory=1.0,
            )
            for i in range(1000)
        ]
        # Upstream finalises its detokenizer and yields the held-back text last.
        chunks.append(
            types.SimpleNamespace(
                text=flushed,
                token=None,
                generation_tokens=1000,
                finish_reason="length",
                prompt_tokens=5,
                generation_tps=10.0,
                peak_memory=1.0,
            )
        )
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kwargs: iter(chunks))
        observations = check_models.StreamObservations()
        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
            observations=observations,
        )
        assert result.finish_reason == "length"
        text = result.text
        assert text is not None
        assert text.endswith(flushed)
        assert text.count("<|im_start|>assistant") == 265
        # The streaming boundary records how the text arrived.
        assert observations.text_delivery == check_models.TextDelivery(
            chunks=1001,
            empty_text_chunks=970,
            longest_empty_text_run=970,
            final_chunk_chars=len(flushed),
        )

    def test_wrapper_aborts_repeating_stream_and_marks_finish_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A repeating stream stops early with finish_reason=repetition_abort."""
        cycle_chunks = self._chunks(["keyword, boathouse, pond, "] * 600, finish_reason=None)
        pulled = 0

        def fake_stream(**_kwargs: object) -> Iterator[types.SimpleNamespace]:
            nonlocal pulled
            for chunk in cycle_chunks:
                pulled += 1
                yield chunk

        monkeypatch.setattr(check_models, "stream_generate", fake_stream)
        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
        )
        assert result.finish_reason == "repetition_abort"
        # The first check past the 200-token floor sees the cycle.
        assert pulled == 200
        text = result.text
        assert text is not None
        assert text.startswith("keyword, boathouse")

    def test_guard_checks_only_the_bounded_tail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A unit whose four repeats overflow the 600-character tail never trips the guard."""
        unit = "".join(f"w{i:02d}-" for i in range(38)) + "end"  # 155 chars, no inner period
        assert len(unit) * 4 > check_models._REPETITION_ABORT_TAIL_CHARS
        chunks = self._chunks([unit] * 300)
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kwargs: iter(chunks))
        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
        )
        assert result.finish_reason == "stop"
        assert result.text == unit * 300

    def test_failure_before_any_chunk_is_tagged_before_first_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A crash before the stream yields is reported as exactly that, not as prefill."""

        def exploding_stream(**_kwargs: object) -> Iterator[types.SimpleNamespace]:
            def _boom() -> types.SimpleNamespace:
                msg = "[METAL] Command buffer execution failed: Insufficient Memory"
                raise RuntimeError(msg)

            return iter(_boom, None)

        monkeypatch.setattr(check_models, "stream_generate", exploding_stream)
        first_token_calls: list[int] = []
        with pytest.raises(RuntimeError) as excinfo:
            check_models._generate_with_repetition_guard(
                model=cast("Any", object()),
                processor=_FakeProcessor(),
                prompt="p",
                image="i.jpg",
                on_first_token=lambda: first_token_calls.append(1),
            )
        assert check_models._extract_failure_phase(excinfo.value) == "generation_before_first_token"
        assert first_token_calls == []
        assert (
            check_models._failure_phase_human_label("generation_before_first_token")
            == "generation, before first token"
        )

    def test_failure_after_a_chunk_is_tagged_after_first_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Once a chunk has arrived, a later crash lands after the first token."""
        chunks = self._chunks(["first ", "second "])

        def failing_stream(**_kwargs: object) -> Iterator[types.SimpleNamespace]:
            yield chunks[0]
            msg = "decoder exploded mid-stream"
            raise RuntimeError(msg)

        monkeypatch.setattr(check_models, "stream_generate", failing_stream)
        first_token_calls: list[int] = []
        with pytest.raises(RuntimeError) as excinfo:
            check_models._generate_with_repetition_guard(
                model=cast("Any", object()),
                processor=_FakeProcessor(),
                prompt="p",
                image="i.jpg",
                on_first_token=lambda: first_token_calls.append(1),
            )
        assert check_models._extract_failure_phase(excinfo.value) == "generation_after_first_token"
        assert first_token_calls == [1]

    def test_failure_during_output_finalisation_keeps_the_first_token_boundary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A clean_output() crash after chunks arrived is still after the first token."""

        class _CleanupExplodes(_FakeProcessor):
            def clean_output(self, text: str) -> str:
                msg = f"cleanup exploded on {len(text)} chars"
                raise RuntimeError(msg)

        monkeypatch.setattr(
            check_models, "stream_generate", lambda **_kw: iter(self._chunks(["ok ", "fine "]))
        )
        first_token_calls: list[int] = []
        with pytest.raises(RuntimeError, match="cleanup exploded") as excinfo:
            check_models._generate_with_repetition_guard(
                model=cast("Any", object()),
                processor=cast("Any", _CleanupExplodes()),
                prompt="p",
                image="i.jpg",
                on_first_token=lambda: first_token_calls.append(1),
            )
        assert check_models._extract_failure_phase(excinfo.value) == "generation_after_first_token"
        assert first_token_calls == [1]

    def test_boundary_tag_never_overrides_a_deeper_phase(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A phase tagged deeper in the call (upstream evidence) is preferred."""

        def tagged_stream(**_kwargs: object) -> Iterator[types.SimpleNamespace]:
            def _boom() -> types.SimpleNamespace:
                raise check_models._tag_exception_failure_phase(
                    ValueError("bad template"), "prompt_prep"
                )

            return iter(_boom, None)

        monkeypatch.setattr(check_models, "stream_generate", tagged_stream)
        with pytest.raises(ValueError, match="bad template") as excinfo:
            check_models._generate_with_repetition_guard(
                model=cast("Any", object()),
                processor=_FakeProcessor(),
                prompt="p",
                image="i.jpg",
            )
        assert check_models._extract_failure_phase(excinfo.value) == "prompt_prep"
        assert check_models._generation_failure_phase(excinfo.value) == "prompt_prep"
        assert check_models._generation_failure_phase(RuntimeError("untagged")) == "decode"

    def test_wrapper_preserves_clean_stream_verbatim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A healthy stream joins all chunks and keeps the upstream finish reason."""
        texts = [f"word{i} " for i in range(300)]
        monkeypatch.setattr(
            check_models, "stream_generate", lambda **_kw: iter(self._chunks(texts))
        )
        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
        )
        assert result.finish_reason == "stop"
        assert result.text == "".join(texts)

    def test_wrapper_registers_custom_eos_tokens_upstream_style(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """eos_tokens reach the tokenizer's stopping criteria; absence resets them."""

        class _Stopping:
            def __init__(self) -> None:
                self.added: list[object] = []
                self.reset_to: list[object] = []

            def add_eos_token_ids(self, tokens: object) -> None:
                self.added.append(tokens)

            def reset(self, eos_id: object) -> None:
                self.reset_to.append(eos_id)

        class _Tokenizer:
            def __init__(self) -> None:
                self.stopping_criteria = _Stopping()

        class _Proc:
            def __init__(self) -> None:
                self.tokenizer = _Tokenizer()
                self.detokenizer = object()

        model = types.SimpleNamespace(config=types.SimpleNamespace(eos_token_id=7))
        monkeypatch.setattr(
            check_models, "stream_generate", lambda **_kw: iter(self._chunks(["ok "]))
        )
        proc = _Proc()
        check_models._generate_with_repetition_guard(
            model=cast("Any", model),
            processor=cast("Any", proc),
            prompt="p",
            image="i.jpg",
            eos_tokens=["</think>"],
        )
        assert proc.tokenizer.stopping_criteria.added == [["</think>"]]
        assert proc.tokenizer.stopping_criteria.reset_to == []

        proc = _Proc()
        check_models._generate_with_repetition_guard(
            model=cast("Any", model), processor=cast("Any", proc), prompt="p", image="i.jpg"
        )
        assert proc.tokenizer.stopping_criteria.added == []
        assert proc.tokenizer.stopping_criteria.reset_to == [7]

    def test_wrapper_excludes_draft_chunk_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Speculative/diffusion draft chunks never reach the final answer text."""
        chunks = self._chunks(["real ", "draft-noise ", "answer"])
        chunks[1].is_draft = True
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: iter(chunks))
        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()), processor=_FakeProcessor(), prompt="p", image="i.jpg"
        )
        assert result.text == "real answer"

    def test_isolated_spec_round_trips_through_the_real_child_parser(self, tmp_path: Path) -> None:
        """The parent's spec writer and the child's spec parser must agree on keys.

        Every other isolation test mocks the subprocess and never runs the
        child parser; a key drift between the two sides fails every isolated
        model with KeyError before inference, so this exercises both for real.
        """
        image = tmp_path / "img.jpg"
        image.write_bytes(b"not-a-jpeg")
        args = check_models._build_cli_parser().parse_args(
            [
                "--image",
                str(image),
                "--models",
                "org/m",
                "--isolate",
                "--verbose",
                "--assessment-profile",
                "metadata",
            ]
        )
        params = check_models._process_image_params_from_args(
            args,
            model_identifier="org/m",
            image_path=image,
            prompt="describe",
            max_tokens=32,
            temperature=0.25,
            timeout=12.5,
            verbose=False,
        )

        assert params.assessment_profile == "metadata"
        spec = json.loads(json.dumps(check_models._isolated_worker_spec(args, params)))
        restored = check_models._isolated_params_from_spec(spec)

        assert restored.assessment_profile == "metadata"
        for field in (
            "model_identifier",
            "image_path",
            "prompt",
            "max_tokens",
            "temperature",
            "timeout",
            "verbose",
        ):
            assert getattr(restored, field) == getattr(params, field), field

    def test_isolated_spec_round_trips_every_parameter_field(self, tmp_path: Path) -> None:
        """Whole-object equality with non-default flags: a field the child drops cannot hide.

        The five-field check above would not notice a new ProcessImageParams
        field that the worker rebuilds at its default (the explicit-sampling
        set was lost exactly that way before it was carried in the spec).
        """
        image = tmp_path / "img.jpg"
        image.write_bytes(b"not-a-jpeg")
        args = check_models._build_cli_parser().parse_args(
            [
                "--image",
                str(image),
                "--models",
                "org/m",
                "--isolate",
                "--trust-remote-code",
                "--top-p",
                "0.9",
                "--top-k",
                "40",
                "--min-p",
                "0.05",
                "--repetition-penalty",
                "1.1",
                "--seed",
                "7",
                "--max-kv-size",
                "4096",
                "--revision",
                "abc123",
                "--prefill-step-size",
                "1024",
                "--resize-shape",
                "512",
                "384",
                "--eos-tokens",
                "<|end|>",
                "--skip-special-tokens",
                "--thinking-budget",
                "256",
                "--no-system-telemetry",
                "--assessment-profile",
                "metadata",
            ]
        )
        args.explicit_cli = check_models._explicit_cli_dests(["--top-p", "0.9", "--top-k", "40"])
        params = check_models._process_image_params_from_args(
            args, model_identifier="org/m", image_path=image, prompt="describe", max_tokens=32
        )
        assert params.top_k == 40
        assert params.system_telemetry == "off"
        assert params.explicit_sampling == frozenset({"top_p", "top_k"})
        spec = json.loads(json.dumps(check_models._isolated_worker_spec(args, params)))
        restored = check_models._isolated_params_from_spec(spec)
        differing = [
            spec_field.name
            for spec_field in dataclasses.fields(params)
            if getattr(restored, spec_field.name) != getattr(params, spec_field.name)
        ]
        assert differing == []

    def test_every_run_setting_is_the_command_line_value_of_its_name(self) -> None:
        """Run settings are copied from the parsed arguments by name, so each must be a dest."""
        args = check_models._build_cli_parser().parse_args(
            ["--models", "org/m", "--max-tokens", "64", "--eos-tokens", "<a>", "<b>"]
        )
        names = [
            spec_field.name for spec_field in dataclasses.fields(check_models.ModelRunSettings)
        ]
        assert [name for name in names if not hasattr(args, name)] == []

        settings = check_models._model_run_settings_from_args(args)

        assert settings.max_tokens == 64
        assert settings.eos_tokens == ("<a>", "<b>")  # argparse's list, as the declared tuple
        assert [
            name
            for name in names
            if name != "eos_tokens" and getattr(settings, name) != getattr(args, name)
        ] == []

    @pytest.mark.parametrize("verbose", [True, False])
    def test_wrapper_echoes_stream_live(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        verbose: bool,
    ) -> None:
        """Sweeps show each model's answer as it streams, with or without verbose.

        Upstream stream_generate does not echo the way generate(verbose=True)
        did, so the guard supplies the live echo; draft chunks stay hidden.
        """
        chunks = self._chunks(["Title: ", "draft-noise ", "Boathouse"])
        chunks[1].is_draft = True
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: iter(chunks))

        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
            verbose=verbose,
        )

        assert result.text == "Title: Boathouse"
        streamed = capsys.readouterr().out
        assert streamed == "Title: Boathouse\n"
        assert "draft-noise" not in streamed

    def test_stream_echo_flushes_first_line_deadline_and_end(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keep live feedback and all text without flushing every token."""
        chunks = self._chunks(["a", "b", "c\n", "d", "e", "f"])
        clock = iter([1.0, 1.01, 1.02, 1.03, 1.08, 1.09])
        output = io.StringIO()
        flushed: list[str] = []
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: iter(chunks))
        monkeypatch.setattr(time, "monotonic", lambda: next(clock))
        monkeypatch.setattr(sys, "stdout", output)
        monkeypatch.setattr(output, "flush", lambda: flushed.append(output.getvalue()))
        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()), processor=_FakeProcessor(), prompt="p"
        )
        assert flushed == ["a", "abc\n", "abc\nde", "abc\ndef\n"]
        assert result.text == "abc\ndef"

    def test_wrapper_applies_processor_clean_output_hook(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The joined text passes through the processor's clean_output hook.

        Upstream generate() applies it (e.g. diffusion_gemma strips leaked
        channel scaffolding); the guard must match or stream-based results
        report artifacts plain mlx-vlm users never see.
        """

        class _CleaningProcessor(_FakeProcessor):
            def clean_output(self, text: str) -> str:
                return text.replace("<|channel>final<channel|>", "").lstrip()

        chunks = self._chunks(["<|channel>final<channel|>", "Title: Clean"])
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: iter(chunks))

        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_CleaningProcessor(),
            prompt="p",
            image="i.jpg",
        )

        assert result.text == "Title: Clean"

    def test_wrapper_echo_skips_already_printed_chunks(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Chunks upstream marks text_already_printed are retained, not re-echoed."""
        chunks = self._chunks(["shown ", "again"])
        chunks[1].text_already_printed = True
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: iter(chunks))

        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
            verbose=True,
        )

        assert result.text == "shown again"
        assert capsys.readouterr().out == "shown \n"

    def test_empty_stream_returns_empty_result_like_upstream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No chunks yields an empty result (empty_output evidence), not a crash."""
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: iter(()))
        monkeypatch.setattr(check_models, "mx", _FakeMxRuntime())
        result = check_models._generate_with_repetition_guard(
            model=cast("Any", object()), processor=_FakeProcessor(), prompt="p", image="i.jpg"
        )
        assert result.text == ""
        assert result.finish_reason is None

    def test_abort_stop_reason_becomes_observation(self) -> None:
        """stop_reason=repetition_abort surfaces as the matching observation."""
        result = check_models.PerformanceResult(
            model_name="org/loop",
            generation=_FakeGenerationResult(text="a, b, a, b"),
            success=True,
            runtime_diagnostics=check_models.RuntimeDiagnostics(stop_reason="repetition_abort"),
        )
        assert "repetition_abort" in check_models._assessment_observations(result)


def test_tee_capture_stream_looks_like_the_terminal_to_progress_bars(tmp_path: Path) -> None:
    """Progress bars draw full width in Unicode through the capture only if it looks like the terminal.

    Regression: the capture reported no encoding and no file descriptor, so
    every mlx-vlm and huggingface_hub bar came out as a ragged ten-character
    ASCII "#" bar while the user watched a --verbose sweep.
    """
    # tqdm is only a transitive dependency here, so the test asserts the
    # stream contract tqdm reads rather than calling it: the real stream's
    # encoding (Unicode blocks vs "#") and file descriptor (terminal width).
    with (tmp_path / "terminal.txt").open("w", encoding="utf-8", errors="strict") as real:
        tee = check_models._TeeCaptureStream(real)
        assert tee.encoding == "utf-8"
        assert tee.errors == "strict"
        assert tee.fileno() == real.fileno()
        tee.write("Prefill: 100%|\u2588\u2588| 2/2\n")
        tee.flush()
        assert "Prefill" in tee.getvalue()
    # A stream with no descriptor still says so, rather than inventing one.
    with pytest.raises(io.UnsupportedOperation):
        check_models._TeeCaptureStream(io.StringIO()).fileno()


def test_tee_capture_keeps_harness_console_lines_out_of_its_external_text() -> None:
    """The harness's own console log lines are not re-logged as upstream output.

    Regression: each model's captured block in check_models.log repeated
    every harness line ("Loading model weights...", decoding settings) that
    the log already held with its own timestamp.
    """
    terminal = io.StringIO()
    tee = check_models._TeeCaptureStream(terminal)
    console = Console(file=cast("TextIO", tee), width=100, no_color=True, force_terminal=False)
    with patch.object(check_models, "_make_rich_console", return_value=console):
        handler = check_models._make_console_log_handler(level=logging.INFO, verbose=True)
    test_logger = logging.getLogger("check-models-tee-external-test")
    test_logger.handlers[:] = [handler]
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False
    try:
        tee.write("Prefill:  50%|#####     | 1/2\n")
        test_logger.info("Loading model weights and processor...")
        tee.write("upstream warning\n")
    finally:
        test_logger.handlers.clear()

    assert "Loading model weights" in terminal.getvalue()
    assert "Loading model weights" in tee.getvalue()
    assert tee.external_value() == "Prefill:  50%|#####     | 1/2\nupstream warning\n"


class TestTeeCaptureStreamFinalization:
    """Late finalization must not raise once the underlying stream is closed."""

    def test_flush_after_underlying_stream_closes_is_silent(self) -> None:
        """GC-time close() flushes the wrapper after pytest closes the target."""
        target = io.StringIO()
        tee = check_models._TeeCaptureStream(target)
        tee.write("captured")
        target.close()

        tee.flush()  # must not raise ValueError("I/O operation on closed file")
        tee.close()
        assert tee.getvalue() == "captured"

    def test_open_sink_value_error_still_propagates(self) -> None:
        """Only the racing-close case is benign; an open sink's error is real."""

        class _OpenSink:
            closed = False

            def write(self, data: str) -> int:
                return len(data)

            def flush(self) -> None:
                msg = "unrelated failure from an open sink"
                raise ValueError(msg)

        # A minimal duck-typed sink, deliberately not a full TextIO.
        sink = _OpenSink()
        tee = check_models._TeeCaptureStream(cast("TextIO", sink))
        tee.write("x")
        with pytest.raises(ValueError, match="unrelated failure"):
            tee.flush()
        # Close deliberately so the TextIOBase finalizer does not re-flush the
        # still-raising sink at GC time — the exact unraisable noise under test.
        sink.closed = True
        tee.close()

    def test_racing_close_between_check_and_flush_is_silent(self) -> None:
        """A sink closed between the closed-check and the flush is the benign case."""

        class _RacingSink:
            def __init__(self) -> None:
                self.closed = False

            def write(self, data: str) -> int:
                return len(data)

            def flush(self) -> None:
                self.closed = True
                msg = "I/O operation on closed file"
                raise ValueError(msg)

        tee = check_models._TeeCaptureStream(cast("TextIO", _RacingSink()))
        tee.write("x")
        tee.flush()
        tee.close()


class TestFileLogTimeline:
    """The file log carries what a rerun needs, once per model, grep-able by model id."""

    def test_reproduction_line_carries_revision_stop_codes_and_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One REPRO line per model names revision, phase, stop reason, codes and kwargs."""
        monkeypatch.setattr(
            check_models,
            "_collect_model_provenance",
            lambda model, requested_revision=None: {
                "model": model,
                "requested_revision": requested_revision,
                "resolved_revision": "abc123def456",
                "snapshot_path": None,
            },
        )
        completed = check_models.PerformanceResult(
            model_name="org/ok",
            success=True,
            generation=_FakeGenerationResult(text="Title: x\nDescription: y\nKeywords: a, b"),
            runtime_diagnostics=check_models.RuntimeDiagnostics(stop_reason="max_tokens"),
            prompt_diagnostics=check_models.PromptDiagnostics(
                generate_kwargs={"max_tokens": 1000, "temperature": 0.0}
            ),
        )
        line = check_models._reproduction_log_line(completed, requested_revision="main")
        assert line.startswith("REPRO model=org/ok revision=abc123def456 execution=completed ")
        assert " phase=- stop=max_tokens " in line
        assert 'kwargs={"max_tokens":1000,"temperature":0.0}' in line

        crashed = check_models.PerformanceResult(
            model_name="org/boom",
            success=False,
            generation=None,
            failure_phase="generation_before_first_token",
            error_message="Insufficient Memory",
        )
        crashed_line = check_models._reproduction_log_line(crashed, requested_revision=None)
        assert " execution=crashed phase=generation_before_first_token stop=- " in crashed_line
        assert " observations=none kwargs={}" in crashed_line

    def test_captured_block_lines_are_prefixed_with_the_model_id(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Every continuation line of a captured block carries the model id."""
        with caplog.at_level(logging.DEBUG, logger=check_models.LOGGER_NAME):
            check_models._log_stream_capture_to_file(
                model_identifier="org/model",
                stdout_text="Title: cats\nKeywords: a, b\n",
                stderr_text="upstream warning\n",
            )
        record = next(
            r for r in caplog.records if "Captured mlx-vlm console output for" in r.getMessage()
        )
        header, *continuation = record.getMessage().splitlines()
        assert header == "Captured mlx-vlm console output for org/model:"
        assert continuation, "captured body missing"
        assert all(line.startswith("[org/model] ") for line in continuation), continuation
        assert "[org/model] upstream warning" in continuation

    def test_captured_block_keeps_only_progress_bars_that_did_not_just_finish(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Finished bars repeat the timings; a stalled bar or a download is evidence."""
        stderr_text = (
            "Fetching 10 files:   0%|          | 0/10 [00:00<?, ?it/s]\r"
            "Fetching 10 files: 100%|##########| 10/10 [00:00<00:00, 2936.98it/s]\n"
            "Prefill:   0%|          | 0/2123 [00:00<?, ?tok/s]\n"
            "Prefill: 100%|#########9| 2122/2123 [00:00<00:00, 25919.49tok/s]\n"
            "model.safetensors: 100%|##########| 4.7G/4.7G [01:07<00:00, 70.1MB/s]\n"
            "Prefill:  32%|###       | 2048/6393 [00:06<00:12, 339.37tok/s]\n"
            "upstream warning\n"
        )
        with caplog.at_level(logging.DEBUG, logger=check_models.LOGGER_NAME):
            check_models._log_stream_capture_to_file(
                model_identifier="org/model",
                stdout_text="Title: cats\n",
                stderr_text=stderr_text,
            )
        body = next(
            r.getMessage()
            for r in caplog.records
            if "Captured mlx-vlm console output for" in r.getMessage()
        )
        assert "Fetching" not in body
        assert "2122/2123" not in body
        assert body.count("Prefill:") == 1
        assert "[org/model] Prefill:  32%|" in body
        assert "[org/model] model.safetensors: 100%|" in body
        assert "[org/model] upstream warning" in body
        assert "[org/model] Title: cats" in body


class TestStreamObservations:
    """The streaming loop records first-chunk time and memory, and token ids."""

    @staticmethod
    def _chunks(texts: list[str]) -> list[types.SimpleNamespace]:
        return [
            types.SimpleNamespace(
                text=text,
                token=100 + index,
                generation_tokens=index + 1,
                finish_reason="stop" if index == len(texts) - 1 else None,
                prompt_tokens=5,
                generation_tps=10.0,
                peak_memory=1.5 + index,
            )
            for index, text in enumerate(texts)
        ]

    def test_guard_fills_observations_from_the_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """First-token time and peak, and the ids of retained chunks, are recorded."""
        chunks = self._chunks(["a ", "b ", "c "])
        chunks.insert(1, types.SimpleNamespace(text="draft", token=999, is_draft=True))
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: iter(chunks))
        observations = check_models.StreamObservations()
        observations.started_at = time.perf_counter()
        check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
            observations=observations,
        )
        assert observations.first_chunk_at is not None
        assert observations.first_token_at is not None
        assert observations.time_to_first_token_s is not None
        assert observations.time_to_first_token_s >= 0.0
        # The first token's upstream peak is the prefill peak; drafts add no ids.
        assert observations.first_token_peak_memory_gb == 1.5
        assert observations.token_ids == [100, 101, 102]

    def _run_guard(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stream: object,
        on_first_token: object = None,
    ) -> check_models.StreamObservations:
        monkeypatch.setattr(check_models, "stream_generate", lambda **_kw: stream)
        observations = check_models.StreamObservations(started_at=time.perf_counter())
        check_models._generate_with_repetition_guard(
            model=cast("Any", object()),
            processor=_FakeProcessor(),
            prompt="p",
            image="i.jpg",
            on_first_token=cast("Any", on_first_token),
            observations=observations,
        )
        return observations

    def test_draft_first_stream_times_the_first_real_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A leading draft is activity; the first token is the first non-draft token chunk."""
        chunks = self._chunks(["a ", "b "])
        chunks.insert(
            0, types.SimpleNamespace(text="draft", token=999, is_draft=True, peak_memory=9.0)
        )
        fired: list[bool] = []
        observations = self._run_guard(monkeypatch, iter(chunks), lambda: fired.append(True))
        assert fired == [True]
        assert observations.first_chunk_at is not None
        assert observations.first_token_at is not None
        assert observations.first_chunk_at <= observations.first_token_at
        assert observations.first_token_peak_memory_gb == 1.5

    def test_zero_token_stream_has_activity_but_no_first_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Upstream's zero-token terminal result (token None, 0 tokens) is not a first token."""
        terminal = types.SimpleNamespace(
            text="", token=None, generation_tokens=0, finish_reason="length", peak_memory=1.0
        )
        fired: list[bool] = []
        observations = self._run_guard(monkeypatch, iter([terminal]), lambda: fired.append(True))
        assert fired == []
        assert observations.first_chunk_at is not None
        assert observations.first_token_at is None
        assert observations.time_to_first_token_s is None

    def test_failure_after_drafts_only_is_before_the_first_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A crash after draft chunks alone happened before any generated token."""

        def stream() -> Iterator[types.SimpleNamespace]:
            yield types.SimpleNamespace(text="draft", token=999, is_draft=True)
            message = "boom"
            raise RuntimeError(message)

        with pytest.raises(RuntimeError) as caught:
            self._run_guard(monkeypatch, stream())
        assert check_models._extract_failure_phase(caught.value) == "generation_before_first_token"

    def test_stream_is_closed_when_the_loop_exits_early(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An early exit closes the generator so upstream cleanup runs at once, not at GC."""
        closed: list[bool] = []

        def stream() -> Iterator[types.SimpleNamespace]:
            try:
                yield from self._chunks(["a ", "b ", "c "])
            finally:
                closed.append(True)

        def fail() -> None:
            message = "stop"
            raise RuntimeError(message)

        with pytest.raises(RuntimeError) as caught:
            self._run_guard(monkeypatch, stream(), fail)
        # The traceback still references the loop frame, so only an explicit
        # close() can have run the generator's cleanup by now.
        assert caught.value is not None
        assert closed == [True]

    def test_guard_matches_upstream_generate_over_the_same_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The harness accumulator and upstream generate() agree on one synthetic stream.

        Runs the real upstream generate() (only its stream is synthetic), so a
        change in how upstream joins text, skips drafts or reports the final
        metrics shows up as a mismatch rather than a silent divergence.
        """
        generate_module = pytest.importorskip("mlx_vlm.generate")
        dispatch = sys.modules.get("mlx_vlm.generate.dispatch")
        if dispatch is None or not hasattr(dispatch, "stream_generate"):
            pytest.skip("installed mlx-vlm has no generate.dispatch module")
        result_type = generate_module.GenerationResult
        chunks = [
            result_type(text="", is_draft=True, draft_text="dr", peak_memory=0.5),
            result_type(
                text="Hello",
                token=10,
                prompt_tokens=5,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=20.0,
                peak_memory=1.0,
            ),
            result_type(
                text=" world",
                token=11,
                prompt_tokens=5,
                generation_tokens=2,
                total_tokens=7,
                prompt_tps=100.0,
                generation_tps=21.0,
                peak_memory=1.25,
                finish_reason="stop",
                token_ids=[10, 11],
            ),
        ]

        class _Criteria:
            def reset(self, _eos: object) -> None:
                return None

            def add_eos_token_ids(self, _tokens: object) -> None:
                return None

        processor = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(stopping_criteria=_Criteria())
        )
        model = types.SimpleNamespace(config=types.SimpleNamespace(eos_token_id=2))
        monkeypatch.setattr(dispatch, "stream_generate", lambda *_a, **_k: iter(chunks))
        monkeypatch.setattr(check_models, "stream_generate", lambda **_k: iter(chunks))

        upstream = dispatch.generate(model, processor, "p", "i.jpg", max_tokens=8)
        ours = check_models._generate_with_repetition_guard(
            model=cast("Any", model),
            processor=cast("Any", processor),
            prompt="p",
            image="i.jpg",
            max_tokens=8,
        )
        for field in (
            "text",
            "finish_reason",
            "token",
            "token_ids",
            "prompt_tokens",
            "generation_tokens",
            "total_tokens",
            "prompt_tps",
            "generation_tps",
            "peak_memory",
        ):
            assert getattr(ours, field) == getattr(upstream, field), field

    @staticmethod
    def _stream_with_failing_cleanup() -> Iterator[types.SimpleNamespace]:
        try:
            yield types.SimpleNamespace(text="a ", token=1, generation_tokens=1)
            yield types.SimpleNamespace(text="b ", token=2, generation_tokens=2)
        finally:
            message = "cleanup failed"
            raise RuntimeError(message)

    def test_cleanup_failure_never_replaces_a_cancellation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ctrl-C mid-stream stays a KeyboardInterrupt even when upstream cleanup raises.

        Regression: an exception from close() in ``finally`` replaced the
        KeyboardInterrupt, so a cancelled run was recorded as a model failure.
        """

        def cancel() -> None:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt) as caught:
            self._run_guard(monkeypatch, self._stream_with_failing_cleanup(), cancel)
        assert any("cleanup failed" in note for note in getattr(caught.value, "__notes__", []))

    def test_cleanup_failure_never_replaces_a_model_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The model's own failure propagates; the cleanup error is only a note on it."""

        def fail() -> None:
            message = "model broke"
            raise ValueError(message)

        with pytest.raises(ValueError, match="model broke") as caught:
            self._run_guard(monkeypatch, self._stream_with_failing_cleanup(), fail)
        assert any("cleanup failed" in note for note in getattr(caught.value, "__notes__", []))

    def test_cleanup_failure_after_success_is_the_outcome(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With nothing else in flight, a failing close() is a real, boundary-tagged failure."""

        class _Stream:
            def __init__(self) -> None:
                self._chunks = iter([types.SimpleNamespace(text="a", token=1, generation_tokens=1)])

            def __iter__(self) -> _Stream:
                return self

            def __next__(self) -> types.SimpleNamespace:
                return next(self._chunks)

            def close(self) -> None:
                message = "cleanup failed"
                raise RuntimeError(message)

        with pytest.raises(RuntimeError, match="cleanup failed") as caught:
            self._run_guard(monkeypatch, _Stream())
        assert check_models._extract_failure_phase(caught.value) == "generation_after_first_token"

    def test_time_to_first_token_needs_both_timestamps(self) -> None:
        """TTFT is only defined once both timestamps exist."""
        assert check_models.StreamObservations().time_to_first_token_s is None
        assert check_models.StreamObservations(started_at=1.0).time_to_first_token_s is None
        assert (
            check_models.StreamObservations(
                started_at=2.0, first_chunk_at=2.1, first_token_at=2.5
            ).time_to_first_token_s
            == 0.5
        )

    def test_emitted_special_tokens_are_decoded_by_id_and_skip_expected_stops(self) -> None:
        """Special ids decode to names; EOS-like names are not leakage."""

        class _Tokenizer:
            all_special_ids = (1, 2, 3, 4)
            # Upstream's StoppingCriteria: EOS plus generation_config stops
            # such as a turn-end marker that is not the tokenizer's eos_token.
            stopping_criteria = types.SimpleNamespace(eos_token_ids=[1, 4])

            @staticmethod
            def convert_ids_to_tokens(token_id: int) -> str:
                return {1: "<|im_end|>", 2: "</think>", 3: "<|box|>", 4: "<turn|>"}[token_id]

        processor = types.SimpleNamespace(tokenizer=_Tokenizer())
        emitted = check_models._emitted_special_tokens(
            [50, 2, 51, 3, 3, 4, 1], processor, excluded={"<|im_end|>"}
        )
        assert emitted == ("</think>", "<|box|>")
        assert check_models._upstream_stop_token_ids(_Tokenizer()) == frozenset({1, 4})
        assert check_models._upstream_stop_token_ids(object()) == frozenset()
        assert check_models._emitted_special_tokens([2], object(), excluded=()) == ()

    def test_success_result_reads_the_run_observations(self, test_image: Path) -> None:
        """Measured TTFT, first-token peak and id-detected tokens reach the result."""
        output = _FakeGenerationResult()
        output.text = "Hello <|box|> world"  # reached the text, so it is leakage
        observations = check_models.StreamObservations(
            started_at=10.0, first_token_at=10.75, first_token_peak_memory_gb=3.25
        )
        observations.special_tokens = ("<|box|>",)
        for text in ("Hello ", "", "", "world"):
            observations.observe_text(text)
        phase_timer = check_models.PhaseTimer()
        result, _stop = check_models._build_success_process_result(
            params=_build_params(test_image),
            run=_fake_run(output, observations=observations),
            phase_timer=phase_timer,
            total_start_time=time.perf_counter(),
            upstream_boundary="generation_started",
        )
        assert result.runtime_diagnostics is not None
        assert result.runtime_diagnostics.time_to_first_token_s == 0.75
        assert result.runtime_diagnostics.first_token_peak_memory_gb == 3.25
        assert result.runtime_diagnostics.text_delivery == check_models.TextDelivery(
            chunks=4, empty_text_chunks=2, longest_empty_text_run=2, final_chunk_chars=5
        )
        assert result.emitted_special_tokens == ("<|box|>",)
        assert result.quality_analysis is not None
        assert "<|box|>" in result.quality_analysis.unexpected_special_tokens
        assert result.quality_analysis.emitted_special_tokens == ["<|box|>"]


class TestExplicitSampling:
    """Only sampling flags the user actually gave override a checkpoint's own settings."""

    def test_explicit_cli_dests_sees_only_provided_options(self) -> None:
        """A suppressed-defaults parse lists exactly the options given."""
        dests = check_models._explicit_cli_dests(
            ["--image", "x.jpg", "--temperature", "0.0", "--top-k=3", "--top-p", "0.9"]
        )
        assert {"temperature", "top_k", "top_p", "image"} <= dests
        assert "min_p" not in dests
        assert "repetition_penalty" not in dests
        assert (
            check_models._explicit_cli_dests(["--image", "x.jpg"])
            & set(check_models._CHECKPOINT_SAMPLING_DESTS)
            == set()
        )

    def test_params_carry_the_explicit_sampling_set(self, test_image: Path) -> None:
        """CLI-given sampling dests, plus a temperature override, are pinned."""
        parser = check_models._build_cli_parser()
        args = parser.parse_args(["--image", str(test_image), "--top-p", "0.9"])
        args.explicit_cli = ["image", "top_p"]
        params = check_models._process_image_params_from_args(
            args, model_identifier="org/m", image_path=test_image, prompt="p"
        )
        assert params.explicit_sampling == frozenset({"top_p"})
        # A per-run temperature override (the triage rerun) pins temperature too.
        pinned = check_models._process_image_params_from_args(
            args, model_identifier="org/m", image_path=test_image, prompt="p", temperature=0.0
        )
        assert pinned.explicit_sampling == frozenset({"top_p", "temperature"})

    def test_isolated_spec_round_trips_the_explicit_sampling_set(self, test_image: Path) -> None:
        """The child rebuilds the same explicit set; the carried temperature is not one."""
        parser = check_models._build_cli_parser()
        args = parser.parse_args(["--image", str(test_image), "--top-k", "5"])
        args.explicit_cli = ["image", "top_k"]
        params = check_models._process_image_params_from_args(
            args, model_identifier="org/m", image_path=test_image, prompt="p"
        )
        spec = json.loads(json.dumps(check_models._isolated_worker_spec(args, params)))
        rebuilt = check_models._isolated_params_from_spec(spec)
        assert rebuilt.explicit_sampling == frozenset({"top_k"})


def test_phase_progress_notes_mark_each_slow_stretch_once(caplog: pytest.LogCaptureFixture) -> None:
    """Loading, prompt rendering and input preparation each announce themselves once."""
    caplog.set_level(logging.INFO, logger=check_models.logger.name)
    phases = [
        "input_validation",
        "import",
        "model_load",
        "tokenizer_load",
        "prefill",
        "prefill",
        "generation_before_first_token",
        "cleanup",
    ]
    for previous, current in itertools.pairwise(phases):
        check_models._log_phase_progress(previous, current)
    notes = [record.getMessage() for record in caplog.records]
    assert notes == [
        "Loading model weights and processor...",
        "Rendering the prompt...",
        "Preparing image inputs and prefilling...",
    ]


def test_drop_finished_progress_bars_strips_zero_byte_hub_cache_hits() -> None:
    """HF Hub Xet 0.00B cache-hit lines and finished tqdm bars are dropped; real downloads stay."""
    raw = (
        "Downloading bytes:        |  0.00B\n"
        "Reconstructing (incomplete total...): |        |  0.00B /  0.00B\n"
        "Fetching 10 files: 100%|██████████| 10/10 [00:00<00:00, 2800.00it/s]\n"
        "Download complete:        |  0.00B\n"
        "Reconstruction complete:  |        |  0.00B /  0.00B\n"
        "Prefill: 100%|██████████| 512/512 [00:00<00:00, 4000.00tok/s]\n"
        "model.safetensors: 100%|██████████| 2.00G/2.00G [00:04<00:00, 500MB/s]\n"
        "Prefill stalled:  42%|████      | 215/512 [00:05<00:07, 43.0tok/s]\n"
        "Upstream warning: fallback enabled"
    )
    cleaned = check_models._drop_finished_progress_bars(raw)
    assert "Downloading bytes:" not in cleaned
    assert "Reconstructing (" not in cleaned
    assert "Download complete:" not in cleaned
    assert "Reconstruction complete:" not in cleaned
    assert "Fetching 10 files:" not in cleaned
    assert "Prefill: 100%" not in cleaned
    assert "500MB/s]" in cleaned
    assert "Prefill stalled:  42%" in cleaned
    assert "Upstream warning: fallback enabled" in cleaned


def test_stream_tail_tokens_are_bounded_and_round_trip_isolate_json() -> None:
    """Only the final 10 streamed (token_id, text) pairs are retained and survive --isolate JSON."""
    obs = check_models.StreamObservations()
    for idx in range(15):
        chunk = types.SimpleNamespace(token=100 + idx, generation_tokens=idx + 1, text=f"t{idx}")
        check_models._observe_token(obs, chunk)
    # Length-stop flush and diffusion block notifications reuse the last position.
    for text in ("", "buffered"):
        check_models._observe_token(
            obs, types.SimpleNamespace(token=114, generation_tokens=15, text=text)
        )
    expected = tuple((100 + idx, f"t{idx}") for idx in range(5, 15))
    assert obs.tail_token_tuples == expected
    # A repeated ID at a new position and an EOS seen only on the final chunk both count.
    for position, token, text in ((16, 114, "again"), (17, 99, "")):
        check_models._observe_token(
            obs, types.SimpleNamespace(token=token, generation_tokens=position, text=text)
        )
    assert obs.tail_token_tuples[-3:] == ((114, "t14"), (114, "again"), (99, ""))

    runtime = check_models.RuntimeDiagnostics(stop_reason="completed", tail_tokens=expected)
    result = check_models.PerformanceResult(
        model_name="org/m",
        generation=None,
        success=True,
        runtime_diagnostics=runtime,
    )
    encoded = json.loads(json.dumps(check_models._performance_result_to_json(result)))
    rebuilt = check_models._dataclass_from_json(check_models.PerformanceResult, encoded)
    assert rebuilt.runtime_diagnostics is not None
    assert rebuilt.runtime_diagnostics.tail_tokens == expected


def test_auto_thinking_budget_decision_reports_factual_reasons(tmp_path: Path) -> None:
    """Decision helper states why the auto thinking budget engaged or stayed off."""
    image = tmp_path / "img.jpg"
    image.write_bytes(b"x")
    args = check_models._build_cli_parser().parse_args(
        ["--image", str(image), "--max-tokens", "1000"]
    )
    base = check_models._process_image_params_from_args(
        args, model_identifier="org/m", image_path=image, prompt="describe"
    )
    applied_kwargs, applied_reason = check_models._auto_thinking_budget_decision(
        base, "assistant: <think>"
    )
    assert applied_kwargs.get("thinking_budget") == 800
    assert applied_reason == "applied (800 tokens; prompt pre-opened <think>)"

    unopened_kwargs, unopened_reason = check_models._auto_thinking_budget_decision(
        base, "assistant: <think></think>"
    )
    assert unopened_kwargs == {}
    assert "did not pre-open" in unopened_reason

    disabled_kwargs, disabled_reason = check_models._auto_thinking_budget_decision(
        dataclasses.replace(base, auto_thinking_budget=False), "assistant: <think>"
    )
    assert disabled_kwargs == {}
    assert "--no-auto-thinking-budget" in disabled_reason

    effort_kwargs, effort_reason = check_models._auto_thinking_budget_decision(
        base, "assistant: <think>", reasoning_effort_passed=True
    )
    assert effort_kwargs == {}
    assert "reasoning effort" in effort_reason
