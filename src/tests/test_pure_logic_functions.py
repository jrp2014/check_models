"""Unit tests for pure-logic functions that require no mlx-vlm runtime.

Covers model selection, prompt construction, threshold loading, and retained
mechanical helper behavior.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import errno
import importlib
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import tomllib
import types
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Never, cast
from unittest.mock import MagicMock, patch

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from check_models import ProcessImageParams

import mlx.core as mx
import pytest
import yaml
from mlx import nn

from check_models_data import safe_io


@pytest.fixture(scope="module")
def mod() -> types.ModuleType:
    """Import check_models module once for all tests."""
    return importlib.import_module("check_models")


def _cli_args(**values: object) -> argparse.Namespace:
    """Return a parsed command line's namespace with ``values`` set on it.

    Run-setup functions read their options directly, as ``main`` hands them a
    fully parsed namespace, so a test namespace starts from the parser.
    """
    parser = importlib.import_module("check_models")._build_cli_parser()
    return argparse.Namespace(**(vars(parser.parse_args([])) | values))


# ── validate_model_identifier ──────────────────────────────────────────────


class TestValidateModelIdentifier:
    """Tests for validate_model_identifier()."""

    def test_valid_hub_id(self, mod: types.ModuleType) -> None:
        """Standard org/name format should pass."""
        mod.validate_model_identifier("mlx-community/nanoLLaVA")

    def test_valid_single_name(self, mod: types.ModuleType) -> None:
        """Single name without slash is valid for hub IDs."""
        mod.validate_model_identifier("nanoLLaVA")

    def test_empty_string_raises(self, mod: types.ModuleType) -> None:
        """Empty string should raise ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            mod.validate_model_identifier("")

    def test_whitespace_only_raises(self, mod: types.ModuleType) -> None:
        """Whitespace-only string should raise ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            mod.validate_model_identifier("   ")

    def test_spaces_in_hub_id_raises(self, mod: types.ModuleType) -> None:
        """Spaces in hub ID should raise ValueError."""
        with pytest.raises(ValueError, match="contains spaces"):
            mod.validate_model_identifier("mlx community/nanoLLaVA")

    def test_local_path_nonexistent_raises(self, mod: types.ModuleType) -> None:
        """Non-existent local path should raise ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            mod.validate_model_identifier("/nonexistent/model/path")

    def test_local_path_file_raises(self, mod: types.ModuleType, tmp_path: Path) -> None:
        """File path (not directory) should raise ValueError."""
        f = tmp_path / "not_a_dir.txt"
        f.write_text("hello")
        with pytest.raises(ValueError, match="not a directory"):
            mod.validate_model_identifier(str(f))

    def test_local_path_valid_dir(self, mod: types.ModuleType, tmp_path: Path) -> None:
        """Existing directory should pass."""
        mod.validate_model_identifier(str(tmp_path))


class TestToolchainHelpers:
    """Tests for local toolchain probe helpers."""

    def test_run_toolchain_command_returns_stripped_stdout(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Toolchain command helper should normalize successful stdout."""

        def fake_run(
            cmd: list[str],
            *,
            capture_output: bool,
            text: bool,
            encoding: str,
            timeout: int,
            check: bool,
        ) -> subprocess.CompletedProcess[str]:
            assert cmd == ["/usr/bin/example", "--version"]
            assert capture_output is True
            assert text is True
            assert encoding == "utf-8"
            assert timeout == 2
            assert check is False
            return subprocess.CompletedProcess(cmd, 0, stdout="  value\n", stderr="")

        monkeypatch.setattr(mod.subprocess, "run", fake_run)

        assert mod._run_macos_toolchain_command(["/usr/bin/example", "--version"]) == "value"

    def test_run_toolchain_command_returns_none_on_os_error(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Toolchain command helper should hide unavailable command probes."""

        def fake_run(
            cmd: list[str],
            *,
            capture_output: bool,
            text: bool,
            encoding: str,
            timeout: int,
            check: bool,
        ) -> subprocess.CompletedProcess[str]:
            _ = (cmd, capture_output, text, encoding, timeout, check)
            msg = "missing"
            raise OSError(msg)

        monkeypatch.setattr(mod.subprocess, "run", fake_run)

        assert mod._run_macos_toolchain_command(["/usr/bin/missing"]) is None


class TestDistributionMetadataHelpers:
    """Tests for installed distribution metadata helpers."""

    def test_distribution_text_file_rejects_unknown_metadata_filename_before_lookup(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unknown metadata filenames should not reach importlib.metadata."""

        def fail_distribution(_distribution_name: str) -> Never:
            raise AssertionError

        monkeypatch.setattr(mod, "distribution", fail_distribution)

        assert mod._distribution_text_file("example-package", "METADATA") is None
        assert mod._distribution_text_file("example-package", "../direct_url.json") is None

    def test_distribution_text_file_allows_direct_url_metadata(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """direct_url.json should remain readable for editable-install detection."""
        metadata_file = tmp_path / "direct_url.json"
        metadata_file.write_text('{"dir_info": {"editable": true}}', encoding="utf-8")

        class FakeDistribution:
            files = (Path("example-1.0.dist-info") / "direct_url.json",)

            def locate_file(self, filename: Path) -> Path:
                assert filename == Path("example-1.0.dist-info") / "direct_url.json"
                return metadata_file

            def read_text(self, _filename: str) -> Never:
                raise AssertionError

        monkeypatch.setattr(mod, "distribution", lambda _distribution_name: FakeDistribution())

        assert mod._distribution_text_file("example-package", "direct_url.json") == (
            '{"dir_info": {"editable": true}}'
        )

    def test_distribution_direct_url_validates_narrow_pep610_fields(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Untrusted direct-URL JSON should be narrowed before internal use."""
        payload = {
            "url": "file:///tmp/mlx-vlm",
            "dir_info": {"editable": "yes", "unexpected": True},
            "vcs_info": {"vcs": "git", "commit_id": "abc123", "requested_revision": 7},
            "subdirectory": "python",
        }
        monkeypatch.setattr(
            mod,
            "_distribution_text_file",
            lambda _name, _filename: json.dumps(payload),
        )

        assert mod._distribution_direct_url("mlx-vlm") == {
            "url": "file:///tmp/mlx-vlm",
            "dir_info": {},
            "vcs_info": {"vcs": "git", "commit_id": "abc123"},
            "subdirectory": "python",
        }


@pytest.fixture
def umask_027() -> Iterator[None]:
    """Run a test under umask 027, so a default-mode file is created 0o640."""
    previous = os.umask(0o027)
    try:
        yield
    finally:
        os.umask(previous)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def _names(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir())


@pytest.fixture
def box(tmp_path: Path) -> Path:
    """Return an empty directory (``tmp_path`` itself holds the suite's fake HF cache)."""
    directory = tmp_path / "box"
    directory.mkdir()
    return directory


class TestFileHelperContract:
    """The one file-I/O contract in ``check_models_data.safe_io``, row by row."""

    # ── creation ──

    @pytest.mark.usefixtures("umask_027")
    def test_write_creates_parents_and_a_file_with_mode_less_umask(self, box: Path) -> None:
        """A new file gets the requested mode less the umask; parents are created."""
        default = box / "a" / "b" / "default.txt"
        script = box / "a" / "tool.sh"

        safe_io.write_text_no_follow(default, "héllo\n")
        safe_io.write_text_no_follow(script, "#!/bin/bash\n", mode=0o755)

        assert default.read_bytes() == "héllo\n".encode()
        assert _mode(default) == 0o640
        assert _mode(script) == 0o750

    def test_write_truncates_an_existing_file_and_keeps_its_mode(self, box: Path) -> None:
        """Rewriting does not widen a file the user restricted."""
        path = box / "private.txt"
        path.write_text("a much longer earlier text", encoding="utf-8")
        path.chmod(0o600)

        safe_io.write_text_no_follow(path, "new")

        assert path.read_text(encoding="utf-8") == "new"
        assert _mode(path) == 0o600

    def test_append_adds_to_the_end_and_bytes_are_written_unchanged(self, box: Path) -> None:
        """Append keeps earlier content; bytes get no newline or encoding treatment."""
        log = box / "history.jsonl"
        safe_io.write_text_no_follow(log, "one\n", append=True)
        safe_io.write_text_no_follow(log, "two\n", append=True)
        blob = box / "asset.bin"
        safe_io.write_bytes_no_follow(blob, b"\x89PNG\r\n\x00")

        assert log.read_text(encoding="utf-8") == "one\ntwo\n"
        assert blob.read_bytes() == b"\x89PNG\r\n\x00"

    # ── replacement ──

    @pytest.mark.usefixtures("umask_027")
    def test_replace_creates_a_missing_file_with_the_default_mode(self, box: Path) -> None:
        """The first write of a replace-managed artifact needs no separate create."""
        path = box / "out" / "run_summary.md"

        safe_io.replace_text_no_follow(path, "first\n")

        assert path.read_text(encoding="utf-8") == "first\n"
        assert _mode(path) == 0o640
        assert _names(path.parent) == ["run_summary.md"]

    def test_replace_swaps_the_content_and_keeps_the_permission_bits(self, box: Path) -> None:
        """Replacement goes through a rename and does not reset the file's mode."""
        path = box / "notes.yaml"
        path.write_text("old\n", encoding="utf-8")
        path.chmod(0o600)
        inode_before = path.stat().st_ino

        safe_io.replace_text_no_follow(path, "new\n")

        assert path.read_text(encoding="utf-8") == "new\n"
        assert _mode(path) == 0o600
        assert path.stat().st_ino != inode_before
        assert _names(box) == ["notes.yaml"]

    # ── failure cleanup ──

    def test_replace_that_cannot_encode_leaves_the_original_alone(self, box: Path) -> None:
        """Unencodable text fails before anything on disk changes."""
        path = box / "results.jsonl"
        path.write_text("kept\n", encoding="utf-8")

        with pytest.raises(UnicodeEncodeError):
            safe_io.replace_text_no_follow(path, "lone surrogate \ud800")

        assert path.read_text(encoding="utf-8") == "kept\n"
        assert _names(box) == ["results.jsonl"]

    def test_replace_that_fails_on_disk_leaves_the_original_and_no_sibling(
        self, box: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A write that cannot reach the disk never becomes the file."""
        path = box / "results.jsonl"
        path.write_text("kept\n", encoding="utf-8")

        def disk_full(_fd: int) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(safe_io.os, "fsync", disk_full)
        with pytest.raises(OSError, match="No space left"):
            safe_io.replace_text_no_follow(path, "never visible\n")

        assert path.read_text(encoding="utf-8") == "kept\n"
        assert _names(box) == ["results.jsonl"]

    # ── symlinks and non-regular files ──

    @pytest.mark.parametrize("dangling", [False, True], ids=["existing-target", "dangling"])
    def test_no_helper_follows_a_symlink_in_the_final_position(
        self, box: Path, *, dangling: bool
    ) -> None:
        """Read, write, append and replace all refuse the link and leave its target alone."""
        target = box / "target.txt"
        if not dangling:
            target.write_text("payload", encoding="utf-8")
        link = box / "artifact.txt"
        link.symlink_to(target)

        with pytest.raises(OSError, match="symlink"):
            safe_io.read_text_no_follow(link)
        with pytest.raises(OSError, match="symlink"):
            safe_io.write_text_no_follow(link, "unsafe")
        with pytest.raises(OSError, match="symlink"):
            safe_io.write_bytes_no_follow(link, b"unsafe", append=True)
        with pytest.raises(OSError, match="non-regular"):
            safe_io.replace_text_no_follow(link, "unsafe")
        with pytest.raises(OSError, match="symlink"):
            safe_io.open_regular_file_no_follow(link, os.O_RDONLY)

        assert link.is_symlink()
        assert target.exists() is not dangling
        if not dangling:
            assert target.read_text(encoding="utf-8") == "payload"
        assert _names(box) == (["artifact.txt"] if dangling else ["artifact.txt", "target.txt"])

    def test_no_helper_reaches_a_file_through_a_symlinked_directory(self, box: Path) -> None:
        """A symlinked parent is refused for every helper, and nothing is created behind it."""
        real_dir = box / "real"
        real_dir.mkdir()
        (real_dir / "existing.txt").write_text("payload", encoding="utf-8")
        link_dir = box / "linked"
        link_dir.symlink_to(real_dir, target_is_directory=True)

        with pytest.raises(OSError, match="symlinked directory"):
            safe_io.read_text_no_follow(link_dir / "existing.txt")
        with pytest.raises(OSError, match="symlinked directory"):
            safe_io.write_text_no_follow(link_dir / "sub" / "artifact.txt", "unsafe")
        with pytest.raises(OSError, match="symlinked directory"):
            safe_io.replace_text_no_follow(link_dir / "existing.txt", "unsafe")
        with pytest.raises(OSError, match="symlinked directory"):
            safe_io.open_regular_file_no_follow(link_dir / "existing.txt", os.O_RDONLY)

        assert _names(real_dir) == ["existing.txt"]
        assert (real_dir / "existing.txt").read_text(encoding="utf-8") == "payload"

    def test_a_trusted_root_alias_is_allowed_only_while_it_has_its_expected_target(
        self, box: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The macOS /tmp and /var aliases work; the same link retargeted does not."""
        real_dir = box / "private-var"
        real_dir.mkdir()
        elsewhere = box / "elsewhere"
        elsewhere.mkdir()
        alias = box / "var"
        alias.symlink_to(real_dir, target_is_directory=True)
        monkeypatch.setattr(safe_io, "ALLOWED_SYSTEM_SYMLINK_PARENTS", {alias: real_dir.resolve()})

        safe_io.write_text_no_follow(alias / "run" / "note.txt", "ok")
        assert safe_io.read_text_no_follow(alias / "run" / "note.txt") == "ok"

        alias.unlink()
        alias.symlink_to(elsewhere, target_is_directory=True)
        with pytest.raises(OSError, match="symlinked directory"):
            safe_io.write_text_no_follow(alias / "note.txt", "redirected")
        assert _names(elsewhere) == []

    def test_a_directory_is_refused_as_a_file(self, box: Path) -> None:
        """Only regular files are read, written or replaced."""
        directory = box / "not-a-file"
        directory.mkdir()

        with pytest.raises(OSError, match="non-regular"):
            safe_io.read_text_no_follow(directory)
        with pytest.raises(IsADirectoryError):
            safe_io.write_text_no_follow(directory, "unsafe")
        with pytest.raises(OSError, match="non-regular"):
            safe_io.replace_text_no_follow(directory, "unsafe")
        assert _names(box) == ["not-a-file"]

    # ── reading ──

    def test_read_returns_utf8_text_and_enforces_the_byte_cap(self, box: Path) -> None:
        """The cap is in bytes, checked before the content is decoded."""
        path = box / "history.jsonl"
        path.write_bytes("héllo".encode())

        assert safe_io.read_text_no_follow(path) == "héllo"
        assert safe_io.read_text_no_follow(path, max_bytes=6) == "héllo"
        with pytest.raises(OSError, match="exceeds 5 bytes"):
            safe_io.read_text_no_follow(path, max_bytes=5)
        with pytest.raises(FileNotFoundError):
            safe_io.read_text_no_follow(box / "missing.txt")

    # ── one implementation, checkout and installed ──

    def test_the_script_uses_the_shared_helpers(self, mod: types.ModuleType) -> None:
        """check_models.py has no file helpers of its own."""
        assert mod._read_text_file is safe_io.read_text_no_follow
        assert mod._write_text_file is safe_io.write_text_no_follow
        assert mod._write_bytes_file is safe_io.write_bytes_no_follow
        assert mod._replace_text_file is safe_io.replace_text_no_follow

    @pytest.mark.subprocess
    def test_an_installed_copy_works_without_the_checkout_or_third_party_packages(
        self, box: Path
    ) -> None:
        """What the wheel ships runs on the standard library alone, away from the checkout.

        The wheel's contents are the modules and packages pyproject.toml
        declares; they are copied to an empty directory and exercised by an
        interpreter started with ``-I -S`` (no working directory, no
        ``PYTHONPATH``, no site-packages) from a directory outside the checkout.
        """
        src = Path(__file__).resolve().parent.parent
        declared = tomllib.loads((src / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
            "setuptools"
        ]
        assert "check_models_data" in declared["packages"]
        assert "tools" not in declared["packages"]
        site = box / "site"
        for package in declared["packages"]:
            shutil.copytree(
                src / package, site / package, ignore=shutil.ignore_patterns("__pycache__")
            )
        workdir = box / "elsewhere"
        workdir.mkdir()
        probe = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from pathlib import Path\n"
            "from check_models_data import safe_io\n"
            "assert Path(safe_io.__file__).is_relative_to(sys.argv[1]), safe_io.__file__\n"
            "target = Path('out') / 'note.txt'\n"
            "safe_io.replace_text_no_follow(target, 'first')\n"
            "safe_io.replace_text_no_follow(target, 'second')\n"
            "safe_io.write_text_no_follow(target, '\\nthird', append=True)\n"
            "print(safe_io.read_text_no_follow(target))\n"
            "print(sorted(p.name for p in Path('out').iterdir()))\n"
        )
        result = subprocess.run(  # noqa: S603 - this interpreter, fixed arguments
            [sys.executable, "-I", "-S", "-c", probe, str(site)],
            capture_output=True,
            text=True,
            check=False,
            cwd=workdir,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == "second\nthird\n['note.txt']\n"


# ── apply_exclusions ───────────────────────────────────────────────────────


class TestApplyExclusions:
    """Tests for apply_exclusions()."""

    def test_empty_exclusion_list(self, mod: types.ModuleType) -> None:
        """Empty exclusion list should return all models."""
        models = ["a", "b", "c"]
        result = mod.apply_exclusions(models, [], "test")
        assert result == ["a", "b", "c"]

    def test_excludes_matching_models(self, mod: types.ModuleType) -> None:
        """Matching models should be excluded."""
        models = ["model-a", "model-b", "model-c"]
        result = mod.apply_exclusions(models, ["model-b"], "test")
        assert result == ["model-a", "model-c"]

    def test_excludes_multiple(self, mod: types.ModuleType) -> None:
        """Multiple exclusions should all be applied."""
        models = ["a", "b", "c", "d"]
        result = mod.apply_exclusions(models, ["b", "d"], "test")
        assert result == ["a", "c"]

    def test_no_matches_returns_all(self, mod: types.ModuleType) -> None:
        """Non-matching exclusions should leave list intact."""
        models = ["a", "b"]
        result = mod.apply_exclusions(models, ["z"], "test")
        assert result == ["a", "b"]

    def test_preserves_order(self, mod: types.ModuleType) -> None:
        """Original order should be preserved after exclusion."""
        models = ["z", "a", "m"]
        result = mod.apply_exclusions(models, ["a"], "test")
        assert result == ["z", "m"]


class TestValidateAndWarnModelSelection:
    """Tests for validate_and_warn_model_selection()."""

    @staticmethod
    def _make_args(
        *,
        exclude: list[str] | None,
        models: list[str] | None,
        verbose: bool = False,
    ) -> argparse.Namespace:
        return _cli_args(exclude=exclude, models=models, verbose=verbose)

    def test_warns_when_excluded_model_is_not_cached(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Excluded models missing from cache should emit a warning."""
        args = self._make_args(exclude=["missing-model"], models=["selected-model"])

        with (
            patch.object(mod, "_all_cached_repo_ids", return_value=["cached-model"]),
            caplog.at_level(logging.WARNING, logger=mod.LOGGER_NAME),
        ):
            mod.validate_and_warn_model_selection(args)

        assert (
            "The following excluded models are not in the local cache and will have no effect: "
            "missing-model"
        ) in caplog.messages

    def test_does_not_warn_for_cached_exclusion_outside_selection(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Cached exclusions should not warn just because they are not in --models."""
        args = self._make_args(exclude=["cached-model"], models=["selected-model"])

        with (
            patch.object(mod, "_all_cached_repo_ids", return_value=["cached-model"]),
            caplog.at_level(logging.WARNING, logger=mod.LOGGER_NAME),
        ):
            mod.validate_and_warn_model_selection(args)

        assert not caplog.messages

    def test_dry_run_uses_real_selection_warnings(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Dry-run selection should warn exactly as an executable selection would."""
        args = self._make_args(exclude=["missing-model"], models=["selected-model"])

        with (
            patch.object(mod, "_all_cached_repo_ids", return_value=["selected-model"]),
            patch.object(mod, "_arch_precheck_for_model", return_value=(None, None, None)),
            caplog.at_level(logging.INFO, logger=mod.LOGGER_NAME),
        ):
            mod._handle_dry_run(
                args,
                "Describe this image.",
                mod.RunStartFacts(library_versions={}, system_info={}),
            )

        assert any(
            "missing-model" in message and "will have no effect" in message
            for message in caplog.messages
        )
        assert any("Would process 1 model(s)" in message for message in caplog.messages)

    def test_dry_run_warns_when_an_explicit_model_is_partially_cached(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A partially downloaded --models entry is announced, not silently fetched later."""
        args = self._make_args(exclude=[], models=["org/partial"])
        partial = mod.CachedModelEligibility(
            "org/partial", supported=False, reasons=("missing safetensors weights",)
        )

        with (
            patch.object(mod, "_all_cached_repo_ids", return_value=["org/partial"]),
            patch.object(mod, "get_cached_model_eligibility", return_value=(partial,)),
            patch.object(mod, "_arch_precheck_for_model", return_value=(None, None, None)),
            caplog.at_level(logging.INFO, logger=mod.LOGGER_NAME),
        ):
            mod._handle_dry_run(
                args,
                "Describe this image.",
                mod.RunStartFacts(library_versions={}, system_info={}),
            )

        assert any(
            "org/partial: its cached main revision fails the default-discovery layout check"
            in message
            and "missing safetensors weights" in message
            for message in caplog.messages
        )


# ── prepare_prompt ─────────────────────────────────────────────────────────


class TestPreparePrompt:
    """Tests for prepare_prompt()."""

    @pytest.mark.parametrize(
        ("cli", "expected"),
        [
            (
                [],
                "Lane: assisted | Prompt: built-in (metadata hints) | Assessment: metadata | Max tokens: 1000",
            ),
            (
                ["--eval-mode", "blind"],
                "Lane: blind | Prompt: built-in (no descriptive hints) | Assessment: metadata | Max tokens: 1000",
            ),
            (
                ["--eval-mode", "triage"],
                "Lane: triage | Prompt: brief caption (no hints) | Assessment: general | Max tokens: 200",
            ),
            (
                ["--prompt", "Caption."],
                "Lane: assisted | Prompt: custom (no automatic hints) | Assessment: general | Max tokens: 1000",
            ),
            (
                ["--eval-mode", "triage", "--prompt", "Caption."],
                "Lane: triage | Prompt: custom (no automatic hints) | Assessment: general | Max tokens: 200",
            ),
            (
                [
                    "--prompt",
                    "Metadata.",
                    "--assessment-profile",
                    "metadata",
                    "--max-tokens",
                    "350",
                ],
                "Lane: assisted | Prompt: custom (no automatic hints) | Assessment: metadata | Max tokens: 350",
            ),
            (
                ["--assessment-profile", "general"],
                "Lane: assisted | Prompt: built-in (metadata hints) | Assessment: general | Max tokens: 1000",
            ),
        ],
    )
    def test_resolved_configuration_is_logged(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
        cli: list[str],
        expected: str,
    ) -> None:
        """Log effective settings, not lane defaults or assumed hint exposure."""
        args = mod._build_cli_parser().parse_args(cli)
        metadata = {"description": "Reference hint"}
        with caplog.at_level(logging.INFO, logger=mod.LOGGER_NAME):
            mod._apply_eval_mode_defaults(args, metadata)
            prompt = mod.prepare_prompt(args, metadata)
        assert expected in caplog.messages
        if args.prompt:
            assert prompt == args.prompt

    @staticmethod
    def _make_args(
        prompt: str | None = None,
        *,
        eval_mode: str = "auto",
    ) -> argparse.Namespace:
        return _cli_args(prompt=prompt, eval_mode=eval_mode)

    def test_user_provided_prompt(self, mod: types.ModuleType) -> None:
        """User-provided prompt should be returned verbatim."""
        args = self._make_args(prompt="Describe this photo.")
        result = mod.prepare_prompt(args, {})
        assert result == "Describe this photo."

    def test_user_provided_prompt_is_logged(
        self, mod: types.ModuleType, caplog: pytest.LogCaptureFixture
    ) -> None:
        """User-provided prompt should be visible in the info log."""
        args = self._make_args(prompt="Describe this photo.")

        with caplog.at_level(logging.INFO, logger=mod.LOGGER_NAME):
            result = mod.prepare_prompt(args, {})

        assert result == "Describe this photo."
        assert "Using user-provided prompt from --prompt." in caplog.messages
        assert "User-provided prompt (--prompt): Describe this photo." in caplog.messages

    def test_generated_prompt_with_metadata(self, mod: types.ModuleType) -> None:
        """Generated prompt should incorporate metadata fields."""
        metadata = {
            "description": "Sunset over cliffs",
            "date": "2025-10-01",
            "time": "18:30",
            "gps": "51.0N, 0.9W",
        }
        args = self._make_args()
        result = mod.prepare_prompt(args, metadata)
        assert "Sunset over cliffs" in result
        assert "2025-10-01" in result
        assert "18:30" in result
        assert "51.0N, 0.9W" in result

    def test_generated_prompt_empty_metadata_uses_blind_cataloguing_prompt(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Auto mode should benchmark structured cataloguing without metadata leakage."""
        args = self._make_args()
        result = mod.prepare_prompt(args, {})
        assert "Return exactly these three sections" in result
        assert "Title:" in result
        assert "Keywords:" in result
        assert "metadata hints" not in result.casefold()
        assert "Context:" not in result

    def test_blind_prompt_keeps_camera_facts_and_withholds_descriptive_hints(
        self, mod: types.ModuleType
    ) -> None:
        """Blind lane states camera-recorded facts but never the descriptive hints."""
        args = self._make_args(eval_mode="blind")
        result = mod.prepare_prompt(
            args,
            {
                "title": "Private reference title",
                "description": "Private reference description",
                "keywords": "private, reference",
                "date": "2026-07-10",
                "gps": "51.5,-0.1",
            },
        )

        assert "Private reference" not in result
        assert "private, reference" not in result
        assert "Descriptive hints" not in result
        assert "- Capture date/time: 2026-07-10" in result
        assert "- GPS: 51.5,-0.1" in result
        assert "do not claim they are visible" in result

    def test_resolve_eval_mode_rejects_unsupported_values(self, mod: types.ModuleType) -> None:
        """Resolved report lanes should remain a closed, precisely typed set."""
        with pytest.raises(ValueError, match="Unsupported evaluation mode"):
            mod._resolve_eval_mode("experimental", None)

    def test_assisted_prompt_exposes_descriptive_metadata(self, mod: types.ModuleType) -> None:
        """Assisted lane should expose reference metadata for visual verification."""
        args = self._make_args(eval_mode="assisted")
        result = mod.prepare_prompt(
            args,
            {
                "title": "Brick storefront",
                "description": "Outdoor seating beside a pavement.",
                "keywords": "brick, storefront, seating",
            },
        )

        assert "Context: Descriptive hints:" in result
        assert "Title hint: Brick storefront" in result
        assert "Brick storefront" in result
        assert "Outdoor seating" in result

    def test_assisted_prompt_separates_authoritative_context_from_draft(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Assisted prompts should label factual context separately from draft text."""
        args = _cli_args(prompt=None, eval_mode="assisted")
        prompt = mod.prepare_prompt(
            args,
            {
                "title": "Deben Estuary at Woodbridge",
                "description": "Two boats on a river.",
                "keywords": "Deben Estuary, Woodbridge, boats, river",
                "date": "2026-07-04",
                "time": "19:10:04",
                "gps": "52.0,-1.0",
            },
        )

        assert "Authoritative context:" in prompt
        assert "Capture date/time: 2026-07-04 19:10:04" in prompt
        assert "Descriptive hints:" in prompt
        assert "Description hint: Two boats on a river." in prompt
        assert "Keyword hints: Deben Estuary, Woodbridge, boats, river" in prompt
        assert "hints may be incomplete or wrong" in prompt

    def test_assisted_prompt_does_not_duplicate_time_embedded_in_capture_date(
        self,
        mod: types.ModuleType,
    ) -> None:
        """The full localized EXIF datetime should appear once in assisted context."""
        prompt = mod.prepare_prompt(
            _cli_args(prompt=None, eval_mode="assisted"),
            {
                "date": "2026-07-25 18:33:16 UTC+01:00",
                "time": "18:33:16",
            },
        )

        assert "Capture date/time: 2026-07-25 18:33:16 UTC+01:00" in prompt
        assert prompt.count("18:33:16") == 1

    def test_assisted_prompt_does_not_promote_keyword_names_to_authoritative_context(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Arbitrary metadata keywords remain fallible draft text."""
        prompt = mod.prepare_prompt(
            _cli_args(prompt=None, eval_mode="assisted"),
            {"keywords": "Example Harbour, Sample Village, boats"},
        )

        assert "Authoritative context:" not in prompt
        assert "Keyword hints: Example Harbour, Sample Village, boats" in prompt


# ── compute_vocabulary_diversity ───────────────────────────────────────────


# ── compute_efficiency_metrics ─────────────────────────────────────────────


# ── detect_response_structure ──────────────────────────────────────────────


# ── compute_confidence_indicators ──────────────────────────────────────────


class TestConsoleContentWidth:
    """Logged content must fit beside the handler's per-line prefix."""

    @pytest.mark.parametrize(("shows_level", "prefix"), [(False, 11), (True, 20)])
    def test_content_width_leaves_room_for_the_log_prefix(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        *,
        shows_level: bool,
        prefix: int,
    ) -> None:
        """Regression: full-width rules wrapped, leaving an 11-char orphan on the next line."""
        monkeypatch.setenv("MLX_VLM_WIDTH", "150")
        monkeypatch.setattr(mod, "_console_shows_level", shows_level)
        assert mod._console_total_width(max_width=100) == 150  # explicit width is not clamped
        assert mod.get_terminal_width(max_width=100) == 150 - prefix

    def test_detected_terminal_width_is_clamped_before_the_prefix(
        self, mod: types.ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without an override the terminal is clamped to max_width, then the prefix comes off."""
        monkeypatch.delenv("MLX_VLM_WIDTH", raising=False)
        monkeypatch.setattr(mod, "_console_shows_level", False)
        monkeypatch.setattr(
            mod.shutil, "get_terminal_size", lambda **_kwargs: os.terminal_size((200, 24))
        )
        assert mod.get_terminal_width(max_width=100) == 89
        assert mod.get_terminal_width(min_width=95, max_width=100) == 95

    def test_headless_runs_use_the_full_width_not_a_narrow_fallback(
        self, mod: types.ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: background sweeps fell back to 100 columns and folded the comparison table."""
        monkeypatch.delenv("MLX_VLM_WIDTH", raising=False)
        monkeypatch.delenv("COLUMNS", raising=False)

        def _no_terminal(*, fallback: tuple[int, int]) -> os.terminal_size:
            return os.terminal_size(fallback)

        monkeypatch.setattr(mod.shutil, "get_terminal_size", _no_terminal)
        assert mod._console_total_width(max_width=120) == 120


class TestDisplayWidthUtilities:
    """Tests for display-width-aware terminal helpers."""

    def test_display_width_ignores_ansi_escape_sequences(self, mod: types.ModuleType) -> None:
        """ANSI color wrappers should not count toward rendered width."""
        colored = "\033[91mabc\033[0m"
        assert mod._display_width(colored) == 3

    def test_display_align_targets_display_width(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Display alignment should honor display width even with wide glyphs."""
        wide_char = "界"
        padded = mod._display_align(wide_char, 4, alignment="left")
        centered = mod._display_align(wide_char, 5, alignment="center")
        assert mod._display_width(padded) == 4
        assert mod._display_width(centered) == 5

    def test_display_width_counts_wide_glyphs_as_two_columns(self, mod: types.ModuleType) -> None:
        """A full-width glyph occupies two terminal cells (rich.cells.cell_len)."""
        assert mod._display_width("界") == 2


# ── QualityThresholds.from_config (YAML schema validation) ────────────────


class TestQualityThresholdsFromConfig:
    """Tests for QualityThresholds.from_config() including unknown key warnings."""

    def test_valid_config(self, mod: types.ModuleType) -> None:
        """Valid config should set the specified threshold."""
        expected_ratio = 0.9
        config = {"thresholds": {"repetition_ratio": expected_ratio}}
        qt = mod.QualityThresholds.from_config(config)
        assert qt.repetition_ratio == expected_ratio

    def test_unknown_threshold_key_warns(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Unknown threshold key should emit a warning."""
        config = {
            "thresholds": {"repetition_ration": 0.9, "repetition_ratio": 0.5},
        }
        with caplog.at_level(logging.WARNING):
            qt = mod.QualityThresholds.from_config(config)
        assert "repetition_ration" in caplog.text
        # The valid key should still be applied
        expected_ratio = 0.5
        assert qt.repetition_ratio == expected_ratio

    def test_unknown_top_level_section_warns(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Unknown top-level config section should emit a warning."""
        config: dict[str, object] = {"thresholds": {}, "extra_section": {}}
        with caplog.at_level(logging.WARNING):
            mod.QualityThresholds.from_config(config)
        assert "extra_section" in caplog.text

    def test_empty_config(self, mod: types.ModuleType) -> None:
        """Empty config should use all defaults."""
        config: dict[str, object] = {}
        qt = mod.QualityThresholds.from_config(config)
        # Should use all defaults
        default_ratio = 0.9
        assert qt.repetition_ratio == default_ratio

    def test_python_defaults_match_packaged_yaml_thresholds(self, mod: types.ModuleType) -> None:
        """Fallback dataclass thresholds should not drift from packaged YAML defaults."""
        config_path = (
            Path(__file__).resolve().parents[1] / "check_models_data" / "quality_config.yaml"
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        configured = mod.QualityThresholds.from_config({"thresholds": config["thresholds"]})
        fallback = mod.QualityThresholds()

        for field in fields(fallback):
            assert getattr(fallback, field.name) == getattr(configured, field.name), field.name

    def test_non_mapping_threshold_section_raises(self, mod: types.ModuleType) -> None:
        """Non-mapping threshold sections should fail with a clear schema error."""
        config: dict[str, object] = {"thresholds": []}

        with pytest.raises(TypeError, match="thresholds section must be a mapping"):
            mod.QualityThresholds.from_config(config)

    def test_invalid_threshold_bounds_raise(self, mod: types.ModuleType) -> None:
        """Inverted threshold bounds should fail fast instead of weakening checks."""
        config = {
            "thresholds": {"min_phrase_repetitions": 9, "max_phrase_repetitions": 4},
        }

        with pytest.raises(ValueError, match="invalid phrase repetitions bounds"):
            mod.QualityThresholds.from_config(config)


# ── load_quality_config ───────────────────────────────────────────────────


class TestLoadQualityConfig:
    """Tests for load_quality_config()."""

    def test_nonexistent_path_warns(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Non-existent config path should warn."""
        with caplog.at_level(logging.WARNING):
            mod.load_quality_config(Path("/nonexistent/quality_config.yaml"))
        assert "not found" in caplog.text

    def test_valid_yaml_loads(self, mod: types.ModuleType, tmp_path: Path) -> None:
        """Valid YAML config should update thresholds."""
        yaml_content = "thresholds:\n  repetition_ratio: 0.95\n"
        config_file = tmp_path / "quality_config.yaml"
        config_file.write_text(yaml_content)
        original_quality = mod.QUALITY
        try:
            mod.load_quality_config(config_file)
            expected_ratio = 0.95
            assert mod.QUALITY.repetition_ratio == expected_ratio
        finally:
            cast("Any", mod).QUALITY = original_quality

    def test_invalid_yaml_warns(
        self,
        mod: types.ModuleType,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Invalid YAML should warn instead of crashing."""
        config_file = tmp_path / "quality_config.yaml"
        config_file.write_text("{{{{invalid yaml")
        with caplog.at_level(logging.WARNING):
            mod.load_quality_config(config_file)
        assert "Failed to load" in caplog.text

    def test_symlinked_config_is_refused_and_defaults_kept(
        self,
        mod: types.ModuleType,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A config path that is a symlink is not followed; thresholds stay unchanged."""
        original_ratio = mod.QUALITY.repetition_ratio
        target = tmp_path / "real.yaml"
        target.write_text("thresholds:\n  repetition_ratio: 0.5\n", encoding="utf-8")
        link = tmp_path / "quality_config.yaml"
        link.symlink_to(target)

        with caplog.at_level(logging.WARNING):
            mod.load_quality_config(link)

        assert "Refusing to follow symlink" in caplog.text
        assert mod.QUALITY.repetition_ratio == original_ratio

    def test_non_mapping_yaml_warns(
        self,
        mod: types.ModuleType,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Non-mapping YAML content should warn instead of crashing."""
        config_file = tmp_path / "quality_config.yaml"
        config_file.write_text("- unexpected\n- list\n", encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            mod.load_quality_config(config_file)

        assert "top-level document must be a mapping" in caplog.text

    def test_invalid_threshold_config_warns_and_preserves_defaults(
        self,
        mod: types.ModuleType,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Invalid threshold bounds should warn and leave the existing config intact."""
        original_ratio = mod.QUALITY.repetition_ratio
        config_file = tmp_path / "quality_config.yaml"
        config_file.write_text(
            "thresholds:\n  min_phrase_repetitions: 8\n  max_phrase_repetitions: 3\n",
            encoding="utf-8",
        )

        with caplog.at_level(logging.WARNING):
            mod.load_quality_config(config_file)

        assert "Failed to load" in caplog.text
        assert mod.QUALITY.repetition_ratio == original_ratio

    def test_default_load_uses_packaged_resource(
        self,
        mod: types.ModuleType,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Default loading should use the packaged config resource."""
        packaged_config = tmp_path / "quality_config.yaml"
        packaged_config.write_text(
            "thresholds:\n  repetition_ratio: 0.91\n",
            encoding="utf-8",
        )
        original_quality = mod.QUALITY

        def fake_files(package: str) -> Path:
            assert package == "check_models_data"
            return tmp_path

        monkeypatch.setattr(mod, "files", fake_files)
        monkeypatch.setattr(mod, "as_file", contextlib.nullcontext)

        try:
            mod.load_quality_config()
            assert mod.QUALITY.repetition_ratio == 0.91
        finally:
            cast("Any", mod).QUALITY = original_quality


class TestSystemProfilerParsing:
    """Tests for typed normalization of macOS system_profiler JSON output."""

    def test_get_device_info_filters_non_mapping_entries(self, mod: types.ModuleType) -> None:
        """Only mapping entries should survive normalization of system_profiler lists."""
        payload = json.dumps(
            {
                "SPDisplaysDataType": [
                    {"sppci_model": "Apple M4", "sppci_cores": 10},
                    "skip-me",
                    5,
                ],
                "SPAudioDataType": [{"_name": "MacBook Speakers"}],
                "_ignored": "scalar",
            }
        )

        mod.get_device_info.cache_clear()
        with (
            patch.object(mod.platform, "system", return_value="Darwin"),
            patch.object(mod.subprocess, "check_output", return_value=payload),
        ):
            info = mod.get_device_info()
        mod.get_device_info.cache_clear()

        assert info == {
            "SPDisplaysDataType": [{"sppci_model": "Apple M4", "sppci_cores": 10}],
            "SPAudioDataType": [{"_name": "MacBook Speakers"}],
        }

    def test_get_device_info_is_cached(self, mod: types.ModuleType) -> None:
        """Repeated device-info reads should reuse the cached system_profiler payload."""
        payload = json.dumps({"SPDisplaysDataType": [{"sppci_model": "Apple M4"}]})

        mod.get_device_info.cache_clear()
        with (
            patch.object(mod.platform, "system", return_value="Darwin"),
            patch.object(mod.subprocess, "check_output", return_value=payload) as check_output,
        ):
            first = mod.get_device_info()
            second = mod.get_device_info()
        mod.get_device_info.cache_clear()

        assert first == second
        assert check_output.call_count == 1

    def test_get_system_info_uses_first_string_gpu_name(self, mod: types.ModuleType) -> None:
        """GPU info should come from the first usable string field in display data."""
        payload = json.dumps(
            {
                "SPDisplaysDataType": [
                    {"sppci_model": "Apple M4 Max", "_name": "Fallback Name"},
                ]
            }
        )

        mod.get_device_info.cache_clear()
        mod.get_system_info.cache_clear()
        with (
            patch.object(mod.platform, "system", return_value="Darwin"),
            patch.object(mod.platform, "machine", return_value="arm64"),
            patch.object(mod.subprocess, "check_output", return_value=payload),
        ):
            arch, gpu_info = mod.get_system_info()
        mod.get_device_info.cache_clear()
        mod.get_system_info.cache_clear()

        assert arch == "arm64"
        assert gpu_info == "Apple M4 Max"


class TestHardwareFacts:
    """Tests for dependency-free MLX and macOS hardware fact collection."""

    def test_get_mlx_device_info_normalizes_and_caches(
        self,
        mod: types.ModuleType,
    ) -> None:
        """The report-facing MLX subset should be validated and cached."""
        runtime = MagicMock()
        runtime.device_info.return_value = {
            "device_name": " Apple M5 Max ",
            "architecture": " applegpu_g17s ",
            "memory_size": 128 * 1024**3,
            "max_recommended_working_set_size": 96 * 1024**3,
            "max_buffer_length": 86_586_540_032,
            "resource_limit": 499_000,
            "ignored": "value",
        }
        mod._get_mlx_device_info.cache_clear()
        with patch.object(mod, "mx", runtime):
            first = mod._get_mlx_device_info()
            second = mod._get_mlx_device_info()
        mod._get_mlx_device_info.cache_clear()

        assert (
            first
            == second
            == {
                "device_name": "Apple M5 Max",
                "architecture": "applegpu_g17s",
                "memory_size": 128 * 1024**3,
                "max_recommended_working_set_size": 96 * 1024**3,
                "max_buffer_length": 86_586_540_032,
                "resource_limit": 499_000,
            }
        )
        runtime.device_info.assert_called_once_with()

    def test_memory_limit_facts_name_each_limit_in_decimal_gb(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Allocator caps, the MLX memory limit and the wired limit are recorded as facts."""
        runtime = MagicMock()
        runtime.get_memory_limit.return_value = 131_000_000_000
        monkeypatch.setattr(mod, "mx", runtime)
        monkeypatch.setattr(mod, "_get_macos_sysctl_value", lambda _name: "0")
        facts = mod._get_memory_limit_facts(
            {"max_buffer_length": 86_586_540_032, "resource_limit": 499_000}
        )
        assert facts == {
            "Max Metal Buffer": "86.6 GB",
            "Metal Buffer-Count Limit": "499,000 buffers",
            "MLX Memory Limit": "131 GB",
            "GPU Wired Limit": "macOS default (iogpu.wired_limit_mb=0)",
        }
        monkeypatch.setattr(mod, "_get_macos_sysctl_value", lambda _name: "100000")
        assert mod._get_memory_limit_facts({})["GPU Wired Limit"].endswith("(iogpu.wired_limit_mb)")

    def test_loaded_weight_size_comes_from_get_array_buffer_size(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """mx.get_array_buffer_size counts the weights once; failures read as unavailable."""
        runtime = MagicMock()
        runtime.get_array_buffer_size.return_value = 5_400_000_000
        monkeypatch.setattr(mod, "mx", runtime)
        model = MagicMock()
        assert mod._sample_model_weight_buffer_gb(model) == pytest.approx(5.4)
        runtime.get_array_buffer_size.assert_called_once_with(model.parameters.return_value)
        runtime.get_array_buffer_size.side_effect = RuntimeError("no arrays")
        assert mod._sample_model_weight_buffer_gb(model) is None
        assert mod._sample_model_weight_buffer_gb(object()) is None
        monkeypatch.setattr(mod, "mx", object())
        assert mod._sample_model_weight_buffer_gb(model) is None

    def test_loaded_weight_size_ignores_lazy_private_arrays(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Unevaluated derived arrays beside the weights neither fail nor get evaluated.

        Regression: measuring the whole module tree raised "Arrays must be
        evaluated before querying buffer size" for a rotary cache that upstream
        load never evaluates, and logged a traceback for every model.
        """

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(4, 4, bias=False)
                self._inv_freq = mx.arange(8) * 2  # derived, evaluated on first use

        model = _Model()
        mx.eval(model.parameters())  # what upstream load does when not lazy
        caplog.set_level(logging.DEBUG, logger=mod.LOGGER_NAME)

        assert mod._sample_model_weight_buffer_gb(model) is not None
        assert not any(record.exc_info for record in caplog.records)

        lazy_model = _Model()  # --lazy: the weights themselves are unevaluated
        assert mod._sample_model_weight_buffer_gb(lazy_model) is None
        assert not any(record.exc_info for record in caplog.records)

    @pytest.mark.parametrize(
        ("message", "limit"),
        [
            (
                (
                    "[metal::malloc] Attempting to allocate 9 bytes which is greater than the "
                    "maximum allowed buffer size of 8 bytes."
                ),
                "maximum Metal buffer size",
            ),
            ("[metal::malloc] Resource limit (499000) exceeded.", "buffer-count limit"),
            ("[malloc] Unable to allocate 123 bytes.", "memory exhausted"),
            ("shape mismatch", None),
        ],
    )
    def test_allocation_failures_name_the_limit_mlx_reported(
        self, mod: types.ModuleType, message: str, limit: str | None
    ) -> None:
        """Regression: every "metal::malloc" read as out-of-memory, buffer-count cap included."""
        named = mod._metal_allocation_limit(message)
        assert (named is None) if limit is None else (limit in named)

    @pytest.mark.parametrize(
        "payload",
        [
            {"memory_size": True},
            {"memory_size": 0},
            {"memory_size": -1},
            {"memory_size": "128 GB"},
            {"device_name": "  ", "architecture": 17},
        ],
    )
    def test_get_mlx_device_info_rejects_invalid_values(
        self,
        mod: types.ModuleType,
        payload: dict[str, object],
    ) -> None:
        """Invalid MLX values should never become report facts."""
        runtime = MagicMock()
        runtime.device_info.return_value = payload
        mod._get_mlx_device_info.cache_clear()
        with patch.object(mod, "mx", runtime):
            assert mod._get_mlx_device_info() == {}
        mod._get_mlx_device_info.cache_clear()

    def test_get_mlx_device_info_handles_missing_and_errored_runtime(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Missing or errored MLX probes should return an empty fact set."""
        mod._get_mlx_device_info.cache_clear()
        with patch.object(mod, "mx", None):
            assert mod._get_mlx_device_info() == {}
        mod._get_mlx_device_info.cache_clear()

        runtime = MagicMock()
        runtime.device_info.side_effect = RuntimeError("Metal unavailable")
        with patch.object(mod, "mx", runtime):
            assert mod._get_mlx_device_info() == {}
        mod._get_mlx_device_info.cache_clear()

    def test_get_total_memory_bytes_prefers_psutil(self, mod: types.ModuleType) -> None:
        """The established psutil total remains the primary memory source."""
        fake_psutil = MagicMock()
        fake_psutil.virtual_memory.return_value.total = 64 * 1024**3
        with (
            patch.object(mod, "psutil", fake_psutil),
            patch.object(mod, "_get_macos_sysctl_value") as sysctl_value,
            patch.object(mod, "_get_mlx_device_info") as mlx_info,
        ):
            assert mod._get_total_memory_bytes() == 64 * 1024**3
        sysctl_value.assert_not_called()
        mlx_info.assert_not_called()

    def test_get_total_memory_bytes_uses_sysctl_without_psutil(
        self,
        mod: types.ModuleType,
    ) -> None:
        """A valid macOS hw.memsize value should fill the optional-dependency gap."""
        with (
            patch.object(mod, "psutil", None),
            patch.object(mod, "_get_macos_sysctl_value", return_value=str(48 * 1024**3)),
            patch.object(mod, "_get_mlx_device_info") as mlx_info,
        ):
            assert mod._get_total_memory_bytes() == 48 * 1024**3
        mlx_info.assert_not_called()

    def test_get_total_memory_bytes_falls_back_from_sysctl_to_mlx(
        self,
        mod: types.ModuleType,
    ) -> None:
        """MLX memory should be used after unavailable sysctl data."""
        with (
            patch.object(mod, "psutil", None),
            patch.object(mod, "_get_macos_sysctl_value", return_value=None),
            patch.object(
                mod,
                "_get_mlx_device_info",
                return_value={"memory_size": 32 * 1024**3},
            ),
        ):
            assert mod._get_total_memory_bytes() == 32 * 1024**3

    def test_get_total_memory_bytes_returns_none_without_valid_source(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Failed probes must not turn into a guessed memory amount."""
        with (
            patch.object(mod, "psutil", None),
            patch.object(mod, "_get_macos_sysctl_value", return_value="not-an-int"),
            patch.object(mod, "_get_mlx_device_info", return_value={}),
        ):
            assert mod._get_total_memory_bytes() is None

    def test_get_recommended_working_set_bytes_requires_positive_mlx_value(
        self,
        mod: types.ModuleType,
    ) -> None:
        """The working-set ceiling should come only from normalized MLX facts."""
        with patch.object(
            mod,
            "_get_mlx_device_info",
            return_value={"max_recommended_working_set_size": 24 * 1024**3},
        ):
            assert mod._get_recommended_working_set_bytes() == 24 * 1024**3
        with patch.object(mod, "_get_mlx_device_info", return_value={}):
            assert mod._get_recommended_working_set_bytes() is None

    def test_get_system_characteristics_surfaces_mlx_hardware_facts(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Human system information should include every normalized MLX fact."""
        with (
            patch.object(mod.platform, "system", return_value="Darwin"),
            patch.object(mod.platform, "machine", return_value="arm64"),
            patch.object(mod, "_get_macos_toolchain_info", return_value={}),
            patch.object(mod, "get_system_info", return_value=("arm64", None)),
            patch.object(mod, "_get_apple_silicon_info", return_value={}),
            patch.object(
                mod,
                "_get_macos_sysctl_value",
                side_effect=lambda name: (
                    "Apple M5 Max" if name == "machdep.cpu.brand_string" else None
                ),
            ),
            patch.object(mod, "_get_total_memory_bytes", return_value=128 * 1024**3),
            patch.object(
                mod,
                "_get_mlx_device_info",
                return_value={
                    "device_name": "Apple M5 Max",
                    "architecture": "applegpu_g17s",
                    "max_recommended_working_set_size": 96 * 1024**3,
                },
            ),
            patch.object(mod, "_get_mlx_backend_artifact_info", return_value={}),
            patch.object(mod, "_probe_fused_attention", return_value={"status": "ok"}),
            patch.object(mod, "psutil", None),
        ):
            info = mod.get_system_characteristics()

        assert info["GPU/Chip"] == "Apple M5 Max"
        assert info["MLX Device"] == "Apple M5 Max"
        assert info["GPU Architecture"] == "applegpu_g17s"
        assert info["RAM"] == "128.0 GB"
        # Decimal GB like peak memory (96 GiB), while RAM keeps Apple's binary "128 GB".
        assert info["Recommended Working Set"] == "103 GB"
        assert info["Fused Attention"] == "Available"

    @pytest.mark.parametrize(
        ("profiler_name", "sysctl_name", "mlx_name", "expected"),
        [
            ("Apple M4 Max", "Apple M5 Max", "MLX Device", "Apple M4 Max"),
            (None, "Apple M5 Max", "MLX Device", "Apple M5 Max"),
            (None, None, "MLX Device", "MLX Device"),
        ],
    )
    def test_get_system_characteristics_chip_fallback_order(
        self,
        mod: types.ModuleType,
        profiler_name: str | None,
        sysctl_name: str | None,
        mlx_name: str,
        expected: str,
    ) -> None:
        """Chip identity should retain profiler priority and degrade gracefully."""
        with (
            patch.object(mod.platform, "system", return_value="Darwin"),
            patch.object(mod, "_get_macos_toolchain_info", return_value={}),
            patch.object(mod, "get_system_info", return_value=("arm64", profiler_name)),
            patch.object(mod, "_get_apple_silicon_info", return_value={}),
            patch.object(mod, "_get_macos_sysctl_value", return_value=sysctl_name),
            patch.object(mod, "_get_total_memory_bytes", return_value=None),
            patch.object(
                mod,
                "_get_mlx_device_info",
                return_value={"device_name": mlx_name},
            ),
            patch.object(mod, "_get_mlx_backend_artifact_info", return_value={}),
            patch.object(
                mod,
                "_probe_fused_attention",
                return_value={"status": "unavailable"},
            ),
            patch.object(mod, "psutil", None),
        ):
            info = mod.get_system_characteristics()

        assert info["GPU/Chip"] == expected

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            ("ok", "Available"),
            ("unavailable", "Unavailable"),
            ("errored", "Error"),
            ("timed_out", "Timed out"),
        ],
    )
    def test_get_system_characteristics_maps_fused_attention_state(
        self,
        mod: types.ModuleType,
        status: str,
        expected: str,
    ) -> None:
        """Human capability state should map from the shared structured probe."""
        with (
            patch.object(mod.platform, "system", return_value="Other"),
            patch.object(mod, "get_system_info", return_value=("arm64", None)),
            patch.object(mod, "_get_apple_silicon_info", return_value={}),
            patch.object(mod, "_get_total_memory_bytes", return_value=None),
            patch.object(mod, "_get_mlx_device_info", return_value={}),
            patch.object(mod, "_get_mlx_backend_artifact_info", return_value={}),
            patch.object(mod, "_probe_fused_attention", return_value={"status": status}),
            patch.object(mod, "psutil", None),
        ):
            info = mod.get_system_characteristics()

        assert info["Fused Attention"] == expected


@pytest.mark.parametrize(
    ("peak_gb", "working_set_bytes", "expected"),
    [
        (18.2, 96 * 1024**3, pytest.approx(17.6563238104)),
        (120.0, 96 * 1024**3, pytest.approx(116.4153218269)),
        (0.0, 96 * 1024**3, 0.0),
        (None, 96 * 1024**3, None),
        (float("nan"), 96 * 1024**3, None),
        (1.0, None, None),
        (1.0, 0, None),
        (-1.0, 96 * 1024**3, None),
    ],
)
def test_peak_memory_working_set_pct(
    mod: types.ModuleType,
    peak_gb: float | None,
    working_set_bytes: int | None,
    expected: object,
) -> None:
    """Working-set context should use MLX's decimal-GB allocator convention."""
    assert mod._peak_memory_working_set_pct(peak_gb, working_set_bytes) == expected


class TestPreflightDependencyDiagnostics:
    """Tests for upstream version-floor and source-pattern diagnostics."""

    def test_is_version_at_least_handles_dev_builds(self, mod: types.ModuleType) -> None:
        """Dev build strings should compare correctly against floor versions."""
        assert mod._is_version_at_least("0.30.7.dev20260214+c184262d", "0.30.4")
        assert mod._is_version_at_least("5.7.0+local", "5.7.0")
        assert not mod._is_version_at_least("5.7.0rc1", "5.7.0")
        # An unparseable installed version can never be shown to satisfy a floor.
        assert not mod._is_version_at_least("not-a-version", "1.0")

    def test_collect_upstream_requirements_tracks_strictest_floor(
        self,
        mod: types.ModuleType,
    ) -> None:
        """When multiple stacks are installed, stricter floor should win."""
        requirements = mod._collect_upstream_requirements(
            {
                "mlx-vlm": "0.4.1",
                "mlx": "0.31.1",
                "transformers": "5.4.0",
                "huggingface-hub": "1.10.1",
            },
        )
        # The project floor (0.32.1, first wheel with mlx/core/*.pyi) is now
        # stricter than upstream mlx-vlm's own mlx minimum.
        assert requirements["mlx"][0] == mod.PROJECT_RUNTIME_STACK_MINIMUMS["mlx"]
        assert requirements["mlx-vlm"][0] == mod.PROJECT_RUNTIME_STACK_MINIMUMS["mlx-vlm"]
        assert requirements["transformers"][0] == mod.PROJECT_MIN_TRANSFORMERS_VERSION
        assert (
            requirements["huggingface-hub"][0]
            == mod.PROJECT_RUNTIME_STACK_MINIMUMS["huggingface-hub"]
        )

    def test_detect_upstream_version_issues_reports_below_floor(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Installed versions below upstream floors should be surfaced."""
        issues = mod._detect_upstream_version_issues(
            {
                "mlx-vlm": "0.4.1",
                "mlx": "0.29.9",
                "transformers": "5.3.9",
                "huggingface-hub": "1.9.9",
            },
        )
        assert any(
            "mlx==0.29.9" in issue and mod.PROJECT_RUNTIME_STACK_MINIMUMS["mlx"] in issue
            for issue in issues
        )
        assert any(
            "mlx-vlm==0.4.1" in issue and mod.PROJECT_RUNTIME_STACK_MINIMUMS["mlx-vlm"] in issue
            for issue in issues
        )
        assert any("transformers==5.3.9" in issue and "5.14.0" in issue for issue in issues)
        assert any("huggingface-hub==1.9.9" in issue and "1.10.1" in issue for issue in issues)

    def test_detect_upstream_version_issues_accepts_transformers_without_upper_cap(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Transformers releases above 5.12 should be accepted after the MLX fix."""
        issues = mod._detect_upstream_version_issues(
            {
                "mlx-vlm": "0.6.16",
                "mlx": "0.32.3",
                "mlx-audio": "0.4.3",
                "transformers": "5.15.0",
                "huggingface-hub": "1.10.1",
            },
        )

        assert issues == []

    def test_get_callable_contract_issues_reports_keyword_drift(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Callable contract helper should flag missing keyword params we rely on."""

        def _fake_generate(model: object, processor: object, prompt: str) -> object:
            return (model, processor, prompt)

        issues = mod._get_callable_contract_issues(
            qualified_name="mlx_vlm.generate.stream_generate",
            symbol_value=_fake_generate,
            required_keyword_params=("model", "processor", "prompt", "verbose", "temperature"),
        )

        assert issues == [
            "mlx_vlm.generate.stream_generate is missing required keyword parameter(s): verbose, temperature.",
        ]

    def test_var_keyword_acceptance_is_not_upstream_consumption(
        self,
        mod: types.ModuleType,
    ) -> None:
        """A keyword reaching only **kwargs must be declared in upstream's contract."""

        def _fake_stream(model: object, prompt: str, **kwargs: object) -> object:
            return (model, prompt, kwargs)

        issues = mod._get_callable_contract_issues(
            qualified_name="mlx_vlm.generate.stream_generate",
            symbol_value=_fake_stream,
            required_keyword_params=("model", "prompt", "temperature", "retired_flag"),
            declared_keywords=frozenset({"model", "prompt", "temperature"}),
        )
        assert len(issues) == 1
        assert "retired_flag only through **kwargs" in issues[0]
        # Without an upstream contract to consult, **kwargs acceptance stands.
        assert (
            mod._get_callable_contract_issues(
                qualified_name="mlx_vlm.generate.stream_generate",
                symbol_value=_fake_stream,
                required_keyword_params=("temperature", "retired_flag"),
            )
            == []
        )

    def test_generate_contract_never_imports_mlx_vlm_after_an_unsafe_probe(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed import probe leaves placeholders bound; the contract check must not import.

        Regression: the keyword-contract helper imported mlx_vlm.generate.types
        even when the probe had marked the mlx-vlm import unsafe.
        """
        monkeypatch.setattr(mod, "stream_generate", mod._raise_mlx_vlm_missing)
        attempted: list[str] = []
        real_import = builtins.__import__

        def _recording_import(
            name: str,
            globals_: Mapping[str, object] | None = None,
            locals_: Mapping[str, object] | None = None,
            fromlist: Sequence[str] | None = (),
            level: int = 0,
        ) -> types.ModuleType:
            if name.startswith("mlx_vlm"):
                attempted.append(name)
            return real_import(name, globals_, locals_, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _recording_import)
        assert mod._upstream_generate_kwarg_names() is None
        mod._detect_runtime_api_drift_issues()
        assert attempted == []

    def test_every_sent_generation_keyword_is_declared_upstream(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Installed mlx-vlm's GenerateKwargs declares every keyword the harness sends."""
        declared = mod._upstream_generate_kwarg_names()
        if declared is None:
            pytest.skip("installed mlx-vlm predates mlx_vlm.generate.types")
        assert set(mod._SENT_GENERATE_KEYWORDS) <= declared

    def test_import_probe_excerpt_preserves_actionable_import_error_tail(
        self,
        mod: types.ModuleType,
    ) -> None:
        """Import probe summaries should keep the terminal ImportError visible."""
        probe_output = """
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import mlx_vlm
  File "/Users/jrp/Documents/AI/mlx/mlx-vlm/mlx_vlm/__init__.py", line 6, in <module>
    from .convert import convert
  File "/Users/jrp/Documents/AI/mlx/mlx-vlm/mlx_vlm/convert.py", line 11, in <module>
    from .utils import load
  File "/Users/jrp/Documents/AI/mlx/mlx-vlm/mlx_vlm/utils.py", line 21, in <module>
    from transformers import AutoProcessor
  File "/Users/jrp/miniconda3/envs/mlx-vlm/lib/python3.13/site-packages/transformers/utils/versions.py", line 43, in _compare_versions
    raise ImportError(
ImportError: tokenizers>=0.22.0,<=0.23.0 is required for a normal functioning of this module, but found tokenizers==0.23.1.
Try: `pip install transformers -U` or `pip install -e '.[dev]'` if you're working with git main
"""

        excerpt = mod._format_import_probe_output_excerpt(
            probe_output,
            max_output_excerpt_chars=220,
        )

        assert "Traceback (most recent call last)" in excerpt
        assert "..." in excerpt
        assert "ImportError: tokenizers>=0.22.0,<=0.23.0 is required" in excerpt
        assert "found tokenizers==0.23.1" in excerpt

    def test_runtime_api_drift_groups_missing_mlx_vlm_placeholders(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed mlx-vlm import should be one preflight issue, not four symbol warnings."""
        dependency_message = (
            "Core dependency initialization failed: mlx-vlm could not be imported safely. "
            "Import probe exited with code 1. Probe output: Traceback (most recent call last): "
            "ImportError: tokenizers>=0.22.0,<=0.23.0 is required, but found tokenizers==0.23.1."
        )
        monkeypatch.setitem(mod.MISSING_DEPENDENCIES, "mlx-vlm", dependency_message)
        for symbol_name in ("load", "apply_chat_template", "stream_generate", "load_image"):
            monkeypatch.setattr(mod, symbol_name, mod._raise_mlx_vlm_missing)

        issues = mod._detect_runtime_api_drift_issues()

        assert issues == (
            (
                "mlx-vlm import unavailable; affected API surfaces: "
                "mlx_vlm.utils.load, mlx_vlm.prompt_utils.apply_chat_template, "
                "mlx_vlm.generate.stream_generate, mlx_vlm.utils.load_image. "
                f"Root cause: {dependency_message}"
            ),
        )
        assert "missing-dependency placeholder" not in issues[0]

    def test_missing_runtime_dependency_raises_its_own_error_type(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """main() tells this failure from other RuntimeErrors by type, not by message text."""
        monkeypatch.setattr(mod, "MISSING_DEPENDENCIES", {"mlx-vlm": "import failed"})

        with pytest.raises(mod.MissingRuntimeDependenciesError, match="mlx-vlm"):
            mod._raise_for_missing_runtime_dependencies()

        assert issubclass(mod.MissingRuntimeDependenciesError, RuntimeError)

    def test_runtime_api_drift_reports_a_moved_generation_config_key_list(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The sampling keys come from mlx-vlm; losing that import is drift, not silence."""
        monkeypatch.setattr(mod, "upstream_generation_config_keys_imported", False)
        issues = mod._detect_runtime_api_drift_issues()
        assert any(
            "GENERATION_CONFIG_DEFAULT_KEYS is missing" in issue and "temperature" in issue
            for issue in issues
        )
        monkeypatch.setattr(mod, "upstream_generation_config_keys_imported", True)
        assert not any(
            "GENERATION_CONFIG" in issue for issue in mod._detect_runtime_api_drift_issues()
        )

    def test_get_generation_result_contract_issues_reports_missing_fields(
        self,
        mod: types.ModuleType,
    ) -> None:
        """GenerationResult shape checks should surface missing upstream fields clearly."""

        @dataclass
        class _IncompleteGenerationResult:
            text: str = ""
            prompt_tokens: int = 0

        issues = mod._get_generation_result_contract_issues(_IncompleteGenerationResult)

        assert len(issues) == 1
        assert "generation_tokens" in issues[0]
        assert "total_tokens" in issues[0]
        assert "prompt_tps" in issues[0]

    def test_validate_model_artifact_layout_demotes_legacy_snapshot_notes(
        self,
        mod: types.ModuleType,
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
    ) -> None:
        """Legacy snapshot-layout notes should stay out of warning-level logs."""
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")

        with caplog.at_level(logging.DEBUG, logger=mod.LOGGER_NAME):
            mod._validate_model_artifact_layout(
                model_identifier="org/model",
                snapshot_path=tmp_path,
                tokenizer=object(),
            )

        assert (
            "Legacy snapshot note for org/model: tokenizer artifacts missing from snapshot"
            in caplog.text
        )
        assert (
            "Legacy snapshot note for org/model: processor config missing from snapshot"
            in caplog.text
        )
        assert "snapshot missing config.json" not in caplog.text
        assert "loaded processor has no image_processor" not in caplog.text
        assert not any(record.levelno >= logging.WARNING for record in caplog.records)


class TestSnapshotNotes:
    """Legacy file-layout facts are recorded as neutral per-model evidence."""

    def test_layout_validator_returns_missing_artifact_notes(
        self, mod: types.ModuleType, tmp_path: Path
    ) -> None:
        """A snapshot lacking processor config yields a note (and no exception)."""
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir()
        (snapshot / "config.json").write_text("{}")
        (snapshot / "tokenizer_config.json").write_text("{}")

        notes = mod._validate_model_artifact_layout(
            model_identifier="org/legacy",
            snapshot_path=snapshot,
            tokenizer=object(),  # any non-None tokenizer enables the tokenizer check
        )

        expected = (
            "processor config missing from snapshot "
            "(preprocessor_config.json, processor_config.json)"
        )
        assert notes == (expected,)

    def test_layout_validator_reports_tokenizer_and_processor_gaps(
        self, mod: types.ModuleType, tmp_path: Path
    ) -> None:
        """Both artifact families are reported when both are absent."""
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir()

        notes = mod._validate_model_artifact_layout(
            model_identifier="org/bare",
            snapshot_path=snapshot,
            tokenizer=object(),
        )

        assert len(notes) == 2
        assert notes[0].startswith("tokenizer artifacts missing from snapshot")
        assert notes[1].startswith("processor config missing from snapshot")

    def test_layout_validator_is_silent_for_complete_snapshot(
        self, mod: types.ModuleType, tmp_path: Path
    ) -> None:
        """A snapshot with a processor config and tokenizer yields no notes."""
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir()
        (snapshot / "tokenizer.json").write_text("{}")
        (snapshot / "preprocessor_config.json").write_text("{}")

        assert (
            mod._validate_model_artifact_layout(
                model_identifier="org/modern",
                snapshot_path=snapshot,
                tokenizer=object(),
            )
            == ()
        )

    def test_layout_validator_returns_empty_without_snapshot(self, mod: types.ModuleType) -> None:
        """No snapshot on disk means nothing to note."""
        assert (
            mod._validate_model_artifact_layout(
                model_identifier="org/uncached",
                snapshot_path=None,
                tokenizer=None,
            )
            == ()
        )

    def test_snapshot_notes_round_trip_prompt_diagnostics_json(self, mod: types.ModuleType) -> None:
        """Notes are serialised into the per-model JSONL prompt diagnostics."""
        diagnostics = mod.PromptDiagnostics(
            snapshot_notes=("processor config missing from snapshot (x.json)",),
        )

        payload = mod._prompt_diagnostics_to_json(diagnostics)

        assert payload["snapshot_notes"] == ["processor config missing from snapshot (x.json)"]
        assert "snapshot_notes" not in mod._prompt_diagnostics_to_json(mod.PromptDiagnostics())

    def test_snapshot_notes_never_become_observations(self, mod: types.ModuleType) -> None:
        """Notes are evidence only: a clean answer with notes stays usable."""
        diagnostics = mod.PromptDiagnostics(
            snapshot_notes=("processor config missing from snapshot (x.json)",),
        )

        class _Gen:
            text = "A cat sits on a wall under a clear sky."
            generation_tokens = 40
            prompt_tokens = 300

        result = mod.PerformanceResult(
            model_name="org/legacy",
            generation=_Gen(),
            success=True,
            prompt_diagnostics=diagnostics,
        )
        result = mod._populate_result_quality_analysis(result, prompt=None)

        assessment = mod._assess_result(result)

        assert assessment.observations == ()
        assert assessment.usability == "usable"


# Chat templates in the shapes the declared-effort reader must recognise.
_QWEN_STYLE_EFFORT_TEMPLATE = (
    "{%- set effort = reasoning_effort | default('medium') %}"
    "{%- if effort not in ['low', 'medium', 'xhigh'] %}"
    "{{ raise_exception('bad effort') }}{%- endif %}"
    "{{ messages[0]['content'] }}"
)
_MISTRAL_STYLE_EFFORT_TEMPLATE = (
    "{%- if reasoning_effort is defined and reasoning_effort not in ['none', 'high'] %}"
    "{{ raise_exception('bad') }}{%- endif %}"
    "{%- if reasoning_effort not in ['none', 'high'] %}"
    "{{ raise_exception('bad') }}{%- endif %}{{ messages }}"
)
_NONE_BRANCH_EFFORT_TEMPLATE = (
    "{%- if reasoning_effort == 'none' %}no thinking{%- else %}think{%- endif %}"
)
_NONE_ONLY_ALLOWLIST_TEMPLATE = (
    "{%- if reasoning_effort not in ['none'] %}"
    "{{ raise_exception('reasoning cannot be enabled') }}{%- endif %}{{ messages }}"
)
_UNDECLARED_STRENGTH_TEMPLATE = (
    "Reasoning strength: {{ reasoning_strength | default('high') }}{{ messages }}"
)
_FORMATTING_ONLY_EFFORT_TEMPLATE = (
    "{%- if reasoning_effort not in ['low', 'high'] %}medium{%- endif %}{{ messages }}"
)
_CONFLICTING_EFFORT_TEMPLATE = (
    "{%- if reasoning_effort not in ['low'] %}{{ raise_exception('a') }}{%- endif %}"
    "{%- if reasoning_effort not in ['high'] %}{{ raise_exception('b') }}{%- endif %}"
)


def _effort_params(mod: types.ModuleType) -> ProcessImageParams:
    """ProcessImageParams as the CLI builds them, for reasoning-effort tests."""
    args = mod._build_cli_parser().parse_args(["--folder", "images"])
    params = mod._process_image_params_from_args(
        args, model_identifier="org/model", image_path=Path("image.jpg"), prompt="Describe."
    )
    return cast("ProcessImageParams", params)


class TestReasoningEffort:
    """--reasoning-effort resolution and the chat template's declared efforts."""

    @pytest.mark.parametrize(
        ("template", "expected"),
        [
            (_QWEN_STYLE_EFFORT_TEMPLATE, ("low", "medium", "xhigh")),
            (_MISTRAL_STYLE_EFFORT_TEMPLATE, ("none", "high")),
            (_NONE_BRANCH_EFFORT_TEMPLATE, ("none",)),
            (_UNDECLARED_STRENGTH_TEMPLATE, None),
            (_FORMATTING_ONLY_EFFORT_TEMPLATE, None),
            (_CONFLICTING_EFFORT_TEMPLATE, None),
            ("{% if %}", None),
            ("{{ messages }}", None),
        ],
    )
    def test_declared_reasoning_efforts_reads_template_declarations(
        self, mod: types.ModuleType, template: str, expected: tuple[str, ...] | None
    ) -> None:
        """Only enforced allowlists (or a none branch) are declarations."""
        processor = types.SimpleNamespace(chat_template=template)

        assert mod._active_chat_template(processor).declared_reasoning_efforts == expected

    def test_declared_reasoning_efforts_uses_default_named_template(
        self, mod: types.ModuleType
    ) -> None:
        """Named-template lists contribute their default; a missing template reads nothing."""
        processor = types.SimpleNamespace(
            chat_template=[
                {"name": "tool_use", "template": _CONFLICTING_EFFORT_TEMPLATE},
                {"name": "default", "template": _MISTRAL_STYLE_EFFORT_TEMPLATE},
            ]
        )
        tokenizer_only = types.SimpleNamespace(
            chat_template=None,
            tokenizer=types.SimpleNamespace(chat_template=_QWEN_STYLE_EFFORT_TEMPLATE),
        )

        def declared(source: object) -> tuple[str, ...] | None:
            facts = mod._active_chat_template(source)
            return cast("tuple[str, ...] | None", facts.declared_reasoning_efforts)

        assert declared(processor) == ("none", "high")
        assert declared(tokenizer_only) == ("low", "medium", "xhigh")
        assert declared(types.SimpleNamespace()) is None

    @pytest.mark.parametrize(
        "template",
        [
            _QWEN_STYLE_EFFORT_TEMPLATE,
            _MISTRAL_STYLE_EFFORT_TEMPLATE,
            _NONE_BRANCH_EFFORT_TEMPLATE,
            _UNDECLARED_STRENGTH_TEMPLATE,
            _FORMATTING_ONLY_EFFORT_TEMPLATE,
            _CONFLICTING_EFFORT_TEMPLATE,
        ],
    )
    def test_declared_reasoning_efforts_matches_upstream_reading(
        self, mod: types.ModuleType, template: str
    ) -> None:
        """The harness's reader agrees with mlx-vlm's server metadata where it exists."""
        discovery = pytest.importorskip("mlx_vlm.server.model_discovery")
        upstream = getattr(discovery, "_declared_reasoning_efforts", None)
        if upstream is None:
            pytest.skip("installed mlx-vlm predates declared reasoning efforts")
        expected = upstream(template)

        ours = mod._active_chat_template(
            types.SimpleNamespace(chat_template=template)
        ).declared_reasoning_efforts

        assert ours == (tuple(expected) if expected else None)

    @pytest.mark.parametrize(
        ("requested", "fallback", "declared", "expected"),
        [
            # The documented "higher" rule: nearest declared level above, else below.
            ("low", "higher", ("none", "high"), "high"),
            ("high", "higher", ("low", "medium", "xhigh"), "xhigh"),
            ("max", "higher", ("low", "medium"), "medium"),
            ("none", "higher", ("low", "medium", "xhigh"), "low"),
            # "lower" mirrors it.
            ("medium", "lower", ("none", "high"), "none"),
            ("minimal", "lower", ("low", "high"), "low"),
            # "skip", and declared values outside the ladder, never map.
            ("medium", "skip", ("low", "high"), None),
            ("medium", "higher", ("fast", "slow"), None),
        ],
    )
    def test_nearest_declared_reasoning_effort(
        self,
        mod: types.ModuleType,
        requested: str,
        fallback: str,
        declared: tuple[str, ...],
        expected: str | None,
    ) -> None:
        """Mapping follows REASONING_EFFORT_LEVELS order and the chosen fallback."""
        assert mod._nearest_declared_reasoning_effort(requested, declared, fallback) == expected

    @pytest.mark.parametrize(
        ("variables", "allowlist", "requested", "fallback", "status", "applied", "names"),
        [
            (("messages",), None, "high", "higher", "not_read", None, ()),
            (
                None,
                None,
                "high",
                "higher",
                "unverified",
                "high",
                ("reasoning_effort", "reasoning_strength"),
            ),
            (
                ("messages", "reasoning_strength"),
                None,
                "low",
                "higher",
                "unvalidated",
                "low",
                ("reasoning_strength",),
            ),
            # An enforced none-only allowlist restricts like any other.
            (
                ("reasoning_effort",),
                ("none",),
                "high",
                "higher",
                "mapped",
                "none",
                ("reasoning_effort",),
            ),
            (("reasoning_effort",), ("none",), "high", "skip", "not_declared", None, ()),
            (
                ("reasoning_effort",),
                ("low", "medium", "xhigh"),
                "medium",
                "higher",
                "applied",
                "medium",
                ("reasoning_effort",),
            ),
            (
                ("reasoning_effort",),
                ("none", "high"),
                "low",
                "higher",
                "mapped",
                "high",
                ("reasoning_effort",),
            ),
            (("reasoning_effort",), ("none", "high"), "low", "skip", "not_declared", None, ()),
        ],
    )
    def test_resolve_reasoning_effort(
        self,
        mod: types.ModuleType,
        variables: tuple[str, ...] | None,
        allowlist: tuple[str, ...] | None,
        requested: str,
        fallback: str,
        status: str,
        applied: str | None,
        names: tuple[str, ...],
    ) -> None:
        """Each documented status, the passed value and the variables it goes under."""
        resolution = mod._resolve_reasoning_effort(
            requested, fallback, template_variables=variables, allowlist=allowlist
        )

        assert (resolution.status, resolution.applied, resolution.template_variables) == (
            status,
            applied,
            names,
        )
        assert (resolution.requested, resolution.fallback) == (requested, fallback)

    def test_template_facts_pass_effort_only_under_read_variables(
        self, mod: types.ModuleType
    ) -> None:
        """The render's kwargs carry the resolved value; thinking flags are untouched."""
        args = mod._build_cli_parser().parse_args(
            ["--folder", "images", "--reasoning-effort", "LOW"]
        )
        params = mod._process_image_params_from_args(
            args, model_identifier="org/model", image_path=Path("image.jpg"), prompt="Describe."
        )
        assert (params.reasoning_effort, params.reasoning_effort_fallback) == ("low", "higher")
        mistral = types.SimpleNamespace(chat_template=_MISTRAL_STYLE_EFFORT_TEMPLATE)
        plain = types.SimpleNamespace(chat_template="{{ messages }}")

        mapped = mod._chat_template_facts(params, mistral)
        skipped = mod._chat_template_facts(params, plain)
        unrequested = mod._chat_template_facts(replace(params, reasoning_effort=None), mistral)

        assert mapped.kwargs == {"reasoning_effort": "high"}
        assert mapped.declared_reasoning_efforts == ("none", "high")
        assert mapped.reasoning_effort is not None
        assert mapped.reasoning_effort.status == "mapped"
        assert skipped.kwargs == {}
        assert skipped.reasoning_effort is not None
        assert skipped.reasoning_effort.status == "not_read"
        assert unrequested.kwargs == {}
        assert unrequested.reasoning_effort is None
        assert unrequested.declared_reasoning_efforts == ("none", "high")

    def test_none_only_allowlist_is_enforced_but_none_branch_is_not(
        self, mod: types.ModuleType
    ) -> None:
        """Both read as ("none",) upstream; only the raising one restricts the request.

        Regression (john's 2026-11-07 review): "high" went unchanged to a
        template that allows only "none", and rendering then raised.
        """
        params = replace(_effort_params(mod), reasoning_effort="high")
        strict = types.SimpleNamespace(chat_template=_NONE_ONLY_ALLOWLIST_TEMPLATE)
        branch = types.SimpleNamespace(chat_template=_NONE_BRANCH_EFFORT_TEMPLATE)

        strict_facts = mod._chat_template_facts(params, strict)
        branch_facts = mod._chat_template_facts(params, branch)
        skipped = mod._chat_template_facts(
            replace(params, reasoning_effort_fallback="skip"), strict
        )

        assert strict_facts.declared_reasoning_efforts == ("none",)
        assert strict_facts.reasoning_effort_allowlist_enforced is True
        assert strict_facts.kwargs == {"reasoning_effort": "none"}
        assert strict_facts.reasoning_effort is not None
        assert strict_facts.reasoning_effort.status == "mapped"
        assert skipped.kwargs == {}
        assert skipped.reasoning_effort is not None
        assert skipped.reasoning_effort.status == "not_declared"
        assert branch_facts.declared_reasoning_efforts == ("none",)
        assert branch_facts.reasoning_effort_allowlist_enforced is False
        assert branch_facts.kwargs == {"reasoning_effort": "high"}
        assert branch_facts.reasoning_effort is not None
        assert branch_facts.reasoning_effort.status == "unvalidated"

    def test_effort_read_only_by_another_named_template_keeps_auto_budget(
        self, mod: types.ModuleType
    ) -> None:
        """The selected default template decides; a tool_use-only effort is not read.

        Regression (john's 2026-11-07 review): variables were the union of all
        named templates, so the effort counted as applied and the expected
        800-token automatic budget was dropped.
        """
        params = replace(_effort_params(mod), reasoning_effort="high", max_tokens=1000)
        processor = types.SimpleNamespace(
            chat_template={
                "default": "{{ messages }}{% if add_generation_prompt %}<think>{% endif %}",
                "tool_use": _MISTRAL_STYLE_EFFORT_TEMPLATE,
            }
        )

        facts = mod._chat_template_facts(params, processor)
        budget = mod._auto_thinking_budget_kwargs(
            params,
            "user: Describe.\nassistant: <think>",
            reasoning_effort_passed=(
                facts.reasoning_effort is not None and facts.reasoning_effort.applied is not None
            ),
        )

        assert facts.variables == ("add_generation_prompt", "messages")
        assert facts.declared_reasoning_efforts is None
        assert facts.reasoning_effort is not None
        assert facts.reasoning_effort.status == "not_read"
        assert facts.kwargs == {}
        assert budget.get("thinking_budget") == 1000 - mod.AUTO_THINKING_ANSWER_RESERVE_TOKENS

    def test_prompt_diagnostics_json_records_efforts(self, mod: types.ModuleType) -> None:
        """Declared efforts and the resolution reach the retained JSON; absent stays absent."""
        diagnostics = mod.PromptDiagnostics(
            declared_reasoning_efforts=("none", "high"),
            reasoning_effort=mod.ReasoningEffortResolution(
                requested="low",
                fallback="higher",
                status="mapped",
                applied="high",
                template_variables=("reasoning_effort",),
            ),
        )

        payload = mod._prompt_diagnostics_to_json(diagnostics)

        assert payload["declared_reasoning_efforts"] == ["none", "high"]
        assert payload["declared_reasoning_efforts_enforced"] is False
        assert payload["reasoning_effort"] == {
            "requested": "low",
            "fallback": "higher",
            "status": "mapped",
            "applied": "high",
            "template_variables": ["reasoning_effort"],
        }
        empty = mod._prompt_diagnostics_to_json(mod.PromptDiagnostics())
        assert "declared_reasoning_efforts" not in empty
        assert "declared_reasoning_efforts_enforced" not in empty
        assert "reasoning_effort" not in empty


# ── a boolean is not a number ──────────────────────────────────────────────
#
# ``bool`` subclasses ``int``, so a bare ``isinstance(value, int)`` reads a
# ``True`` from a runtime, a tokenizer or a JSON document as the number 1.
# Each reader below is called with a usable value, with ``True``, and (where
# the reader wants an integer) with a float.


def _memory_limit_recorded(mod: types.ModuleType, value: object) -> object:
    with patch.object(mod, "mx", types.SimpleNamespace(get_memory_limit=lambda: value)):
        return "MLX Memory Limit" in mod._get_memory_limit_facts({})


def _logit_bias(mod: types.ModuleType, value: object) -> object:
    try:
        return mod._parse_logit_bias_arg(json.dumps({"5": value}))
    except argparse.ArgumentTypeError:
        return "refused"


def _image_positions(mod: types.ModuleType, value: object) -> object:
    upstream = {
        "prepare_inputs": lambda *_args, **_kwargs: {
            "input_ids": [[1, 1, 5]],
            "image_token_id": value,
        },
        "should_add_special_tokens": lambda *_args: True,
    }
    with patch.object(mod, "_optional_mlx_vlm_utils_attribute", upstream.get):
        return mod._exact_prompt_composition(
            processor=object(),
            config={"model_type": "fixture"},
            params=types.SimpleNamespace(
                image_path="image.jpg", resize_shape=None, model_identifier="org/model"
            ),
            formatted_prompt="prompt",
            processor_passthrough_kwargs={},
        )


def _active_memory_gb(mod: types.ModuleType, value: object) -> object:
    with patch.object(mod, "mx", types.SimpleNamespace(get_active_memory=lambda: value)):
        return mod._sample_mlx_memory_gb("get_active_memory")


def _weight_buffer_gb(mod: types.ModuleType, value: object) -> object:
    model = types.SimpleNamespace(parameters=dict)
    with patch.object(mod, "mx", types.SimpleNamespace(get_array_buffer_size=lambda _p: value)):
        return mod._sample_model_weight_buffer_gb(model)


def _chunk_carries_token(mod: types.ModuleType, value: object) -> object:
    return mod._chunk_carries_token(types.SimpleNamespace(token=None, generation_tokens=value))


def _first_token_peak_gb(mod: types.ModuleType, value: object) -> object:
    observations = mod.StreamObservations()
    mod._observe_first_token(observations, types.SimpleNamespace(peak_memory=value))
    return observations.first_token_peak_memory_gb


def _observed_token_ids(mod: types.ModuleType, value: object) -> object:
    observations = mod.StreamObservations()
    mod._observe_token(observations, types.SimpleNamespace(token=value))
    return observations.token_ids


def _stop_token_ids(mod: types.ModuleType, value: object) -> object:
    criteria = types.SimpleNamespace(eos_token_ids=[value, 2])
    stop_ids = mod._upstream_stop_token_ids(types.SimpleNamespace(stopping_criteria=criteria))
    return sorted(stop_ids)


def _special_tokens_emitted(mod: types.ModuleType, value: object) -> object:
    tokenizer = types.SimpleNamespace(
        all_special_ids=[value, 5], convert_ids_to_tokens=lambda ident: f"<{ident}>"
    )
    return mod._emitted_special_tokens([1, 5], tokenizer, excluded=())


def _first_token_seconds(mod: types.ModuleType, value: object) -> object:
    runtime = mod.RuntimeDiagnostics(first_token_latency_s=value)
    return mod._runtime_upstream_prefill_first_token_time_s(runtime)


def _run_temperature_against_declared(mod: types.ModuleType, value: object) -> object:
    diagnostics = mod.PromptDiagnostics(declared_sampling={"temperature": 0.7})
    return mod._declared_sampling_fact(diagnostics, {"temperature": value})


def _declared_temperature_against_run(mod: types.ModuleType, value: object) -> object:
    diagnostics = mod.PromptDiagnostics(declared_sampling={"temperature": value})
    return mod._declared_sampling_fact(diagnostics, {"temperature": 0.5})


@pytest.mark.parametrize(
    ("read", "value", "expected"),
    [
        (_memory_limit_recorded, 8_000_000_000, True),
        (_memory_limit_recorded, True, False),
        (_memory_limit_recorded, 8e9, False),
        (_logit_bias, -1.5, {5: -1.5}),
        (_logit_bias, True, "refused"),
        (_image_positions, 1, (3, 2)),
        (_image_positions, True, (3, None)),
        (_image_positions, 1.0, (3, None)),
        (_active_memory_gb, 2_500_000_000, 2.5),
        (_active_memory_gb, True, None),
        (_weight_buffer_gb, 3_000_000_000, 3.0),
        (_weight_buffer_gb, True, None),
        (_weight_buffer_gb, 3e9, None),
        (_chunk_carries_token, 1, True),
        (_chunk_carries_token, True, False),
        (_chunk_carries_token, 1.0, False),
        (_first_token_peak_gb, 1.5, 1.5),
        (_first_token_peak_gb, True, None),
        (_observed_token_ids, 7, [7]),
        (_observed_token_ids, True, []),
        (_observed_token_ids, 7.0, []),
        (_stop_token_ids, 1, [1, 2]),
        (_stop_token_ids, True, [2]),
        (_stop_token_ids, 1.0, [2]),
        (_special_tokens_emitted, 1, ("<1>", "<5>")),
        (_special_tokens_emitted, True, ("<5>",)),
        (_special_tokens_emitted, 1.0, ("<5>",)),
        (_first_token_seconds, 0.4, 0.4),
        (_first_token_seconds, True, None),
        (_run_temperature_against_declared, 0.5, "temperature 0.7; run used temperature 0.5"),
        (_run_temperature_against_declared, True, "temperature 0.7"),
        (_declared_temperature_against_run, 0.7, "temperature 0.7; run used temperature 0.5"),
        (_declared_temperature_against_run, True, "temperature True"),
    ],
)
def test_a_boolean_from_the_runtime_is_not_read_as_a_number(
    mod: types.ModuleType,
    read: Callable[[types.ModuleType, object], object],
    value: object,
    expected: object,
) -> None:
    """Runtime, tokenizer and command-line values: ``True`` is never the number 1."""
    assert read(mod, value) == expected
