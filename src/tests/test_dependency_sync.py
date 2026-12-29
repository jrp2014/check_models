"""Test that runtime dependency block in README matches pyproject runtime deps.

This enforces local parity in addition to CI. The test focuses only on runtime deps
(not optional extras groups) and parses dependencies with packaging's PEP 508 parser.
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib.metadata
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
import typing
import zipfile
from pathlib import Path
from textwrap import dedent

import huggingface_hub
import huggingface_hub.utils
import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

import check_models
from check_models_data import dependency_policy, safe_io
from tools import (
    check_dependency_advisories,
    check_file_syntax,
    check_suppressions,
    filter_danger_report,
    hub_precheck,
    quarantine_broken_pip_metadata,
    runtime_smoke,
    update_helpers,
    update_readme_deps,
    validate_env,
)

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from urllib.request import Request

_TEST_FILE = Path(__file__).resolve()
# tests/ parent, then package root (vlm)
PKG_ROOT = _TEST_FILE.parents[1]
REPO_ROOT = PKG_ROOT.parent
# Every repository script a test runs is bounded: a loop that never ends
# fails the test instead of hanging the suite. The slowest, the whole quality
# gate with fake tools, takes a few seconds.
_SCRIPT_TIMEOUT_S = 120


def _write_pip_dist_info(
    site_dir: Path,
    distribution: str,
    version: str,
    *,
    complete: bool,
) -> Path:
    metadata_dir = site_dir / f"{distribution}-{version}.dist-info"
    metadata_dir.mkdir()
    safe_io.write_text_no_follow(metadata_dir / "INSTALLER", "pip\n")
    if complete:
        safe_io.write_text_no_follow(
            metadata_dir / "METADATA",
            f"Name: {distribution}\nVersion: {version}\n",
        )
        safe_io.write_text_no_follow(metadata_dir / "RECORD", "")
    return metadata_dir


def _first_existing(paths: list[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    msg = f"None of the candidate paths exist: {paths}"
    raise FileNotFoundError(msg)


PYPROJECT = _first_existing(
    [PKG_ROOT / "pyproject.toml", REPO_ROOT / "pyproject.toml"],
)  # prefer in-package
README = _first_existing(
    [PKG_ROOT / "README.md", REPO_ROOT / "README.md"],
)  # prefer in-package
PACKAGED_QUALITY_CONFIG = PKG_ROOT / "check_models_data" / "quality_config.yaml"
LEGACY_ROOT_QUALITY_CONFIG = PKG_ROOT / "quality_config.yaml"
ROOT_SKYLOS_CONFIG = REPO_ROOT / ".skylos" / "config.yaml"
COPILOT_INSTRUCTIONS = REPO_ROOT / ".github" / "copilot-instructions.md"
AGENT_SKILLS_DIR = REPO_ROOT / ".agents" / "skills"
# Upstream skill names a local skill may cite as its source (skills/skills/ in
# Blaizzy/mlx-vlm); a cited name outside this set is a typo or a removal.
UPSTREAM_MLX_VLM_SKILLS = frozenset(
    {
        "add-new-model",
        "benchmarking",
        "cli-inference",
        "contributing",
        "convert-quantize",
        "hf-cache-models",
        "reproducible-github-issues",
        "server-inference",
    }
)
# transformers keeps its skills under .ai/skills/ (linked into .agents and .claude).
UPSTREAM_TRANSFORMERS_SKILLS = frozenset({"add-or-fix-type-checking"})
# Upstream targets the guidance cites by name only (transformers' `make claude`).
UPSTREAM_MAKE_TARGET_MENTIONS = frozenset({"claude"})
SKYLOS_DANGER_ADVISORY_SCRIPT = PKG_ROOT / "tools" / "run_skylos_danger_advisory.sh"
SKYLOS_VERIFY_SCRIPT = PKG_ROOT / "tools" / "run_skylos_verify.sh"

SKYLOS_ADVISORY_QUALITY_IGNORES = {
    "SKY-C401",
    "SKY-L004",
    "SKY-L017",
    "SKY-L026",
    "SKY-L028",
    "SKY-L029",
    "SKY-P403",
    "SKY-Q306",
    "SKY-Q501",
    "SKY-Q502",
    "SKY-Q701",
    "SKY-Q702",
    "SKY-Q802",
    "SKY-Q803",
    "SKY-R104",
}
SKYLOS_MONOLITH_QUALITY_LIMITS = {
    "complexity": 24,
    "nesting": 6,
    "max_lines": 450,
    "duplicate_strings": 40,
}

MANUAL_MARKERS = ("<!-- MANUAL_INSTALL_START -->", "<!-- MANUAL_INSTALL_END -->")

IMPORT_NAME_BY_REQUIREMENT = {
    "huggingface-hub": "huggingface_hub",
    "mlx-vlm": "mlx_vlm",
    "pillow": "PIL",
    "pyyaml": "yaml",
}


def _extract_manual_block(readme: str) -> str:
    start, end = MANUAL_MARKERS
    pattern = re.compile(rf"{re.escape(start)}(.*?){re.escape(end)}", re.DOTALL)
    m = pattern.search(readme)
    if not m:
        msg = "Manual install markers not found in README.md"
        raise RuntimeError(msg)
    return m.group(1)


def _make_targets(makefile: Path) -> set[str]:
    """Return the explicit rule names a Makefile defines."""
    text = safe_io.read_text_no_follow(makefile)
    return set(re.findall(r"^([\w-]+):", text, re.MULTILINE))


def _documented_shell_snippets(text: str) -> list[str]:
    """Return inline code spans and fenced code lines from Markdown text."""
    fences = re.findall(r"```[a-z]*\n(.*?)```", text, re.DOTALL)
    without_fences = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    inline = re.findall(r"`([^`\n]+)`", without_fences)
    return [*inline, *(line.strip() for fence in fences for line in fence.splitlines())]


def test_readme_runtime_block_matches_pyproject() -> None:
    """Ensure the runtime dependencies in README match pyproject.toml."""
    rd_text = README.read_text(encoding="utf-8")
    runtime_deps = update_readme_deps.parse_pyproject(PYPROJECT)

    manual_block = _extract_manual_block(rd_text)
    # Pull quoted specs from pip install line
    quoted = re.findall(r'"([^"]+)"', manual_block)
    if not quoted:
        msg = "No quoted packages found in manual install block"
        raise RuntimeError(msg)

    seen: dict[str, str] = {}
    for q in quoted:
        key, spec = update_readme_deps._parse_requirement(q)
        seen[key] = spec

    # All runtime deps must exist
    missing = [k for k in runtime_deps if k not in seen]
    if missing:
        msg = f"Runtime deps missing from README: {missing}"
        raise RuntimeError(msg)

    # No extras should leak (heuristic: check optional groups defined later if needed)
    forbidden = {
        "psutil",
        "tokenizers",
        "torch",
        "torchvision",
        "torchaudio",
    }
    leaked = sorted(forbidden & set(seen))
    if leaked:
        msg = f"Optional deps leaked into runtime block: {leaked}"
        raise RuntimeError(msg)


def test_update_readme_deps_fallback_parser_without_packaging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dependency sync should run before project dependencies are installed."""
    monkeypatch.setattr(update_readme_deps, "_Requirement", None)

    assert update_readme_deps._parse_requirement("Pillow[xmp]>=10.3.0") == (
        "Pillow[xmp]",
        ">=10.3.0",
    )
    assert update_readme_deps._parse_requirement(
        "huggingface-hub[typing, torch]>=1.10.1",
    ) == ("huggingface-hub[torch,typing]", ">=1.10.1")

    groups = update_readme_deps.extract_optional_groups(
        """
        [project]
        dependencies = []

        [project.optional-dependencies]
        extras = ["tokenizers>=0.15.0", "Pillow[xmp]>=10.3.0"]
        """,
    )

    assert groups == {"extras": ["tokenizers", "Pillow"]}


def test_dependency_policy_module_tracks_pyproject_stack_floors() -> None:
    """Shared dependency policy should stay aligned with declared packaging metadata."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    runtime_deps = pyproject["project"]["dependencies"]
    extras_deps = pyproject["project"]["optional-dependencies"]["extras"]

    assert f"mlx>={dependency_policy.PROJECT_RUNTIME_STACK_MINIMUMS['mlx']}" in runtime_deps
    assert f"mlx-vlm>={dependency_policy.PROJECT_RUNTIME_STACK_MINIMUMS['mlx-vlm']}" in runtime_deps
    assert f"transformers{dependency_policy.PROJECT_TRANSFORMERS_VERSION_SPEC}" in runtime_deps
    assert (
        f"huggingface-hub[typing]>={dependency_policy.PROJECT_RUNTIME_STACK_MINIMUMS['huggingface-hub']}"
        in runtime_deps
    )
    # mlx-lm is neither imported nor required by mlx-vlm any more: nowhere.
    assert not any(dep.startswith("mlx-lm") for dep in runtime_deps + extras_deps)


def test_readme_tokenizers_range_matches_extras() -> None:
    """The optional dependency table is outside the generated install blocks."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]["extras"]
    tokenizers = next(spec for spec in extras if Requirement(spec).name == "tokenizers")
    assert f"`{tokenizers}`" in README.read_text(encoding="utf-8")


def _normalized_requirement_names(requirements: Iterable[str]) -> set[str]:
    return {
        re.split(r"[\[<>=!~; ]", requirement, maxsplit=1)[0].strip().lower().replace("_", "-")
        for requirement in requirements
    }


def test_validate_env_fallback_matches_declared_runtime_dependencies() -> None:
    """The no-pyproject fallback must check exactly the declared hard runtime set.

    It exists for the case where pyproject.toml cannot be loaded, so a stale
    literal there would flag removed packages as missing while overlooking
    genuinely missing ones (as happened when wcwidth was retired).
    """
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    declared = _normalized_requirement_names(pyproject["project"]["dependencies"])
    fallback = _normalized_requirement_names(dependency_policy.VALIDATE_ENV_CORE_FALLBACK_SPECS)
    assert fallback == declared


def test_dependency_policy_tracks_current_upstream_transformers_floor() -> None:
    """The project floor tracks the released mlx-vlm stack (0.6.16, first py.typed)."""
    assert dependency_policy.PROJECT_RUNTIME_STACK_MINIMUMS["transformers"] == "5.14.0"
    assert dependency_policy.UPSTREAM_MLX_VLM_MINIMUMS["transformers"] == "5.14.0"


def test_dependency_policy_does_not_cap_transformers() -> None:
    """Transformers should retain its floor without an upper version bound."""
    assert dependency_policy.PROJECT_TRANSFORMERS_VERSION_SPEC == ">=5.14.0"


def test_pillow_floor_uses_security_fixed_release() -> None:
    """Pillow's declared floor should exclude vulnerabilities fixed in 12.3.0."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))

    assert dependency_policy.PROJECT_PILLOW_MINIMUM_VERSION == "12.3.0"
    assert (
        f"Pillow[xmp]>={dependency_policy.PROJECT_PILLOW_MINIMUM_VERSION}"
        in pyproject["project"]["dependencies"]
    )
    assert (
        dependency_policy.VALIDATE_ENV_CORE_FALLBACK_SPECS["Pillow"]
        == f">={dependency_policy.PROJECT_PILLOW_MINIMUM_VERSION}"
    )


def test_mypy_follows_imports_for_their_types() -> None:
    """Imported packages must keep their types; "skip" silently turned them into Any.

    Only the editable-checkout packages may be missing, and no override may
    reinstate skipping or hide errors in the files mypy is asked to check.
    """
    mypy_config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["mypy"]

    assert mypy_config["follow_imports"] == "silent"
    assert mypy_config["ignore_missing_imports"] is False
    for override in mypy_config.get("overrides", []):
        assert override.get("follow_imports", "silent") == "silent"
        assert "ignore_errors" not in override
        if override.get("ignore_missing_imports"):
            assert set(override["module"]) <= {"mlx", "mlx.*", "mlx_vlm", "mlx_vlm.*"}


def test_root_makefile_exposes_documented_maintenance_targets() -> None:
    """Contributor docs should be able to use maintenance targets from repo root."""
    root_makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")

    for target in ("check-outdated", "audit", "clean-mlx", "clean-mlx-dry-run"):
        assert f".PHONY: {target}" in root_makefile
        assert f"{target}:" in root_makefile


def test_dependency_docs_do_not_reference_removed_lockfile_workflows() -> None:
    """Live docs should not point contributors at removed requirements/lock workflows."""
    live_docs = {
        "implementation": (REPO_ROOT / "docs" / "IMPLEMENTATION_GUIDE.md").read_text(
            encoding="utf-8"
        ),
        "contributing": (REPO_ROOT / "docs" / "CONTRIBUTING.md").read_text(encoding="utf-8"),
        "src_makefile": (PKG_ROOT / "Makefile").read_text(encoding="utf-8"),
    }
    removed_phrases = (
        "make sync-deps",
        "make upgrade-deps",
        "src/requirements.txt",
        "requirements-dev.txt",
        "make -C vlm",
    )

    for doc_name, text in live_docs.items():
        for phrase in removed_phrases:
            assert phrase not in text, (doc_name, phrase)


def test_package_skylos_scan_excludes_generated_artifacts() -> None:
    """Package-local Skylos config should scan maintained source, not generated outputs."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    skylos_config = pyproject["tool"]["skylos"]
    skylos_gate = skylos_config["gate"]

    assert "addopts" not in skylos_config

    excludes = set(skylos_config["exclude"])
    assert {
        "output",
        "package-lock.json",
        "node_modules",
        "build",
        "dist",
        "*.egg-info",
        "check_models.suppression-audit*.py",
    } <= excludes
    assert set(skylos_config["ignore"]) >= SKYLOS_ADVISORY_QUALITY_IGNORES
    for key, value in SKYLOS_MONOLITH_QUALITY_LIMITS.items():
        assert skylos_config[key] == value
    assert skylos_gate == {
        "fail_on_critical": True,
        "max_critical": 0,
        "max_high": 0,
        "max_security": 0,
        "max_quality": 0,
        "strict": False,
    }


def test_root_skylos_config_mirrors_package_quality_policy() -> None:
    """Repo-root scans should use the same advisory quality calibration as package scans."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    package_config = pyproject["tool"]["skylos"]
    root_config = yaml.safe_load(ROOT_SKYLOS_CONFIG.read_text(encoding="utf-8"))

    assert isinstance(root_config, dict)
    assert {
        "output",
        "src/output",
        "package-lock.json",
        "node_modules",
        "build",
        "dist",
        "*.egg-info",
        "src/check_models.suppression-audit*.py",
        # Third-party checkouts and agent worktrees must never gate this repo.
        ".worktrees",
        ".claude",
    } <= set(root_config["exclude"])
    assert set(root_config["ignore"]) == set(package_config["ignore"])
    for key in SKYLOS_MONOLITH_QUALITY_LIMITS:
        assert root_config[key] == package_config[key]
    assert root_config["gate"] == package_config["gate"]


def test_ruff_uses_current_floor_and_all_stable_rules() -> None:
    """Every stable rule shipped by the supported Ruff release should be selected."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    ruff_config = pyproject["tool"]["ruff"]
    dev_deps = pyproject["project"]["optional-dependencies"]["dev"]

    assert "ruff>=0.16.0" in dev_deps
    assert ruff_config["required-version"] == ">=0.16.0"
    assert ruff_config["lint"]["select"] == ["ALL"]

    setup_script = (PKG_ROOT / "tools" / "setup_conda_env.sh").read_text(encoding="utf-8")
    assert '"ruff>=0.16.0"' in setup_script


def test_conda_setup_verifier_imports_declared_non_dev_dependencies() -> None:
    """The fresh setup smoke check should only import packages it just installed."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    setup_script = (PKG_ROOT / "tools" / "setup_conda_env.sh").read_text(encoding="utf-8")
    verifier_match = re.search(r'python -c "\n(.*?)\n"', setup_script, re.DOTALL)
    assert verifier_match is not None

    declared_requirements = [
        *pyproject["project"]["dependencies"],
        *pyproject["project"]["optional-dependencies"]["extras"],
        *pyproject["project"]["optional-dependencies"]["torch"],
    ]
    declared_imports = {
        IMPORT_NAME_BY_REQUIREMENT.get(requirement.name.lower(), requirement.name.replace("-", "_"))
        for requirement_text in declared_requirements
        for requirement in [Requirement(requirement_text)]
    }
    imported_modules = {
        alias.name.split(".", maxsplit=1)[0]
        for node in ast.walk(ast.parse(verifier_match.group(1)))
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert imported_modules <= declared_imports


def _setup_script_function(name: str) -> str:
    """Extract one top-level shell function from setup_conda_env.sh."""
    setup_script = (PKG_ROOT / "tools" / "setup_conda_env.sh").read_text(encoding="utf-8")
    match = re.search(
        rf"^{re.escape(name)}\(\) \{{\n.*?^\}}\n", setup_script, re.DOTALL | re.MULTILINE
    )
    assert match is not None, name
    return match.group(0)


def _run_setup_verification(
    tmp_path: Path,
    *,
    mlx: str = "0.32.4",
    mlx_metal: str | None = "0.32.4",
    metallib: bool = True,
    editable: bool = False,
    cli: str = "hf",
) -> subprocess.CompletedProcess[str]:
    """Run setup_conda_env.sh's verify_installation against a fake macOS install.

    A site directory holds stand-in ``mlx`` (with or without its metallib),
    ``mlx_vlm``, ``huggingface_hub`` and ``PIL`` packages and the mlx
    distribution metadata, and is the only package directory the check sees;
    ``platform.system()`` reports Darwin. ``cli`` is the Hugging Face
    command put on PATH ("" for none).
    """
    site = tmp_path / "site"
    for package in ("mlx", "mlx_vlm", "huggingface_hub"):
        (site / package).mkdir(parents=True)
        safe_io.write_text_no_follow(site / package / "__init__.py", "")
    safe_io.write_text_no_follow(site / "mlx" / "core.py", "")
    if metallib:
        (site / "mlx" / "lib").mkdir()
        safe_io.write_text_no_follow(site / "mlx" / "lib" / "mlx.metallib", "")
    distributions = {"mlx": mlx} | ({"mlx-metal": mlx_metal} if mlx_metal else {})
    for name, version in distributions.items():
        dist_info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        dist_info.mkdir()
        safe_io.write_text_no_follow(
            dist_info / "METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )
        if name == "mlx" and editable:
            safe_io.write_text_no_follow(
                dist_info / "direct_url.json",
                '{"url": "file:///src/mlx", "dir_info": {"editable": true}}',
            )
    safe_io.write_text_no_follow(
        site / "sitecustomize.py", "import platform\nplatform.system = lambda: 'Darwin'\n"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (site / "PIL").mkdir()
    for module in ("__init__.py", "Image.py"):
        safe_io.write_text_no_follow(site / "PIL" / module, "")
    # -S keeps the real environment's site-packages (and its mlx metadata) out;
    # the snippet runs with only the stand-ins and the standard library.
    launcher = (
        f"import sys; sys.path.insert(0, {str(site)!r}); import sitecustomize; "
        "exec(compile(sys.argv[1], '<setup>', 'exec'))"
    )
    safe_io.write_text_no_follow(
        fake_bin / "python",
        "#!/bin/bash\n"
        f'[[ "$1" == "-c" ]] && exec "{sys.executable}" -S -c "{launcher}" "$2"\n'
        f'exec "{sys.executable}" "$@"\n',
        mode=0o755,
    )
    if cli:
        safe_io.write_text_no_follow(fake_bin / cli, "#!/bin/bash\n", mode=0o755)
    functions = "".join(
        _setup_script_function(name)
        for name in ("log_info", "log_success", "log_warn", "log_error", "verify_installation")
    )
    return _run_bash_script(
        f"set -e\n{functions}verify_installation\n",
        env={"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("install", "expected"),
    [
        ({}, "✓ MLX-Metal version: 0.32.4"),
        ({"mlx_metal": "0.32.3"}, "mlx/mlx-metal version mismatch: mlx=0.32.4, mlx-metal=0.32.3"),
        ({"metallib": False}, "MLX Metal library missing"),
        ({"mlx_metal": None}, "mlx-metal is required for the PyPI mlx backend on macOS"),
        (
            {"mlx_metal": None, "editable": True},
            "✓ MLX editable install detected; local backend comes from the mlx package",
        ),
    ],
    ids=["matched-pair", "mismatch", "no-metallib", "pypi-without-metal", "editable-mlx"],
)
def test_conda_setup_verifies_the_mlx_backend_pair(
    tmp_path: Path, install: dict[str, typing.Any], expected: str
) -> None:
    """Setup verification passes a matched or editable backend and stops on a broken one."""
    result = _run_setup_verification(tmp_path, **install)

    should_pass = not install or install.get("editable", False)
    assert expected in result.stdout + result.stderr
    assert (result.returncode == 0) == should_pass, result.stdout + result.stderr


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("cli", "expected"),
    [
        ("hf", "Hugging Face CLI command 'hf' is available"),
        ("huggingface-cli", "Legacy Hugging Face CLI command 'huggingface-cli' is available"),
        ("", "Hugging Face CLI command not found"),
    ],
)
def test_conda_setup_reports_the_hugging_face_cli_it_finds(
    tmp_path: Path, cli: str, expected: str
) -> None:
    """``hf`` is the current command; the legacy name is still recognised."""
    result = _run_setup_verification(tmp_path, cli=cli)

    assert result.returncode == 0, result.stdout + result.stderr
    assert expected in result.stdout


def test_conda_setup_does_not_install_the_removed_huggingface_cli_extra() -> None:
    """huggingface-hub no longer has a ``cli`` extra; no install path may ask for it."""
    setup_script = (PKG_ROOT / "tools" / "setup_conda_env.sh").read_text(encoding="utf-8")
    makefile = (PKG_ROOT / "Makefile").read_text(encoding="utf-8")

    assert "huggingface_hub[cli]" not in setup_script
    assert "huggingface_hub[cli]" not in makefile


@pytest.mark.subprocess
def test_common_quality_finds_conda_executable_without_sourcing_conda_sh(tmp_path: Path) -> None:
    """Quality helpers should resolve conda directly instead of sourcing conda.sh."""
    fake_conda = tmp_path / "miniconda3" / "bin" / "conda"
    fake_conda.parent.mkdir(parents=True)
    fake_conda.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_conda.chmod(0o755)

    output_path = tmp_path / "conda-bin.txt"
    run_script = tmp_path / "check_common_quality_conda_bin.sh"
    run_script.write_text(
        dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            export HOME="{tmp_path}"
            export PATH=/usr/bin:/bin
            source "{PKG_ROOT / "tools" / "common_quality.sh"}"
            quality_find_conda_bin > "{output_path}"
            """
        ),
        encoding="utf-8",
    )
    run_script.chmod(0o755)

    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs a test-created script
        ["/bin/bash", str(run_script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=PKG_ROOT,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert output_path.read_text(encoding="utf-8").strip() == str(fake_conda)


@pytest.mark.subprocess
def test_common_quality_rejects_local_python_fallback_without_override(tmp_path: Path) -> None:
    """Local quality runs should fail instead of silently using PATH python."""
    run_script = tmp_path / "reject_python_fallback.sh"
    run_script.write_text(
        dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            unset CONDA_PREFIX
            unset CONDA_DEFAULT_ENV
            unset CI
            export HOME="{tmp_path}"
            export PATH=/usr/bin:/bin
            source "{PKG_ROOT / "tools" / "common_quality.sh"}"
            if quality_setup_python > "{tmp_path / "stdout.txt"}" 2> "{tmp_path / "stderr.txt"}"; then
                exit 44
            fi
            grep -q "Unable to resolve required conda environment" "{tmp_path / "stderr.txt"}"
            """
        ),
        encoding="utf-8",
    )
    run_script.chmod(0o755)

    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs a test-created script
        ["/bin/bash", str(run_script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=PKG_ROOT,
    )

    assert result.returncode == 0, result.stderr or result.stdout


@pytest.mark.subprocess
def test_common_quality_python_tools_do_not_fall_back_to_path_by_default(tmp_path: Path) -> None:
    """Python tools should resolve from the chosen interpreter's bin directory."""
    env_bin = tmp_path / "env" / "bin"
    path_bin = tmp_path / "path-bin"
    env_bin.mkdir(parents=True)
    path_bin.mkdir()
    fake_python = env_bin / "python"
    fake_python.symlink_to(Path(sys.executable).resolve())
    fake_path_tool = path_bin / "ty"
    fake_path_tool.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_path_tool.chmod(0o755)

    run_script = tmp_path / "reject_path_tool_fallback.sh"
    run_script.write_text(
        dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            cd "{PKG_ROOT}"
            export PATH="{path_bin}:/usr/bin:/bin"
            source tools/common_quality.sh
            QUALITY_PYTHON="{fake_python}"
            QUALITY_PYTHON_SOURCE="conda-env:mlx-vlm"
            export QUALITY_PYTHON QUALITY_PYTHON_SOURCE
            if quality_find_python_tool ty > "{tmp_path / "tool.txt"}"; then
                exit 44
            fi
            """
        ),
        encoding="utf-8",
    )
    run_script.chmod(0o755)

    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs a test-created script
        ["/bin/bash", str(run_script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=PKG_ROOT,
    )

    assert result.returncode == 0, result.stderr or result.stdout


@pytest.mark.subprocess
@pytest.mark.parametrize("env_exists", [True, False], ids=["env-found", "env-missing"])
def test_conda_setup_targets_the_env_by_path_without_activating(
    tmp_path: Path, *, env_exists: bool
) -> None:
    """The env is found with ``conda env list`` and used by its prefix; nothing is sourced."""
    prefix = tmp_path / "envs" / "mlx-vlm"
    (prefix / "bin").mkdir(parents=True)
    safe_io.write_text_no_follow(prefix / "bin" / "python", "#!/bin/bash\n", mode=0o755)
    conda_log = tmp_path / "conda.log"
    listing = f"mlx-vlm                  {prefix}" if env_exists else "base  /opt/conda"
    conda = tmp_path / "conda"
    safe_io.write_text_no_follow(
        conda,
        f'#!/bin/bash\necho "$*" >> "{conda_log}"\n'
        f'[[ "$*" == "env list" ]] && echo "{listing}"\nexit 0\n',
        mode=0o755,
    )
    functions = "".join(
        _setup_script_function(name)
        for name in (
            "log_info",
            "log_error",
            "conda_cmd",
            "conda_env_prefix",
            "activate_environment_path",
        )
    )
    result = _run_bash_script(
        f'{functions}CONDA_BIN="{conda}"\nENV_NAME=mlx-vlm\nactivate_environment_path\n'
        'echo "PREFIX=$CONDA_PREFIX"\necho "ENV=$CONDA_DEFAULT_ENV"\n'
        'echo "PYTHON=$(command -v python)"\n',
        env={"PATH": "/usr/bin:/bin"},
    )

    assert conda_log.read_text(encoding="utf-8").splitlines() == ["env list"]
    if env_exists:
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"PREFIX={prefix}" in result.stdout
        assert "ENV=mlx-vlm" in result.stdout
        assert f"PYTHON={prefix}/bin/python" in result.stdout
    else:
        assert result.returncode == 1
        assert "Unable to resolve Python for conda environment 'mlx-vlm'" in result.stdout


def _clean_builds_layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A checkout layout with build litter; returns the script, the mlx checkout, an outside dir."""
    tools_dir = tmp_path / "work" / "check_models" / "src" / "tools"
    tools_dir.mkdir(parents=True)
    shutil.copy2(PKG_ROOT / "tools" / "clean_builds.sh", tools_dir / "clean_builds.sh")
    mlx = tmp_path / "work" / "mlx"
    for directory in (".git", "build/temp", "dist", ".eggs", "mlx.egg-info", "python/__pycache__"):
        (mlx / directory).mkdir(parents=True)
    for file_name in ("build/temp/x.o", "python/__pycache__/a.pyc", "python/b.pyc", "keep.cpp"):
        safe_io.write_text_no_follow(mlx / file_name, "x")
    output = tmp_path / "work" / "check_models" / "src" / "output"
    (output / "test_run").mkdir(parents=True)
    safe_io.write_text_no_follow(output / "results.jsonl", "{}\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    safe_io.write_text_no_follow(outside / "precious.txt", "keep")
    vlm = tmp_path / "work" / "mlx-vlm"
    (vlm / ".git").mkdir(parents=True)
    (vlm / "build").symlink_to(outside, target_is_directory=True)
    return tools_dir / "clean_builds.sh", mlx, outside


def _bash_major(path: str) -> int | None:
    """Major version of the bash at ``path``, or None when it does not run."""
    try:
        completed = subprocess.run(  # noqa: S603 - a bash binary found by the caller, fixed argument
            [path, "-c", 'printf %s "${BASH_VERSINFO[0]}"'],
            capture_output=True,
            text=True,
            check=False,
            timeout=_SCRIPT_TIMEOUT_S,
        )
    except OSError:
        return None
    return int(completed.stdout) if completed.stdout.isdigit() else None


def _bash_interpreter(kind: str) -> str:
    """``system``: /bin/bash (3.2 on macOS). ``modern``: a bash 4 or later, else skip.

    Bash 4.1 made ``set -e`` stop on an arithmetic command that evaluates to 0
    (``((count++))`` the first time), which macOS's /bin/bash 3.2 ignores, so
    a script needs both to be tested on a Mac.
    """
    if kind == "system":
        return "/bin/bash"
    candidates = [
        shutil.which("bash"),
        "/opt/homebrew/bin/bash",
        "/usr/local/bin/bash",
        "/bin/bash",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and (_bash_major(candidate) or 0) >= 4:
            return candidate
    pytest.skip("no bash 4 or later installed")


@pytest.mark.subprocess
@pytest.mark.parametrize("bash", ["system", "modern"])
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "clean"])
def test_clean_builds_removes_only_build_litter_and_never_follows_a_link(
    tmp_path: Path, bash: str, *, dry_run: bool
) -> None:
    """Every checkout is cleaned to the end; sources, outputs and link targets stay.

    Run under both macOS's bash 3.2 and a bash 4 or later: under bash 4.1+ the
    old ``((cleaned++))`` counters stopped the run after its first removal.
    """
    interpreter = _bash_interpreter(bash)
    script, mlx, outside = _clean_builds_layout(tmp_path)
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    sudo_log = tmp_path / "sudo.log"
    safe_io.write_text_no_follow(
        fake_bin / "sudo", f'#!/bin/bash\necho "$*" >> "{sudo_log}"\n', mode=0o755
    )
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))

    result = _run_bash_script(
        f'"{interpreter}" "{script}"' + (" --dry-run" if dry_run else ""),
        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert ("DRY RUN COMPLETE" in result.stdout) == dry_run
    assert not sudo_log.exists()
    assert (outside / "precious.txt").read_text(encoding="utf-8") == "keep"
    remaining = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    if dry_run:
        assert remaining == before
        assert "  [DRY RUN] Would remove: build/" in result.stdout
        return
    assert sorted(path.name for path in mlx.iterdir()) == [".git", "keep.cpp", "python"]
    assert list((mlx / "python").iterdir()) == []
    assert not (tmp_path / "work" / "mlx-vlm" / "build").exists()
    output = tmp_path / "work" / "check_models" / "src" / "output"
    assert [path.name for path in output.iterdir()] == ["results.jsonl"]


def test_clean_builds_prints_static_help_and_rejects_unknown_options(tmp_path: Path) -> None:
    """Help is the script's own text whatever it is called; an unknown option fails."""
    script, _mlx, _outside = _clean_builds_layout(tmp_path)
    renamed = script.with_name("renamed.sh")
    shutil.copy2(script, renamed)

    help_result = _run_bash_script(f'bash "{renamed}" --help')
    bad_result = _run_bash_script(f'bash "{renamed}" --bogus')

    assert help_result.returncode == 0
    assert help_result.stdout.startswith("Clean build artifacts and caches")
    assert "bash tools/clean_builds.sh --dry-run" in help_result.stdout
    assert bad_result.returncode == 1
    assert "Unknown option: --bogus" in bad_result.stdout


def test_packaged_quality_config_is_the_only_default_source() -> None:
    """The packaged config should be the sole checked-in default copy."""
    assert PACKAGED_QUALITY_CONFIG.exists()
    assert not LEGACY_ROOT_QUALITY_CONFIG.exists()


@pytest.mark.subprocess
def test_built_wheel_includes_packaged_quality_config(tmp_path: Path) -> None:
    """Built wheels should ship the packaged default quality config."""
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    # Build from a copy: setuptools writes build/ and *.egg-info next to the
    # sources. Those are not throwaway caches: a stale egg-info changes what
    # importlib.metadata reports for the package, and build/ holds a second
    # copy of the sources that the static checkers would scan.
    source_copy = tmp_path / "src"
    shutil.copytree(
        PKG_ROOT,
        source_copy,
        ignore=shutil.ignore_patterns(
            ".*",
            "__pycache__",
            "build",
            "dist",
            "*.egg-info",
            "node_modules",
            "output",
            "tests",
        ),
    )

    # Standard PEP 517 build: pip provisions the declared [build-system]
    # requirements in an isolated environment, so this passes or fails on the
    # checked-in packaging metadata alone, never on whatever happens to be
    # installed around it (a transitive setuptools once masked exactly that).
    result = subprocess.run(  # noqa: S603 - fixed interpreter builds the checked-in package
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            ".",
            "--no-deps",
            "--wheel-dir",
            str(dist_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=source_copy,
    )

    assert result.returncode == 0, result.stderr or result.stdout

    wheel_paths = sorted(dist_dir.glob("check_models-*.whl"))
    assert len(wheel_paths) == 1

    with zipfile.ZipFile(wheel_paths[0]) as archive:
        assert "check_models_data/quality_config.yaml" in archive.namelist()


def test_markdownlint_cli2_is_repo_local_uncapped_and_updateable() -> None:
    """Keep markdownlint-cli2 aligned between npm metadata and update tooling.

    Policy: the spec is a caret range (never an exact pin); that update.sh moves
    to the latest release by default is run in
    ``test_update_script_system_and_node_tooling_switches``. The lockfile is deliberately untracked,
    so it is only cross-checked when a local `npm install` has produced one.
    """
    package_json = json.loads((PKG_ROOT / "package.json").read_text(encoding="utf-8"))

    markdownlint_spec = package_json["devDependencies"]["markdownlint-cli2"]
    assert markdownlint_spec.startswith("^"), "markdownlint-cli2 must stay uncapped (caret range)"
    # No repo-scoped npm scripts: the canonical markdownlint invocation lives in
    # tools/run_quality_checks.sh; a second spelling here would drift.
    assert "scripts" not in package_json

    lock_path = PKG_ROOT / "package-lock.json"
    if lock_path.exists():
        package_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        assert (
            markdownlint_spec
            == package_lock["packages"][""]["devDependencies"]["markdownlint-cli2"]
        )
        locked_version = package_lock["packages"]["node_modules/markdownlint-cli2"]["version"]
        assert locked_version, "lockfile must resolve markdownlint-cli2"
        # Any security override for a transitive package must be what the lockfile
        # resolved (an override that no longer applies is stale and should go).
        for name, pinned in (package_json.get("overrides") or {}).items():
            assert package_lock["packages"][f"node_modules/{name}"]["version"] == pinned, name


class _NpmOverrideRecord(typing.NamedTuple):
    """Why one npm override exists, and the upstream condition that retires it."""

    parent: str  # the package whose requirement necessitated the override
    parent_requirement: str  # that requirement, exactly as the lockfile records it
    fixed_version: str  # the first release fixing the advisory
    advisory: str


# Every entry in package.json's "overrides" is a temporary displacement of a
# requirement its parent package cannot yet resolve safely, so each must be
# recorded here with the exact parent requirement that necessitated it. The
# test below retires them: it fails when that requirement changes (drop the
# override if upstream now resolves a fixed release, otherwise re-review),
# when an override appears without a record, or when a record outlives its
# override.
_TRACKED_NPM_OVERRIDES: dict[str, _NpmOverrideRecord] = {
    "katex": _NpmOverrideRecord(
        parent="micromark-extension-math",
        parent_requirement="^0.16.0",
        fixed_version="0.18.2",
        advisory="GHSA-238p-pmpm-9mq7",
    ),
}


def test_every_npm_override_is_tracked_and_retired_when_unneeded() -> None:
    """Each override names the upstream pin that necessitated it, and dies with it."""
    package = json.loads(safe_io.read_text_no_follow(PKG_ROOT / "package.json"))
    overrides = package.get("overrides") or {}
    assert set(overrides) == set(_TRACKED_NPM_OVERRIDES), (
        "every npm override needs a retirement record in _TRACKED_NPM_OVERRIDES, "
        "and every record a live override"
    )
    lock_path = PKG_ROOT / "package-lock.json"
    if not lock_path.exists():
        pytest.skip("npm install is needed to inspect resolved development dependencies")
    packages = json.loads(safe_io.read_text_no_follow(lock_path))["packages"]
    for name, record in _TRACKED_NPM_OVERRIDES.items():
        resolved = packages.get(f"node_modules/{name}")
        if resolved is not None:
            # The advisory must stay fixed whatever the override says.
            assert Version(resolved["version"]) >= Version(record.fixed_version), record.advisory
        upstream = packages.get(f"node_modules/{record.parent}", {}).get("dependencies", {})
        # Deliberately scoped to the exact upstream requirement that
        # necessitated the workaround, not a second implementation of npm's
        # range semantics.
        assert upstream.get(name) == record.parent_requirement, (
            f"{record.parent}'s {name} requirement changed: remove the temporary "
            f"{name} override if upstream now resolves a release fixing "
            f"{record.advisory}; otherwise re-review it"
        )


def test_generated_markdown_lint_guards_use_named_rule_sets() -> None:
    """Report-specific markdownlint guards should stay centralized."""
    source = (PKG_ROOT / "check_models.py").read_text(encoding="utf-8")

    # Behavioural checks on the live constants; exact source spelling is not
    # asserted so harmless refactors (annotation style, quoting) stay legal.
    assert check_models.MARKDOWNLINT_GALLERY_SUMMARY_RULES == "MD034 MD037 MD049"
    assert check_models.MARKDOWNLINT_TABLE_PIPE_RULES == "MD060"
    assert "MARKDOWNLINT_MAIN_TABLE_RULES" not in source
    assert "MARKDOWNLINT_DETAILS_RULES" not in source
    assert "<!-- markdownlint-disable MD033 MD034 MD037 MD049 -->" not in source
    assert "<!-- markdownlint-enable MD033 MD034 MD037 MD049 -->" not in source
    assert "<!-- markdownlint-disable MD034 -->" not in source
    assert "<!-- markdownlint-enable MD034 -->" not in source


def test_documented_make_commands_name_existing_targets() -> None:
    """Every `make` command in contributor and agent guidance must be a real target.

    Plain ``make X`` may be run from the repo root or ``src/``; ``make -C src X``
    must exist in ``src/Makefile``.
    """
    root_targets = _make_targets(REPO_ROOT / "Makefile")
    src_targets = _make_targets(PKG_ROOT / "Makefile")
    docs = [
        COPILOT_INSTRUCTIONS,
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "README.md",
        README,
        REPO_ROOT / "docs" / "CONTRIBUTING.md",
        REPO_ROOT / "docs" / "IMPLEMENTATION_GUIDE.md",
        *sorted((REPO_ROOT / ".agents" / "workflows").glob("*.md")),
        *sorted(AGENT_SKILLS_DIR.glob("*/SKILL.md")),
    ]
    commands = [
        (doc.relative_to(REPO_ROOT).as_posix(), match.group(1), match.group(2))
        for doc in docs
        for snippet in _documented_shell_snippets(safe_io.read_text_no_follow(doc))
        for match in re.finditer(r"^make( -C src)? ([a-z][\w-]*)", snippet, re.MULTILINE)
    ]
    assert commands
    missing = [
        (doc, target)
        for doc, in_src, target in commands
        if target not in UPSTREAM_MAKE_TARGET_MENTIONS
        and target not in (src_targets if in_src else root_targets | src_targets)
    ]
    assert missing == []


def test_output_scratch_paths_are_gitignored() -> None:
    """`test_*` scratch output and the append-only history stay untracked."""
    gitignore_lines = {
        line.strip() for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }

    assert {
        "src/output/test_*",
        "src/output/reports/test_*",
        "src/output/issues/test_*",
        "src/output/results.history.jsonl",
    }.issubset(gitignore_lines)


def test_readme_documents_only_the_simplified_report_contract() -> None:
    """Public output documentation should expose only retained report artifacts."""
    readme = README.read_text(encoding="utf-8")

    for artifact in (
        "reports/diagnostics.md",
        "reports/model_gallery.md",
        "reports/results.html",
        "results.jsonl",
        "index.md",
        "check_models.log",
        "environment.log",
        "results.history.jsonl",
    ):
        assert f"`{artifact}`" in readme

    for retired in (
        "results.md",
        "results.tsv",
        "review.md",
        "model_selection.md",
        "model_capabilities.md",
        "model_capabilities.json",
        "repro_bundles",
        "--output-markdown",
        "--output-review",
        "--output-model-selection",
        "--output-model-capabilities",
        "--output-model-capabilities-json",
        "--output-tsv",
    ):
        assert retired not in readme

    # Each documented status field lists every value the code can emit.
    for alias in (
        check_models.ExecutionStatus,
        check_models.ModelUsability,
        check_models.MaintainerStatus,
    ):
        for value in typing.get_args(alias.__value__):
            assert f"`{value}`" in readme, (alias.__name__, value)


def test_production_assessment_policy_has_no_fixture_specific_exceptions() -> None:
    """Policy feeders must not embed benchmark model, image, or location literals."""
    source = (PKG_ROOT / "check_models.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    string_literals = {
        node.value.casefold()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }

    assert not any(re.fullmatch(r"org/[a-z0-9_-]+", value) for value in string_literals)
    assert string_literals.isdisjoint(
        {
            "granite",
            "pink couch",
            "tabby",
            "brick storefront",
            "harbor sunset",
            "remote controls",
            "deben estuary",
            "woodbridge",
            "welwyn garden city",
        }
    )

    config = yaml.safe_load(PACKAGED_QUALITY_CONFIG.read_text(encoding="utf-8"))
    assert set(config) == {"thresholds"}
    assert "min_keywords_for_duplication_check" not in config["thresholds"]


def test_python_sources_write_variation_selectors_as_escapes() -> None:
    r"""Raw U+FE0F must appear only via the \ufe0f escape in Python sources.

    CodeQL's tsg-python extractor mis-slices emoji variation selectors while
    evaluating string literals in any file containing PEP 695 syntax; when the
    same literal carries a %-format directive the extractor's error reporter
    crashes and the whole file is silently dropped from security analysis.
    Writing the selector as an escape keeps the rendered glyph identical while
    the source stays ASCII at that position.
    """
    # node_modules: third-party npm packages (katex) ship their own Python
    # sources, which are not this repository's to police — and iCloud can
    # leave evicted conflict copies there that time out on read.
    excluded_parts = {".worktrees", "build", "output", "check_models.egg-info", "node_modules"}
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in sorted(REPO_ROOT.glob("src/**/*.py"))
        if not excluded_parts.intersection(path.parts)
        and "\ufe0f" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], offenders


_SKYLOS_ADVICE_LINE = "check_models.py:3  SKY-P401  advice only"


def _run_quality_gate(
    tmp_path: Path,
    *args: str,
    env: Mapping[str, str] | None = None,
    danger_body: str = "",
    quality_scan_body: str = "",
) -> tuple[int, list[str]]:
    """Run the copied run_quality_checks.sh with every tool it calls faked.

    The repository layout holds the gate script, common_quality.sh, two
    workflow files and a git-untracked Python file. The conda env's python,
    ty, pyrefly, vulture and skylos, and PATH's shellcheck and
    markdownlint-cli2, append ``CALL <tool> <arguments>`` to the transcript
    the gate's own output goes to; each also appends ``ENV <tool> <values>``
    for the environment it saw. The danger wrapper is a stub that logs
    ``CALL danger-wrapper``, runs ``danger_body`` and logs ``DONE
    danger-wrapper``. The fake Skylos writes a report for ``-o``; for the gated
    scan it runs ``quality_scan_body`` and prints one advice-only finding.
    """
    repo = tmp_path / "repo"
    tools_dir = repo / "src" / "tools"
    tools_dir.mkdir(parents=True)
    for name in ("run_quality_checks.sh", "common_quality.sh"):
        shutil.copy2(PKG_ROOT / "tools" / name, tools_dir / name)
    transcript = tmp_path / "transcript.log"
    safe_io.write_text_no_follow(
        tools_dir / "run_skylos_danger_advisory.sh",
        f'#!/bin/bash\necho "CALL danger-wrapper $*" >> "{transcript}"\n'
        f"{danger_body}\n"
        f'echo "DONE danger-wrapper" >> "{transcript}"\n',
        mode=0o755,
    )
    (repo / ".github" / "workflows").mkdir(parents=True)
    for workflow in ("quality.yml", "release.yaml"):
        safe_io.write_text_no_follow(repo / ".github" / "workflows" / workflow, "on: push\n")
    safe_io.write_text_no_follow(repo / ".pre-commit-config.yaml", "repos: []\n")
    safe_io.write_text_no_follow(repo / "src" / "check_models.py", "")
    subprocess.run(  # noqa: S603 - fixed git command on a test-created directory
        ["git", "init", "-q", str(repo)],  # noqa: S607 - git from PATH, as the gate uses it
        check=True,
    )

    def fake(path: Path, name: str, extra: str = "") -> None:
        safe_io.write_text_no_follow(
            path,
            "#!/bin/bash\n"
            f'echo "CALL {name} $*" >> "{transcript}"\n'
            f'echo "ENV {name} GIT_DIR=${{GIT_DIR-unset}} '
            "SKYLOS_GREP_BUDGET=${SKYLOS_GREP_BUDGET-unset} "
            "SKYLOS_NO_CLIPBOARD=${SKYLOS_NO_CLIPBOARD-unset} "
            f'NO_COLOR=${{NO_COLOR-unset}}" >> "{transcript}"\n' + extra,
            mode=0o755,
        )

    env_bin = tmp_path / "envs" / "mlx-vlm" / "bin"
    env_bin.mkdir(parents=True)
    for name in ("python", "ty", "pyrefly", "vulture"):
        fake(env_bin / name, name)
    fake(
        env_bin / "skylos",
        "skylos",
        "for ((i = 1; i <= $#; i++)); do\n"
        '    if [[ "${!i}" == "-o" ]]; then next=$((i + 1)); echo "{}" > "${!next}"; fi\n'
        "done\n"
        'if [[ " $* " == *" --format concise "* ]]; then\n'
        f"{quality_scan_body}\n"
        f'    echo "{_SKYLOS_ADVICE_LINE}"\n'
        "fi\n"
        "exit 0\n",
    )
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    for name in ("shellcheck", "markdownlint-cli2"):
        fake(fake_bin / name, name)
    base_env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "CONDA_ENV": "mlx-vlm",
        "CONDA_PREFIX": str(env_bin.parent),
    }
    with transcript.open("a", encoding="utf-8") as output:
        result = subprocess.run(  # noqa: S603 - fixed bash runs a copied repo script with fake tools
            ["/bin/bash", str(tools_dir / "run_quality_checks.sh"), *args],
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
            cwd=tmp_path,
            env=base_env | dict(env or {}),
            timeout=_SCRIPT_TIMEOUT_S,
        )
    return result.returncode, safe_io.read_text_no_follow(transcript).splitlines()


@pytest.mark.subprocess
@pytest.mark.parametrize("mode", ["--full", "--fast"])
def test_quality_gate_runs_skylos_once_gated_before_pytest(tmp_path: Path, mode: str) -> None:
    """One gated Skylos scan, the dependency scan and the danger wrapper all precede pytest."""
    status, lines = _run_quality_gate(tmp_path, mode)

    assert status == 0, "\n".join(lines)
    skylos_calls = [line for line in lines if line.startswith("CALL skylos ")]
    assert skylos_calls == [
        "CALL skylos . --quality --secrets --ai-defects --gate --no-upload --format concise",
        (
            "CALL skylos pyproject.toml --sca --json -o .skylos/skylos-dependency-scan.json "
            "--no-upload"
        ),
    ]
    for env_line in (line for line in lines if line.startswith("ENV skylos ")):
        assert "SKYLOS_GREP_BUDGET=300 SKYLOS_NO_CLIPBOARD=1 NO_COLOR=1" in env_line
    advisories = _first_line(
        lines,
        "CALL python -m tools.check_dependency_advisories .skylos/skylos-dependency-scan.json",
    )
    danger = [line for line in lines if line.startswith("CALL danger-wrapper ")]
    assert danger == (
        ["CALL danger-wrapper --full --gate"]
        if mode == "--full"
        else ["CALL danger-wrapper --full"]
    )
    pytest_call = _first_line(lines, "CALL python -m pytest")
    assert _first_line(lines, "CALL skylos . --quality") < advisories < pytest_call
    assert lines.index(danger[0]) < pytest_call
    # The dependency report is checked, then removed from the tree.
    assert not (tmp_path / "repo" / "src" / ".skylos" / "skylos-dependency-scan.json").exists()


def _wait_for(path: Path) -> str:
    """Bash that waits up to 10 s for ``path`` to exist."""
    return f'for _ in $(seq 200); do [ -e "{path}" ] && break; sleep 0.05; done'


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("mode", "heading"),
    [
        ("--full", "=== Skylos Danger Gate ==="),
        ("--fast", "=== Skylos Danger Advisory (fast, non-blocking) ==="),
    ],
)
def test_quality_gate_runs_the_danger_scan_alongside_the_quality_scan(
    tmp_path: Path, mode: str, heading: str
) -> None:
    """Both scans run at once; danger output follows the quality output; the SCA waits for both.

    The fake quality scan fails unless the danger wrapper has started while it
    is still running, and the danger wrapper waits for the quality scan to
    finish, so a gate that ran them one after the other would fail here.
    """
    danger_started = tmp_path / "danger-started"
    quality_done = tmp_path / "quality-done"
    status, lines = _run_quality_gate(
        tmp_path,
        mode,
        danger_body=(
            f'touch "{danger_started}"\n{_wait_for(quality_done)}\necho "danger wrapper output"'
        ),
        quality_scan_body=(
            f"{_wait_for(danger_started)}\n"
            f'[ -e "{danger_started}" ] || {{ echo "danger scan did not overlap"; exit 3; }}\n'
            f'touch "{quality_done}"'
        ),
    )

    assert status == 0, "\n".join(lines)
    quality_heading = lines.index("=== Skylos Quality Gate ===")
    advice_line = lines.index(_SKYLOS_ADVICE_LINE)
    danger_heading = lines.index(heading)
    danger_output = lines.index("danger wrapper output")
    sca_call = _first_line(lines, "CALL skylos pyproject.toml --sca")
    assert quality_heading < advice_line < danger_heading < danger_output < sca_call
    assert lines.index("DONE danger-wrapper") < sca_call


@pytest.mark.subprocess
@pytest.mark.parametrize("failing", ["danger", "quality"])
def test_quality_gate_fails_when_either_concurrent_skylos_scan_fails(
    tmp_path: Path, failing: str
) -> None:
    """Either scan's failure fails the gate before the SCA and pytest; danger output is shown."""
    status, lines = _run_quality_gate(
        tmp_path,
        "--full",
        danger_body=('echo "danger wrapper output"' + ("\nexit 1" if failing == "danger" else "")),
        quality_scan_body=('echo "quality finding"; exit 1' if failing == "quality" else ""),
    )

    assert status == 1, "\n".join(lines)
    assert lines.index("=== Skylos Danger Gate ===") < lines.index("danger wrapper output")
    assert not [line for line in lines if line.startswith("CALL skylos pyproject.toml")]
    assert not [line for line in lines if line.startswith("CALL python -m pytest")]
    if failing == "quality":
        assert "quality finding" in lines


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("mode", "final"),
    [("--full", "✅ All quality checks passed!"), ("--fast", "✅ Fast quality checks passed!")],
)
def test_quality_gate_lints_markdown_once_and_repeats_skylos_advice_at_the_end(
    tmp_path: Path, mode: str, final: str
) -> None:
    """Markdown is linted once, worktrees excluded, after pytest; advice precedes the pass line."""
    status, lines = _run_quality_gate(tmp_path, mode)

    assert status == 0, "\n".join(lines)
    markdownlint = [line for line in lines if line.startswith("CALL markdownlint-cli2 ")]
    assert len(markdownlint) == 1
    assert "!**/.worktrees/**" in markdownlint[0]
    assert lines.index(markdownlint[0]) > _first_line(lines, "CALL python -m pytest")
    assert lines[-1] == final
    advice = lines.index(
        "\u26a0\ufe0f  Skylos advice (passes the gate, not blocking; fix it or add a reasoned ignore):"
    )
    assert lines[advice + 1] == f"    {_SKYLOS_ADVICE_LINE}"
    assert advice > lines.index(markdownlint[0])


@pytest.mark.subprocess
def test_quality_gate_validates_every_workflow_file_by_glob(tmp_path: Path) -> None:
    """Both workflow files, whatever their extension, reach the syntax check."""
    status, lines = _run_quality_gate(tmp_path, "--full")

    assert status == 0, "\n".join(lines)
    syntax_call = next(line for line in lines if "check_file_syntax.py" in line)
    assert syntax_call.endswith(
        "/.github/workflows/quality.yml "
        f"{tmp_path}/repo/.github/workflows/release.yaml {tmp_path}/repo/.pre-commit-config.yaml"
    )


@pytest.mark.subprocess
def test_quality_gate_ignores_a_hook_exported_git_dir(tmp_path: Path) -> None:
    """Git exports GIT_DIR into hooks; no tool the gate runs from src/ may see it."""
    status, lines = _run_quality_gate(tmp_path, "--full", env={"GIT_DIR": str(tmp_path / "bogus")})

    assert status == 0, "\n".join(lines)
    env_lines = [line for line in lines if line.startswith("ENV ")]
    assert env_lines
    assert not [line for line in env_lines if "GIT_DIR=unset" not in line]
    # With the variable dropped, Pyrefly's target list comes from the real repository.
    assert next(line for line in lines if line.startswith("CALL pyrefly ")).endswith(
        f"{tmp_path}/repo/src/check_models.py"
    )


def test_setup_script_installs_the_declared_skylos_spec() -> None:
    """The conda setup script installs the Skylos spec pyproject declares, unpinned."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    dev_deps = pyproject["project"]["optional-dependencies"]["dev"]
    setup_script = (PKG_ROOT / "tools" / "setup_conda_env.sh").read_text(encoding="utf-8")

    skylos_specs = [dep for dep in dev_deps if dep.startswith("skylos")]
    assert len(skylos_specs) == 1
    assert f'"{skylos_specs[0]}"' in setup_script


@pytest.mark.subprocess
def test_skylos_dependency_scan_of_one_manifest_matches_the_whole_tree(tmp_path: Path) -> None:
    """A `pyproject.toml --sca` scan reports what a `. --sca` scan does.

    The quality gate's dependency scan targets pyproject.toml so Skylos does
    not repeat the source and dead-code analysis. That only holds while Skylos
    finds manifests by walking the project root whatever the target: here a
    second manifest sits in a subdirectory the target does not name. Version
    ranges, not pins, keep Skylos from querying OSV.
    """
    skylos = Path(sys.executable).parent / "skylos"
    found = str(skylos) if skylos.is_file() else shutil.which("skylos")
    if found is None:
        pytest.skip("skylos is not installed")
    skylos_path: str = found  # checkers do not carry narrowing into the nested helper
    # Skylos refuses to write a report through a symlinked parent (macOS /var).
    project = tmp_path.resolve() / "project"
    (project / "sub").mkdir(parents=True)
    (project / "pyproject.toml").write_text(
        '[project]\nname = "probe"\nversion = "0.1"\ndependencies = ["requests>=2"]\n',
        encoding="utf-8",
    )
    (project / "probe.py").write_text("import requests\n\nprint(requests)\n", encoding="utf-8")
    (project / "sub" / "requirements.txt").write_text("idna>=3\n", encoding="utf-8")

    (project / ".skylos").mkdir()

    def sca_report(target: str, name: str) -> dict[str, typing.Any]:
        report_path = project / ".skylos" / f"{name}.json"
        completed = subprocess.run(  # noqa: S603 - resolved skylos binary on a temp project
            [skylos_path, target, "--sca", "--json", "-o", str(report_path), "--no-upload"],
            cwd=project,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            env={**os.environ, "SKYLOS_NO_CLIPBOARD": "1"},
        )
        assert report_path.is_file(), completed.stderr[-2000:]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert isinstance(report, dict)
        return report

    whole_tree = sca_report(".", "whole-tree")
    one_manifest = sca_report("pyproject.toml", "one-manifest")

    assert one_manifest["analysis_summary"]["sca_coverage"]["supported_manifest_count"] == 2
    assert (
        one_manifest["analysis_summary"]["sca_coverage"]
        == whole_tree["analysis_summary"]["sca_coverage"]
    )
    assert one_manifest["dependency_vulnerabilities"] == whole_tree["dependency_vulnerabilities"]


def _run_danger_wrapper(
    tmp_path: Path, *args: str, github_env: Mapping[str, str] | None = None
) -> tuple[int, list[str]]:
    """Run the real danger wrapper with Skylos faked; return its status and Skylos calls.

    Each call is logged as ``skylos <arguments>``; a call with ``-o`` gets an
    empty danger report at that path. The wrapper reacts to GitHub Actions
    variables (a step summary, a PR base), so the caller's ``GITHUB_*`` are
    dropped and only ``github_env`` is set: the result is the same locally and
    in CI.
    """
    repo_root = tmp_path / "repo"
    tools_dir = repo_root / "src" / "tools"
    tools_dir.mkdir(parents=True)
    script = tools_dir / SKYLOS_DANGER_ADVISORY_SCRIPT.name
    script.write_bytes(SKYLOS_DANGER_ADVISORY_SCRIPT.read_bytes())
    (tools_dir / "__init__.py").write_text("", encoding="utf-8")
    # The report filter and the packaged file helpers it imports, as siblings under src/.
    (repo_root / "src" / "check_models_data").mkdir()
    for helper_name in (
        "tools/filter_danger_report.py",
        "check_models_data/__init__.py",
        "check_models_data/safe_io.py",
    ):
        (repo_root / "src" / helper_name).write_bytes((PKG_ROOT / helper_name).read_bytes())
    call_log = tmp_path / "skylos-calls.log"
    (tools_dir / "common_quality.sh").write_text(
        dedent(
            """\
            quality_repo_root() { printf '%s\\n' "$TEST_REPO_ROOT"; }
            quality_setup_python() {
                QUALITY_PYTHON="$TEST_PYTHON"
                export QUALITY_PYTHON
            }
            quality_require_python_tool() { return 0; }
            quality_run_python_tool() {
                printf '%s\\n' "$*" >> "$TEST_CALL_LOG"
                shift
                while [ "$#" -gt 0 ]; do
                    if [ "$1" = "-o" ]; then
                        printf '{"danger":[]}\\n' > "$2"
                        break
                    fi
                    shift
                done
            }
            quality_run_skylos() { quality_run_python_tool skylos "$@"; }
            """
        ),
        encoding="utf-8",
    )

    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs a test-copied script
        ["/bin/bash", str(script), *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo_root,
        env={
            **{k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")},
            **(github_env or {}),
            "TEST_REPO_ROOT": str(repo_root),
            "TEST_PYTHON": sys.executable,
            "TEST_CALL_LOG": str(call_log),
        },
        timeout=_SCRIPT_TIMEOUT_S,
    )

    calls = call_log.read_text(encoding="utf-8").splitlines() if call_log.exists() else []
    assert result.returncode == 0, result.stderr or result.stdout
    return result.returncode, calls


@pytest.mark.subprocess
def test_skylos_danger_scan_excludes_third_party_worktrees(tmp_path: Path) -> None:
    """The real wrapper must pass its worktree exclusion to the scanner process."""
    _status, calls = _run_danger_wrapper(tmp_path, "--full", "--gate")

    scan_call = next(line for line in calls if "--danger --json" in line)
    assert "--exclude .worktrees" in scan_call


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("args", "github_env", "gate_call", "llm"),
    [
        (("--full",), {}, "skylos cicd gate --input {report} --advisory", False),
        (("--full", "--gate"), {}, "skylos cicd gate --input {report}", False),
        (("--full", "--llm"), {}, "skylos cicd gate --input {report} --advisory", True),
        (
            ("--full", "--gate"),
            {"GITHUB_STEP_SUMMARY": "summary.md"},
            "skylos cicd gate --input {report} --summary",
            False,
        ),
    ],
    ids=["advisory", "gate", "llm", "gate-in-actions"],
)
def test_skylos_danger_wrapper_annotates_then_gates_in_each_mode(
    tmp_path: Path,
    args: tuple[str, ...],
    github_env: dict[str, str],
    gate_call: str,
    *,
    llm: bool,
) -> None:
    """Scan, annotate at medium severity, gate (advisory unless --gate), then the LLM report.

    Under GitHub Actions (a step summary file) the gate also writes the summary.
    """
    _status, calls = _run_danger_wrapper(tmp_path, *args, github_env=github_env)

    scan = next(line for line in calls if " --danger --json " in line)
    report = scan.split(" -o ", 1)[1].split()[0]
    annotate = calls.index(f"skylos cicd annotate --input {report} --severity medium")
    gate = calls.index(gate_call.format(report=report))
    assert calls.index(scan) < annotate < gate
    llm_calls = [line for line in calls if " --llm " in line]
    if llm:
        assert llm_calls == [
            (
                "skylos . --danger --llm -o .skylos/skylos-danger-advisory.llm.txt "
                "--no-upload --exclude .worktrees"
            )
        ]
        assert calls.index(llm_calls[0]) > gate
    else:
        assert llm_calls == []


@pytest.mark.subprocess
def test_skylos_verify_script_runs_from_the_repo_root_with_project_context(
    tmp_path: Path,
) -> None:
    """Arguments pass through to ``skylos verify . --project-context`` run at the repo root."""
    tools_dir = tmp_path / "repo" / "src" / "tools"
    tools_dir.mkdir(parents=True)
    for name in (SKYLOS_VERIFY_SCRIPT.name, "common_quality.sh"):
        shutil.copy2(PKG_ROOT / "tools" / name, tools_dir / name)
    env_bin = tmp_path / "envs" / "mlx-vlm" / "bin"
    env_bin.mkdir(parents=True)
    call_log = tmp_path / "calls.log"
    safe_io.write_text_no_follow(env_bin / "python", "#!/bin/bash\n", mode=0o755)
    safe_io.write_text_no_follow(
        env_bin / "skylos",
        f'#!/bin/bash\necho "$PWD :: $* :: ${{SKYLOS_NO_CLIPBOARD-unset}}" >> "{call_log}"\n',
        mode=0o755,
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "CONDA_ENV": "mlx-vlm",
        "CONDA_PREFIX": str(env_bin.parent),
    }
    script = tools_dir / SKYLOS_VERIFY_SCRIPT.name

    result = _run_bash_script(
        f'bash "{script}" --file src/check_models.py --range 10:20', env=env, cwd=tmp_path
    )
    no_args = _run_bash_script(f'bash "{script}"', env=env, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert call_log.read_text(encoding="utf-8").splitlines() == [
        (
            f"{tmp_path / 'repo'} :: verify . --project-context --file src/check_models.py "
            "--range 10:20 :: 1"
        )
    ]
    assert no_args.returncode == 2
    assert "Usage: bash tools/run_skylos_verify.sh" in no_args.stderr


def test_defusedxml_probe_is_a_real_import_without_suppression() -> None:
    """Defusedxml is bound as a nullable module: scanner-visible, no lint suppression.

    A bare ``find_spec`` probe hid the dependency from static dependency
    scanners (SKY-U005 false positive), while a plain guarded import needed an
    F401 suppression. Binding the module (the psutil pattern) satisfies both.
    """
    check_models_source = (PKG_ROOT / "check_models.py").read_text(encoding="utf-8")
    defusedxml_probe = check_models_source[
        check_models_source.index("defusedxml is required") : check_models_source.index(
            "def _raise_mlx_vlm_missing",
        )
    ]

    assert "import defusedxml.ElementTree as _DefusedElementTree" in defusedxml_probe
    assert "defusedxml_etree = _DefusedElementTree" in defusedxml_probe
    assert 'find_spec("defusedxml.ElementTree")' not in defusedxml_probe
    assert "F401" not in defusedxml_probe
    assert "noqa" not in defusedxml_probe
    assert check_models._defusedxml_available is (check_models.defusedxml_etree is not None)


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("scan_output", "scan_status", "expected_advice"),
    [
        pytest.param("Quality Gate: PASSED\n", 0, None, id="clean"),
        pytest.param(
            "check_models.py:6018  SKY-P401  unbounded read\nQuality Gate: PASSED\n",
            0,
            "    check_models.py:6018  SKY-P401  unbounded read",
            id="advice",
        ),
        pytest.param(
            "tools/my helper.py:12  SKY-P401  unbounded read\nQuality Gate: PASSED\n",
            0,
            "    tools/my helper.py:12  SKY-P401  unbounded read",
            id="advice-path-with-space",
        ),
        pytest.param(
            "check_models.py:1  SKY-Q301  too complex\nQuality Gate: FAILED\n",
            2,
            None,
            id="scanner-failure",
        ),
    ],
)
def test_skylos_quality_gate_wrapper_repeats_advice_and_keeps_failures(
    tmp_path: Path,
    scan_output: str,
    scan_status: int,
    expected_advice: str | None,
) -> None:
    """The gate shows Skylos's output, repeats passing findings, and keeps its status."""
    scan_file = tmp_path / "scan.txt"
    scan_file.write_text(scan_output, encoding="utf-8")
    run_script = tmp_path / "run_skylos_gate.sh"
    run_script.write_text(
        dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            cd \"{PKG_ROOT}\"
            source tools/common_quality.sh
            quality_run_skylos() {{
                cat \"{scan_file}\"
                return {scan_status}
            }}
            quality_run_skylos_quality_gate
            echo "=== end ==="
            quality_print_skylos_advice
            """
        ),
        encoding="utf-8",
    )

    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs a test-created script
        ["/bin/bash", str(run_script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=PKG_ROOT,
    )

    assert result.returncode == scan_status, result.stderr
    assert result.stdout.startswith(scan_output)
    if scan_status:
        assert "=== end ===" not in result.stdout
        return
    reminder = result.stdout.split("=== end ===\n", 1)[1]
    if expected_advice is None:
        assert not reminder
    else:
        assert reminder.startswith("\u26a0\ufe0f  Skylos advice (passes the gate, not blocking")
        assert f"\n{expected_advice}\n" in reminder


@pytest.mark.subprocess
def test_pyrefly_quality_gate_fails_on_warnings(tmp_path: Path) -> None:
    """The quality helper should treat Pyrefly warnings as gate failures."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    fake_python = fake_bin / "python"
    fake_python.symlink_to(Path(sys.executable).resolve())

    fake_pyrefly = fake_bin / "pyrefly"
    fake_pyrefly.write_text(
        dedent(
            """\
            #!/usr/bin/env bash
            echo ' INFO Checking project configured at `fake`'
            echo ' WARN synthetic warning [test-warning]'
            echo ' INFO 0 errors'
            exit 0
            """
        ),
        encoding="utf-8",
    )
    fake_pyrefly.chmod(0o755)

    output_log = tmp_path / "pyrefly.log"
    run_script = tmp_path / "run_pyrefly_gate.sh"
    run_script.write_text(
        dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            cd \"{PKG_ROOT}\"
            source tools/common_quality.sh
            QUALITY_PYTHON=\"{fake_python}\"
            QUALITY_PYTHON_SOURCE=\"synthetic-test\"
            if quality_run_pyrefly_check > \"{output_log}\" 2>&1; then
                pyrefly_gate_status=0
            else
                pyrefly_gate_status=$?
            fi
            cat \"{output_log}\"
            test \"$pyrefly_gate_status\" -eq 1
            """
        ),
        encoding="utf-8",
    )
    run_script.chmod(0o755)
    bash_path = Path("/bin/bash")

    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs a test-created script
        [str(bash_path), str(run_script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=PKG_ROOT,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert "WARN synthetic warning [test-warning]" in result.stdout
    assert "Pyrefly emitted warnings; treat warnings as quality failures." in result.stdout


@pytest.mark.subprocess
def test_pyrefly_gate_finds_type_errors_in_a_hidden_linked_worktree(tmp_path: Path) -> None:
    """The real gate and the real Pyrefly see every file of a worktree under a hidden directory.

    Agent worktrees live in ``.claude/worktrees/*``: a hidden directory that
    the parent repository's ``.git/info/exclude`` ignores. A checker that
    honoured either would find nothing to check there and pass. The gate must
    pass a clean worktree and fail one with a type error, in a tracked file
    and in a file git does not yet track.
    """
    repo = tmp_path / "repo"
    (repo / "src" / "tools").mkdir(parents=True)
    for name in ("pyproject.toml", "tools/common_quality.sh"):
        (repo / "src" / name).write_bytes((PKG_ROOT / name).read_bytes())
    safe_io.write_text_no_follow(
        repo / "src" / "tracked_module.py",
        '"""Tracked module."""\n\nVALUE: int = 1\n',
    )
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial")
    safe_io.write_text_no_follow(repo / ".git" / "info" / "exclude", ".claude/\n", append=True)
    worktree = repo / ".claude" / "worktrees" / "probe"
    _git(repo, "worktree", "add", "-q", str(worktree), "-b", "probe")

    def run_gate() -> subprocess.CompletedProcess[str]:
        return _run_bash_script(
            "source tools/common_quality.sh\n"
            'QUALITY_PYTHON="$1"\n'
            "QUALITY_PYTHON_SOURCE=synthetic-test\n"
            "quality_run_pyrefly_check\n",
            "_",
            sys.executable,
            cwd=worktree / "src",
        )

    clean = run_gate()
    assert clean.returncode == 0, clean.stdout + clean.stderr
    # The gate names its targets itself (git ls-files) rather than leaving discovery to Pyrefly.
    assert f"check targets: {worktree / 'src' / 'tracked_module.py'}" in clean.stdout

    safe_io.write_text_no_follow(
        worktree / "src" / "tracked_module.py",
        'WRONG: int = "tracked file error"\n',
        append=True,
    )
    safe_io.write_text_no_follow(
        worktree / "src" / "tools" / "untracked_module.py",
        '"""Untracked module."""\n\nfrom tracked_module import VALUE\n\n'
        'COPY: int = VALUE\nALSO_WRONG: int = "untracked file error"\n',
    )
    broken = run_gate()
    assert broken.returncode == 1, broken.stdout + broken.stderr
    assert "`Literal['tracked file error']` is not assignable to `int`" in broken.stdout
    assert "`Literal['untracked file error']` is not assignable to `int`" in broken.stdout
    # The sibling import resolved inside the worktree, so those are the only findings.
    assert broken.stdout.count("ERROR ") == len(("tracked", "untracked"))


def _update_script_function(name: str) -> str:
    """Extract one top-level shell function body from update.sh."""
    update_script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    match = re.search(
        rf"^{re.escape(name)}\(\) \{{\n.*?^\}}\n", update_script, re.DOTALL | re.MULTILINE
    )
    assert match is not None, name
    return match.group(0)


def _update_script_checkout_constants() -> str:
    """Return update.sh's shipped checkout constants as shell text.

    ``CHECKOUT_PARENT`` is derived from ``SCRIPT_DIR``, so a driver sets that
    first. Functions extracted with ``_update_script_function`` read both.
    """
    update_script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    lines = [
        line
        for line in update_script.splitlines()
        if line.startswith(("LOCAL_MLX_REPOS=", "CHECKOUT_PARENT="))
    ]
    assert len(lines) == 2, lines
    return "\n".join(lines) + "\n"


def _run_bash_script(
    script: str,
    *args: str,
    check: bool = False,
    env: typing.Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run shell text under the fixed ``/bin/bash -c`` and capture its output.

    Callers build ``script`` from shell functions extracted from this
    repository's tracked scripts plus their own literals; ``args`` become the
    script's ``$0``, ``$1`` and so on.
    """
    return subprocess.run(  # noqa: S603 - fixed /bin/bash runs this repository's shell functions  # skylos: ignore[SKY-D212] only this module's tests call it, with repository shell text.
        ["/bin/bash", "-c", script, *args],
        capture_output=True,
        text=True,
        check=check,
        env=env,
        cwd=cwd,
        timeout=_SCRIPT_TIMEOUT_S,
    )


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        pytest.param("0 1 0 1 1", "skip", id="unchanged-clean-verified"),
        pytest.param("0 1 1 1 1", "rebuild", id="unchanged-dirty"),
        pytest.param("0 0 0 1 1", "rebuild", id="changed-head"),
        pytest.param("0 1 0 0 1", "rebuild", id="wrong-editable-origin"),
        pytest.param("1 1 0 1 1", "rebuild", id="force-reinstall"),
        pytest.param("0 1 0 1 0", "rebuild", id="metal-compiler-changed"),
    ],
)
def test_update_script_rebuild_decision(inputs: str, expected: str) -> None:
    """A rebuild is skipped only for an unchanged, clean, verified checkout.

    ``inputs`` is force, unchanged, dirty, verified, toolchain. The metallib is
    also a product of the Metal compiler, so an Xcode upgrade
    behind an unchanged HEAD must rebuild as well.

    A dirty checkout can leave modified C++, Metal, or packaging inputs
    behind an unchanged HEAD, so the compiled extension in use would predate
    the source the provenance claims; it must always rebuild.
    """
    function = _update_script_function("mlx_repo_rebuild_decision")
    result = _run_bash_script(f"{function}\nmlx_repo_rebuild_decision {inputs}", check=True)
    assert result.stdout.strip() == expected


_HEAD_255328713 = "2553287133a" + "0" * 29


@pytest.mark.parametrize(
    ("runtime", "metadata", "expected_status", "reason"),
    [
        ("0.32.4.dev20261002+255328713", "0.32.4.dev20261002+255328713", 0, ""),
        (
            "0.32.3.dev20260927+02ce1fb6a",
            "0.32.3.dev20260927+02ce1fb6a",
            1,
            "compiled mlx.core reports 0.32.3.dev20260927+02ce1fb6a",
        ),
        # A stale extension that still imports beside current metadata.
        (
            "0.32.3.dev20260927+02ce1fb6a",
            "0.32.4.dev20261002+255328713",
            1,
            "compiled mlx.core reports 0.32.3.dev20260927+02ce1fb6a",
        ),
        (
            "0.32.4.dev20261002+255328713",
            "0.32.3.dev20260927+02ce1fb6a",
            1,
            "mlx package metadata reports 0.32.3.dev20260927+02ce1fb6a",
        ),
        ("0.32.4", "0.32.4.dev20261002+255328713", 1, "compiled mlx.core reports 0.32.4,"),
        (None, "0.32.4.dev20261002+255328713", 1, "mlx.core does not import"),
    ],
)
def test_update_script_skips_a_rebuild_only_for_the_checkouts_own_build(
    *, runtime: str | None, metadata: str, expected_status: int, reason: str
) -> None:
    """Both the loaded binary and pip's record must be builds of checkout HEAD.

    Regressions: a lost mlx.core behind an unchanged pull was "verified" and
    skipped; and pip metadata alone passed a stale extension that still imports.
    """
    function = _update_script_function("installed_build_matches_checkout")
    python_stub = f"echo '{runtime}'" if runtime is not None else "return 1"
    stubs = (
        f"python() {{ {python_stub}; }}\n"
        f"get_installed_distribution_version() {{ echo '{metadata}'; }}\n"
        f"git() {{ echo '{_HEAD_255328713}'; }}\n"
    )
    result = _run_bash_script(f"{stubs}{function}\ninstalled_build_matches_checkout mlx /repo")
    assert result.returncode == expected_status
    assert reason in result.stdout
    other_package = _run_bash_script(
        f"{function}\ninstalled_build_matches_checkout other-pkg /repo"
    )
    assert other_package.returncode == 0


@pytest.mark.parametrize(
    ("declared", "installed", "expected_status", "reason"),
    [
        pytest.param("0.7.11", "0.7.11", 0, "", id="consistent"),
        # A failed editable reinstall left the previous dist-info behind while
        # the .pth already imported the pulled checkout (2026-10-28); the next
        # run's pull was a no-op on a clean checkout, so without this check
        # the skew never healed.
        pytest.param(
            "0.7.11",
            "0.7.10",
            1,
            "mlx-vlm package metadata reports 0.7.10, not the 0.7.11 the checkout declares",
            id="stale-dist-info",
        ),
        pytest.param(
            None,
            "0.7.10",
            1,
            "not the <unknown> the checkout declares",
            id="undeclared-version",
        ),
    ],
)
def test_update_script_rebuild_check_compares_mlx_vlm_declared_version(
    tmp_path: Path, declared: str | None, installed: str, expected_status: int, reason: str
) -> None:
    """mlx-vlm's pip-recorded version must match the checkout's declared one."""
    repo = tmp_path / "mlx-vlm"
    (repo / "mlx_vlm").mkdir(parents=True)
    if declared is not None:
        safe_io.write_text_no_follow(
            repo / "mlx_vlm" / "version.py", f'__version__ = "{declared}"\n'
        )
    function = _update_script_function("installed_build_matches_checkout")
    stubs = f"get_installed_distribution_version() {{ echo '{installed}'; }}\n"
    result = _run_bash_script(
        f'{stubs}{function}\ninstalled_build_matches_checkout mlx-vlm "$1"', "_", str(repo)
    )
    assert result.returncode == expected_status
    assert reason in result.stdout


def _conflict_probe(function_name: str, repo: Path) -> list[str]:
    """Run one extracted update.sh detector against a repo; return the paths it reports."""
    function = _update_script_function(function_name)
    result = _run_bash_script(
        f'set -euo pipefail\n{function}\n{function_name} "$1"',
        "_",
        str(repo),
        check=True,  # nothing found must not trip errexit/pipefail
    )
    return [line.removeprefix(f"{repo}/") for line in result.stdout.splitlines()]


def test_update_script_flags_conflict_copies_only_with_evidence(tmp_path: Path) -> None:
    """A numbered name alone is legitimate; one beside its original is only suspected."""
    repo = tmp_path / "repo"
    subprocess.run(  # noqa: S603 - fixed git command on a test-created directory
        ["git", "init", "-q", str(repo)],  # noqa: S607 - git from PATH, as update.sh uses it
        check=True,
    )
    for name in ("ops.py", "ops 2.py", "experiment 2.py", "notes 3"):
        safe_io.write_text_no_follow(repo / name, "x\n")
    assert _conflict_probe("find_suspected_conflict_copies", repo) == ["ops 2.py"]
    assert _conflict_probe("find_malformed_git_refs", repo) == []

    refs = repo / ".git" / "refs" / "heads"
    refs.mkdir(parents=True, exist_ok=True)
    safe_io.write_text_no_follow(refs / "main", "a" * 40 + "\n")
    safe_io.write_text_no_follow(refs / "main 2", "b" * 40 + "\n")
    assert _conflict_probe("find_malformed_git_refs", repo) == [".git/refs/heads/main 2"]


_PROBE_FAKE_MLX_VERSION = "0.32.4.dev20261002+abc1234"


def _run_probe_python_next(
    tmp_path: Path,
    *,
    fail_regex: str = "",
    **probe_env: str,
) -> tuple[subprocess.CompletedProcess[str], list[str], Path]:
    """Run probe_python_next.sh against fake conda/python; return result, call log, mlx repo.

    The fake interpreter logs each call as ``PY[<cwd>] <args>`` (plus the
    contents of any ``--constraint`` file) and fails when its arguments match
    ``fail_regex``. The mlx checkout is a real one-commit git repo, so the
    script's clone step runs for real.
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    call_log = tmp_path / "calls.log"
    fake_py = fake_bin / "python3.15"
    safe_io.write_text_no_follow(
        fake_py,
        dedent(
            f"""\
            #!/bin/bash
            printf 'PY[%s] %s\\n' "$PWD" "$*" >> "{call_log}"
            prev=""
            for arg in "$@"; do
                if [[ "$prev" == "--constraint" ]]; then
                    printf 'CONSTRAINT %s\\n' "$(cat "$arg")" >> "{call_log}"
                fi
                prev="$arg"
            done
            if [[ "${{1:-}}" == "-" ]]; then cat > /dev/null; fi
            if [[ -n "$FAKE_FAIL" ]] && printf '%s' "$*" | grep -qE -- "$FAKE_FAIL"; then
                exit 1
            fi
            case "${{1:-}}:${{2:-}}" in
                -V:*) echo "Python 3.15.0" ;;
                -c:*tomllib*) exec "{sys.executable}" "$@" ;;
                -c:*importlib.metadata*) echo "{_PROBE_FAKE_MLX_VERSION}" ;;
            esac
            """,
        ),
        mode=0o755,
    )
    safe_io.write_text_no_follow(
        fake_bin / "conda",
        dedent(
            f"""\
            #!/bin/bash
            case "$1" in
                env) printf 'base  /opt/conda\\nmlx-vlm-315  /opt/conda/envs/mlx-vlm-315\\n'
                     exit "${{FAKE_ENV_LIST_STATUS:-0}}" ;;
                run) if [[ "$*" == *sys.executable* ]]; then echo "{fake_py}"; else echo "Python 3.14.9"; fi ;;
                *) echo "unexpected conda $*" >&2; exit 2 ;;
            esac
            """,
        ),
        mode=0o755,
    )

    mlx_repo = tmp_path / "mlx"
    git = ["git", "-C", str(mlx_repo), "-c", "user.name=probe", "-c", "user.email=probe@test"]
    subprocess.run(  # noqa: S603 - fixed git command on a test-created directory
        ["git", "init", "-q", str(mlx_repo)],  # noqa: S607 - git from PATH, as the probe uses it
        check=True,
    )
    safe_io.write_text_no_follow(mlx_repo / "setup.py", "# placeholder\n")
    subprocess.run([*git, "add", "setup.py"], check=True)  # noqa: S603 - fixed git command on a test repo
    subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)  # noqa: S603 - fixed git command on a test repo

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    base_env = {
        k: v for k, v in os.environ.items() if not k.startswith(("PROBE_", "CONDA_DEFAULT"))
    }
    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs the shipped probe with fakes
        ["/bin/bash", str(PKG_ROOT / "tools" / "probe_python_next.sh")],
        capture_output=True,
        text=True,
        check=False,
        env={
            **base_env,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "TMPDIR": str(scratch),
            "PROBE_PYTHON": "3.15",
            "PROBE_MLX_REPO": str(mlx_repo),
            "FAKE_FAIL": fail_regex,
            **probe_env,
        },
    )
    assert not list(scratch.iterdir()), "probe left its temp dir behind"
    calls = safe_io.read_text_no_follow(call_log).splitlines() if call_log.exists() else []
    return result, calls, mlx_repo


def _probe_call_index(calls: list[str], needle: str) -> int:
    return next(i for i, line in enumerate(calls) if needle in line)


def test_probe_python_next_stops_on_failed_env_list(tmp_path: Path) -> None:
    result, calls, _ = _run_probe_python_next(
        tmp_path, FAKE_ENV_LIST_STATUS="7", PROBE_RECREATE="1"
    )
    assert result.returncode == 7
    assert "Removing existing" not in result.stdout
    assert "Creating" not in result.stdout
    assert not calls


def test_probe_python_next_builds_mlx_in_a_clone_before_the_pypi_install(tmp_path: Path) -> None:
    """With PROBE_SOURCE_BUILD=1 a missing mlx wheel must not hide the source-build result.

    The build runs first, in a throwaway clone (an in-place build would
    overwrite the dylib and metallib the working env loads), and the project
    install is constrained to that build.
    """
    result, calls, mlx_repo = _run_probe_python_next(tmp_path, PROBE_SOURCE_BUILD="1")
    assert result.returncode == 0, result.stdout + result.stderr

    build = _probe_call_index(calls, "-m pip install -q .")
    project = _probe_call_index(calls, "[extras]")
    assert build < project
    assert calls[build].startswith(f"PY[{tmp_path / 'scratch'}/")
    assert "--no-build-isolation" not in calls[build]
    assert "--constraint" in calls[project]
    assert calls[project + 1] == f"CONSTRAINT mlx=={_PROBE_FAKE_MLX_VERSION}"
    assert "Core: viable, including the mlx source build" in result.stdout

    status = subprocess.run(  # noqa: S603 - fixed git command on a test repo
        ["git", "-C", str(mlx_repo), "status", "--porcelain", "--ignored"],  # noqa: S607 - git from PATH
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout == ""


@pytest.mark.parametrize(
    ("env", "fail_regex", "outcome"),
    [
        pytest.param(
            {"PROBE_SOURCE_BUILD": "1"},
            r"install -q \.$",
            (
                1,
                ["mlx source build FAILED", "Core: not viable yet"],
                "[extras]",
            ),
            id="failed-build-skips-pypi-install",
        ),
        pytest.param(
            {},
            r"\[extras\]",
            (
                1,
                ["PROBE_SOURCE_BUILD=1 builds it from the local checkout", "Core: not viable yet"],
                "-m pytest",
            ),
            id="missing-wheel-points-at-source-build",
        ),
        pytest.param(
            {"PROBE_TORCH": "1"},
            "torchvision>=",
            (
                0,
                [
                    "torch extra unavailable: about half the roster would fail",
                    "Core: viable from PyPI",
                ],
                "",
            ),
            id="torch-failure-stays-outside-core-verdict",
        ),
        pytest.param(
            {"PROBE_TORCH": "1"},
            r"\[extras\]",
            (
                1,
                ["Core: not viable yet", "Torch extra: available"],
                "",
            ),
            id="torch-checked-even-when-core-fails",
        ),
    ],
)
def test_probe_python_next_verdicts(
    tmp_path: Path,
    env: dict[str, str],
    fail_regex: str,
    outcome: tuple[int, list[str], str],
) -> None:
    """Each check's failure is reported, gates only the checks that need it, and torch never sets the exit."""
    returncode, expected, absent = outcome
    result, calls, _ = _run_probe_python_next(tmp_path, fail_regex=fail_regex, **env)
    assert result.returncode == returncode, result.stdout + result.stderr
    for text in expected:
        assert text in result.stdout
    if absent:
        assert not any(absent in line for line in calls)


def test_probe_python_next_torch_check_installs_the_pyproject_extra(tmp_path: Path) -> None:
    """The torch check installs exactly the torch extra's requirements, without the project."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    torch_extra = pyproject["project"]["optional-dependencies"]["torch"]

    result, calls, _ = _run_probe_python_next(tmp_path, PROBE_TORCH="1")
    assert result.returncode == 0, result.stdout + result.stderr
    torch_install = calls[_probe_call_index(calls, "torchvision>=")]
    assert torch_install.endswith("-m pip install -q " + " ".join(torch_extra))
    assert "Torch extra: available" in result.stdout
    assert "--index-url" not in "\n".join(calls)


def test_probe_python_next_torch_check_falls_back_to_the_pytorch_index(tmp_path: Path) -> None:
    """Torch wheels on PyTorch's own index only (as for 3.15) are found and named as such.

    Only the torch packages come from that index, with --no-deps because
    --index-url also governs dependency resolution; the rest of the extra and
    the torch packages' own dependencies then resolve from PyPI.
    """
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    torch_extra = pyproject["project"]["optional-dependencies"]["torch"]
    torch_family = [
        req for req in torch_extra if re.match(r"(torch|torchvision|torchaudio)\b(?![-_.])", req)
    ]
    rest = [req for req in torch_extra if req not in torch_family]
    assert torch_family
    assert rest

    # Fail only the first, all-PyPI install of the whole extra.
    pypi_only = " ".join(torch_extra).replace(".", r"\.") + "$"
    result, calls, _ = _run_probe_python_next(tmp_path, fail_regex=pypi_only, PROBE_TORCH="1")
    assert result.returncode == 0, result.stdout + result.stderr

    index_install = _probe_call_index(calls, "--index-url")
    assert calls[index_install].endswith(
        "-m pip install -q --no-deps --index-url https://download.pytorch.org/whl/cpu "
        + " ".join(torch_family)
    )
    assert calls[index_install + 1].endswith("-m pip install -q " + " ".join(rest + torch_family))
    assert "--index-url" not in calls[index_install + 1]
    assert "Torch extra: available from https://download.pytorch.org/whl/cpu only" in result.stdout
    assert "Core: viable from PyPI" in result.stdout


def test_probe_python_next_rejects_a_non_https_torch_index(tmp_path: Path) -> None:
    """PROBE_TORCH_INDEX reaches pip; anything but a plain https URL stops the probe first."""
    result, calls, _ = _run_probe_python_next(
        tmp_path, PROBE_TORCH="1", PROBE_TORCH_INDEX="http://example.test/simple"
    )
    assert result.returncode == 1
    assert "PROBE_TORCH_INDEX must be a plain https:// URL" in result.stderr
    assert calls == []


def test_stale_pip_backups_are_removed_and_everything_else_is_left(tmp_path: Path) -> None:
    """Only pip's ``~name`` leftovers go; a symlink with that name is reported, not removed."""
    site = tmp_path / "site-packages"
    (site / "~umpy").mkdir(parents=True)
    safe_io.write_text_no_follow(site / "~umpy" / "__init__.py", "")
    safe_io.write_text_no_follow(site / "~-stale.dist-info", "leftover file\n")
    (site / "numpy").mkdir()
    outside = tmp_path / "kept-target"
    outside.mkdir()
    (site / "~linked").symlink_to(outside, target_is_directory=True)

    removed, skipped = update_helpers.remove_stale_pip_backups([site, tmp_path / "no-such-dir"])

    assert [path.name for path in removed] == ["~-stale.dist-info", "~umpy"]
    assert [path.name for path in skipped] == ["~linked"]
    assert sorted(path.name for path in site.iterdir()) == ["numpy", "~linked"]
    assert outside.is_dir()


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("setting", "expected"),
    [("1", ""), ("0", "Skipping stale pip invalid-distribution cleanup")],
    ids=["runs-the-helper", "opt-out"],
)
def test_update_pip_backup_cleanup_step_runs_the_checked_helper(
    tmp_path: Path, setting: str, expected: str
) -> None:
    """update.sh's step reaches the helper by path from another directory, or skips on request.

    The interpreter is one whose site-packages is an empty directory, so the
    step has something real to scan and nothing to remove.
    """
    venv_python = tmp_path / "python"
    safe_io.write_text_no_follow(
        venv_python,
        "#!/bin/bash\n"
        f'echo "helper: $(basename "$1") $2" >> "{tmp_path / "calls.log"}"\n'
        f'exec "{sys.executable}" "$@"\n',
        mode=0o755,
    )
    driver = (
        f'SCRIPT_DIR="{PKG_ROOT / "tools"}"\n'
        f'python() {{ "{venv_python}" "$@"; }}\n'
        f"{_update_script_function('cleanup_pip_invalid_distribution_backups')}"
        "cleanup_pip_invalid_distribution_backups\n"
    )
    result = _run_bash_script(
        driver,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "CLEAN_PIP_INVALID_DISTS": setting},
    )

    assert result.returncode == 0, result.stderr
    assert "Unable to clean" not in result.stdout
    assert expected in result.stdout
    calls = tmp_path / "calls.log"
    if setting == "1":
        assert safe_io.read_text_no_follow(calls) == "helper: update_helpers.py clean-pip-backups\n"
    else:
        assert not calls.exists()


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("fake_output", "fake_status", "passes", "message"),
    [
        ("Hello! How can I help you today?", 0, True, "Local MLX runtime smoke passed"),
        ("Hel\ufffd\ufffd", 0, False, "did not produce the expected deterministic output"),
        ("Metal library not found", 3, False, "Local MLX runtime smoke failed"),
    ],
    ids=["expected-output", "wrong-output", "generate-fails"],
)
def test_update_local_backend_smoke_judges_the_generate_run(
    tmp_path: Path, fake_output: str, fake_status: int, *, passes: bool, message: str
) -> None:
    """The smoke step passes only when ``mlx_vlm generate`` succeeds with the expected text."""
    fake_package = tmp_path / "fake-site" / "mlx_vlm"
    safe_io.write_text_no_follow(fake_package / "__init__.py", "")
    safe_io.write_text_no_follow(
        fake_package / "__main__.py",
        "import sys\n"
        'print("ARGS", sys.argv[1:])\n'
        f"print({fake_output!r})\n"
        f"raise SystemExit({fake_status})\n",
    )
    driver = (
        f'SCRIPT_DIR="{PKG_ROOT / "tools"}"\n'
        f'python() {{ "{sys.executable}" "$@"; }}\n'
        f"{_update_script_function('run_local_mlx_backend_smoke')}"
        "run_local_mlx_backend_smoke\n"
    )
    result = _run_bash_script(
        driver,
        cwd=tmp_path,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(fake_package.parent),
            "PYTHONIOENCODING": "utf-8",
            # Force: the cache probe for the real model is not part of this test.
            "MLX_LOCAL_BUILD_SMOKE": "1",
            "MLX_LOCAL_BUILD_SMOKE_MODEL": "org/smoke-model",
        },
    )

    assert (result.returncode == 0) is passes, result.stdout + result.stderr
    assert message in result.stdout + result.stderr
    assert (
        "ARGS ['generate', '--model', 'org/smoke-model', '--prompt', 'Hi', '--max-tokens', '10']"
        in result.stdout
    )


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        ({"success": True, "actions": {"LINK": [{"name": "b"}], "UNLINK": [{"name": "a"}]}}, "a b"),
        ({"success": True, "actions": [{"LINK": [{"name": "z"}]}, {"UNLINK": []}]}, "z"),
        ({"success": True}, ""),
        ({"success": True, "error": "boom", "actions": {}}, None),
        ({"success": False}, None),
        ({"success": True, "actions": {"LINK": [{"version": "1"}]}}, None),
        ([], None),
    ],
    ids=[
        "link-and-unlink",
        "per-prefix-list",
        "nothing",
        "error",
        "failed",
        "unnamed",
        "not-a-plan",
    ],
)
def test_conda_plan_package_names(plan: object, expected: str | None) -> None:
    """Every linked or unlinked name is listed; anything unreadable is not a plan."""
    progress = '{"fetch": "numpy", "finished": true}\0'
    names = update_helpers.conda_plan_package_names(progress + json.dumps(plan))
    assert names == (None if expected is None else expected.split())
    assert update_helpers.conda_plan_package_names("not json") is None
    assert update_helpers.conda_plan_package_names("") is None


@pytest.mark.subprocess
def test_update_packaging_tools_quarantines_the_same_tools_it_then_upgrades() -> None:
    """The metadata preflight runs first, on exactly the tools the upgrade names.

    pyrefly is not among them: it is a dev requirement, so the eager project
    reinstall (``-U --upgrade-strategy eager``) installs and upgrades it.
    """
    driver = (
        "set -euo pipefail\n"
        "SCRIPT_DIR=/unused\n"
        'python() { echo "quarantine ${*:2}"; }\n'
        'pip_install_tool() { echo "upgrade $*"; }\n'
        f"{_update_script_function('update_packaging_tools')}update_packaging_tools\n"
    )
    result = _run_bash_script(driver)
    assert result.returncode == 0, result.stderr
    calls = [line for line in result.stdout.splitlines() if not line.startswith("[update.sh]")]
    assert len(calls) == 2, calls
    quarantined = calls[0].removeprefix("quarantine ").split()
    upgraded = [Requirement(spec).name for spec in calls[1].removeprefix("upgrade ").split()]
    assert calls[0].startswith("quarantine ")
    assert calls[1].startswith("upgrade ")
    assert quarantined == upgraded == ["pip", "wheel", "setuptools", "build"]

    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    dev = {Requirement(spec).name for spec in pyproject["project"]["optional-dependencies"]["dev"]}
    assert "pyrefly" in dev


def test_quarantine_broken_pip_metadata_moves_only_malformed_targets(
    tmp_path: Path,
) -> None:
    """A stale wheel metadata husk should not mask its healthy replacement."""
    quarantine = quarantine_broken_pip_metadata.quarantine_broken_metadata
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    quarantine_parent = tmp_path / "quarantine"
    quarantine_parent.mkdir()
    stale_wheel = _write_pip_dist_info(site_dir, "wheel", "0.47.0", complete=False)
    healthy_wheel = _write_pip_dist_info(site_dir, "wheel", "0.48.0", complete=True)
    unrelated = _write_pip_dist_info(site_dir, "example", "1.0.0", complete=False)

    moved = quarantine(
        ["wheel"],
        site_dirs=[site_dir],
        quarantine_parent=quarantine_parent,
    )

    assert len(moved) == 1
    source, destination = moved[0]
    assert source == stale_wheel
    assert not stale_wheel.exists()
    assert healthy_wheel.is_dir()
    assert unrelated.is_dir()
    assert destination.is_dir()
    assert (destination / "INSTALLER").read_text(encoding="utf-8") == "pip\n"
    assert destination.is_relative_to(quarantine_parent)


def test_quarantine_broken_pip_metadata_is_noop_for_healthy_target(
    tmp_path: Path,
) -> None:
    """Healthy metadata should not create an empty quarantine directory."""
    quarantine = quarantine_broken_pip_metadata.quarantine_broken_metadata
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    quarantine_parent = tmp_path / "quarantine"
    quarantine_parent.mkdir()
    healthy_wheel = _write_pip_dist_info(site_dir, "wheel", "0.48.0", complete=True)

    moved = quarantine(
        ["wheel"],
        site_dirs=[site_dir],
        quarantine_parent=quarantine_parent,
    )

    assert moved == []
    assert healthy_wheel.is_dir()
    assert list(quarantine_parent.iterdir()) == []


def test_quarantine_broken_pip_metadata_refuses_symlink(tmp_path: Path) -> None:
    """Metadata quarantine must not follow a matching symlink."""
    quarantine = quarantine_broken_pip_metadata.quarantine_broken_metadata
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    target = tmp_path / "outside"
    target.mkdir()
    metadata_link = site_dir / "wheel-0.47.0.dist-info"
    metadata_link.symlink_to(target, target_is_directory=True)

    with pytest.raises(RuntimeError, match="refusing symlinked metadata directory"):
        quarantine(["wheel"], site_dirs=[site_dir], quarantine_parent=tmp_path)

    assert metadata_link.is_symlink()
    assert target.is_dir()


def test_quality_ci_defers_macos_deployment_target_to_upstream_mlx() -> None:
    """MacOS CI should let upstream MLX choose the deployment target."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    )

    for job_name in ("static-quality", "runtime-smoke"):
        steps = workflow["jobs"][job_name]["steps"]
        step_names = {step.get("name") for step in steps}
        install_command = next(
            step["run"] for step in steps if step.get("name") == "Install dependencies"
        )

        assert "Target host macOS for native builds" not in step_names
        assert "MACOSX_DEPLOYMENT_TARGET" not in install_command


def test_ci_jobs_running_the_skylos_gate_check_out_full_history() -> None:
    """Skylos's PR gate resolves origin/main, which a shallow checkout lacks.

    Dependabot PRs #31 and #32 failed Static Quality with "Could not resolve
    PR policy base: origin/main" while skylos-advisory (full history) passed.
    """
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    )
    for job_name in ("skylos-advisory", "static-quality"):
        checkout = next(
            step
            for step in workflow["jobs"][job_name]["steps"]
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        assert checkout["with"]["fetch-depth"] == 0, job_name


def test_mlx_runtime_imports_avoid_static_native_module_resolution() -> None:
    """Static checkers should not need importable stubs for the native MLX module."""
    source_path = PKG_ROOT / "check_models.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    direct_mlx_imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Import) and any(alias.name == "mlx.core" for alias in node.names)
    ]
    dynamic_mlx_imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "mlx.core"
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "import_module")
            or (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "importlib"
                and node.func.attr == "import_module"
            )
        )
    ]

    assert not direct_mlx_imports, source_path
    assert dynamic_mlx_imports, source_path


def test_workflows_pin_actions_and_keep_skylos_danger_advisory_nonblocking() -> None:
    """Workflow security hardening and advisory Skylos danger wiring should stay in place."""
    action_ref_pattern = re.compile(r"^[^@]+@[0-9a-f]{40}$")

    # Glob so a new workflow file cannot silently escape these requirements.
    workflow_paths = sorted(
        path
        for pattern in ("*.yml", "*.yaml")
        for path in (REPO_ROOT / ".github" / "workflows").glob(pattern)
    )
    assert workflow_paths, "no workflow files found"
    for workflow_path in workflow_paths:
        workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))

        assert workflow["permissions"] == {}
        for job_name, job in workflow["jobs"].items():
            assert job["permissions"] == {"contents": "read"}, job_name
            for step in job.get("steps", []):
                if "uses" in step:
                    assert action_ref_pattern.match(step["uses"]), (
                        workflow_path.name,
                        step["uses"],
                    )
                if step.get("name") == "Checkout":
                    assert step["with"]["persist-credentials"] is False
                if step.get("uses", "").startswith("actions/upload-artifact@"):
                    assert step["with"]["if-no-files-found"] == "error"

    quality_workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    )
    advisory_job = quality_workflow["jobs"]["skylos-advisory"]
    advisory_step_names = [step.get("name") for step in advisory_job["steps"]]

    assert advisory_job["runs-on"] == "ubuntu-latest"
    assert "Install Skylos" in advisory_step_names
    assert "Run Skylos advisory danger scan" in advisory_step_names

    static_quality_install = next(
        step["run"]
        for step in quality_workflow["jobs"]["static-quality"]["steps"]
        if step.get("name") == "Install dependencies"
    )
    assert "npm install --ignore-scripts --no-audit --no-fund --prefix src" in (
        static_quality_install
    )


def test_should_audit_path_excludes_generated_paths(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    included = repo_root / "src" / "module.py"
    excluded_build = repo_root / "src" / "build" / "lib" / "check_models.py"
    excluded_conda = repo_root / ".conda" / "lib" / "python3.13" / "site.py"
    excluded_worktree = repo_root / ".worktrees" / "upstream" / "module.py"
    excluded_output = repo_root / "src" / "output" / "results.md"
    included.parent.mkdir(parents=True)
    excluded_build.parent.mkdir(parents=True)
    excluded_conda.parent.mkdir(parents=True)
    excluded_worktree.parent.mkdir(parents=True)
    excluded_output.parent.mkdir(parents=True)
    included.write_text("print('ok')\n", encoding="utf-8")
    excluded_build.write_text("value = 1  # noqa: F401\n", encoding="utf-8")
    excluded_conda.write_text("value = 1  # noqa: F401\n", encoding="utf-8")
    excluded_worktree.write_text("value = 1  # noqa: F401\n", encoding="utf-8")
    excluded_output.write_text("<!-- markdownlint-disable MD028 -->\n", encoding="utf-8")

    assert check_suppressions.should_audit_path(included, repo_root) is True
    assert check_suppressions.should_audit_path(excluded_build, repo_root) is False
    assert check_suppressions.should_audit_path(excluded_conda, repo_root) is False
    assert check_suppressions.should_audit_path(excluded_worktree, repo_root) is False
    assert check_suppressions.should_audit_path(excluded_output, repo_root) is False


def test_find_suppressions_detects_specific_and_bare_directives(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.py"
    file_path.write_text(
        "value = 1  # noqa: F841\n"
        "other = 2  # noqa\n"
        "typed = value  # type: ignore[attr-defined]\n"
        "fallback = value  # type: ignore\n",
        encoding="utf-8",
    )

    findings = check_suppressions.find_suppressions(file_path)

    assert [finding.kind for finding in findings] == [
        "noqa",
        "bare-noqa",
        "type-ignore",
        "bare-type-ignore",
    ]
    assert findings[0].codes == ("F841",)
    assert findings[2].codes == ("attr-defined",)


def test_find_suppressions_ignores_suppression_text_inside_python_strings(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.py"
    file_path.write_text(
        'message = "Bare # noqa is not allowed"\nother = "# type: ignore[attr-defined]"\n',
        encoding="utf-8",
    )

    assert check_suppressions.find_suppressions(file_path) == []


def test_check_if_needed_fails_bare_suppressions(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    src_root = repo_root / "src"
    src_root.mkdir(parents=True)
    file_path = src_root / "sample.py"
    file_path.write_text("value = 1  # noqa\n", encoding="utf-8")
    finding = check_suppressions.SuppressionFinding(
        file_path=file_path,
        line_num=1,
        kind="bare-noqa",
        codes=(),
        line_text="value = 1  # noqa",
    )

    needed, reason = check_suppressions.check_if_needed(
        finding,
        repo_root=repo_root,
        src_root=src_root,
    )

    assert needed is False
    assert "not allowed" in reason


@pytest.mark.parametrize(
    ("checker_output", "expected_needed", "expected_reason"),
    [
        (
            "PLR0912 Too many branches",
            False,
            "No violation found for: PLR0915",
        ),
        (
            "PLR0912 Too many branches\nPLR0915 Too many statements",
            True,
            "Suppression needed: PLR0912, PLR0915 violations found",
        ),
    ],
)
def test_check_if_needed_requires_evidence_for_every_suppressed_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checker_output: str,
    expected_needed: bool,
    expected_reason: str,
) -> None:
    """Every code on a combined suppression must have checker evidence."""
    repo_root = tmp_path / "repo"
    src_root = repo_root / "src"
    src_root.mkdir(parents=True)
    file_path = src_root / "sample.py"
    file_path.write_text(
        "def sample():  # noqa: PLR0912, PLR0915 - fixture rationale\n    pass\n",
        encoding="utf-8",
    )
    finding = check_suppressions.SuppressionFinding(
        file_path=file_path,
        line_num=1,
        kind="noqa",
        codes=("PLR0912", "PLR0915"),
        line_text="def sample():  # noqa: PLR0912, PLR0915 - fixture rationale",
    )
    result = subprocess.CompletedProcess(
        args=["ruff"],
        returncode=1,
        stdout=checker_output,
        stderr="",
    )

    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return result

    monkeypatch.setattr(check_suppressions, "_run_for_finding", fake_run)

    needed, reason = check_suppressions.check_if_needed(
        finding,
        repo_root=repo_root,
        src_root=src_root,
    )

    assert needed is expected_needed
    assert reason == expected_reason


def test_run_for_finding_uses_active_python_for_ruff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    src_root = repo_root / "src"
    src_root.mkdir(parents=True)
    file_path = src_root / "sample.py"
    file_path.write_text("unused = 1  # noqa: F841\n", encoding="utf-8")
    finding = check_suppressions.SuppressionFinding(
        file_path=file_path,
        line_num=1,
        kind="noqa",
        codes=("F841",),
        line_text="unused = 1  # noqa: F841",
    )
    recorded_args: list[str] = []

    def fake_run(
        args: list[str],
        *,
        capture_output: bool,
        text: bool,
        encoding: str,
        check: bool,
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        assert capture_output is True
        assert text is True
        assert encoding == "utf-8"
        assert check is False
        assert cwd == src_root
        recorded_args.extend(args)
        return subprocess.CompletedProcess(args=args, returncode=1, stdout="F841", stderr="")

    monkeypatch.setattr(check_suppressions.subprocess, "run", fake_run)

    result = check_suppressions._run_for_finding(
        finding,
        repo_root=repo_root,
        src_root=src_root,
    )

    assert result is not None
    assert recorded_args[:4] == [sys.executable, "-m", "ruff", "check"]


def test_find_suppressions_detects_ty_and_skylos_directives(tmp_path: Path) -> None:
    """Both ty and Skylos ignores are findings, even beside a noqa on the same line."""
    file_path = tmp_path / "sample.py"
    file_path.write_text(
        "def f(a, b):  # noqa: PLR0913 - shared why  # skylos: ignore[SKY-C303]\n"
        "    return a  # ty: ignore[invalid-return-type]  # stub is wrong\n"
        "x = 1  # skylos: ignore\n"
        "y = 2  # ty: ignore\n",
        encoding="utf-8",
    )

    findings = check_suppressions.find_suppressions(file_path)

    assert [(finding.line_num, finding.kind, finding.codes) for finding in findings] == [
        (1, "noqa", ("PLR0913",)),
        (1, "skylos-ignore", ("SKY-C303",)),
        (2, "ty-ignore", ("invalid-return-type",)),
        (3, "bare-skylos-ignore", ()),
        (4, "bare-ty-ignore", ()),
    ]
    # A Skylos ignore beside a justified noqa shares that justification; the
    # ty ignore carries its own.
    assert check_suppressions._suppression_rationale(findings[1]) == "shared why"
    assert check_suppressions._suppression_rationale(findings[2]) == "stub is wrong"
    for bare in findings[3:]:
        needed, reason = check_suppressions.check_if_needed(
            bare, repo_root=tmp_path, src_root=tmp_path
        )
        assert needed is False
        assert "not allowed" in reason


def test_skylos_audit_keeps_only_ignores_that_suppressed_a_finding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One scan, limited to the named rules; an ignore Skylos did not use is stale."""
    file_path = tmp_path / "sample.py"
    file_path.write_text(
        "fd = os.open(path)  # skylos: ignore[SKY-D215] canonicalized above\n"
        "chunk = os.read(fd, 10)  # skylos: ignore[SKY-P401] bounded read\n",
        encoding="utf-8",
    )
    findings = check_suppressions.find_suppressions(file_path)
    recorded: dict[str, object] = {}

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded["args"] = args
        recorded["cwd"] = kwargs["cwd"]
        recorded["report"] = report = Path(args[args.index("-o") + 1])
        safe_io.write_text_no_follow(
            report,
            json.dumps(
                {
                    "suppressed": [
                        {"rule_id": "SKY-D215", "file": str(file_path), "line": 1},
                        {"file": str(file_path), "line": 2},
                    ]
                }
            ),
        )
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(check_suppressions, "_python_tool", lambda name: f"/bin/{name}")
    monkeypatch.setattr(check_suppressions.subprocess, "run", fake_run)

    outputs = check_suppressions._skylos_audit_outputs(findings, src_root=tmp_path)

    args = recorded["args"]
    assert isinstance(args, list)
    assert args[1 : args.index("--select")] == ["sample.py"]  # only files with ignores
    assert args[args.index("--select") + 1] == "SKY-D215,SKY-P401"
    assert args[args.index("--format") + 1] == "json-ci"
    assert recorded["cwd"] == tmp_path
    report_path = recorded["report"]
    assert isinstance(report_path, Path)
    assert not report_path.exists()
    verdicts = [
        check_suppressions.check_if_needed(
            finding,
            repo_root=tmp_path,
            src_root=tmp_path,
            audit_output=check_suppressions._batched_output_for(finding, {}, outputs),
        )
        for finding in findings
    ]
    assert verdicts == [
        (True, "Suppression needed: SKY-D215 violations found"),
        (False, "No violation found for: SKY-P401"),
    ]


def test_skylos_and_ty_audits_skip_when_the_tool_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "sample.py"
    file_path.write_text(
        "x = f()  # skylos: ignore[SKY-D215] trusted literal\n"
        "y = g()  # ty: ignore[call-non-callable]  # stub is wrong\n",
        encoding="utf-8",
    )
    findings = check_suppressions.find_suppressions(file_path)
    monkeypatch.setattr(check_suppressions, "_python_tool", lambda _name: None)

    skylos_outputs = check_suppressions._skylos_audit_outputs(findings, src_root=tmp_path)

    assert skylos_outputs is None
    verdicts = [
        check_suppressions.check_if_needed(
            finding,
            repo_root=tmp_path,
            src_root=tmp_path,
            audit_output=check_suppressions._batched_output_for(finding, {}, skylos_outputs),
        )
        for finding in findings
    ]
    assert verdicts == [
        (True, "Skipped skylos audit because skylos is unavailable"),
        (True, "Skipped ty audit because ty is unavailable"),
    ]


def test_run_for_finding_reruns_ty_without_only_the_ty_ignore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ty variant keeps the line's type: ignore, so mypy's suppression is not counted."""
    file_path = tmp_path / "sample.py"
    line = "    def encoding(self) -> str:  # type: ignore[override]  # ty: ignore[bad]  # why"
    file_path.write_text(f"class A:\n{line}\n        return ''\n", encoding="utf-8")
    finding = check_suppressions.find_suppressions(file_path)[-1]
    assert finding.kind == "ty-ignore"
    seen: dict[str, object] = {}

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen["args"] = args
        seen["cwd"] = kwargs["cwd"]
        seen["line"] = safe_io.read_text_no_follow(Path(args[-1])).splitlines()[1]
        return subprocess.CompletedProcess(
            args=args, returncode=1, stdout="x.py:2:9: error[bad] message", stderr=""
        )

    monkeypatch.setattr(check_suppressions, "_python_tool", lambda name: f"/bin/{name}")
    monkeypatch.setattr(check_suppressions.subprocess, "run", fake_run)

    needed, reason = check_suppressions.check_if_needed(
        finding, repo_root=tmp_path, src_root=tmp_path
    )

    assert (needed, reason) == (True, "Suppression needed: bad violations found")
    args = seen["args"]
    assert isinstance(args, list)
    assert args[:4] == ["/bin/ty", "check", "--python", sys.executable]
    assert seen["cwd"] == tmp_path
    assert seen["line"] == "    def encoding(self) -> str:  # type: ignore[override]  # why"


def test_claude_instructions_are_a_link_to_agents_instructions() -> None:
    """One instruction file: CLAUDE.md is a symlink to AGENTS.md, never a mirrored copy."""
    claude = REPO_ROOT / "CLAUDE.md"
    assert claude.is_symlink(), "CLAUDE.md must be a symlink to AGENTS.md"
    assert claude.resolve() == (REPO_ROOT / "AGENTS.md").resolve()


def test_precommit_framework_config_installs_both_hooks() -> None:
    """The checked-in pre-commit config is the single hook mechanism."""
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))

    assert tuple(config["default_install_hook_types"]) == validate_env.REQUIRED_HOOK_TYPES
    entries = [hook["entry"] for repo in config["repos"] for hook in repo["hooks"]]
    for entry in entries:
        script = entry.removeprefix("bash ").split()[0]
        assert (REPO_ROOT / script).is_file(), entry
    assert any("run_commit_hygiene.sh" in entry for entry in entries)
    assert any("check_quality_simple.sh" in entry for entry in entries)


def test_python_floor_is_single_sourced() -> None:
    """Every encoding of the minimum Python version must agree with pyproject."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    requires_python = pyproject["project"]["requires-python"]
    assert requires_python.startswith(">=")
    floor = requires_python.removeprefix(">=").strip()

    assert pyproject["tool"]["mypy"]["python_version"] == floor
    assert pyproject["tool"]["pyright"]["pythonVersion"] == floor
    assert pyproject["tool"]["pyrefly"]["python-version"] == floor

    assert ".".join(str(part) for part in validate_env.REQUIRED_PYTHON_VERSION) == floor

    # Fresh envs are created on the working version, which may sit above the
    # floor; CI must test it (checked against the workflow versions below).
    setup_script = (PKG_ROOT / "tools" / "setup_conda_env.sh").read_text(encoding="utf-8")
    env_match = re.search(r'^ENV_PYTHON_VERSION="(3\.\d{1,2})"$', setup_script, re.MULTILINE)
    assert env_match is not None
    env_version = env_match.group(1)

    # CI runs the floor plus any newer candidate (a staged Python move is
    # rehearsed in CI before the working env follows). Every literal version
    # in the workflows must be >= the floor, and the floor itself must still be
    # exercised somewhere so the supported minimum stays tested.
    floor_parts = tuple(int(part) for part in floor.split("."))
    ci_versions: set[str] = set()
    for workflow_path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        workflow_text = workflow_path.read_text(encoding="utf-8")
        for match in re.finditer(r'"(3\.\d{1,2})"', workflow_text):
            ci_versions.add(match.group(1))
    assert env_version in ci_versions, f"CI does not test the fresh-env Python {env_version}"
    assert floor in ci_versions, f"CI no longer tests the Python floor {floor}: {ci_versions}"
    for version in ci_versions:
        assert tuple(int(part) for part in version.split(".")) >= floor_parts, version


def test_ci_next_python_lane_tracks_the_probe_and_skips_only_its_own_install_failure() -> None:
    """The static-quality lane for the next Python mirrors probe_python_next.sh.

    Its version is the probe's default and newer than the fresh-env Python,
    and its checks run only once the install step reports the stack
    available (which install failures may skip is tested separately).
    """
    probe_script = (PKG_ROOT / "tools" / "probe_python_next.sh").read_text(encoding="utf-8")
    probe_match = re.search(
        r'^PROBE_PYTHON="\$\{PROBE_PYTHON:-(3\.\d{1,2})\}"$', probe_script, re.MULTILINE
    )
    assert probe_match is not None
    setup_script = (PKG_ROOT / "tools" / "setup_conda_env.sh").read_text(encoding="utf-8")
    env_match = re.search(r'^ENV_PYTHON_VERSION="(3\.\d{1,2})"$', setup_script, re.MULTILINE)
    assert env_match is not None

    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["static-quality"]
    next_lanes = [
        entry["python-version"]
        for entry in job["strategy"]["matrix"].get("include", [])
        if entry.get("next-python") is True
    ]
    assert next_lanes == [probe_match.group(1)]
    assert tuple(map(int, next_lanes[0].split("."))) > tuple(
        map(int, env_match.group(1).split("."))
    )
    assert next_lanes[0] not in job["strategy"]["matrix"]["python-version"]

    steps = {step.get("name"): step for step in job["steps"]}
    setup = next(
        step for step in job["steps"] if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert setup["with"]["allow-prereleases"] == "${{ matrix.next-python == true }}"
    install = steps["Install dependencies"]
    assert install["id"] == "install"
    assert install["env"]["NEXT_PYTHON"] == "${{ matrix.next-python == true }}"
    assert steps["Run static quality checks"]["if"] == "steps.install.outputs.available == 'true'"


_PIP_NO_MLX_DISTRIBUTION = (
    "ERROR: Could not find a version that satisfies the requirement mlx>=0.32.3 "
    "(from check-models) (from versions: none)\n"
    "ERROR: No matching distribution found for mlx>=0.32.3\n"
)
# Pip ends with the same "No matching distribution found" when it could not
# read the index at all; neither of these says the wheel is missing.
_PIP_CERTIFICATE_FAILURE = (
    "WARNING: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) "
    "after connection broken by 'SSLError(SSLCertVerificationError(1, '[SSL: "
    "CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer "
    "certificate (_ssl.c:1010)'))': /simple/mlx/\n"
    "Could not fetch URL https://pypi.org/simple/mlx/: There was a problem confirming the "
    "ssl certificate: HTTPSConnectionPool(host='pypi.org', port=443): Max retries exceeded "
    "with url: /simple/mlx/ - skipping\n" + _PIP_NO_MLX_DISTRIBUTION
)
_PIP_CONNECTION_FAILURE = (
    "WARNING: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) "
    "after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection."
    "HTTPSConnection object at 0x104>: Failed to establish a new connection: [Errno 8] "
    "nodename nor servname provided, or not known')': /simple/mlx/\n" + _PIP_NO_MLX_DISTRIBUTION
)
# A dependency whose capped range has no wheel: pip reports ResolutionImpossible
# rather than "No matching distribution found" (CI, 2026-11-27).
_PIP_CAPPED_DEPENDENCY_WITHOUT_WHEEL = (
    "ERROR: Cannot install check_models because these package versions have conflicting "
    "dependencies.\n\n"
    "The conflict is caused by:\n"
    "    skylos 5.8.0 depends on tree-sitter<0.27 and >=0.25.2\n"
    "    skylos 5.7.0 depends on tree-sitter<0.27 and >=0.25.2\n\n"
    "Additionally, some packages in these conflicts have no matching distributions "
    "available for your environment:\n"
    "    tree-sitter\n\n"
    "To fix this you could try to:\n"
    "1. loosen the range of package versions you've specified\n\n"
    "ERROR: ResolutionImpossible: for help visit https://pip.pypa.io/en/latest/topics/"
    "dependency-resolution/#dealing-with-dependency-conflicts\n"
)
# A conflict among wheels that all exist is a real failure, not a missing wheel.
_PIP_CONFLICT_AMONG_WHEELS = (
    "ERROR: Cannot install check_models because these package versions have conflicting "
    "dependencies.\n\n"
    "The conflict is caused by:\n"
    "    skylos 5.8.0 depends on tree-sitter<0.27\n"
    "    check-models depends on tree-sitter>=0.27\n\n"
    "ERROR: ResolutionImpossible: for help visit https://pip.pypa.io/en/latest/topics/"
    "dependency-resolution/#dealing-with-dependency-conflicts\n"
)
_PIP_BUILD_FAILURE = (
    "  error: subprocess-exited-with-error\n"
    "ERROR: Failed to build installable wheels for some pyproject.toml based projects "
    "(sentencepiece)\n"
)


def _run_ci_install_step(
    tmp_path: Path, next_python: str, pip_exit: int, pip_output: str, hold_until: str = ""
) -> tuple[subprocess.CompletedProcess[str], str, str]:
    """Run the workflow's real install script, as Actions does (bash -e), against fake tools.

    Returns the completed process, what it wrote to GITHUB_OUTPUT and the fake-tool call log.
    """
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    )
    install = next(
        step
        for step in workflow["jobs"]["static-quality"]["steps"]
        if step.get("name") == "Install dependencies"
    )
    script = tmp_path / "install.sh"
    safe_io.write_text_no_follow(script, install["run"])

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls.log"
    fakes = {
        "python": 'if [[ "$1" == "-V" ]]; then echo "Python 3.15.0"; fi\n',
        "pip": (
            f'if [[ "$*" == *"src/.[dev]"* ]]; then printf "%s" "$FAKE_PIP_OUTPUT"; '
            f"exit {pip_exit}; fi\n"
        ),
        "npm": "",
    }
    for name, body in fakes.items():
        safe_io.write_text_no_follow(
            fake_bin / name,
            f'#!/bin/bash\necho "{name} $*" >> "{calls}"\n{body}',
            mode=0o755,
        )
    github_output = tmp_path / "github_output"
    safe_io.write_text_no_follow(github_output, "")

    result = subprocess.run(  # noqa: S603 - fixed /bin/bash runs the workflow step with fakes
        ["/bin/bash", "-e", str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        cwd=tmp_path,
        env={
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "NEXT_PYTHON": next_python,
            "NEXT_PYTHON_HOLD_UNTIL": hold_until,
            "GITHUB_OUTPUT": str(github_output),
            "RUNNER_TEMP": str(tmp_path),
            "FAKE_PIP_OUTPUT": pip_output,
        },
    )
    return (
        result,
        safe_io.read_text_no_follow(github_output),
        safe_io.read_text_no_follow(calls),
    )


@pytest.mark.parametrize(
    ("next_python", "pip_exit", "pip_output", "expected"),
    [
        pytest.param(
            "true", 1, _PIP_NO_MLX_DISTRIBUTION, (0, "false"), id="next-missing-dist-skips"
        ),
        pytest.param(
            "true",
            1,
            _PIP_CAPPED_DEPENDENCY_WITHOUT_WHEEL,
            (0, "false"),
            id="next-capped-dependency-without-wheel-skips",
        ),
        pytest.param(
            "true", 1, _PIP_CONFLICT_AMONG_WHEELS, (1, None), id="next-wheel-conflict-fails"
        ),
        pytest.param("true", 1, _PIP_BUILD_FAILURE, (1, None), id="next-build-failure-fails"),
        pytest.param(
            "true", 1, _PIP_CERTIFICATE_FAILURE, (1, None), id="next-certificate-failure-fails"
        ),
        pytest.param(
            "true", 1, _PIP_CONNECTION_FAILURE, (1, None), id="next-connection-failure-fails"
        ),
        pytest.param("false", 1, _PIP_NO_MLX_DISTRIBUTION, (1, None), id="other-lane-never-skips"),
        pytest.param(
            "true", 0, "Successfully installed\n", (0, "true"), id="next-installs-and-runs"
        ),
        pytest.param(
            "false", 0, "Successfully installed\n", (0, "true"), id="other-installs-and-runs"
        ),
    ],
)
def test_ci_install_step_skips_only_a_missing_distribution_on_the_next_python_lane(
    tmp_path: Path,
    next_python: str,
    pip_exit: int,
    pip_output: str,
    expected: tuple[int, str | None],
) -> None:
    """Only a missing distribution on the next-Python lane may skip the checks.

    Not when pip could not read the index: a build, resolver, packaging or
    index failure fails the lane, as on every other.
    """
    returncode, available = expected
    result, outputs, calls = _run_ci_install_step(tmp_path, next_python, pip_exit, pip_output)
    assert result.returncode == returncode, result.stdout + result.stderr
    npm_ran = "npm install" in calls
    if available is None:
        assert outputs == ""
        assert not npm_ran
    else:
        assert outputs == f"available={available}\n"
        assert npm_ran is (available == "true")
    if available == "false":
        named = "tree-sitter" if "ResolutionImpossible" in pip_output else "mlx>=0.32.3"
        assert f"No wheel for Python 3.15.0 yet: {named}." in result.stdout
    pip_installs = [line for line in calls.splitlines() if "src/.[dev]" in line]
    assert len(pip_installs) == 1
    # Only the next-Python lane refuses sdists, so it never compiles libraries.
    assert ("--only-binary :all:" in pip_installs[0]) is (next_python == "true")


@pytest.mark.parametrize(
    ("next_python", "hold_until", "held"),
    [
        pytest.param("true", "9999-12-31", True, id="next-lane-held"),
        pytest.param("true", "2000-01-01", False, id="next-lane-hold-over"),
        pytest.param("false", "9999-12-31", False, id="other-lane-never-held"),
    ],
)
def test_ci_install_step_holds_the_next_python_lane_until_its_date(
    tmp_path: Path, next_python: str, hold_until: str, *, held: bool
) -> None:
    """Before NEXT_PYTHON_HOLD_UNTIL the next-Python lane skips without installing.

    From that date it installs and runs again with no edit; other lanes
    ignore the hold.
    """
    result, outputs, calls = _run_ci_install_step(
        tmp_path, next_python, 0, "Successfully installed\n", hold_until
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert outputs == f"available={'false' if held else 'true'}\n"
    assert ("pip install" in calls) is not held
    if held:
        assert "checks are held until 9999-12-31." in result.stdout


def test_ci_macos_lanes_cover_macos_15_and_latest() -> None:
    """Each macOS CI job runs on macos-15 and keeps a macos-latest lane."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    )
    for job_name in ("static-quality", "runtime-smoke"):
        job = workflow["jobs"][job_name]
        assert job["runs-on"] == "${{ matrix.runner }}"
        matrix = job["strategy"]["matrix"]
        runners = set(matrix.get("runner", [])) | {
            entry["runner"] for entry in matrix.get("include", [])
        }
        assert runners == {"macos-15", "macos-latest"}, job_name


def test_ci_next_python_hold_is_a_date() -> None:
    """The workflow's hold value is empty or an ISO date, so the string comparison holds."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    )
    install = next(
        step
        for step in workflow["jobs"]["static-quality"]["steps"]
        if step.get("name") == "Install dependencies"
    )
    hold = install["env"]["NEXT_PYTHON_HOLD_UNTIL"]
    assert hold == "" or dt.date.fromisoformat(hold).isoformat() == hold


_SUBPROCESS_TEXT_CALLS = frozenset({"run", "check_output", "Popen", "call", "check_call"})
# Receivers whose ``.open`` is not a text-file open (no encoding parameter).
_NON_TEXT_OPEN_RECEIVERS = frozenset({"Image", "os", "webbrowser"})


def _opens_a_text_file_without_encoding(call: ast.Call) -> bool:
    """Whether an ``open``/``io.open``/``Path.open`` call opens a text file without an encoding."""
    func = call.func
    receiver = (
        func.value.id
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
        else None
    )
    if receiver in _NON_TEXT_OPEN_RECEIVERS:
        return False
    # Builtin/io open(file, mode, buffering, encoding); Path.open(mode, buffering, encoding).
    mode_index = 1 if isinstance(func, ast.Name) or receiver == "io" else 0
    if len(call.args) > mode_index + 2:
        return False  # encoding passed positionally
    mode = next(
        (keyword.value for keyword in call.keywords if keyword.arg == "mode"),
        call.args[mode_index] if len(call.args) > mode_index else None,
    )
    is_binary = isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value
    return not is_binary


def _locale_dependent_text_io(call: ast.Call) -> str | None:
    """Describe a text-I/O call that leaves its encoding to the locale, else None.

    Python 3.15 (PEP 686) decodes such calls as UTF-8 whatever the locale, so
    naming the encoding keeps 3.13, 3.14 and 3.15 byte-for-byte alike.
    """
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    keywords = {keyword.arg for keyword in call.keywords}
    if "encoding" in keywords or None in keywords:  # explicit, or **kwargs we cannot see
        return None
    if name in _SUBPROCESS_TEXT_CALLS and keywords & {"text", "universal_newlines"}:
        description = f"subprocess.{name}(text=True)"
    elif name == "open" and _opens_a_text_file_without_encoding(call):
        description = "open() in text mode"
    elif (name == "read_text" and not call.args) or (name == "write_text" and len(call.args) < 2):
        description = f"{name}()"
    else:
        description = None
    return description


def test_shipped_text_io_names_its_encoding() -> None:
    """Shipped code must not depend on the locale's encoding (Python 3.15, PEP 686).

    3.15 makes UTF-8 the default for text I/O without an ``encoding``; on 3.13
    and 3.14 the locale decides. Ruff's PLW1514 only covers files and is a
    preview rule (preview is off here), and nothing lints ``subprocess(...,
    text=True)``. Tests are exempt: they read back what they wrote in one
    process, so a locale cannot make them disagree with themselves.
    """
    sources = [PKG_ROOT / "check_models.py", *sorted((PKG_ROOT / "tools").glob("*.py"))]
    offenders = [
        f"{path.relative_to(PKG_ROOT)}:{node.lineno}: {description}"
        for path in sources
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and (description := _locale_dependent_text_io(node)) is not None
    ]
    assert not offenders, "pass encoding= explicitly:\n" + "\n".join(offenders)


def test_locale_dependent_text_io_detector_recognises_each_form() -> None:
    """The detector behind the shipped-code check must flag and clear the forms it claims to."""

    def describe(source: str) -> str | None:
        call = ast.parse(source, mode="eval").body
        assert isinstance(call, ast.Call)
        return _locale_dependent_text_io(call)

    flagged = [
        "subprocess.run(cmd, capture_output=True, text=True)",
        "subprocess.check_output(cmd, universal_newlines=True)",
        "open(path)",
        "open(path, 'w')",
        "path.open()",
        "path.open(mode)",
        "path.read_text()",
        "path.write_text(data)",
    ]
    cleared = [
        "subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')",
        "subprocess.run(cmd, capture_output=True)",
        "subprocess.run(cmd, **kwargs)",
        "open(path, 'rb')",
        "open(path, 'r', -1, 'utf-8')",
        "path.open('rb')",
        "Image.open(path)",
        "os.open(path, flags)",
        "path.read_text(encoding='utf-8')",
        "path.read_text('utf-8')",
        "path.write_text(data, 'utf-8')",
    ]
    assert [source for source in flagged if describe(source) is None] == []
    assert [source for source in cleared if describe(source) is not None] == []


def test_update_switches_are_documented_in_the_readme() -> None:
    """Every environment switch the updater tests exercise is in the README."""
    readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")
    for switch in (
        "UPDATE_SYSTEM_PACKAGES",
        "UPDATE_NODE_TOOLING",
        "MLX_REBUILD_ON_TOOLCHAIN_CHANGE",
        "HISTORY_BACKUP_DIR",
    ):
        assert f"`{switch}`" in readme or switch in readme, switch


_GOOD_MAC_TOOLCHAIN: dict[str, str] = {
    "cmake": "cmake version 3.31.6",
    "sw_vers": "15.5",
    "xcode-select": "/Applications/Xcode.app/Contents/Developer",
    "xcodebuild": "Xcode 16.4",
    "sdk": "15.5",
    "clang": "Apple clang version 17.0.0 (clang-1700.0.13.5)",
    "uname": "arm64",
}


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({}, "✓ Native arm64 shell detected"),
        ({"sdk": "13.3"}, "macOS SDK 13.3 found, but MLX requires >= 14.0"),
        (
            {"clang": "Apple clang version 14.0.3 (clang-1403.0.22.14.1)"},
            "Apple Clang 14.0.3 found, but MLX requires >= 15.0",
        ),
        ({"uname": "x86_64"}, "local MLX Metal builds must run from a native arm64 shell"),
        ({"cmake": "cmake version 3.24.2"}, "CMake 3.24.2 found, but MLX requires >= 3.25"),
    ],
    ids=["meets-every-requirement", "old-sdk", "old-clang", "rosetta-shell", "old-cmake"],
)
def test_mlx_build_requirements_check_reports_each_shortfall(
    tmp_path: Path, override: dict[str, str], expected: str
) -> None:
    """The local-build preflight passes a current toolchain and names what falls short."""
    values = _GOOD_MAC_TOOLCHAIN | override
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    simple = {
        "cmake": values["cmake"],
        "sw_vers": values["sw_vers"],
        "xcode-select": values["xcode-select"],
        "xcodebuild": values["xcodebuild"],
        "uname": values["uname"],
    }
    for name, output in simple.items():
        safe_io.write_text_no_follow(fake_bin / name, f"#!/bin/bash\necho '{output}'\n", mode=0o755)
    safe_io.write_text_no_follow(
        fake_bin / "xcrun",
        "#!/bin/bash\n"
        'case "$*" in\n'
        f"    \"-sdk macosx --show-sdk-version\") echo '{values['sdk']}' ;;\n"
        f"    \"clang --version\") echo '{values['clang']}' ;;\n"
        '    "-f metal") echo /xcode/metal ;;\n'
        '    "-f metallib") echo /xcode/metallib ;;\n'
        '    *) echo "fake 1" ;;\n'
        "esac\n",
        mode=0o755,
    )
    driver = (
        "OSTYPE=darwin24\n"
        f"{_update_script_function('version_major_minor_at_least')}"
        f"{_update_script_function('check_mlx_build_requirements')}"
        "check_mlx_build_requirements\n"
    )
    result = _run_bash_script(driver, env={"PATH": f"{fake_bin}:/usr/bin:/bin"})

    assert expected in result.stdout, result.stdout
    assert (result.returncode == 0) == (not override), result.stdout
    if not override:
        assert "✓ macOS SDK 15.5 (>= 14.0 required for MLX source builds)" in result.stdout
        assert "✓ Apple Clang 17.0.0 (C++20 compiler requirement)" in result.stdout
        assert "   metallib: /xcode/metallib" in result.stdout


def test_update_smoke_defaults_are_documented() -> None:
    """The smoke model and expected output are documented once, in the README table."""
    update_script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    model_match = re.search(r"MLX_LOCAL_BUILD_SMOKE_MODEL:-([^}]+)\}", update_script)
    expected_match = re.search(r"MLX_LOCAL_BUILD_SMOKE_EXPECTED:-([^}]+)\}", update_script)
    assert model_match is not None
    assert expected_match is not None
    model = model_match.group(1)
    expected = expected_match.group(1)

    package_readme = (PKG_ROOT / "README.md").read_text(encoding="utf-8")
    assert model in package_readme, "smoke model not documented in src/README.md"
    assert expected in package_readme, "smoke expected output not documented in src/README.md"


def test_section_banners_match_copilot_instructions() -> None:
    """The monolith's SECTION landmarks and the documented map must stay identical."""
    source = (PKG_ROOT / "check_models.py").read_text(encoding="utf-8")
    banners = re.findall(r"^# SECTION: (.+)$", source, re.MULTILINE)
    # Only the §3 table rows define the map; prose mentions elsewhere are free.
    documented = re.findall(
        r"^\|.*?`SECTION: ([^`]+)`",
        COPILOT_INSTRUCTIONS.read_text(encoding="utf-8"),
        re.MULTILINE,
    )

    assert banners, "no SECTION banners found in check_models.py"
    assert banners == documented, (
        "SECTION banners and copilot-instructions §3 have drifted (order matters)"
    )


def test_no_ci_only_mlx_core_stub_generation() -> None:
    """mlx.core stubs come from the mlx distribution itself; nothing must regenerate them.

    Both the PyPI wheel and an editable build ship ``mlx/core/*.pyi`` generated at
    build time by mlx's own ``nanobind_add_stub``. A recursive
    ``python -m nanobind.stubgen -m mlx.core -r`` run emits submodule stubs without
    imports (hundreds of mypy name-defined errors), so the retired CI step and the
    nanobind dev dependency must not come back.
    """
    quality_workflow = (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(
        encoding="utf-8"
    )
    pyproject_text = (REPO_ROOT / "src" / "pyproject.toml").read_text(encoding="utf-8")

    for label, text in (
        ("quality.yml", quality_workflow),
        ("pyproject.toml", pyproject_text),
    ):
        assert "nanobind" not in text, f"{label} reintroduces nanobind stub generation"


def test_make_format_covers_every_gate_formatted_directory() -> None:
    """`make format` must reach every directory the full gate's `ruff format .` reaches."""
    makefile = (PKG_ROOT / "Makefile").read_text(encoding="utf-8")
    fmt_match = re.search(r"^FMT_PATHS := (.+)$", makefile, re.MULTILINE)
    assert fmt_match is not None
    fmt_paths = set(fmt_match.group(1).split())

    expected_dirs = {
        path.name
        for path in PKG_ROOT.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and path.name not in {"node_modules", "output", "build", "dist", "check_models.egg-info"}
        and any(path.glob("*.py"))
    }
    assert expected_dirs | {"check_models.py"} <= fmt_paths | expected_dirs & fmt_paths | {
        "check_models.py"
    }
    assert expected_dirs <= fmt_paths, (
        f"make format misses {expected_dirs - fmt_paths}; the gate's `ruff format .` "
        "would still reformat them"
    )


def test_danger_report_filter_drops_only_worktree_findings(tmp_path: Path) -> None:
    """The Skylos danger post-filter must drop .worktrees findings and keep the rest."""
    report: dict[str, object] = {
        "danger": [
            {"file": "/repo/.worktrees/mlx-vlm-x/.github/workflows/tests.yml", "rule": "D292"},
            {"file": "/repo/.claude/worktrees/agent-x/src/check_models.py", "rule": "D215"},
            {"file": "/repo/src/tools/update.sh", "rule": "D301"},
            "not-a-dict-entry",
        ],
        "grade": {"overall": {"score": 54}},
    }
    dropped = filter_danger_report.drop_worktree_findings(report)

    assert dropped == 2
    assert report["danger"] == [
        {"file": "/repo/src/tools/update.sh", "rule": "D301"},
        "not-a-dict-entry",
    ]

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"danger": []}), encoding="utf-8")
    assert filter_danger_report.main(["prog", str(report_path)]) == 0


_BRACES = check_dependency_advisories.AcceptedAdvisory(
    rule_id="SKY-SCA-GHSA-test",
    ecosystem="npm",
    package="braces",
    version="3.0.3",
    manifest="package-lock.json",
    reason="reviewed: no fixed release",
)


def _sca_coverage(status: object = "complete", **overrides: object) -> dict[str, object]:
    """A finished Skylos sca_coverage block (shape of skylos 4.43 reports)."""
    return {
        "status": status,
        "complete": True,
        "query": {"status": "complete", "complete": True},
        "dependency_count": 87,
        "parse_error_count": 0,
        "unresolved_lockfile_dependency_count": 0,
        "unresolved_dependency_count": 0,
        **overrides,
    }


def _sca_finding(
    rule_id: str = "SKY-SCA-GHSA-test",
    *,
    package: str = "braces",
    version: str = "3.0.3",
    file: str = "package-lock.json",
    fixed_versions: list[str] | None = None,
    also_in: tuple[str, ...] = (),
) -> dict[str, object]:
    """One Skylos SCA finding; ``also_in`` adds merged occurrences in other lockfiles."""
    occurrences = [{"file": manifest, "line": 117} for manifest in (file, *also_in)]
    return {
        "rule_id": rule_id,
        "file": file,
        "line": 117,
        "message": f"{package}@{version}: advisory",
        "metadata": {
            "ecosystem": "npm",
            "package_name": package,
            "package_version": version,
            "fixed_version": None,
            "fixed_versions": fixed_versions or [],
            "dependency_occurrences": occurrences,
        },
    }


def _dependency_scan_report(coverage: object, *findings: dict[str, object]) -> dict[str, object]:
    return {
        "analysis_summary": {"sca_coverage": coverage},
        "dependency_vulnerabilities": list(findings),
    }


def _evaluate_scan(tmp_path: Path, report: object) -> tuple[bool, list[str]]:
    result: tuple[bool, list[str]] = check_dependency_advisories.evaluate(
        report, (_BRACES,), scan_root=tmp_path
    )
    return result


def test_dependency_advisory_gate_accepts_only_the_reviewed_occurrence(tmp_path: Path) -> None:
    """An exception covers its advisory on the reviewed package, version and manifest only."""
    passed, lines = _evaluate_scan(
        tmp_path, _dependency_scan_report(_sca_coverage(), _sca_finding())
    )
    assert passed
    assert any("Accepted SKY-SCA-GHSA-test" in line for line in lines)
    # Skylos may report the manifest as an absolute path under the scanned directory.
    absolute = _sca_finding(file=str(tmp_path / "package-lock.json"))
    assert _evaluate_scan(tmp_path, _dependency_scan_report(_sca_coverage(), absolute))[0]

    for other in (
        _sca_finding("SKY-SCA-GHSA-other"),
        _sca_finding(version="3.0.4"),
        _sca_finding(package="micromatch"),
        _sca_finding(file="tools/vendor/package-lock.json"),
        # Skylos merges the same package version from several lockfiles into one
        # finding: every merged occurrence must be the reviewed manifest.
        _sca_finding(also_in=("service/package-lock.json",)),
    ):
        passed, lines = _evaluate_scan(tmp_path, _dependency_scan_report(_sca_coverage(), other))
        assert not passed, other
        assert not any("Accepted" in line for line in lines), other
        assert any(line.startswith("❌ ") for line in lines)

    # A listed advisory that is no longer reported passes, with a prompt to drop it.
    passed, lines = _evaluate_scan(tmp_path, _dependency_scan_report(_sca_coverage()))
    assert passed
    assert any("no longer reported" in line for line in lines)


def test_dependency_advisory_gate_fails_an_exception_once_a_fix_ships(tmp_path: Path) -> None:
    """A fixed release turns the accepted advisory back into a blocking one."""
    report = _dependency_scan_report(_sca_coverage(), _sca_finding(fixed_versions=["3.0.4"]))
    passed, lines = _evaluate_scan(tmp_path, report)
    assert not passed
    assert any("fixed release now exists (3.0.4)" in line for line in lines)


def test_dependency_advisory_gate_reads_the_report_file(tmp_path: Path) -> None:
    report_path = tmp_path / "skylos-dependency-scan.json"
    report_path.write_text(
        json.dumps(_dependency_scan_report(_sca_coverage(), _sca_finding("SKY-SCA-GHSA-new"))),
        encoding="utf-8",
    )
    assert check_dependency_advisories.main(["prog", str(report_path)]) == 1
    assert check_dependency_advisories.main(["prog", str(tmp_path / "missing.json")]) == 1


@pytest.mark.parametrize(
    "coverage",
    [
        pytest.param(_sca_coverage("incomplete", complete=False), id="incomplete"),
        pytest.param(_sca_coverage("unavailable", complete=False), id="unavailable"),
        pytest.param(_sca_coverage("unknown", complete=False), id="unknown"),
        # Skylos's real status for a tree it found nothing to scan in.
        pytest.param(
            _sca_coverage("no_supported_manifests", complete=False, dependency_count=0),
            id="no-supported-manifests",
        ),
        pytest.param(_sca_coverage("some_future_status"), id="unrecognised-status"),
        pytest.param(_sca_coverage(None), id="missing-status"),
        pytest.param(_sca_coverage(complete=False), id="complete-flag-false"),
        pytest.param(_sca_coverage(query={"complete": False}), id="query-incomplete"),
        pytest.param(_sca_coverage(dependency_count=0), id="nothing-checked"),
        pytest.param(_sca_coverage(parse_error_count=1), id="parse-error"),
        pytest.param(
            _sca_coverage(
                "complete_with_unresolved_versions", unresolved_lockfile_dependency_count=2
            ),
            id="unresolved-lockfile",
        ),
        pytest.param(None, id="no-coverage-block"),
    ],
)
def test_dependency_advisory_gate_passes_only_a_finished_scan(
    tmp_path: Path, coverage: object
) -> None:
    """Only a recognised successful status passes; anything else fails, even with no findings."""
    passed, lines = _evaluate_scan(tmp_path, _dependency_scan_report(coverage))

    assert not passed
    assert "did not finish cleanly" in lines[0]


def test_dependency_advisory_gate_accepts_unresolved_pyproject_ranges(tmp_path: Path) -> None:
    """Unpinned pyproject ranges are accepted by policy and named in the output."""
    coverage = _sca_coverage("complete_with_unresolved_versions", unresolved_dependency_count=12)
    passed, lines = _evaluate_scan(tmp_path, _dependency_scan_report(coverage, _sca_finding()))

    assert passed
    assert any("12 declared version ranges" in line for line in lines)


def test_artifact_schema_version_constants_match_typed_dict_literals() -> None:
    """Writers/readers share version constants that must match the TypedDict Literals."""
    jsonl_literal = typing.get_args(
        typing.get_type_hints(check_models.JsonlMetadataRecord)["format_version"]
    )
    history_literal = typing.get_args(
        typing.get_type_hints(check_models.HistoryRunRecord)["format_version"]
    )

    assert jsonl_literal == (check_models.JSONL_FORMAT_VERSION,)
    assert history_literal == (check_models.HISTORY_FORMAT_VERSION,)


def test_check_if_needed_rejects_suppressions_without_justification(tmp_path: Path) -> None:
    """A suppression must say why it is safe, not only what it silences."""
    repo_root = tmp_path / "repo"
    src_root = repo_root / "src"
    src_root.mkdir(parents=True)
    file_path = src_root / "sample.py"
    file_path.write_text("unused = 1  # noqa: F841\n", encoding="utf-8")
    finding = check_suppressions.SuppressionFinding(
        file_path=file_path,
        line_num=1,
        kind="noqa",
        codes=("F841",),
        line_text="unused = 1  # noqa: F841",
    )

    needed, reason = check_suppressions.check_if_needed(
        finding,
        repo_root=repo_root,
        src_root=src_root,
    )

    assert needed is False
    assert "no justification" in reason
    # The rationale extractor recognises both comment styles.
    justified_noqa = check_suppressions.SuppressionFinding(
        file_path=file_path,
        line_num=1,
        kind="noqa",
        codes=("F841",),
        line_text="unused = 1  # noqa: F841 - fixture keeps the name visible",
    )
    justified_ignore = check_suppressions.SuppressionFinding(
        file_path=file_path,
        line_num=1,
        kind="type-ignore",
        codes=("assignment",),
        line_text="x = y  # type: ignore[assignment]  # narrowing is deliberate",
    )
    assert check_suppressions._suppression_rationale(justified_noqa)
    assert check_suppressions._suppression_rationale(justified_ignore)


def _run_update_pip_wrapper_harness(driver: str, tmp_path: Path) -> str:
    """Run update.sh's pin/wrapper helpers against a fake pip; return its arg log.

    The helpers are extracted verbatim from the script (the contiguous block
    from the pin state through ``pip_install_verbose``) so the test exercises
    the shipped code, not a copy.
    """
    script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    start = script.index('LOCAL_MLX_CONSTRAINT_FILE=""')
    end = script.index("# Helper function: pip install for build/infrastructure tools only.")
    helpers = script[start:end]

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    pip_log = tmp_path / "pip-args.log"
    fake_pip = fake_bin / "pip"
    safe_io.write_text_no_follow(
        fake_pip,
        "#!/bin/bash\n"
        f'echo "ARGS: $*" >> "{pip_log}"\n'
        f'echo "CALLER_PIP_CONSTRAINT: ${{PIP_CONSTRAINT:-unset}}" >> "{pip_log}"\n',
        mode=0o755,
    )

    completed = _run_bash_script(
        helpers + "\n" + driver,
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"},
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    log_text = safe_io.read_text_no_follow(pip_log) if pip_log.exists() else ""
    return log_text + completed.stdout


def test_update_pip_wrappers_normal_and_forced_without_pin(tmp_path: Path) -> None:
    """Without a pin, wrappers pass eager upgrades and honour FORCE_REINSTALL."""
    log = _run_update_pip_wrapper_harness("pip_install somepkg", tmp_path)
    assert "--constraint" not in log
    assert "--force-reinstall" not in log

    log = _run_update_pip_wrapper_harness("FORCE_REINSTALL=1\npip_install somepkg", tmp_path)
    assert "--force-reinstall" in log
    assert "--constraint" not in log


def test_update_pip_wrappers_pin_constrains_and_suppresses_force(tmp_path: Path) -> None:
    """The mlx pin adds a private --constraint and outranks FORCE_REINSTALL.

    Regression: FORCE_REINSTALL plus the pin previously produced
    ResolutionImpossible (the exact local dev version cannot come from PyPI);
    local-source preservation must win, with the suppression logged.
    """
    driver = """
get_installed_distribution_version() { echo "0.32.2.dev20260825+abc123"; }
pin_local_mlx_build
pip_install somepkg
FORCE_REINSTALL=1
pip_install otherpkg
"""
    log = _run_update_pip_wrapper_harness(driver, tmp_path)
    assert "--constraint" in log
    assert "--force-reinstall" not in log
    assert "FORCE_REINSTALL suppressed" in log
    assert "Pinned local mlx 0.32.2.dev20260825+abc123" in log


def test_update_pin_failure_is_fatal_when_version_unreadable(tmp_path: Path) -> None:
    """An unpinnable local build must stop the run, not continue unprotected."""
    driver = """
get_installed_distribution_version() { echo ""; }
if pin_local_mlx_build; then
    echo "PIN_RC: 0"
else
    echo "PIN_RC: 1"
fi
"""
    log = _run_update_pip_wrapper_harness(driver, tmp_path)
    assert "PIN_RC: 1" in log
    assert "refusing to continue" in log


def test_update_pip_wrappers_preserve_caller_constraint_and_clean_up(tmp_path: Path) -> None:
    """Caller PIP_CONSTRAINT passes through untouched; the pin file is removed on exit."""
    caller_file = tmp_path / "caller-constraints.txt"
    caller_file.write_text("requests==2.0.0\n", encoding="utf-8")
    driver = f"""
export PIP_CONSTRAINT="{caller_file}"
get_installed_distribution_version() {{ echo "0.32.2.dev20260825+abc123"; }}
pin_local_mlx_build
pip_install somepkg
echo "PINFILE: $LOCAL_MLX_CONSTRAINT_FILE"
"""
    log = _run_update_pip_wrapper_harness(driver, tmp_path)
    assert f"CALLER_PIP_CONSTRAINT: {caller_file}" in log
    pin_file = next(
        line.split("PINFILE: ", 1)[1].strip()
        for line in log.splitlines()
        if line.startswith("PINFILE: ")
    )
    assert pin_file
    assert not Path(pin_file).exists(), "EXIT trap must remove the pin file"


def test_pip_show_helpers_survive_set_e_pipefail_with_chatty_pip(tmp_path: Path) -> None:
    """The helpers must not die under `set -euo pipefail` however chatty pip is.

    Regression: `pip show | awk '{...; exit}'` raced SIGPIPE — awk quit at the
    matched line, pip took EPIPE, and once the updater ran under live `set -e`
    the failing command substitution in `pin_local_mlx_build` killed the whole
    script with no output, right after "mlx installed successfully".
    """
    script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    helper_names = (
        "pip_show_field",
        "get_editable_project_location",
        "get_installed_distribution_version",
    )
    helper_parts: list[str] = []
    for name in helper_names:
        match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", script, re.MULTILINE | re.DOTALL)
        assert match is not None, f"helper {name} missing from update.sh"
        helper_parts.append(match.group(0))
    helper_block = "".join(helper_parts)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python"
    lines = "\n".join(f"Filler-{i}: value" for i in range(4000))
    safe_io.write_text_no_follow(
        fake_python,
        "#!/bin/bash\n"
        'echo "Name: mlx"\n'
        'echo "Version: 0.32.2.dev1+abc"\n'
        f'cat <<"BULK"\n{lines}\nBULK\n'
        'echo "Editable project location: /tmp/mlx"\n',
        mode=0o755,
    )
    driver = (
        "set -euo pipefail\n"
        + helper_block
        + '\nversion="$(get_installed_distribution_version mlx)"\n'
        + 'location="$(get_editable_project_location mlx)"\n'
        + 'echo "VERSION: $version"\n'
        + 'echo "LOCATION: $location"\n'
    )
    completed = _run_bash_script(
        driver, env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    )
    assert completed.returncode == 0, completed.stderr
    assert "VERSION: 0.32.2.dev1+abc" in completed.stdout
    assert "LOCATION: /tmp/mlx" in completed.stdout


def _skill_frontmatter(text: str) -> dict[str, object]:
    """Return a SKILL.md's YAML frontmatter as a mapping."""
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert match is not None, "SKILL.md must start with a frontmatter block"
    frontmatter = yaml.safe_load(match.group(1))
    assert isinstance(frontmatter, dict), "SKILL.md frontmatter must be a mapping"
    return frontmatter


def test_agent_skills_are_well_formed_and_listed() -> None:
    """Adapted from upstream mlx-vlm's ``skills/scripts/validate_skills.py``.

    Every skill: frontmatter ``name`` equal to its directory, a real trigger
    sentence as ``description``, a row in the Copilot skills table, and no
    ``uv`` commands in its code fences (this repo is conda + pip). Upstream
    skills cited as sources must exist upstream.
    """
    skill_dirs = sorted(path for path in AGENT_SKILLS_DIR.iterdir() if path.is_dir())
    assert skill_dirs, "no skills found"
    copilot_text = COPILOT_INSTRUCTIONS.read_text(encoding="utf-8")
    for skill_dir in skill_dirs:
        text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
        frontmatter = _skill_frontmatter(text)
        assert frontmatter.get("name") == skill_dir.name, skill_dir.name
        assert len(str(frontmatter.get("description", ""))) >= 40, skill_dir.name
        assert f"| `{skill_dir.name}` |" in copilot_text, f"{skill_dir.name} missing from table"
        for fence in re.findall(r"```[a-z]*\n(.*?)```", text, re.DOTALL):
            for line in fence.splitlines():
                assert not line.strip().startswith("uv "), f"{skill_dir.name}: uv command"
        for cited in re.findall(r"skills/skills/([a-z0-9-]+)", text):
            assert cited in UPSTREAM_MLX_VLM_SKILLS, f"{skill_dir.name} cites unknown {cited}"
        for cited in re.findall(r"\.ai/skills/([a-z0-9-]+)", text):
            assert cited in UPSTREAM_TRANSFORMERS_SKILLS, f"{skill_dir.name} cites unknown {cited}"
    # Claude Code discovers project skills under .claude/skills; that path is a
    # committed link to the single source of truth, never a second copy.
    claude_skills = REPO_ROOT / ".claude" / "skills"
    assert claude_skills.is_symlink(), ".claude/skills must be a symlink, not a copy"
    assert claude_skills.resolve() == AGENT_SKILLS_DIR.resolve()


def test_typing_skill_does_not_cite_removed_stub_tooling() -> None:
    """Do not direct typing repairs into removed stub-generation infrastructure."""
    text = safe_io.read_text_no_follow(AGENT_SKILLS_DIR / "add-or-fix-type-checking/SKILL.md")
    assert "../typings" not in text
    assert "tools.generate_stubs" not in text


def test_benchmark_skill_isolates_retained_outputs() -> None:
    """Both sides retain separate artifacts, and B explicitly compares with A."""
    text = safe_io.read_text_no_follow(AGENT_SKILLS_DIR / "benchmarking-mlx-vlm/SKILL.md")
    commands = []
    for fence in re.findall(r"```bash\n(.*?)```", text, re.DOTALL):
        for line in fence.replace("\\\n", " ").splitlines():
            if "python -m check_models " in line:
                lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
                lexer.whitespace_split = True
                commands.append(list(lexer))
    assert len(commands) == 2
    outputs = [command[command.index("--output-dir") + 1] for command in commands]
    assert outputs[0] != outputs[1]
    assert all(output.startswith("$benchmark_dir/") for output in outputs)
    assert commands[0][commands[0].index("--compare-with") + 1] == "none"
    comparison = commands[1][commands[1].index("--compare-with") + 1]
    assert comparison == f"{outputs[0]}/results.jsonl"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("cleanup", "answer\n12.0 0.5 stop\n"),
        ("missing", "<raw>answer</raw>\n12.0 0.5 stop\n"),
        ("nonstring", "<raw>answer</raw>\n12.0 0.5 stop\n"),
        ("empty", "\nNo chunks returned; no final-chunk metrics.\n"),
    ],
)
def test_native_repro_skill_stream_example(tmp_path: Path, case: str, expected: str) -> None:
    """Execute the documented probe with fake upstream modules, never MLX or weights."""
    text = safe_io.read_text_no_follow(AGENT_SKILLS_DIR / "native-mlx-vlm-repro/SKILL.md")
    example = next(
        fence
        for fence in re.findall(r"```python\n(.*?)```", text, re.DOTALL)
        if "from mlx_vlm.generate import stream_generate" in fence
    )
    setup = dedent(
        """\
        import sys
        from types import ModuleType, SimpleNamespace

        case = sys.argv[1]
        processor = SimpleNamespace()
        if case == "cleanup":
            processor.clean_output = lambda text: text.replace("<raw>", "").replace("</raw>", "")
        elif case == "nonstring":
            processor.clean_output = lambda text: None
        elif case == "empty":
            def unexpected_cleanup(text):
                raise AssertionError("An empty stream must not invoke output cleanup")
            processor.clean_output = unexpected_cleanup
        chunks = [] if case == "empty" else [
            SimpleNamespace(text="ignored draft", is_draft=True),
            SimpleNamespace(text="<raw>answer", is_draft=False),
            SimpleNamespace(text="</raw>", generation_tps=12.0, peak_memory=0.5, finish_reason="stop"),
        ]
        for name in ("mlx_vlm", "mlx_vlm.generate", "mlx_vlm.prompt_utils", "mlx_vlm.utils"):
            sys.modules[name] = ModuleType(name)
        sys.modules["mlx_vlm.generate"].stream_generate = lambda **kwargs: iter(chunks)
        sys.modules["mlx_vlm.prompt_utils"].apply_chat_template = lambda *a, **kw: "formatted"
        sys.modules["mlx_vlm.utils"].load = lambda *a, **kw: (SimpleNamespace(config={}), processor)
        MODEL, PROMPT, IMAGE = "fake-model", "prompt", "fake-image"
        LOAD_KWARGS, TEMPLATE_KWARGS, GENERATE_KWARGS, EOS_TOKENS = {}, {}, {}, []
        """
    )
    completed = subprocess.run(  # noqa: S603 - repo-owned example, fake upstream, no model loading
        [sys.executable, "-P", "-c", setup + "\n" + example, case],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == expected


def test_batched_noqa_audit_slices_ruff_output_per_finding(tmp_path: Path) -> None:
    """One ruff run over every noqa variant returns each finding only its own lines."""
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    safe_io.write_text_no_follow(first, "import os  # noqa: F401 - kept for the audit\n")
    safe_io.write_text_no_follow(
        second, "value = 1\nother = missing_name  # noqa: F821 - kept for the audit\n"
    )
    findings = [
        *check_suppressions.find_suppressions(first),
        *check_suppressions.find_suppressions(second),
    ]
    assert [finding.kind for finding in findings] == ["noqa", "noqa"]

    outputs = check_suppressions._batch_noqa_audit_outputs(findings, src_root=tmp_path)

    assert set(outputs) == {(first, 1), (second, 2)}
    assert "F401" in outputs[first, 1]
    assert "F821" in outputs[second, 2]
    assert "F401" not in outputs[second, 2]
    assert "second" not in outputs[first, 1]
    assert "first" not in outputs[second, 2]
    assert list(tmp_path.glob("*.suppression-audit.*")) == []
    for finding in findings:
        needed, reason = check_suppressions.check_if_needed(
            finding,
            repo_root=tmp_path,
            src_root=tmp_path,
            audit_output=outputs[finding.file_path, finding.line_num],
        )
        assert needed is True, reason


def test_batched_output_is_only_used_for_noqa_findings(tmp_path: Path) -> None:
    """A line carrying both a noqa and a type: ignore must not feed mypy's finding ruff output."""
    file_path = tmp_path / "mixed.py"
    safe_io.write_text_no_follow(
        file_path,
        "import os  # noqa: F401 - kept  # type: ignore[attr-defined]  # kept\n",
    )
    findings = check_suppressions.find_suppressions(file_path)
    kinds = {finding.kind for finding in findings}
    assert kinds >= {"noqa", "type-ignore"}
    outputs = {(file_path, 1): "mixed.py:1:8: F401 `os` imported but unused"}
    for finding in findings:
        chosen = check_suppressions._batched_output_for(finding, outputs)
        if finding.kind == "noqa":
            assert chosen is not None
        else:
            assert chosen is None


_TEXT_ONLY_MISTRAL_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}"
    "{{ '[INST]' + message['content'] + '[/INST]' }}{% elif message['role'] == 'system' %}"
    "{{ '[SYSTEM_PROMPT]' + message['content'] + '[/SYSTEM_PROMPT]' }}{% endif %}{% endfor %}"
)
_MULTIMODAL_MISTRAL_TEMPLATE = (
    "{%- for message in messages %}{%- if message['content'] is string %}{{ message['content'] }}"
    "{%- else %}{%- for block in message['content'] %}{%- if block['type'] == 'text' %}"
    "{{ block['text'] }}{%- endif %}{%- endfor %}{%- endif %}{%- endfor %}"
)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://example.test/config.json", True),
        ("http://localhost/config.json", True),
        ("HTTPS://example.test/config.json", True),
        ("file:///tmp/config.json", False),
        ("data:text/plain,config", False),
        ("ftp://example.test/config.json", False),
    ],
)
def test_hub_precheck_fetch_allows_only_http_schemes(
    monkeypatch: pytest.MonkeyPatch, url: str, *, allowed: bool
) -> None:
    """A configured Hub endpoint must not turn metadata fetching into a local read."""
    calls: list[tuple[str, int, str | None]] = []

    def fetch(request: Request, *, timeout: int) -> io.BytesIO:
        calls.append((request.full_url, timeout, request.get_header("Authorization")))
        return io.BytesIO(b'{"model_type":"example"}')

    monkeypatch.setattr(hub_precheck, "urlopen", fetch)
    result = hub_precheck._fetch_text(url, {"Authorization": "Bearer fixture"})
    assert result == ('{"model_type":"example"}' if allowed else None)
    assert calls == ([(url, 30, "Bearer fixture")] if allowed else [])


def test_hub_precheck_template_shape_separates_text_only_from_multimodal_templates() -> None:
    """The Mistral-Small-3.2 conversion's template is the text-only shape; Ministral's is not."""
    shape = hub_precheck.template_shape
    assert shape(_TEXT_ONLY_MISTRAL_TEMPLATE) == "string-only"
    assert shape(_MULTIMODAL_MISTRAL_TEMPLATE) == "iterates-content"
    assert shape("{% if message.content is string %}{{ message.content }}{% endif %}") == (
        "iterates-content"
    )
    assert shape("{% for item in message.content %}{{ item.text }}{% endfor %}") == (
        "iterates-content"
    )
    assert shape("") == "absent"
    assert shape(None) == "absent"
    assert shape("{{ messages | tojson }}") == "unknown"


def test_hub_precheck_reads_named_templates_from_tokenizer_config() -> None:
    read = hub_precheck._template_from_tokenizer_config
    assert read(json.dumps({"chat_template": _TEXT_ONLY_MISTRAL_TEMPLATE})) == (
        _TEXT_ONLY_MISTRAL_TEMPLATE
    )
    named = json.dumps(
        {"chat_template": [{"name": "default", "template": "{{ x }}"}, {"name": "tool_use"}]}
    )
    assert read(named) == "{{ x }}"
    assert read(json.dumps({"model_max_length": 1})) is None
    assert read("not json") is None
    assert read(None) is None


def test_hub_precheck_layout_rule_matches_the_server_style_filter() -> None:
    assert (
        hub_precheck.layout_missing(["config.json", "tokenizer_config.json", "model.safetensors"])
        == []
    )
    assert (
        hub_precheck.layout_missing(
            ["config.json", "tokenizer_config.json", "model.safetensors.index.json"]
        )
        == []
    )
    assert hub_precheck.layout_missing(["config.json", "README.md"]) == [
        "tokenizer_config.json",
        "*.safetensors",
    ]
    # mlx-vlm's loader reads params.json when config.json is absent.
    assert (
        hub_precheck.layout_missing(["params.json", "tokenizer_config.json", "a.safetensors"]) == []
    )
    assert hub_precheck.layout_missing(["tokenizer_config.json", "a.safetensors"]) == [
        "config.json (or params.json)"
    ]


def _candidate(**overrides: object) -> hub_precheck.HubCandidate:
    base: dict[str, object] = {
        "repo_id": "org/model",
        "files": ("config.json", "tokenizer_config.json", "model.safetensors"),
        "size_gb": 4.2,
        "model_type": "mistral3",
        "resolved_model_type": "mistral3",
        "arch_supported": True,
        "template": "iterates-content",
    }
    base.update(overrides)
    return hub_precheck.HubCandidate(**typing.cast("dict[str, typing.Any]", base))


def test_hub_precheck_memory_verdict_uses_weights_against_memory_facts() -> None:
    """Weights larger than unified memory block; larger than the working set warn."""
    status, reasons = _candidate(weights_gb=173.8, memory_gb=137.4, working_set_gb=103.1).verdict()
    assert status == "BLOCKED"
    assert any("exceed this Mac's 137.4 GB of unified memory" in reason for reason in reasons)
    status, reasons = _candidate(weights_gb=110.0, memory_gb=137.4, working_set_gb=103.1).verdict()
    assert status == "WARN"
    assert any("recommended working set (103.1 GB)" in reason for reason in reasons)
    assert _candidate(weights_gb=6.0, memory_gb=137.4, working_set_gb=103.1).verdict() == (
        "OK",
        [],
    )
    # Unknown memory facts never produce a memory verdict.
    assert _candidate(weights_gb=500.0).verdict() == ("OK", [])
    assert hub_precheck._gigabytes(137_438_953_472) == 137.4
    assert hub_precheck._gigabytes(None) is None


def _fetch_with_siblings(
    monkeypatch: pytest.MonkeyPatch,
    siblings: Mapping[str, int | None],
    fetched: dict[str, str] | None = None,
    pipeline_tag: str | None = None,
    card_data: dict[str, object] | None = None,
    bases_of: Mapping[str, tuple[str, ...]] | None = None,
    cached: Mapping[str, tuple[str, ...]] | None = None,
    config_file: str = "config.json",
    unserved: tuple[str, ...] = (),
) -> hub_precheck.HubCandidate:
    """Run fetch_candidate against a mocked hub listing (16 GB memory, 12 GB working set).

    Lineage lookups are injected too, so no test reads the hub or the real cache.
    ``unserved`` files stay listed but every read of them fails (a gated repo).
    """

    class _Sibling:
        def __init__(self, name: str, size: int | None) -> None:
            self.rfilename = name
            self.size = size

    class _Api:
        def model_info(self, _repo_id: str, **_kwargs: object) -> object:
            listing = [_Sibling(n, s) for n, s in siblings.items()]
            return type(
                "Info",
                (),
                {"siblings": listing, "pipeline_tag": pipeline_tag, "card_data": card_data},
            )()

    texts = {config_file: '{"model_type": "qwen3_vl"}', **(fetched or {})}
    siblings = {**dict.fromkeys(texts, 100), **siblings}
    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_url", lambda _repo, name: name)
    monkeypatch.setattr(huggingface_hub.utils, "build_hf_headers", dict)
    monkeypatch.setattr(
        hub_precheck,
        "_fetch_text",
        lambda url, _headers: None if url in unserved else texts.get(url),
    )
    return hub_precheck.fetch_candidate(
        "org/repo",
        # Like arch_precheck_for_model_type: no model_type, nothing checked.
        arch_check=lambda raw: (None, None, None) if raw is None else (str(raw), str(raw), True),
        memory_check=lambda: (16_000_000_000, 12_000_000_000),
        bases_of=lambda repo: (bases_of or {}).get(repo, ()),
        cached_bases=lambda: cached or {},
    )


def test_hub_precheck_memory_counts_only_the_weights_the_loader_selects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a nested alternate checkpoint was added in, turning a 6 GB model BLOCKED."""
    base = {"config.json": 100, "tokenizer_config.json": 100}
    nested = _fetch_with_siblings(
        monkeypatch,
        {**base, "model.safetensors": 6_000_000_000, "original/model.safetensors": 20_000_000_000},
    )
    assert nested.weights_gb == 6.0
    assert nested.size_gb == 26.0  # the whole repository stays a separate figure
    assert "unified memory" not in " ".join(nested.verdict()[1])

    index = json.dumps({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}})
    indexed = _fetch_with_siblings(
        monkeypatch,
        {
            **base,
            "model.safetensors.index.json": 100,
            "model-1.safetensors": 4_000_000_000,
            "model-2.safetensors": 4_000_000_000,
            "extra.safetensors": 30_000_000_000,
        },
        {"model.safetensors.index.json": index},
    )
    assert indexed.weights_gb == 8.0

    unsized = _fetch_with_siblings(
        monkeypatch, {**base, "model-1.safetensors": 4_000_000_000, "model-2.safetensors": None}
    )
    assert unsized.weights_gb is None
    status, reasons = unsized.verdict()
    assert status == "WARN"
    assert any("memory fit not assessed" in reason for reason in reasons)


def test_hub_precheck_reads_the_template_in_the_processors_file_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: chat_template.json was never read (Idefics3 looked text-only)."""
    base = {"tokenizer_config.json": 100, "model.safetensors": 1_000}
    multimodal = '{"chat_template": "{% for part in message[\'content\'] %}{% endfor %}"}'
    text_only = '{"chat_template": "{{ bos }}{{ message[\'content\'] + eos }}"}'
    candidate = _fetch_with_siblings(
        monkeypatch,
        base,
        {"chat_template.json": multimodal, "tokenizer_config.json": text_only},
        pipeline_tag="image-text-to-text",
    )
    assert (candidate.template, candidate.template_source) == (
        "iterates-content",
        "chat_template.json",
    )
    assert candidate.pipeline_tag == "image-text-to-text"
    rendered = hub_precheck.render([candidate])
    assert "template from: chat_template.json; pipeline_tag: image-text-to-text" in rendered
    only_tokenizer = _fetch_with_siblings(monkeypatch, base, {"tokenizer_config.json": text_only})
    status, reasons = only_tokenizer.verdict()
    assert status == "BLOCKED"
    assert any("text-only chat template in tokenizer_config.json" in reason for reason in reasons)


def test_hub_precheck_records_checkpoint_model_code_instead_of_blocking_the_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """config.json model_file makes mlx-vlm import checkpoint code, so no package is needed."""
    config = '{"model_type": "brand_new", "model_file": "modeling.py"}'
    template = '{"chat_template": "{% for part in message[\'content\'] %}{% endfor %}"}'
    candidate = _fetch_with_siblings(
        monkeypatch,
        {"tokenizer_config.json": 100, "model.safetensors": 1_000},
        {"config.json": config, "tokenizer_config.json": template},
    )
    assert candidate.model_file == "modeling.py"
    assert candidate.arch_supported is None
    status, reasons = candidate.verdict()
    assert status == "WARN"
    assert any(
        "model_file='modeling.py'" in reason and "runs that file" in reason for reason in reasons
    )


def test_hub_precheck_reads_the_config_file_the_loader_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """params.json only when config.json is absent; a malformed config.json is not skipped."""
    base = {"tokenizer_config.json": 100, "model.safetensors": 1_000}
    native = _fetch_with_siblings(monkeypatch, base, config_file="params.json")
    assert (native.config_source, native.model_type) == ("params.json", "qwen3_vl")
    assert "config from: params.json" in hub_precheck.render([native])
    assert not any("cache layout" in reason for reason in native.verdict()[1])

    texts = {"config.json": "not json", "params.json": '{"model_type": "x"}'}
    assert hub_precheck._config_facts(texts, texts.get) == (None, None, "config.json")
    unread = _candidate(model_type=None, arch_supported=None, config_source="config.json")
    assert "architecture not checked: no model_type in config.json" in unread.verdict()[1]


def test_hub_precheck_lineage_helpers_follow_declared_bases() -> None:
    """Card bases normalise, chains stop at the hop limit and cycles, relatives match ids."""
    assert hub_precheck.declared_bases({"base_model": "org/base"}) == ("org/base",)
    assert hub_precheck.declared_bases({"base_model": ["a/x", " a/x ", "", 3, "b/y"]}) == (
        "a/x",
        "b/y",
    )
    assert hub_precheck.declared_bases({"license": "mit"}) == ()
    assert hub_precheck.declared_bases(None) == ()

    parents = {"q/quant": ("f/tune",), "f/tune": ("g/base",), "g/base": ("g/pre",)}
    looked_up: list[str] = []

    def bases_of(repo: str) -> tuple[str, ...]:
        looked_up.append(repo)
        return parents.get(repo, ())

    # Three hops are reported; the third is never looked up.
    assert hub_precheck.lineage(("f/tune",), bases_of) == (("f/tune", "g/base", "g/pre"), ())
    assert looked_up == ["f/tune", "g/base"]

    # A base whose card cannot be read stays in the chain and is reported as unread.
    def unreadable_base(repo: str) -> tuple[str, ...]:
        if repo == "g/base":
            raise hub_precheck.BaseCardUnreadableError(repo)
        return parents.get(repo, ())

    assert hub_precheck.lineage(("f/tune",), unreadable_base) == (
        ("f/tune", "g/base"),
        ("g/base",),
    )
    # A cycle, in any letter case, ends the chain instead of repeating it.
    cyclic = {"a/one": ("A/Two",), "a/two": ("a/ONE",)}
    assert hub_precheck.lineage(("a/one",), lambda repo: cyclic.get(repo.lower(), ())) == (
        ("a/one", "A/Two"),
        (),
    )

    cached = {
        "mlx/base-4bit": ("G/Base",),  # declares the shared base (case differs)
        "g/base": (),  # is the base itself
        "mlx/finetune-of-candidate": ("org/candidate",),  # declares the candidate
        "org/candidate": (),  # the candidate itself is never its own relative
        "mlx/unrelated": ("x/other",),
    }
    assert hub_precheck.cached_relatives("org/candidate", ("f/tune", "g/base"), cached) == (
        ("g/base", "g/base"),
        ("mlx/base-4bit", "G/Base"),
        ("mlx/finetune-of-candidate", "org/candidate"),
    )


def test_hub_precheck_reports_lineage_as_facts_not_verdicts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression: a Gemma-4-E4B fine-tune was downloaded before its card showed the base."""
    template = '{"chat_template": "{% for part in message[\'content\'] %}{% endfor %}"}'
    candidate = _fetch_with_siblings(
        monkeypatch,
        {"tokenizer_config.json": 100, "model.safetensors": 1_000},
        {"tokenizer_config.json": template},
        card_data={"base_model": "nvidia/Bolt-E4B-BF16"},
        bases_of={"nvidia/Bolt-E4B-BF16": ("google/gemma-4-E4B-it",)},
        cached={"mlx-community/gemma-4-e4b-it-4bit": ("google/gemma-4-E4B-it",)},
    )
    assert candidate.base_models == ("nvidia/Bolt-E4B-BF16", "google/gemma-4-E4B-it")
    assert candidate.cached_relatives == (
        ("mlx-community/gemma-4-e4b-it-4bit", "google/gemma-4-E4B-it"),
    )
    assert candidate.already_cached is False
    # Lineage prompts a look at the card; it never changes the verdict.
    assert candidate.verdict() == ("OK", [])
    rendered = hub_precheck.render([candidate])
    assert "base: nvidia/Bolt-E4B-BF16 → google/gemma-4-E4B-it" in rendered
    assert (
        "cached models with a shared base: mlx-community/gemma-4-e4b-it-4bit "
        "(via google/gemma-4-E4B-it)"
    ) in rendered

    assert hub_precheck.main(["org/repo", "--json"], fetch=lambda _repo: candidate) == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["base_models"] == ["nvidia/Bolt-E4B-BF16", "google/gemma-4-E4B-it"]
    assert payload["cached_relatives"] == [
        ["mlx-community/gemma-4-e4b-it-4bit", "google/gemma-4-E4B-it"]
    ]

    # Without a declared base there is no chain, and a cached copy is named as such.
    plain = _fetch_with_siblings(
        monkeypatch,
        {"tokenizer_config.json": 100, "model.safetensors": 1_000},
        {"tokenizer_config.json": template},
        cached={"org/repo": ()},
    )
    assert (plain.base_models, plain.cached_relatives, plain.already_cached) == ((), (), True)
    assert "already cached: yes" in hub_precheck.render([plain])
    assert "base:" not in hub_precheck.render([plain])


def test_hub_precheck_weight_selection_mirrors_the_loader() -> None:
    """Index shards that exist win; else root-level files, never consolidated or nested ones."""
    select = hub_precheck.selected_weight_files
    files = ["a.safetensors", "consolidated.safetensors", "sub/b.safetensors", "s1.safetensors"]
    assert select(files, None) == ("a.safetensors", "s1.safetensors")
    assert select(files, json.dumps({"weight_map": {"x": "s1.safetensors"}})) == ("s1.safetensors",)
    # An index none of whose shards exist, or a broken one, falls back like the loader.
    assert select(files, json.dumps({"weight_map": {"x": "gone.safetensors"}})) == (
        "a.safetensors",
        "s1.safetensors",
    )
    assert select(files, "{not json") == ("a.safetensors", "s1.safetensors")


def test_hub_precheck_verdicts_block_layout_architecture_and_text_only_templates() -> None:
    assert _candidate().verdict() == ("OK", [])
    status, reasons = _candidate(template="string-only").verdict()
    assert status == "BLOCKED"
    assert any("text-only chat template" in reason for reason in reasons)
    status, reasons = _candidate(
        model_type="internvl", resolved_model_type="internvl", arch_supported=False
    ).verdict()
    assert status == "BLOCKED"
    assert "no mlx-vlm package for model_type 'internvl'" in reasons[0]
    status, reasons = _candidate(files=("config.json",)).verdict()
    assert status == "BLOCKED"
    assert "missing tokenizer_config.json, *.safetensors" in reasons[0]
    status, reasons = _candidate(template="unknown", arch_supported=None).verdict()
    assert status == "WARN"
    assert len(reasons) == 2
    status, reasons = _candidate(error="404 Client Error").verdict()
    assert status == "BLOCKED"
    assert reasons == ["hub read failed: 404 Client Error"]


def test_hub_precheck_cli_renders_verdicts_and_exits_nonzero_when_blocked(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI takes an injected fetcher so no network is touched."""
    candidates = {
        "org/good": _candidate(repo_id="org/good"),
        "org/text-only": _candidate(repo_id="org/text-only", template="string-only"),
    }
    assert hub_precheck.main(["org/good"], fetch=candidates.__getitem__) == 0
    out = capsys.readouterr().out
    assert out.startswith("OK ")
    assert "org/good" in out
    assert hub_precheck.main(["org/good", "org/text-only"], fetch=candidates.__getitem__) == 1
    out = capsys.readouterr().out
    assert "BLOCKED" in out
    assert "text-only chat template" in out
    assert hub_precheck.main(["org/text-only", "--json"], fetch=candidates.__getitem__) == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["status"] == "BLOCKED"
    assert payload["repo_id"] == "org/text-only"


def test_arch_precheck_for_model_type_resolves_aliases_and_rejects_empty() -> None:
    """The hub pre-check and the cached-repo precheck share one resolution."""
    assert check_models.arch_precheck_for_model_type(None) == (None, None, None)
    assert check_models.arch_precheck_for_model_type("") == (None, None, None)
    model_type, resolved, supported = check_models.arch_precheck_for_model_type("MISTRAL3")
    assert (model_type, resolved) == ("mistral3", "mistral3")
    assert supported in (True, None)


def _git(cwd: Path, *args: str) -> str:
    """Run git with a fixed identity; return stdout."""
    return subprocess.run(  # noqa: S603 - fixed git argv built by the test
        [  # noqa: S607 - git from PATH in a test
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "init.defaultBranch=main",
            *args,
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_update_pull_failure_stops_with_diagnostics(tmp_path: Path) -> None:
    """A diverged checkout stops the run; the report names both sides of the divergence.

    Continuing past a failed pull left the repo unbuilt and, for mlx, never
    pinned, so later eager upgrades could replace the local build.
    """
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q")
    safe_io.write_text_no_follow(origin / "kernel.h", "v1\n")
    _git(origin, "add", "kernel.h")
    _git(origin, "commit", "-q", "-m", "initial")
    _git(tmp_path, "clone", "-q", str(origin), "checkout")
    checkout = tmp_path / "checkout"
    safe_io.write_text_no_follow(origin / "kernel.h", "v2 upstream\n")
    _git(origin, "commit", "-q", "-am", "upstream fix")
    safe_io.write_text_no_follow(checkout / "local.txt", "local\n")
    _git(checkout, "add", "local.txt")
    _git(checkout, "commit", "-q", "-m", "local change")

    function = _update_script_function("report_git_pull_failure")
    result = _run_bash_script(
        f"{function}\ngit pull -q --ff-only 2>/dev/null && exit 9\n"
        f'report_git_pull_failure mlx "{checkout}"',
        check=True,
        cwd=checkout,
    )
    report = result.stdout
    assert "git pull --ff-only failed for mlx" in report
    assert "upstream fix" in report
    assert "local change" in report
    assert "Nothing was built or reinstalled" in report

    script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    stage1 = script[script.index("# Stage 1: Sync") : script.index("# Stage 2: Verify")]
    assert "if git pull --ff-only; then" in stage1
    assert "return 1" in stage1[stage1.index("report_git_pull_failure") :]
    # mlx-vlm's requirements.txt is its dependency list; a separate
    # requirements pass ran before the mlx pin and could replace the local build.
    assert "-r requirements.txt" not in script


def test_update_reinstall_that_replaces_a_verified_local_build_stops(tmp_path: Path) -> None:
    """After the eager project reinstall, every install Stage 3b verified must still verify."""
    function = _update_script_function("verify_local_installs_survived_reconcile")
    driver = f"""
{function}
get_installed_distribution_version() {{ echo "0.7.4"; }}
pip_show_field() {{ echo "/site-packages"; }}
VERIFIED_LOCAL_INSTALLS=("mlx=/repo/mlx" "mlx-vlm=/repo/mlx-vlm")
verify_expected_editable_install() {{ [[ "$1" == "mlx" ]]; }}
verify_local_installs_survived_reconcile && exit 9
echo "status=$?"
VERIFIED_LOCAL_INSTALLS=()
verify_local_installs_survived_reconcile && echo "empty-ok"
"""
    result = _run_bash_script(driver, check=True, cwd=tmp_path)
    assert "replaced the local mlx-vlm build from /repo/mlx-vlm" in result.stdout
    assert "Installed now: 0.7.4" in result.stdout
    assert "status=1" in result.stdout
    assert "empty-ok" in result.stdout

    script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    assert (
        "reconcile_project_environment_from_pyproject\nverify_local_installs_survived_reconcile\n"
        in script
    )
    assert 'VERIFIED_LOCAL_INSTALLS+=("${REPO_NAMES[idx]}=${REPO_PATHS[idx]}")' in script


def test_update_failed_mlx_build_pins_the_surviving_local_install(tmp_path: Path) -> None:
    """A compile failure leaves the old editable build installed; later installs stay pinned.

    Regression: the failure branch did not pin the survivor, so the final
    eager project reinstall ran unconstrained and would have replaced the
    working local build with the PyPI wheel once a release overtook the local
    dev version. The stage's own stop is exercised by the
    ``test_update_local_stage_*`` tests below.
    """
    survivor = """
get_installed_distribution_version() { echo "0.32.3.dev20260912+229f5b430"; }
verify_expected_editable_install() { return 0; }
preserve_local_mlx_after_failed_build /repo/mlx
pip_install somepkg
"""
    log = _run_update_pip_wrapper_harness(survivor, tmp_path)
    assert "previous local build is still installed" in log
    assert "Pinned local mlx 0.32.3.dev20260912+229f5b430" in log
    assert "--constraint" in log

    replaced = """
get_installed_distribution_version() { echo "0.32.2"; }
verify_expected_editable_install() { return 1; }
preserve_local_mlx_after_failed_build /repo/mlx
pip_install somepkg
"""
    # A separate directory: the harness appends to one pip log per directory.
    replaced_dir = tmp_path / "replaced"
    replaced_dir.mkdir()
    log = _run_update_pip_wrapper_harness(replaced, replaced_dir)
    assert "nothing to pin" in log
    assert "--constraint" not in log


_LOCAL_MLX_VERSION = "0.32.5.dev20261110+abc123456"


def _run_local_mlx_stage(
    tmp_path: Path,
    *,
    failing_repo: str = "",
    pulled: bool = True,
    editable_survives: bool = True,
    caller_cmake_args: str | None = None,
    dirty_repo: str = "",
    toolchain_matches: bool = True,
    extra_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[str]], list[str]]:
    """Run update.sh's real Stage 1-3b function against fake ``git`` and ``pip``.

    The pin state, the pip wrappers and ``update_local_mlx_repos`` are the
    shipped text; only the helpers that inspect a real environment (editable
    origin, compiled revision, Metal toolchain) are replaced.
    ``editable_survives=False`` models an environment where the local install
    is gone: the editable-origin check and ``pip show`` both fail.
    ``dirty_repo`` names a checkout whose ``git status --porcelain`` is not
    empty, and ``toolchain_matches=False`` makes the recorded Metal compiler
    differ from the current one. Returns the final state the driver prints,
    keyed by name (``stamp`` is the recorded compiler, empty when none was
    written; ``deployment_target`` is MACOSX_DEPLOYMENT_TARGET as each pip
    call saw it), and the fake pip's calls as
    ``<checkout> CMAKE_ARGS=<value> :: <arguments>``.
    """
    script = (PKG_ROOT / "tools" / "update.sh").read_text(encoding="utf-8")
    start = script.index('LOCAL_MLX_CONSTRAINT_FILE=""')
    end = script.index("# pip-show helpers must be safe under live")
    helpers = (
        script[start:end]
        + _update_script_function("mlx_repo_rebuild_decision")
        + _update_script_function("update_local_mlx_repos")
    )

    work = tmp_path / "work"
    tools_dir = work / "check_models" / "src" / "tools"
    tools_dir.mkdir(parents=True)
    for repo in ("mlx", "mlx-vlm"):
        (work / repo / ".git").mkdir(parents=True)
    safe_io.write_text_no_follow(work / "mlx-vlm" / "requirements.txt", "mlx-audio>=0.6.2\n")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pip_log = tmp_path / "pip.log"
    safe_io.write_text_no_follow(
        fake_bin / "pip",
        "#!/bin/bash\n"
        f'echo "$(basename "$PWD") CMAKE_ARGS=${{CMAKE_ARGS:-unset}} :: $*" >> "{pip_log}"\n'
        f'echo "${{MACOSX_DEPLOYMENT_TARGET:-unset}}" >> "{tmp_path / "deployment-target.log"}"\n'
        f'[[ "$1" == "show" ]] && exit {0 if editable_survives else 1}\n'
        '[[ "$*" == *" -e "* && "$(basename "$PWD")" == "$FAKE_FAILING_REPO" ]] && exit 1\n'
        "exit 0\n",
        mode=0o755,
    )
    safe_io.write_text_no_follow(
        fake_bin / "git",
        "#!/bin/bash\n"
        'case "$*" in\n'
        '    "pull --ff-only") [[ "$FAKE_PULLED" == "1" ]] && touch "$PWD/.git/pulled" ;;\n'
        '    "rev-parse HEAD") [[ -f "$PWD/.git/pulled" ]] && echo bbbbbbbbbbbb || echo aaaaaaaaaaaa ;;\n'
        '    "rev-parse --short=9 HEAD") echo bbbbbbbbb ;;\n'
        '    "status --porcelain") [[ "$(basename "$PWD")" == "$FAKE_DIRTY_REPO" ]] && echo " M x.cpp" ;;\n'
        "esac\n"
        "exit 0\n",
        mode=0o755,
    )

    driver = f"""
COMPLETED_STEPS=()
VERIFIED_LOCAL_INSTALLS=()
LOCAL_MLX_READY=0
get_installed_distribution_version() {{ echo "{_LOCAL_MLX_VERSION}"; }}
verify_expected_editable_install() {{ return {0 if editable_survives else 1}; }}
installed_build_matches_checkout() {{ return 0; }}
mlx_build_toolchain_matches() {{ echo {1 if toolchain_matches else 0}; }}
metal_compiler_version() {{ echo "fake-metal 1"; }}
mlx_build_toolchain_stamp() {{ echo "{tmp_path}/toolchain-stamp"; }}
log_editable_install_provenance() {{ :; }}
pip_install_tool() {{ pip install -U "$@"; }}
update_local_mlx_repos
echo "status=$?"
echo "ready=$LOCAL_MLX_READY"
echo "cmake_after=${{CMAKE_ARGS:-unset}}"
echo "pin=$(cat "${{LOCAL_MLX_CONSTRAINT_FILE:-/dev/null}}" 2>/dev/null)"
printf 'verified=%s\\n' ${{VERIFIED_LOCAL_INSTALLS[@]+"${{VERIFIED_LOCAL_INSTALLS[@]}}"}}
echo "stamp=$(cat "{tmp_path}/toolchain-stamp" 2>/dev/null)"
"""
    env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "TMPDIR": str(tmp_path),
        "FAKE_FAILING_REPO": failing_repo,
        "FAKE_PULLED": "1" if pulled else "0",
        "FAKE_DIRTY_REPO": dirty_repo,
        "MLX_METAL_JIT": "on",
        **(extra_env or {}),
    }
    if caller_cmake_args is not None:
        env["CMAKE_ARGS"] = caller_cmake_args
    preamble = f"SCRIPT_DIR={tools_dir}\n{_update_script_checkout_constants()}"
    result = _run_bash_script(preamble + helpers + driver, env=env, cwd=tools_dir)
    assert result.returncode == 0, result.stderr + result.stdout
    state: dict[str, list[str]] = {"output": [result.stdout]}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key in {"status", "ready", "cmake_after", "pin", "verified", "stamp"}:
            state.setdefault(key, []).append(value)
    pip_calls = safe_io.read_text_no_follow(pip_log).splitlines() if pip_log.exists() else []
    target_log = tmp_path / "deployment-target.log"
    if target_log.exists():
        state["deployment_target"] = safe_io.read_text_no_follow(target_log).splitlines()
    return state, pip_calls


@pytest.mark.subprocess
def test_update_local_stage_builds_in_order_and_restores_cmake_args(tmp_path: Path) -> None:
    """Both checkouts advanced: mlx builds first, mlx-vlm installs under the mlx pin."""
    state, pip_calls = _run_local_mlx_stage(tmp_path, caller_cmake_args="-DCALLER=1")

    assert state["status"] == ["0"]
    assert state["ready"] == ["1"]
    assert state["pin"] == [f"mlx=={_LOCAL_MLX_VERSION}"]
    assert [entry.partition("=")[0] for entry in state["verified"]] == ["mlx", "mlx-vlm"]
    installs = [call for call in pip_calls if " -e " in call]
    assert [call.split(" ", 1)[0] for call in installs] == ["mlx", "mlx-vlm"]
    # The build setting is applied for the mlx build only and the caller's value comes back.
    assert "CMAKE_ARGS=-DCALLER=1 -DMLX_METAL_JIT=ON :: install -v -U" in installs[0]
    assert "-e .[dev]" in installs[0]
    assert "CMAKE_ARGS=-DCALLER=1 :: install -U --upgrade-strategy eager -e ." in installs[1]
    assert "--constraint" in installs[1]
    assert state["cmake_after"] == ["-DCALLER=1"]
    # mlx-audio is left to mlx-vlm's ordinary dependency resolution: no dry-run
    # probe, no --no-deps install, no metadata rewrite.
    assert not [call for call in pip_calls if "mlx-audio" in call or "--no-deps" in call]


@pytest.mark.subprocess
def test_update_local_stage_skips_verified_unchanged_checkouts_but_still_pins(
    tmp_path: Path,
) -> None:
    """Nothing pulled and both installs verified: no installs, and mlx is still pinned."""
    state, pip_calls = _run_local_mlx_stage(tmp_path, pulled=False)

    assert state["status"] == ["0"]
    assert state["ready"] == ["1"]
    assert state["pin"] == [f"mlx=={_LOCAL_MLX_VERSION}"]
    assert pip_calls == []


@pytest.mark.subprocess
@pytest.mark.parametrize(
    "editable_survives", [True, False], ids=["previous-build-survives", "no-local-install-left"]
)
def test_update_local_stage_stops_on_a_failed_mlx_build_without_a_pypi_install(
    tmp_path: Path, *, editable_survives: bool
) -> None:
    """A failed mlx build stops the stage; nothing is fetched from PyPI in its place."""
    state, pip_calls = _run_local_mlx_stage(
        tmp_path, failing_repo="mlx", editable_survives=editable_survives
    )

    assert state["status"] == ["1"]
    assert state["ready"] == ["0"]
    assert "failed to build/install from" in state["output"][0]
    # A surviving editable build is pinned for anything else that touches pip.
    assert state["pin"] == ([f"mlx=={_LOCAL_MLX_VERSION}"] if editable_survives else [""])
    # The temporary build setting does not outlive the failed build.
    assert state["cmake_after"] == ["unset"]
    installs = [call for call in pip_calls if " :: install " in call]
    assert installs[-1].startswith("mlx CMAKE_ARGS=-DMLX_METAL_JIT=ON :: install -v -U")
    # No install after the failed build: not mlx-vlm, and no PyPI mlx in place of the local one.
    assert not [call for call in installs if call.startswith("mlx-vlm ")]
    assert not [call for call in installs if re.search(r" mlx(==\S+)?$", call)]


@pytest.mark.subprocess
def test_update_local_stage_stops_when_a_built_install_is_not_the_local_editable(
    tmp_path: Path,
) -> None:
    """Both installs report success, yet the editable-origin check still gates the stage."""
    state, pip_calls = _run_local_mlx_stage(tmp_path, editable_survives=False)

    assert [call.split(" ", 1)[0] for call in pip_calls if " -e " in call] == ["mlx", "mlx-vlm"]
    assert state["status"] == ["1"]
    assert state["ready"] == ["0"]
    assert state["verified"] == [""]
    assert "Local build verification failed for mlx" in state["output"][0]


@pytest.mark.subprocess
def test_update_local_stage_stops_on_a_failed_mlx_vlm_install_with_mlx_pinned(
    tmp_path: Path,
) -> None:
    """A failed mlx-vlm install stops the stage with the freshly built mlx still pinned."""
    state, pip_calls = _run_local_mlx_stage(tmp_path, failing_repo="mlx-vlm")

    assert state["status"] == ["1"]
    assert state["pin"] == [f"mlx=={_LOCAL_MLX_VERSION}"]
    assert state.get("verified", [""]) == [""]
    assert pip_calls[-1].startswith("mlx-vlm CMAKE_ARGS=unset :: install -U")


@pytest.mark.subprocess
def test_update_local_stage_rebuilds_an_unchanged_checkout_with_local_changes(
    tmp_path: Path,
) -> None:
    """Nothing pulled, both verified, but mlx has uncommitted changes: mlx is rebuilt."""
    state, pip_calls = _run_local_mlx_stage(tmp_path, pulled=False, dirty_repo="mlx")

    assert "mlx has uncommitted or untracked changes — rebuild forced" in state["output"][0]
    rebuilt = [call.split(" ", 1)[0] for call in pip_calls if " -e " in call]
    assert rebuilt[:1] == ["mlx"]
    assert state["status"] == ["0"]


@pytest.mark.subprocess
@pytest.mark.parametrize("forced", [False, True], ids=["warns-only", "rebuild-requested"])
def test_update_local_stage_on_a_changed_metal_compiler(tmp_path: Path, *, forced: bool) -> None:
    """A new compiler only warns; MLX_REBUILD_ON_TOOLCHAIN_CHANGE=1 rebuilds mlx."""
    state, pip_calls = _run_local_mlx_stage(
        tmp_path,
        pulled=False,
        toolchain_matches=False,
        extra_env={"MLX_REBUILD_ON_TOOLCHAIN_CHANGE": "1"} if forced else None,
    )

    rebuilt = [call.split(" ", 1)[0] for call in pip_calls if " -e " in call]
    assert state["status"] == ["0"]
    if forced:
        assert "rebuild forced (MLX_REBUILD_ON_TOOLCHAIN_CHANGE=1)" in state["output"][0]
        assert rebuilt[0] == "mlx"
    else:
        assert "Kernels built by the old toolchain stay in use" in state["output"][0]
        assert rebuilt == []


@pytest.mark.subprocess
@pytest.mark.parametrize("failing_repo", ["", "mlx"], ids=["build-succeeds", "build-fails"])
def test_update_local_stage_records_the_compiler_only_after_a_successful_mlx_build(
    tmp_path: Path, failing_repo: str
) -> None:
    """The toolchain record describes the installed build, so a failed build writes none."""
    state, _pip_calls = _run_local_mlx_stage(tmp_path, failing_repo=failing_repo)

    assert state["stamp"] == ([""] if failing_repo else ["fake-metal 1"])


@pytest.mark.subprocess
def test_update_local_stage_leaves_the_deployment_target_to_upstream_mlx(tmp_path: Path) -> None:
    """No pip call in the stage sees a MACOSX_DEPLOYMENT_TARGET the updater chose."""
    state, pip_calls = _run_local_mlx_stage(tmp_path)

    assert [call for call in pip_calls if " -e " in call]
    assert set(state["deployment_target"]) == {"unset"}


# ---------------------------------------------------------------------------
# Updater environment targeting, conda ownership, preflight ordering
# ---------------------------------------------------------------------------


def _fake_tool_bin(tmp_path: Path, log: Path, names: Iterable[str]) -> Path:
    """Fake executables that only record their invocation in ``log``."""
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir(exist_ok=True)
    for name in names:
        safe_io.write_text_no_follow(
            fake_bin / name, f'#!/bin/bash\necho "{name} $*" >> "{log}"\n', mode=0o755
        )
    return fake_bin


def _fake_python_prefix(tmp_path: Path, name: str) -> Path:
    """An env prefix whose bin/python is an executable stub."""
    prefix = tmp_path / "envs" / name
    (prefix / "bin").mkdir(parents=True)
    safe_io.write_text_no_follow(prefix / "bin" / "python", "#!/bin/bash\n", mode=0o755)
    return prefix


def _resolve_update_target(env: Mapping[str, str], path: str) -> tuple[int, dict[str, str], str]:
    """Run update.sh's target resolution with exactly ``env``; return status, target, output."""
    function = _update_script_function("resolve_update_target")
    driver = (
        f"{function}\n"
        "status=0; resolve_update_target || status=$?\n"
        'echo "STATUS=$status"; echo "TYPE=${UPDATE_ENV_TYPE:-}"\n'
        'echo "NAME=${UPDATE_ENV_NAME:-}"; echo "PYTHON=${UPDATE_PYTHON:-}"\n'
    )
    result = _run_bash_script(driver, check=True, env={"PATH": path, "CONDA_ENV": "mlx-vlm", **env})
    fields = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if line.split("=", 1)[0].isupper()
    )
    return int(fields.pop("STATUS")), fields, result.stdout


def test_update_target_is_the_active_conda_env_when_it_matches(tmp_path: Path) -> None:
    """The correct env active: its own interpreter is the target, whatever PATH holds."""
    prefix = _fake_python_prefix(tmp_path, "mlx-vlm")
    status, target, _ = _resolve_update_target(
        {"CONDA_DEFAULT_ENV": "mlx-vlm", "CONDA_PREFIX": str(prefix)}, "/usr/bin:/bin"
    )
    assert status == 0
    assert target == {"TYPE": "conda", "NAME": "mlx-vlm", "PYTHON": f"{prefix}/bin/python"}


def test_update_target_refuses_a_different_active_conda_env(tmp_path: Path) -> None:
    """Regression: CONDA_ENV=review-target with mlx-vlm active updated mlx-vlm."""
    prefix = _fake_python_prefix(tmp_path, "mlx-vlm")
    status, target, output = _resolve_update_target(
        {
            "CONDA_DEFAULT_ENV": "mlx-vlm",
            "CONDA_PREFIX": str(prefix),
            "CONDA_ENV": "review-target",
        },
        "/usr/bin:/bin",
    )
    assert status == 1
    assert target["PYTHON"] == ""
    assert "'mlx-vlm' is active, but the update target is 'review-target'" in output
    assert "Nothing was changed" in output


def test_update_target_with_no_env_active(tmp_path: Path) -> None:
    """No env active: refuse when conda could provide the target; else ask for system Python."""
    log = tmp_path / "calls.log"
    with_conda = _fake_tool_bin(tmp_path, log, ["conda"])
    status, target, output = _resolve_update_target({}, f"{with_conda}:/usr/bin:/bin")
    assert status == 1
    assert target["PYTHON"] == ""
    assert "conda activate mlx-vlm" in output

    system_bin = tmp_path / "system-bin"
    system_bin.mkdir()
    safe_io.write_text_no_follow(system_bin / "python3", "#!/bin/bash\n", mode=0o755)
    status, target, _ = _resolve_update_target({}, str(system_bin))
    assert status == 2, "a system Python is only used after the caller confirms"
    assert target == {"TYPE": "system", "NAME": "system", "PYTHON": f"{system_bin}/python3"}
    assert not log.exists(), "resolution must not run conda"


def test_update_target_is_an_active_venv(tmp_path: Path) -> None:
    """An active venv is the target, as in the Makefiles."""
    prefix = _fake_python_prefix(tmp_path, "dev-venv")
    status, target, _ = _resolve_update_target({"VIRTUAL_ENV": str(prefix)}, "/usr/bin:/bin")
    assert status == 0
    assert target == {"TYPE": "venv", "NAME": "dev-venv", "PYTHON": f"{prefix}/bin/python"}


def _copy_update_script_layout(tmp_path: Path) -> Path:
    """update.sh in a check_models/src/tools layout whose parent holds no MLX checkouts."""
    tools_dir = tmp_path / "work" / "check_models" / "src" / "tools"
    tools_dir.mkdir(parents=True)
    shutil.copy2(PKG_ROOT / "tools" / "update.sh", tools_dir / "update.sh")
    return tools_dir / "update.sh"


_WHOLE_UPDATE_CHANGING_CALLS = (
    "CALL brew update",
    "CALL brew upgrade",
    "CALL conda update",
    "CALL npm install",
    "CALL python -m pip install",
    "CALL python -m pip uninstall",
)


def _run_whole_update(
    tmp_path: Path,
    *,
    env: Mapping[str, str] | None = None,
    failing_imports: Iterable[str] = (),
    conda: bool = False,
) -> tuple[int, list[str]]:
    """Run the whole copied update.sh with every external tool faked.

    The fakes append ``CALL <tool> <arguments>`` to the same file the script's
    output goes to, so the returned transcript keeps the order of what the
    script printed and what it ran. The target interpreter is a venv's python
    (or, with ``conda``, the active ``mlx-vlm`` env's); it succeeds except for
    ``python -c "import <name>"`` with a name in ``failing_imports``. Bare
    ``pip``/``python3`` on PATH are fakes too, so a call that bypasses the
    target interpreter shows up as ``CALL bare-...``. No local checkouts exist,
    so MLX comes from PyPI.
    """
    transcript = tmp_path / "transcript.log"
    script = _copy_update_script_layout(tmp_path)
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    for name in ("brew", "conda", "npm"):
        safe_io.write_text_no_follow(
            fake_bin / name, f'#!/bin/bash\necho "CALL {name} $*" >> "{transcript}"\n', mode=0o755
        )
    for name in ("pip", "pip3", "python3"):
        safe_io.write_text_no_follow(
            fake_bin / name,
            f'#!/bin/bash\necho "CALL bare-{name} $*" >> "{transcript}"\n',
            mode=0o755,
        )
    prefix = tmp_path / "envs" / ("mlx-vlm" if conda else "venv")
    (prefix / "bin").mkdir(parents=True)
    failing = " ".join(failing_imports)
    safe_io.write_text_no_follow(
        prefix / "bin" / "python",
        "#!/bin/bash\n"
        f'echo "CALL python $*" >> "{transcript}"\n'
        'if [[ "$1" == "-c" && " $FAKE_FAILING_IMPORTS " == *" ${2#import } "* ]]; then\n'
        "    echo \"ModuleNotFoundError: No module named '${2#import }'\" >&2\n"
        "    exit 1\n"
        "fi\n",
        mode=0o755,
    )
    base_env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "FAKE_FAILING_IMPORTS": failing,
    }
    if conda:
        base_env |= {"CONDA_DEFAULT_ENV": "mlx-vlm", "CONDA_PREFIX": str(prefix)}
    else:
        base_env["VIRTUAL_ENV"] = str(prefix)
    with transcript.open("a", encoding="utf-8") as output:
        result = subprocess.run(  # noqa: S603 - fixed bash runs a copied repo script with fake tools
            ["/bin/bash", str(script)],
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
            env=base_env | dict(env or {}),
            timeout=_SCRIPT_TIMEOUT_S,
        )
    return result.returncode, safe_io.read_text_no_follow(transcript).splitlines()


def _first_line(lines: Sequence[str], prefix: str) -> int:
    """Index of the first transcript line starting with ``prefix``."""
    return next(index for index, line in enumerate(lines) if line.startswith(prefix))


@pytest.mark.subprocess
def test_update_script_plans_and_snapshots_before_the_first_change(tmp_path: Path) -> None:
    """The plan prints and the state snapshot is read before anything is changed."""
    status, lines = _run_whole_update(tmp_path)

    assert status == 0, "\n".join(lines)
    first_change = min(
        index
        for index, line in enumerate(lines)
        if line.startswith(_WHOLE_UPDATE_CHANGING_CALLS) or "update_helpers.py clean-pip" in line
    )
    assert _first_line(lines, "[update.sh] Planned changes, in order:") < first_change
    assert _first_line(lines, "CALL brew list --versions --formula") < first_change
    # Every Python and pip call went to the target interpreter.
    assert not [line for line in lines if line.startswith("CALL bare-")]


@pytest.mark.subprocess
def test_update_script_reconciles_the_project_after_the_mlx_update(tmp_path: Path) -> None:
    """PyPI MLX first, then the project reinstall, its checks, and the import check."""
    status, lines = _run_whole_update(tmp_path)

    assert status == 0, "\n".join(lines)
    order = [
        "CALL python -m pip install -U --upgrade-strategy eager mlx mlx-metal mlx-vlm",
        "CALL python -m pip install -U --upgrade-strategy eager -e ",
        "CALL python -m pip check",
        "CALL python -m tools.validate_env",
        "CALL python -c import mlx",
        "CALL python -c import mlx_vlm",
    ]
    positions = [_first_line(lines, prefix) for prefix in order]
    assert positions == sorted(positions)
    reinstall = lines[positions[1]]
    assert reinstall.endswith("/src/.[dev,extras,torch]")


@pytest.mark.subprocess
def test_update_script_pip_installs_leave_builds_isolated_and_setuptools_uncapped(
    tmp_path: Path,
) -> None:
    """Builds stay in pip's isolated environment, and setuptools keeps only mlx's floor."""
    status, lines = _run_whole_update(tmp_path)

    assert status == 0, "\n".join(lines)
    installs = [line for line in lines if line.startswith("CALL python -m pip install")]
    assert installs
    assert not [line for line in installs if "--no-build-isolation" in line]
    setuptools_specs = [
        word for line in installs for word in line.split() if word.startswith("setuptools")
    ]
    assert setuptools_specs == ["setuptools>=80"]


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("settings", "expect_system", "expect_npm"),
    [
        ({}, True, "update"),
        ({"UPDATE_SYSTEM_PACKAGES": "0"}, False, "update"),
        ({"UPDATE_NODE_TOOLING": "0"}, True, "install"),
    ],
    ids=["defaults", "no-system-packages", "lockfile-node-tooling"],
)
def test_update_script_system_and_node_tooling_switches(
    tmp_path: Path, settings: dict[str, str], *, expect_system: bool, expect_npm: str
) -> None:
    """By default conda, Homebrew and markdownlint-cli2 update; each switch opts out."""
    status, lines = _run_whole_update(tmp_path, env=settings, conda=True)

    assert status == 0, "\n".join(lines)
    system_calls = [
        line for line in lines if line.startswith(("CALL brew update", "CALL brew upgrade"))
    ] + [line for line in lines if line.startswith("CALL conda ") and " update" in line]
    if expect_system:
        assert any(line.startswith("CALL brew upgrade") for line in system_calls)
        assert any(line.startswith("CALL conda ") for line in system_calls)
    else:
        assert system_calls == []
        assert "[update.sh] Skipping Homebrew update/upgrade (UPDATE_SYSTEM_PACKAGES=0)" in lines
    npm_changes = [
        line for line in lines if line.startswith(("CALL npm install", "CALL npm update"))
    ]
    assert len(npm_changes) == 1
    expected_tail = "/src markdownlint-cli2" if expect_npm == "update" else "/src"
    assert npm_changes[0].startswith(f"CALL npm {expect_npm} ")
    assert npm_changes[0].endswith(expected_tail)
    assert "--save" not in npm_changes[0]


@pytest.mark.subprocess
@pytest.mark.parametrize("outside_range", [True, False], ids=["outside-range", "within-range"])
def test_update_node_tooling_rewrites_package_json_only_outside_the_range(
    tmp_path: Path, *, outside_range: bool
) -> None:
    """A release the caret range allows leaves package.json alone; only one outside it moves it."""
    project = tmp_path / "src"
    (project / "node_modules" / "markdownlint-cli2").mkdir(parents=True)
    old = '{\n  "devDependencies": {\n    "markdownlint-cli2": "^0.24.1"\n  }\n}\n'
    safe_io.write_text_no_follow(project / "package.json", old)
    # What `npm update` left installed: the newest 0.24.x.
    safe_io.write_text_no_follow(
        project / "node_modules" / "markdownlint-cli2" / "package.json",
        '{\n  "name": "markdownlint-cli2",\n  "version": "0.24.2"\n}\n',
    )
    latest = "0.25.0" if outside_range else "0.24.2"
    transcript = tmp_path / "npm.log"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    safe_io.write_text_no_follow(
        fake_bin / "npm",
        "#!/bin/bash\n"
        f'echo "$1" >> "{transcript}"\n'
        f'if [[ "$1" == view ]]; then echo {latest}; fi\n'
        'if [[ "$1" == install ]]; then '
        f"sed -i.bak 's/\\^0.24.1/^0.25.0/' \"{project / 'package.json'}\"; fi\n"
        "exit 0\n",
        mode=0o755,
    )
    driver = (
        f"set -euo pipefail\nPROJECT_ROOT={project}\n"
        f"{_update_script_function('update_node_tooling')}update_node_tooling\n"
    )

    result = _run_bash_script(driver, env={"PATH": f"{fake_bin}:/usr/bin:/bin"})

    assert result.returncode == 0, result.stderr
    calls = safe_io.read_text_no_follow(transcript).split()
    assert calls == (["update", "view", "install"] if outside_range else ["update", "view"])
    unchanged = safe_io.read_text_no_follow(project / "package.json") == old
    assert unchanged != outside_range
    reminder = "src/package.json changed (markdownlint-cli2 ^0.25.0). Commit it:"
    assert (reminder in result.stdout) == outside_range, result.stdout
    if outside_range:
        assert (
            '   git add src/package.json && git commit -m "chore(deps): markdownlint-cli2 ^0.25.0"'
            in result.stdout
        )


@pytest.mark.subprocess
def test_update_script_names_the_pip_distribution_for_an_unimportable_package(
    tmp_path: Path,
) -> None:
    """A failed ``import mlx_vlm`` stops the run and suggests ``pip install mlx-vlm``."""
    status, lines = _run_whole_update(tmp_path, failing_imports=["mlx_vlm"])

    assert status == 1
    assert "   Fix with: pip install mlx-vlm" in lines
    assert "     ModuleNotFoundError: No module named 'mlx_vlm'" in lines


@pytest.mark.subprocess
def test_update_script_snapshots_the_sweep_history_where_asked(tmp_path: Path) -> None:
    """A non-empty history is copied to HISTORY_BACKUP_DIR before anything changes."""
    history = tmp_path / "work" / "check_models" / "src" / "output" / "results.history.jsonl"
    history.parent.mkdir(parents=True)
    safe_io.write_text_no_follow(history, '{"run": 1}\n')
    backups = tmp_path / "history-backups"

    status, lines = _run_whole_update(tmp_path, env={"HISTORY_BACKUP_DIR": str(backups)})

    assert status == 0, "\n".join(lines)
    snapshots = list(backups.glob("results.history.*.jsonl"))
    assert [safe_io.read_text_no_follow(path) for path in snapshots] == ['{"run": 1}\n']
    snapshot_line = _first_line(lines, "[update.sh] Sweep history snapshot: ")
    first_change = min(
        index for index, line in enumerate(lines) if line.startswith(_WHOLE_UPDATE_CHANGING_CALLS)
    )
    assert snapshot_line < first_change


def test_update_script_mismatched_env_stops_before_any_change(tmp_path: Path) -> None:
    """The whole script, not just the resolver: no tool runs when the target is wrong."""
    log = tmp_path / "calls.log"
    fake_bin = _fake_tool_bin(tmp_path, log, ["conda", "brew", "npm", "pip", "python", "python3"])
    script = _copy_update_script_layout(tmp_path)
    result = subprocess.run(  # noqa: S603 - fixed bash runs a copied repo script with fake tools
        ["/bin/bash", str(script)],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        env={
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "CONDA_DEFAULT_ENV": "mlx-vlm",
            "CONDA_PREFIX": str(_fake_python_prefix(tmp_path, "mlx-vlm")),
            "CONDA_ENV": "review-target",
        },
    )
    assert result.returncode == 1
    assert "update target is 'review-target'" in result.stdout
    assert not log.exists(), safe_io.read_text_no_follow(log)


def test_update_script_broken_checkout_stops_in_preflight(tmp_path: Path) -> None:
    """Repository problems that need no pull stop the run before conda, brew, npm or pip."""
    log = tmp_path / "calls.log"
    fake_bin = _fake_tool_bin(tmp_path, log, ["conda", "brew", "npm", "pip"])
    script = _copy_update_script_layout(tmp_path)
    mlx_vlm = tmp_path / "work" / "mlx-vlm"
    subprocess.run(  # noqa: S603 - fixed git command on a test-created directory
        ["git", "init", "-q", str(mlx_vlm)],  # noqa: S607 - git from PATH, as update.sh uses it
        check=True,
    )
    refs = mlx_vlm / ".git" / "refs" / "heads"
    refs.mkdir(parents=True, exist_ok=True)
    safe_io.write_text_no_follow(refs / "main 2", "b" * 40 + "\n")
    venv = _fake_python_prefix(tmp_path, "venv")
    result = subprocess.run(  # noqa: S603 - fixed bash runs a copied repo script with fake tools
        ["/bin/bash", str(script)],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        env={"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": str(tmp_path), "VIRTUAL_ENV": str(venv)},
    )
    assert result.returncode == 1
    assert "mlx-vlm has malformed git refs" in result.stdout
    assert "Nothing was changed." in result.stdout
    assert "Planned changes" not in result.stdout
    assert not log.exists(), safe_io.read_text_no_follow(log)


def test_update_script_failure_reports_the_steps_already_completed() -> None:
    """A failing step names itself and every step that finished before it."""
    functions = "".join(
        _update_script_function(name) for name in ("run_step", "report_update_outcome")
    )
    driver = (
        "set -euo pipefail\n"
        "cleanup_local_mlx_constraint() { :; }\n"
        'COMPLETED_STEPS=()\nCURRENT_STEP=""\n'
        f"{functions}"
        "trap report_update_outcome EXIT\n"
        'run_step "conda base and environment updates" true\n'
        'run_step "Homebrew update and upgrade" false\n'
        'run_step "never reached" true\n'
    )
    result = _run_bash_script(driver)
    assert result.returncode == 1
    assert (
        "Completed before the stop:\n     - conda base and environment updates\n" in result.stdout
    )
    assert "Failed during (may be partly applied): Homebrew update and upgrade" in result.stdout
    assert "never reached" not in result.stdout


def _git_commit(repo: Path, message: str) -> str:
    """Make an empty commit in ``repo``; return its full revision."""
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(  # noqa: S603 - fixed git command on a test-created repository
        [*git, "commit", "-q", "--allow-empty", "-m", message], check=True
    )
    return subprocess.run(  # noqa: S603 - fixed git command on a test-created repository
        ["git", "-C", str(repo), "rev-parse", "HEAD"],  # noqa: S607 - git from PATH, as update.sh
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _run_update_change_report(tmp_path: Path, before: str, after: str) -> str:
    """Run update.sh's change report on two snapshot texts in a check_models layout."""
    script = _copy_update_script_layout(tmp_path)
    safe_io.write_text_no_follow(tmp_path / "before.tsv", before)
    safe_io.write_text_no_follow(tmp_path / "after.tsv", after)
    functions = "".join(
        _update_script_function(name) for name in ("diff_update_state", "report_update_changes")
    )
    driver = (
        f"set -euo pipefail\nSCRIPT_DIR={script.parent}\n{_update_script_checkout_constants()}{functions}"
        f"report_update_changes {tmp_path / 'before.tsv'} {tmp_path / 'after.tsv'}\n"
    )
    result = _run_bash_script(driver)
    assert result.returncode == 0, result.stderr + result.stdout
    return result.stdout


@pytest.mark.subprocess
def test_update_change_report_tabulates_versions_and_checkout_commits(tmp_path: Path) -> None:
    """The end-of-run table lists changed, new and removed entries and pulled commits."""
    mlx = tmp_path / "work" / "mlx"
    subprocess.run(  # noqa: S603 - fixed git command on a test-created directory
        ["git", "init", "-q", str(mlx)],  # noqa: S607 - git from PATH, as update.sh uses it
        check=True,
    )
    old = _git_commit(mlx, "base")
    for message in ("one", "two", "three"):
        new = _git_commit(mlx, message)
    before = (
        f"git\t\t\ngit\tmlx\t{old}\npip\tnumpy\t2.3.0\npip\tgone\t1.0\npip\t\t\n"
        "conda\tpython\t3.14.7\nconda\t\t\nconda base\tconda\t26.1.0\nconda base\t\t\n"
        "brew\tcmake\t4.1.0\nbrew\t\t\nnpm\tmarkdownlint-cli2\t0.18.0\nnpm\t\t\n"
    )
    # cask was unreadable before the run, npm after it: neither is compared.
    after = (
        f"git\t\t\ngit\tmlx\t{new}\npip\tnumpy\t2.3.1\npip\tadded\t5.2.0\npip\t\t\n"
        "conda\tpython\t3.14.8\nconda\t\t\nconda base\tconda\t26.1.0\nconda base\t\t\n"
        "brew\tcmake\t4.1.0\nbrew\t\t\ncask\tghostty\t1.2.0\ncask\t\t\n"
        "npm\tmarkdownlint-cli2\t0.18.0\n"
    )
    output = _run_update_change_report(tmp_path, before, after)
    rows = [line.split() for line in output.splitlines()[2:]]
    assert output.splitlines()[1] == "[update.sh] What changed in this run:"
    assert rows == [
        ["Source", "Package", "Before", "After"],
        ["git", "mlx", old[:9], new[:9], "(+3", "commits)"],
        ["pip", "added", "-", "5.2.0", "(new)"],
        ["pip", "gone", "1.0", "removed"],
        ["pip", "numpy", "2.3.0", "2.3.1"],
        ["conda", "python", "3.14.7", "3.14.8"],
        ["Not", "compared", "(could", "not", "be", "read", "before", "the", "run):", "cask"],
        ["Not", "compared", "(could", "not", "be", "read", "after", "the", "run):", "npm"],
    ]


@pytest.mark.subprocess
def test_update_change_report_lists_a_first_install_in_an_empty_source(tmp_path: Path) -> None:
    """A source read but empty before the run reports what the run installed into it.

    Regression: without read markers an empty source looked unreadable, so a
    first markdownlint-cli2 install was reported as "Nothing changed".
    """
    before = "pip\tnumpy\t2.3.0\npip\t\t\nnpm\t\t\n"
    after = "pip\tnumpy\t2.3.0\npip\t\t\nnpm\tmarkdownlint-cli2\t0.18.1\nnpm\t\t\n"
    output = _run_update_change_report(tmp_path, before, after)
    rows = [line.split() for line in output.splitlines()[2:]]
    assert rows == [
        ["Source", "Package", "Before", "After"],
        ["npm", "markdownlint-cli2", "-", "0.18.1", "(new)"],
    ]


@pytest.mark.subprocess
def test_update_change_report_says_when_nothing_changed(tmp_path: Path) -> None:
    """An unchanged environment gets one line, not an empty table."""
    snapshot = "pip\tnumpy\t2.3.0\npip\t\t\nbrew\tcmake\t4.1.0\nbrew\t\t\n"
    output = _run_update_change_report(tmp_path, snapshot, snapshot)
    assert output.strip() == (
        "[update.sh] Nothing changed: every package version and checkout revision"
        " is as before the run."
    )


@pytest.mark.subprocess
def test_update_state_snapshot_reads_each_source(tmp_path: Path) -> None:
    """Checkouts, Python distributions, conda, Homebrew and markdownlint all land in it."""
    script = _copy_update_script_layout(tmp_path)
    mlx_vlm = tmp_path / "work" / "mlx-vlm"
    subprocess.run(  # noqa: S603 - fixed git command on a test-created directory
        ["git", "init", "-q", str(mlx_vlm)],  # noqa: S607 - git from PATH, as update.sh uses it
        check=True,
    )
    head = _git_commit(mlx_vlm, "base")
    project_root = script.parent.parent
    package_json = project_root / "node_modules" / "markdownlint-cli2" / "package.json"
    package_json.parent.mkdir(parents=True)
    safe_io.write_text_no_follow(package_json, '{"version": "0.18.1"}\n')
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    safe_io.write_text_no_follow(
        fake_bin / "conda",
        "#!/bin/bash\n"
        'echo "# packages in environment"\n'
        'echo "python 3.14.7 h0 conda-forge"\n'
        'echo "pydantic 2.14.1 pypi_0 pypi"\n'
        'echo "check-models 0.17.46 dev_0 <develop>"\n',
        mode=0o755,
    )
    safe_io.write_text_no_follow(
        fake_bin / "brew",
        '#!/bin/bash\n[[ "$*" == *--cask* ]] && echo "ghostty 1.2.0" || echo "cmake 4.0.9 4.1.0"\n',
        mode=0o755,
    )
    driver = (
        f"set -euo pipefail\nSCRIPT_DIR={script.parent}\n{_update_script_checkout_constants()}PROJECT_ROOT={project_root}\n"
        f"UPDATE_PYTHON={sys.executable}\nUPDATE_ENV_TYPE=conda\nCONDA_ENV=mlx-vlm\n"
        f"{_update_script_function('snapshot_update_state')}snapshot_update_state\n"
    )
    result = _run_bash_script(
        driver,
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "CONDA_DEFAULT_ENV": "mlx-vlm",
        },
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert f"git\tmlx-vlm\t{head}" in lines
    assert "pip\tpytest\t" + pytest.__version__ in lines
    assert "npm\tmarkdownlint-cli2\t0.18.1" in lines
    assert "conda\tpython\t3.14.7" in lines
    assert "conda base\tpython\t3.14.7" in lines
    # conda list shows pip installs despite --no-pip; only the pip source keeps them.
    assert not [line for line in lines if line.startswith("conda") and "pydantic" in line]
    assert not [line for line in lines if line.startswith("conda") and "check-models" in line]
    assert "brew\tcmake\t4.1.0" in lines
    assert "cask\tghostty\t1.2.0" in lines
    markers = {line.split("\t", 1)[0] for line in lines if line.endswith("\t\t")}
    assert markers == {"git", "pip", "npm", "conda", "conda base", "brew", "cask"}


@pytest.mark.subprocess
def test_update_state_snapshot_leaves_an_unreadable_checkout_unmarked(tmp_path: Path) -> None:
    """A checkout whose HEAD cannot be read is not compared, so it never looks removed."""
    script = _copy_update_script_layout(tmp_path)
    (tmp_path / "work" / "mlx" / ".git").mkdir(parents=True)
    driver = (
        f"set -euo pipefail\nSCRIPT_DIR={script.parent}\n{_update_script_checkout_constants()}PROJECT_ROOT={script.parent.parent}\n"
        f"UPDATE_PYTHON={sys.executable}\nUPDATE_SYSTEM_PACKAGES=0\n"
        f"{_update_script_function('snapshot_update_state')}snapshot_update_state\n"
    )
    result = _run_bash_script(
        driver,
        env={key: value for key, value in os.environ.items() if key != "CONDA_DEFAULT_ENV"},
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert not [line for line in lines if line.startswith("git\t")]
    assert "pip\t\t" in lines


@pytest.mark.subprocess
def test_update_outcome_reports_changes_on_success_and_after_a_stop(tmp_path: Path) -> None:
    """The change table follows a clean run and a failed one; the before file is removed."""
    functions = "".join(
        _update_script_function(name)
        for name in (
            "run_step",
            "report_update_outcome",
            "diff_update_state",
            "report_update_changes",
        )
    )
    before = tmp_path / "before.tsv"
    for final, expected_status in (("true", 0), ("false", 1)):
        safe_io.write_text_no_follow(before, "pip\tnumpy\t2.3.0\npip\t\t\n")
        driver = (
            "set -euo pipefail\n"
            f"SCRIPT_DIR={tmp_path}\n{_update_script_checkout_constants()}"
            "cleanup_local_mlx_constraint() { :; }\n"
            "snapshot_update_state() { printf 'pip\\tnumpy\\t2.3.1\\npip\\t\\t\\n'; }\n"
            f'COMPLETED_STEPS=()\nCURRENT_STEP=""\nUPDATE_STATE_BEFORE={before}\n'
            f"{functions}"
            "trap report_update_outcome EXIT\n"
            'run_step "packaging tools" true\n'
            f'run_step "project reinstall" {final}\n'
        )
        result = _run_bash_script(driver)
        assert result.returncode == expected_status, result.stderr
        assert "[update.sh] What changed in this run:" in result.stdout
        assert re.search(r"pip\s+numpy\s+2\.3\.0\s+2\.3\.1", result.stdout)
        assert ("Failed during" in result.stdout) == (expected_status != 0)
        assert not before.exists()


def test_make_update_passes_the_resolved_target_to_the_updater() -> None:
    """``make update`` hands update.sh the same CONDA_ENV the other targets announce."""
    result = subprocess.run(  # noqa: S603 - fixed make dry run of a repo target
        ["make", "-n", "-C", str(PKG_ROOT), "update", "CONDA_ENV=review-target"],  # noqa: S607 - make from PATH
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "CONDA_DEFAULT_ENV": "mlx-vlm"},
    )
    assert "CONDA_ENV='review-target' bash tools/update.sh" in result.stdout


_CONDA_RECORDS = [
    {"name": "openssl", "channel": "conda-forge", "platform": "osx-arm64"},
    {"name": "mlx", "channel": "pypi", "platform": "pypi", "build_string": "pypi_0"},
    {"name": "numpy", "channel": "conda-forge", "platform": "osx-arm64"},
    {"name": "numpy", "channel": "pypi", "platform": "pypi", "build_string": "pypi_0"},
    {"name": "typing_extensions", "channel": "conda-forge", "platform": "noarch"},
]


def _conda_update_decision(
    tmp_path: Path, changes: list[str], records: object, *, force: str = "0"
) -> tuple[dict[str, str], str]:
    """Run the extracted ownership lookup and decision; return owners and the decision."""
    records_file = tmp_path / "records.json"
    safe_io.write_text_no_follow(
        records_file, records if isinstance(records, str) else json.dumps(records)
    )
    functions = "".join(
        _update_script_function(name)
        for name in ("conda_change_ownership", "conda_update_all_decision")
    )
    driver = (
        f'SCRIPT_DIR="{PKG_ROOT / "tools"}"\n'
        f'python() {{ "{sys.executable}" "$@"; }}\n'
        f"{functions}"
        'ownership="$(conda_change_ownership "${@:2}" < "$1")"\n'
        'echo "$ownership"\n'
        f'echo "DECISION $(conda_update_all_decision {force} "$ownership")"\n'
    )
    result = _run_bash_script(driver, "_", str(records_file), *changes, check=True)
    lines = dict(line.split(" ", 1) for line in result.stdout.splitlines())
    return lines, lines.pop("DECISION")


def test_conda_update_proceeds_when_every_change_is_conda_owned(tmp_path: Path) -> None:
    """Regression: pip lists conda's own distributions, so every update looked like a conflict."""
    owners, decision = _conda_update_decision(
        tmp_path, ["openssl", "typing-extensions"], _CONDA_RECORDS
    )
    assert owners == {"openssl": "conda", "typing-extensions": "conda"}
    assert decision == "update"


def test_conda_update_skips_a_pip_owned_change(tmp_path: Path) -> None:
    """A distribution only pip installed is protected; CONDA_UPDATE_ALL=1 overrides."""
    owners, decision = _conda_update_decision(tmp_path, ["openssl", "mlx"], _CONDA_RECORDS)
    assert owners == {"openssl": "conda", "mlx": "pip"}
    assert decision == "skip"
    _, forced = _conda_update_decision(tmp_path, ["mlx"], _CONDA_RECORDS, force="1")
    assert forced == "update"


@pytest.mark.parametrize(
    ("changes", "records", "owner"),
    [
        pytest.param(["numpy"], _CONDA_RECORDS, "ambiguous", id="pip-over-conda"),
        pytest.param(["openssl"], "conda list failed\n", "ambiguous", id="unreadable-records"),
        pytest.param(["openssl"], [], "ambiguous", id="empty-records"),
    ],
)
def test_conda_update_skips_when_ownership_is_ambiguous(
    tmp_path: Path, changes: list[str], records: object, owner: str
) -> None:
    """Uncertain ownership keeps the conservative outcome."""
    owners, decision = _conda_update_decision(tmp_path, changes, records)
    assert owners == dict.fromkeys(changes, owner)
    assert decision == "skip"


def test_conda_update_treats_an_uninstalled_package_as_a_new_install(tmp_path: Path) -> None:
    """A package with no record replaces nothing, so it does not block the update."""
    owners, decision = _conda_update_decision(tmp_path, ["libnew", "openssl"], _CONDA_RECORDS)
    assert owners == {"libnew": "absent", "openssl": "conda"}
    assert decision == "update"


def _conda_plan_record(name: str, version: str) -> dict[str, str]:
    return {"name": name, "version": version, "channel": "conda-forge", "platform": "osx-arm64"}


# A real `conda update --all --dry-run --json` shape: an ordinary update
# (openssl, unlinked and relinked) plus a new install of numpy, which conda's
# text listing shows without an "old --> new" arrow.
_CONDA_PLAN_WITH_PIP_COLLISION = {
    "success": True,
    "dry_run": True,
    "prefix": "/envs/review-target",
    "actions": {
        "PREFIX": "/envs/review-target",
        "FETCH": [],
        "UNLINK": [_conda_plan_record("openssl", "3.5.5")],
        "LINK": [_conda_plan_record("openssl", "3.5.6"), _conda_plan_record("numpy", "2.3.4")],
    },
}


def _run_update_conda_packages(
    tmp_path: Path, plan: object, records: object, *, force: str = "0"
) -> tuple[str, str]:
    """Run update.sh's real conda step against a fake conda; return output and conda calls."""
    plan_file = tmp_path / "plan.json"
    records_file = tmp_path / "env-records.json"
    log = tmp_path / "conda-calls.log"
    for path, payload in ((plan_file, plan), (records_file, records)):
        safe_io.write_text_no_follow(
            path, payload if isinstance(payload, str) else json.dumps(payload)
        )
    functions = "".join(
        _update_script_function(name)
        for name in (
            "conda_plan_packages",
            "conda_change_ownership",
            "conda_update_all_decision",
            "update_conda_packages",
        )
    )
    driver = (
        f'SCRIPT_DIR="{PKG_ROOT / "tools"}"\n'
        f'python() {{ "{sys.executable}" "$@"; }}\n'
        "conda() {\n"
        f'    echo "conda $*" >> "{log}"\n'
        '    case "$*" in\n'
        f'        *--dry-run*) cat "{plan_file}" ;;\n'
        f'        "list -n review-target --json") cat "{records_file}" ;;\n'
        "    esac\n"
        "}\n"
        f"{functions}"
        "UPDATE_ENV_TYPE=conda UPDATE_ENV_NAME=review-target update_conda_packages\n"
    )
    result = _run_bash_script(
        driver,
        check=True,
        env={
            "PATH": "/usr/bin:/bin",
            "TMPDIR": str(tmp_path),
            "CONDA_DEFAULT_ENV": "review-target",
            "CONDA_ENV": "review-target",
            "CONDA_UPDATE_ALL": force,
        },
    )
    return result.stdout, safe_io.read_text_no_follow(log)


def test_conda_update_checks_new_installs_in_the_plan_not_just_updates(tmp_path: Path) -> None:
    """Regression: an ordinary update plus a conda install over pip's numpy was approved.

    The text parser saw only "old --> new" rows (openssl), so the plan read as
    all conda-owned and `conda update --all -y` replaced pip's numpy too.
    """
    records = [
        {"name": "openssl", "channel": "conda-forge", "platform": "osx-arm64"},
        {"name": "numpy", "channel": "pypi", "platform": "pypi", "build_string": "pypi_0"},
    ]
    output, calls = _run_update_conda_packages(tmp_path, _CONDA_PLAN_WITH_PIP_COLLISION, records)
    assert "numpy (installed by pip)" in output
    assert "Skipping conda update --all" in output
    assert "conda update -n review-target --all -y" not in calls

    _, forced_calls = _run_update_conda_packages(
        tmp_path, _CONDA_PLAN_WITH_PIP_COLLISION, records, force="1"
    )
    assert "conda update -n review-target --all -y" in forced_calls

    # The same plan with numpy not installed at all is a plain new install.
    output, calls = _run_update_conda_packages(
        tmp_path, _CONDA_PLAN_WITH_PIP_COLLISION, records[:1]
    )
    assert "conda-owned or newly installed" in output
    assert "conda update -n review-target --all -y" in calls


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        pytest.param(
            {"success": True, "message": "All requested packages already installed."},
            "already up to date",
            id="up-to-date",
        ),
        pytest.param(
            {"exception_name": "PackagesNotFoundError", "error": "...", "message": "..."},
            "plan could not be read",
            id="conda-error",
        ),
        pytest.param("not json\n", "plan could not be read", id="unreadable"),
        pytest.param(
            {"success": True, "actions": {"LINK": [{"version": "1"}]}},
            "plan could not be read",
            id="nameless-record",
        ),
    ],
)
def test_conda_update_never_applies_an_unusable_or_empty_plan(
    tmp_path: Path, plan: object, expected: str
) -> None:
    """Only a readable plan with changes reaches the ownership check, let alone the update."""
    output, calls = _run_update_conda_packages(tmp_path, plan, _CONDA_RECORDS)
    assert expected in output
    assert "--all -y" not in calls


def test_conda_update_skips_without_an_ownership_answer() -> None:
    """No ownership lines (a failed lookup) is not evidence that conda owns anything."""
    function = _update_script_function("conda_update_all_decision")
    result = _run_bash_script(f'{function}\nconda_update_all_decision 0 ""', check=True)
    assert result.stdout.strip() == "skip"


# ---------------------------------------------------------------------------
# Commit hygiene: direct runs must not widen what the user staged
# ---------------------------------------------------------------------------


def _hygiene_git(repo: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603 - fixed git command on a test-created repo
        ["git", "-C", str(repo), *args],  # noqa: S607 - git from PATH
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _hygiene_repo(tmp_path: Path) -> Path:
    """A disposable repo carrying the hygiene script, with one committed baseline."""
    repo = tmp_path / "repo"
    tools_dir = repo / "src" / "tools"
    tools_dir.mkdir(parents=True)
    (repo / "src" / "check_models_data").mkdir()
    for name in (
        "tools/run_commit_hygiene.sh",
        "tools/common_quality.sh",
        "tools/check_file_syntax.py",
        "check_models_data/__init__.py",
        "check_models_data/safe_io.py",
    ):
        shutil.copy2(PKG_ROOT / name, repo / "src" / name)
    _hygiene_git(tmp_path, "init", "-q", str(repo))
    _hygiene_git(repo, "config", "user.email", "test@example.com")
    _hygiene_git(repo, "config", "user.name", "Test")
    safe_io.write_text_no_follow(repo / "src" / "app.py", "value = 0\n")
    safe_io.write_text_no_follow(repo / "src" / "notes.md", "# Notes\n\nOld.\n")
    safe_io.write_text_no_follow(repo / "src" / "README.md", "# Readme\n")
    safe_io.write_text_no_follow(repo / "src" / "pyproject.toml", '[project]\nname = "x"\n')
    _hygiene_git(repo, "add", "-A")
    _hygiene_git(repo, "commit", "-q", "-m", "baseline")
    return repo


def _run_hygiene(repo: Path) -> subprocess.CompletedProcess[str]:
    # The fallback resolves $CONDA_PREFIX/bin/python, i.e. this test's interpreter.
    return subprocess.run(  # noqa: S603 - fixed bash runs the copied repo script
        ["/bin/bash", str(repo / "src" / "tools" / "run_commit_hygiene.sh")],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
        env={
            **os.environ,
            "CONDA_ENV": "no-such-env",
            "CONDA_PREFIX": str(Path(sys.executable).parent.parent),
            "QUALITY_ALLOW_PYTHON_FALLBACK": "1",
        },
    )


@pytest.mark.parametrize(
    ("name", "content", "executable", "problem"),
    [
        ("ok.yml", "a: 1\n---\nb: [1, 2]\n", False, None),
        ("bad.yaml", "a: 1\n---\nb: [1, 2\n", False, "invalid YAML"),
        ("ok.toml", '[project]\nname = "x"\n', False, None),
        ("bad.toml", "[project\n", False, "invalid TOML"),
        ("latin1.yml", b"name: caf\xe9\n", False, "is not UTF-8 text"),
        ("tool.sh", "#!/bin/bash\necho hi\n", True, None),
        ("tool-not-executable.sh", "#!/bin/bash\necho hi\n", False, "has a shebang"),
        ("image.bin", b"\x89PNG\r\n\x00\xff", False, None),
    ],
)
def test_file_syntax_check_reports_each_kind_of_problem(
    tmp_path: Path, name: str, content: str | bytes, problem: str | None, *, executable: bool
) -> None:
    """YAML and TOML must parse and a shebang needs the executable bit; other files pass."""
    path = tmp_path / name
    data = content if isinstance(content, bytes) else content.encode()
    safe_io.write_bytes_no_follow(path, data, mode=0o755 if executable else 0o644)

    problems = check_file_syntax.file_problems(path, check_shebang=True)

    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1
        assert problem in problems[0]


def test_file_syntax_check_names_unreadable_files_and_skips_shebangs_unless_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing file is a reported problem; the shebang rule is opt-in."""
    script = tmp_path / "tool.sh"
    safe_io.write_text_no_follow(script, "#!/bin/bash\n", mode=0o644)
    missing = tmp_path / "gone.yml"

    assert check_file_syntax.main(["--", str(script)]) == 0
    assert check_file_syntax.main(["--shebang", "--", str(script), str(missing)]) == 1
    output = capsys.readouterr().out
    assert f"{script}: has a shebang but is not executable" in output
    assert f"{missing}: could not read file" in output


@pytest.mark.subprocess
def test_quality_gate_file_syntax_step_runs_from_another_directory(tmp_path: Path) -> None:
    """The gate's helper finds the checked tool by its own location, through a symlinked path."""
    real = tmp_path / "real"
    safe_io.write_text_no_follow(real / "workflow.yml", "on: push\njobs: {}\n")
    safe_io.write_text_no_follow(real / "broken.yml", "jobs: [\n")
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    script = (
        f'source "{PKG_ROOT / "tools" / "common_quality.sh"}"\n'
        f'QUALITY_PYTHON="{sys.executable}"\n'
        'quality_check_file_syntax -- "$@"\n'
    )

    good = _run_bash_script(script, "_", str(linked / "workflow.yml"), cwd=tmp_path)
    bad = _run_bash_script(
        script, "_", str(linked / "workflow.yml"), str(linked / "broken.yml"), cwd=tmp_path
    )

    assert good.returncode == 0, good.stdout + good.stderr
    assert bad.returncode == 1
    assert f"{linked / 'broken.yml'}: invalid YAML" in bad.stdout
    assert "workflow.yml:" not in bad.stdout


def test_hygiene_run_rejects_broken_config_and_non_executable_scripts(tmp_path: Path) -> None:
    """The commit hook's staged-file check stops a commit that carries either problem."""
    repo = _hygiene_repo(tmp_path)
    safe_io.write_text_no_follow(repo / "src" / "settings.toml", "[project\n")
    safe_io.write_text_no_follow(repo / "src" / "run.sh", "#!/bin/bash\n", mode=0o644)
    safe_io.write_text_no_follow(repo / "src" / "ci.yml", "jobs: [\n")
    _hygiene_git(repo, "add", "-A")

    result = _run_hygiene(repo)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "src/settings.toml: invalid TOML" in result.stdout
    assert "src/ci.yml: invalid YAML" in result.stdout
    assert "src/run.sh: has a shebang but is not executable" in result.stdout


def test_runtime_smoke_requires_only_the_declared_mlx_packages() -> None:
    """The smoke set is the MLX packages the project declares, whatever their specifiers."""
    pyproject = 'project.dependencies = ["mlx>=0.32.3", "Pillow[xmp]>=12", "mlx-vlm ==0.7.12"]\n'
    assert runtime_smoke.required_runtime_packages(pyproject) == ("mlx", "mlx-vlm")
    assert runtime_smoke.required_runtime_packages('project.dependencies = ["mlx-lm"]\n') == ()
    assert runtime_smoke.required_runtime_packages("") == ()


def test_runtime_smoke_passes_here_and_fails_on_each_kind_of_missing_dependency(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Installed and importable passes; not installed, or recorded missing on import, fails."""
    assert runtime_smoke.main() == 0
    assert "Runtime dependencies ready: mlx==" in capsys.readouterr().out

    monkeypatch.setitem(check_models.MISSING_DEPENDENCIES, "mlx-vlm", "import failed: boom")
    assert runtime_smoke.main() == 1
    assert "[mlx-vlm] import failed: boom" in capsys.readouterr().out
    monkeypatch.undo()

    real_version = importlib.metadata.version

    def version_without_mlx(name: str) -> str:
        if name == "mlx":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(runtime_smoke.importlib.metadata, "version", version_without_mlx)
    assert runtime_smoke.main() == 1
    assert "Required runtime dependencies unavailable: mlx." in capsys.readouterr().out


@pytest.mark.parametrize(
    "tool",
    [
        "check_file_syntax.py",
        "check_outdated.py",
        "check_suppressions.py",
        "runtime_smoke.py",
        "update_readme_deps.py",
    ],
)
def test_path_run_tool_uses_its_checkout_over_an_older_installed_copy(
    tmp_path: Path, tool: str
) -> None:
    """An installed project that predates ``safe_io`` must not break a tool run by path."""
    stale_package = tmp_path / "site" / "check_models_data"
    stale_package.mkdir(parents=True)
    safe_io.write_text_no_follow(stale_package / "__init__.py", '"""Older release."""\n')
    probe = (
        "import runpy, sys\n"
        "runpy.run_path(sys.argv[1], run_name='loaded_by_path')\n"
        "import check_models_data.safe_io\n"
        "print(check_models_data.safe_io.__file__)\n"
    )

    result = subprocess.run(  # noqa: S603 - this interpreter loads a checked-in tool
        # -S: no site-packages, so an editable install cannot supply the module.
        [sys.executable, "-S", "-c", probe, str(PKG_ROOT / "tools" / tool)],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": str(stale_package.parent)},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(PKG_ROOT / "check_models_data" / "safe_io.py")


def test_direct_hygiene_run_still_fixes_fully_staged_files(tmp_path: Path) -> None:
    """With nothing unstaged, the fixer's change is staged as before."""
    repo = _hygiene_repo(tmp_path)
    safe_io.write_text_no_follow(repo / "src" / "app.py", "value=1\n")
    _hygiene_git(repo, "add", "src/app.py")

    result = _run_hygiene(repo)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _hygiene_git(repo, "show", ":src/app.py") == "value = 1\n"
    assert _hygiene_git(repo, "diff", "--name-only") == ""


@pytest.mark.parametrize(
    ("path", "staged", "unstaged"),
    [
        pytest.param("src/app.py", "value = 1\n", "value = 2\n", id="python"),
        pytest.param(
            "src/notes.md", "# Notes\n\nStaged.\n", "# Notes\n\nUnstaged.\n", id="markdown"
        ),
    ],
)
def test_direct_hygiene_run_preserves_partial_staging(
    tmp_path: Path, path: str, staged: str, unstaged: str
) -> None:
    """Regression: a staged ``value = 1`` became ``value = 2`` from an unstaged edit."""
    repo = _hygiene_repo(tmp_path)
    safe_io.write_text_no_follow(repo / path, staged)
    _hygiene_git(repo, "add", path)
    safe_io.write_text_no_follow(repo / path, unstaged)

    result = _run_hygiene(repo)

    assert result.returncode == 1
    assert f"   - {path}" in result.stdout
    assert _hygiene_git(repo, "show", f":{path}") == staged
    assert safe_io.read_text_no_follow(repo / path) == unstaged


def test_direct_hygiene_run_does_not_stage_unstaged_readme_edits(tmp_path: Path) -> None:
    """README sync regenerates and stages src/README.md, so its own edits must be staged first."""
    repo = _hygiene_repo(tmp_path)
    safe_io.write_text_no_follow(
        repo / "src" / "pyproject.toml", '[project]\nname = "x"\nversion = "1"\n'
    )
    _hygiene_git(repo, "add", "src/pyproject.toml")
    safe_io.write_text_no_follow(repo / "src" / "README.md", "# Readme\n\nUnstaged draft.\n")

    result = _run_hygiene(repo)

    assert result.returncode == 1
    assert "src/README.md (regenerated from the staged src/pyproject.toml)" in result.stdout
    assert _hygiene_git(repo, "diff", "--cached", "--name-only") == "src/pyproject.toml\n"
    assert (
        safe_io.read_text_no_follow(repo / "src" / "README.md") == "# Readme\n\nUnstaged draft.\n"
    )


# ---------------------------------------------------------------------------
# bootstrap-dev: one hook install, and success means the environment validated
# ---------------------------------------------------------------------------


def _run_bootstrap(
    tmp_path: Path, *, validation_status: int
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    log = tmp_path / "python-calls.log"
    fake_python = tmp_path / "fake-python"
    safe_io.write_text_no_follow(
        fake_python,
        "#!/bin/bash\n"
        f'echo "$*" >> "{log}"\n'
        f'if [ "$*" = "-m tools.validate_env" ]; then exit {validation_status}; fi\n',
        mode=0o755,
    )
    result = subprocess.run(  # noqa: S603 - fixed make target with a fake interpreter
        ["make", "-s", "-C", str(PKG_ROOT), "bootstrap-dev", f"PYTHON={fake_python}"],  # noqa: S607 - make from PATH
        capture_output=True,
        text=True,
        check=False,
        # A venv selects RUN_PY=$(PYTHON); no npm on PATH makes markdownlint the optional omission.
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "VIRTUAL_ENV": str(tmp_path / "venv")},
    )
    return result, safe_io.read_text_no_follow(log).splitlines()


def test_bootstrap_fails_when_environment_validation_fails(tmp_path: Path) -> None:
    """Required validation failing must fail the target, never print "Bootstrap complete"."""
    result, calls = _run_bootstrap(tmp_path, validation_status=1)
    assert result.returncode != 0
    assert "Bootstrap failed" in result.stdout
    assert "Bootstrap complete" not in result.stdout
    assert calls.count("-m pre_commit install") == 1


def test_bootstrap_reports_optional_omissions_on_success(tmp_path: Path) -> None:
    """Optional steps that were skipped are summarised after a successful bootstrap."""
    result, calls = _run_bootstrap(tmp_path, validation_status=0)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Bootstrap complete, with an optional step skipped:" in result.stdout
    assert "npm not found" in result.stdout
    assert calls.count("-m pre_commit install") == 1


def test_hub_precheck_reports_gated_files_as_unread_not_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a gated repo's 401 on config/template read as "no model_type/no template"."""
    listed = {"tokenizer_config.json": 100, "model.safetensors": 1_000}
    gated = _fetch_with_siblings(
        monkeypatch, listed, unserved=("config.json", "tokenizer_config.json")
    )
    assert gated.unreadable_files == ("config.json", "tokenizer_config.json")
    assert (gated.model_type, gated.template) == (None, "unreadable")
    status, reasons = gated.verdict()
    assert status == "WARN"
    assert any("could not read config.json, tokenizer_config.json" in r for r in reasons)
    assert "architecture not checked: config.json could not be read" in reasons
    assert "chat template not checked: a template file could not be read" in reasons
    assert not any("no model_type" in r or "no chat template found" in r for r in reasons)
    assert "template=unreadable" in hub_precheck.render([gated])
