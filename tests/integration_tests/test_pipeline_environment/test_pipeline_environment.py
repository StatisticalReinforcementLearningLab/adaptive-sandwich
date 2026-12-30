"""
run_local_pipeline must launch run_local_synthetic.sh with `python` and `lifejacket` resolving
to the environment running pytest, whatever comes first on the caller's PATH. Until 2026-12-29
the script inherited PATH as-is, so running these tests through an unactivated interpreter
(`.venv/bin/python -m pytest`, an IDE test runner) ran whichever lifejacket was installed first
on PATH -- an editable install of a different checkout, on the machine where this was found --
and the suite passed without ever executing the CLI code under test.

CI cannot see that on its own: `uv run` puts the venv first on PATH before pytest starts. So
these tests build the misleading PATH themselves. Neither runs the pipeline.
"""

import os
import subprocess
import sys

import pytest
from tests.integration_tests.fixtures import (  # pylint: disable=unused-import
    run_local_pipeline,
)


def test_pipeline_script_resolves_python_and_lifejacket_from_the_pytest_environment(
    run_local_pipeline,  # pylint: disable=redefined-outer-name
    tmp_path,
    monkeypatch,
):
    for command in ("python", "lifejacket"):
        decoy = tmp_path / command
        decoy.write_text("#!/bin/sh\nexit 1\n")
        decoy.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")

    # Capture what the fixture hands to subprocess.run instead of running the script.
    launched = {}

    def record_instead_of_running(command, **kwargs):
        launched.update(kwargs)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", record_instead_of_running)
        run_local_pipeline()

    # Resolved by bash itself, as the script resolves them. A fixture that passes no env at
    # all yields env=None here, which inherits the decoy-led PATH and fails the same way.
    resolved = subprocess.run(
        ["/bin/bash", "-c", "command -v python lifejacket"],
        env=launched.get("env"),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()

    bin_dir = os.path.dirname(sys.executable)
    assert resolved == [
        os.path.join(bin_dir, "python"),
        os.path.join(bin_dir, "lifejacket"),
    ]


def test_pipeline_refuses_to_fall_back_to_a_lifejacket_elsewhere_on_path(
    run_local_pipeline,  # pylint: disable=redefined-outer-name
    tmp_path,
    monkeypatch,
):
    # An interpreter whose environment has no `lifejacket` command. Prepending its bin
    # directory to PATH changes nothing for that lookup, so it has to be an error rather
    # than a quiet fall-through to whatever lifejacket the rest of PATH offers.
    bare_bin_dir = tmp_path / "bin"
    bare_bin_dir.mkdir()
    (bare_bin_dir / "python").symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(bare_bin_dir / "python"))

    with pytest.raises(RuntimeError, match="would run `lifejacket` from"):
        run_local_pipeline()
