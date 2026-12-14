"""Offline sampling, CLI stage counts, and failure status."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import sys
import time
from contextlib import suppress
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from calcifier import __version__, subprocesses
from scripts import acceptance


def make_skill(directory: Path) -> Path:
    directory.mkdir(parents=True)
    skill = directory / "SKILL.md"
    skill.write_text("# Task\nReview the supplied target.\n", encoding="utf-8")
    return skill


def test_sampling_is_reproducible_and_deduplicates_overlapping_pools(tmp_path):
    skills = [make_skill(tmp_path / f"skill-{number}") for number in range(8)]
    make_skill(tmp_path / ".calcifier" / "ignored")
    first = acceptance.sample_skills([tmp_path, skills[0]], 5, 123)
    assert first == acceptance.sample_skills([skills[0], tmp_path], 5, 123)
    assert first != acceptance.sample_skills([tmp_path], 5, 124)
    assert len(set(first)) == 5
    assert set(first) <= set(skills)
    with pytest.raises(ValueError, match="pool size 8"):
        acceptance.sample_skills([tmp_path], 9, 123)


def test_lint_failure_does_not_erase_successful_production_or_execution(
    tmp_path, monkeypatch, capsys
):
    skill = make_skill(tmp_path / "source")

    def run(argv, directory, name, timeout):
        if name == "calcify":
            (directory / "recipe.py").write_text("# generated\n", encoding="utf-8")
        return name != "lint"

    monkeypatch.setattr(acceptance, "run_command", run)
    status = acceptance.main(
        ["--pool", str(skill), "-n", "1", "--seed", "123", "--output", str(tmp_path / "output")]
    )
    assert status == 1
    assert "sampled=1 produced=1 lint=0 exec=1" in capsys.readouterr().out


def test_command_preserves_nonzero_exit_and_logs(tmp_path):
    assert not acceptance.run_command(
        [sys.executable, "-c", "import sys; print('diagnostic'); sys.exit(7)"],
        tmp_path,
        "failed",
        10,
    )
    assert (tmp_path / "failed.stdout").read_text(encoding="utf-8").strip() == "diagnostic"


def test_command_timeout_is_a_failure(tmp_path):
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    assert not acceptance.run_command(argv, tmp_path, "timeout", 1)
    assert "timed out" in (tmp_path / "timeout.stderr").read_text(encoding="utf-8")


def test_logged_process_preserves_both_streams_beyond_diagnostic_limits(tmp_path):
    (tmp_path / "workspace").mkdir()
    argv = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(b'abc'*5000); "
        "sys.stderr.buffer.write(b'def'*5000); sys.exit(9)",
    ]
    assert acceptance.fixture_command(argv, tmp_path, "check", 10, dict(os.environ)) == 9
    assert (tmp_path / "check.stdout").read_bytes() == b"abc" * 5000
    assert (tmp_path / "check.stderr").read_bytes() == b"def" * 5000


def _command_recipe(child: str, *, parallel: bool) -> str:
    command = [sys.executable, "-c", child]
    body = 'parallel(inspect, ["example"])' if parallel else '[inspect("example")]'
    return f"""\
from calcifier import {"parallel, " if parallel else ""}recipe, run_command, step

@step
def inspect(item: str) -> str:
    return run_command({command!r} + [item], mutating=False, timeout_seconds=30).stdout

@recipe(capabilities=("Bash",))
def workflow() -> list[str]:
    return {body}

if __name__ == "__main__":
    raise SystemExit(workflow.cli())
"""


def _timeout_at_stage(tmp_path, monkeypatch, argv, stage, marker):
    # Start the outer timeout only once the child has reached the intended stage.
    start = subprocesses._start_process

    def wait_for_child(*args, **kwargs):
        process = start(*args, **kwargs)
        deadline = time.monotonic() + 10
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        return process

    monkeypatch.setattr(subprocesses, "_start_process", wait_for_child)
    ready = tmp_path / "ready"
    try:
        assert not acceptance.run_command(argv, tmp_path, stage, 0.2)
        logs = (tmp_path / f"{stage}.stderr").read_bytes()
        assert b"timed out" in logs and marker.exists() and ready.exists(), logs
        assert (tmp_path / "signalled").exists(), logs
        if stage != "setup":
            with pytest.raises(ProcessLookupError):
                os.kill(int(ready.read_bytes()), 0)
    except BaseException:
        if ready.exists() and ready.stat().st_size:
            with suppress(ProcessLookupError):
                os.kill(int(ready.read_bytes()), signal.SIGKILL)
        raise


def _sleeping_child(ready, signalled, *, ignore_term):
    return f"""\
import os
import signal
import time
from pathlib import Path

def finish(*args):
    Path({str(signalled)!r}).touch()
    if not {ignore_term}:
        raise SystemExit()

signal.signal(signal.SIGTERM, finish)
Path({str(ready)!r}).write_bytes(str(os.getpid()).encode())
time.sleep(20)
"""


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGTERM and process groups")
@pytest.mark.parametrize(
    "stage", ["setup", "calcify", "parallel-dry-run", "serial-dry-run", "overlapping-dry-run"]
)
def test_timeout_stops_descendants_including_separate_provider_group(tmp_path, monkeypatch, stage):
    ready = tmp_path / "ready"
    signalled = tmp_path / "signalled"
    dry_run = stage.endswith("dry-run")
    child = _sleeping_child(ready, signalled, ignore_term=dry_run)
    if stage == "setup":
        parent = "import subprocess, sys; subprocess.run([sys.executable, '-c', sys.argv[1]])"
        argv = [sys.executable, "-c", parent, child]
    else:
        if stage == "calcify":
            config = scripted_agents(tmp_path)
            (tmp_path / "agents.py").write_text(child, encoding="utf-8", newline="\n")
        else:
            # This command ignores SIGTERM after recording it. The recipe must
            # escalate and reap it before the compiler stops the dry run.
            recipe = _command_recipe(child, parallel=stage == "parallel-dry-run")
            config = scripted_agents(tmp_path, sources=[recipe])
        skill = make_skill(tmp_path / "source")
        argv = [
            sys.executable,
            "-m",
            "calcifier.cli",
            "calcify",
            str(skill),
            "--agent-config",
            str(config),
            "--compiler-trace",
            str(tmp_path / "trace.json"),
        ]

    marker = ready
    if stage == "overlapping-dry-run":
        # First let the compiler time out the dry run. Interrupt the compiler
        # while the dry run is waiting for its command to handle SIGTERM.
        argv[1:3] = [
            "-c",
            "from calcifier import cli, dry_run; dry_run._TIMEOUT_SECONDS = 3; "
            "raise SystemExit(cli.main())",
        ]
        marker = signalled
    _timeout_at_stage(tmp_path, monkeypatch, argv, stage, marker)
    if stage != "setup":
        assert json.loads((tmp_path / "trace.json").read_bytes())["outcome"] == "interrupted"


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGTERM and process groups")
@pytest.mark.parametrize("wrapper", [False, True], ids=["nested", "ordinary-wrapper"])
def test_nested_executions_reap_parallel_commands_before_their_supervisor_exits(
    tmp_path, monkeypatch, wrapper
):
    monkeypatch.setenv("CALCIFIER_TRUST_STORE", str(tmp_path / "trust.json"))
    ready = tmp_path / "ready"
    child = _sleeping_child(ready, tmp_path / "signalled", ignore_term=True)
    source = _command_recipe(child, parallel=True)
    traces = []
    for level in range(1 if wrapper else 3):
        recipe = tmp_path / f"recipe-{level}.py"
        recipe.write_text(source, encoding="utf-8", newline="\n")
        trace = tmp_path / f"trace-{level}.json"
        traces.append(trace)
        argv = [
            sys.executable,
            "-m",
            "calcifier.cli",
            "exec",
            str(recipe),
            "--trust",
            "--trace-out",
            str(trace),
        ]
        source = f"""\
from calcifier import recipe, run_command

@recipe(capabilities=("Bash",))
def delegate() -> str:
    return run_command({argv!r}, timeout_seconds=30, mutating=False).stdout
"""

    if wrapper:
        # An ordinary launcher closes inherited descriptors and remains in the group.
        launcher = "import subprocess, sys; subprocess.run(sys.argv[1:])"
        argv = [sys.executable, "-c", launcher, *argv]
    _timeout_at_stage(tmp_path, monkeypatch, argv, "nested", ready)

    for trace in traces:
        assert json.loads(trace.read_bytes())["state"] == "interrupted"


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGTERM and process groups")
@pytest.mark.parametrize("stage", ["preflight", "shutdown", "cleanup"])
def test_exec_timeout_reaps_commands_even_outside_the_normal_wait(tmp_path, monkeypatch, stage):
    ready, signalled = tmp_path / "ready", tmp_path / "signalled"
    child = _sleeping_child(ready, signalled, ignore_term=stage == "cleanup")
    argv = [sys.executable, "-m", "calcifier.cli", "exec", "recipe.py", "--trust"]
    if stage == "preflight":
        # Only the offline help probe stub can be found on this PATH.
        stub = tmp_path / "claude"
        command = shlex.join([sys.executable, "-c", child])
        stub.write_text(f"#!/bin/sh\nexec {command}\n", encoding="utf-8", newline="\n")
        stub.chmod(0o700)
        monkeypatch.setenv("PATH", str(tmp_path))
        config = scripted_agents(tmp_path)
        data = json.loads(config.read_bytes())
        data["agents"]["worker"]["target"] = {"builtin": "claude"}
        config.write_bytes(json.dumps(data).encode())
        argv.extend(["--agent-config", str(config)])
        recipe = _COUNT_RECIPE
        marker = ready
    else:
        # Interrupt either the join after a sibling failed, or the grace
        # period after a local command timeout has already sent SIGTERM.
        marker = tmp_path / "failed" if stage == "shutdown" else signalled
        body = "parallel(one, [0, 1], max_workers=2)" if stage == "shutdown" else "[one(1)]"
        recipe = f"""import sys, time
from pathlib import Path
from calcifier import parallel, recipe, run_command

def one(index):
    if index == 0:
        while not Path("ready").exists():
            time.sleep(0.01)
        Path("failed").touch()
        raise ValueError("bad item")
    return run_command([sys.executable, "-c", {child!r}], mutating=False,
                       timeout_seconds={30 if stage == "shutdown" else 1}).stdout

@recipe(capabilities=("Bash",))
def run() -> list[str]:
    return {body}
"""
    (tmp_path / "recipe.py").write_text(recipe, encoding="utf-8", newline="\n")
    _timeout_at_stage(tmp_path, monkeypatch, argv, "exec", marker)


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGTERM and process groups")
def test_interrupting_acceptance_itself_stops_setup_and_removes_config(tmp_path, monkeypatch):
    ready = tmp_path / "ready"
    child = _sleeping_child(ready, tmp_path / "signalled", ignore_term=False)
    make_fixture(tmp_path, setup=[sys.executable, "-c", child])
    config = scripted_agents(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    argv = [
        sys.executable,
        str(acceptance.__file__),
        "--fixtures",
        str(tmp_path / "fixtures"),
        "--agent-config",
        str(config),
        "--output",
        str(tmp_path / "out"),
    ]
    _timeout_at_stage(tmp_path, monkeypatch, argv, "runner", ready)
    assert not list(scratch.glob("calcifier-acceptance-*"))


def test_copy_keeps_sibling_resources_and_materializes_links(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    skill = make_skill(pool / "plugin" / "skills" / "example")
    reference = pool / "plugin" / "references" / "instructions.md"
    reference.parent.mkdir()
    reference.write_text("Shared reference.\n", encoding="utf-8")
    link = skill.parent / "reference.md"
    try:
        link.symlink_to(reference)
    except OSError as error:
        pytest.skip(f"test filesystem cannot create symlinks: {error}")
    frozen = skill.parent / ".calcifier" / "recipe.py"
    frozen.parent.mkdir()
    frozen.write_text("Frozen recipe.\n", encoding="utf-8")
    monkeypatch.setattr(acceptance, "run_command", lambda *args: False)
    directory = tmp_path / "case"
    assert acceptance.run_case(skill, directory, tmp_path / "agents.json", 10) == (False,) * 3
    copied = directory / "package" / "skills" / "example"
    assert (copied / "reference.md").read_bytes() == reference.read_bytes()
    assert not (copied / "reference.md").is_symlink()
    assert (directory / "package" / "references" / "instructions.md").is_file()
    assert not (copied / ".calcifier").exists()
    assert frozen.read_text(encoding="utf-8") == "Frozen recipe.\n"


def test_real_cli_counts_only_production_lint_and_execution(tmp_path):
    skill = make_skill(tmp_path / "pool" / "example")
    source = skill.read_bytes()
    output, counts = acceptance.run_acceptance(
        [skill.parent],
        count=1,
        seed=9817,
        output=tmp_path / "output",
        timeout=90,
    )
    assert counts == {"produced": 1, "lint": 1, "exec": 1}
    assert skill.read_bytes() == source
    configuration = json.loads((output / "agents.json").read_text(encoding="utf-8"))
    assert all("command" in role["target"] for role in configuration["agents"].values())
    diagnostic = (output / "sample-0001" / "calcify.stderr").read_text(encoding="utf-8")
    assert "Compiler improvement rejected; retaining baseline" in diagnostic
    assert "invalid RecipeDraft" in diagnostic
    assert not (output / "manifest.json").exists()
    assert not (output / "summary.json").exists()
    with pytest.raises(FileExistsError):
        acceptance.run_acceptance([skill], count=1, seed=9817, output=output, timeout=90)


@pytest.mark.parametrize(
    ("change", "accepted"),
    [
        ({}, True),
        ({"model_calls": 3, "wall_seconds": 300}, True),
        ({"outcome": "baseline_retained"}, False),
        ({"compile_ok": False}, False),
        ({"recipe_sha256": None}, False),
        ({"model_calls": 4}, False),
        ({"model_calls": None}, False),
        ({"wall_seconds": 300.01}, False),
        ({"lint": False}, True),
        ({"dry_run": "unverified"}, True),
        ({"dry_run": "not run"}, True),
        ({"setup_ok": False}, False),
        ({"binding_ok": False}, False),
        ({"exec_ok": False}, False),
        ({"check_exit": 1}, False),
        ({"check_exit": None}, False),
    ],
)
def test_live_acceptance_requires_the_compiled_recipe_within_limits(change, accepted):
    complete = acceptance.Trial(
        fixture="count",
        repeat=1,
        configuration_hash="config",
        skill="SKILL.md",
        recipe_sha256="compiled",
        compile_ok=True,
        outcome="compiled",
        model_calls=2,
        wall_seconds=120.5,
        lint=True,
        dry_run="passed",
        setup_ok=True,
        binding_ok=True,
        exec_ok=True,
        check_exit=0,
    )
    row = replace(complete, **change).row()
    assert row["accepted"] is accepted
    assert (row["failed_stage"] is None) is accepted
    assert "setup_ok" not in row and "binding_ok" not in row


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("model_calls", True),
        ("model_calls", -1),
        ("model_calls", 1.5),
        ("model_calls", "3"),
        ("wall_seconds", False),
        ("wall_seconds", -1),
        ("wall_seconds", "300"),
        ("wall_seconds", float("nan")),
        ("wall_seconds", float("inf")),
    ],
)
def test_invalid_compiler_metrics_stop_execution_and_keep_the_row_readable(tmp_path, key, invalid):
    path = tmp_path / "compiler-trace.json"
    trace = {"outcome": "compiled", "model_calls": 1, "wall_seconds": 10, key: invalid}
    path.write_bytes(json.dumps(trace).encode())
    trial = acceptance.Trial(
        fixture="count",
        repeat=1,
        configuration_hash="config",
        skill="SKILL.md",
        compile_ok=True,
        recipe_sha256="compiled",
    )
    trial.read_compiler_trace(path)

    assert not trial.can_execute
    row = json.loads(json.dumps(trial.row(), allow_nan=False))
    assert row[key] is None and row["budget_ok"] is None
    assert row["failed_stage"] == "compile" and not row["accepted"]


def _fake_live_cli(outcome: str, *, dry_run: str | None = "passed"):
    def run(argv, directory, name, timeout):
        del argv, timeout
        if name == "calcify":
            (directory / "recipe.py").write_text(
                "from calcifier import recipe\n\n@recipe\ndef run(target: str, *, depth: int = 1):"
                "\n    return target\n",
                encoding="utf-8",
            )
            trace = {
                "model_calls": 2,
                "wall_seconds": 120.5,
                "outcome": outcome,
                "dry_run": dry_run,
                "events": [{"phase": "dry_run", "status": "passed"}],
            }
            (directory / "compiler-trace.json").write_text(json.dumps(trace), encoding="utf-8")
        return True

    return run


@pytest.mark.parametrize("dry_run", ["passed", "unverified", None])
def test_live_case_reads_the_compiler_trace_and_recipe_inputs(tmp_path, monkeypatch, dry_run):
    skill = make_skill(tmp_path / "source")
    monkeypatch.setattr(acceptance, "run_command", _fake_live_cli("compiled", dry_run=dry_run))
    trial = acceptance.Trial(
        fixture="count", repeat=1, configuration_hash="config", skill=str(skill)
    )
    acceptance.run_live_case(trial, tmp_path / "case", tmp_path / "agents.json", 10)
    assert trial == acceptance.Trial(
        fixture="count",
        repeat=1,
        configuration_hash="config",
        skill=str(skill),
        skill_sha256=sha256(skill.read_bytes()).hexdigest(),
        resources={},
        recipe_sha256=sha256((tmp_path / "case" / "recipe.py").read_bytes()).hexdigest(),
        inputs=["target", "depth"],
        compile_ok=True,
        outcome="compiled",
        model_calls=2,
        wall_seconds=120.5,
        lint=True,
        dry_run=dry_run or "not run",
    )


def test_failed_compile_exit_overrides_compiled_trace_and_skips_execution(tmp_path, monkeypatch):
    make_fixture(tmp_path)
    fake = _fake_live_cli("compiled")

    def fail_after_trace(argv, directory, name, timeout):
        assert name == "calcify"
        fake(argv, directory, name, timeout)
        return False

    monkeypatch.setattr(acceptance, "run_command", fail_after_trace)
    monkeypatch.setattr(acceptance, "execute_fixture", lambda *args: pytest.fail("executed"))
    (result,) = run_fixtures(tmp_path, scripted_agents(tmp_path))
    assert result["outcome"] == "compiled" and result["dry_run"] == "passed"
    assert result["compile_ok"] is False and result["accepted"] is False
    assert result["lint"] is None
    assert result["failed_stage"] == "compile" and result["check_exit"] is None
    assert not (tmp_path / "out" / "sample-0001" / "workspace").exists()


@pytest.mark.parametrize(("rejected", "status"), [(1, 0), (2, 1)])
def test_live_main_requires_seven_of_eight_accepted(
    tmp_path, monkeypatch, capsys, rejected, status
):
    fixtures = [make_fixture(tmp_path, f"fixture-{number}") for number in range(8)]
    outcomes = iter(["baseline_retained"] * rejected + ["compiled"] * (8 - rejected))
    original = _fake_live_cli

    def run(argv, directory, name, timeout):
        if name == "calcify":
            return original(next(outcomes))(argv, directory, name, timeout)
        return True

    monkeypatch.setattr(acceptance, "run_command", run)

    def execute(fixture, case, config, timeout, trial):
        trial.setup_ok = trial.binding_ok = trial.exec_ok = True
        trial.check_exit = 0

    monkeypatch.setattr(acceptance, "execute_fixture", execute)
    arguments = ["--fixtures", str(tmp_path / "fixtures")]
    arguments += [
        "--output",
        str(tmp_path / "out"),
        "--agent-config",
        str(scripted_agents(tmp_path)),
    ]
    assert acceptance.main(arguments) == status
    assert f"accepted={8 - rejected}/8" in capsys.readouterr().out
    lines = (tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8 and {json.loads(line)["fixture"] for line in lines} == {
        fixture.name for fixture in fixtures
    }
    summary = json.loads((tmp_path / "out" / "SUMMARY.json").read_bytes())
    assert summary["baseline_fallbacks"] == rejected
    assert summary["failed_stage"]["compile"] == rejected


_COUNT_RECIPE = '''\
from pathlib import Path

from calcifier import Budget, agent, emit, output_type, recipe, step


@output_type
class Count:
    count: int
    label: str
    text: str
    labels: list[str] | None
    options: dict[str, int] | None
    marker: int | None


@step
def count_file(path: str) -> int:
    return len(Path(path).read_text(encoding="utf-8").splitlines())


@step
def label_count(workspace: str) -> str:
    return agent("worker", "Label the line count.", working_directory=workspace)


@recipe(agents=("worker",), budget=Budget(2, 30))
def line_count(
    workspace: str,
    *,
    filename: str = "example.txt",
    labels: list[str] | None = None,
    options: dict[str, int] | None = None,
    marker: int | None = None,
    text: str = "001",
) -> Count:
    """Count lines in the requested file and label the result."""
    count = count_file(str(Path(workspace) / filename))
    label = label_count(workspace)
    emit(count, name="count")
    return Count(count, label, text, labels, options, marker)


if __name__ == "__main__":
    raise SystemExit(line_count.cli())
'''

_CHECK = """\
import json
import os
import sys
from pathlib import Path

result = json.loads(Path(os.environ["CALCIFIER_RESULT"]).read_bytes())
assert result == {
    "ok": True,
    "error": None,
    "output": {
        "count": 3, "label": "counted", "text": "001",
        "labels": ["a", "b"], "options": {"delta": 0}, "marker": None,
    },
    "artifacts": {"count": 3},
}, result
assert Path.cwd() == Path(os.environ["CALCIFIER_WORKSPACE"])
assert (Path(os.environ["CALCIFIER_FIXTURE"]) / "fixture.json").is_file()
sys.stdout.buffer.write(b"fixture passed\\n")
sys.stderr.buffer.write(b"check diagnostic\\n")
"""

_AGENTS = """\
import json
import os
import sys
from pathlib import Path

from calcifier.recipe_draft import draft_response

prompt = sys.stdin.read()
data = json.loads(Path(sys.argv[2]).read_bytes())
contract = json.loads(os.environ["CALCIFIER_AGENT_CONTRACT"])
assert os.environ["CALCIFIER_AGENT_PROTOCOL"] == "1"
phase = "compiler" if sys.argv[1] == "compiler" else (
    "binder" if prompt.startswith("Bind the user's request") else "worker"
)
log = Path(data["log"])
previous = (
    [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    if log.exists() else []
)
with log.open("a", encoding="utf-8", newline="\\n") as stream:
    stream.write(json.dumps({
        "phase": phase, "prompt": prompt, "contract": contract,
        "cwd": str(Path.cwd()), "path": os.environ["PATH"],
    }) + "\\n")
if phase == "compiler":
    number = sum(call["phase"] == "compiler" for call in previous)
    sources = data["sources"]
    response = draft_response(sources[number % len(sources)])
elif phase == "binder":
    details = json.JSONDecoder().raw_decode(prompt[prompt.index("{\\n"):])[0]
    required = next(item["name"] for item in details["entry_point"]["inputs"] if item["required"])
    bound = data.get("binding", {
        required: details["workspace"], "labels": ["a", "b"], "options": {"delta": 0},
        "marker": None, "text": "001",
    })
    response = json.dumps({"value": json.dumps(bound), "_calcifier_json": True})
else:
    response = json.dumps({"value": "counted"})
print(json.dumps({"version": 1, "output": response, "usage": {}}))
"""


def make_fixture(root: Path, name: str = "count", **changes) -> Path:
    fixture = root / "fixtures" / name
    fixture.mkdir(parents=True)
    skill = make_skill(root / "sources" / name)
    skill.write_bytes(b"Count lines in the requested file and label the result.\n")
    (fixture / "workspace").mkdir()
    (fixture / "workspace" / "example.txt").write_bytes(b"one\ntwo\nthree\n")
    (fixture / "check.py").write_text(_CHECK, encoding="utf-8", newline="\n")
    (fixture / "fixture.json").write_text(
        json.dumps(
            {
                "skill": str(skill.resolve()),
                "request": "Count the lines in example.txt in this workspace and label the count.",
                "check": [sys.executable, "{fixture}/check.py"],
                **changes,
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    return fixture


def scripted_agents(root: Path, **changes) -> Path:
    stub = root / "agents.py"
    stub.write_text(_AGENTS, encoding="utf-8", newline="\n")
    data = root / "agent-data.json"
    data.write_text(
        json.dumps({"log": str(root / "calls.jsonl"), "sources": [_COUNT_RECIPE], **changes}),
        encoding="utf-8",
    )
    config = root / "agents.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "agents": {
                    role: {
                        "target": {"command": [sys.executable, str(stub), role, str(data)]},
                        "runtime": {"kind": "host"},
                        "timeout_seconds": 15,
                    }
                    for role in ("compiler", "worker")
                },
            }
        ),
        encoding="utf-8",
    )
    return config


def run_fixtures(root: Path, config: Path, repeat: int = 1) -> list[dict[str, object]]:
    return acceptance.run_live_acceptance(
        root / "fixtures", output=root / "out", config=config, timeout=90, repeat=repeat
    )


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_fixture_runs_real_cli_binds_values_and_checks_return_and_emits(tmp_path, capsys, newline):
    fixture = make_fixture(tmp_path)
    skill = Path(json.loads((fixture / "fixture.json").read_bytes())["skill"])
    skill.write_bytes(skill.read_bytes().replace(b"\n", newline))
    skill_source = skill.read_bytes()
    resource = skill.parent / "references" / "style.md"
    resource.parent.mkdir()
    resource.write_bytes("Style — café".encode() + newline)
    (fixture / "workspace" / "example.txt").write_bytes(
        b"one\ntwo\nthree\n".replace(b"\n", newline)
    )
    source = (fixture / "workspace" / "example.txt").read_bytes()
    config = scripted_agents(tmp_path)

    (result,) = run_fixtures(tmp_path, config)

    assert result["accepted"] is True, result
    assert result["failed_stage"] is None and result["check_exit"] == 0
    assert result["exec_provider_versions"] == {}
    assert isinstance(result["exec_seconds"], float) and result["exec_seconds"] > 0
    case = tmp_path / "out" / "sample-0001"
    assert result["bound_inputs"] == {
        "workspace": str(case / "workspace"),
        "labels": ["a", "b"],
        "options": {"delta": 0},
        "marker": None,
        "text": "001",
    }
    assert (case / "check.stdout").read_bytes() == b"fixture passed\n"
    assert (case / "check.stderr").read_bytes() == b"check diagnostic\n"
    assert (fixture / "workspace" / "example.txt").read_bytes() == source
    assert (case / "workspace" / "example.txt").read_bytes() == source
    assert skill.read_bytes() == (case / "package" / "SKILL.md").read_bytes() == skill_source
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_bytes().splitlines()]
    assert [call["phase"] for call in calls] == ["compiler", "binder", "worker"]
    binder = calls[1]
    assert binder["contract"]["filesystem"]["working_directory"] == str(case / "workspace")
    assert binder["contract"]["filesystem"]["readable_paths"] == [
        str(case),
        str(case / "workspace"),
    ]
    assert binder["contract"]["schema"]["type"] == "object"
    assert '"request": "Count the lines' in binder["prompt"]
    assert '"annotation": "str"' in binder["prompt"]
    assert "Count lines in the requested file" in binder["prompt"]
    assert str(fixture) not in capsys.readouterr().out
    rows = [
        json.loads(line) for line in (tmp_path / "out" / "results.jsonl").read_bytes().splitlines()
    ]
    assert rows == [result]
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_bytes())
    assert manifest["calcifier"] == __version__ and manifest["python"] == sys.version
    assert manifest["limits"] == {"model_calls": 3, "wall_seconds": 300}
    assert manifest["required_share"] == 7 / 8 and manifest["repeat"] == 1
    assert manifest["timeout_seconds"] == 90
    assert manifest["roles"]["compiler"]["version"] is None
    assert "agent-data.json" not in json.dumps(manifest)
    pins = manifest["fixtures"]["count"]
    assert pins["skill_sha256"] == result["skill_sha256"] == sha256(skill_source).hexdigest()
    assert pins["resources"] == {"references/style.md": sha256(resource.read_bytes()).hexdigest()}
    assert pins["resources"] == result["resources"]
    assert pins["fixture_sha256"] == sha256((fixture / "fixture.json").read_bytes()).hexdigest()
    summary = json.loads((tmp_path / "out" / "SUMMARY.json").read_bytes())
    assert summary["accepted"] == summary["total"] == 1
    assert summary["fixtures"] == {"count": {k: v for k, v in summary.items() if k != "fixtures"}}
    assert summary["failed_stage"]["null"] == 1


def test_setup_cannot_replace_the_compiled_recipe(tmp_path):
    edit = """from pathlib import Path
import sys
recipe = Path(sys.argv[1])
recipe.write_bytes(recipe.read_bytes() + b"# edited by setup\\n")
"""
    make_fixture(tmp_path, setup=[sys.executable, "-c", edit, "{case}/recipe.py"])
    (row,) = run_fixtures(tmp_path, scripted_agents(tmp_path))

    case = tmp_path / "out/sample-0001"
    assert row["compile_ok"] and row["outcome"] == "compiled"
    assert row["recipe_sha256"] != sha256((case / "recipe.py").read_bytes()).hexdigest()
    assert not row["accepted"] and row["failed_stage"] == "exec"
    assert "recipe changed" in str(row["error"])
    assert not (case / "exec.stdout").exists() and row["check_exit"] is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"recipe": {"hash": "different"}}, "executed recipe"),
        ({"recipe": {}}, "hash"),
        ({"agent_runtime": {"configuration_hash": "different"}}, "agent configuration"),
        ({"agent_runtime": {}}, "configuration_hash"),
        ({"state": "running"}, "incomplete"),
    ],
)
def test_successful_exit_requires_matching_execution_evidence(tmp_path, change, reason):
    trace = {
        "ok": True,
        "state": "completed",
        "recipe": {"hash": "compiled"},
        "agent_runtime": {"configuration_hash": "configured"},
        "output": 3,
        "artifacts": [],
        "error": None,
        **change,
    }
    (tmp_path / "run-trace.json").write_bytes(json.dumps(trace).encode())
    result = acceptance.run_result(
        tmp_path, 0, recipe_sha256="compiled", configuration_hash="configured"
    )
    assert result["ok"] is False and reason in result["error"]
    assert json.loads((tmp_path / "run-result.json").read_bytes()) == result


def test_repetitions_keep_the_loaded_agent_config_when_the_original_changes(tmp_path):
    config = scripted_agents(tmp_path)
    fingerprint = acceptance.load_agent_config(config).fingerprint()
    edit = "import sys; from pathlib import Path; Path(sys.argv[1]).write_bytes(b'{}')"
    make_fixture(tmp_path, setup=[sys.executable, "-c", edit, str(config)])

    rows = run_fixtures(tmp_path, config, repeat=2)

    assert config.read_bytes() == b"{}"
    output = tmp_path / "out"
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["configuration_hash"] == fingerprint
    assert len(rows) == 2
    for index, row in enumerate(rows, 1):
        assert row["accepted"], row
        trace = json.loads((output / f"sample-{index:04d}/run-trace.json").read_bytes())
        assert (
            row["configuration_hash"] == trace["agent_runtime"]["configuration_hash"] == fingerprint
        )
        assert row["recipe_sha256"] == trace["recipe"]["hash"]


@pytest.mark.parametrize(
    ("stage", "changes"),
    [
        ("check", {"check": [sys.executable, "-c", "import sys; print('wrong'); sys.exit(7)"]}),
        ("setup", {"setup": [sys.executable, "-c", "import sys; print('setup'); sys.exit(8)"]}),
        ("exec", {}),
        ("binding", {"binding": {"unknown": 1}}),
        ("binding", {"binding": {}}),
    ],
)
def test_fixture_stage_failures_are_rejected_and_skip_later_work(tmp_path, stage, changes):
    binding = {"binding": changes["binding"]} if "binding" in changes else {}
    fixture = make_fixture(tmp_path, **{k: v for k, v in changes.items() if k != "binding"})
    if stage == "exec":
        (fixture / "workspace" / "example.txt").unlink()
    config = scripted_agents(tmp_path, **binding)

    (result,) = run_fixtures(tmp_path, config)

    assert result["outcome"] == "compiled", result
    assert result["accepted"] is False and result["failed_stage"] == stage, result
    case = tmp_path / "out" / "sample-0001"
    if stage != "check":
        assert result["check_exit"] is None and not (case / "check.stdout").exists()
    else:
        assert result["exec_ok"] is True and result["check_exit"] == 7
        assert (case / "check.stdout").read_text(encoding="utf-8").strip() == "wrong"
    if stage == "exec":
        execution = json.loads((case / "run-result.json").read_bytes())
        assert execution["ok"] is False and execution["error"]
    if stage == "binding":
        assert result["bound_inputs"] == binding["binding"]
        assert isinstance(result["error"], str) and "inputs" in result["error"]
        assert not (case / "exec.stdout").exists()
    if stage == "setup":
        assert (case / "setup.stdout").read_text(encoding="utf-8").strip() == "setup"
        assert result["bound_inputs"] == {}
    summary = json.loads((tmp_path / "out" / "SUMMARY.json").read_bytes())
    assert summary["accepted"] == 0 and summary["failed_stage"][stage] == 1


def test_invalid_skill_fails_only_its_own_trials(tmp_path):
    make_fixture(tmp_path, "bad")
    make_fixture(tmp_path, "good")
    invalid = tmp_path / "sources/bad/SKILL.md"
    invalid.write_bytes(b"# Invalid UTF-8\n\xff\n")

    bad, good = run_fixtures(tmp_path, scripted_agents(tmp_path))

    assert bad["failed_stage"] == "compile" and not bad["accepted"]
    assert bad["dry_run"] == "not run" and bad["recipe_sha256"] is None
    assert bad["skill_sha256"] == sha256(invalid.read_bytes()).hexdigest()
    assert bad["resources"] is None and "utf-8" in str(bad["error"])
    assert good["accepted"], good
    output = tmp_path / "out"
    assert [json.loads(row) for row in (output / "results.jsonl").read_bytes().splitlines()] == [
        bad,
        good,
    ]
    summary = json.loads((output / "SUMMARY.json").read_bytes())
    assert summary["total"] == 2 and summary["accepted"] == summary["failed_stage"]["compile"] == 1
    pins = json.loads((output / "manifest.json").read_bytes())["fixtures"]
    assert pins["bad"]["resources"] is None and pins["good"]["resources"] == {}


def test_each_trial_hashes_the_materialized_package(tmp_path, monkeypatch):
    make_fixture(tmp_path)
    shared = tmp_path / "shared.md"
    reference = tmp_path / "sources/count/references/style.md"
    reference.parent.mkdir()
    shared.write_bytes(b"first\r\n")
    try:
        reference.symlink_to(shared)
    except OSError as error:
        pytest.skip(f"test filesystem cannot create symlinks: {error}")
    stage = acceptance.stage_package

    def stage_and_change_source(skill, directory):
        staged = stage(skill, directory)
        shared.write_bytes(b"second\n")
        return staged

    monkeypatch.setattr(acceptance, "stage_package", stage_and_change_source)
    rows = run_fixtures(tmp_path, scripted_agents(tmp_path), repeat=2)
    for index, (row, data) in enumerate(zip(rows, (b"first\r\n", b"second\n"), strict=True), 1):
        case = tmp_path / "out" / f"sample-{index:04d}"
        assert row["accepted"], row
        digest = sha256(data).hexdigest()
        assert row["resources"] == {"references/style.md": digest}
        assert digest.encode() in (case / "recipe.py").read_bytes()
    pins = json.loads((tmp_path / "out/manifest.json").read_bytes())["fixtures"]["count"]
    assert pins["resources"] == rows[0]["resources"]


def test_repeat_freshly_compiles_sorted_fixtures_and_binds_changed_names(tmp_path, capsys):
    for name in ("zeta", "alpha"):
        make_fixture(tmp_path, name)
    config = scripted_agents(
        tmp_path, sources=[_COUNT_RECIPE, _COUNT_RECIPE.replace("workspace", "directory")]
    )

    assert (
        acceptance.main(
            [
                "--agent-config",
                str(config),
                "--fixtures",
                str(tmp_path / "fixtures"),
                "--repeat",
                "2",
                "--output",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )

    rows = [
        json.loads(line) for line in (tmp_path / "out" / "results.jsonl").read_bytes().splitlines()
    ]
    assert [(row["fixture"], row["repeat"]) for row in rows] == [
        ("alpha", 1),
        ("alpha", 2),
        ("zeta", 1),
        ("zeta", 2),
    ]
    assert all(row["accepted"] for row in rows), rows
    assert [row["inputs"][0] for row in rows] == ["workspace", "directory"] * 2
    assert all(row["inputs"][0] in row["bound_inputs"] for row in rows)
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_bytes().splitlines()]
    assert [call["phase"] for call in calls] == ["compiler", "binder", "worker"] * 4
    printed = capsys.readouterr().out
    assert "accepted=4/4" in printed and str(tmp_path / "sources") not in printed
    summary = json.loads((tmp_path / "out" / "SUMMARY.json").read_bytes())
    assert set(summary["fixtures"]) == {"alpha", "zeta"}
    for counts in summary["fixtures"].values():
        assert counts["accepted"] == counts["total"] == 2
        assert counts["budget_misses"] == counts["baseline_fallbacks"] == 0
        assert counts["failed_stage"]["null"] == 2


@pytest.mark.parametrize("has_workspace", [True, False])
def test_placeholder_expansion_setup_and_shared_path_with_spaces(tmp_path, has_workspace):
    root = tmp_path / "paths with spaces"
    root.mkdir()
    arguments = ["{fixture}", "{workspace}", "{case}"]
    fixture = make_fixture(
        root,
        setup=[sys.executable, "{fixture}/setup.py", *arguments],
        check=[sys.executable, "{fixture}/check.py", *arguments],
        path_prepend=["{workspace}/.venv/bin", "{fixture}/bin", "{case}/bin"],
        exec_timeout_seconds=17,
    )
    setup = """\
import os
import sys
from pathlib import Path
fixture, workspace, case = map(Path, sys.argv[1:])
assert Path.cwd() == workspace == case / "workspace"
assert os.environ["PATH"].split(os.pathsep)[:3] == [
    f"{workspace}/.venv/bin", f"{fixture}/bin", f"{case}/bin",
]
(workspace / "example.txt").write_bytes(b"first\\nsecond\\nthird\\n")
(case / "setup-marker").write_bytes(b"setup done")
"""
    (fixture / "setup.py").write_text(setup, encoding="utf-8", newline="\n")
    (fixture / "check.py").write_text(
        _CHECK + setup.split('(workspace / "example.txt")')[0], encoding="utf-8", newline="\n"
    )
    if not has_workspace:
        shutil.rmtree(fixture / "workspace")
    config = scripted_agents(root)

    (result,) = run_fixtures(root, config)

    assert result["accepted"] is True, result
    case = root / "out" / "sample-0001"
    assert (case / "setup-marker").read_bytes() == b"setup done"
    assert (case / "workspace" / "example.txt").read_bytes() == b"first\nsecond\nthird\n"
    if has_workspace:
        assert (fixture / "workspace" / "example.txt").read_bytes() == b"one\ntwo\nthree\n"
    else:
        assert not (fixture / "workspace").exists()
    calls = [json.loads(line) for line in (root / "calls.jsonl").read_bytes().splitlines()]
    assert calls[-1]["path"].split(os.pathsep)[0] == f"{case / 'workspace'}/.venv/bin"
    assert calls[-1]["cwd"] == str(case / "workspace")
    trace = json.loads((case / "run-trace.json").read_bytes())
    assert trace["budget"]["max_wall_seconds"] == 17


def test_baseline_fallback_stops_before_setup_or_binding(tmp_path):
    make_fixture(tmp_path, setup=[sys.executable, "-c", "raise AssertionError('must not run')"])
    config = scripted_agents(tmp_path, sources=["invalid recipe"])

    (result,) = run_fixtures(tmp_path, config)

    assert result["outcome"] == "baseline_retained" and result["failed_stage"] == "compile"
    assert result["compile_ok"] and result["dry_run"] == "unverified"
    assert result["accepted"] is False and result["bound_inputs"] == {}
    case = tmp_path / "out" / "sample-0001"
    assert not (case / "workspace").exists() and not (case / "setup.stdout").exists()
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_bytes().splitlines()]
    assert all(call["phase"] == "compiler" for call in calls)


@pytest.mark.parametrize("check_exit", [0, 7])
def test_budget_misses_preserve_independent_check_evidence(tmp_path, check_exit):
    make_fixture(tmp_path, check=[sys.executable, "-c", f"raise SystemExit({check_exit})"])
    config = scripted_agents(tmp_path, sources=["x", "y", "z", _COUNT_RECIPE])
    (result,) = run_fixtures(tmp_path, config)
    assert result["model_calls"] == 4 and result["budget_ok"] is False
    assert result["exec_ok"] is True and result["check_exit"] == check_exit
    assert result["accepted"] is False
    stage = "budget" if check_exit == 0 else "check"
    assert result["failed_stage"] == stage
    summary = json.loads((tmp_path / "out" / "SUMMARY.json").read_bytes())
    assert summary["budget_misses"] == summary["failed_stage"][stage] == 1
    assert summary["failed_stage"]["compile"] == 0
    assert summary["fixtures"]["count"]["budget_misses"] == 1
    assert summary["fixtures"]["count"]["failed_stage"][stage] == 1


def test_unverified_dry_run_still_requires_a_passing_real_execution(tmp_path):
    make_fixture(tmp_path)
    config = scripted_agents(
        tmp_path,
        sources=[
            _COUNT_RECIPE.replace(
                "options: dict[str, int] | None = None", "options: dict[str, int]"
            )
        ],
    )

    (result,) = run_fixtures(tmp_path, config)

    assert result["outcome"] == "compiled" and result["dry_run"] == "unverified", result
    assert result["accepted"] is True and result["exec_ok"] is True and result["check_exit"] == 0
    summary = json.loads((tmp_path / "out" / "SUMMARY.json").read_bytes())
    assert summary["dry_run"] == {"unverified": 1, "passed": 0, "failed": 0, "not run": 0}
    trace = json.loads((tmp_path / "out" / "sample-0001" / "compiler-trace.json").read_bytes())
    event = next(event for event in trace["events"] if event["phase"] == "dry_run")
    assert "required recipe input cannot be synthesized" in event["detail"]


def test_manifest_records_builtin_versions_without_probing_command_adapters(tmp_path, monkeypatch):
    fixture = acceptance.load_fixture(make_fixture(tmp_path))
    definition = fixture.directory / "fixture.json"
    original = definition.read_bytes()
    definition.write_bytes(original + b"\n")
    config = scripted_agents(tmp_path)
    data = json.loads(config.read_bytes())
    data["agents"]["worker"]["target"] = {"builtin": "codex"}
    config.write_bytes(json.dumps(data).encode())
    probes = []

    def probe(argv, **kwargs):
        probes.append(argv)
        if argv[0] == "git":
            raise subprocesses.ProcessStartError("git unavailable")
        return subprocesses.ProcessResult(tuple(argv), 0, b"version 1.2.3\n", b"")

    monkeypatch.setattr(acceptance, "run_process", probe)
    manifest = acceptance._run_manifest([fixture], config, 30, 2)
    assert manifest["fixtures"]["count"]["fixture_sha256"] == sha256(original).hexdigest()
    assert probes == [["codex", "--version"], ["git", "rev-parse", "HEAD"]]
    assert manifest["revision"] is None and manifest["repeat"] == 2
    assert manifest["roles"]["worker"]["version"] == "version 1.2.3"
    assert manifest["roles"]["compiler"]["version"] is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell stubs")
def test_fixture_probes_provider_versions_on_the_path_after_setup(tmp_path, monkeypatch):
    # Only the two offline stubs are on PATH. Setup enables the second one.
    runner = tmp_path / "claude"
    runner.write_bytes(b'#!/bin/sh\n[ "$1" = --version ] && echo runner-version\n')
    runner.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    fixture = make_fixture(
        tmp_path,
        path_prepend=["."],
        setup=[sys.executable, "-c", "from pathlib import Path; Path('claude').chmod(0o700)"],
    )
    (fixture / "workspace" / "claude").write_bytes(
        b'#!/bin/sh\ncase "$1" in\n'
        b"--version) echo workspace-version ;;\n"
        b"--help) echo --no-session-persistence --safe-mode --tools ;;\n"
        b'-p) echo \'{"type":"result","structured_output":{"value":"counted"}}\' ;;\n'
        b"esac\n"
    )
    config = scripted_agents(tmp_path, sources=[_COUNT_RECIPE.replace("worker", "labeler")])
    data = json.loads(config.read_bytes())
    data["agents"]["labeler"] = {
        **data["agents"]["worker"],
        "target": {"builtin": "claude"},
    }
    config.write_bytes(json.dumps(data).encode())

    (result,) = run_fixtures(tmp_path, config)

    assert result["accepted"] is True, result
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_bytes())
    assert manifest["provider_version_scope"] == "runner"
    assert manifest["roles"]["labeler"]["version"] == "runner-version"
    assert result["exec_provider_versions"] == {"claude": "workspace-version"}


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_signature_reads_alias_annotations_defaults_and_docstring_without_loading(
    tmp_path, newline
):
    recipe = tmp_path / "recipe.py"
    source = (
        b"from calcifier import recipe as workflow\n"
        b"@workflow\n"
        b"def run(target: 'str', count: int = 2, *, labels: list[str] = ['a'], flag=None):\n"
        b"    '''Entry documentation.'''\n"
        b"    raise RuntimeError('must not execute')\n"
    )
    recipe.write_bytes(source.replace(b"\n", newline))
    assert acceptance.recipe_signature(recipe) == {
        "name": "run",
        "docstring": "Entry documentation.",
        "inputs": [
            {"name": "target", "annotation": "'str'", "default": None, "required": True},
            {"name": "count", "annotation": "int", "default": "2", "required": False},
            {"name": "labels", "annotation": "list[str]", "default": "['a']", "required": False},
            {"name": "flag", "annotation": None, "default": "None", "required": False},
        ],
    }
    assert recipe.read_bytes() == source.replace(b"\n", newline)


@pytest.mark.parametrize(
    "changes",
    [
        {"unexpected": True},
        {"skill": "relative/SKILL.md"},
        {"request": 3},
        {"check": []},
        {"setup": "bash setup.sh"},
        {"path_prepend": [3]},
        {"exec_timeout_seconds": 0},
        {"exec_timeout_seconds": True},
    ],
)
def test_invalid_fixture_is_rejected_before_compilation(tmp_path, changes, monkeypatch):
    make_fixture(tmp_path, **changes)

    def unexpected(*args):
        pytest.fail("invalid fixtures must not compile")

    monkeypatch.setattr(acceptance, "run_live_case", unexpected)
    with pytest.raises(ValueError):
        run_fixtures(tmp_path, tmp_path / "unused.json")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("missing", ["skill", "request", "check"])
def test_required_fixture_keys(tmp_path, missing):
    fixture = make_fixture(tmp_path)
    payload = json.loads((fixture / "fixture.json").read_bytes())
    del payload[missing]
    (fixture / "fixture.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="required"):
        acceptance.load_fixture(fixture)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--agent-config", "a.json"],
        ["--agent-config", "a.json", "--fixtures", "fixtures", "--pool", "pool"],
        ["--agent-config", "a.json", "--fixtures", "fixtures", "-n", "1"],
        ["--agent-config", "a.json", "--fixtures", "fixtures", "--seed", "1"],
        ["--agent-config", "a.json", "--fixtures", "fixtures", "--repeat", "0"],
        ["--pool", "pool", "--fixtures", "fixtures"],
        ["--pool", "pool", "--repeat", "1"],
    ],
)
def test_mode_specific_arguments_are_required_and_not_silently_ignored(arguments):
    with pytest.raises(SystemExit) as error:
        acceptance.main(arguments)
    assert error.value.code == 2


@pytest.mark.parametrize("failure", ["timeout", "missing"])
def test_fixture_command_failures_preserve_diagnostics(tmp_path, failure):
    (tmp_path / "workspace").mkdir()
    argv = (
        [sys.executable, "-c", "import time; time.sleep(30)"]
        if failure == "timeout"
        else [str(tmp_path / "missing")]
    )
    assert acceptance.fixture_command(argv, tmp_path, "exec", 1, dict(os.environ)) is None
    assert (tmp_path / "exec.stderr").read_bytes()
    result = acceptance.run_result(
        tmp_path, None, recipe_sha256="compiled", configuration_hash="configured"
    )
    assert result["ok"] is False and "could not read run trace" in result["error"]
