from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from panel.cli import main
from tests.conftest import ROOT


@pytest.fixture(autouse=True)
def _in_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    for key in list(os.environ):
        if key.startswith("PANEL_"):
            monkeypatch.delenv(key)


def test_run_prints_the_brief_and_trace(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Brief for a team adopting type hints")
    assert "run complete in 1 round(s), 9 model calls" in out


def test_run_with_a_fault_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--scenario", "writer-refusal", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "partial"


def test_unknown_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--scenario", "nope"]) == 2


def test_eval_gate_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "report.json"
    assert main(["eval", "--gate", "--json", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert "gate: passed" in out
    data = json.loads(out_file.read_text())
    assert data["judge"]["cases"] == 24
    assert data["judge_heldout"]["cases"] == 20
    # disagreements are printed with the judge's reasons
    assert "WRONG paraphrase-annotations: labelled pass, judged fail: supported:" in out
    assert data["recovery"]["unsafe_accepts"] == 0


def test_graph_prints_mermaid(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["graph"]) == 0
    out = capsys.readouterr().out
    assert "plan -.-> write" in out
    assert "decide -.-> write" in out


def test_checkpointed_run_rounds_and_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "runs.sqlite")
    assert main(["run", "--scenario", "mixed", "--run-id", "demo", "--db", db]) == 0
    capsys.readouterr()

    assert main(["rounds", "demo", "--db", db]) == 0
    out = capsys.readouterr().out
    assert "round 1" in out
    assert "round 3" in out
    assert "escalated: dataclasses-use-annotations" in out
    assert out.rstrip().endswith("run partial in 3 round(s)")

    assert main(["rounds", "demo", "--db", db, "--json"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert [r["round"] for r in view["rounds"]] == [1, 2, 3]

    assert main(["resume", "demo", "--db", db]) == 0
    assert "run partial in 3 round(s)" in capsys.readouterr().out
    # The scenario's short call timeout is for its injected faults, which a resume drops.
    with sqlite3.connect(db) as conn:
        (metadata,) = conn.execute(
            "SELECT metadata FROM checkpoints WHERE thread_id = 'demo' LIMIT 1"
        ).fetchone()
    assert json.loads(json.loads(metadata)["panel_settings"])["call_timeout_s"] == 90.0

    assert main(["run", "--run-id", "demo", "--db", db]) == 2
    assert "already exists" in capsys.readouterr().out
    assert main(["resume", "nope", "--db", db]) == 2
    assert main(["rounds", "nope", "--db", db]) == 2
    missing = tmp_path / "new" / "runs.sqlite"
    assert main(["rounds", "demo", "--db", str(missing)]) == 2
    assert main(["resume", "demo", "--db", str(missing)]) == 2
    assert not missing.parent.exists()  # reading never creates a database


def test_log_level_sends_call_logs_to_stderr() -> None:
    # A real process, because pytest's own log capture would swallow the handler.
    env = {k: v for k, v in os.environ.items() if not k.startswith("PANEL_")}
    env["PANEL_LOG_LEVEL"] = "info"
    result = subprocess.run(
        [sys.executable, "-m", "panel.cli", "run", "--json"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    json.loads(result.stdout)  # stdout stays clean JSON
    assert "INFO panel.graph model_call role=planner key=plan outcome=ok" in result.stderr


def test_unknown_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PANEL_LOG_LEVEL", "loud")
    assert main(["run"]) == 2
