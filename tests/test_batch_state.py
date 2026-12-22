"""run.py state saving, exit status and child arguments. No network or analysis."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from test_batch_lifecycle import media, queue, workspace  # noqa: F401

import run as batch


def analysis(monkeypatch, effect=None, code=0):
    calls = []

    def fake(command, **kwargs):
        calls.append((command, kwargs))
        if effect:
            effect()
        if code:
            raise subprocess.CalledProcessError(code, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(batch.subprocess, "run", fake)
    return calls


def test_rows_and_cells_added_during_a_run_survive(workspace, monkeypatch):
    path = queue(workspace, [{"note": "keep"}])
    media(workspace)

    def edit():
        frame = pd.read_csv(path, dtype=str)
        frame.loc[0, "note"] = "edited"
        frame.loc[len(frame)] = {"name": "City2", "video": "added", "note": "new"}
        frame.to_csv(path, index=False)

    analysis(monkeypatch, edit)
    batch.run(csv_file=str(path))
    saved = pd.read_csv(path, dtype=str)
    assert list(saved["name"]) == ["City1", "City2"]
    assert list(saved["note"]) == ["edited", "new"]
    assert saved.loc[0, "finished"] == "TRUE"


def test_failure_is_reported_and_analysis_resumes(workspace, monkeypatch):
    path = queue(workspace, [{}])
    media(workspace)
    calls = analysis(monkeypatch, code=1)
    failed = []
    batch.run(csv_file=str(path), failed=failed)
    assert failed == ["City1_abc_DEF.mp4"]
    command, kwargs = calls[0]
    assert "--resume-failed" in command
    assert kwargs["env"]["PYTHONUTF8"] == "1"


def test_command_line_exits_nonzero_when_a_row_fails(tmp_path):
    pd.DataFrame([{"name": "Bia\u0142ystok", "video": "x", "start_time": -1}]).to_csv(tmp_path / "queue.csv", index=False)
    env = {key: value for key, value in os.environ.items() if key != "PYTHONUTF8"}
    env["PYTHONIOENCODING"] = "cp1252"
    result = subprocess.run([sys.executable, str(REPO / "run.py"), "--csv", "queue.csv"],
                            cwd=tmp_path, env=env, capture_output=True, check=False)
    assert result.returncode == 1, result.stderr
    assert "Bia\u0142ystok_x.mp4".encode("utf-8") in result.stdout


def test_locked_csv_keeps_the_state_in_a_sibling(workspace, monkeypatch):
    path = queue(workspace, [{}])
    media(workspace)
    analysis(monkeypatch)
    real = os.replace

    def locked(source, target):
        if str(target) == str(path):
            raise PermissionError("open in another program")
        real(source, target)

    monkeypatch.setattr(batch.os, "replace", locked)
    monkeypatch.setattr(batch.time, "sleep", lambda seconds: None)
    failed = []
    batch.run(csv_file=str(path), failed=failed)
    assert failed == [str(path)]
    assert pd.read_csv(workspace / "queue.unsaved.csv", dtype=str).loc[0, "finished"] == "TRUE"


def test_clip_bounds_keep_full_precision(workspace, monkeypatch):
    path = queue(workspace, [{"start_time": 1234.567, "end_time": 2000}])
    media(workspace)
    monkeypatch.setattr(batch.os.path, "isfile", lambda value: False)
    calls = analysis(monkeypatch, code=1)
    batch.run(csv_file=str(path))
    command = calls[0][0]
    assert command[command.index("--download-sections") + 1] == "*1234.567-2000"
