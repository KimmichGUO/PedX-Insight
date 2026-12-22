"""Sandboxed runs of scripts/nightly_publish.ps1 under Windows PowerShell.

The script is copied into a temporary repository. TEMP, LOCALAPPDATA, both repositories,
the release builder and node are stubs. Nothing is published.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell script")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "nightly_publish.ps1"

BUILDER = """import os, sys
from pathlib import Path
output = Path(sys.argv[sys.argv.index('--output') + 1])
output.mkdir(parents=True, exist_ok=True)
code = int(os.environ['STUB_EXIT'])
print('Processing \\u0141\\xf3d\\u017a1', flush=True)
print('FutureWarning: harmless', file=sys.stderr, flush=True)
assert not list(Path('.').rglob('*.pt')), 'weights in snapshot'
if code == 0:
    (output / 'release_manifest.json').write_text('{}')
if code == 1:
    raise ValueError('broken input')
sys.exit(code)
"""


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "core.autocrlf=false", *args], check=True, capture_output=True)


def commit(repo, files):
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "stub")


@pytest.fixture
def sandbox(tmp_path):
    insight, viz = tmp_path / "Pedx Insight", tmp_path / "Visualizer"
    commit(insight, {"scripts/build_release.py": BUILDER, "scripts/__init__.py": "", "model.pt": "weights",
                     "mapping.csv": "city\n"})
    commit(viz, {"scripts/publish-release.js": "// stub\n"})
    shutil.copyfile(SCRIPT, insight / "scripts" / "nightly_publish.ps1")
    node = tmp_path / "node.cmd"
    node.write_text("@echo off\necho node stub ran\necho node warning 1>&2\nexit /b 0\n")
    temp, local = tmp_path / "temp", tmp_path / "local"
    temp.mkdir()
    local.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(("PEDX_", "PYTHON"))}
    env.update(TEMP=str(temp), TMP=str(temp), LOCALAPPDATA=str(local), USERPROFILE=str(tmp_path),
               PEDX_PYTHON=sys.executable, PEDX_NODE=str(node), PEDX_VISUALIZER_ROOT=str(viz))

    def run(code=0, **overrides):
        merged = {**env, "STUB_EXIT": str(code), **overrides}
        merged = {key: value for key, value in merged.items() if value is not None}
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        result = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                 "-File", str(insight / "scripts" / "nightly_publish.ps1")],
                                env=merged, capture_output=True, timeout=120, check=False)
        log = insight / "scripts" / "nightly_publish.log"
        return result.returncode, log.read_bytes().decode("utf-8", errors="replace") if log.exists() else ""

    run.temp, run.releases = temp, local / "PedX" / "releases"
    return run


def staging(run):
    return sorted(path.name for path in run.temp.glob("pedx_publish_*"))


def test_success_with_stderr_output(sandbox):
    code, log = sandbox(0)
    assert code == 0, log
    assert "published Insight=" in log and "FutureWarning: harmless" in log and "node warning" in log
    assert "\u0141\xf3d\u017a1" in log
    assert not staging(sandbox)
    assert len(list(sandbox.releases.iterdir())) == 1


def test_nothing_to_publish_is_not_a_failure(sandbox):
    code, log = sandbox(3)
    assert code == 0, log
    assert "SKIP: nothing to publish" in log and "node stub ran" not in log
    assert not staging(sandbox)
    assert not list(sandbox.releases.iterdir())


def test_failures_keep_two_staging_folders_and_nothing_else_is_removed(sandbox):
    unrelated = sandbox.temp / "pedx_publish_manual_notes"
    unrelated.mkdir()
    for _ in range(4):
        code, log = sandbox(1)
        assert code == 1, log
    assert "ValueError: broken input" in log and "Release preparation failed (exit 1)" in log
    assert unrelated.is_dir()
    assert len(staging(sandbox)) == 3  # two failed runs and the unrelated folder
    assert not list(sandbox.releases.iterdir())


def test_bad_reference_is_named(sandbox):
    code, log = sandbox(0, PEDX_PUBLISH_REF="refs/heads/absent")
    assert code == 1
    assert "FAIL: Invalid publication reference 'refs/heads/absent'" in log


def test_missing_node_reaches_the_log(sandbox):
    system = Path(os.environ["SystemRoot"]) / "System32"
    path = os.pathsep.join([str(Path(shutil.which("git")).parent), str(system)])
    env = {"PEDX_NODE": None, "PATH": path}
    code, log = sandbox(0, **env)
    assert code == 1
    assert "FAIL:" in log and "node" in log
