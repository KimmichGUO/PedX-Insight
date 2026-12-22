"""Release identity, the nothing-to-publish exit code, and hash reuse. Synthetic data only."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_pipeline_release import complete_results_tree

import get_all_pede_info
import get_all_video_info
import scripts.build_release as release
from modules import completeness


@pytest.mark.parametrize("skip_stats", [True, False])
def test_identical_inputs_give_identical_release(tmp_path, monkeypatch, skip_stats):
    fixture = complete_results_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    outputs = [tmp_path / "first", tmp_path / "second"]
    manifests = []
    for output in outputs:
        manifests.append(release.build_release(output, results_root=fixture.results,
                                               mapping_path=fixture.mapping, skip_stats=skip_stats))
        time.sleep(1.1)  # build timestamps have a resolution of one second
    assert manifests[0]["dataset_release_id"] == manifests[1]["dataset_release_id"]
    assert (outputs[0] / "release_manifest.json").read_bytes() == (outputs[1] / "release_manifest.json").read_bytes()
    assert manifests[0]["created_at"] == "2026-10-26T12:00:12+00:00"


def test_each_folder_is_hashed_once_plus_the_final_check(tmp_path, monkeypatch):
    fixture = complete_results_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = []

    def counted(folder, **options):
        calls.append(options)
        return completeness.publication_issues(folder, **options)

    for module in (get_all_video_info, get_all_pede_info, release):
        monkeypatch.setattr(module, "publication_issues", counted)
    release.build_release(tmp_path / "out", results_root=fixture.results,
                          mapping_path=fixture.mapping, skip_stats=True)
    assert calls == [{}, {"allow_legacy": False}]
    assert get_all_video_info.publication_issues is counted  # restored after aggregation


def test_nothing_to_publish_has_its_own_exit_code(tmp_path):
    fixture = complete_results_tree(tmp_path, legacy=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHONUTF8")}
    env["PYTHONIOENCODING"] = "cp1252"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.build_release", "--output", str(tmp_path / "out"),
        "--results-root", str(fixture.results), "--mapping", str(fixture.mapping), "--skip-stats"],
        cwd=REPO, env=env, capture_output=True, check=False)
    assert result.returncode == 3, result.stderr
    assert b"No completed videos available" in result.stderr


def test_redirected_output_accepts_any_folder_name(tmp_path):
    fixture = complete_results_tree(tmp_path)
    (fixture.results / "Bia\u0142ystok_abcdefghij0").mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHONUTF8")}
    env["PYTHONIOENCODING"] = "cp1252"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.build_release", "--output", str(tmp_path / "out"),
        "--results-root", str(fixture.results), "--mapping", str(fixture.mapping), "--skip-stats"],
        cwd=REPO, env=env, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
