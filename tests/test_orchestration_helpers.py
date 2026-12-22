"""Regressions for the dataset helpers, localization, the archive worker and metric policy."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_archive_reanalysis import Tools, arguments, fake_contract, row, states  # noqa: F401
from test_localization_lifecycle import read, setup_localizer  # noqa: F401
from test_pipeline_release import complete_results_tree

from modules import pipeline, quality
from modules.localization import localize
from scripts import reanalyze_archive as worker

# update_dataset

@pytest.fixture
def dataset(tmp_path, monkeypatch):
    import update_dataset
    fixture = complete_results_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(update_dataset, "RESULTS_ROOT", str(fixture.results), raising=False)
    shutil.copytree(fixture.results, tmp_path / "analysis_results")
    (tmp_path / "videos").mkdir()
    video = tmp_path / "videos" / (fixture.folder.name + ".mp4")
    video.write_bytes(b"only copy")

    def update(manifest_status="complete", **extra):
        for root in (fixture.results, tmp_path / "analysis_results"):
            path = root / fixture.folder.name / pipeline.MANIFEST_NAME
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest.update(status=manifest_status)
            manifest["configuration"]["source_sha256"] = pipeline.file_hash(video)
            pipeline.atomic_json(path, manifest)
        pd.DataFrame([{"name": "London1", "video": fixture.link, **extra},
                      {"name": "Else", "video": "unknown", "finished": "TRUE", "downloaded": "FALSE"}]
                     ).to_csv("queue.csv", index=False)
        update_dataset.update_video_status("queue.csv", "queue.csv")
        return pd.read_csv("queue.csv", dtype=str)

    return SimpleNamespace(update=update, video=video)


def test_failed_run_keeps_the_video_and_unknown_rows(dataset):
    saved = dataset.update("failed")
    assert dataset.video.exists()
    assert saved["finished"].tolist() == ["False", "True"]


def test_complete_run_removes_the_video(dataset):
    saved = dataset.update()
    assert not dataset.video.exists()
    assert saved.loc[0, "finished"] == "True"


def test_pending_localization_keeps_the_video(dataset):
    dataset.update(localization_requested="TRUE", localization_status="timeout")
    assert dataset.video.exists()


# localization

def localizer_result(monkeypatch, seen=None):
    def execute(command, **kwargs):
        attempt = Path(command[command.index("--output-dir") + 1])
        if seen is not None:
            seen.append(attempt)
        (attempt / "slug").mkdir()
        (attempt / "slug" / "result.json").write_text(
            json.dumps({"position": {"latitude": 49, "longitude": 10}}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(localize.subprocess, "run", execute)


def test_result_on_another_drive_is_kept(setup_localizer, monkeypatch):
    video, out = setup_localizer
    localizer_result(monkeypatch)

    def other_drive(path, start=None):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(localize.os.path, "relpath", other_drive)
    localize.run_localization(str(video), city="City, Country")
    assert read(out)["lat"] == "49"


def test_brackets_in_the_name_still_find_the_result(setup_localizer, monkeypatch, tmp_path):
    video = tmp_path / "Title [abc].mp4"
    video.write_bytes(b"fixture")
    localizer_result(monkeypatch)
    assert localize.run_localization(str(video), city="City, Country")["lat"] == 49


def test_inferred_city_is_not_reported_as_a_failure_first(setup_localizer, monkeypatch):
    video, out = setup_localizer
    localizer_result(monkeypatch)
    monkeypatch.setattr(localize, "_infer_city_from_mapping", lambda *a: "City, Country")
    statuses = []
    real = localize.os.replace
    monkeypatch.setattr(localize.os, "replace", lambda source, target: (statuses.append(
        Path(source).read_text(encoding="utf-8")), real(source, target))[1])
    localize.run_localization(str(video))
    assert not any("city_unknown" in text for text in statuses)


def test_restored_row_is_bound_to_the_analyzed_bytes(setup_localizer, monkeypatch):
    from scripts import restore_localization_from_result_json as restore
    video, out = setup_localizer
    localizer_result(monkeypatch)
    localize.run_localization(str(video), city="City, Country")
    out.write_text("video_name,city,lat,lon,status\nx,City,,,subprocess_failed\n", encoding="utf-8")
    restore.restore(str(out.parent), dry_run=False)
    assert read(out)["source_video_sha256"] == pipeline.file_hash(video)


# legacy rerun and download

def test_archive_leaves_folders_that_cannot_be_rerun(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO / "scripts" / "prepare_legacy_rerun.py", tmp_path / "scripts")
    (tmp_path / "summary_data").mkdir()
    pd.DataFrame([{"video_name": name, "pipeline_version": "legacy_1hz", "city": "C", "duration_seconds": 1}
                  for name in ("A1_aaa", "B1_bbb")]).to_csv(tmp_path / "summary_data" / "all_video_info.csv", index=False)
    pd.DataFrame([{"name": "A1", "video": "aaa", "start_time": 0, "end_time": 1, "downloaded": "", "finished": ""}]
                 ).to_csv(tmp_path / "mapping_one_each.csv", index=False)
    for name in ("A1_aaa", "B1_bbb"):
        (tmp_path / "analysis_results" / name).mkdir(parents=True)
    subprocess.run([sys.executable, str(tmp_path / "scripts" / "prepare_legacy_rerun.py"), "--archive"],
                   check=True, capture_output=True)
    assert [path.name for path in (tmp_path / "analysis_results").iterdir()] == ["B1_bbb"]


def test_rerun_retries_only_the_failed_download(tmp_path, monkeypatch):
    import dataset_download
    monkeypatch.chdir(tmp_path)
    failing, fetched = {"b"}, []

    def fake(command, **kwargs):
        link = command[-1].split("=")[-1]
        if "--get-title" not in command:
            if link in failing:
                raise subprocess.CalledProcessError(1, command)
            fetched.append(link)
            Path(command[command.index("-o") + 1].replace("%(ext)s", "mp4")).write_bytes(link.encode())
        return SimpleNamespace(stdout="title")

    monkeypatch.setattr(dataset_download.subprocess, "run", fake)
    dataset_download.download_city("Ulm", ["a", "b", "c"])
    failing.clear()
    dataset_download.download_city("Ulm", ["a", "b", "c"])
    assert fetched == ["a", "c", "b"]
    saved = pd.read_csv(tmp_path / "videos" / "Ulm" / "Ulm_mapping.csv", encoding="utf-8-sig")
    assert sorted(saved["New_Name"]) == ["Ulm1", "Ulm2", "Ulm3"]


# archive worker

@pytest.fixture(autouse=True)
def no_disk_floor(monkeypatch):
    monkeypatch.setattr(worker, "MIN_FREE_BYTES", 0)

def test_limit_counts_jobs_that_still_need_work(tmp_path, fake_contract):
    args = arguments(tmp_path, [row(), row("Qh1n6VVKgn0", name="Ulm1")])
    args.limit = 1
    for _ in range(3):
        assert worker.run_worker(args, Tools()) == 0
    assert sorted(state["status"] for state in states(args)) == ["complete_review_pending"] * 2


def test_prepare_only_does_not_downgrade_a_finished_job(tmp_path, fake_contract):
    args = arguments(tmp_path)
    assert worker.run_worker(args, Tools()) == 0
    args.prepare_only = True
    assert worker.run_worker(args, Tools()) == 0
    assert states(args)[0]["status"] == "complete_review_pending"


def test_padded_ids_and_short_rows_do_not_crash(tmp_path):
    args = arguments(tmp_path, [row("ULl8s4qydrk ")])
    with args.queue.open("a", encoding="utf-8") as stream:
        stream.write("Qh1n6VVKgn0\n")
    jobs, skipped = worker.select_jobs(args)
    assert [job["video_id"] for job in jobs] == ["ULl8s4qydrk"] and len(skipped) == 1


def test_fractional_bounds_are_passed_exactly(tmp_path, fake_contract):
    args = arguments(tmp_path, [row(start_time="1234.567", end_time="2000.25")])
    assert worker.run_worker(args, Tools()) == 0
    assert states(args)[0]["status"] == "complete_review_pending"


def test_success_clears_the_earlier_error(tmp_path, fake_contract):
    args = arguments(tmp_path)
    assert worker.run_worker(args, Tools(fail_analysis="Ulm2")) == 1
    assert worker.run_worker(args, Tools()) == 0
    assert "error" not in states(args)[0]


# metric policy

def test_standalone_scene_seg_does_not_relabel_a_legacy_crosswalk(tmp_path):
    for name in ("[E7]crosswalk_detection.csv", "[E10]scene_segmentation.csv"):
        (tmp_path / name).write_text("frame_id\n", encoding="utf-8")
    assert quality.metric_validity(tmp_path)["crosswalk_prob"]["status"] == "invalid_legacy"
    header = "mode,model_assets_digest\n"
    (tmp_path / "[A0]provenance.csv").write_text(header + "scene_seg,abc\n", encoding="utf-8")
    assert quality.metric_validity(tmp_path)["crosswalk_prob"]["status"] == "invalid_legacy"
    (tmp_path / "[A0]provenance.csv").write_text(header + "crosswalk,abc\n", encoding="utf-8")
    assert quality.metric_validity(tmp_path)["crosswalk_prob"]["status"] == "experimental"


def test_duplicate_index_labels_do_not_mask_eligible_rows():
    frame = pd.DataFrame([{"eligible_for_comparison": flag, "value": 1,
                           "metric_validity": {"value": {"status": "validated"}}} for flag in (True, False)],
                         index=[0, 0])
    assert quality.apply_metric_policy(frame)["value"].notna().tolist() == [True, False]


@pytest.mark.parametrize("column", ["run_red_light_coverage", "hesitation_n", "look_before_cross_n",
                                    "risky_crossing_coverage", "measured_crossing_speed_n"])
def test_counts_and_coverages_survive_the_policy(tmp_path, column):
    frame = pd.DataFrame([{"eligible_for_comparison": False, column: 3,
                           "metric_validity": quality.metric_validity(tmp_path)}])
    assert quality.apply_metric_policy(frame)[column].tolist() == [3]


def test_event_counts_do_not_depend_on_a_hesitation_rate(tmp_path):
    frame = pd.DataFrame([{"eligible_for_comparison": True, "hesitation_rate": None, "evasive_event_count": 2,
                           "metric_validity": quality.metric_validity(tmp_path)}])
    assert quality.apply_metric_policy(frame, include_experimental=True)["evasive_event_count"].tolist() == [2]
