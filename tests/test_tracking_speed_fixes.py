"""Regression tests for tracking, crossing, speed, waiting, lane and red-light logic."""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import new_track_id_with_imgs as tracking
from modules.crossing_judge import crossing_5part
from modules.pede_around_count import pede_around
from modules.pede_on_lane import pede_on_lane
from modules.run_redlight import run_redlight
from modules.speed import speed_estimation as speed
from modules.waiting_time_pede import waiting_time_pede as waiting

TRACK_COLUMNS = ["frame_id", "timestamp", "track_id", "x1", "y1", "x2", "y2"]


@pytest.fixture
def video_dir(tmp_path, monkeypatch):
    for module in (tracking, crossing_5part, pede_around, pede_on_lane, run_redlight, speed, waiting):
        monkeypatch.setattr(module, "RESULTS_ROOT", str(tmp_path))
    path = tmp_path / "clip_x"
    path.mkdir()
    return path


def write(folder, name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(folder / name, index=False)


def red_light(folder, colors, crossing=(18000, 18300)):
    write(folder, "[C3]crossing_judge.csv", [(1, True, *crossing)],
          ["track_id", "crossed", "started_frame", "ended_frame"])
    write(folder, "[E2]traffic_light.csv",
          [(f, colors.get(f, "None")) for f in range(0, 18601, 30)], ["frame_id", "main_light_color"])
    run_redlight.determine_red_light_violation("clip_x.mp4")
    return pd.read_csv(folder / "[C5]red_light_runner.csv").iloc[0]


def test_stale_green_is_unknown(video_dir):
    row = red_light(video_dir, {0: "green", 18270: "red"})
    assert pd.isna(row["ran_red_light"]) and row["n_light_readings"] == 1


def test_red_light_true_false_unknown(video_dir):
    green = red_light(video_dir, dict.fromkeys(range(17970, 18301, 30), "green"))
    assert green["ran_red_light"] == True
    assert (green["red_start_frame"], green["light_coverage"]) == (18000, 1.0)
    assert red_light(video_dir, dict.fromkeys(range(17970, 18301, 30), "red"))["ran_red_light"] == False
    assert pd.isna(red_light(video_dir, {})["ran_red_light"])
    assert pd.isna(red_light(video_dir, {}, crossing=(None, None))["ran_red_light"])


@pytest.mark.parametrize("fps,interval,expected", [
    (24, 1, (24, 2)), (25, 1, (25, 1)), (29.97, 1, (30, 2)), (30, 1, (30, 2)),
    (50, 1, (50, 2)), (59.94, 1, (60, 4)), (60, 1, (60, 4)),
    (25, .5, (13, 1)), (30, .5, (15, 1)), (25, 2, (50, 2)), (50, 2, (100, 2))])
def test_sampling_cadence(fps, interval, expected):
    assert tracking.sampling_cadence(fps, interval) == expected


class _Tensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def __iter__(self):
        return (_Tensor(value) for value in self.values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Boxes:
    xyxy = _Tensor([[10, 10, 20, 40]])
    id = _Tensor([1])

    def __len__(self):
        return 1


class _Model:
    def __init__(self, *_):
        self.device = "cpu"

    def to(self, _):
        pass

    def track(self, frame, **kwargs):
        assert kwargs["iou"] == 0.7 and kwargs["max_det"] == 300
        return [SimpleNamespace(boxes=_Boxes())]


def test_tracking_grid_and_non_ascii_crops(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(tracking, "YOLO", _Model)
    monkeypatch.setattr("modules.provenance.record_model_reference", lambda *a, **k: None)
    video = tmp_path / "Zürich1_x.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for _ in range(80):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    tracking.ultralytics_pedestrian_tracking_with_imgsave(str(video))
    out = tmp_path / "Zürich1_x"
    assert pd.read_csv(out / "[B1]tracked_pedestrians.csv")["frame_id"].tolist() == [25, 50, 75]
    assert (out / "pedestrian_img" / "id_1" / "frame_25.png").read_bytes().startswith(b"\x89PNG")


def judge(folder, polygons):
    xs = [100] * 10 + [300, 500, 700] + [900] * 7
    write(folder, "[B1]tracked_pedestrians.csv",
          [(30 * (i + 1), i + 1, 1, x - 10, 100, x + 10, 160) for i, x in enumerate(xs)], TRACK_COLUMNS)
    write(folder, "[B0]video_meta.csv", [(30, 1000)], ["fps", "width"])
    write(folder, "[E9]sidewalk_detection.csv",
          [(30 * (i + 1), p) for i, p in enumerate(polygons)], ["frame_id", "polygons"])
    crossing_5part.detect_crossing("clip_x.mp4")
    return pd.read_csv(folder / "[C3]crossing_judge.csv").iloc[0]


def test_frames_without_sidewalk_are_not_off_the_sidewalk(video_dir):
    row = judge(video_dir, [""] * 20)
    assert (row["started_frame"], row["ended_frame"]) == (300, 420)
    on_walk = "0,0;1000,0;1000,300;0,300"
    assert not judge(video_dir, [on_walk] + [""] * 19)["crossed"]


def standing(tracks, start, frames=75, fps=30, growth=0.0):
    rows = []
    for k in range(frames):
        f = start + 2 * (k + 1)
        z = 1 + growth * (2 * k / fps)
        for tid, x in tracks:
            cx, foot = 640 + (x - 640) * z, 300 + 100 * z
            rows.append((f, f / fps, tid, int(cx - 20 * z), int(foot - 100 * z), int(cx + 20 * z), int(foot)))
    return rows


def speeds(folder):
    speed.run_speed_estimation("clip_x.mp4", mapping_csv=None)
    return pd.read_csv(folder / "[S1]pedestrian_speed.csv")


def test_old_static_anchor_does_not_count(video_dir):
    rows = standing([(1, 200), (2, 400), (3, 600)], 0) + standing([(10, 800), (11, 900)], 1800, growth=.15)
    write(video_dir, "[B2]dense_tracks.csv", rows, TRACK_COLUMNS)
    out = speeds(video_dir)
    assert not out[out["track_id"] >= 10]["reliable"].any()


def test_failed_ego_step_is_unknown(video_dir):
    write(video_dir, "[B2]dense_tracks.csv", standing([(1, 200)], 0), TRACK_COLUMNS)
    write(video_dir, "[B3]ego_motion.csv", [(f, f / 30, 0, 0, 0, 0) for f in range(2, 160, 2)],
          ["frame_id", "timestamp", "cam_x", "cam_y", "step_px", "n_bg_points"])
    assert speeds(video_dir).empty


def jittery(seconds, walk_after=None, miss=0.0, sigma=0.5, height=60):
    rng = np.random.default_rng(1)
    rows = []
    for f in range(4, seconds * 60 + 1, 4):
        if rng.random() < miss:
            continue
        x = 300 + max(0, f / 60 - (walk_after or seconds)) * 1.4 * height / 1.7
        e = rng.normal(0, sigma, 4)
        rows.append((f, round(f / 60, 3), 1, int(x + e[0]), int(400 - height + e[1]),
                     int(x + 24 + e[2]), int(400 + e[3])))
    return rows


def test_waiting_survives_jitter_and_missed_frames(video_dir):
    write(video_dir, "[B2]dense_tracks.csv", jittery(20, miss=.1), TRACK_COLUMNS)
    waiting.run_waiting_time_analysis("clip_x.mp4", mapping_csv=None)
    assert pd.read_csv(video_dir / "[P3]waiting_time.csv")["waiting_time"].sum() > 18


def test_decision_delay_survives_jitter(video_dir):
    write(video_dir, "[B2]dense_tracks.csv", jittery(16, walk_after=10), TRACK_COLUMNS)
    write(video_dir, "[C3]crossing_judge.csv", [(1, True, 600, 960)],
          ["track_id", "crossed", "started_frame", "ended_frame"])
    assert speeds(video_dir)["decision_delay_s"].iloc[0] > 9


def test_height_prior_uses_shared_city_join(tmp_path):
    write(tmp_path, "mapping.csv", [("Kuala Lumpur", "Malaysia", 163.1)], ["city", "country", "avg_height"])
    assert speed._resolve_assumed_height_m("KualaLumpur1_abc", str(tmp_path / "mapping.csv"))[0] == 1.631


def test_rolling_median_matches_loop():
    values = np.random.default_rng(0).normal(size=200)
    values[50] = np.nan
    for width in (3, 4, 5, 15):
        half = width // 2
        expected = values.copy()
        for i in range(half, len(values) - half):
            expected[i] = np.median(values[i - half:i + half + 1])
        np.testing.assert_array_equal(speed._rolling_median(values, width), expected)


def test_one_sided_lane_row_has_no_polygon(video_dir):
    write(video_dir, "[B1]tracked_pedestrians.csv", [(30, 1, 1, 190, 200, 210, 300)], TRACK_COLUMNS)
    write(video_dir, "[V5]lane_detection.csv", [(30, -49, 720, 555, 432, 0, 0, 0, 0)],
          ["frame", "left_x1", "left_y1", "left_x2", "left_y2",
           "right_x1", "right_y1", "right_x2", "right_y2"])
    pede_on_lane.pedestrian_on_lane("clip_x.mp4")
    assert not pd.read_csv(video_dir / "[C8]pedestrian_on_lane.csv")["entered_lane"].any()


def test_companion_count_is_the_unrounded_mean(video_dir):
    rows = [(f, f, 1, 100, 100, 140, 300) for f in (1, 2, 3, 4)] + [(1, 1, 2, 150, 100, 190, 300)]
    write(video_dir, "[B1]tracked_pedestrians.csv", rows, TRACK_COLUMNS)
    write(video_dir, "[C3]crossing_judge.csv", [(1, True, 1, 4), (2, True, None, None)],
          ["track_id", "crossed", "started_frame", "ended_frame"])
    pede_around.calculate_nearby_count("clip_x.mp4")
    out = pd.read_csv(video_dir / "[C10]nearby_count.csv")
    assert out["nearby_all"].iloc[0] == 0.25 and pd.isna(out["nearby_all"].iloc[1])
