"""Regression tests for the [P10]-[P12], [I1], [V8], [V11] and summary modules."""

import math
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

import modules.crossed_pede_info.crossed_info as crossed_info
import modules.crossed_pede_info.env_info as env_info
import modules.insights.headway_stats as headway
import modules.insights.micro_events as micro
import modules.insights.pet_conflicts as pet
import modules.insights.pose_behavior as pose
import modules.insights.signal_timing as signal
import modules.insights.vehicle_speed as vehicle
import modules.summary.video_info as video_info

NAME = "City_abc"
VIDEO = NAME + ".mp4"


def _folder(tmp_path, monkeypatch, module, files):
    monkeypatch.setattr(module, "RESULTS_ROOT", str(tmp_path))
    folder = tmp_path / NAME
    folder.mkdir(exist_ok=True)
    for name, data in files.items():
        pd.DataFrame(data).to_csv(folder / name, index=False)
    return folder


def _boxes(frames, track_id=1, speed_px=4.0, fps=30.0):
    f = np.asarray(frames)
    return pd.DataFrame({"frame_id": f, "timestamp": f / fps, "track_id": track_id,
                         "x1": 100 + speed_px * f, "y1": 100, "x2": 150 + speed_px * f,
                         "y2": 270, "vtype": "car"})


def _ego(frames, moving):
    return pd.DataFrame({"frame_id": frames, "timestamp": np.asarray(frames) / 30.0,
                         "cam_x": 0.0, "cam_y": 0.0,
                         "step_px": [50.0 if f in moving else 0.0 for f in frames],
                         "n_bg_points": 100})


def test_micro_events_drop_steps_while_camera_moves(tmp_path, monkeypatch):
    frames = list(range(1, 121, 2))
    folder = _folder(tmp_path, monkeypatch, micro, {
        "[B2]dense_tracks.csv": _boxes(frames),
        "[B3]ego_motion.csv": _ego(frames, set(range(61, 121))),
        "[C3]crossing_judge.csv": [{"track_id": 1, "crossed": True,
                                    "started_frame": 1, "ended_frame": 119}],
    })
    micro.run_micro_events(VIDEO, mapping_csv=None)
    row = pd.read_csv(folder / "[P11]micro_events.csv").iloc[0]
    assert bool(row["crossed"])
    assert 0 < row["n_usable_steps"] < 35


def test_hesitation_rates_are_over_usable_crossers(tmp_path):
    pd.DataFrame({"crossed": [True, True, True, False], "n_usable_steps": [50, 50, 0, 0],
                  "n_midcross_stops": [1, 0, 0, 0], "n_aborted_starts": [0, 0, 0, 0],
                  "n_evasive_events": 0}).to_csv(tmp_path / "[P11]micro_events.csv", index=False)
    out = video_info._insight_rollup(tmp_path)
    assert out["hesitation_n"] == 2
    assert out["hesitation_rate"] == 0.5
    assert out["aborted_start_rate"] == 0.0


def test_headway_rows_and_rollup(tmp_path):
    events = pd.DataFrame(
        [{"time_s": 2.0 * i, "direction": 1, "axis": "y", "cx": 100 + 800 * (i % 2)}
         for i in range(40)]
        + [{"time_s": 2.0 * i + 0.5, "direction": 1, "axis": "x", "cx": 500}
           for i in range(40)])
    rows = headway.headway_stats(events, frame_width=1000, duration_s=600.0)
    keys = {(r["axis"], r["lane_half"]) for r in rows}
    assert keys == {("x", "all"), ("y", "all"), ("y", "left"), ("y", "right")}
    pd.DataFrame(rows).to_csv(tmp_path / "[V11]headway_stats.csv", index=False)
    out = video_info._insight_rollup(tmp_path)
    assert out["vehicle_flow_per_min"] == 8.0
    assert out["mean_headway_s"] == 2.0


def test_look_without_pre_window_is_unobserved(tmp_path):
    n = 60
    stats = pose.compute_track_metrics(np.arange(n) / 15.0 + 10, np.zeros((n, 17, 2)),
                                       np.ones((n, 17)), np.full(n, 200.0), (5.0, 20.0))
    assert stats["looked_left"] is None and stats["looked_right"] is None
    assert stats["n_head_turns"] is None and stats["n_pre_frames"] == 0
    rows = pd.DataFrame({"looked_left": [True, None], "looked_right": [False, None],
                         "reliable": True, "n_pre_frames": [40, 0]})
    rows.to_csv(tmp_path / "[P12]pose_behavior.csv", index=False)
    out = video_info._insight_rollup(tmp_path)
    assert (out["look_before_cross_n"], out["look_before_cross_frac"]) == (1, 1.0)
    # Older files wrote False for unobserved tracks and cannot be told apart.
    rows.drop(columns="n_pre_frames").to_csv(tmp_path / "[P12]pose_behavior.csv", index=False)
    assert "look_before_cross_frac" not in video_info._insight_rollup(tmp_path)


def test_signal_green_is_not_carried_over_unobserved_time():
    e2 = pd.DataFrame({"frame_id": [30 * i for i in range(60)],
                       "main_light_color": ["green"] * 5 + ["None"] * 50 + ["red"] * 5})
    c3 = pd.DataFrame([{"track_id": 1, "crossed": True,
                        "started_frame": 600, "ended_frame": 900}])
    row = signal.compute_signal_timing_rows(c3, e2, 30.0)[0]
    assert math.isnan(row["red_exposure_s"]) and row["light_coverage"] == 0
    assert row["n_transitions_in_video"] == 0


def _stats(tmp_path, monkeypatch, files):
    folder = _folder(tmp_path, monkeypatch, video_info, files)
    video_info.generate_video_env_stats(str(tmp_path / VIDEO))
    out = pd.read_csv(folder / "[A1]video_info.csv")
    return dict(zip(out["metric"], out["value"]))


def test_header_only_inputs_count_zero_and_top3_needs_a_sighting(tmp_path, monkeypatch):
    out = _stats(tmp_path, monkeypatch, {
        "[B1]tracked_pedestrians.csv": pd.DataFrame(columns=["frame_id", "track_id"]),
        "[C5]red_light_runner.csv": pd.DataFrame(columns=["track_id", "ran_red_light"]),
        "[I2]pedestrian_groups.csv": pd.DataFrame(columns=["group_id", "track_id"]),
        "[V6]vehicle_count.csv": {"Vehicle_Type": ["car", "ambulance", "Total"],
                                  "Count": [2, 0, 2]},
    })
    for metric in ("total_pedestrians", "total_crossed_pedestrians", "n_social_groups"):
        assert float(out[metric]) == 0, metric
    assert out["top3_vehicles"] == "['car']"
    assert pd.isna(out["run_red_light_ratio"])


def test_run_red_light_ratio_uses_determined_crossings(tmp_path, monkeypatch):
    out = _stats(tmp_path, monkeypatch, {"[C5]red_light_runner.csv": {
        "track_id": [1, 2, 3, 4], "ran_red_light": [True, False, None, None],
        "light_coverage": [1.0, 1.0, 0.0, 0.0]}})
    assert float(out["run_red_light_ratio"]) == 0.5
    assert float(out["run_red_light_coverage"]) == 0.5
    assert float(out["total_crossed_pedestrians"]) == 4


def test_env_info_signs_labels_and_empty_windows(tmp_path, monkeypatch):
    folder = _folder(tmp_path, monkeypatch, env_info, {
        "[C3]crossing_judge.csv": {"track_id": [1, 2], "crossed": True,
                                   "started_frame": [0, 500], "ended_frame": [10, 510]},
        "[E3]traffic_sign.csv": {"frame_id": [0], "sign_classes_1": ["ip"],
                                 "sign_classes_2": [None]},
        "[E6]daytime.csv": {"frame_id": [0], "daytime_label": [None]},
        "[V1]vehicle_type.csv": {"frame_id": [0], "car": [1], "total": [1]},
    })
    env_info.merge_env_info(VIDEO)
    out = pd.read_csv(folder / "[C9]crossing_env_info.csv")
    assert list(out["crossing_sign"]) == [1, -1]
    assert list(out["avg_vehicle_total"]) == [1, -1]
    assert out["daytime"].iloc[0] == "Unknown"


def test_crossed_info_keeps_unobserved_as_na(tmp_path, monkeypatch):
    folder = _folder(tmp_path, monkeypatch, crossed_info, {
        "[C3]crossing_judge.csv": {"track_id": [1], "crossed": [True]},
        "[C5]red_light_runner.csv": {"track_id": [1], "ran_red_light": [None]},
        "[S1]pedestrian_speed.csv": {"track_id": [1], "crossing_speed_mps": [1.2],
                                     "reliable": [False], "depth_frac": [0.4]},
    })
    crossed_info.extract_pedestrian_info(VIDEO)
    row = pd.read_csv(folder / "[C7]crossing_pe_info.csv").iloc[0]
    assert pd.isna(row["run_red_light"]) and pd.isna(row["backpack"]) and pd.isna(row["vest"])
    assert not row["speed_reliable"] and row["speed_depth_frac"] == 0.4


def test_unanalysed_samples_are_not_counted_as_absent(tmp_path, monkeypatch):
    cracks = {"Longitudinal Crack": [1, None, None], "Transverse Crack": [0, None, None],
              "Alligator Crack": [0, None, None], "Potholes": [0, None, None]}
    folder = _folder(tmp_path, monkeypatch, env_info, {
        "[C3]crossing_judge.csv": {"track_id": [1, 2], "crossed": True,
                                   "started_frame": [0, 30], "ended_frame": [10, 60]},
        "[E4]road_condition.csv": {"frame_id": [0, 30, 60], **cracks},
        "[E5]road_width.csv": {"Frame Index": [0], "Road Width (m)": [None]},
    })
    env_info.merge_env_info(VIDEO)
    env = pd.read_csv(folder / "[C9]crossing_env_info.csv", dtype=str)
    assert list(env["crack"]) == ["1", "-1"] and list(env["potholes"]) == ["0", "-1"]
    assert (pd.to_numeric(env["avg_road_width"]) == -1).all()

    samples = pd.DataFrame({"backpack": [1, None, None], "umbrella": [0, None, None],
                            "handbag": [None, None, None]})
    flags = crossed_info._seen_share_flags(samples, ["backpack", "umbrella", "handbag"])
    assert flags == {"backpack": 1, "umbrella": 0, "handbag": "None"}

    monkeypatch.setattr(video_info, "RESULTS_ROOT", str(tmp_path))
    video_info.generate_video_env_stats(VIDEO)
    summary = pd.read_csv(folder / "[A1]video_info.csv", header=None, index_col=0)[1]
    assert float(summary["Crack_prob"]) == 1.0 and float(summary["Potholes_prob"]) == 0.0


def test_pet_compares_both_agents_in_metres_on_one_plane(tmp_path, monkeypatch):
    frames = list(range(1, 91, 3))
    _folder(tmp_path, monkeypatch, pet, {
        "[B2]dense_tracks.csv": _boxes(frames),
        "[V7]vehicle_tracks.csv": _boxes(frames, track_id=2),
        "[C3]crossing_judge.csv": {"track_id": [1], "crossed": True,
                                   "started_frame": [1], "ended_frame": [88]},
        "[S2]scale_calibration.csv": {"a": [0.5], "b": [-35.0], "quality": ["good"]},
    })
    seen = []
    monkeypatch.setattr(pet, "pet_from_tracks",
                        lambda ped, veh, scale_fn, **kw: seen.append((ped, veh, scale_fn)) or [])
    pet.run_pet_conflicts(VIDEO, mapping_csv=None)
    ped, veh, cell = seen[0]
    assert cell(0.0) == cell(1000.0) == 1.0
    assert np.allclose(ped[["x", "y"]], veh[["x", "y"]])     # same boxes, same positions
    assert np.allclose(np.diff(ped["x"]), np.diff(_boxes(frames)["x1"][:len(ped)]) / 100.0)


def test_vehicle_step_uses_camera_state_of_its_own_interval():
    frames = list(range(1, 41))
    rows = vehicle.compute_vehicle_speeds(
        _boxes(frames), ego_df=_ego(frames, set(range(21, 41))), lane_scale_px_per_m=100.0,
        smooth_window=1)
    # Steps ending at frames 2..20 are still; the step ending at 21 is not.
    assert rows[0]["n_valid_steps"] == 19


def test_pose_pairs_video_position_with_next_frame_id(tmp_path, monkeypatch):
    _folder(tmp_path, monkeypatch, pose, {
        "[C3]crossing_judge.csv": {"track_id": [1], "crossed": True,
                                   "started_frame": [1], "ended_frame": [20]},
        "[B2]dense_tracks.csv": _boxes(range(1, 21), speed_px=0),
    })
    video = tmp_path / VIDEO
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 320))
    for _ in range(20):
        writer.write(np.zeros((320, 320, 3), np.uint8))
    writer.release()

    class Array:
        def __init__(self, value):
            self.value = value

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    class Boxes:
        xyxy = Array(np.array([[100.0, 100, 150, 270]]))

        def __len__(self):
            return 1

    kwargs, times = {}, []

    def predict(img, **kw):
        kwargs.update(kw)
        keypoints = SimpleNamespace(xy=Array(np.zeros((1, 17, 2))),
                                    conf=Array(np.ones((1, 17))))
        return [SimpleNamespace(boxes=Boxes(), keypoints=keypoints)]

    def metrics(t, *args, **kw):
        times.extend(t)
        return {}

    monkeypatch.setitem(sys.modules, "ultralytics",
                        SimpleNamespace(YOLO=lambda _: SimpleNamespace(predict=predict)))
    monkeypatch.setattr(pose, "compute_track_metrics", metrics)
    pose.run_pose_behavior(str(video))
    assert times[0] == 1 / 30
    assert (kwargs["iou"], kwargs["max_det"]) == (0.7, 300)
