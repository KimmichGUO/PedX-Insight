"""The kinematic modules against a pinhole camera with known positions, sizes and speeds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.ground_plane import (
    DEFAULT_HFOV_DEG,
    GroundPlane,
    fit_ped_height_plane,
    frame_size,
    height_jitter,
    smooth_row,
)
from modules.insights import pet_conflicts, social_groups, vehicle_speed
from modules.speed import speed_estimation
from modules.waiting_time_pede import waiting_time_pede

WIDTH, HEIGHT, CAMERA_HEIGHT_M, FPS = 1280, 720, 1.6, 15.0
FOCAL_PX = WIDTH / 2 / np.tan(np.radians(DEFAULT_HFOV_DEG) / 2)
VIDEO = "City_abc.mp4"
WALK, DRIVE = 1.4, 9.0
DIRECTIONS = {"sideways": (1.0, 0.0), "in depth": (0.0, -1.0), "diagonal": (0.7071, -0.7071)}


def project(right, forward, up=0.0, pitch=0.0):
    """Image point of a road position; `pitch` in degrees looks down."""
    p, down = np.radians(pitch), CAMERA_HEIGHT_M - up
    depth = forward * np.cos(p) + down * np.sin(p)
    return (WIDTH / 2 + FOCAL_PX * right / depth,
            HEIGHT / 2 + FOCAL_PX * (down * np.cos(p) - forward * np.sin(p)) / depth)


def track(track_id, t, right, forward, height=1.7, width=0.5, pitch=0.0):
    """Dense boxes of an upright object, with whole pixels like the real detector output."""
    right, forward = np.broadcast_arrays(right, forward, t)[:2]
    x, y = project(right, forward, pitch=pitch)
    _, top = project(right, forward, height, pitch)
    half = width / 2 * (project(right + 1, forward, pitch=pitch)[0] - x)
    return pd.DataFrame({
        "frame_id": np.rint(t * FPS).astype(int) + 1, "timestamp": t.round(3), "track_id": track_id,
        "vtype": "car", "x1": np.rint(x - half).astype(int), "y1": np.rint(top).astype(int),
        "x2": np.rint(x + half).astype(int), "y2": np.rint(y).astype(int)})


def crowd(t, pitch=0.0, n=12):
    """People who stand at different distances: the calibration of the video."""
    return [track(100 + i, t, (-1) ** i * (4 + i % 3), 8.0 + 1.5 * i, pitch=pitch) for i in range(n)]


@pytest.fixture
def video(tmp_path, monkeypatch):
    for module in (speed_estimation, waiting_time_pede, vehicle_speed, pet_conflicts, social_groups):
        monkeypatch.setattr(module, "RESULTS_ROOT", str(tmp_path))
    folder = tmp_path / "City_abc"
    folder.mkdir()
    pd.DataFrame([{"fps": FPS, "width": WIDTH, "height": HEIGHT}]).to_csv(
        folder / "[B0]video_meta.csv", index=False)

    def write(pedestrians, vehicles=(), crossing=None):
        pd.concat(pedestrians).to_csv(folder / "[B2]dense_tracks.csv", index=False)
        if len(vehicles):
            pd.concat(vehicles).to_csv(folder / "[V7]vehicle_tracks.csv", index=False)
        pd.DataFrame([crossing] if crossing else [],
                     columns=["track_id", "crossed", "started_frame", "ended_frame"]).to_csv(
            folder / "[C3]crossing_judge.csv", index=False)
        return folder
    return write


@pytest.mark.parametrize("pitch", [0, 10, 40])
def test_positions_are_exact_at_any_pitch(pitch):
    p = np.radians(pitch)
    a = np.cos(p) / CAMERA_HEIGHT_M
    plane = GroundPlane(a, FOCAL_PX * np.sin(p) / CAMERA_HEIGHT_M - a * HEIGHT / 2, (WIDTH, HEIGHT))
    right, forward = np.array([-3.0, 0.0, 2.0, 5.0]), np.array([3.0, 6.0, 12.0, 25.0])
    x, y = plane.to_ground(*project(right, forward, pitch=pitch))
    assert np.allclose(x, right)
    assert np.allclose(np.diff(y), -np.diff(forward))
    rows = project(right, forward, pitch=pitch)[1]
    assert np.allclose(plane.to_row(y), rows)
    step = 1e-3
    assert np.allclose(plane.depth_m_per_px(rows) * step,
                       plane.to_ground(0, rows + step)[1] - y, rtol=1e-3)


def test_view_from_above_and_above_the_horizon():
    plane = GroundPlane(0.0, 20.0)
    x, y = plane.to_ground([0, 20], [100, 160])
    assert np.allclose(np.diff(x), 1.0) and np.allclose(np.diff(y), 3.0)
    assert np.isnan(GroundPlane(0.6, -216.0).to_ground(640, 300)).all()


def test_path_follows_a_person_while_the_camera_pans_far():
    """A drift of the cumulative camera position of 20,000 px must not matter."""
    plane = GroundPlane(1 / 1.6, -225.0)
    t = np.arange(0, 6, 1 / FPS)
    x, y = project(-3 + 1.2 * t, 14 - 0.8 * t)
    pan = 20000 + 2.0 * t
    gx, gy, known = plane.path(x + pan - pan[0], y, x - pan[0], y)
    assert known.all()
    assert np.hypot(gx[-1], gy[-1]) / t[-1] == pytest.approx(np.hypot(1.2, 0.8), rel=0.03)


def test_smooth_row_keeps_lines_and_removes_jitter():
    t = np.arange(0, 5, 1 / FPS)
    assert np.allclose(smooth_row(t, 300 + 7 * t), 300 + 7 * t)
    noisy = 300 + np.random.default_rng(0).normal(0, 1, t.size)
    assert np.std(smooth_row(t, noisy)) < 0.4
    assert np.array_equal(smooth_row(np.arange(4.0), [1, 5, 2, 8]), [1, 5, 2, 8])     # 1 Hz tracks


def test_frame_size_without_video_meta(tmp_path):
    assert frame_size(tmp_path, pd.DataFrame({"x2": [900], "y2": [700]})) == (1280, 720)
    assert frame_size(tmp_path, pd.DataFrame({"x2": [1800], "y2": [700]})) == (1920, 1080)


def test_growing_boxes_are_perspective_and_shrunken_boxes_are_occlusion():
    t = np.arange(0, 14, 1 / FPS)
    toward = pd.concat([track(i, t, i / 4 - 1.5, 24 + i - WALK * t) for i in range(12)])
    one = toward[toward["track_id"] == 0]
    h, w = one["y2"] - one["y1"], one["x2"] - one["x1"]
    assert np.std(h) / np.mean(h) > 0.35 and height_jitter(h, w) < 0.05
    occluded = np.where(t > 5, 60.0, 170.0)
    assert height_jitter(occluded, np.full(t.size, 50.0)) > 0.35
    a, b, n = fit_ped_height_plane(toward)
    assert n == 12 and 1 / a == pytest.approx(CAMERA_HEIGHT_M, rel=0.05)


@pytest.mark.parametrize("pitch", [0, 10])
@pytest.mark.parametrize("people", [12, 0], ids=["fitted plane", "default camera height"])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_walking_speed_is_the_same_in_every_direction(video, direction, people, pitch):
    t = np.arange(0, 6, 1 / FPS)
    dx, dy = DIRECTIONS[direction]
    walker = track(1, t, -3 * dx + WALK * dx * t, 14 + WALK * dy * t, pitch=pitch)
    folder = video([walker, *crowd(t, pitch, people)], crossing=(1, True, 16, 76))
    speed_estimation.run_speed_estimation(VIDEO, mapping_csv=None)
    row = pd.read_csv(folder / "[S1]pedestrian_speed.csv").set_index("track_id").loc[1]
    assert row["crossing_speed_mps"] == pytest.approx(WALK, rel=0.12)
    assert row["net_speed_mps"] == pytest.approx(WALK, rel=0.12)
    assert row["walking_speed_mps"] == pytest.approx(WALK, rel=0.15)
    assert row["depth_frac"] == pytest.approx(abs(dy) / (abs(dx) + abs(dy)), abs=0.06)

    waiting_time_pede.run_waiting_time_analysis(VIDEO, mapping_csv=None)
    waited = pd.read_csv(folder / "[P3]waiting_time.csv")["track_id"].tolist()
    assert 1 not in waited and len(waited) == people


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_vehicle_speed_is_the_same_in_every_direction(video, direction):
    t = np.arange(0, 3, 1 / FPS)
    dx, dy = DIRECTIONS[direction]
    car = track(7, t, -13 * dx + DRIVE * dx * t, 34 + DRIVE * dy * t, height=1.5, width=1.8)
    folder = video(crowd(t), [car])
    vehicle_speed.run_vehicle_speed(VIDEO, mapping_csv=None)
    row = pd.read_csv(folder / "[V8]vehicle_speed.csv").iloc[0]
    assert row["scale_source"] == "ped_height_plane" and row["reliable"]
    assert row["median_speed_mps"] == pytest.approx(DRIVE, rel=0.1)


def test_pet_ignores_a_vehicle_that_stays_metres_behind(video):
    """The pedestrian crosses at 15 m. The first car passes the same spot 2 s later, the
    second one crosses 4 m further back at the same moment and never shares the ground."""
    t = np.arange(0, 6, 1 / FPS)
    walker = track(1, t, -4 + WALK * t, 15.0)
    at_centre = 4 / WALK
    later = t + 2
    car = track(7, later, 0.0, 15 + DRIVE * (at_centre + 2 - later), height=1.5, width=1.8)
    behind = track(8, t, 0.5 + DRIVE * (t - at_centre), 19.0, height=1.5, width=1.8)
    folder = video([walker, *crowd(t)], [car[car["y2"] < HEIGHT], behind], crossing=(1, True, 1, 90))
    pet_conflicts.run_pet_conflicts(VIDEO, mapping_csv=None)
    out = pd.read_csv(folder / "[I1]pet_conflicts.csv").set_index("veh_track_id")
    assert list(out.index) == [7]
    # The pedestrian needs 1 / WALK = 0.7 s to leave the shared 1 m cell.
    assert 2.0 - 1 / WALK - 0.2 < out.loc[7, "min_pet_s"] < 2.0
    assert out.loc[7, "first_agent"] == "ped"


def test_groups_need_the_same_distance_from_the_camera(video):
    """1 and 2 walk side by side. 3 walks 5 m behind them, less than a metre away in the image."""
    t = np.arange(0, 6, 1 / FPS)
    folder = video([track(1, t, -4 + WALK * t, 14.0), track(2, t, -4.8 + WALK * t, 14.0),
                    track(3, t, -5 + WALK * t, 19.0), *crowd(t)])
    social_groups.run_social_groups(VIDEO, mapping_csv=None)
    groups = pd.read_csv(folder / "[I2]pedestrian_groups.csv")
    assert sorted(groups["track_id"]) == [1, 2]
    assert groups["mean_gap_m"].iloc[0] == pytest.approx(0.8, abs=0.1)
