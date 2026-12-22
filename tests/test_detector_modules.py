"""Regression tests for the detector modules, with fake captures and fake models."""

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import ultralytics
from ultralytics.engine.results import Boxes

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


class FakeCapture:
    """`n` uniform frames. `bad` positions are grabbed but cannot be decoded."""

    def __init__(self, n=50, fps=25, level=120, bad=(), opened=True):
        self.n, self.fps, self.level, self.bad, self.opened = n, fps, level, set(bad), opened
        self.pos = 0
        self.grabs = 0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: self.n,
                cv2.CAP_PROP_FRAME_WIDTH: 320, cv2.CAP_PROP_FRAME_HEIGHT: 240}.get(prop, 0)

    def set(self, prop, value):
        self.pos = int(value)

    def grab(self):
        self.grabs += 1
        assert self.grabs < 1000, "the read loop does not advance"
        if not self.opened or self.pos >= self.n:
            return False
        self.pos += 1
        return True

    def retrieve(self):
        if self.pos - 1 in self.bad:
            return False, None
        return True, np.full((240, 320, 3), self.level, np.uint8)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        pass


def fake_yolo(rows, names):
    """A YOLO stand-in that returns the same (x1, y1, x2, y2, conf, cls) rows for any image."""
    boxes = Boxes(torch.tensor(rows, dtype=torch.float32).reshape(-1, 6), (240, 320))
    result = SimpleNamespace(boxes=boxes, probs=None)

    class Model:
        def __init__(self, *args, **kwargs):
            self.names = names
            self.model = SimpleNamespace(names=names)

        def to(self, device):
            return self

        def __call__(self, *args, **kwargs):
            return [result]

        predict = __call__

    return Model


def use_capture(monkeypatch, **kwargs):
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: FakeCapture(**kwargs))


def tracks(path, frame_ids):
    pd.DataFrame([{"frame_id": f, "track_id": i, "x1": 10, "y1": 10, "x2": 110, "y2": 210}
                  for i, f in enumerate(frame_ids, 1)]).to_csv(path, index=False)
    return str(path)


DETECTOR_FILES = [
    "accident/accident", "belongings/belongings", "clothing/clothing", "phone/phone",
    "count_vehicle/count_vehicle", "count_vehicle/count_vehicle_when_crossing",
    "crosswalk/crosswalk", "lane_detection/lane_detection", "road_condition/road_condition",
    "traffic_light/traffic_light", "traffic_sign/traffic_sign", "type_vehicle/type_vehicle",
    "weather/weather",
]


@pytest.mark.parametrize("name", DETECTOR_FILES)
def test_every_inference_call_pins_nms(name):
    tree = ast.parse((REPO / "modules" / f"{name}.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node.func) in {"model", "model_asia", "model_new",
                                            "model.predict", "model.track"}]
    assert calls
    for call in calls:
        unpacked = [ast.unparse(k.value) for k in call.keywords if k.arg is None]
        assert "NMS" in unpacked, ast.unparse(call)
        assert "half" not in [k.arg for k in call.keywords], ast.unparse(call)


@pytest.mark.parametrize("module, function, column", [
    ("belongings", "run_belongings_detection", "backpack"),
    ("clothing", "run_clothing_detection", "short_sleeved_shirt"),
])
def test_tracked_frames_off_the_nominal_grid_are_used(tmp_path, monkeypatch, module, function,
                                                      column):
    """25 fps video with [B1] at step 24. Frame 72 lies beyond the video."""
    mod = __import__(f"modules.{module}.{module}", fromlist=[function])
    cls = 24 if module == "belongings" else 0
    monkeypatch.setattr(mod, "YOLO", fake_yolo([[10, 10, 90, 190, 0.9, cls]], {cls: column}))
    use_capture(monkeypatch, n=60)
    out = tmp_path / "out.csv"
    getattr(mod, function)("v.mp4", tracking_csv_path=tracks(tmp_path / "b1.csv", [24, 48, 72]),
                           output_csv_path=str(out))
    result = pd.read_csv(out).sort_values("track_id")
    assert result["track_id"].tolist() == [1, 2, 3]
    assert result[column].iloc[:2].tolist() == [1, 1]
    assert pd.isna(result[column].iloc[2]), "an undecoded frame is unknown, not 0"


def test_daytime_city_lookup_and_missing_latitude():
    from modules.daynight import daytime
    assert daytime._solar_noon_elevation("Ulm1_abc") is None
    spaced = daytime._solar_noon_elevation("New York_abc")
    assert spaced is not None
    assert daytime._solar_noon_elevation("NewYork1_abc") == spaced


def run_daytime(tmp_path, monkeypatch, name, **capture):
    from modules.daynight import daytime
    use_capture(monkeypatch, **capture)
    out = tmp_path / "day.csv"
    daytime.run_daytime_detection(str(tmp_path / f"{name}.mp4"), output_csv_path=str(out))
    return pd.read_csv(out)


def test_daytime_bright_video_without_latitude_is_day(tmp_path, monkeypatch):
    result = run_daytime(tmp_path, monkeypatch, "Ulm1_abc", level=230)
    assert set(result["daytime_label"]) == {"Day"}


def test_daytime_ignores_the_file_time(tmp_path, monkeypatch):
    video = tmp_path / "Berlin1_abc.mp4"
    video.write_bytes(b"x")
    elevations = []
    for stamp in (961_000_000, 977_000_000):     # June and December
        os.utime(video, (stamp, stamp))
        result = run_daytime(tmp_path, monkeypatch, "Berlin1_abc")
        elevations.append(result["solar_noon_elev_deg"].iloc[0])
    assert elevations[0] == elevations[1]


def test_daytime_undecodable_samples_are_blank(tmp_path, monkeypatch):
    result = run_daytime(tmp_path, monkeypatch, "Berlin1_abc", bad=range(50))
    assert len(result) == 50 and result["daytime_label"].isna().all()


@pytest.mark.parametrize("capture", [{"bad": {0}}, {"fps": 0}, {"opened": False}])
def test_lane_detection_always_writes_a_csv(tmp_path, monkeypatch, capture):
    from modules.lane_detection import lane_detection
    monkeypatch.setattr(ultralytics, "YOLO", fake_yolo([], {}))
    use_capture(monkeypatch, **capture)
    out = tmp_path / "lane.csv"
    lane_detection.run_lane_detection("v.mp4", output_csv_path=str(out))
    result = pd.read_csv(out)
    assert "nearest_car_distance_m" in result
    assert len(result) == (0 if capture.get("opened") is False else 50)


def test_unopenable_video_writes_vehicle_type_header(tmp_path, monkeypatch):
    from modules.type_vehicle import type_vehicle
    monkeypatch.setattr(type_vehicle, "YOLO", fake_yolo([], {0: "car"}))
    use_capture(monkeypatch, opened=False)
    out = tmp_path / "v1.csv"
    type_vehicle.run_vehicle_frame_analysis("v.mp4", output_csv_path=str(out))
    assert pd.read_csv(out).columns.tolist() == ["frame_id", "car", "total"]


def test_road_condition_undecodable_sample_is_unknown(tmp_path, monkeypatch):
    from modules.road_condition import road_condition
    monkeypatch.setattr(road_condition, "YOLO", fake_yolo([], {}))
    use_capture(monkeypatch, bad={25})
    out = tmp_path / "e4.csv"
    road_condition.run_road_defect_detection("v.mp4", output_csv_path=str(out))
    result = pd.read_csv(out)
    assert len(result) == 50
    assert result["Potholes"].iloc[:25].eq(0).all() and result["Potholes"].iloc[25:].isna().all()


@pytest.mark.parametrize("colors", [
    ["None", "yellow", "yellow", "None", "None"],
    ["green", "green", "red", "red", "green", "green"],
    ["red", "None", "red"],
])
def test_smoothing_keeps_detections(colors):
    from modules.traffic_light import traffic_light
    assert traffic_light._smooth_main_light(colors) == colors


def test_smoothing_removes_a_one_sample_flip():
    from modules.traffic_light import traffic_light
    assert traffic_light._smooth_main_light(["green", "red", "green"]) == ["green"] * 3


def test_traffic_light_keeps_the_raw_color(tmp_path, monkeypatch):
    from modules.traffic_light import traffic_light
    monkeypatch.setattr(traffic_light, "YOLO", fake_yolo([[1, 1, 9, 9, 0.9, 1]], {1: "red"}))
    use_capture(monkeypatch)
    out = tmp_path / "e2.csv"
    traffic_light.run_traffic_light_detection("v.mp4", output_csv_path=str(out))
    assert pd.read_csv(out)["raw_main_light_color"].tolist() == ["red", "red"]


def test_crosswalk_boxes_come_from_the_nearest_sample():
    from modules.crosswalk import crosswalk_seg
    boxes = [[[0, 0, 1, 1]], [], [], [[3, 3, 4, 4]], []]
    rows = crosswalk_seg._smooth_and_expand(range(5), [True] * 5, boxes, 1)
    assert rows[2]["crosswalk_boxes"] == boxes[3]


def test_truncated_weight_download_is_not_installed(tmp_path, monkeypatch):
    from modules.age_gender import age_gender_detect as ag
    monkeypatch.setattr(ag.urllib.request, "urlretrieve",
                        lambda url, path: Path(path).write_bytes(b"truncated"))
    with pytest.raises(RuntimeError, match="sha256"):
        ag.ensure_weights(str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_sgdepth_loads_without_pretrained_backbones(monkeypatch, recwarn):
    """The checkpoint holds every weight, so nothing may be fetched from torch hub."""
    import torchvision.models._api as api
    monkeypatch.syspath_prepend(str(REPO / "modules" / "sidewalk"))
    monkeypatch.setattr(sys, "argv", ["sidewalk"])
    from elements import SGD
    state = SGD.SGDepth(weights_init="scratch").state_dict()

    def no_network(*args, **kwargs):
        raise AssertionError("torch hub download")

    monkeypatch.setattr(api, "load_state_dict_from_url", no_network)
    monkeypatch.setattr(SGD.torch, "load", lambda *args, **kwargs: state)
    recwarn.clear()
    SGD.SGDepth_Model()
    assert not [w for w in recwarn if "pretrained" in str(w.message) or "weights" in str(w.message)]
