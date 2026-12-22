import cv2
import numpy as np
import pandas as pd
import pytest

from modules.frames import SEEK_GAP, SampledFrames, frame_rate, frames_at
from modules.light_state import light_samples, observed_segments, overlap


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("clip") / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(400):
        writer.write(np.full((48, 64, 3), i % 250, np.uint8))
    writer.release()
    return path


def _read_all(path):
    capture = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            capture.release()
            return frames
        frames.append(frame)


def test_sampled_frames_match_a_full_read(clip):
    reference = _read_all(clip)
    capture = cv2.VideoCapture(clip)
    assert frame_rate(capture) == 25
    samples = SampledFrames(capture, 25)
    got = list(samples)
    assert [position for position, _ in got] == list(range(0, 400, 25))
    assert samples.frames_read == len(reference) == 400
    assert all(np.array_equal(frame, reference[position]) for position, frame in got)


def test_frames_at_grabs_and_seeks_to_the_requested_frames(clip):
    reference = _read_all(clip)
    wanted = [3, 4, 40, 40 + SEEK_GAP + 5, 399]
    got = dict(frames_at(cv2.VideoCapture(clip), reversed(wanted)))
    assert list(got) == wanted
    assert all(np.array_equal(got[position], reference[position]) for position in wanted)
    outside = dict(frames_at(cv2.VideoCapture(clip), [-1, 5000]))
    assert outside == {-1: None, 5000: None}


def test_light_state_ends_with_an_unseen_sample():
    df = pd.DataFrame({"frame_id": [0, 30, 60, 90, 120],
                       "main_light_color": ["green", "green", np.nan, "None", "red"]})
    segments = observed_segments(light_samples(df))
    assert segments == [(0, 60, "green"), (120, 150, "red")]
    assert overlap(segments, 30, 130) == 40
    assert overlap(segments, 30, 130, "green") == 30


def test_light_state_bridges_only_short_gaps_of_one_color():
    def spans(colors, bridge):
        return observed_segments([(i * 30, c) for i, c in enumerate(colors)], bridge)
    assert spans(["green", None, "green"], 1) == [(0, 90, "green")]
    assert spans(["green", None, None, "green"], 1) == [(0, 30, "green"), (90, 120, "green")]
    assert spans(["green", None, "red"], 1) == [(0, 30, "green"), (60, 90, "red")]
    assert observed_segments([]) == []
    assert light_samples(None) == []
