"""Every checkpoint the pipeline uses loads with the installed PyTorch and Ultralytics.

A dependency upgrade can stop an old checkpoint from loading, and only a run on real weights
shows it. The files are not in the repository, so missing ones are skipped.
"""

import pickle
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SOURCES = [*(REPO / "modules").rglob("*.py"), REPO / "new_track_id_with_imgs.py"]
YOLO_WEIGHTS = sorted({name for path in SOURCES if "SGDepth" not in path.parts
                       for name in re.findall(r"""["']((?:modules/|yolo)[^"']*\.pt)["']""",
                                              path.read_text(encoding="utf-8"))})


def test_weights_are_discovered():
    assert {"yolo11n.pt", "yolo11x.pt", "modules/traffic_sign/best_asia.pt"} <= set(YOLO_WEIGHTS)


@pytest.mark.needs_weights
@pytest.mark.parametrize("name", YOLO_WEIGHTS)
def test_yolo_checkpoint_loads(name):
    path = REPO / name
    if not path.is_file():
        pytest.skip(f"{name} is not installed")
    from ultralytics import YOLO
    assert YOLO(str(path)).names


@pytest.fixture
def sgd(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "modules" / "sidewalk"))
    from elements import SGD
    return SGD


@pytest.mark.needs_weights
def test_sidewalk_checkpoint_loads(sgd):
    path = REPO / sgd.WEIGHTS
    if not path.is_file():
        pytest.skip(f"{sgd.WEIGHTS} is not installed")
    assert "encoder" in " ".join(sgd.load_checkpoint(path))


def test_unknown_legacy_checkpoint_is_refused(sgd, tmp_path):
    import torch
    path = tmp_path / "other.pth"
    torch.save({"weight": torch.zeros(1)}, path, _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError):
        sgd.load_checkpoint(path)
