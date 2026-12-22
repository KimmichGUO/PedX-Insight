"""Inference settings shared by every Ultralytics call.

Ultralytics changes its prediction defaults between releases: 8.4.253 lowered the NMS
`iou` from 0.7 to 0.5 and raised `max_det` from 300 to 1000, which changes the detections
of an unchanged checkpoint. All published outputs were produced with the values below, so
every `predict`, `track` and `model(...)` call passes them explicitly.
"""

NMS = {"iou": 0.7, "max_det": 300}


def precision(device):
    """FP16 on CUDA, the library default elsewhere."""
    return {"quantize": 16} if str(device).startswith("cuda") else {}
