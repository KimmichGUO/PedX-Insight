import math
import os
from collections import Counter, defaultdict

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from modules.detection import NMS
from modules.frames import SampledFrames, frame_rate
from modules.paths import RESULTS_ROOT


def run_vehicle_frame_analysis(video_path, analyze_interval_sec=1.0, weights="modules/type_vehicle/best.pt",
                               output_csv_path=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    if output_csv_path is None:
        output_dir = os.path.join(RESULTS_ROOT, video_name)
        os.makedirs(output_dir, exist_ok=True)
        output_csv_path = os.path.join(output_dir, "[V1]vehicle_type.csv")

    model = YOLO(weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    class_name_list = list(model.model.names.values())
    columns = ["frame_id"] + sorted(class_name_list) + ["total"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        pd.DataFrame(columns=columns).to_csv(output_csv_path, index=False)
        cap.release()
        return

    fps = math.ceil(frame_rate(cap))
    analyze_every_n_frames = max(1, int(fps * analyze_interval_sec))

    results_list = []

    for frame_id, frame in SampledFrames(cap, analyze_every_n_frames):
        if frame is None:
            continue

        result = model.predict(frame, verbose=False, **NMS)[0]

        frame_counter = Counter(result.boxes.cls.int().tolist())
        stat = defaultdict(int)

        for class_id, count in frame_counter.items():
            class_name = model.model.names[class_id]
            stat[class_name] = count

        for class_name in class_name_list:
            stat[class_name] = stat.get(class_name, 0)

        stat["frame_id"] = frame_id
        stat["total"] = sum(stat[class_name] for class_name in class_name_list)

        results_list.append(stat)

    cap.release()

    df = pd.DataFrame(results_list)
    # reindex (not df[columns]) so an empty results_list — a video with no analyzed frames —
    # still yields the expected header instead of raising KeyError on absent columns.
    df = df.reindex(columns=columns)
    df.to_csv(output_csv_path, index=False)
    print(f"Vehicle frame-level statistics saved to {output_csv_path}")
