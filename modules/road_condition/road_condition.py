import math
import os

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from modules.detection import NMS
from modules.frames import SampledFrames, frame_rate
from modules.paths import RESULTS_ROOT


def run_road_defect_detection(video_path, analyze_interval_sec=1.0, output_csv_path=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    if output_csv_path is None:
        output_dir = os.path.join(RESULTS_ROOT, video_name)
        os.makedirs(output_dir, exist_ok=True)
        output_csv_path = os.path.join(output_dir, "[E4]road_condition.csv")

    model = YOLO("modules/road_condition/YOLOv8road.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        pd.DataFrame(columns=["frame_id", "Longitudinal Crack", "Transverse Crack",
                              "Alligator Crack", "Potholes"]).to_csv(output_csv_path, index=False)
        cap.release()
        return

    fps = math.ceil(frame_rate(cap))
    # A stride of 0 would divide by zero below.
    analyze_every_n_frames = max(1, math.ceil(fps * analyze_interval_sec))

    class_map = {
        0: 'Longitudinal Crack',
        1: 'Transverse Crack',
        2: 'Alligator Crack',
        3: 'Potholes'
    }

    # One entry per sample. None marks a sample that could not be decoded.
    samples = []
    frames = SampledFrames(cap, analyze_every_n_frames)

    for _, frame in frames:
        if frame is None:
            samples.append(None)
            continue

        frame_result = dict.fromkeys(class_map.values(), 0)
        result = model(frame, verbose=False, **NMS)[0]
        for box in result.boxes:
            cls_name = class_map.get(int(box.cls[0]))
            if cls_name:
                frame_result[cls_name] = 1
        samples.append(frame_result)

    unknown = dict.fromkeys(class_map.values(), pd.NA)
    results_list = [
        {"frame_id": frame_id, **(samples[frame_id // analyze_every_n_frames] or unknown)}
        for frame_id in range(frames.frames_read)
    ]

    cap.release()

    df = pd.DataFrame(results_list, columns=["frame_id", "Longitudinal Crack",
                                             "Transverse Crack", "Alligator Crack", "Potholes"])
    df = df.astype(dict.fromkeys(class_map.values(), "Int64"))
    df.to_csv(output_csv_path, index=False)
    print(f"Road defect detection completed. Results saved to {output_csv_path}")
