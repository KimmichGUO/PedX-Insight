import math
import os
from collections import Counter

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from modules.detection import NMS
from modules.frames import SampledFrames, frame_rate
from modules.paths import RESULTS_ROOT


def run_weather_detection(video_path, analyze_interval_sec=1.0, output_csv_path=None,
                          smoothing_window=5):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    if output_csv_path is None:
        output_dir = os.path.join(RESULTS_ROOT, video_name)
        os.makedirs(output_dir, exist_ok=True)
        output_csv_path = os.path.join(output_dir, "[E1]weather.csv")

    model = YOLO('modules/weather/best.pt')
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        pd.DataFrame(columns=["frame_id", "weather_label"]).to_csv(output_csv_path, index=False)
        cap.release()
        return

    fps = math.ceil(frame_rate(cap))
    analyze_every_n_frames = max(1, int(fps * analyze_interval_sec))

    sampled_labels = []     # one raw model prediction per analysis point
    frames = SampledFrames(cap, analyze_every_n_frames)

    for _, frame in frames:
        label = "unknown"   # also used when the sample could not be decoded
        if frame is not None:
            result = model(frame, verbose=False, **NMS)[0]

            if result.probs is not None:
                label = model.names[int(result.probs.top1)]
            elif result.boxes.data.size(0) > 0:
                best_det = result.boxes.conf.argmax().item()
                label = model.names[int(result.boxes.cls[best_det].item())]
        sampled_labels.append(label)

    cap.release()

    # Smooth each sampled label with a centred majority vote, then expand to every frame.
    win = max(1, int(smoothing_window))
    half = win // 2
    smoothed_labels = []
    for i in range(len(sampled_labels)):
        lo = max(0, i - half)
        hi = min(len(sampled_labels), i + half + 1)
        smoothed_labels.append(Counter(sampled_labels[lo:hi]).most_common(1)[0][0])

    results_list = [
        {"frame_id": fid, "weather_label": smoothed_labels[fid // analyze_every_n_frames]}
        for fid in range(frames.frames_read)
    ]
    pd.DataFrame(results_list, columns=["frame_id", "weather_label"]).to_csv(output_csv_path, index=False)
    print(f"Weather detection completed. Results saved to {output_csv_path}")
