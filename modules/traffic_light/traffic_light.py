import math
import os

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from modules.detection import NMS
from modules.frames import SampledFrames, frame_rate
from modules.paths import RESULTS_ROOT


def _smooth_main_light(colors):
    """Replace a sample whose two neighbours agree on another colour.

    This removes a one-sample flip and keeps every phase of 2 or more samples. A sample
    without a detection stays "None", and a detection never becomes "None".
    """
    smoothed = list(colors)
    for i in range(1, len(colors) - 1):
        if colors[i] != "None" and colors[i - 1] == colors[i + 1] != "None":
            smoothed[i] = colors[i - 1]
    return smoothed


def run_traffic_light_detection(video_path, analyze_interval_sec=1.0, output_csv_path=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    if output_csv_path is None:
        output_dir = os.path.join(RESULTS_ROOT, video_name)
        os.makedirs(output_dir, exist_ok=True)
        output_csv_path = os.path.join(output_dir, "[E2]traffic_light.csv")

    model = YOLO("modules/traffic_light/v9 - 48 epochs.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    cap = cv2.VideoCapture(video_path)

    columns = ["frame_id", "main_light_color", "other_lights", "raw_main_light_color"]
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        pd.DataFrame(columns=columns).to_csv(output_csv_path, index=False)
        cap.release()
        return

    fps = math.ceil(frame_rate(cap))
    analyze_every_n_frames = max(1, int(fps * analyze_interval_sec))

    results_list = []

    light_id_map = {
        0: 'green',
        1: 'red',
        2: 'yellow'
    }


    for frame_id, frame in SampledFrames(cap, analyze_every_n_frames):
        if frame is None:
            # An undecodable sample keeps its row.
            results_list.append({
                "frame_id": frame_id,
                "main_light_color": "None",
                "other_lights": "None"
            })
            continue

        result = model(frame, verbose=False, **NMS)[0]
        lights = []

        for box in result.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in light_id_map:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area = (x2 - x1) * (y2 - y1)
            cls_name = light_id_map[cls_id]

            lights.append({
                "color": cls_name,
                "area": area,
                "box": (x1, y1, x2, y2)
            })

        if not lights:
            results_list.append({
                "frame_id": frame_id,
                "main_light_color": "None",
                "other_lights": "None"
            })
        else:
            # LIMITATION: "main" light = the largest box, i.e. the nearest signal on
            # screen. This is often a vehicle signal rather than the one facing the
            # crossing pedestrian. other_lights is not smoothed.
            lights.sort(key=lambda x: x["area"], reverse=True)
            main_color = lights[0]["color"]
            other_colors = [light["color"] for light in lights[1:]]
            other_str = str(other_colors) if other_colors else "None"

            results_list.append({
                "frame_id": frame_id,
                "main_light_color": main_color,
                "other_lights": other_str
            })

    cap.release()

    raw = [r["main_light_color"] for r in results_list]
    for row, raw_color, color in zip(results_list, raw, _smooth_main_light(raw)):
        row["main_light_color"] = color
        row["raw_main_light_color"] = raw_color

    pd.DataFrame(results_list, columns=columns).to_csv(output_csv_path, index=False)
    print(f"Traffic light detection completed. Results saved to {output_csv_path}")
