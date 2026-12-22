import os

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from modules.detection import NMS
from modules.frames import frames_at
from modules.paths import RESULTS_ROOT


def run_clothing_detection(
    video_path,
    analyze_interval_sec=1.0,
    tracking_csv_path=None,
    output_csv_path=None

):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    if tracking_csv_path is None:
        tracking_csv_path = os.path.join(RESULTS_ROOT, video_name, "[B1]tracked_pedestrians.csv")
    if output_csv_path is None:
        output_dir = os.path.join(RESULTS_ROOT, video_name)
        os.makedirs(output_dir, exist_ok=True)
        output_csv_path = os.path.join(output_dir, "[P8]clothing.csv")

    if not os.path.exists(tracking_csv_path) or os.path.getsize(tracking_csv_path) == 0:
        class_names = [
            'short_sleeved_shirt', 'long_sleeved_shirt', 'short_sleeved_outwear',
            'long_sleeved_outwear', 'vest', 'sling', 'shorts', 'trousers',
            'skirt', 'short_sleeved_dress', 'long_sleeved_dress', 'vest_dress', 'sling_dress'
        ]
        empty_df = pd.DataFrame(columns=["frame_id", "track_id"] + class_names)
        empty_df.to_csv(output_csv_path, index=False)
        print(f"Tracking CSV not found or empty. Empty results saved to {output_csv_path}")
        return

    df = pd.read_csv(tracking_csv_path)
    if df.empty:
        class_names = [
            'short_sleeved_shirt', 'long_sleeved_shirt', 'short_sleeved_outwear',
            'long_sleeved_outwear', 'vest', 'sling', 'shorts', 'trousers',
            'skirt', 'short_sleeved_dress', 'long_sleeved_dress', 'vest_dress', 'sling_dress'
        ]
        empty_df = pd.DataFrame(columns=["frame_id", "track_id"] + class_names)
        empty_df.to_csv(output_csv_path, index=False)
        print(f"Tracking CSV is empty. Empty results saved to {output_csv_path}")
        return

    df.sort_values(by=["frame_id", "track_id"], inplace=True)

    cap = cv2.VideoCapture(video_path)
    model = YOLO("modules/clothing/deepfashion2_yolov8s-seg.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    class_names = {
        0: 'short_sleeved_shirt', 1: 'long_sleeved_shirt', 2: 'short_sleeved_outwear',
        3: 'long_sleeved_outwear', 4: 'vest', 5: 'sling', 6: 'shorts',
        7: 'trousers', 8: 'skirt', 9: 'short_sleeved_dress',
        10: 'long_sleeved_dress', 11: 'vest_dress', 12: 'sling_dress'
    }

    grouped = df.groupby("frame_id")
    results = []

    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea + 1e-5)

    # [B1] is already at the analysis cadence. Its frame_id is 1-based.
    frame_cache = {}
    for position, frame in frames_at(cap, [frame_id - 1 for frame_id in grouped.groups]):
        if frame is None:
            continue
        yolo_results = model.predict(frame, conf=0.25, show=False, **NMS)[0]
        boxes = yolo_results.boxes.xyxy.cpu().numpy()
        clss = yolo_results.boxes.cls.cpu().numpy().astype(int)
        detections = [{"box": boxes[i], "cls": clss[i], "name": class_names[clss[i]]} for i in range(len(boxes))]
        frame_cache[position + 1] = detections

    for frame_id, group in grouped:
        detections = frame_cache.get(frame_id)
        for _, row in group.iterrows():
            track_id = row["track_id"]
            x1, y1, x2, y2 = map(int, [row["x1"], row["y1"], row["x2"], row["y2"]])
            person_box = [x1, y1, x2, y2]
            # NA, not 0, when the frame could not be decoded.
            missing = pd.NA if detections is None else 0
            clothing_flags = dict.fromkeys(class_names.values(), missing)
            for det in detections or []:
                if iou(person_box, det["box"]) > 0.1:
                    clothing_flags[det["name"]] = 1
            result = {
                "frame_id": frame_id,
                "track_id": track_id,
                **clothing_flags
            }
            results.append(result)

    cap.release()
    results_df = pd.DataFrame(results, columns=["frame_id", "track_id"] + list(class_names.values()))
    results_df = results_df.astype(dict.fromkeys(class_names.values(), "Int64"))
    results_df.to_csv(output_csv_path, index=False)
    print(f"\nClothing detection results saved to {output_csv_path}")
