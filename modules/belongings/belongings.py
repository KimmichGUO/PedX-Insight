import math
import os
from collections import defaultdict

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from modules.detection import NMS
from modules.frames import frame_rate, frames_at
from modules.paths import RESULTS_ROOT


def run_belongings_detection(
    video_path,
    analyze_interval_sec=1.0,
    weights="yolo11n.pt",
    tracking_csv_path=None,
    output_csv_path=None,
    vote_fraction=0.2,
):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    if tracking_csv_path is None:
        tracking_csv_path = os.path.join(RESULTS_ROOT, video_name, "[B1]tracked_pedestrians.csv")
    if output_csv_path is None:
        output_dir = os.path.join(RESULTS_ROOT, video_name)
        os.makedirs(output_dir, exist_ok=True)
        output_csv_path = os.path.join(output_dir, "[P9]pedestrian_belongings.csv")

    TARGET_CLASSES = {
        24: "backpack",
        25: "umbrella",
        26: "handbag",
        28: "suitcase"
    }

    if not os.path.exists(tracking_csv_path) or os.path.getsize(tracking_csv_path) == 0:
        empty_df = pd.DataFrame(columns=["frame_id", "track_id"] + list(TARGET_CLASSES.values()))
        empty_df.to_csv(output_csv_path, index=False)
        print(f"No tracking data found. Empty results saved to {output_csv_path}")
        return

    df = pd.read_csv(tracking_csv_path)
    if df.empty:
        empty_df = pd.DataFrame(columns=["frame_id", "track_id"] + list(TARGET_CLASSES.values()))
        empty_df.to_csv(output_csv_path, index=False)
        print(f"Tracking CSV is empty. Empty results saved to {output_csv_path}")
        return

    df.sort_values(by=["frame_id", "track_id"], inplace=True)

    cap = cv2.VideoCapture(video_path)
    fps = frame_rate(cap)
    analyze_every_n_frames = max(1, math.ceil(fps * analyze_interval_sec))
    print(f"Video FPS: {fps:.2f}, analyzing every {analyze_every_n_frames} frames (~{analyze_interval_sec}s)")

    model = YOLO(weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # An item counts for a track only when it is detected in at least `vote_fraction` of the
    # track's inspected frames, so one lucky detection does not mark the whole track.
    detect_counts = defaultdict(lambda: dict.fromkeys(TARGET_CLASSES.values(), 0))
    frame_counts = defaultdict(int)  # inspected frames per track (vote denominator)
    first_frame = {}                 # first inspected frame per track, for the frame_id column

    # [B1] is already at the analysis cadence. Its frame_id is 1-based.
    rows_by_frame = df.groupby("frame_id")

    for position, frame in frames_at(cap, [fid - 1 for fid in rows_by_frame.groups]):
        if frame is None:
            continue
        fid = position + 1

        for _, row in rows_by_frame.get_group(fid).iterrows():
            track_id = int(row["track_id"])
            x1, y1, x2, y2 = map(int, [row["x1"], row["y1"], row["x2"], row["y2"]])
            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            result = model(crop, verbose=False, **NMS)[0]

            detected = set()
            for det in result.boxes.data.cpu().numpy():
                cls_id = int(det[5])
                if cls_id in TARGET_CLASSES:
                    detected.add(TARGET_CLASSES[cls_id])

            frame_counts[track_id] += 1
            first_frame.setdefault(track_id, fid)
            for name in detected:
                detect_counts[track_id][name] += 1

    cap.release()

    # A track without any inspected frame gets NA, not 0.
    results_list = []
    for track_id, track_frame in df.groupby("track_id")["frame_id"].min().items():
        track_id = int(track_id)
        total = frame_counts.get(track_id, 0)
        item_flags = {
            name: (int(detect_counts[track_id][name] / total >= vote_fraction) if total else pd.NA)
            for name in TARGET_CLASSES.values()
        }
        results_list.append({
            "frame_id": first_frame.get(track_id, track_frame),
            "track_id": track_id,
            **item_flags,
        })

    df_out = pd.DataFrame(results_list, columns=["frame_id", "track_id"] + list(TARGET_CLASSES.values()))
    df_out = df_out.astype(dict.fromkeys(TARGET_CLASSES.values(), "Int64"))
    df_out.to_csv(output_csv_path, index=False)
    print(f"Belongings detection completed. Results saved to {output_csv_path}")
