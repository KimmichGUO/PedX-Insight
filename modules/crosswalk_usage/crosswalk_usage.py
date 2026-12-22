import ast
import os

import pandas as pd
from shapely.geometry import Point, box

from modules.paths import RESULTS_ROOT


def load_crosswalk_boxes(crosswalk_csv_path):
    df = pd.read_csv(crosswalk_csv_path)
    crosswalk_dict = {}
    hits = df[df["crosswalk_detected"] == "Yes"]
    parsed = {}  # [E7] repeats a box string over many frames
    for frame_id, cell in zip(hits["frame_id"], hits["crosswalk_boxes"]):
        if cell not in parsed:
            try:
                parsed[cell] = [tuple(b) for b in ast.literal_eval(cell)]
            except (ValueError, SyntaxError, TypeError):
                parsed[cell] = None
        if parsed[cell] is not None:
            crosswalk_dict[int(frame_id)] = parsed[cell]
    return crosswalk_dict

def circle_overlaps_crosswalk(circle_center, radius, crosswalk_boxes):
    circle = Point(circle_center).buffer(radius)
    for bx1, by1, bx2, by2 in crosswalk_boxes:
        rect = box(bx1, by1, bx2, by2)
        if rect.distance(circle) <= 0 or rect.contains(circle):
            return True
    return False

def determine_crosswalk_usage(video_path, crossing_csv_path=None, track_csv_path=None, crosswalk_csv_path=None, output_csv_path=None, frame_window=30):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    if crossing_csv_path is None:
        crossing_csv_path = os.path.join(RESULTS_ROOT, video_name, "[C3]crossing_judge.csv")
    if track_csv_path is None:
        track_csv_path = os.path.join(RESULTS_ROOT, video_name, "[B1]tracked_pedestrians.csv")
    if crosswalk_csv_path is None:
        crosswalk_csv_path = os.path.join(RESULTS_ROOT, video_name, "[E7]crosswalk_detection.csv")
    if output_csv_path is None:
        output_csv_path = os.path.join(RESULTS_ROOT, video_name, "[C4]crosswalk_usage.csv")

    crossing_df = pd.read_csv(crossing_csv_path)
    tracked_df = pd.read_csv(track_csv_path)
    crosswalk_dict = load_crosswalk_boxes(crosswalk_csv_path)

    # Loop-invariant: compute once instead of on every tracked row of every pedestrian.
    max_frame_id = tracked_df["frame_id"].max()

    result_list = []

    for _, row in crossing_df.iterrows():
        tid = int(row["track_id"])
        if not row["crossed"]:
            continue

        person_track = tracked_df[tracked_df["track_id"] == tid]

        # [FIX #16] Only attribute crosswalk use during the actual on-road crossing and at
        # the pedestrian's feet: (a) restrict to the [C3] on-road window (started..ended,
        # padded by the tight frame_window) instead of the whole track; (b) test the FOOT
        # point ((x1+x2)/2, y2) rather than the head (y1); (c) use a proximity radius of
        # half the box width (dropping the old 2x inflation, as the crosswalk boxes are
        # already inflated); (d) check overlap only within a tight +/-frame_window
        # (~1 s at these frame rates) instead of the old +/-250 frames (~8 s), which
        # massively over-attributed crosswalk use.
        started = row.get("started_frame")
        ended = row.get("ended_frame")
        if pd.notna(started) and pd.notna(ended):
            person_track = person_track[
                (person_track["frame_id"] >= started - frame_window)
                & (person_track["frame_id"] <= ended + frame_window)
            ]

        used_crosswalk = False

        for _, trow in person_track.iterrows():
            frame_id = int(trow["frame_id"])
            x1, _y1, x2, y2 = trow["x1"], trow["y1"], trow["x2"], trow["y2"]
            cx = (x1 + x2) / 2
            cy = y2
            radius = (x2 - x1) / 2
            circle_center = (cx, cy)

            for offset in range(-frame_window, frame_window + 1):
                check_frame = frame_id + offset
                if check_frame < 0 or check_frame > max_frame_id:
                    continue
                if check_frame in crosswalk_dict:
                    if circle_overlaps_crosswalk(circle_center, radius, crosswalk_dict[check_frame]):
                        used_crosswalk = True
                        break
            if used_crosswalk:
                break

        result_list.append({
            "track_id": tid,
            "used_crosswalk": used_crosswalk
        })

    if not result_list:
        results_df = pd.DataFrame(columns=["track_id", "used_crosswalk"])
    else:
        results_df = pd.DataFrame(result_list)

    results_df.to_csv(output_csv_path, index=False)
    print(f"Crosswalk Usage detection results saved to {output_csv_path}")