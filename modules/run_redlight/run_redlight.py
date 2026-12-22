import os

import pandas as pd

from modules.light_state import light_samples, observed_segments, overlap
from modules.paths import RESULTS_ROOT

OUTPUT_COLUMNS = [
    "track_id", "start_frame", "end_frame", "ran_red_light",
    "red_start_frame", "red_end_frame", "n_light_readings", "light_coverage",
]


def judge_window(samples, segments, start_frame, end_frame):
    """Judge one [C3] window (1-based frames) against [E2] samples (0-based frames).

    `ran_red_light` means the vehicle light was green during the crossing. It is True when
    green covers at least half the window and at least 2 real readings fall inside or cover
    it, False when green cannot reach half even if every unobserved part was green, and NA
    otherwise. Returns (ran, red_start_frame, red_end_frame, n_readings, coverage).
    """
    start, end = start_frame - 1, end_frame - 1
    span = end - start
    if span <= 0:
        return pd.NA, pd.NA, pd.NA, 0, None
    ends = [frame for frame, _ in samples[1:]] + [segments[-1][1] if segments else 0]
    readings = [(frame, color) for (frame, color), nxt in zip(samples, ends)
                if color is not None and frame <= end and nxt > start]
    observed = overlap(segments, start, end)
    green = overlap(segments, start, end, "green")
    ran = pd.NA
    if len(readings) >= 2 and green >= 0.5 * span:
        ran = True
    elif green + span - observed < 0.5 * span:
        ran = False
    red_start = red_end = pd.NA
    if ran is True:
        greens = [max(start, frame) + 1 for frame, color in readings
                  if color == "green" and frame < end]
        red_start, red_end = min(greens), max(greens)
    return ran, red_start, red_end, len(readings), round(observed / span, 3)


def determine_red_light_violation(
        video_path,
        crossing_csv_path=None,
        traffic_light_csv_path=None,
        output_csv_path=None
):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    if crossing_csv_path is None:
        crossing_csv_path = os.path.join(RESULTS_ROOT, video_name, "[C3]crossing_judge.csv")
    if traffic_light_csv_path is None:
        traffic_light_csv_path = os.path.join(RESULTS_ROOT, video_name, "[E2]traffic_light.csv")
    if output_csv_path is None:
        output_csv_path = os.path.join(RESULTS_ROOT, video_name, "[C5]red_light_runner.csv")

    # Missing-input guard: no crossing_judge input -> valid header-only output.
    if not os.path.exists(crossing_csv_path):
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(output_csv_path, index=False)
        print(f"Red light violation detection results saved to {output_csv_path}")
        return

    crossing_df = pd.read_csv(crossing_csv_path)

    # No [E2] file -> the light is unknown for every crossing.
    light_df = None
    if traffic_light_csv_path and os.path.exists(traffic_light_csv_path):
        light_df = pd.read_csv(traffic_light_csv_path)
    samples = light_samples(light_df)
    segments = observed_segments(samples)

    result_list = []
    for _, row in crossing_df.iterrows():
        if pd.isna(row["crossed"]) or not bool(row["crossed"]):
            continue
        start_frame, end_frame = row["started_frame"], row["ended_frame"]
        if pd.notna(start_frame) and pd.notna(end_frame):
            start_frame, end_frame = int(start_frame), int(end_frame)
            judged = judge_window(samples, segments, start_frame, end_frame)
        else:
            judged = (pd.NA, pd.NA, pd.NA, 0, None)
        result_list.append(dict(zip(OUTPUT_COLUMNS, (int(row["track_id"]), start_frame,
                                                     end_frame, *judged))))

    result_df = pd.DataFrame(result_list, columns=OUTPUT_COLUMNS)
    for column in ("start_frame", "end_frame", "red_start_frame", "red_end_frame"):
        result_df[column] = result_df[column].astype("Int64")
    result_df["ran_red_light"] = result_df["ran_red_light"].astype("boolean")
    result_df.to_csv(output_csv_path, index=False)
    print(f"Red light violation detection results saved to {output_csv_path}")
