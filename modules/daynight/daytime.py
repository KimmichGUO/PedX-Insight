import math
import os
import re
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from modules.frames import SampledFrames, frame_rate
from modules.mapping_utils import clean_mapping, find_city_in_mapping
from modules.paths import RESULTS_ROOT

# Solar declination is evaluated for 21 March (day 80), so the prior depends on latitude only.
EQUINOX_DAY = 80


def _solar_noon_elevation(video_name):
    """Solar elevation (deg) at local noon on the equinox for the video's city.

    The latitude comes from mapping.csv. Returns None when the city or its latitude is unknown.
    """
    try:
        # Folder names are "<City><n>_<video id>". The id can contain underscores.
        prefix, _, link = str(video_name).partition("_")
        city = re.sub(r"\d+$", "", prefix).strip()
        if not city:
            return None
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [os.path.join(here, "..", "..", "mapping.csv"), "mapping.csv"]
        mapping_path = next((p for p in candidates if os.path.exists(p)), None)
        if mapping_path is None:
            return None
        row = find_city_in_mapping(city, link or None, clean_mapping(pd.read_csv(mapping_path)))
        if row is None:
            return None
        lat = float(row["lat"])
        if not math.isfinite(lat):
            return None
        # Cooper's approximation of solar declination.
        decl = 23.45 * math.sin(math.radians(360.0 * (284 + EQUINOX_DAY) / 365.0))
        return round(90.0 - abs(lat - decl), 2)
    except Exception:
        return None


def run_daytime_detection(video_path, brightness_threshold=100, analyze_interval_sec=1, output_csv_path=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    if output_csv_path is None:
        output_dir = os.path.join(RESULTS_ROOT, video_name)
        os.makedirs(output_dir, exist_ok=True)
        output_csv_path = os.path.join(output_dir, "[E6]daytime.csv")

    # Explicit column list so an empty/failed video still yields a valid header CSV.
    out_cols = ["frame_id", "avg_brightness", "daytime_label", "brightness_norm", "solar_noon_elev_deg"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        pd.DataFrame(columns=out_cols).to_csv(output_csv_path, index=False)
        return

    fps = math.ceil(frame_rate(cap))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval_frames = max(1, int(analyze_interval_sec * fps))

    # --- Pass 1: sample one brightness value per interval block ---------------------------------
    brightness = {}
    frames = SampledFrames(cap, interval_frames)
    for position, frame in frames:
        if frame is not None:
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            brightness[position] = float(np.mean(hsv_frame[:, :, 2]))
    cap.release()
    # Containers without a usable frame count report 0 or less.
    if total_frames <= 0:
        total_frames = frames.frames_read
    # (start_frame, end_frame, avg_brightness or NaN when the sample could not be decoded)
    blocks = [(start, min(start + interval_frames, total_frames), brightness.get(start, float("nan")))
              for start in range(0, total_frames, interval_frames)]

    # A single global brightness cutoff labels a lit night as "Day" and an overcast day as
    # "Evening". The 3-class decision combines (a) the sample's position in this video's own
    # brightness range with (b) absolute anchors nudged by the solar-elevation prior, then
    # (c) smooths by majority vote.
    solar_elev = _solar_noon_elevation(video_name)

    bright = np.array([b for (_, _, b) in blocks], dtype=float)
    finite = bright[np.isfinite(bright)]

    if finite.size >= 2:
        p_low = float(np.percentile(finite, 10))
        p_high = float(np.percentile(finite, 90))
    elif finite.size == 1:
        p_low = p_high = float(finite[0])
    else:
        p_low = p_high = 0.0
    span = max(p_high - p_low, 1e-6)
    # (a) per-video normalized brightness (0..1) within this video's own range. When the video's
    # brightness barely varies (uniform day/night), stretching that tiny range to 0..1 would
    # amplify noise into spurious labels, so damp the relative term toward neutral (0.5) as the
    # span shrinks below ~25 levels and let the absolute anchor decide.
    rel_raw = np.clip((bright - p_low) / span, 0.0, 1.0)
    rel_conf = float(np.clip(span / 25.0, 0.0, 1.0))
    rel = 0.5 + (rel_raw - 0.5) * rel_conf

    # (b) absolute anchors derived from brightness_threshold (default 100 -> night 55, day 125),
    # gently shifted (<=15% of threshold) by the solar-noon-elevation prior: a high-sun location/
    # date leans brighter so dimmer pixels still count as day, a low-sun one leans darker.
    night_anchor = 0.55 * brightness_threshold
    day_anchor = 1.25 * brightness_threshold
    if solar_elev is not None:
        nudge = float(np.clip((solar_elev - 40.0) / 50.0, -1.0, 1.0)) * 0.15 * brightness_threshold
        day_anchor -= nudge
        night_anchor -= 0.5 * nudge
    abs_score = np.clip((bright - night_anchor) / max(day_anchor - night_anchor, 1e-6), 0.0, 1.0)

    # Absolute band dominates (keeps an all-dark video out of "Day"); relative position refines
    # within-video contrast. NaN brightness gives no label.
    score = 0.65 * abs_score + 0.35 * rel

    def _label(s):
        if not np.isfinite(s):
            return None
        if s < 0.35:
            return "Night"
        if s < 0.60:
            return "Evening"
        return "Day"

    raw_labels = [_label(s) for s in score]

    # (c) majority-vote temporal smoothing over the ~1s-spaced samples (±2 -> ~5s window).
    smoothed = []
    n = len(raw_labels)
    for i in range(n):
        window = [label for label in raw_labels[max(0, i - 2):min(n, i + 3)] if label]
        smoothed.append(Counter(window).most_common(1)[0][0] if raw_labels[i] else None)

    # --- Pass 2: expand each block back to its native frames ------------------------------------
    results = []
    for (start_f, end_f, b), label, norm in zip(blocks, smoothed, rel):
        for f in range(start_f, end_f):
            results.append({
                "frame_id": f,
                "avg_brightness": b,
                "daytime_label": label,
                "brightness_norm": round(float(norm), 4),
                "solar_noon_elev_deg": solar_elev,
            })

    df = pd.DataFrame(results, columns=out_cols)
    df.to_csv(output_csv_path, index=False)
    print(f"Daytime detection completed. Results saved to {output_csv_path}")
