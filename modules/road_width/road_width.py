"""Distance between two Hough boundaries in a warped view of the road ([E5]road_width.csv).

'Road Width (m)' is always NaN, meaning not observed. The estimator does not recover synthetic
7.0 m and 5.0 m roads, and on real frames the selected boundaries usually lie on buildings or
trees near the horizon. 'Road Width (px)' is not a validated road width either.
"""

import csv
import math
import os
from collections import deque

import cv2
import numpy as np

from modules.frames import frame_rate
from modules.paths import RESULTS_ROOT


def run_road_width_analysis(video_path, analyze_interval_sec=1.0, output_csv_path=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    if output_csv_path is None:
        output_csv_path = os.path.join(RESULTS_ROOT, video_name, "[E5]road_width.csv")
    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        # Still write a valid header so downstream pd.read_csv does not crash.
        with open(output_csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(['Frame Index', 'Time (s)', 'Road Width (px)', 'Road Width (m)'])
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = frame_rate(cap)

    analyze_every_n_frames = max(1, math.ceil(fps * analyze_interval_sec))

    src_points = np.float32([
        [frame_width * 0.45, frame_height * 0.6],
        [frame_width * 0.55, frame_height * 0.6],
        [frame_width * 0.1, frame_height * 0.95],
        [frame_width * 0.9, frame_height * 0.95]
    ])
    dest_points = np.float32([
        [frame_width * 0.25, 0],
        [frame_width * 0.75, 0],
        [frame_width * 0.25, frame_height],
        [frame_width * 0.75, frame_height]
    ])

    # Lines are detected in the warped view and measured back in native pixels.
    warp_matrix = cv2.getPerspectiveTransform(src_points, dest_points)
    inv_warp_matrix = cv2.getPerspectiveTransform(dest_points, src_points)

    # The warped image is black outside the source frame. Its border must not count as an edge.
    content = cv2.warpPerspective(np.full((frame_height, frame_width), 255, np.uint8), warp_matrix,
                                  (frame_width, frame_height))
    content = cv2.erode(content, np.ones((7, 7), np.uint8))

    road_width_history = deque(maxlen=10)  # widths in NATIVE pixels

    def detect_road_width(birdseye_frame):
        # ROI as fractions of the (birdseye) frame so it scales with resolution instead of
        # the old hardcoded 50/300/550/400 pixels that only made sense at one size.
        h, w = birdseye_frame.shape[:2]
        rx1, rx2 = int(w * 0.08), int(w * 0.92)
        ry1, ry2 = int(h * 0.55), int(h * 0.75)
        mask = np.zeros_like(birdseye_frame)
        roi_vertices = np.array([[(rx1, ry1), (rx2, ry1), (rx2, ry2), (rx1, ry2)]], dtype=np.int32)
        cv2.fillPoly(mask, roi_vertices, 255)
        # Canny runs before the mask so that the mask border is not an edge.
        edges = cv2.bitwise_and(cv2.Canny(birdseye_frame, 50, 150), cv2.bitwise_and(mask, content))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=50, maxLineGap=20)

        left_boundary = right_boundary = None
        if lines is not None:
            # Normalize OpenCV 4's (N, 1, 4) and OpenCV 5's (N, 4) endpoints.
            for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
                slope = (y2 - y1) / (x2 - x1 + 1e-6)
                if slope < 0:
                    if left_boundary is None or x1 < left_boundary[0]:
                        left_boundary = (x1, y1, x2, y2)
                elif slope > 0:
                    if right_boundary is None or x1 > right_boundary[0]:
                        right_boundary = (x1, y1, x2, y2)

        if left_boundary and right_boundary:
            # Midpoints of each boundary segment in birdseye space...
            left_mid = ((left_boundary[0] + left_boundary[2]) / 2.0,
                        (left_boundary[1] + left_boundary[3]) / 2.0)
            right_mid = ((right_boundary[0] + right_boundary[2]) / 2.0,
                         (right_boundary[1] + right_boundary[3]) / 2.0)
            # ...inverse-projected back to NATIVE image coordinates before measuring.
            pts = np.array([left_mid, right_mid], dtype=np.float32).reshape(-1, 1, 2)
            native = cv2.perspectiveTransform(pts, inv_warp_matrix).reshape(-1, 2)
            if np.all(np.isfinite(native)):
                width = float(abs(native[1][0] - native[0][0]))
                road_width_history.append(width)
                return width
        if road_width_history:
            return float(np.mean(road_width_history))
        return None

    with open(output_csv_path, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['Frame Index', 'Time (s)', 'Road Width (px)', 'Road Width (m)'])

        frame_idx = 0
        while True:
            # grab() advances without decoding; retrieve() decodes only the ~1/interval
            # frames we actually analyze instead of paying full decode on every frame.
            if not cap.grab():
                break

            frame_idx += 1
            if frame_idx % analyze_every_n_frames != 0:
                continue

            ret, frame = cap.retrieve()
            if not ret:
                continue

            blurred = cv2.GaussianBlur(frame, (5, 5), 0)
            gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            birdseye = cv2.warpPerspective(enhanced, warp_matrix,
                                           (enhanced.shape[1], enhanced.shape[0]))

            road_width_px = detect_road_width(birdseye)
            time_sec = frame_idx / fps
            width_px = "NaN" if road_width_px is None else f"{road_width_px:.1f}"
            writer.writerow([frame_idx, f"{time_sec:.2f}", width_px, "NaN"])

    cap.release()
    print(f"Road width analysis saved to: {output_csv_path}")
    print(f"Total frames processed: {frame_idx}")
