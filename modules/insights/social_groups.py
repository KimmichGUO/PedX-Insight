"""Social group detection and crossing platooning (insight module, Rank 6).

Links pedestrian tracks into persistent social groups (couples, families,
walking parties) from same-frame metric gap + velocity alignment, then
measures platooning at the crossing: leader/follower launch lags.

All existing modules treat track_ids as independent; group membership is a
known moderator of crossing risk, and the long-format output retroactively
enriches [C1]/[C5]/[P3]/[C4] rows with a solo/group condition via a plain
track_id join.

Algorithm
---------
For each pair of [B2] tracks with >= `min_overlap_s` seconds of shared
frames:

* same-frame gap in metres between the two positions on the road
  (`modules/ground_plane.py`; [S2] stripe calibration when ``quality == 'good'``
  and per-track implied heights are plausible, otherwise the plane from the
  pedestrian heights of the video).  Ego motion cancels within a frame, so the
  gap needs no ego compensation.
* velocity cosine of the ego-compensated, smoothed steps on the road, on the
  shared frame grid ([B3] camera path subtracted when available).
* an edge is created when a contiguous run of shared samples with
  ``gap < gap_max_m`` spans >= `sustain_s` seconds AND over that run
  ``mean_gap < gap_max_m``, ``gap_std < gap_std_max_m`` and
  ``mean_vel_cos > cos_min``.  The sustain requirement rejects momentary
  passers-by.

Connected components over these edges are the groups.  Platooning: within
groups whose members have [C3] ``crossed == True``, the leader is the
earliest ``started_frame`` and each follower gets
``follower_lag_s = (started_frame_follower - started_frame_leader) / fps``
(note ~1 s quantization inherited from [C3]'s 1 Hz source).

Outputs
-------
[I2]pedestrian_groups.csv (long format, one row per group member):
    group_id, track_id, n_members, mean_gap_m, gap_std_m, mean_vel_cos,
    co_duration_s
[I3]group_crossings.csv (one row per follower; a group with a single
crosser yields one row with empty follower fields):
    group_id, n_members, n_crossers, leader_track_id, follower_track_id,
    follower_lag_s, movement_type_leader

Missing/empty inputs never crash: both outputs are written header-only.
The core (`detect_group_edges`, `connected_components`,
`build_group_rows`, `build_crossing_rows`) is pure dataframes-in /
rows-out so tests need no video.
"""

import os

import numpy as np
import pandas as pd

from modules.ground_plane import GroundPlane, frame_size, pedestrian_plane, smooth_row
from modules.paths import RESULTS_ROOT
from modules.speed.speed_estimation import _resolve_assumed_height_m, _rolling_median

GROUPS_COLUMNS = [
    "group_id", "track_id", "n_members", "mean_gap_m", "gap_std_m",
    "mean_vel_cos", "co_duration_s",
]
CROSSINGS_COLUMNS = [
    "group_id", "n_members", "n_crossers", "leader_track_id",
    "follower_track_id", "follower_lag_s", "movement_type_leader",
]

# Edge thresholds (metres / cosine / seconds) -- see module docstring.
GAP_MAX_M = 1.5
GAP_STD_MAX_M = 0.6
COS_MIN = 0.7
SUSTAIN_S = 3.0
MIN_OVERLAP_S = 3.0
# A hole in the shared grid longer than this breaks a run (detector dropout).
MAX_HOLE_S = 1.0
# Steps where either pedestrian moved less than this many pixels have an
# undefined direction and are excluded from the velocity-cosine mean.
SPEED_EPS_PX = 0.5
DEFAULT_FPS = 30.0


# --------------------------------------------------------------------------
# pure core
# --------------------------------------------------------------------------

def _foot_series(g, cam_at, smooth_window):
    """One track: image foot point (x, y), the same without camera motion (still_x, still_y)."""
    t = g["timestamp"].to_numpy(dtype=float)
    x = (g["x1"].to_numpy(dtype=float) + g["x2"].to_numpy(dtype=float)) / 2.0
    y = g["y2"].to_numpy(dtype=float)
    cx, cy = cam_at(g["frame_id"].to_numpy(dtype=float))
    # The rows are smoothed because one pixel is up to several decimetres of depth.
    return pd.DataFrame({
        "frame_id": g["frame_id"], "timestamp": t, "x": x, "y": smooth_row(t, y),
        "still_x": _rolling_median(x - cx, smooth_window),
        "still_y": smooth_row(t, _rolling_median(y - cy, smooth_window))})


def _pair_edge(ga, gb, plane, tid_a, tid_b, gap_max_m, gap_std_max_m, cos_min,
               sustain_s, min_overlap_s, max_hole_s):
    """Evaluate one track pair; return an edge dict or None.

    `ga`/`gb` come from `_foot_series`; `plane` is the pair's GroundPlane.
    """
    m = pd.merge(ga, gb, on="frame_id", suffixes=("_a", "_b"))
    if len(m) < 2:
        return None
    m = m.sort_values("frame_id").reset_index(drop=True)
    t = m["timestamp_a"].to_numpy(dtype=float)
    if t[-1] - t[0] < min_overlap_s:
        return None

    # Same-frame gap: ego motion cancels within a frame.
    xa, ya = plane.to_ground(m["x_a"], m["y_a"])
    xb, yb = plane.to_ground(m["x_b"], m["y_b"])
    gap_m = np.nan_to_num(np.hypot(xa - xb, ya - yb), nan=np.inf)

    # Ego-compensated steps on the road for the direction cosine.
    dt = np.diff(t)
    valid = (dt > 0) & (dt <= max_hole_s)
    steps = []
    for k in "ab":
        valid &= np.hypot(m[f"still_x_{k}"].diff(), m[f"still_y_{k}"].diff())[1:] >= SPEED_EPS_PX
        gx, gy, known = plane.path(*(m[f"{c}_{k}"].to_numpy() for c in ("x", "y", "still_x", "still_y")))
        valid &= known
        steps.append(np.array([np.diff(gx), np.diff(gy)]))
    norm = np.hypot(*steps[0]) * np.hypot(*steps[1])
    valid &= norm > 0
    cos = np.full(len(m) - 1, np.nan)
    cos[valid] = (steps[0] * steps[1]).sum(axis=0)[valid] / norm[valid]

    # Sustained-proximity runs: consecutive shared samples with gap < gap_max
    # and no hole longer than max_hole_s.
    ok = gap_m < gap_max_m
    best = None
    i = 0
    n = len(m)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ok[j + 1] and (t[j + 1] - t[j]) <= max_hole_s:
            j += 1
        dur = t[j] - t[i]
        if dur >= sustain_s:
            seg_gap = gap_m[i:j + 1]
            mean_gap = float(np.mean(seg_gap))
            gap_std = float(np.std(seg_gap))
            seg_cos = cos[i:j]
            vel_cos = float(np.nanmean(seg_cos)) if np.isfinite(seg_cos).any() else float("nan")
            if (mean_gap < gap_max_m and gap_std < gap_std_max_m
                    and vel_cos == vel_cos and vel_cos > cos_min):
                cand = {
                    "a": tid_a, "b": tid_b,
                    "mean_gap_m": round(mean_gap, 3),
                    "gap_std_m": round(gap_std, 3),
                    "mean_vel_cos": round(vel_cos, 3),
                    "co_duration_s": round(dur, 2),
                }
                if best is None or cand["co_duration_s"] > best["co_duration_s"]:
                    best = cand
        i = j + 1
    return best


def detect_group_edges(tracks_df, cam_at=None, plane_fn=None,
                       gap_max_m=GAP_MAX_M, gap_std_max_m=GAP_STD_MAX_M,
                       cos_min=COS_MIN, sustain_s=SUSTAIN_S,
                       min_overlap_s=MIN_OVERLAP_S, max_hole_s=MAX_HOLE_S,
                       smooth_window=3):
    """All pairwise social edges in a [B2]-shaped dataframe.

    Returns a list of edge dicts {a, b, mean_gap_m, gap_std_m, mean_vel_cos,
    co_duration_s}.  `cam_at` defaults to a static camera; `plane_fn(tid_a, tid_b)`
    returns the GroundPlane of a pair and defaults to 1 px per metre seen from above.
    """
    if cam_at is None:
        cam_at = lambda f: (np.zeros_like(f, dtype=float), np.zeros_like(f, dtype=float))
    if plane_fn is None:
        plane_fn = lambda ta, tb: GroundPlane(0.0, 1.0)

    per_track = {}
    for tid, g in tracks_df.groupby("track_id"):
        g = g.drop_duplicates(subset="frame_id").sort_values("frame_id").reset_index(drop=True)
        if len(g) < 2:
            continue
        per_track[tid] = _foot_series(g, cam_at, smooth_window)

    tids = sorted(per_track.keys())
    starts = np.array([per_track[t]["timestamp"].iloc[0] for t in tids], dtype=float)
    ends = np.array([per_track[t]["timestamp"].iloc[-1] for t in tids], dtype=float)
    edges = []
    for ii in range(len(tids)):
        ga = per_track[tids[ii]]
        # time-overlap prefilter before the frame merge
        overlap_s = np.minimum(ends[ii], ends[ii + 1:]) - np.maximum(starts[ii], starts[ii + 1:])
        for jj in ii + 1 + np.flatnonzero(~(overlap_s < min_overlap_s)):
            gb = per_track[tids[jj]]
            e = _pair_edge(ga, gb, plane_fn(tids[ii], tids[jj]), tids[ii], tids[jj],
                           gap_max_m, gap_std_max_m, cos_min, sustain_s,
                           min_overlap_s, max_hole_s)
            if e is not None:
                edges.append(e)
    return edges


def connected_components(edges):
    """Union-find over edge dicts -> list of sorted member lists (size >= 2)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for e in edges:
        union(e["a"], e["b"])
    comps = {}
    for node in parent:
        comps.setdefault(find(node), []).append(node)
    return sorted((sorted(v) for v in comps.values()), key=lambda c: c[0])


def build_group_rows(edges):
    """(groups_rows, components) for [I2] from the edge list."""
    comps = connected_components(edges)
    incident = {}
    for e in edges:
        incident.setdefault(e["a"], []).append(e)
        incident.setdefault(e["b"], []).append(e)
    rows = []
    for gid, members in enumerate(comps, start=1):
        for tid in members:
            es = incident.get(tid, [])
            rows.append({
                "group_id": gid,
                "track_id": tid,
                "n_members": len(members),
                "mean_gap_m": round(float(np.mean([e["mean_gap_m"] for e in es])), 3) if es else None,
                "gap_std_m": round(float(np.mean([e["gap_std_m"] for e in es])), 3) if es else None,
                "mean_vel_cos": round(float(np.mean([e["mean_vel_cos"] for e in es])), 3) if es else None,
                "co_duration_s": round(float(max(e["co_duration_s"] for e in es)), 2) if es else None,
            })
    return rows, comps


def build_crossing_rows(components, crossing_df, fps):
    """[I3] rows: leader/follower launch lags per group from a [C3] dataframe."""
    info = {}
    if crossing_df is not None and not crossing_df.empty:
        for _, r in crossing_df.iterrows():
            crossed = str(r.get("crossed")).strip().lower() == "true"
            if crossed and pd.notna(r.get("started_frame")):
                info[r["track_id"]] = (float(r["started_frame"]),
                                       r.get("movement_type"))
    rows = []
    if not fps or fps <= 0:
        fps = DEFAULT_FPS
    for gid, members in enumerate(components, start=1):
        crossers = sorted((info[t][0], t) for t in members if t in info)
        if not crossers:
            continue
        leader_start, leader_tid = crossers[0]
        mv = info[leader_tid][1]
        mv = mv if (mv == mv and mv is not None) else None
        base = {
            "group_id": gid,
            "n_members": len(members),
            "n_crossers": len(crossers),
            "leader_track_id": leader_tid,
            "movement_type_leader": mv,
        }
        if len(crossers) == 1:
            rows.append({**base, "follower_track_id": None, "follower_lag_s": None})
        else:
            for start, tid in crossers[1:]:
                rows.append({**base,
                             "follower_track_id": tid,
                             "follower_lag_s": round((start - leader_start) / fps, 3)})
    return rows


# --------------------------------------------------------------------------
# input resolution helpers
# --------------------------------------------------------------------------

def _readable(path):
    return path is not None and os.path.exists(path) and os.path.getsize(path) > 0


def _resolve_fps(meta_csv, video_name, tracks_df):
    """fps from [B0]video_meta.csv, else the [B2] frame_id/timestamp ratio, else 30."""
    if _readable(meta_csv):
        try:
            meta = pd.read_csv(meta_csv)
            if not meta.empty and "fps" in meta.columns:
                sel = meta
                if "video_name" in meta.columns:
                    hit = meta[meta["video_name"] == video_name]
                    if not hit.empty:
                        sel = hit
                fps = float(sel["fps"].iloc[0])
                if 1.0 <= fps <= 240.0:
                    return fps
        except Exception as e:
            print(f"[social_groups][warn] video_meta read failed: {e}")
    if tracks_df is not None and not tracks_df.empty:
        tt = tracks_df[tracks_df["timestamp"] > 1e-3]
        if not tt.empty:
            fps = float(np.median(tt["frame_id"].to_numpy(dtype=float)
                                  / tt["timestamp"].to_numpy(dtype=float)))
            if 1.0 <= fps <= 240.0:
                return fps
    return DEFAULT_FPS


def _make_cam_at(ego_csv):
    """Interpolated cumulative camera position from [B3]; zeros when absent."""
    ego = None
    if _readable(ego_csv):
        try:
            e = pd.read_csv(ego_csv)
            if not e.empty:
                ef = e.sort_values("frame_id")
                ego = (ef["frame_id"].to_numpy(dtype=float),
                       ef["cam_x"].to_numpy(dtype=float),
                       ef["cam_y"].to_numpy(dtype=float))
        except Exception as e:
            print(f"[social_groups][warn] ego-motion read failed: {e}")

    def cam_at(frames):
        frames = np.asarray(frames, dtype=float)
        if ego is None:
            return np.zeros_like(frames), np.zeros_like(frames)
        return np.interp(frames, ego[0], ego[1]), np.interp(frames, ego[0], ego[2])

    return cam_at


def _make_plane_fn(tracks_df, scale_csv, output_dir, video_name, mapping_csv):
    """plane_fn(tid_a, tid_b) -> GroundPlane of a pair: a good [S2] stripe fit when it
    implies a sane stature for BOTH tracks (mirroring [S1]), else the video's
    pedestrian-height plane moved to the mean bbox height of the two."""
    assumed_h, _src = _resolve_assumed_height_m(video_name, mapping_csv)
    size = frame_size(output_dir, tracks_df)
    video_plane = pedestrian_plane(tracks_df, assumed_h, size)
    stripe = None
    if _readable(scale_csv):
        try:
            sc = pd.read_csv(scale_csv)
            if not sc.empty and str(sc.iloc[0].get("quality")) == "good":
                stripe = GroundPlane(float(sc.iloc[0]["a"]), float(sc.iloc[0]["b"]), size)
        except Exception as e:
            print(f"[social_groups][warn] stripe calibration read failed: {e}")

    # per-track median bbox height and median foot row from [B2]
    tstats = {}
    for tid, g in tracks_df.groupby("track_id"):
        h = (g["y2"] - g["y1"]).to_numpy(dtype=float)
        tstats[tid] = (float(np.median(h)), float(np.median(g["y2"].to_numpy(dtype=float))))

    def sane(tid):
        h, y = tstats[tid]
        s = float(stripe.scale(y))
        return s > 1 and 0.9 <= h / s <= 2.8

    def fn(tid_a, tid_b):
        if stripe is not None and sane(tid_a) and sane(tid_b):
            return stripe
        h, y = np.array([tstats[tid_a], tstats[tid_b]]).T
        return video_plane.through_person(y, h, assumed_h)

    return fn


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def run_social_groups(video_path, tracks_csv=None, ego_csv=None, scale_csv=None,
                      crossing_csv=None, meta_csv=None,
                      mapping_csv="mapping.csv",
                      output_groups_csv=None, output_crossings_csv=None,
                      gap_max_m=GAP_MAX_M, gap_std_max_m=GAP_STD_MAX_M,
                      cos_min=COS_MIN, sustain_s=SUSTAIN_S,
                      min_overlap_s=MIN_OVERLAP_S, max_hole_s=MAX_HOLE_S,
                      smooth_window=3):
    """Detect social groups and crossing platooning for one video.

    Works CSV-only (the video itself is never opened, so it may already be
    deleted).  Writes [I2]pedestrian_groups.csv and [I3]group_crossings.csv
    into analysis_results/<video_name>/; missing or empty inputs yield valid
    header-only outputs.
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(RESULTS_ROOT, video_name)
    os.makedirs(output_dir, exist_ok=True)
    if output_groups_csv is None:
        output_groups_csv = os.path.join(output_dir, "[I2]pedestrian_groups.csv")
    if output_crossings_csv is None:
        output_crossings_csv = os.path.join(output_dir, "[I3]group_crossings.csv")
    if tracks_csv is None:
        b2 = os.path.join(output_dir, "[B2]dense_tracks.csv")
        b1 = os.path.join(output_dir, "[B1]tracked_pedestrians.csv")
        tracks_csv = b2 if _readable(b2) else b1
    if ego_csv is None:
        ego_csv = os.path.join(output_dir, "[B3]ego_motion.csv")
    if scale_csv is None:
        scale_csv = os.path.join(output_dir, "[S2]scale_calibration.csv")
    if crossing_csv is None:
        crossing_csv = os.path.join(output_dir, "[C3]crossing_judge.csv")
    if meta_csv is None:
        meta_csv = os.path.join(output_dir, "[B0]video_meta.csv")

    def _write_empty(msg):
        pd.DataFrame(columns=GROUPS_COLUMNS).to_csv(output_groups_csv, index=False)
        pd.DataFrame(columns=CROSSINGS_COLUMNS).to_csv(output_crossings_csv, index=False)
        print(f"[social_groups] {msg} Header-only results saved to "
              f"{output_groups_csv} and {output_crossings_csv}")
        return output_groups_csv, output_crossings_csv

    if not _readable(tracks_csv):
        return _write_empty("Trajectory CSV missing/empty.")
    try:
        tracks = pd.read_csv(tracks_csv)
    except Exception as e:
        return _write_empty(f"Trajectory CSV unreadable ({e}).")
    required = {"frame_id", "timestamp", "track_id", "x1", "y1", "x2", "y2"}
    if tracks.empty or not required.issubset(tracks.columns):
        return _write_empty("Trajectory CSV empty or malformed.")

    cam_at = _make_cam_at(ego_csv)
    plane_fn = _make_plane_fn(tracks, scale_csv, output_dir, video_name, mapping_csv)

    edges = detect_group_edges(tracks, cam_at=cam_at, plane_fn=plane_fn,
                               gap_max_m=gap_max_m, gap_std_max_m=gap_std_max_m,
                               cos_min=cos_min, sustain_s=sustain_s,
                               min_overlap_s=min_overlap_s, max_hole_s=max_hole_s,
                               smooth_window=smooth_window)
    group_rows, comps = build_group_rows(edges)
    pd.DataFrame(group_rows, columns=GROUPS_COLUMNS).to_csv(output_groups_csv, index=False)

    crossing_df = None
    if _readable(crossing_csv):
        try:
            crossing_df = pd.read_csv(crossing_csv)
        except Exception as e:
            print(f"[social_groups][warn] crossing_judge read failed: {e}")
    fps = _resolve_fps(meta_csv, video_name, tracks)
    crossing_rows = build_crossing_rows(comps, crossing_df, fps)
    pd.DataFrame(crossing_rows, columns=CROSSINGS_COLUMNS).to_csv(output_crossings_csv, index=False)

    print(f"[social_groups] {len(comps)} groups over {len(group_rows)} member tracks, "
          f"{len(crossing_rows)} platooning rows (fps={fps:.2f}). "
          f"Saved to {output_groups_csv} and {output_crossings_csv}")
    return output_groups_csv, output_crossings_csv


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Social group detection & platooning ([I2]/[I3]).")
    ap.add_argument("--source_video_path", required=True)
    ap.add_argument("--mapping_csv", default="mapping.csv")
    args = ap.parse_args()
    run_social_groups(args.source_video_path, mapping_csv=args.mapping_csv)
