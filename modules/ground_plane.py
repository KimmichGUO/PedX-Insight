"""Metric positions on the road from image points.

A pixel-per-metre scale converts SIDEWAYS motion only. A point that moves along the viewing
direction shifts by few pixels: 15 m in front of a camera held at 1.5 m, one metre of depth
covers a tenth of the pixels of one metre sideways. Distances therefore have to be measured
between positions on the ground plane.

Every sideways scale in this repository is a line in the image row, `scale(y) = a*y + b`. For
a pinhole camera above a flat road that line also fixes the depth, up to the focal length:

    a = cos(pitch) / camera height          horizon row = -b / a

The focal length does not follow from the tracks. It is computed from an ASSUMED horizontal
field of view (`PEDX_CAMERA_HFOV_DEG`, default 70 degrees). The error of the depth component is
proportional to the error of the focal length; sideways motion does not depend on it.
"""

import math
import os
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

DEFAULT_HFOV_DEG = float(os.environ.get("PEDX_CAMERA_HFOV_DEG") or 70.0)
# Used for the depth component only, and only when the video has too few pedestrians to fit `a`.
DEFAULT_CAMERA_HEIGHT_M = 1.5
MIN_SCALE_PX_PER_M = 0.1        # at or above the horizon there is no ground position
STANDARD_FRAME_SIZES = ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))
ROW_SMOOTH_S = 2.0

# --- pedestrian-height ground-plane fit -------------------------------------------------
PED_MIN_BBOX_H_PX = 20.0
PED_MIN_BBOX_W_PX = 4.0
PED_MIN_ASPECT = 1.4                # upright-person bbox aspect band, as in [S1]
PED_MAX_ASPECT = 5.0
PED_MIN_SAMPLES_PER_TRACK = 5
PED_MAX_HEIGHT_CV = 0.25            # a track whose box height jitters is not a scale sample
PED_MIN_TRACKS = 10                 # below this the plane fit is not trustworthy
PED_PLANE_MAX_PAIRS = 40000
PED_PLANE_SEED = 0


@dataclass(frozen=True)
class GroundPlane:
    """scale(y) = a*y + b in px/m, plus the frame size and field of view that give the depth."""

    a: float
    b: float
    frame_size: tuple = STANDARD_FRAME_SIZES[0]
    hfov_deg: float = DEFAULT_HFOV_DEG

    def scale(self, y):
        return self.a * np.asarray(y, dtype=float) + self.b

    @property
    def _depth_px(self):
        """Metres of depth per pixel at row y are `_depth_px / scale(y)**2`, at any pitch."""
        width, height = self.frame_size
        focal = 0.5 * width / math.tan(math.radians(self.hfov_deg) / 2)
        return math.hypot(focal * self.a, self.a * height / 2 + self.b)

    def depth_m_per_px(self, y):
        """Metres along the viewing direction covered by one image row at row y."""
        with np.errstate(divide="ignore"):
            return self._depth_px / self.scale(y) ** 2

    def to_ground(self, x, y):
        """(sideways, toward the camera) in metres; both grow like image x and y.

        The origin is the road point at the bottom centre of the frame. NaN above the horizon.
        """
        width, height = self.frame_size
        s, s0 = self.scale(y), float(self.scale(height))
        s = np.where(s > MIN_SCALE_PX_PER_M, s, np.nan)
        return ((np.asarray(x, dtype=float) - width / 2) / s,
                self._depth_px * (np.asarray(y, dtype=float) - height) / (s0 * s))

    def to_row(self, toward_m):
        """Image row of a `toward the camera` coordinate returned by `to_ground`."""
        height, s0 = self.frame_size[1], float(self.scale(self.frame_size[1]))
        return ((self._depth_px * height + toward_m * s0 * self.b)
                / (self._depth_px - toward_m * s0 * self.a))

    def path(self, x, y, still_x, still_y):
        """(sideways, toward the camera, known) along one track, in metres from its first sample.

        `x`/`y` are image points, `still_x`/`still_y` the same points minus the cumulative camera
        displacement ([B3]). Only the change of the latter between consecutive samples is used,
        so the camera drift over a long video cancels.
        `known` has one entry per step and is False where a sample lies above the horizon.
        """
        start = self.to_ground(x[:-1], y[:-1])
        end = self.to_ground(x[:-1] + np.diff(still_x), y[:-1] + np.diff(still_y))
        steps = [e - s for s, e in zip(start, end)]
        known = np.isfinite(steps[0]) & np.isfinite(steps[1])
        sideways, toward = (np.r_[0.0, np.cumsum(np.where(known, d, 0.0))] for d in steps)
        return sideways, toward, known

    def through_person(self, y, h_px, height_m):
        """Same plane with the horizon moved so that this person has the height `height_m`.

        Follows a camera whose tilt changes during the video.
        """
        rest = np.asarray(h_px, dtype=float) / height_m - self.a * np.asarray(y, dtype=float)
        return replace(self, b=float(np.median(rest)))


def height_jitter(h_px, w_px):
    """Coefficient of variation of the box height that is not perspective.

    The box of a person who walks toward the camera grows in both directions. An occluded or
    merged box changes its height at the same width. The width follows the stride, so its
    median over 15 samples (1 s on dense tracks) is the reference.
    """
    h = np.asarray(h_px, dtype=float)
    w = pd.Series(np.asarray(w_px, dtype=float)).rolling(15, center=True, min_periods=1).median()
    ratio = h / w.to_numpy() if (w > 0).all() else h
    return float(np.std(ratio) / np.mean(ratio)) if np.mean(ratio) > 0 else float("nan")


def pedestrian_plane(ped_df, assumed_height_m, size):
    """Plane fitted to all pedestrians of a video, else one from the default camera height.

    Callers move its horizon with `through_person`, so that only the slope is taken from here.
    """
    a, b, _ = fit_ped_height_plane(ped_df, assumed_height_m)
    if a is None:
        a = 1.0 / DEFAULT_CAMERA_HEIGHT_M
        b = -a * size[1] / 2
    return GroundPlane(a, b, size)


def frame_size(output_dir, *tracks):
    """(width, height) from [B0]video_meta.csv, else the smallest standard size around all boxes."""
    try:
        meta = pd.read_csv(os.path.join(output_dir or "", "[B0]video_meta.csv")).iloc[0]
        width, height = float(meta["width"]), float(meta["height"])
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    x = max((float(t["x2"].max()) for t in tracks if t is not None and len(t)), default=0.0)
    y = max((float(t["y2"].max()) for t in tracks if t is not None and len(t)), default=0.0)
    return next((s for s in STANDARD_FRAME_SIZES if x <= s[0] and y <= s[1]), (x, y))


def smooth_row(t, y, span_s=ROW_SMOOTH_S):
    """Local linear smoothing of the ground row over about `span_s` seconds.

    One pixel of box jitter is far more depth than sideways motion, so the row needs more
    smoothing than the column. Constant and linear series are unchanged, also at the ends.
    """
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    steps = np.diff(t)
    if len(y) < 5 or np.any(steps <= 0) or np.ptp(y) == 0:
        return y
    n = int(round(span_s / np.median(steps)))
    if n < 5:
        return y
    out = lowess(y, t, frac=min(1.0, n / len(y)), it=0, is_sorted=True, return_sorted=False)
    return np.where(np.isfinite(out), out, y)


def _theil_sen(x, y, max_pairs=PED_PLANE_MAX_PAIRS, seed=PED_PLANE_SEED):
    """Robust line fit y = a*x + b (median of pairwise slopes, median intercept).

    Sampled rather than exhaustive so the cost stays bounded on large inputs; the
    seed is fixed so the module is deterministic. Returns None when undetermined.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 8:
        return None
    rng = np.random.default_rng(seed)
    i = rng.integers(0, x.size, max_pairs)
    j = rng.integers(0, x.size, max_pairs)
    m = x[i] != x[j]
    if int(m.sum()) < 20:
        return None
    a = float(np.median((y[i][m] - y[j][m]) / (x[i][m] - x[j][m])))
    if not np.isfinite(a):
        return None
    return a, float(np.median(y - a * x))


def fit_ped_height_plane(ped_df, assumed_height_m=1.7):
    """Ground-plane scale(y) = a*y + b in px/m, from pedestrian bbox heights.

    Each usable pedestrian track contributes ONE sample: (median ground row y2,
    median bbox height / assumed_height_m). Per-track medians rather than raw
    detections keep a single long track from dominating the fit.

    Returns (a, b, n_tracks) or (None, None, 0) when the fit is not defensible
    (too few tracks, non-positive slope, or a horizon at/below the samples).
    """
    need = {"track_id", "x1", "y1", "x2", "y2"}
    if ped_df is None or len(ped_df) == 0 or not need.issubset(ped_df.columns):
        return None, None, 0
    d = ped_df[["track_id", "x1", "y1", "x2", "y2"]].astype(
        {"x1": float, "y1": float, "x2": float, "y2": float}).reset_index(drop=True)
    d["h"] = d["y2"] - d["y1"]
    d["w"] = d["x2"] - d["x1"]
    d = d[(d["h"] > PED_MIN_BBOX_H_PX) & (d["w"] > PED_MIN_BBOX_W_PX)]
    if d.empty:
        return None, None, 0
    aspect = d["h"] / d["w"]
    d = d[(aspect >= PED_MIN_ASPECT) & (aspect <= PED_MAX_ASPECT)]
    if d.empty:
        return None, None, 0

    d["cv"] = d.groupby("track_id")["h"].transform(
        lambda h: height_jitter(h, d.loc[h.index, "w"]))
    g = d.groupby("track_id").agg(h=("h", "median"), y=("y2", "median"), n=("h", "size"),
                                  cv=("cv", "first"))
    g = g[(g["n"] >= PED_MIN_SAMPLES_PER_TRACK) & (g["cv"] < PED_MAX_HEIGHT_CV)]
    if len(g) < PED_MIN_TRACKS:
        return None, None, 0

    fit = _theil_sen(g["y"].to_numpy(), (g["h"] / float(assumed_height_m)).to_numpy())
    if fit is None:
        return None, None, 0
    a, b = fit
    if a <= 0:
        return None, None, 0                      # px/m must grow downward in the image
    # The horizon (where scale -> 0) must sit ABOVE the rows the fit is built from.
    # Tested at the 10th percentile, not the minimum: a handful of tracks always land
    # near or above the horizon (tiny far detections, people on steps), and letting
    # those veto the whole fit is what silently dropped whole cities back onto the
    # discredited lane scale. Individual steps on degenerate rows are still skipped
    # later by the MIN_SCALE_PX_PER_M check.
    y_lo = float(np.percentile(g["y"].to_numpy(), 10))
    if a * y_lo + b <= MIN_SCALE_PX_PER_M:
        return None, None, 0
    return a, b, int(len(g))
