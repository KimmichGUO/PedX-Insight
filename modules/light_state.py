"""Observed traffic-light state from [E2]traffic_light.csv.

A sample describes the time until the next sample. A sample without a visible light makes
the state unknown, so an old reading never counts as evidence for a later crossing. This is
the rule [C1]risky_crossing uses.
"""

from statistics import median

COLORS = ("red", "green", "yellow")


def light_samples(df):
    """Sorted `(frame_id, color)` pairs; `color` is None when no light was visible."""
    if df is None or not {"frame_id", "main_light_color"}.issubset(df.columns):
        return []
    samples = {}
    for frame, color in zip(df["frame_id"], df["main_light_color"]):
        try:
            frame = int(frame)
        except (TypeError, ValueError):
            continue
        color = str(color).strip().lower()
        samples[frame] = color if color in COLORS else None
    return sorted(samples.items())


def observed_segments(samples, bridge_samples=0):
    """`(start, end, color)` spans with an observed light, ordered and non-overlapping.

    `bridge_samples` fills a gap of at most that many samples when the same color is seen on
    both sides. The last sample lasts one median sampling interval.
    """
    if not samples:
        return []
    frames = [frame for frame, _ in samples]
    colors = [color for _, color in samples]
    steps = [b - a for a, b in zip(frames, frames[1:])]
    frames.append(frames[-1] + (median(steps) if steps else 1))

    seen = [i for i, color in enumerate(colors) if color is not None]
    for left, right in zip(seen, seen[1:]):
        if 0 < right - left - 1 <= bridge_samples and colors[left] == colors[right]:
            colors[left + 1:right] = [colors[left]] * (right - left - 1)

    segments = []
    for i, color in enumerate(colors):
        if color is None:
            continue
        if segments and segments[-1][2] == color and segments[-1][1] == frames[i]:
            segments[-1][1] = frames[i + 1]
        else:
            segments.append([frames[i], frames[i + 1], color])
    return [tuple(segment) for segment in segments]


def overlap(segments, start, end, color=None):
    """Length of `[start, end]` covered by the segments, optionally of one color."""
    return sum(max(0, min(end, b) - max(start, a))
               for a, b, c in segments if color is None or c == color)
