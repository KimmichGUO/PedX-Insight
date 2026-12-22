"""Sequential access to sampled video frames.

`VideoCapture.read()` converts every decoded frame to BGR, and `set(CAP_PROP_POS_FRAMES)`
decodes again from the previous keyframe. `grab()` skips the conversion, so advancing with
`grab()` and calling `retrieve()` on the samples returns the same images in less time.

Frame positions are 0-based. [B1]/[B2] `frame_id` is 1-based: subtract 1.
"""

import math

# Skipping further than this is faster with a seek than with repeated grab() calls.
SEEK_GAP = 150


def frame_rate(capture, default=30.0):
    """Frame rate of an open capture, or `default` when the container has no usable value."""
    import cv2
    fps = capture.get(cv2.CAP_PROP_FPS)
    return fps if fps and math.isfinite(fps) and fps > 0 else default


class SampledFrames:
    """Iterate `(position, frame)` over every `stride`-th frame of an open capture.

    `frame` is None when the sample could not be decoded. `frames_read` holds the number of
    frames in the stream after the iteration.
    """

    def __init__(self, capture, stride):
        self.capture = capture
        self.stride = max(1, int(stride))
        self.frames_read = 0

    def __iter__(self):
        while self.capture.grab():
            position = self.frames_read
            self.frames_read += 1
            if position % self.stride == 0:
                ok, frame = self.capture.retrieve()
                yield position, (frame if ok else None)


def frames_at(capture, positions):
    """Yield `(position, frame)` for the given positions in ascending order.

    `frame` is None for a position that could not be read.
    """
    import cv2
    current = 0
    for position in sorted({int(value) for value in positions}):
        if position < 0:
            yield position, None
            continue
        if position < current or position - current > SEEK_GAP:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            current = position
        ok = True
        while ok and current <= position:
            ok = capture.grab()
            current += 1
        frame = None
        if ok:
            ok, frame = capture.retrieve()
        yield position, (frame if ok else None)
