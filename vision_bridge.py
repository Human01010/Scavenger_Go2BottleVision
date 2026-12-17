"""Translate Bottle_finder detections and aligned depth into Go2 observations.

No motor commands are sent. All coordinates are in meters and times in seconds.
"""
import math
from dataclasses import dataclass
from statistics import median
from typing import Optional, Tuple

from go2_bottle_pick import Position
from so101_setup import box_point

Box = Tuple[float, float, float, float]
Point = Tuple[float, float, float]


@dataclass(frozen=True)
class Measurement:
    box: Box
    score: float
    depth_m: float
    optical: Point
    body: Optional[Point]
    stamp: float
    track_id: int

    def position(self):
        """Construct the existing controller input only after mounting calibration."""
        if self.body is None:
            raise ValueError("Mount calibration required for body coordinates.")
        return Position(self.stamp, self.track_id, self.body, True)


def overlap(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w*h)
    return w*h / union if union > 0 else 0.


def depth_at_center(depth, box):
    """Sample a 9 by 9 grid in the central 40 percent of an aligned box."""
    x1, y1, x2, y2 = box
    pixels = {(int(x1 + (x2-x1)*(0.3+i*0.05)), int(y1 + (y2-y1)*(0.3+j*0.05)))
              for i in range(9) for j in range(9)}
    values = [float(depth.get_distance(u, v)) for u, v in pixels]
    values = [d for d in values if math.isfinite(d) and 0.10 <= d <= 3.0]
    if len(values) < max(9, math.ceil(len(pixels)*0.45)):
        return None
    center = median(values)
    band = max(0.025, center*0.035)
    cluster = [d for d in values if abs(d-center) <= band]
    if len(cluster) < len(values)*0.70:
        return None
    return median(cluster)


def unpack(detection, width, height, threshold):
    """Read each Norfair Detection. Ignore the upstream last-box shortcut."""
    try:
        (x1, y1), (x2, y2) = detection.points
        a, b, c, d = map(float, (x1, y1, x2, y2))
        scores = [float(s) for s in detection.scores]
        if not scores or not all(map(math.isfinite, (a, b, c, d, *scores))):
            return None
        if min(scores) < threshold or max(scores) > 1:
            return None
        # A clipped box has a biased center and can include the image edge.
        if not (0 <= a < c <= width and 0 <= b < d <= height and c-a >= 8 and d-b >= 8):
            return None
        return (a, b, c, d), min(scores)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


class VisionBridge:
    """Track a single target for one task. Recreate the bridge for a new task.

    An initial lock selects the highest-confidence target with valid depth.
    Subsequent frames must match it by overlap and depth continuity. This
    heuristic cannot distinguish identical bottles that cross or occlude.
    """
    def __init__(self, mount=None, threshold=0.5):
        if mount is not None and (len(mount) != 4 or not all(map(math.isfinite, mount))):
            raise ValueError("Expected forward, left, up (m), and pitch down (deg).")
        if not 0 < threshold <= 1:
            raise ValueError("Confidence must be in (0, 1].")
        self.mount = mount
        self.threshold = threshold
        self.last = None
        self.last_stamp = -math.inf
        self.reason = ""

    def reject(self, reason):
        self.reason = reason
        return None

    def observe(self, detections, depth, size, K, stamp, rectify=None):
        """Consume one synchronized RGB-D pair. Depth must be aligned to RGB.

        K is (fx, fy, cx, cy). The optional rectify callback maps a raw color
        pixel to its undistorted location with the same pinhole intrinsics.
        """
        if not math.isfinite(stamp) or stamp <= self.last_stamp:
            return self.reject("Stale or duplicate frame")
        self.last_stamp = stamp
        width, height = size
        if not depth or (depth.get_width(), depth.get_height()) != size:
            return self.reject("Missing depth or depth/color size mismatch")
        if not all(map(math.isfinite, K)) or min(K[0], K[1]) <= 0:
            return self.reject("Invalid camera intrinsics")

        boxes = []
        for det in detections:
            item = unpack(det, width, height, self.threshold)
            if item is not None:
                boxes.append(item)
        if not boxes:
            return self.reject("No reliable detection")
        if self.last is not None:
            matches = [(box, score) for box, score in boxes if overlap(self.last.box, box) >= .20]
            if len(matches) != 1:
                return self.reject("Target lost or ambiguous")
            boxes = matches

        for box, score in sorted(boxes, key=lambda item: item[1], reverse=True):
            z = depth_at_center(depth, box)
            if z is None:
                continue
            if self.last is not None and abs(z-self.last.depth_m) > max(.08,.12*self.last.depth_m):
                return self.reject("Abrupt target depth change")
            a, b, c, d = box
            center = ((a+c)/2, (b+d)/2)
            u, v = rectify(*center) if rectify else center
            if not all(map(math.isfinite, (u,v))):
                return self.reject("Invalid rectified center")
            # box_point uses only the center. Keep depth sampling in the raw RGB grid.
            rectified = (u-.5, v-.5, u+.5, v+.5)
            optical, body = box_point(rectified, z, "z", K, self.mount or (0.,0.,0.,0.))
            if not all(map(math.isfinite, optical+body)):
                return self.reject("Non-finite coordinates")
            self.last = Measurement(box, score, z, optical, body if self.mount is not None else None,
                                    stamp, 1)
            self.reason = ""
            return self.last
        return self.reject("Insufficient or inconsistent depth")
