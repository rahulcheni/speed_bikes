"""
speed_utils.py
----------------
Pure logic for turning per-frame bounding-box centroids into a
smoothed, relative speed estimate per tracked object.

Deliberately has NO dependency on streamlit / opencv / ultralytics so it
can be unit-tested in isolation.
"""

from collections import deque
from dataclasses import dataclass, field
from math import hypot
from typing import Deque, Dict, Optional, Tuple


@dataclass
class _Track:
    """Rolling history of one tracked bike."""
    positions: Deque[Tuple[int, float, float]] = field(default_factory=deque)
    # each entry: (frame_index, center_x_px, center_y_px)
    max_speed_px_s: float = 0.0
    last_speed_px_s: float = 0.0


class SpeedTracker:
    """
    Keeps a short rolling history of (frame_index, x, y) per track ID and
    converts displacement-over-time into a relative speed.

    window_frames: how many frames back we look to measure displacement.
        Larger = smoother but laggier. A good default is ~ 0.4-0.8s worth
        of frames (e.g. 12-24 frames at 30fps).
    """

    def __init__(self, fps: float, window_frames: int = 15):
        if fps <= 0:
            raise ValueError("fps must be positive")
        if window_frames < 2:
            raise ValueError("window_frames must be >= 2")
        self.fps = fps
        self.window_frames = window_frames
        self._tracks: Dict[int, _Track] = {}

    def update(self, track_id: int, frame_index: int, cx: float, cy: float) -> Optional[float]:
        """
        Feed in the latest centroid for a track ID.
        Returns the current smoothed speed in px/s, or None if there
        isn't enough history yet to compute one.
        """
        track = self._tracks.setdefault(track_id, _Track())
        track.positions.append((frame_index, cx, cy))
        while len(track.positions) > self.window_frames:
            track.positions.popleft()

        if len(track.positions) < 2:
            return None

        f0, x0, y0 = track.positions[0]
        f1, x1, y1 = track.positions[-1]
        dt = (f1 - f0) / self.fps
        if dt <= 0:
            return None

        dist_px = hypot(x1 - x0, y1 - y0)
        speed_px_s = dist_px / dt

        track.last_speed_px_s = speed_px_s
        track.max_speed_px_s = max(track.max_speed_px_s, speed_px_s)
        return speed_px_s

    def get_max_speed(self, track_id: int) -> float:
        track = self._tracks.get(track_id)
        return track.max_speed_px_s if track else 0.0

    def active_ids(self):
        return list(self._tracks.keys())

    def prune(self, active_ids_this_frame):
        """Drop tracks we haven't seen this frame (object left view) to bound memory."""
        stale = [tid for tid in self._tracks if tid not in active_ids_this_frame]
        for tid in stale:
            del self._tracks[tid]


def px_per_s_to_label(speed_px_s: float, meters_per_pixel: Optional[float] = None) -> str:
    """
    Format a speed for on-screen display.
    If meters_per_pixel is given (user-supplied rough calibration), convert
    to an *approximate* km/h. Otherwise show relative px/s, clearly labeled.
    """
    if meters_per_pixel and meters_per_pixel > 0:
        kmh = speed_px_s * meters_per_pixel * 3.6
        return f"~{kmh:.0f} km/h*"
    return f"{speed_px_s:.0f} px/s"


def draw_tag(frame, x1, y1, x2, y2, track_id, label_text):
    """
    Draws a bounding box + 'ID n | speed' tag on a BGR frame (in place).
    Only depends on opencv, so it's usable/testable without streamlit
    or ultralytics installed.
    """
    import cv2  # local import keeps this module importable with zero deps

    color = (60, 200, 60)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    tag = f"ID {track_id} | {label_text}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = max(0, y1 - 8)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), color, -1)
    cv2.putText(frame, tag, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
