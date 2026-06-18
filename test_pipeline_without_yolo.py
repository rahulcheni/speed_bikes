"""
Validates app.py's video pipeline (capture -> per-frame centroid -> SpeedTracker
-> draw_tag -> VideoWriter) without needing YOLO/torch installed.
Detection is replaced with simple red-blob detection on the synthetic video.
"""
import cv2
import numpy as np

from speed_utils import SpeedTracker, px_per_s_to_label, draw_tag

cap = cv2.VideoCapture("synthetic_test.mp4")
assert cap.isOpened(), "failed to open synthetic test video"

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"video opened: {width}x{height} @ {fps}fps")

writer = cv2.VideoWriter("synthetic_annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
tracker = SpeedTracker(fps=fps, window_frames=15)

frame_idx = 0
last_speed = None
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # crude red-blob "detector" standing in for YOLO output
    mask = (frame[:, :, 2] > 150) & (frame[:, :, 1] < 80) & (frame[:, :, 0] < 80)
    ys, xs = np.where(mask)
    if len(xs) > 0:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        speed = tracker.update(track_id=1, frame_index=frame_idx, cx=cx, cy=cy)
        label = px_per_s_to_label(speed, None) if speed is not None else "measuring..."
        if speed is not None:
            last_speed = speed
        draw_tag(frame, x1, y1, x2, y2, 1, label)

    writer.write(frame)
    frame_idx += 1

cap.release()
writer.release()

print(f"processed {frame_idx} frames")
print(f"final measured speed: {last_speed:.1f} px/s (expected ~165 px/s for the synthetic clip)")
assert last_speed is not None
assert abs(last_speed - 165) < 20, f"speed estimate off: {last_speed}"
print("PASS: video pipeline produces a correct, sane speed reading end-to-end.")
