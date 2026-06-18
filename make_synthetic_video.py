import cv2
import numpy as np

WIDTH, HEIGHT, FPS, N_FRAMES = 640, 360, 30, 90
out_path = "synthetic_test.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(out_path, fourcc, FPS, (WIDTH, HEIGHT))

for i in range(N_FRAMES):
    frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)  # dark gray background
    x = 20 + int(i * 5.5)  # moving rectangle, ~165 px/s at 30fps (5.5px/frame * 30)
    y = 150
    cv2.rectangle(frame, (x, y), (x + 60, y + 30), (0, 0, 255), -1)
    writer.write(frame)

writer.release()
print(f"Wrote {N_FRAMES} frames to {out_path}")
