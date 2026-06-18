"""
app.py
------
Streamlit app: upload a bike-racing video, detect + track motorcycles
with YOLOv8 + ByteTrack, tag each one with a live (relative) speed,
and produce an annotated output video.

Run with:
    streamlit run app.py

First run will auto-download YOLOv8 weights (needs internet access).
"""

import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st
from ultralytics import YOLO

from speed_utils import SpeedTracker, px_per_s_to_label, draw_tag

# COCO class id for "motorcycle"
MOTORCYCLE_CLASS_ID = 3

MODEL_OPTIONS = {
    "Fastest (yolov8n.pt)": "yolov8n.pt",
    "Balanced (yolov8s.pt)": "yolov8s.pt",
    "More accurate, slower (yolov8m.pt)": "yolov8m.pt",
}


@st.cache_resource(show_spinner="Loading detection model (first run downloads weights)...")
def load_model(weights_name: str) -> YOLO:
    return YOLO(weights_name)


def process_video(input_path: str, weights_name: str, conf: float, window_frames: int,
                   meters_per_pixel, progress_callback=None) -> str:
    model = load_model(weights_name)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    out_path = str(Path(tempfile.gettempdir()) / f"annotated_{int(time.time())}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    tracker = SpeedTracker(fps=fps, window_frames=window_frames)
    max_speeds_px_s = {}

    frame_idx = 0
    # stream=True keeps memory bounded on long videos
    results_gen = model.track(
        source=input_path,
        classes=[MOTORCYCLE_CLASS_ID],
        conf=conf,
        persist=True,
        stream=True,
        tracker="bytetrack.yaml",
        verbose=False,
    )

    for result in results_gen:
        frame = result.orig_img.copy()
        active_ids_this_frame = set()

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), track_id in zip(xyxy, ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                active_ids_this_frame.add(int(track_id))

                speed_px_s = tracker.update(int(track_id), frame_idx, cx, cy)
                if speed_px_s is not None:
                    max_speeds_px_s[int(track_id)] = max(
                        max_speeds_px_s.get(int(track_id), 0.0), speed_px_s
                    )
                    label_text = px_per_s_to_label(speed_px_s, meters_per_pixel)
                else:
                    label_text = "measuring..."

                draw_tag(frame, x1, y1, x2, y2, track_id, label_text)

        tracker.prune(active_ids_this_frame)
        writer.write(frame)

        frame_idx += 1
        if progress_callback and total_frames:
            progress_callback(min(frame_idx / total_frames, 1.0))

    cap.release()
    writer.release()
    return out_path, max_speeds_px_s, fps


def main():
    st.set_page_config(page_title="Bike Speed Tagger", layout="centered")
    st.title("🏁 Bike Speed Tagger")
    st.write(
        "Upload a motorcycle racing video. Each detected bike gets a tracked ID "
        "and a live speed tag based on how fast it moves across the frame."
    )

    with st.expander("⚠️ Important: how to read the speed numbers", expanded=True):
        st.markdown(
            "- No real-world calibration is set up, so speed is shown as **relative "
            "pixels/second**, not a validated km/h figure.\n"
            "- This works best on **static or fixed cameras** (trackside, drone hover, "
            "overhead). If the camera **pans/follows** the bike (common in race "
            "broadcasts), the bike barely moves in-frame even at high real speed, so "
            "the number will read low — that's a camera-motion limitation, not a bug.\n"
            "- You can optionally set a rough meters-per-pixel guess below to get an "
            "*approximate* km/h instead — treat it as a ballpark, not a measurement."
        )

    st.sidebar.header("Settings")
    model_choice = st.sidebar.selectbox("Detection model", list(MODEL_OPTIONS.keys()))
    conf = st.sidebar.slider("Detection confidence threshold", 0.1, 0.9, 0.35, 0.05)
    window_frames = st.sidebar.slider(
        "Speed smoothing window (frames)", 5, 60, 15,
        help="More frames = smoother but laggier speed readings."
    )
    use_calibration = st.sidebar.checkbox("I want to set an approximate scale (rough km/h)", value=True)
    meters_per_pixel = None
    if use_calibration:
        meters_per_pixel = st.sidebar.number_input(
            "Approx. meters per pixel (guess)", min_value=0.0, value=0.05, step=0.01,
            format="%.3f",
            help="E.g. if a bike that's ~2m long looks ~40px wide, that's ~0.05 m/px."
        )

    uploaded = st.file_uploader("Upload a racing video", type=["mp4", "mov", "avi", "mkv"])

    if uploaded is not None:
        st.video(uploaded)

        if st.button("Process video", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp_in:
                tmp_in.write(uploaded.read())
                input_path = tmp_in.name

            progress_bar = st.progress(0.0, text="Processing...")

            def on_progress(frac):
                progress_bar.progress(frac, text=f"Processing... {frac*100:.0f}%")

            try:
                out_path, max_speeds_px_s, fps = process_video(
                    input_path=input_path,
                    weights_name=MODEL_OPTIONS[model_choice],
                    conf=conf,
                    window_frames=window_frames,
                    meters_per_pixel=meters_per_pixel,
                    progress_callback=on_progress,
                )
            except Exception as e:
                st.error(f"Processing failed: {e}")
                return

            progress_bar.progress(1.0, text="Done")
            st.success("Done! Annotated video below.")
            st.video(out_path)

            with open(out_path, "rb") as f:
                st.download_button(
                    "Download annotated video", f, file_name="annotated_bike_speeds.mp4",
                    mime="video/mp4",
                )

            if max_speeds_px_s:
                st.subheader("Peak speed per bike (this clip)")
                rows = []
                for tid, spx in sorted(max_speeds_px_s.items(), key=lambda kv: -kv[1]):
                    rows.append({"Bike ID": tid, "Peak speed": px_per_s_to_label(spx, meters_per_pixel)})
                st.table(rows)


if __name__ == "__main__":
    main()
