# Bike Speed Tagger

Upload a motorcycle racing video, and each bike gets a tracked ID with a
live, on-screen speed tag.

## How it works

1. **Detection** — YOLOv8 (pretrained on COCO) finds motorcycles in each frame.
2. **Tracking** — ByteTrack (bundled with Ultralytics) assigns a stable ID to
   each bike across frames, so "Bike 1" stays "Bike 1" even as it moves.
3. **Speed** — for each tracked bike, we measure how far its center point
   moved (in pixels) over a short rolling time window, and divide by elapsed
   time → pixels/second. This is shown directly, or converted to an
   *approximate* km/h if you supply a rough meters-per-pixel guess.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads YOLOv8 weights automatically (needs internet access).
Use the model picker in the sidebar to trade off speed vs. accuracy
(`yolov8n` fastest, `yolov8m` most accurate).

## ⚠️ Read this before trusting the numbers

**There is no real-world calibration in this setup**, since no reference
distance was provided. That means:

- **Default output is relative speed (px/s)**, not a validated km/h figure.
  Useful for *comparing* bikes in the same shot (who's pulling away, who's
  braking) — not for citing an exact speed.
- **Optional rough km/h**: if you check "I want to set an approximate scale"
  in the sidebar and guess a meters-per-pixel value (e.g. from a bike's known
  length in pixels), you'll get a ballpark km/h. Treat this as a rough
  estimate, not a measurement — accuracy depends entirely on how good your
  guess is, and on the camera not panning/zooming.
- **Camera motion is the big one.** This whole approach assumes pixel
  movement reflects real movement. That's true for a **static or
  slow-panning fixed camera** (trackside, drone hover, overhead shot). It
  breaks down on **broadcast-style footage where the camera follows the
  bike**, because the bike then stays roughly centered in frame regardless
  of its real speed — the background moves instead. On panning shots, expect
  speed readings to look artificially low or erratic.
- **Perspective matters too.** A bike moving the same real speed will cover
  more pixels/second when it's close to the camera than when it's far away,
  unless the shot is roughly perpendicular to camera and at constant
  distance. There's no perspective correction here.

### If you need accurate, real km/h later
That requires actual calibration: known real-world distances mapped to pixel
coordinates (e.g. track-width markings, lane lines, or a homography from
multiple reference points), ideally on a fixed camera. That's a bigger
project — happy to build it if you get access to footage with visible
reference markers.

## Files

- `app.py` — Streamlit UI + video processing pipeline
- `speed_utils.py` — speed-tracking math and on-frame drawing (no ML/UI deps,
  independently unit-tested)
- `test_speed_utils.py` — unit tests for the speed math
- `test_pipeline_without_yolo.py` — validates the full video I/O + drawing
  pipeline using a synthetic video and a simple color-based detector
  (confirms correctness without needing YOLO installed)
- `make_synthetic_video.py` — generates that synthetic test video
