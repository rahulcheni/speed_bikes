# 🏁 Bike Speed Tagger

Upload a motorcycle racing video and get back an annotated version where each
bike is tracked with a stable ID and a live, on-screen speed tag.

Built with **YOLOv8** (detection) + **ByteTrack** (tracking) + **Streamlit**
(web UI).

---

## Contents

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
  - [Windows 11](#windows-11)
  - [macOS / Linux](#macos--linux)
  - [VS Code setup](#vs-code-setup-optional)
- [Running the app](#running-the-app)
- [Configuration options](#configuration-options)
- [⚠️ Important limitations](#️-important-limitations)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Running the tests](#running-the-tests)

---

## How it works

1. **Detection** — YOLOv8 (pretrained on COCO) finds motorcycles in each frame.
2. **Tracking** — ByteTrack assigns a stable ID to each bike across frames,
   so "Bike 1" stays "Bike 1" as it moves through the clip.
3. **Speed** — for each tracked bike, the app measures how far its center
   point moved (in pixels) over a short rolling time window, divided by
   elapsed time → pixels/second. Optionally, you can supply a rough
   meters-per-pixel scale to convert that into an approximate km/h.

---

## Requirements

- Python **3.10, 3.11, or 3.12** (3.13 not yet well-supported by some ML
  packages — stick to 3.11 if you're installing fresh)
- ~3–5 GB free disk space (PyTorch is the biggest dependency)
- Internet access on first run (to download YOLOv8 weights, a few MB to
  ~50MB depending on model size chosen)

---

## Installation

### Windows 11

1. **Install Python** from [python.org/downloads](https://www.python.org/downloads/).
   During setup, check **"Add python.exe to PATH"** — easy to miss, and
   everything below depends on it.

   Verify in PowerShell:
   ```powershell
   python --version
   pip --version
   ```

2. **Open PowerShell in the project folder.** In File Explorer, navigate
   into the folder, type `powershell` in the address bar, hit Enter.

3. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

   If you see:
   ```
   ... cannot be loaded because running scripts is disabled on this system.
   ```
   PowerShell's execution policy is blocking it. Fix for the current
   terminal session only:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```
   Or fix it permanently for your user account (run once, accept the
   prompt):
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
   Then retry `venv\Scripts\activate`. You should see `(venv)` appear at
   the start of your prompt.

4. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   This takes a few minutes (PyTorch is a large download). See
   [Troubleshooting](#troubleshooting) if `lapx` fails to build.

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### VS Code setup (optional)

1. Install the **Python extension** (by Microsoft) from the Extensions
   panel.
2. `File → Open Folder...` → select this project folder.
3. `Ctrl+Shift+P` → **"Python: Select Interpreter"** → pick the one at
   `.\venv\Scripts\python.exe` (Windows) or `./venv/bin/python` (macOS/Linux).
   New integrated terminals will then auto-activate the venv.
4. Run the app from the integrated terminal (see below) — Streamlit apps
   don't run correctly via the "▶ Run Python File" button, since that just
   executes the script top-to-bottom instead of starting the Streamlit
   server.
5. Optional one-click run: `Ctrl+Shift+P` → "Tasks: Configure Task" →
   "Create tasks.json", then set:
   ```json
   {
     "version": "2.0.0",
     "tasks": [
       {
         "label": "Run Streamlit App",
         "type": "shell",
         "command": "streamlit run app.py",
         "problemMatcher": [],
         "group": { "kind": "build", "isDefault": true }
       }
     ]
   }
   ```
   Then run anytime with `Ctrl+Shift+B`.

---

## Running the app

With the virtual environment active (`(venv)` showing in your prompt):

```bash
streamlit run app.py
```

If `streamlit` isn't recognized as a command, run it via Python directly
instead — this sidesteps PATH issues entirely:
```bash
python -m streamlit run app.py
```

This opens your browser to `http://localhost:8501`. Allow the app through
Windows Firewall if prompted — Streamlit runs a local web server.

Upload a video, click **Process video**, and wait for the progress bar.
The first run will also download YOLOv8 weights in the background.

---

## Configuration options

All available in the sidebar while the app is running:

| Setting | What it does |
|---|---|
| **Detection model** | `yolov8n` (fastest), `yolov8s` (balanced), `yolov8m` (most accurate, slowest) |
| **Detection confidence threshold** | Higher = fewer false positives, but may miss harder-to-see bikes |
| **Speed smoothing window** | More frames = smoother but laggier speed readings |
| **Approximate scale (rough km/h)** | Optional checkbox + meters-per-pixel guess to convert px/s into an estimated km/h (see limitations below) |

To raise Streamlit's default 200MB upload limit for longer clips:
```bash
streamlit run app.py --server.maxUploadSize 1000
```
(value in MB)

To use an NVIDIA GPU instead of CPU, install the CUDA build of PyTorch
*before* installing the rest of the requirements:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## ⚠️ Important limitations

There's no real-world calibration built in — no reference distance was
provided for this project — so keep these in mind:

- **Default output is relative speed (px/s)**, not a validated km/h figure.
  Good for comparing bikes within the same clip (who's pulling away, who's
  braking), not for citing an exact speed.
- **Optional km/h is a rough estimate**, not a measurement. Accuracy
  depends entirely on how good your meters-per-pixel guess is.
- **Camera motion matters a lot.** This approach assumes pixel movement
  reflects real movement. That holds for a **static or slow-panning fixed
  camera** (trackside, drone hover, overhead shot). It breaks down on
  **broadcast-style footage where the camera follows the bike**, since the
  bike then stays roughly centered in frame regardless of real speed —
  expect artificially low or erratic readings on panned footage.
- **Perspective isn't corrected.** A bike moving at constant real speed
  will appear to cover more pixels/second when close to the camera than
  far away.

If you need genuinely accurate km/h, that requires real calibration —
known real-world distances mapped to pixel coordinates (e.g. track-width
markings, lane lines, or a homography from multiple reference points),
ideally on a fixed camera. That's a larger follow-up project.

---

## Troubleshooting

**`streamlit : The term 'streamlit' is not recognized...`**
The virtual environment likely isn't activated in this terminal, or
streamlit was installed to a different Python than the one on your PATH.
Activate the venv (`venv\Scripts\activate`), then confirm with
`pip show streamlit`. If it's installed but still not recognized, run via
`python -m streamlit run app.py` instead.

**`... cannot be loaded because running scripts is disabled on this system`**
PowerShell execution policy is blocking `Activate.ps1`. Run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that
terminal, then retry activation.

**`lapx` fails to build / mentions Microsoft Visual C++ 14.0**
Install the [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
(select the "Desktop development with C++" workload), then re-run
`pip install -r requirements.txt`. Alternatively, switch to Python 3.11,
which more reliably has prebuilt wheels available.

**Upload fails on a long video**
Raise Streamlit's upload limit:
`streamlit run app.py --server.maxUploadSize 1000`

**Speed readings look too low / inconsistent**
Check whether your footage pans with the bike — see
[Important limitations](#️-important-limitations) above.

---

## Project structure

```
.
├── app.py                          # Streamlit UI + video processing pipeline
├── speed_utils.py                  # Speed-tracking math + on-frame drawing (no ML/UI deps)
├── requirements.txt                # Python dependencies
├── test_speed_utils.py             # Unit tests for the speed math
├── test_pipeline_without_yolo.py   # End-to-end pipeline test using a synthetic video
├── make_synthetic_video.py         # Generates the synthetic test video
└── README.md
```

## Running the tests

```bash
python test_speed_utils.py
python make_synthetic_video.py
python test_pipeline_without_yolo.py
```

These don't require YOLO/Ultralytics to be installed — they validate the
speed math and the video I/O/drawing pipeline independently using a
synthetic clip with a known, verifiable speed.
