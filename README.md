# HawkSight

HawkSight watches a live camera feed and alerts you when it sees a gas cylinder.
It uses a YOLO object-detection model and comes in two forms:

- **Desktop app** (`hawksight_app.py`): live video with green boxes, a red
  detection light with "How sure", screenshots, a replay of the last 5–60
  seconds, a ⚙ Settings window (camera, model, confidence and replay time),
  and a detection log.
- **Command-line tool** (`hawksight.py`): a plain OpenCV preview window.

## Project layout

| Path | What it is |
|------|------------|
| `hawksight_app.py` | Desktop app (tkinter) |
| `hawksight.py` | Command-line tool |
| `src/core.py` | Camera capture, detection, frame annotation, background processing |
| `hawksight_custom.pt` | Fine-tuned gas-cylinder model, used by default (see [Model](#model)) |
| `assets/` | Logo and window icon |
| `tests/` | Automated tests (fake camera and model; no webcam or internet needed) |
| `requirements.txt` | Exact package versions |

## Model

`hawksight_custom.pt` is **YOLOv8n fine-tuned on a Roboflow gas-cylinder dataset**.

| | |
|---|---|
| Base model | YOLOv8n |
| Classes | 1: `gas_cylinder` |
| Accuracy | **71.6% mAP50-95** on a held-out test set |

The app shows each detection as "Gas Cylinder". You can also run the stock
**YOLOv8n** model (`yolov8n.pt`), which uses the COCO "bottle" class as a rough
stand-in for cylinders. It is also the fallback when `hawksight_custom.pt` is missing.

`yolov8n.pt` is not stored in the repo. The first time you start with YOLOv8n,
HawkSight downloads it (about 6 MB) from the official Ultralytics GitHub release
and shows "Downloading yolov8n.pt…". This needs an internet connection once; if the
download fails, the log says so and Start works again.

## Setup (once)

HawkSight runs in its own virtual environment so its packages can't clash with
other Python projects:

```powershell
cd C:\Users\Majed\HawkSight
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Use `opencv-python`, never `opencv-python-headless`. The headless build has no
window support, so the command-line preview fails with it installed.

## Run

```powershell
# Desktop app (no console window)
.venv\Scripts\pythonw.exe hawksight_app.py

# Command-line tool (press Q in the preview window to quit)
.venv\Scripts\python.exe hawksight.py
.venv\Scripts\python.exe hawksight.py --source 1 --conf 0.5
.venv\Scripts\python.exe hawksight.py --source video.mp4
```

The command-line tool uses the same detection pipeline and defaults as the desktop app.

| Option | Meaning | Default |
|--------|---------|---------|
| `--source` | Camera number (0, 1, …) or a video file path | `0` |
| `--model` | Model weights file | `hawksight_custom.pt` (`yolov8n.pt` if missing) |
| `--conf` | Confidence threshold, limited to 0.05–0.95 | `0.65` |

Only load model files you trust: loading a `.pt` file can run code.

**Desktop shortcut:** `HawkSight.lnk` on the desktop runs `HawkSight.vbs`, which starts
the desktop app with the `.venv` Python.

## Using the desktop app

Click the **⚙** icon at the top right to open **Settings**. It is a small
window that stays above the app, with two tabs: **General** holds the settings
below (steps 1–3, plus **Replay time**) and **Controls** holds the keyboard
shortcuts (see [Keyboard shortcuts](#keyboard-shortcuts)). Clicking ⚙ again
brings the same window back to the front, and **Close** hides it. The settings
keep their values while the window is closed.

1. Under **Camera**, pick a camera. HawkSight looks for cameras when it opens and
   lists each one as "Camera 0", "Camera 1", … (the number Windows gives it).
   Camera 0 is shown as "(laptop)" because on a laptop it is the built-in camera.
   If no camera is found, HawkSight still offers the laptop camera, and on Windows
   it retries with Media Foundation when DirectShow can't open a camera. Plugged
   in a camera later? Press **⟳ Find cameras**. You can switch cameras while the
   camera is on: the old one is released and the new one starts (a camera takes a
   few seconds to open).
2. Under **What to look for**, pick a detector:
   **HawkSight (best for cylinders)** (`hawksight_custom.pt`, only listed when
   the file exists) or **Basic YOLOv8n (spots bottles)**, which uses the stock
   COCO "bottle" class as a stand-in for cylinders. This choice is locked while
   the camera is on; press Stop to change it.
3. **How sure before it alerts** sets the confidence threshold (default 65 %).
   **Replay time** sets how many seconds Replay keeps: 5 to 60 in steps of 5
   (default 15), with the slider or the **−** / **+** buttons. It applies at
   once (a shorter time drops the oldest footage right away) and is remembered
   in `settings.json` next to the app (git-ignored). Delete that file to go back
   to 15 s and the default keys.
4. Press the green **▶ Start** button in the top bar (or `S`). The camera takes
   a few seconds to open; then the button turns into a red **■ Stop** (or `X`).

### Keyboard shortcuts

These are the default keys. The status bar always shows the current ones.

| Key | Action |
|-----|--------|
| `S` | Start |
| `X` | Stop |
| `P` | Screenshot while the camera is on, saved to `snapshots/` (git-ignored) |
| `R` | Replay the last 15 seconds (set under **Replay time**) |
| `C` | Continue live (end the replay) |
| `F9` | Toggle full screen |
| `Esc` | Exit full screen (fixed) |

To change a key, open **⚙ Settings › Controls** and click the key next to an
action. It shows "Press a key…"; the next key you press becomes the new
shortcut and works right away. **Esc** cancels; Shift, Ctrl and Alt on their
own are ignored. A key already used by another action is refused with a
warning (a letter counts as the same key in upper and lower case). **Reset to
defaults** puts every key back. Changed keys are saved in `settings.json` and
still work with Caps Lock on. As before, a shortcut does nothing while its
button is greyed out. Esc can't be changed because it cancels a key change.

Two buttons at the top of the window:
- **◉ Screenshot** saves the current frame (with its boxes) to `snapshots/`.
  It works while the camera is on, and the status bar confirms each save.
  The newest screenshot also appears at the bottom right of the sidebar under
  a **Screenshot** title, with the time it was taken; click it to open it.
- **⏪ Replay last 15s** plays the last 15 seconds (or your **Replay time**)
  in the main video area, at their real speed, with a red "REPLAY 0:05 / 0:15"
  tag. It loops until you press the big green **▶ CONTINUE LIVE** button that
  appears in the sidebar under "Show log" (or `C`).
  Detection keeps running in the background during a replay. Replay still works
  after Stop and starts fresh on the next Start. It keeps only the frames the
  detector processed, so on a slow PC (low FPS) it will look choppy.

The top bar holds the logo, **▶ Start / ■ Stop**, **◉ Screenshot**,
**⏪ Replay**, the FPS and camera status, and **⚙** (Settings). Settings
itself has no keyboard shortcut.

The sidebar has these parts, from the top:
- **Light + How sure:** a small light that blinks red while a gas cylinder is
  spotted, next to how sure the detector is (for example 87 %). Grey means
  nothing is spotted or the camera is off.
- **Show log:** hidden until clicked. Lists sightings, photos, detector and
  camera changes, and problems.

If something goes wrong (camera won't open, detector won't load or download),
the video area says what happened and what to do next in plain words.

## How detection works

- A background thread reads the camera and keeps only the newest frame, so
  detection never works on old, buffered video.
- Each frame goes through the model. A cylinder counts only after it has been
  seen in **5 frames in a row**, which filters out one-frame false alarms.
- A box that covers more than 90 % of the picture is ignored. The custom model
  sometimes marks the whole frame (for example a plain ceiling) as a cylinder;
  a real cylinder only fills the frame when held against the lens.
- Confirmed cylinders get a green box and confidence label, and the alert
  light and the video border blink.
- If the model fails to load or the camera can't open, the video area explains
  the problem, the log has the details, and Start works again.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

## Known issues

- In the command-line preview, the window title shows `\u2014` instead of a dash.
- The Camera dropdown shows camera numbers, not device names: OpenCV can't read
  names, and listing them would need an extra package. Up to 6 cameras (0–5)
  are checked.

## Sanad's AI brain (optional, runs on your computer)

1. Install Ollama from https://ollama.com/download
2. Run `ollama pull qwen3:4b-instruct` (about 2.5 GB, once)
3. Start HawkSight as usual

Without Ollama, Sanad falls back to simple keyword replies.

## Talking to Sanad (optional, Windows)

1. `python -m pip install -r requirements-voice.txt`
2. `python -m sanad.voice` downloads the speech model (about 480 MB, once)
   and tests the microphone and speakers
3. In HawkSight press the microphone button (or V), speak Arabic or English,
   and stop talking. Sanad answers aloud.

For spoken Arabic answers Windows needs an Arabic voice: Settings > Time &
language > Speech > Add voices. Audio is never saved or sent anywhere.
