# Track Simple: Manual Drone Target Tracking

A lightweight visual tracking project for manually acquiring and tracking a target in a video stream. The repository contains two single-object tracking approaches, both started by drawing a bounding box around the target.

> This project is for visual tracking and visualization only. It does not command or control an aircraft, camera gimbal, or any external device.

## Visual Examples

<p align="center">
  <img src="assets/normal_drone_tracking.png" alt="Normal drone tracking example" width="48%" />
  <img src="assets/tiny_2px_tracking.png" alt="Extremely small target tracking example" width="48%" />
</p>

<p align="center">
  <b>Normal drone target</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Near-limit small target, approximately 2 visible pixels</b>
</p>

> **Important:** A target that is only about 2 pixels wide contains almost no visual detail. This should be treated as a stress case, not as guaranteed detection performance. Success depends heavily on contrast, stable camera motion, smooth target motion, limited blur, and maintaining a lock from earlier frames where the target was larger or clearer.

## What Is Included

| Script | Method | Best use case |
|---|---|---|
| `sky_target_tracker_csrt.py` | OpenCV CSRT | Fast CPU-friendly tracking for visible targets and rapid development |
| `ostrack_manual_roi_hud.py` | OSTrack Transformer tracker | More robust appearance tracking, especially when the target changes scale, pose, or background, at a higher compute cost |

Both scripts use manual ROI initialization. The operator draws the initial target bounding box, then the tracker updates the target position frame by frame.

## Repository Structure

```text
TRACK_SIMPLE/
├── .venv/                              # Local Python virtual environment
├── data/
│   └── demo.mp4                        # Example input video
├── OSTrack/                            # OSTrack source code
├── weights/
│   └── OSTrack_ep0300.pth.tar          # OSTrack checkpoint
├── sky_target_tracker_csrt.py          # OpenCV CSRT implementation
├── ostrack_manual_roi_hud.py           # OSTrack implementation
├── assets/
│   ├── normal_drone_tracking.png       # README example image
│   └── tiny_2px_tracking.png           # README example image
└── README.md
```

## Method 1: OpenCV CSRT

`sky_target_tracker_csrt.py` uses OpenCV's CSRT tracker after manual target selection.

### Pipeline

1. Open a video file or camera stream.
2. Draw a bounding box around the target.
3. Preprocess each frame with grayscale conversion, Gaussian blur, and CLAHE contrast enhancement.
4. Track the selected region using CSRT.
5. Display the tactical HUD, target brackets, guide lines, and Seeker View picture-in-picture crop.

### Advantages

- Runs on CPU without a GPU.
- Simple installation and fast startup.
- Good for clear, moderately sized targets.
- Easy to modify and debug.

### Limitations

- Can lose the target during strong appearance changes, heavy motion blur, occlusion, or long-term disappearance.
- Very small targets provide too little texture for reliable correlation-based tracking.

### Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install opencv-contrib-python numpy
```

### Run With a Video File

```powershell
python sky_target_tracker_csrt.py --source data/demo.mp4 --display-width 1000 --display-height 650
```

### Run With a Camera

```powershell
python sky_target_tracker_csrt.py --source 0 --width 1280 --height 720
```

### Controls

| Control | Action |
|---|---|
| Drag mouse + `ENTER` or `SPACE` | Select the initial target or re-lock target |
| `I` | Select a new target |
| `S` | Stop tracking and keep the video open |
| `R` | Reset tracker |
| `SPACE` | Pause or resume |
| `ESC` or `Q` | Exit |

## Method 2: OSTrack

`ostrack_manual_roi_hud.py` uses OSTrack, a deep Transformer-based single-object tracker. Like CSRT, it starts from a manually selected target ROI. It uses a trained checkpoint to compare the target template with later frames and estimate the new target location.

### Why Use OSTrack

- Better suited than a classical tracker when target appearance, scale, orientation, or local background changes substantially.
- Can be stronger for difficult visual sequences when sufficient compute is available.
- Supports the same manual click-to-track workflow used by the CSRT version.

### Tradeoffs

- Significantly heavier than CSRT.
- CPU-only operation can be slow, especially for high-resolution video.
- A CUDA-capable GPU is recommended for smoother real-time use.

### Run With CPU

```powershell
python ostrack_manual_roi_hud.py `
  --source data/demo.mp4 `
  --ostrack-dir .\OSTrack `
  --checkpoint .\weights\OSTrack_ep0300.pth.tar `
  --model-config vitb_256_mae_32x4_ep300 `
  --device cpu `
  --display-width 1000 `
  --display-height 650
```

### Run With GPU

Use the same command and replace:

```powershell
--device cpu
```

with:

```powershell
--device cuda
```

A compatible PyTorch and CUDA installation is required for GPU execution.

## CSRT vs. OSTrack

| Feature | CSRT | OSTrack |
|---|---|---|
| Tracking family | Classical correlation-filter tracker | Deep Transformer tracker |
| Initial target input | Manual bounding box | Manual bounding box |
| Typical compute | CPU-friendly | GPU recommended |
| Startup and simplicity | Very simple | Requires model code and checkpoint |
| Small-target behavior | Works only when useful image texture remains | Can be more robust, but cannot recover information absent from a 2-pixel target |
| Best for | Fast local demos and clear targets | More challenging target appearance changes and offline or GPU-assisted tracking |

## Small-Target Tracking Notes

This repository performs **manual target acquisition and tracking**, not automatic drone detection. A tracker needs an initial visual target, and it generally cannot reliably initialize from only a couple of pixels.

For distant or tiny targets, improve the chance of keeping a lock by:

- Selecting the target while it is still larger and visually distinct.
- Using a high-resolution source video.
- Keeping exposure short enough to reduce motion blur.
- Maintaining good target-to-background contrast.
- Avoiding sudden camera motion and long occlusions.
- Using OSTrack with GPU acceleration when sequence complexity is high.

## Suggested Workflow

1. Start with `sky_target_tracker_csrt.py` to validate the video source, manual ROI selection, HUD behavior, and target visibility.
2. Move to `ostrack_manual_roi_hud.py` when CSRT loses targets due to scale changes, pose changes, or background variation.
3. Evaluate both methods on the same clips using target size, track continuity, re-lock frequency, and runtime FPS.

## License and Attribution

Add the license that applies to this repository before publishing it. Keep the OSTrack source and checkpoint usage aligned with the license and citation requirements of the upstream OSTrack project.
