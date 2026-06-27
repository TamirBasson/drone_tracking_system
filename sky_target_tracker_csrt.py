#!/usr/bin/env python3
"""
Sky Target Tracker - manual ROI + OpenCV CSRT

Pipeline:
1. The user selects an initial bounding box (BB) with the mouse.
2. Each frame is converted to grayscale, lightly Gaussian blurred, and enhanced with CLAHE.
3. OpenCV CSRT tracks the selected BB frame by frame.
4. A tactical-style HUD, reticle, target line, and seeker picture-in-picture are drawn for visualization.

Visual tracking only. This script does not command or control any external device.

Install:
    pip install opencv-contrib-python numpy

Examples:
    python sky_target_tracker_csrt.py --source data/demo.mp4
    python sky_target_tracker_csrt.py --source 0 --width 1280 --height 720

Controls:
    Drag mouse + ENTER/SPACE : select initial target / re-lock target
    I                        : select a new target
    S                        : stop tracking, keep video open
    R                        : reset tracker
    SPACE                    : pause/resume
    ESC or Q                 : exit
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np


# ----------------------------- Visual configuration -----------------------------
HUD_GREEN = (0, 255, 0)
HUD_DARK = (0, 28, 0)
TARGET_RED = (0, 0, 255)
HUD_LINE_TYPE = cv2.LINE_AA
WINDOW_NAME = "Sky Target Tracker - CSRT"
SELECT_WINDOW_NAME = "Select target and press ENTER or SPACE"


@dataclass
class RuntimeConfig:
    source: Union[int, str]
    loop_video: bool = True
    requested_width: int = 1280
    requested_height: int = 720
    frames_to_skip: int = 0
    clahe_clip_limit: float = 3.0
    clahe_grid_size: int = 8
    gaussian_kernel_size: int = 5
    pip_size: int = 360
    pip_margin: int = 14
    reticle_alpha: float = 1.0
    display_max_width: int = 1280
    display_max_height: int = 720


# ----------------------------- Drawing utilities -----------------------------
def draw_hud_line(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int] = HUD_GREEN,
    outline_color: Tuple[int, int, int] = HUD_DARK,
    thickness: int = 1,
    outline_extra: int = 2,
) -> None:
    cv2.line(img, pt1, pt2, outline_color, thickness + outline_extra, HUD_LINE_TYPE)
    cv2.line(img, pt1, pt2, color, thickness, HUD_LINE_TYPE)


def draw_hud_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_face: int,
    font_scale: float,
    color: Tuple[int, int, int] = HUD_GREEN,
    thickness: int = 1,
    outline_color: Tuple[int, int, int] = HUD_DARK,
    outline_extra: int = 2,
) -> None:
    cv2.putText(
        img,
        text,
        org,
        font_face,
        font_scale,
        outline_color,
        thickness + outline_extra,
        HUD_LINE_TYPE,
    )
    cv2.putText(img, text, org, font_face, font_scale, color, thickness, HUD_LINE_TYPE)


def draw_hud_rectangle(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int] = HUD_GREEN,
    thickness: int = 1,
    outline_color: Tuple[int, int, int] = HUD_DARK,
    outline_extra: int = 2,
) -> None:
    cv2.rectangle(img, pt1, pt2, outline_color, thickness + outline_extra, HUD_LINE_TYPE)
    cv2.rectangle(img, pt1, pt2, color, thickness, HUD_LINE_TYPE)


def draw_hud_polyline(
    img: np.ndarray,
    pts: list[Tuple[int, int]],
    is_closed: bool = False,
    color: Tuple[int, int, int] = HUD_GREEN,
    thickness: int = 1,
    outline_color: Tuple[int, int, int] = HUD_DARK,
    outline_extra: int = 2,
) -> None:
    pts_array = np.asarray(pts, dtype=np.int32)
    cv2.polylines(img, [pts_array], is_closed, outline_color, thickness + outline_extra, HUD_LINE_TYPE)
    cv2.polylines(img, [pts_array], is_closed, color, thickness, HUD_LINE_TYPE)



def draw_hud_dashed_rectangle(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int] = HUD_GREEN,
    thickness: int = 2,
    dash_length: int = 9,
    gap_length: int = 6,
) -> None:
    """Draw a green, black-outlined dashed rectangle used by the reference HUD."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(pt1[0])), max(0, int(pt1[1]))
    x2, y2 = min(w - 1, int(pt2[0])), min(h - 1, int(pt2[1]))
    if x2 <= x1 or y2 <= y1:
        return

    step = max(1, dash_length + gap_length)
    for x in range(x1, x2, step):
        draw_hud_line(img, (x, y1), (min(x + dash_length, x2), y1), color, thickness, outline_extra=2)
        draw_hud_line(img, (x, y2), (min(x + dash_length, x2), y2), color, thickness, outline_extra=2)

    for y in range(y1, y2, step):
        draw_hud_line(img, (x1, y), (x1, min(y + dash_length, y2)), color, thickness, outline_extra=2)
        draw_hud_line(img, (x2, y), (x2, min(y + dash_length, y2)), color, thickness, outline_extra=2)


def hud_scale(frame: np.ndarray) -> float:
    """Scale HUD geometry proportionally to a 1280x720 reference frame."""
    h, w = frame.shape[:2]
    return max(0.52, min(w / 1280.0, h / 720.0))


def draw_centered_hud_text(
    img: np.ndarray,
    text: str,
    center_x: int,
    y: int,
    font_face: int,
    font_scale: float,
    thickness: int = 1,
) -> None:
    (text_w, _), _ = cv2.getTextSize(text, font_face, font_scale, thickness)
    draw_hud_text(img, text, (center_x - text_w // 2, y), font_face, font_scale, thickness=thickness)


def draw_corner_brackets(
    img: np.ndarray,
    center: Tuple[int, int],
    half_width: int,
    half_height: int,
    corner_length: int,
    thickness: int = 2,
) -> None:
    """Draw four open L-shaped corners without a closing bounding-box line."""
    cx, cy = center
    x1, x2 = cx - half_width, cx + half_width
    y1, y2 = cy - half_height, cy + half_height

    corners = [
        [(x1 + corner_length, y1), (x1, y1), (x1, y1 + corner_length)],
        [(x2 - corner_length, y1), (x2, y1), (x2, y1 + corner_length)],
        [(x1 + corner_length, y2), (x1, y2), (x1, y2 - corner_length)],
        [(x2 - corner_length, y2), (x2, y2), (x2, y2 - corner_length)],
    ]
    for points in corners:
        draw_hud_polyline(img, points, thickness=thickness, outline_extra=3)


def draw_reference_reticle(frame: np.ndarray) -> None:
    """
    Draw the fixed central aiming reference in the same format as the sample:
    four large corner brackets plus a compact cross around the screen centre.
    """
    h, w = frame.shape[:2]
    s = hud_scale(frame)
    cx, cy = w // 2, h // 2

    draw_corner_brackets(
        frame,
        center=(cx, cy),
        half_width=max(64, int(round(w * 0.105))),
        half_height=max(50, int(round(h * 0.127))),
        corner_length=max(20, int(round(34 * s))),
        thickness=max(1, int(round(2 * s))),
    )

    arm = max(26, int(round(66 * s)))
    gap = max(8, int(round(14 * s)))
    tick = max(18, int(round(48 * s)))
    thickness = max(1, int(round(2 * s)))

    draw_hud_line(frame, (cx - arm, cy), (cx - gap, cy), thickness=thickness, outline_extra=3)
    draw_hud_line(frame, (cx + gap, cy), (cx + arm, cy), thickness=thickness, outline_extra=3)
    draw_hud_line(frame, (cx, cy - tick), (cx, cy - gap), thickness=thickness, outline_extra=3)
    draw_hud_line(frame, (cx, cy + gap), (cx, cy + tick), thickness=thickness, outline_extra=3)

    cv2.circle(frame, (cx, cy), max(2, int(round(4 * s))), HUD_DARK, -1, HUD_LINE_TYPE)
    cv2.circle(frame, (cx, cy), max(1, int(round(2 * s))), HUD_GREEN, -1, HUD_LINE_TYPE)


def draw_target_tracking_overlay(
    frame: np.ndarray,
    target_xy: Tuple[int, int],
) -> None:
    """Draw target-aligned guide lines that stop at the lock frame, leaving the object unobstructed."""
    h, w = frame.shape[:2]
    tx = int(np.clip(target_xy[0], 0, w - 1))
    ty = int(np.clip(target_xy[1], 0, h - 1))
    s = hud_scale(frame)
    line_thickness = max(1, int(round(2 * s)))

    half_width = max(22, int(round(31 * s)))
    half_height = max(22, int(round(31 * s)))
    corner_length = max(10, int(round(15 * s)))

    left_end = max(0, tx - half_width)
    right_start = min(w - 1, tx + half_width)
    top_end = max(0, ty - half_height)
    bottom_start = min(h - 1, ty + half_height)

    # Match the reference behaviour: the green crosshair lines stop at the outer edge
    # of the target frame, so the object itself remains visible inside the brackets.
    if left_end > 0:
        draw_hud_line(frame, (0, ty), (left_end, ty), thickness=line_thickness, outline_extra=3)
    if right_start < w - 1:
        draw_hud_line(frame, (right_start, ty), (w - 1, ty), thickness=line_thickness, outline_extra=3)
    if top_end > 0:
        draw_hud_line(frame, (tx, 0), (tx, top_end), thickness=line_thickness, outline_extra=3)
    if bottom_start < h - 1:
        draw_hud_line(frame, (tx, bottom_start), (tx, h - 1), thickness=line_thickness, outline_extra=3)

    draw_corner_brackets(
        frame,
        center=(tx, ty),
        half_width=half_width,
        half_height=half_height,
        corner_length=corner_length,
        thickness=line_thickness,
    )


def crop_target(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
    margin_ratio: float = 0.25,
) -> Optional[np.ndarray]:
    """Extract a padded target crop from the original colour frame."""
    h, w = frame.shape[:2]
    x, y, bw, bh = bbox
    margin_x = max(8, int(bw * margin_ratio))
    margin_y = max(8, int(bh * margin_ratio))

    x1 = max(0, int(round(x)) - margin_x)
    y1 = max(0, int(round(y)) - margin_y)
    x2 = min(w, int(round(x + bw)) + margin_x)
    y2 = min(h, int(round(y + bh)) + margin_y)

    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


def resize_crop_to_fill(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize an image to fill a target rectangle while preserving its aspect ratio."""
    src_h, src_w = image.shape[:2]
    if src_w <= 0 or src_h <= 0:
        raise cv2.error("Invalid crop")

    scale = max(target_w / src_w, target_h / src_h)
    resized_w = max(target_w, int(round(src_w * scale)))
    resized_h = max(target_h, int(round(src_h * scale)))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC)

    x0 = max(0, (resized_w - target_w) // 2)
    y0 = max(0, (resized_h - target_h) // 2)
    return resized[y0:y0 + target_h, x0:x0 + target_w]


def draw_picture_in_picture(
    frame: np.ndarray,
    crop: Optional[np.ndarray],
    config: RuntimeConfig,
) -> None:
    """Large lower-right Seeker View panel matching the reference HUD format."""
    if crop is None or crop.size == 0:
        return

    h, w = frame.shape[:2]
    s = hud_scale(frame)

    pip_w = max(220, int(round(w * 0.285)))
    pip_h = max(160, int(round(h * 0.50)))
    pip_w = min(pip_w, w - 24)
    pip_h = min(pip_h, h - 44)

    margin_x = max(10, int(round(w * 0.012)))
    margin_y = max(10, int(round(h * 0.018)))
    x2 = w - margin_x
    y2 = h - margin_y
    x1 = x2 - pip_w
    y1 = y2 - pip_h
    if x1 < 0 or y1 < 0:
        return

    try:
        filled = resize_crop_to_fill(crop, pip_w, pip_h)
        frame[y1:y2, x1:x2] = filled

        # The sample has a dark picture frame rather than a bright green outer border.
        cv2.rectangle(frame, (x1, y1), (x2, y2), (28, 28, 28), max(1, int(round(2 * s))), HUD_LINE_TYPE)
        draw_hud_text(
            frame,
            "SEEKER VIEW",
            (x1 + max(10, int(round(12 * s))), y1 + max(24, int(round(31 * s)))),
            cv2.FONT_HERSHEY_DUPLEX,
            max(0.45, 0.68 * s),
            thickness=max(1, int(round(1.2 * s))),
            outline_extra=3,
        )
    except cv2.error:
        return


def draw_tactical_ui(
    frame: np.ndarray,
    bbox: Optional[Tuple[float, float, float, float]],
    tracking_active: bool,
    track_ok: bool,
    fps: float,
    frame_index: int,
    seeker_crop: Optional[np.ndarray],
    config: RuntimeConfig,
) -> None:
    """
    Render the reference-style HUD: status panels at the corners, a target-centred
    cross-line lock display, a fixed centre reticle, and the lower-right Seeker View.
    """
    del fps, frame_index  # Kept in the function signature so tracking logic does not change.

    h, w = frame.shape[:2]
    s = hud_scale(frame)
    font = cv2.FONT_HERSHEY_DUPLEX
    line_gap = max(20, int(round(24 * s)))
    heading_scale = max(0.48, 0.68 * s)
    detail_scale = max(0.42, 0.58 * s)
    heading_thickness = max(1, int(round(1.4 * s)))
    detail_thickness = max(1, int(round(1.1 * s)))

    left_x = max(18, int(round(w * 0.035)))
    top_y = max(32, int(round(h * 0.080)))
    right_x = int(round(w * 0.800))
    centre_x = w // 2

    target_locked = tracking_active and track_ok and bbox is not None
    status = "LOCKED" if target_locked else ("LOST" if tracking_active else "SEARCH")
    sensor_mode = "TRACKING" if target_locked else ("LOCK LOST" if tracking_active else "SEARCH")

    # Top-left: Target Selector and Target Tracking.
    draw_hud_text(frame, "TARGET SELECTOR", (left_x, top_y), font, heading_scale, thickness=heading_thickness)
    selector_lines = [
        'Class: "Drone"',
        "Generation: 1",
        'Lock key: "I"',
        "Version: 2",
    ]
    for index, line in enumerate(selector_lines, start=1):
        draw_hud_text(
            frame,
            line,
            (left_x, top_y + index * line_gap),
            font,
            detail_scale,
            thickness=detail_thickness,
        )

    tracking_y = top_y + 6 * line_gap
    draw_hud_text(frame, "TARGET TRACKING", (left_x, tracking_y), font, heading_scale, thickness=heading_thickness)
    tracking_lines = [
        f"Status: {status}",
        "Generation: 1",
        'Mode: "Tracking"',
        "Version: 2",
    ]
    for index, line in enumerate(tracking_lines, start=1):
        draw_hud_text(
            frame,
            line,
            (left_x, tracking_y + index * line_gap),
            font,
            detail_scale,
            thickness=detail_thickness,
        )

    # Top-centre developer banner: the layout matches the reference, while the project is branded correctly.
    draw_centered_hud_text(
        frame,
        "DESIGNER AND DEVELOPER",
        centre_x,
        top_y,
        font,
        heading_scale,
        thickness=heading_thickness,
    )
    draw_centered_hud_text(
        frame,
        ">>>>> SKY TARGET TRACKER, 2026 <<<<<",
        centre_x,
        top_y + line_gap + 2,
        font,
        detail_scale,
        thickness=detail_thickness,
    )

    # Top-right: test settings and tracker data.
    draw_hud_text(frame, "TEST SETTINGS", (right_x, top_y), font, heading_scale, thickness=heading_thickness)
    settings_lines = [
        "Source video: Color",
        "Seeker mode: Color",
        f"Frames to skip: {config.frames_to_skip}",
    ]
    for index, line in enumerate(settings_lines, start=1):
        draw_hud_text(
            frame,
            line,
            (right_x, top_y + index * line_gap),
            font,
            detail_scale,
            thickness=detail_thickness,
        )

    tracker_data_y = top_y + 5 * line_gap
    draw_hud_text(frame, "TRACKER DATA", (right_x, tracker_data_y), font, heading_scale, thickness=heading_thickness)
    if target_locked:
        x, y, bw, bh = bbox
        tx = int(round(x + bw / 2.0))
        ty = int(round(y + bh / 2.0))
        target_xy_text = f"Target XY: {tx}, {ty}"
    else:
        target_xy_text = "Target XY: ---, ---"
    draw_hud_text(
        frame,
        target_xy_text,
        (right_x, tracker_data_y + line_gap),
        font,
        detail_scale,
        thickness=detail_thickness,
    )

    # Fixed centre aiming reference, present in all sensor modes.
    draw_reference_reticle(frame)

    # A small dashed tracker-status window above the Seeker View.
    mini_w = max(34, int(round(w * 0.042)))
    mini_h = max(36, int(round(h * 0.072)))
    mini_x2 = w - max(24, int(round(w * 0.052)))
    mini_y1 = max(48, int(round(h * 0.380)))
    # draw_hud_dashed_rectangle(
    #     frame,
    #     (mini_x2 - mini_w, mini_y1),
    #     (mini_x2, mini_y1 + mini_h),
    #     thickness=max(1, int(round(2 * s))),
    #     dash_length=max(5, int(round(8 * s))),
    #     gap_length=max(4, int(round(5 * s))),
    # )

    if target_locked:
        draw_target_tracking_overlay(frame, (tx, ty))
        draw_picture_in_picture(frame, seeker_crop, config)

    # Bottom centre: Sensor Mode.
    draw_centered_hud_text(
        frame,
        f"SENSOR MODE: {sensor_mode}",
        centre_x,
        int(round(h * 0.800)),
        font,
        heading_scale,
        thickness=heading_thickness,
    )

    # Bottom-left: same compact single-line command guide as the reference HUD.
    commands_y = int(round(h * 0.885))
    draw_hud_text(frame, "TRACKER COMMANDS", (left_x, commands_y), font, heading_scale, thickness=heading_thickness)
    command_line = 'Target Box: "I"    Stop: "S"    Reset: "R"    Pause: "SPACE"    Exit: "ESC/Q"'
    draw_hud_text(
        frame,
        command_line,
        (left_x, commands_y + line_gap),
        font,
        max(0.36, 0.52 * s),
        thickness=detail_thickness,
    )


# ----------------------------- Tracker and video utilities -----------------------------
def create_csrt_tracker() -> cv2.Tracker:
    """Support both OpenCV legacy and newer CSRT factory locations."""
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    raise RuntimeError(
        "CSRT tracker is unavailable. Install the contrib build:\n"
        "  pip uninstall opencv-python opencv-contrib-python -y\n"
        "  pip install opencv-contrib-python"
    )


def preprocess_for_csrt(frame_bgr: np.ndarray, config: RuntimeConfig) -> np.ndarray:
    """Gaussian blur + CLAHE preprocessing, then return a BGR image for CSRT."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    k = config.gaussian_kernel_size
    if k < 1:
        k = 1
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=(config.clahe_grid_size, config.clahe_grid_size),
    )
    enhanced = clahe.apply(blurred)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def normalize_roi(roi: Tuple[float, float, float, float], frame_shape: Tuple[int, int, int]) -> Optional[Tuple[int, int, int, int]]:
    """Clamp and validate an ROI before tracker initialization."""
    x, y, bw, bh = [int(round(v)) for v in roi]
    h, w = frame_shape[:2]
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    bw = min(bw, w - x)
    bh = min(bh, h - y)
    if bw < 4 or bh < 4:
        return None
    return x, y, bw, bh


def fit_window_to_frame(window_name: str, frame_shape: Tuple[int, int, int], config: RuntimeConfig) -> None:
    """Fit an OpenCV window inside a practical display area while preserving aspect ratio."""
    frame_h, frame_w = frame_shape[:2]
    max_w = max(320, config.display_max_width)
    max_h = max(240, config.display_max_height)
    scale = min(max_w / frame_w, max_h / frame_h, 1.0)
    window_w = max(320, int(round(frame_w * scale)))
    window_h = max(240, int(round(frame_h * scale)))
    cv2.resizeWindow(window_name, window_w, window_h)


def select_target_roi(frame_bgr: np.ndarray, config: RuntimeConfig) -> Optional[Tuple[int, int, int, int]]:
    """Let the user drag a target BB. ESC/cancel returns None."""
    # Create a resizable, aspect-ratio-preserving selection window before selectROI.
    keep_ratio = getattr(cv2, "WINDOW_KEEPRATIO", 0)
    cv2.namedWindow(SELECT_WINDOW_NAME, cv2.WINDOW_NORMAL | keep_ratio)
    fit_window_to_frame(SELECT_WINDOW_NAME, frame_bgr.shape, config)

    selection_frame = frame_bgr.copy()
    cv2.putText(
        selection_frame,
        "Drag a bounding box around the target, then press ENTER or SPACE",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    roi = cv2.selectROI(SELECT_WINDOW_NAME, selection_frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(SELECT_WINDOW_NAME)
    return normalize_roi(roi, frame_bgr.shape)


def open_capture(config: RuntimeConfig) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(config.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input source: {config.source}")

    if isinstance(config.source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.requested_height)
    return cap


def read_frame(cap: cv2.VideoCapture, config: RuntimeConfig) -> Tuple[bool, Optional[np.ndarray]]:
    """Read one processed display frame while optionally skipping input frames."""
    ok, frame = cap.read()
    if not ok:
        return False, None

    for _ in range(config.frames_to_skip):
        ok, next_frame = cap.read()
        if not ok:
            break
        frame = next_frame
    return True, frame


# ----------------------------- Main loop -----------------------------
def parse_source(value: str) -> Union[int, str]:
    return int(value) if value.isdigit() else value


def parse_args() -> RuntimeConfig:
    parser = argparse.ArgumentParser(description="Manual ROI + CSRT visual tracker")
    parser.add_argument("--source", default="data/demo.mp4", help="Video path or camera index, for example 0")
    parser.add_argument("--no-loop", action="store_true", help="Do not restart a video when it ends")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    parser.add_argument("--skip", type=int, default=0, help="Number of frames to skip after each displayed frame")
    parser.add_argument("--clahe-clip", type=float, default=3.0, help="CLAHE clip limit")
    parser.add_argument("--clahe-grid", type=int, default=8, help="CLAHE grid size")
    parser.add_argument("--blur-kernel", type=int, default=5, help="Odd Gaussian kernel size")
    parser.add_argument("--display-width", type=int, default=1280, help="Maximum tracker window width on screen")
    parser.add_argument("--display-height", type=int, default=720, help="Maximum tracker window height on screen")
    args = parser.parse_args()

    return RuntimeConfig(
        source=parse_source(args.source),
        loop_video=not args.no_loop,
        requested_width=max(1, args.width),
        requested_height=max(1, args.height),
        frames_to_skip=max(0, args.skip),
        clahe_clip_limit=max(0.1, args.clahe_clip),
        clahe_grid_size=max(1, args.clahe_grid),
        gaussian_kernel_size=max(1, args.blur_kernel),
        display_max_width=max(320, args.display_width),
        display_max_height=max(240, args.display_height),
    )


def main() -> None:
    config = parse_args()

    if isinstance(config.source, str) and config.source != "" and not Path(config.source).exists():
        raise FileNotFoundError(f"Video file was not found: {config.source}")

    cap = open_capture(config)
    keep_ratio = getattr(cv2, "WINDOW_KEEPRATIO", 0)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | keep_ratio)

    tracker: Optional[cv2.Tracker] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    tracking_active = False
    track_ok = False
    paused = False
    frame_index = 0
    last_display_frame: Optional[np.ndarray] = None
    last_raw_frame: Optional[np.ndarray] = None
    fps = 0.0
    t_previous = time.perf_counter()

    # The first lock is selected immediately with the mouse, as requested.
    ok, first_frame = read_frame(cap, config)
    if not ok or first_frame is None:
        cap.release()
        cv2.destroyAllWindows()
        raise RuntimeError("Could not read the first frame from the input source.")

    frame_index = 1 + config.frames_to_skip
    last_raw_frame = first_frame.copy()
    fit_window_to_frame(WINDOW_NAME, first_frame.shape, config)
    initial_roi = select_target_roi(first_frame, config)
    if initial_roi is not None:
        tracker = create_csrt_tracker()
        tracker.init(preprocess_for_csrt(first_frame, config), initial_roi)
        bbox = tuple(float(v) for v in initial_roi)
        tracking_active = True
        track_ok = True

    try:
        while True:
            if not paused or last_display_frame is None:
                ok, frame = read_frame(cap, config)
                if not ok or frame is None:
                    if config.loop_video and isinstance(config.source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        tracker = None
                        bbox = None
                        tracking_active = False
                        track_ok = False
                        continue
                    break

                frame_index += 1 + config.frames_to_skip
                last_raw_frame = frame.copy()
                processed = preprocess_for_csrt(frame, config)

                if tracking_active and tracker is not None:
                    track_ok, updated_bbox = tracker.update(processed)
                    if track_ok:
                        bbox = tuple(float(v) for v in updated_bbox)
                    else:
                        bbox = None

                now = time.perf_counter()
                dt = max(now - t_previous, 1e-6)
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else 0.9 * fps + 0.1 * instant_fps
                t_previous = now

                display = frame.copy()
                seeker_crop = crop_target(frame, bbox) if (tracking_active and track_ok and bbox is not None) else None
                draw_tactical_ui(
                    display,
                    bbox=bbox,
                    tracking_active=tracking_active,
                    track_ok=track_ok,
                    fps=fps,
                    frame_index=frame_index,
                    seeker_crop=seeker_crop,
                    config=config,
                )
                last_display_frame = display

            cv2.imshow(WINDOW_NAME, last_display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                break
            if key == ord(" "):
                paused = not paused
                continue
            if key in (ord("s"), ord("S"), ord("r"), ord("R")):
                tracker = None
                bbox = None
                tracking_active = False
                track_ok = False
                continue
            if key in (ord("i"), ord("I")):
                # Select on the latest clean frame, without HUD overlays.
                if last_raw_frame is None:
                    continue
                clean_frame = last_raw_frame.copy()
                roi = select_target_roi(clean_frame, config)
                if roi is None:
                    continue

                tracker = create_csrt_tracker()
                tracker.init(preprocess_for_csrt(clean_frame, config), roi)
                bbox = tuple(float(v) for v in roi)
                tracking_active = True
                track_ok = True
                paused = False
                t_previous = time.perf_counter()

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
