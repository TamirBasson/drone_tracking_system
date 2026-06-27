#!/usr/bin/env python3
"""
OSTrack Manual-ROI Visual Tracker (Windows-compatible inference runner)

Single-object tracking pipeline:
    1. User selects an initial bounding box (BB) with the mouse.
    2. OSTrack encodes that target as a template.
    3. Every following frame is searched by the OSTrack Transformer.
    4. The predicted BB and a relative confidence score are rendered in a HUD.

This is visual tracking only. It does not send commands to a drone, gimbal,
weapon, vehicle, or any other external system.

Prerequisites
-------------
This file is a standalone runner, but OSTrack itself is an external research
repository with model source files and pretrained weights. Download/clone the
official OSTrack repository and download a checkpoint before running.

Typical Windows layout:
    C:/Users/tamir/Desktop/track/
      ostrack_manual_roi_hud.py
      data/demo.mp4
      OSTrack/                         # official repository
      weights/OSTrack_ep0300.pth.tar   # downloaded checkpoint

Example:
    python ostrack_manual_roi_hud.py --source data/demo.mp4 --ostrack-dir ./OSTrack --checkpoint ./weights/OSTrack_ep0300.pth.tar

Controls
--------
    Drag + ENTER/SPACE : select initial BB or select a new target
    I                  : re-select / re-lock target on the current frame
    S or R             : stop / reset tracking
    SPACE              : pause / resume
    ESC or Q           : exit

Notes
-----
* The default model input is the original RGB frame. This matches the
  pretrained model better than grayscale CLAHE preprocessing.
* --clahe is available for experiments, but it can reduce performance because
  the pretrained OSTrack weights were not trained on CLAHE-enhanced imagery.
* The displayed CONF value is the maximum of OSTrack's internal center score
  map. It is useful as a relative warning signal, not a calibrated probability.
"""

from __future__ import annotations

import argparse
import math
from copy import deepcopy
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import cv2
import numpy as np


# -----------------------------------------------------------------------------
# Visual configuration
# -----------------------------------------------------------------------------
HUD_GREEN = (0, 255, 0)
HUD_DARK = (8, 48, 8)
TARGET_RED = (0, 0, 255)
WARNING_AMBER = (0, 190, 255)
HUD_LINE_TYPE = cv2.LINE_AA
WINDOW_NAME = "Sky Target Tracker - OSTrack"
SELECT_WINDOW_NAME = "Select target and press ENTER or SPACE"


@dataclass
class RuntimeConfig:
    source: Union[int, str]
    ostrack_dir: Path
    checkpoint: Optional[Path]
    model_config: str
    device: str
    loop_video: bool = True
    requested_width: int = 1280
    requested_height: int = 720
    frames_to_skip: int = 0
    display_max_width: int = 1280
    display_max_height: int = 720
    pip_size: int = 260
    pip_margin: int = 28
    reticle_alpha: float = 0.45
    use_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    confidence_threshold: float = 0.0
    save_video: Optional[Path] = None


# -----------------------------------------------------------------------------
# HUD drawing utilities
# -----------------------------------------------------------------------------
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


def draw_dashed_rectangle(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int] = TARGET_RED,
    thickness: int = 2,
    dash_length: int = 8,
) -> None:
    h, w = img.shape[:2]
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(w - 1, pt2[0]), min(h - 1, pt2[1])
    if x2 <= x1 or y2 <= y1:
        return

    for x in range(x1, x2, dash_length * 2):
        cv2.line(img, (x, y1), (min(x + dash_length, x2), y1), color, thickness, HUD_LINE_TYPE)
        cv2.line(img, (x, y2), (min(x + dash_length, x2), y2), color, thickness, HUD_LINE_TYPE)

    for y in range(y1, y2, dash_length * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash_length, y2)), color, thickness, HUD_LINE_TYPE)
        cv2.line(img, (x2, y), (x2, min(y + dash_length, y2)), color, thickness, HUD_LINE_TYPE)


def draw_alpha_reticle(frame: np.ndarray, alpha: float) -> None:
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    offs = max(48, min(w, h) // 9)
    bracket_length = max(18, offs // 3)

    overlay = frame.copy()
    draw_hud_line(overlay, (0, cy), (cx - offs, cy), thickness=2, outline_extra=3)
    draw_hud_line(overlay, (cx + offs, cy), (w - 1, cy), thickness=2, outline_extra=3)
    draw_hud_line(overlay, (cx, 0), (cx, cy - offs), thickness=2, outline_extra=3)
    draw_hud_line(overlay, (cx, cy + offs), (cx, h - 1), thickness=2, outline_extra=3)

    brackets = [
        [(cx - offs + bracket_length, cy - offs), (cx - offs, cy - offs), (cx - offs, cy - offs + bracket_length)],
        [(cx + offs - bracket_length, cy - offs), (cx + offs, cy - offs), (cx + offs, cy - offs + bracket_length)],
        [(cx - offs + bracket_length, cy + offs), (cx - offs, cy + offs), (cx - offs, cy + offs - bracket_length)],
        [(cx + offs - bracket_length, cy + offs), (cx + offs, cy + offs), (cx + offs, cy + offs - bracket_length)],
    ]
    for bracket in brackets:
        draw_hud_polyline(overlay, bracket, thickness=2, outline_extra=3)

    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, frame)


def crop_target(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
    margin_ratio: float = 0.45,
) -> Optional[np.ndarray]:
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


def draw_picture_in_picture(frame: np.ndarray, crop: Optional[np.ndarray], pip_size: int, margin: int) -> None:
    if crop is None or crop.size == 0:
        return

    h, w = frame.shape[:2]
    pip_w = min(pip_size, max(100, w // 3))
    pip_h = min(pip_size, max(100, h // 3))
    x2, y2 = w - margin, h - margin
    x1, y1 = x2 - pip_w, y2 - pip_h
    if x1 < 0 or y1 < 25:
        return

    try:
        resized = cv2.resize(crop, (pip_w, pip_h), interpolation=cv2.INTER_CUBIC)
        frame[y1:y2, x1:x2] = resized
        draw_hud_rectangle(frame, (x1, y1), (x2, y2), thickness=2, outline_extra=3)
        draw_hud_text(frame, "SEEKER VIEW", (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, thickness=1)
    except cv2.error:
        return


def draw_tactical_ui(
    frame: np.ndarray,
    bbox: Optional[Tuple[float, float, float, float]],
    tracking_active: bool,
    confidence: Optional[float],
    confidence_ok: bool,
    fps: float,
    frame_index: int,
    seeker_crop: Optional[np.ndarray],
    device_label: str,
    config: RuntimeConfig,
) -> None:
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    military_font = cv2.FONT_HERSHEY_TRIPLEX

    draw_alpha_reticle(frame, config.reticle_alpha)
    draw_hud_text(frame, f"FPS: {fps:5.1f}", (24, 38), font, 0.62, thickness=1)
    draw_hud_text(frame, f"FRAME: {frame_index}", (24, 66), font, 0.62, thickness=1)
    draw_hud_text(frame, "TRACKER: OSTRACK", (24, 94), font, 0.62, thickness=1)
    draw_hud_text(frame, f"DEVICE: {device_label.upper()}", (24, 122), font, 0.52, thickness=1)

    if tracking_active and bbox is not None:
        x, y, bw, bh = [int(round(v)) for v in bbox]
        tx, ty = x + bw // 2, y + bh // 2
        box_color = TARGET_RED if confidence_ok else WARNING_AMBER
        draw_dashed_rectangle(frame, (x, y), (x + bw, y + bh), color=box_color, thickness=2)
        cv2.line(frame, (cx, cy), (tx, ty), box_color, 2, HUD_LINE_TYPE)
        cv2.circle(frame, (tx, ty), 4, box_color, -1, HUD_LINE_TYPE)
        draw_hud_text(
            frame,
            f"TARGET XY: {tx:04d}, {ty:04d}",
            (24, 152),
            military_font,
            0.68,
            thickness=1,
        )
        if confidence is not None:
            confidence_color = HUD_GREEN if confidence_ok else WARNING_AMBER
            draw_hud_text(
                frame,
                f"CONF: {confidence:.3f}",
                (24, 180),
                font,
                0.62,
                color=confidence_color,
                thickness=1,
            )

        if confidence_ok:
            status = "MODE: DEEP OPTICAL TRACKING | LOCK: ACTIVE"
            status_color = HUD_GREEN
        else:
            status = "MODE: DEEP OPTICAL TRACKING | LOCK: LOW CONF"
            status_color = WARNING_AMBER
        draw_hud_text(frame, status, (24, h - 44), font, 0.58, color=status_color, thickness=1)
        draw_hud_text(frame, "I: RE-SELECT | S/R: STOP | SPACE: PAUSE | ESC: EXIT", (24, h - 16), font, 0.48, thickness=1)
        draw_picture_in_picture(frame, seeker_crop, config.pip_size, config.pip_margin)
    else:
        draw_hud_text(frame, "MODE: TARGET SEARCH / MANUAL ROI REQUIRED", (24, h - 44), font, 0.58, thickness=1)
        draw_hud_text(frame, "DRAG BB + ENTER/SPACE | I: LOCK | S: STOP | R: RESET | ESC: EXIT", (24, h - 16), font, 0.48, thickness=1)


# -----------------------------------------------------------------------------
# OSTrack implementation wrapper
# -----------------------------------------------------------------------------
def prepare_model_frame(frame_bgr: np.ndarray, config: RuntimeConfig) -> np.ndarray:
    """Convert OpenCV BGR to RGB, optionally applying CLAHE to luminance only."""
    image_bgr = frame_bgr
    if config.use_clahe:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=(config.clahe_grid_size, config.clahe_grid_size),
        )
        enhanced_l = clahe.apply(l_channel)
        image_bgr = cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def sample_target_compat(
    image_rgb: np.ndarray,
    target_box: Union[list[float], Tuple[float, float, float, float]],
    search_area_factor: float,
    output_sz: Optional[int] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Extract and resize the OSTrack square crop without importing training-only packages.

    This is equivalent to OSTrack's ``sample_target`` for inference without masks.
    Keeping it local avoids loading jpeg4py, which OSTrack only needs for dataset training.
    """
    x, y, w, h = [float(v) for v in target_box]
    crop_size = int(math.ceil(math.sqrt(max(w * h, 1e-8)) * float(search_area_factor)))
    if crop_size < 1:
        raise ValueError("Target bounding box is too small to crop.")

    x1 = int(round(x + 0.5 * w - 0.5 * crop_size))
    y1 = int(round(y + 0.5 * h - 0.5 * crop_size))
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    image_h, image_w = image_rgb.shape[:2]
    x1_pad = max(0, -x1)
    y1_pad = max(0, -y1)
    x2_pad = max(x2 - image_w + 1, 0)
    y2_pad = max(y2 - image_h + 1, 0)

    crop = image_rgb[
        y1 + y1_pad:y2 - y2_pad,
        x1 + x1_pad:x2 - x2_pad,
        :,
    ]
    crop = cv2.copyMakeBorder(
        crop,
        y1_pad,
        y2_pad,
        x1_pad,
        x2_pad,
        cv2.BORDER_CONSTANT,
    )

    crop_h, crop_w = crop.shape[:2]
    attention_mask = np.ones((crop_h, crop_w), dtype=np.uint8)
    end_x = -x2_pad if x2_pad else None
    end_y = -y2_pad if y2_pad else None
    attention_mask[y1_pad:end_y, x1_pad:end_x] = 0

    if output_sz is None:
        return crop, 1.0, attention_mask.astype(bool)

    resize_factor = float(output_sz) / float(crop_size)
    crop = cv2.resize(crop, (int(output_sz), int(output_sz)), interpolation=cv2.INTER_LINEAR)
    attention_mask = cv2.resize(
        attention_mask,
        (int(output_sz), int(output_sz)),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    return crop, resize_factor, attention_mask


class OSTrackEngine:
    """Minimal OSTrack runtime with manual ROI initialization and CPU/GPU support.

    The official runtime hardcodes CUDA in several places. This wrapper keeps the
    official model, crop, candidate-elimination, and box-decoding logic but makes
    tensor placement explicit so it can also run on CPU for functional testing.
    """

    def __init__(self, repo_dir: Path, config_name: str, checkpoint: Path, device_request: str) -> None:
        if not repo_dir.exists():
            raise FileNotFoundError(f"OSTrack repository directory does not exist: {repo_dir}")
        if not (repo_dir / "lib" / "models" / "ostrack").is_dir():
            raise FileNotFoundError(
                f"{repo_dir} does not look like the official OSTrack repository. "
                "Expected: <repo>/lib/models/ostrack"
            )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"OSTrack checkpoint was not found: {checkpoint}")

        repo_string = str(repo_dir.resolve())
        if repo_string not in sys.path:
            sys.path.insert(0, repo_string)

        try:
            import torch
            from lib.config.ostrack.config import cfg, update_config_from_file
            from lib.models.ostrack import build_ostrack
            from lib.test.utils.hann import hann2d
            from lib.utils.box_ops import clip_box
            from lib.utils.ce_utils import generate_mask_cond
            from lib.utils.misc import NestedTensor
        except ImportError as exc:
            raise RuntimeError(
                "Could not import OSTrack dependencies. Install the Python packages "
                "listed in the setup instructions, then verify --ostrack-dir."
            ) from exc

        self.torch = torch
        self.sample_target = sample_target_compat
        self.clip_box = clip_box
        self.generate_mask_cond = generate_mask_cond
        self.NestedTensor = NestedTensor

        if device_request == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_request)
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("--device requested CUDA, but torch.cuda.is_available() is False.")

        config_path = repo_dir / "experiments" / "ostrack" / f"{config_name}.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"OSTrack config was not found: {config_path}")

        update_config_from_file(str(config_path))
        self.cfg = deepcopy(cfg)
        self.config_name = config_name

        self.template_factor = float(self.cfg.TEST.TEMPLATE_FACTOR)
        self.template_size = int(self.cfg.TEST.TEMPLATE_SIZE)
        self.search_factor = float(self.cfg.TEST.SEARCH_FACTOR)
        self.search_size = int(self.cfg.TEST.SEARCH_SIZE)
        self.feat_size = self.search_size // int(self.cfg.MODEL.BACKBONE.STRIDE)

        self.network = build_ostrack(self.cfg, training=False)
        checkpoint_blob = torch.load(str(checkpoint), map_location="cpu")
        state_dict = checkpoint_blob.get("net", checkpoint_blob)
        missing, unexpected = self.network.load_state_dict(state_dict, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch. Missing={missing}, unexpected={unexpected}")
        self.network.to(self.device)
        self.network.eval()

        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.output_window = hann2d(
            torch.tensor([self.feat_size, self.feat_size], dtype=torch.long), centered=True
        ).to(self.device)

        self.template: Optional[Any] = None
        self.box_mask_z: Optional[Any] = None
        self.state: Optional[list[float]] = None

    @property
    def device_label(self) -> str:
        return str(self.device)

    def _process_patch(self, image_patch: np.ndarray, attention_mask: np.ndarray) -> Any:
        torch = self.torch
        tensor = torch.from_numpy(np.ascontiguousarray(image_patch)).to(self.device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = ((tensor / 255.0) - self.mean) / self.std
        mask = torch.from_numpy(np.ascontiguousarray(attention_mask)).to(self.device, dtype=torch.bool).unsqueeze(0)
        return self.NestedTensor(tensor, mask)

    def _initial_box_in_template_crop(self, bbox: list[float], resize_factor: float) -> Any:
        """Map the initial BB into the normalized template crop coordinates."""
        torch = self.torch
        _, _, bw, bh = [float(value) for value in bbox]
        center = (self.template_size - 1) * 0.5
        scaled_w = bw * resize_factor
        scaled_h = bh * resize_factor
        box = torch.tensor(
            [center - 0.5 * scaled_w, center - 0.5 * scaled_h, scaled_w, scaled_h],
            dtype=torch.float32,
            device=self.device,
        )
        return (box / float(self.template_size)).view(1, 1, 4)

    def initialize(self, frame_rgb: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        initial_bbox = [float(value) for value in bbox]
        try:
            z_patch, resize_factor, z_mask = self.sample_target(
                frame_rgb, initial_bbox, self.template_factor, output_sz=self.template_size
            )
        except Exception as exc:
            raise RuntimeError(
                "OSTrack could not create a template crop. Select a larger, valid target BB."
            ) from exc

        self.template = self._process_patch(z_patch, z_mask)
        self.box_mask_z = None
        ce_locations = getattr(self.cfg.MODEL.BACKBONE, "CE_LOC", None)
        if ce_locations:
            template_bbox = self._initial_box_in_template_crop(initial_bbox, resize_factor).squeeze(1)
            self.box_mask_z = self.generate_mask_cond(self.cfg, 1, self.device, template_bbox)

        self.state = initial_bbox

    def _map_box_back(self, pred_box: list[float], resize_factor: float) -> list[float]:
        if self.state is None:
            raise RuntimeError("OSTrack has not been initialized.")
        prev_x, prev_y, prev_w, prev_h = self.state
        prev_cx = prev_x + 0.5 * prev_w
        prev_cy = prev_y + 0.5 * prev_h
        cx, cy, width, height = pred_box
        half_side = 0.5 * self.search_size / resize_factor
        real_cx = cx + (prev_cx - half_side)
        real_cy = cy + (prev_cy - half_side)
        return [real_cx - 0.5 * width, real_cy - 0.5 * height, width, height]

    def track(self, frame_rgb: np.ndarray) -> Tuple[Tuple[float, float, float, float], float]:
        if self.state is None or self.template is None:
            raise RuntimeError("OSTrack must be initialized with a BB before calling track().")

        torch = self.torch
        frame_h, frame_w = frame_rgb.shape[:2]
        x_patch, resize_factor, x_mask = self.sample_target(
            frame_rgb, self.state, self.search_factor, output_sz=self.search_size
        )
        search = self._process_patch(x_patch, x_mask)

        with torch.inference_mode():
            out_dict = self.network.forward(
                template=self.template.tensors,
                search=search.tensors,
                ce_template_mask=self.box_mask_z,
            )
            score_map = out_dict["score_map"]
            response = self.output_window * score_map
            pred_boxes = self.network.box_head.cal_bbox(
                response, out_dict["size_map"], out_dict["offset_map"]
            )
            pred_boxes = pred_boxes.view(-1, 4)
            pred_box = (pred_boxes.mean(dim=0) * self.search_size / resize_factor).tolist()
            relative_confidence = float(score_map.amax().item())

        mapped = self._map_box_back(pred_box, resize_factor)
        self.state = [float(value) for value in self.clip_box(mapped, frame_h, frame_w, margin=10)]
        return tuple(self.state), relative_confidence


# -----------------------------------------------------------------------------
# Video, UI, and argument handling
# -----------------------------------------------------------------------------
def parse_source(value: str) -> Union[int, str]:
    return int(value) if value.isdigit() else value


def normalize_roi(
    roi: Tuple[float, float, float, float], frame_shape: Tuple[int, int, int]
) -> Optional[Tuple[int, int, int, int]]:
    x, y, bw, bh = [int(round(value)) for value in roi]
    frame_h, frame_w = frame_shape[:2]
    x = max(0, min(x, frame_w - 1))
    y = max(0, min(y, frame_h - 1))
    bw = min(bw, frame_w - x)
    bh = min(bh, frame_h - y)
    if bw < 4 or bh < 4:
        return None
    return x, y, bw, bh


def fit_window_to_frame(window_name: str, frame_shape: Tuple[int, int, int], config: RuntimeConfig) -> None:
    frame_h, frame_w = frame_shape[:2]
    max_w = max(320, config.display_max_width)
    max_h = max(240, config.display_max_height)
    scale = min(max_w / frame_w, max_h / frame_h, 1.0)
    display_w = max(320, int(round(frame_w * scale)))
    display_h = max(240, int(round(frame_h * scale)))
    cv2.resizeWindow(window_name, display_w, display_h)


def select_target_roi(frame_bgr: np.ndarray, config: RuntimeConfig) -> Optional[Tuple[int, int, int, int]]:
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
    ok, frame = cap.read()
    if not ok:
        return False, None
    for _ in range(config.frames_to_skip):
        ok, next_frame = cap.read()
        if not ok:
            break
        frame = next_frame
    return True, frame


def make_video_writer(path: Path, frame: np.ndarray, cap: cv2.VideoCapture) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {path}")
    return writer


def parse_args() -> RuntimeConfig:
    parser = argparse.ArgumentParser(description="Manual ROI + OSTrack visual tracker with HUD")
    parser.add_argument("--source", default="data/demo.mp4", help="Video path or camera index, such as 0")
    parser.add_argument(
        "--ostrack-dir",
        default="OSTrack",
        help="Path to the cloned official OSTrack repository",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a downloaded OSTrack .pth.tar checkpoint. If omitted, the official output path is tried.",
    )
    parser.add_argument(
        "--model-config",
        default="vitb_256_mae_ce_32x4_ep300",
        help="Name of an experiments/ostrack/<name>.yaml file without .yaml",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--no-loop", action="store_true", help="Do not restart a video at its end")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    parser.add_argument("--skip", type=int, default=0, help="Number of frames to skip after each tracked frame")
    parser.add_argument("--display-width", type=int, default=1280, help="Maximum display window width")
    parser.add_argument("--display-height", type=int, default=720, help="Maximum display window height")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="HUD warning threshold for the relative OSTrack score. Default 0 disables warning.",
    )
    parser.add_argument(
        "--clahe",
        action="store_true",
        help="Experimentally apply CLAHE to luminance before OSTrack. Off by default.",
    )
    parser.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clip limit")
    parser.add_argument("--clahe-grid", type=int, default=8, help="CLAHE grid size")
    parser.add_argument("--save-video", default=None, help="Optional output .mp4 path with HUD overlays")
    args = parser.parse_args()

    ostrack_dir = Path(args.ostrack_dir).expanduser().resolve()
    config_path = ostrack_dir / "experiments" / "ostrack" / f"{args.model_config}.yaml"

    checkpoint: Optional[Path]
    if args.checkpoint:
        checkpoint = Path(args.checkpoint).expanduser().resolve()
    elif config_path.is_file():
        # Mirrors the default directory structure expected by the official runner.
        import re

        match = re.search(r"ep(\d+)$", args.model_config)
        epoch = int(match.group(1)) if match else 300
        checkpoint = ostrack_dir / "output" / "checkpoints" / "train" / "ostrack" / args.model_config / f"OSTrack_ep{epoch:04d}.pth.tar"
    else:
        checkpoint = None

    return RuntimeConfig(
        source=parse_source(args.source),
        ostrack_dir=ostrack_dir,
        checkpoint=checkpoint,
        model_config=args.model_config,
        device=args.device,
        loop_video=not args.no_loop,
        requested_width=max(1, args.width),
        requested_height=max(1, args.height),
        frames_to_skip=max(0, args.skip),
        display_max_width=max(320, args.display_width),
        display_max_height=max(240, args.display_height),
        use_clahe=bool(args.clahe),
        clahe_clip_limit=max(0.1, args.clahe_clip),
        clahe_grid_size=max(1, args.clahe_grid),
        confidence_threshold=max(0.0, float(args.min_confidence)),
        save_video=Path(args.save_video).expanduser().resolve() if args.save_video else None,
    )


def main() -> None:
    config = parse_args()

    if isinstance(config.source, str) and config.source and not Path(config.source).exists():
        raise FileNotFoundError(f"Video file was not found: {config.source}")
    if config.checkpoint is None:
        raise RuntimeError(
            "No checkpoint path was resolved. Pass --checkpoint with a downloaded OSTrack .pth.tar file."
        )

    print(f"Loading OSTrack config: {config.model_config}")
    print(f"Loading checkpoint: {config.checkpoint}")
    engine = OSTrackEngine(config.ostrack_dir, config.model_config, config.checkpoint, config.device)
    print(f"OSTrack device: {engine.device_label}")

    cap = open_capture(config)
    keep_ratio = getattr(cv2, "WINDOW_KEEPRATIO", 0)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | keep_ratio)

    writer: Optional[cv2.VideoWriter] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    confidence: Optional[float] = None
    tracking_active = False
    paused = False
    frame_index = 0
    last_raw_frame: Optional[np.ndarray] = None
    last_display_frame: Optional[np.ndarray] = None
    fps = 0.0
    t_previous = time.perf_counter()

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
        engine.initialize(prepare_model_frame(first_frame, config), initial_roi)
        bbox = tuple(float(value) for value in initial_roi)
        confidence = 1.0
        tracking_active = True

    if config.save_video:
        writer = make_video_writer(config.save_video, first_frame, cap)
        print(f"Writing HUD video to: {config.save_video}")

    try:
        while True:
            if not paused or last_display_frame is None:
                ok, frame = read_frame(cap, config)
                if not ok or frame is None:
                    if config.loop_video and isinstance(config.source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        tracking_active = False
                        bbox = None
                        confidence = None
                        continue
                    break

                frame_index += 1 + config.frames_to_skip
                last_raw_frame = frame.copy()

                if tracking_active:
                    inference_start = time.perf_counter()
                    try:
                        bbox, confidence = engine.track(prepare_model_frame(frame, config))
                    except Exception as exc:
                        print(f"Tracking error: {exc}")
                        tracking_active = False
                        bbox = None
                        confidence = None
                    elapsed = max(time.perf_counter() - inference_start, 1e-6)
                    instant_fps = 1.0 / elapsed
                else:
                    elapsed = max(time.perf_counter() - t_previous, 1e-6)
                    instant_fps = 1.0 / elapsed

                fps = instant_fps if fps == 0.0 else 0.9 * fps + 0.1 * instant_fps
                t_previous = time.perf_counter()

                confidence_ok = (
                    confidence is not None and confidence >= config.confidence_threshold
                )
                display = frame.copy()
                seeker_crop = crop_target(frame, bbox) if bbox is not None else None
                draw_tactical_ui(
                    display,
                    bbox=bbox,
                    tracking_active=tracking_active,
                    confidence=confidence,
                    confidence_ok=confidence_ok,
                    fps=fps,
                    frame_index=frame_index,
                    seeker_crop=seeker_crop,
                    device_label=engine.device_label,
                    config=config,
                )
                last_display_frame = display

                if writer is not None:
                    writer.write(display)

            cv2.imshow(WINDOW_NAME, last_display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                break
            if key == ord(" "):
                paused = not paused
                continue
            if key in (ord("s"), ord("S"), ord("r"), ord("R")):
                tracking_active = False
                bbox = None
                confidence = None
                continue
            if key in (ord("i"), ord("I")):
                if last_raw_frame is None:
                    continue
                roi = select_target_roi(last_raw_frame.copy(), config)
                if roi is None:
                    continue
                engine.initialize(prepare_model_frame(last_raw_frame, config), roi)
                bbox = tuple(float(value) for value in roi)
                confidence = 1.0
                tracking_active = True
                paused = False
                t_previous = time.perf_counter()

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
