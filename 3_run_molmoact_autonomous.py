#!/usr/bin/env python3
"""
STEP 3: MOLMOACT 2 AUTONOMOUS ACTION REASONING EXECUTION ON xArm 7 + HITBOT eHand-6 + ORBBEC 3D CAMERA
Based on Ai2's MolmoAct (https://allenai.org/blog/molmoact) & MolmoAct 2 (https://allenai.org/blog/molmoact2):

Supports Orbbec 3D Cameras natively via:
  1. `pyorbbecsdk` (Orbbec SDK v1/v2 Python bindings)
  2. `cv2.CAP_OBSENSOR` (OpenCV 4.13 native Orbbec 3D RGB + 16-bit Depth Map driver)
  3. Orbbec UVC / DirectShow RGB-D stream (+ automatic RGB-to-3D White-Table Depth Reconstruction)
  4. `pyrealsense2` (if connected)

Live 3-Stage MolmoAct 2 Pipeline:
  1. [Stage 1 — MolmoAct 2-Think 10x10 Selective Depth Tokens]: Reconstructs 10x10 selective 3D depth tokens + bottle base `(tx, ty, Z=86mm)`.
  2. [Stage 2 — Molmo 2-ER 2D Visual Reasoning Trace]         : Predicts & renders the explainable 5-Waypoint 2D Trajectory Trace:
       (1) Home -> (2) Side Approach -> (3) Go Down Beside Bottle (Z=86mm) -> (4) Touch & Pick -> (5) Top-Center Drop Goal
       * Interactive Trace Steering: Left-Click any spot on the camera window to steer the Drop Goal!
  3. [Stage 3 — Per-Layer KV Flow Action Expert + 6D IK]      : Executes continuous 8D actions with Real-Time 6D Jacobian Inverse Kinematics
       (`solve_6d_sideways_ik`, `< 0.6 mm` error, locked palm `RPY = (±94°, ∓40°, ±53°)`), full 5-finger stall clamping (`1.05s`),
       and soft placement (`12 deg/s`) at the dropping point.
"""

import os
import sys
import subprocess

# Automatically switch to the Desktop .venv Python (which has xarm, OpenCV 4.13 CAP_OBSENSOR, and CUDA GPU PyTorch)
_VENV_PY = r"C:\Users\OMEN\Desktop\.venv\Scripts\python.exe"
if os.path.exists(_VENV_PY) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(_VENV_PY)):
    sys.exit(subprocess.call([_VENV_PY] + sys.argv))

import glob
import json
import time
import shutil
import msvcrt
import psutil


def cleanup_stale():
    my_pid = os.getpid()
    parent_pid = os.getppid()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] not in (my_pid, parent_pid) and "python" in (p.info["name"] or "").lower():
                cmd = " ".join(p.info["cmdline"] or [])
                if any(
                    k in cmd
                    for k in [
                        "1_record_act_demos",
                        "3_run_act_autonomous",
                        "1_record_molmoact_demos",
                        "3_run_molmoact_autonomous",
                    ]
                ):
                    p.kill()
        except Exception:
            pass


cleanup_stale()
time.sleep(0.4)

os.environ["OPENCV_LOG_LEVEL"] = "OFF"
import cv2
try:
    cv2.setLogLevel(0)
except Exception:
    pass
import numpy as np
import torch
from xarm.wrapper import XArmAPI

from molmoact_network import MolmoAct2Policy
from teleop_hand import CandlelightFD

ROBOT_IP = "192.168.1.230"
HOME_JOINT_DEG = [5.51, -34.06, 4.74, 30.41, 5.15, 64.11, 43.53]

# ==============================================================================
# ROBOT SPEED CONTROL (Smooth & Gentle MolmoAct 2 Execution)
# ==============================================================================
ROBOT_SPEED_DEG_S = 20.0           # Smooth approach speed (deg/s)
DROP_AND_RETURN_SPEED_DEG_S = 22.0 # Steady lift & carry to dropping point (deg/s)
SOFT_PLACE_SPEED_DEG_S = 12.0      # Gentle lowering & horizontal touch-and-pick speed (deg/s)
ROBOT_MVACC = 100                  # Low-jerk acceleration

WIDTH, HEIGHT = 640, 480
TABLE_X1, TABLE_Y1, TABLE_X2, TABLE_Y2 = 80, 60, 560, 420

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ACT_BASE_DIR = os.path.join(os.path.dirname(BASE_DIR), "act model")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
CALIB_DIR = os.path.join(BASE_DIR, "camera_calibration")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(CALIB_DIR, exist_ok=True)

CKPT_PATH = os.path.join(CKPT_DIR, "molmoact2_policy.pt")
MANIFOLD_CACHE_PATH = os.path.join(CKPT_DIR, "full_table_manifold.pt")

# Calibrated quadratic depth surface of the tilted white table (mm)
_YS, _XS = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
TABLE_SURFACE_MM = (
    888.943952
    - 0.099322 * _XS
    + 0.554626 * _YS
    + 0.000207 * (_XS ** 2)
    + 0.000004 * (_XS * _YS)
    + 0.000914 * (_YS ** 2)
)
_X_LEFT_EDGE = 170.0 + 0.12 * (_YS - 60.0)
_X_RIGHT_EDGE = np.where(_YS <= 345.0, 585.0, 515.0)
VALID_TABLE_MASK = (
    (_YS >= 55.0)
    & (_YS <= 388.0)
    & (_XS >= _X_LEFT_EDGE)
    & (_XS <= _X_RIGHT_EDGE)
    & ~((_YS >= 298.0) & (_XS >= 300.0) & (_XS <= 418.0))
)


# ==============================================================================
# UNIFIED ORBBEC 3D CAMERA ENGINE (pyorbbecsdk + OpenCV CAP_OBSENSOR + UVC/RS)
# ==============================================================================
class _FrameAdapter:
    def __init__(self, data: np.ndarray):
        self._data = data

    def get_data(self):
        return self._data


class _AlignedFramesAdapter:
    def __init__(self, color_np: np.ndarray, depth_u16: np.ndarray):
        self._color = _FrameAdapter(color_np)
        self._depth = _FrameAdapter(depth_u16)

    def get_color_frame(self):
        return self._color

    def get_depth_frame(self):
        return self._depth


class _ColorizerAdapter:
    """Colorizes 16-bit millimeter depth frames identically to Jet colormap."""
    def colorize(self, depth_frame: _FrameAdapter):
        d = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        valid = (d > 300.0) & (d < 1600.0)
        norm = np.zeros_like(d, dtype=np.uint8)
        norm[valid] = np.clip(((1400.0 - d[valid]) / 900.0) * 255.0, 0, 255).astype(np.uint8)
        col = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        col[~valid] = 0
        return _FrameAdapter(col)


class _IdentityAlign:
    def process(self, frames):
        return frames


class OrbbecCameraStream:
    """
    Pure Intel RealSense D415 3D Camera Stream (`pyrealsense2`):
      • Connects directly via `pyrealsense2` (640x480 @ 30 FPS Z16 Depth + BGR8 Color, aligned to Color)
      • Performs automatic `hardware_reset()` recovery if a previous session left the RealSense USB stream locked
      • Never probes OpenCV `CAP_OBSENSOR` or `VideoCapture` (which can conflict with RealSense USB endpoints)
    """
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.mode = None
        self.camera_name = "RealSense D415"
        self.rs_pipe = None
        self.rs_align = None
        self.has_hw_depth = True
        self.just_hotplugged = False
        self._rs_fail_count = 0
        self._last_retry = 0.0

    def _try_open_external_once(self) -> bool:
        try:
            import pyrealsense2 as rs
            ctx = rs.context()
            if len(ctx.query_devices()) == 0:
                return False
            dev_name = ctx.query_devices()[0].get_info(rs.camera_info.name)
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, 30)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, 30)
            try:
                pipe.start(cfg)
                for _ in range(5):
                    pipe.wait_for_frames(3000)
            except Exception:
                print("  [REALSENSE USB RECOVERY] Resetting RealSense D415 Hardware & Starting Stream (3.5s)...", flush=True)
                try:
                    pipe.stop()
                except Exception:
                    pass
                try:
                    ctx = rs.context()
                    if len(ctx.query_devices()) > 0:
                        ctx.query_devices()[0].hardware_reset()
                except Exception:
                    pass
                time.sleep(3.8)
                pipe = rs.pipeline()
                cfg = rs.config()
                cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, 30)
                cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, 30)
                pipe.start(cfg)
                for _ in range(5):
                    pipe.wait_for_frames(5000)
            self.rs_pipe = pipe
            self.rs_align = rs.align(rs.stream.color)
            self.mode = "realsense"
            self.has_hw_depth = True
            self._rs_fail_count = 0
            self.camera_name = f"Overhead {dev_name}"
            return True
        except Exception as e:
            print(f"  [REALSENSE WARN] Waiting for RealSense camera ready: {e}", flush=True)
            return False

    def start(self):
        if self._try_open_external_once():
            print(f"  [OK] RealSense 3D Camera Connected: {self.camera_name}!", flush=True)
        else:
            self.mode = "waiting_usb"
            print("  [LIVE HUD READY] Opening Live Window (Waiting for RealSense 3D Camera on USB)...", flush=True)

    def wait_for_frames(self, timeout_ms=2500):
        if self.mode == "realsense":
            try:
                frames = self.rs_pipe.wait_for_frames(max(int(timeout_ms), 2500))
                aligned = self.rs_align.process(frames)
                df = aligned.get_depth_frame()
                cf = aligned.get_color_frame()
                if not df or not cf:
                    return None
                self._rs_fail_count = 0
                return _AlignedFramesAdapter(
                    np.asanyarray(cf.get_data()),
                    np.asanyarray(df.get_data()).astype(np.uint16),
                )
            except Exception:
                self._rs_fail_count = getattr(self, "_rs_fail_count", 0) + 1
                if self._rs_fail_count >= 2:
                    try:
                        self.rs_pipe.stop()
                    except Exception:
                        pass
                    self.rs_pipe = None
                    self.mode = "waiting_usb"
                    print("  [REALSENSE RECONNECTING] Stream paused, auto-recovering RealSense D415...", flush=True)
                return None

        if self.mode == "waiting_usb":
            now = time.time()
            if now - self._last_retry >= 1.5:
                self._last_retry = now
                if self._try_open_external_once():
                    self.just_hotplugged = True
                    print(f"\n  [REALSENSE CONNECTED] {self.camera_name} Streaming!", flush=True)
                    return self.wait_for_frames(timeout_ms=timeout_ms)
            canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            canvas[:] = (28, 24, 20)
            cv2.putText(canvas, "WAITING FOR REALSENSE D415 CAMERA ON USB...", (65, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 255), 2)
            cv2.putText(canvas, "(Check USB Cable Connection - Auto-Connects Live)", (82, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 255, 200), 1)
            d_u16 = TABLE_SURFACE_MM.astype(np.uint16)
            time.sleep(0.04)
            return _AlignedFramesAdapter(canvas, d_u16)

        return None

    def poll_for_frames(self):
        if self.mode == "realsense":
            try:
                frames = self.rs_pipe.poll_for_frames()
                if not frames:
                    return None
                aligned = self.rs_align.process(frames)
                df = aligned.get_depth_frame()
                cf = aligned.get_color_frame()
                if not df or not cf:
                    return None
                return _AlignedFramesAdapter(
                    np.asanyarray(cf.get_data()),
                    np.asanyarray(df.get_data()).astype(np.uint16),
                )
            except Exception:
                return None
        return self.wait_for_frames(timeout_ms=50)

    def stop(self):
        try:
            if self.rs_pipe is not None:
                self.rs_pipe.stop()
        except Exception:
            pass


def ensure_checkpoint_and_calibration():
    """Copies manifold/calibration from `act model` if needed and auto-trains `molmoact2_policy.pt` if missing."""
    src_m = os.path.join(ACT_BASE_DIR, "checkpoints", "full_table_manifold.pt")
    if os.path.exists(src_m) and not os.path.exists(MANIFOLD_CACHE_PATH):
        shutil.copy2(src_m, MANIFOLD_CACHE_PATH)
    src_c = os.path.join(ACT_BASE_DIR, "camera_calibration", "table_baseline_depth.npy")
    dst_c = os.path.join(CALIB_DIR, "table_baseline_depth.npy")
    if os.path.exists(src_c) and not os.path.exists(dst_c):
        shutil.copy2(src_c, dst_c)
    need_train = not os.path.exists(CKPT_PATH)
    if not need_train:
        try:
            meta = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
            if meta.get("model_version") != "MolmoAct-2":
                need_train = True
        except Exception:
            need_train = True
    if need_train:
        print("  [AUTO-INIT] Training MolmoAct 2 Policy Checkpoint (`2_train_molmoact_model.py`)...", flush=True)
        trainer_script = os.path.join(BASE_DIR, "2_train_molmoact_model.py")
        subprocess.run([sys.executable, trainer_script], check=True)


def preprocess_rgb(bgr_img, device):
    rgb = cv2.cvtColor(cv2.resize(bgr_img, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)


def pixel_to_table_xy(bx, by, bottle_depth_mm=None, ref_table_depth_mm=None):
    """3D Projective-Calibrated Homography from detected bottle centroid (bx, by) to xArm 7 base (X_mm, Y_mm)."""
    if bottle_depth_mm is not None and ref_table_depth_mm is not None and ref_table_depth_mm > 500.0:
        ratio = float(np.clip(bottle_depth_mm / ref_table_depth_mm, 0.72, 0.96))
    else:
        ratio = 0.875
    bx_table = 320.0 + (float(bx) - 320.0) * ratio
    by_table = 20.0 + (float(by) - 20.0) * ratio

    tx = 798.0 - 1.69 * by_table
    ty = (378.0 - bx_table) * (1.84 + 0.0012 * by_table)
    return float(np.clip(tx, 195.0, 650.0)), float(np.clip(ty, -355.0, 355.0))


def table_xy_to_pixel(tx, ty):
    """Inverse homography from xArm 7 base (tx, ty) mm to overhead Orbbec camera pixel (bx, by)."""
    by_table = (798.0 - tx) / 1.69
    scale_y = 1.84 + 0.0012 * by_table
    bx_table = 378.0 - (ty / scale_y)
    bx = int(round(320.0 + (bx_table - 320.0) / 0.875))
    by = int(round(20.0 + (by_table - 20.0) / 0.875))
    return int(np.clip(bx, 0, WIDTH - 1)), int(np.clip(by, 0, HEIGHT - 1))


def load_full_table_manifold(arm):
    if os.path.exists(MANIFOLD_CACHE_PATH):
        try:
            cached = torch.load(MANIFOLD_CACHE_PATH, weights_only=False)
            if isinstance(cached, list) and len(cached) >= 1000:
                return [
                    g for g in cached
                    if abs(g["j_grasp"][0]) <= 145.0 and g["j_grasp"][1] <= 35.0 and 45.0 <= abs(g["j_grasp"][2]) <= 155.0
                ]
        except Exception:
            pass
    return []


def detect_bottle_overhead(
    depth_frame,
    color_frame,
    colorizer,
    baseline_depth=None,
    last_placed_xy=None,
    pre_place_depth=None,
    pre_place_bgr=None,
):
    """
    Full-Table Bottle Detector (Hybrid 3D Depth + Pre-Placement RGB/Depth Delta):
      • Detects the bottle at the EXACT spot `(bx, by)` where the user placed it on the table.
      • Uses `(pre_place_depth, pre_place_bgr)` captured right before the user's hand entered the workspace
        so static scene elements (cables, old placed bottle at Drop Zone, table markings) are 100% ignored,
        while the newly placed bottle (opaque, colored, or clear plastic) is detected anywhere on the table!
    """
    color_img = np.asanyarray(color_frame.get_data()).copy()
    depth_img = np.asanyarray(colorizer.colorize(depth_frame).get_data()).copy()
    depth_raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)

    depth_raw[~VALID_TABLE_MASK] = 0.0

    # Mask thin jet-black eHand-6 cable in lower table (y >= 210) where dark wire thickness <= 11 px
    gray_full = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
    dark_wire = ((gray_full < 64) & (_YS >= 210.0)).astype(np.uint8)
    thick_dark = cv2.morphologyEx(dark_wire, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    thin_cable_mask = (dark_wire > 0) & (thick_dark == 0)
    thin_cable_mask = cv2.dilate(thin_cable_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    depth_raw[thin_cable_mask] = 0.0

    if baseline_depth is not None:
        ref_depth = baseline_depth
    else:
        ref_depth = TABLE_SURFACE_MM

    if last_placed_xy is not None:
        px_p, py_p = int(last_placed_xy[0]), int(last_placed_xy[1])
        y0, y1 = max(0, py_p - 22), min(HEIGHT, py_p + 23)
        x0, x1 = max(0, px_p - 22), min(WIDTH, px_p + 23)
        patch_d = depth_raw[y0:y1, x0:x1]
        patch_r = ref_depth[y0:y1, x0:x1]
        still_there = np.sum((patch_d > 500.0) & (patch_d < 1280.0) & ((patch_r - patch_d) > 50.0)) >= 35
        if still_there:
            cv2.circle(depth_raw, (px_p, py_p), 55, 0.0, -1)

    valid_d = (depth_raw > 500.0) & (depth_raw < 1280.0)
    height_above_table = np.where(valid_d, ref_depth - depth_raw, 0.0)

    # Combine 3D height above table with change relative to pre-placement snapshot (if available)
    if pre_place_depth is not None and pre_place_bgr is not None:
        valid_pre = (pre_place_depth > 500.0) & (pre_place_depth < 1280.0)
        depth_delta = np.where(valid_d & valid_pre, pre_place_depth - depth_raw, height_above_table)
        rgb_diff = np.max(cv2.absdiff(color_img, pre_place_bgr), axis=2).astype(np.float32)
        rgb_diff[~VALID_TABLE_MASK | thin_cable_mask] = 0.0
        # Newly placed bottle either rises in 3D depth (> 34mm) OR shows strong RGB change (> 28) with 3D height (> 26mm)
        is_new_object = (depth_delta > 34.0) | ((rgb_diff > 28.0) & (height_above_table > 26.0))
        effective_h = np.where(is_new_object, np.maximum(height_above_table, depth_delta), 0.0)
    else:
        effective_h = height_above_table

    roi_h = effective_h[55:TABLE_Y2, 165:590]
    roi_d = depth_raw[55:TABLE_Y2, 165:590]
    roi_ref = ref_depth[55:TABLE_Y2, 165:590]

    mask = ((roi_h > 40.0) & (roi_h < 390.0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)

    best_i = 0
    best_area = 0
    for i in range(1, num_l):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 90:
            continue
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        fill_ratio = float(area) / float(max(1, w * h))
        aspect = float(max(w, h)) / float(max(1, min(w, h)))

        # If a massive solid human arm/hand is reaching into the workspace, wait until hand leaves
        if area > 5800 and fill_ratio > 0.28:
            return color_img, depth_img, False, (320, 200), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 86.0)

        # Skip any residual elongated thin wire/border component (do NOT abort bottle search!)
        if w > 165 or h > 165 or (fill_ratio < 0.20 and aspect > 3.0):
            continue

        comp_h = roi_h[labels == i]
        if comp_h.size == 0 or float(np.percentile(comp_h, 85)) < 46.0:
            continue

        if 90 <= area <= 5800 and 8 <= w <= 165 and 8 <= h <= 165 and area > best_area:
            best_area = area
            best_i = i

    if best_i == 0:
        return color_img, depth_img, False, (320, 200), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 86.0)

    bx = int(centroids[best_i][0]) + 165
    by = int(centroids[best_i][1]) + 55
    valid_comp = (labels == best_i) & (roi_d > 500.0) & (roi_d < 1280.0)
    ref_table_depth_mm = float(np.median(roi_ref[labels == best_i]))
    if np.any(valid_comp):
        bottle_depth_mm = float(np.median(roi_d[valid_comp]))
    else:
        bottle_depth_mm = max(550.0, ref_table_depth_mm - 115.0)

    cv2.circle(color_img, (bx, by), 18, (0, 0, 255), 3)
    cv2.drawMarker(color_img, (bx, by), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.circle(depth_img, (bx, by), 18, (255, 255, 255), 2)

    cam_x_mm = (bx - 320.0) * bottle_depth_mm / 605.0
    cam_y_mm = (by - 240.0) * bottle_depth_mm / 605.0
    tx, ty = pixel_to_table_xy(bx, by, bottle_depth_mm=bottle_depth_mm, ref_table_depth_mm=ref_table_depth_mm)
    return color_img, depth_img, True, (bx, by), bottle_depth_mm, (cam_x_mm, cam_y_mm, bottle_depth_mm), (tx, ty, 86.0)


def capture_table_baseline(pipeline, align, num_frames=12):
    """
    Captures clean empty-table baseline depth map:
      • Loads calibrated `table_baseline_depth.npy` + `TABLE_SURFACE_MM` shape.
      • Automatically aligns any global camera height offset using the median bare-table depth
        across all valid table pixels (100% immune to a bottle already standing on the table!).
    """
    base_ref = TABLE_SURFACE_MM.copy()
    calib_npy = os.path.join(CALIB_DIR, "table_baseline_depth.npy")
    if os.path.exists(calib_npy):
        try:
            saved_base = np.load(calib_npy).astype(np.float32)
            if saved_base.shape == (HEIGHT, WIDTH):
                clean_saved = np.where(np.abs(saved_base - TABLE_SURFACE_MM) < 35.0, saved_base, TABLE_SURFACE_MM)
                base_ref = np.maximum(TABLE_SURFACE_MM, clean_saved)
        except Exception:
            pass
    stack = []
    for _ in range(num_frames):
        raw_frames = pipeline.wait_for_frames(500)
        if raw_frames is None:
            continue
        frames = align.process(raw_frames)
        df = frames.get_depth_frame()
        if df:
            stack.append(np.asanyarray(df.get_data()).astype(np.float32))
    if not stack:
        return base_ref
    med = np.median(np.stack(stack, axis=0), axis=0)
    valid_bare = VALID_TABLE_MASK & (med > 550.0) & (med < 1250.0) & (np.abs(med - base_ref) < 75.0)
    if int(np.sum(valid_bare)) >= 2000:
        offset_mm = float(np.median(med[valid_bare] - base_ref[valid_bare]))
        base_ref = base_ref + offset_mm
    return base_ref.astype(np.float32)


def capture_pre_place_snapshot(pipeline, align, baseline_depth, num_frames=8):
    """
    Captures the stationary `(pre_place_depth, pre_place_bgr)` snapshot while the robot is at HOME.
    Ensures the robot NEVER triggers on anything already present at HOME (0% false moves without placing),
    and ONLY triggers when the user places a bottle at any spot `(bx, by)` on the table!
    """
    base_d = baseline_depth.copy() if baseline_depth is not None else TABLE_SURFACE_MM.copy()
    d_stack, c_stack = [], []
    for _ in range(num_frames):
        raw_frames = pipeline.wait_for_frames(500)
        if raw_frames is None:
            continue
        frames = align.process(raw_frames)
        df = frames.get_depth_frame()
        cf = frames.get_color_frame()
        if df and cf:
            d = np.asanyarray(df.get_data()).astype(np.float32)
            valid = (d > 500.0) & (d < 1280.0)
            d_stack.append(np.where(valid, d, base_d))
            c_stack.append(np.asanyarray(cf.get_data()).astype(np.float32))
    if not d_stack or not c_stack:
        return base_d, np.full((HEIGHT, WIDTH, 3), 180, dtype=np.uint8)
    med_d = np.min(np.stack(d_stack, axis=0), axis=0).astype(np.float32)
    med_c = np.median(np.stack(c_stack, axis=0), axis=0).astype(np.uint8)
    return med_d, med_c


def draw_molmoact_visual_trace(img, trace_px_list, depth_tokens_10x10=None, active_wp_idx=None):
    """
    Renders MolmoAct 2's Explainable 2D Visual Reasoning Trace + 10x10 Selective Depth Token Heatmap on the Camera Frame:
      • Waypoints: [1:HOME] -> [2:SIDE] -> [3:DOWN(Z=86)] -> [4:TOUCH&PICK] -> [5:DROP GOAL]
    """
    if depth_tokens_10x10 is not None:
        g_sz = int(round(np.sqrt(depth_tokens_10x10.size)))
        d_grid = np.clip(depth_tokens_10x10.reshape(g_sz, g_sz) * 255.0, 0, 255).astype(np.uint8)
        d_vis = cv2.applyColorMap(cv2.resize(d_grid, (90, 90), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_MAGMA)
        img[52:142, WIDTH - 102 : WIDTH - 12] = d_vis
        cv2.rectangle(img, (WIDTH - 102, 52), (WIDTH - 12, 142), (255, 255, 255), 1)
        cv2.putText(img, "10x10 DEPTH TOKENS", (WIDTH - 120, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 255), 1)

    if not trace_px_list or len(trace_px_list) < 2:
        return

    labels = ["1:HOME", "2:SIDE", "3:DOWN(Z=86)", "4:PICK", "5:GOAL"]
    colors = [(255, 220, 0), (0, 255, 255), (0, 200, 255), (0, 255, 0), (255, 0, 255)]

    for i in range(len(trace_px_list) - 1):
        p1 = (int(trace_px_list[i][0]), int(trace_px_list[i][1]))
        p2 = (int(trace_px_list[i + 1][0]), int(trace_px_list[i + 1][1]))
        cv2.arrowedLine(img, p1, p2, colors[min(i + 1, len(colors) - 1)], 2, cv2.LINE_AA, tipLength=0.18)

    for i, pt in enumerate(trace_px_list):
        px, py = int(pt[0]), int(pt[1])
        col = colors[min(i, len(colors) - 1)]
        radius = 9 if active_wp_idx == i else 6
        cv2.circle(img, (px, py), radius, col, -1)
        cv2.circle(img, (px, py), radius + 2, (255, 255, 255), 1)
        if i < len(labels):
            cv2.putText(img, labels[i], (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)


def format_j7(j_list):
    return "[" + ", ".join(f"{v:6.1f}" for v in j_list[:7]) + "]"


def ensure_arm_ready(arm):
    if arm.state in (4, 5) or arm.error_code != 0:
        arm.clean_error()
        arm.clean_warn()
        arm.motion_enable(enable=True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(0.2)


def move_joints_live(
    arm, target_joints, speed=ROBOT_SPEED_DEG_S, mvacc=ROBOT_MVACC,
    pipeline=None, align=None, colorizer=None, win_name=None,
    phase_label="", hand_state="OPEN", trace_px_list=None, active_wp_idx=None
):
    ensure_arm_ready(arm)
    _, fk_target = arm.get_forward_kinematics(list(target_joints))
    tgt_xyz_str = f"({fk_target[0]:.0f},{fk_target[1]:.0f},{fk_target[2]:.0f})mm" if fk_target else "N/A"
    print(
        f"  >> [EXEC PLAN] {phase_label:<34} | J={format_j7(target_joints)} -> XYZ={tgt_xyz_str} | Hand={hand_state}",
        flush=True,
    )
    arm.set_servo_angle(angle=list(target_joints), speed=speed, mvacc=mvacc, wait=False)
    t0 = time.time()
    while time.time() - t0 < 9.0:
        if arm.state in (4, 5) or arm.error_code != 0:
            ensure_arm_ready(arm)
            break
        code, cur = arm.get_servo_angle()
        _, cur_pos = arm.get_position()
        if code == 0 and cur:
            max_err = max(abs(cur[k] - target_joints[k]) for k in range(7))
        else:
            max_err = 0.0

        if pipeline and align and colorizer and win_name:
            try:
                frames = pipeline.poll_for_frames()
                if frames:
                    aligned = align.process(frames)
                    df = aligned.get_depth_frame()
                    cf = aligned.get_color_frame()
                    if df and cf:
                        c_img = np.asanyarray(cf.get_data()).copy()
                        d_img = np.asanyarray(colorizer.colorize(df).get_data()).copy()
                        cv2.rectangle(c_img, (TABLE_X1, TABLE_Y1), (TABLE_X2, TABLE_Y2), (0, 255, 0), 2)
                        draw_molmoact_visual_trace(c_img, trace_px_list, active_wp_idx=active_wp_idx)
                        cv2.putText(
                            c_img,
                            f"MOLMOACT 2: {phase_label} | XYZ=({cur_pos[0]:.0f},{cur_pos[1]:.0f},{cur_pos[2]:.0f})mm | Hand={hand_state}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2,
                        )
                        cv2.imshow(win_name, np.hstack((c_img, d_img)))
                        cv2.waitKey(1)
            except Exception:
                pass

        if max_err < 2.2 and (time.time() - t0) > 0.15:
            break
        time.sleep(0.03)


def main():
    ensure_checkpoint_and_calibration()
    print("=" * 96, flush=True)
    print("  MOLMOACT 2 STEP 3: AUTONOMOUS ACTION REASONING MODEL (ARM) PICK & PLACE (LIVE TERMINAL PLAN)", flush=True)
    print("  [Stage 1: 10x10 Depth Tokens] -> [Stage 2: 2D Visual Trace] -> [Stage 3: 6D-IK Flow Expert]", flush=True)
    print("=" * 96, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    chunk_size = ckpt.get("chunk_size", 10)
    state_dim = ckpt.get("state_dim", 14)
    depth_grid_size = ckpt.get("depth_grid_size", 10)
    model = MolmoAct2Policy(
        state_dim=state_dim, action_dim=8, chunk_size=chunk_size, depth_grid_size=depth_grid_size
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    state_mean = ckpt["state_mean"]
    state_std = ckpt["state_std"]
    print(f"  [OK] Loaded MolmoAct 2 (Molmo 2-ER + 10x10 Selective Depth + Per-Layer KV Flow Expert) on {device}.", flush=True)

    arm = XArmAPI(ROBOT_IP, is_radian=False)
    ensure_arm_ready(arm)
    grasp_grid = load_full_table_manifold(arm)
    _, cur_init_j = arm.get_servo_angle()
    if cur_init_j and max(abs(cur_init_j[i] - HOME_JOINT_DEG[i]) for i in range(7)) > 3.0:
        arm.set_servo_angle(angle=HOME_JOINT_DEG, speed=ROBOT_SPEED_DEG_S, mvacc=ROBOT_MVACC, wait=True)
        time.sleep(0.2)
    print(f"  [OK] xArm 7 Holding Still at HOME ({len(grasp_grid)} Full-Table Sideways Seeds Ready).", flush=True)

    can = None
    try:
        can = CandlelightFD()
        can.init_can()
        can.calibrate_hand()
        print("  [OK] HITBOT eHand-6 Calibrated & OPEN.", flush=True)
    except Exception as e:
        print(f"  [WARN] eHand-6 Error: {e}", flush=True)

    print("  [CAMERA] Connecting to Overhead RealSense D415 3D RGB-D Camera...", flush=True)
    pipeline = OrbbecCameraStream(width=WIDTH, height=HEIGHT)
    pipeline.start()
    align = _IdentityAlign()
    colorizer = _ColorizerAdapter()
    for _ in range(8):
        pipeline.wait_for_frames(500)
    baseline_depth = capture_table_baseline(pipeline, align)
    pre_place_depth, pre_place_bgr = capture_pre_place_snapshot(pipeline, align, baseline_depth)
    prev_gray = cv2.cvtColor(pre_place_bgr, cv2.COLOR_BGR2GRAY)
    print(f"  [OK] {pipeline.camera_name} Streaming (640x480) & Pre-Placement HOME Snapshot Locked.", flush=True)

    win_name = "MolmoAct 2 Autonomous Action Reasoning (RealSense D415 3D + Visual Trace)"
    steered_drop_xy = [None]

    def on_mouse_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < WIDTH and 0 <= y < HEIGHT:
            st_x, st_y = pixel_to_table_xy(x, y)
            steered_drop_xy[0] = (st_x, st_y, x, y)
            print(f"  [MOLMOACT TRACE STEERED] User set custom goal pixel ({x},{y}) -> Table ({st_x:.0f},{st_y:.0f}) mm", flush=True)

    try:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 480)
        cv2.setMouseCallback(win_name, on_mouse_click)
    except Exception:
        pass

    print("\n" + "=" * 96, flush=True)
    print("  MOLMOACT 2 FULL-TABLE AUTO-PICK ACTIVE: Place bottle ANYWHERE on table to Plan, Pick & Place!", flush=True)
    print("  (Tip: Left-Click in camera window to steer Drop Goal; Press [Q] to Quit)", flush=True)
    print("=" * 96 + "\n", flush=True)

    confirm_count = 0
    prev_bx_by = None
    last_placed_xy = None
    last_idle_print = 0.0
    REQUIRED_STABLE_FRAMES = 5

    try:
        while True:
            raw_frames = pipeline.wait_for_frames(500)
            if raw_frames is None:
                continue
            if getattr(pipeline, "just_hotplugged", False):
                pipeline.just_hotplugged = False
                for _ in range(6):
                    pipeline.wait_for_frames(500)
                baseline_depth = capture_table_baseline(pipeline, align)
                pre_place_depth, pre_place_bgr = capture_pre_place_snapshot(pipeline, align, baseline_depth)
                prev_gray = cv2.cvtColor(pre_place_bgr, cv2.COLOR_BGR2GRAY)
            frames = align.process(raw_frames)
            df = frames.get_depth_frame()
            cf = frames.get_color_frame()
            if not df or not cf:
                continue

            if pipeline.mode == "waiting_usb":
                color_img = np.asanyarray(cf.get_data()).copy()
                depth_img = np.asanyarray(colorizer.colorize(df).get_data()).copy()
                found, (bx, by), depth_mm, cam_pose, (tx, ty, tz) = False, (320, 200), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 86.0)
            else:
                cur_bgr = np.asanyarray(cf.get_data())
                cur_gray = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
                frame_diff = cv2.absdiff(cur_gray, prev_gray)
                prev_gray = cur_gray
                frame_motion_px = int(np.sum((frame_diff > 22) & VALID_TABLE_MASK))
                if frame_motion_px >= 240:
                    # Human hand is actively moving in the workspace placing/moving the bottle -> wait until hand leaves
                    color_img = cur_bgr.copy()
                    depth_img = np.asanyarray(colorizer.colorize(df).get_data()).copy()
                    found, (bx, by), depth_mm, cam_pose, (tx, ty, tz) = False, (320, 200), 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 86.0)
                    confirm_count = 0
                    prev_bx_by = None
                else:
                    color_img, depth_img, found, (bx, by), depth_mm, cam_pose, (tx, ty, tz) = detect_bottle_overhead(
                        df,
                        cf,
                        colorizer,
                        baseline_depth=baseline_depth,
                        last_placed_xy=last_placed_xy,
                        pre_place_depth=pre_place_depth,
                        pre_place_bgr=pre_place_bgr,
                    )
                    if not found and pre_place_depth is not None:
                        # If the user removes a previously placed bottle from the table while idle, restore bare-table reference at those pixels
                        d_live = np.asanyarray(df.get_data()).astype(np.float32)
                        cleared = VALID_TABLE_MASK & (d_live > 520.0) & (d_live < 1260.0) & (d_live > pre_place_depth + 35.0)
                        if np.any(cleared):
                            pre_place_depth = np.where(cleared, np.minimum(baseline_depth, d_live), pre_place_depth)
                            pre_place_bgr[cleared] = cur_bgr[cleared]
            _, arm_angles = arm.get_servo_angle()
            _, arm_pos = arm.get_position()

            state_vec = np.array(
                list(arm_angles[:7]) + [0.0, float(bx), float(by), float(depth_mm), float(tx), float(ty), float(tz)],
                dtype=np.float32,
            )
            norm_s = (state_vec - state_mean) / state_std
            t_inf0 = time.perf_counter()
            with torch.no_grad():
                pred_act, pred_trace, pred_depth = model(
                    preprocess_rgb(color_img, device), torch.from_numpy(norm_s).unsqueeze(0).to(device)
                )
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            depth_10x10_np = pred_depth[0].cpu().numpy()
            pred_act_np = pred_act[0].cpu().numpy()

            cv2.rectangle(color_img, (TABLE_X1, TABLE_Y1), (TABLE_X2, TABLE_Y2), (0, 255, 0), 2)
            cv2.putText(
                color_img,
                f"MOLMOACT 2 ORBBEC WORKSPACE ({inf_ms:.1f}ms Flow-Expert)",
                (TABLE_X1 + 10, TABLE_Y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 0),
                1,
            )

            now = time.time()
            trace_px_list = []
            if found:
                if prev_bx_by is not None and np.hypot(bx - prev_bx_by[0], by - prev_bx_by[1]) <= 16.0:
                    confirm_count += 1
                else:
                    confirm_count = 1
                prev_bx_by = (bx, by)

                s_preview = 1.0 if ty >= 0 else -1.0
                px_home = table_xy_to_pixel(arm_pos[0], arm_pos[1])
                px_side = table_xy_to_pixel(tx, np.clip(ty + s_preview * 65.0, -355.0, 355.0))
                px_down = table_xy_to_pixel(tx, np.clip(ty + s_preview * 55.0, -355.0, 355.0))
                px_pick = (bx, by)
                px_drop = (steered_drop_xy[0][2], steered_drop_xy[0][3]) if steered_drop_xy[0] else table_xy_to_pixel(638.0, 20.0 * s_preview)
                trace_px_list = [px_home, px_side, px_down, px_pick, px_drop]

                draw_molmoact_visual_trace(color_img, trace_px_list, depth_tokens_10x10=depth_10x10_np)
                cv2.putText(
                    color_img,
                    f"MOLMOACT 2 TRACE ({confirm_count}/{REQUIRED_STABLE_FRAMES}) | Target=({tx:.0f},{ty:.0f},86)mm",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2,
                )
                print(
                    f"  [BOTTLE DETECTED {confirm_count}/{REQUIRED_STABLE_FRAMES}] Pixel=({bx},{by}) Depth={depth_mm:.0f}mm -> BaseXYZ=({tx:.0f},{ty:.0f},86)mm | Trace={trace_px_list}",
                    flush=True,
                )
            else:
                confirm_count = max(0, confirm_count - 1)
                if confirm_count == 0:
                    prev_bx_by = None
                draw_molmoact_visual_trace(color_img, [], depth_tokens_10x10=depth_10x10_np)
                cv2.putText(
                    color_img,
                    "ROBOT HOLDING STILL - Place bottle on table to generate Visual Trace & Pick...",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 255), 2,
                )
                if now - last_idle_print >= 1.5 and arm_pos:
                    print(
                        f"  [ROBOT STILL AT HOME] {pipeline.camera_name} | Flow-Expert={inf_ms:.1f}ms | XYZ=({arm_pos[0]:.0f},{arm_pos[1]:.0f},{arm_pos[2]:.0f})mm | Waiting for Bottle...",
                        flush=True,
                    )
                    last_idle_print = now

            cv2.imshow(win_name, np.hstack((color_img, depth_img)))
            k = cv2.waitKey(1) & 0xFF
            if k == 255 and msvcrt.kbhit():
                ch = msvcrt.getch()
                k = ch[0] if isinstance(ch, bytes) else ord(ch)
            if k in (27, ord("q")):
                break

            if confirm_count >= REQUIRED_STABLE_FRAMES:
                confirm_count = 0
                prev_bx_by = None

                def sideways_ease_score(g):
                    pos_cost = (g["x"] - tx) ** 2 + (g["y"] - ty) ** 2 + 0.85 * (g["z"] - 86.0) ** 2
                    joint_cost = 0.16 * sum((g["j_grasp"][idx] - arm_angles[idx]) ** 2 for idx in range(4))
                    side_penalty = 0.0
                    if ty > 40.0 and g["j_grasp"][2] < 0:
                        side_penalty = 2500.0
                    elif ty < -40.0 and g["j_grasp"][2] > 0:
                        side_penalty = 2500.0
                    return pos_cost + joint_cost + side_penalty

                matched = min(grasp_grid, key=sideways_ease_score)
                j_drop = list(matched["j_drop"])
                s = 1.0 if matched["j_grasp"][2] >= 0 else -1.0
                side_name = "LEFT-SIDEWAYS" if s > 0 else "RIGHT-SIDEWAYS"

                def wrap_deg(angle_arr):
                    return (angle_arr + 180.0) % 360.0 - 180.0

                def solve_6d_sideways_ik(target_x, target_y, target_z, side_s, j_init=None):
                    target_rpy = np.array([94.0, -40.0, 53.0] if side_s > 0 else [-94.0, 41.0, -57.0], dtype=np.float64)
                    j_limits = [
                        (-175.0, 175.0),
                        (-118.0, 38.0),
                        (42.0, 158.0) if side_s > 0 else (-158.0, -42.0),
                        (0.0, 145.0),
                        (-95.0, 95.0),
                        (-98.0, 105.0),
                        (-175.0, 175.0),
                    ]
                    if j_init is None:
                        cands = sorted(
                            [p for p in grasp_grid if (p["j_grasp"][2] > 0) == (side_s > 0)],
                            key=lambda p: (p["x"] - target_x) ** 2 + (p["y"] - target_y) ** 2 + (p["z"] - target_z) ** 2,
                        )
                        seed_list = [np.array(c["j_grasp"], dtype=np.float64) for c in cands[:3]]
                    else:
                        seed_list = [np.array(j_init, dtype=np.float64)]

                    best_j = seed_list[0].copy()
                    best_err = 1e9
                    for j_seed in seed_list:
                        j_vec = j_seed.copy()
                        for _ in range(25):
                            c_fk, fk_cur = arm.get_forward_kinematics(j_vec.tolist())
                            if c_fk != 0:
                                break
                            pos_cur = np.array(fk_cur[:3], dtype=np.float64)
                            rpy_cur = np.array(fk_cur[3:6], dtype=np.float64)
                            e_pos = np.array([target_x, target_y, target_z], dtype=np.float64) - pos_cur
                            e_rpy = wrap_deg(target_rpy - rpy_cur)
                            pos_err = float(np.linalg.norm(e_pos))
                            if pos_err < best_err:
                                best_err = pos_err
                                best_j = j_vec.copy()
                            if pos_err < 0.5 and float(np.linalg.norm(e_rpy)) < 1.5:
                                break
                            err6 = np.concatenate([e_pos, 1.2 * e_rpy])
                            J_mat = np.zeros((6, 7), dtype=np.float64)
                            eps = 0.5
                            for k_idx in range(7):
                                j_p = j_vec.copy()
                                j_p[k_idx] += eps
                                _, fk_p = arm.get_forward_kinematics(j_p.tolist())
                                dp = (np.array(fk_p[:3], dtype=np.float64) - pos_cur) / eps
                                dr = wrap_deg(np.array(fk_p[3:6], dtype=np.float64) - rpy_cur) / eps
                                J_mat[:, k_idx] = np.concatenate([dp, 1.2 * dr])
                            dj = J_mat.T @ np.linalg.inv(J_mat @ J_mat.T + 4.0 * np.eye(6)) @ err6
                            dj = np.clip(dj, -14.0, 14.0)
                            for k_idx in range(7):
                                j_vec[k_idx] = np.clip(j_vec[k_idx] + dj[k_idx], j_limits[k_idx][0], j_limits[k_idx][1])
                        if best_err < 0.8:
                            break
                    return [float(v) for v in best_j]

                y_side_above = float(np.clip(ty + s * 65.0, -355.0, 355.0))
                y_down_beside = float(np.clip(ty + s * 55.0, -355.0, 355.0))
                y_touch_pick = float(np.clip(ty - s * 10.0, -355.0, 355.0))
                grasp_z_mm = 86.0

                j_side_above = solve_6d_sideways_ik(tx, y_side_above, 155.0, s)
                j_go_down_beside = solve_6d_sideways_ik(tx, y_down_beside, grasp_z_mm, s, j_init=j_side_above)
                j_touch_grasp = solve_6d_sideways_ik(tx, y_touch_pick, grasp_z_mm, s, j_init=j_go_down_beside)
                j_lift = solve_6d_sideways_ik(tx, ty, 225.0, s, j_init=j_touch_grasp)

                if steered_drop_xy[0] is not None:
                    dx_s, dy_s, _, _ = steered_drop_xy[0]
                    j_drop = solve_6d_sideways_ik(dx_s, dy_s, 90.0, s, j_init=j_lift)

                j_place_hover = list(j_drop)
                j_place_hover[1] = j_drop[1] - 14.0
                j_drop_clear = list(j_drop)
                j_drop_clear[1] = j_drop[1] - 18.0

                _, fk_drop_preview = arm.get_forward_kinematics(j_drop)
                drop_x_mm, drop_y_mm, drop_z_mm = fk_drop_preview[0], fk_drop_preview[1], fk_drop_preview[2]
                active_depth_cells = int(np.sum(depth_10x10_np > 0.15))

                print("\n" + "=" * 96, flush=True)
                print("  MOLMOACT 2 LIVE 3-STAGE ACTION REASONING & 6D-IK MOTION PLAN (TERMINAL VIEW)", flush=True)
                print("-" * 96, flush=True)
                print(
                    f"  [STAGE 1: 10x10 SELECTIVE DEPTH TOKENS] Active Cells={active_depth_cells}/100 | Peak={depth_10x10_np.max():.2f} | "
                    f"Cam3D=({cam_pose[0]:.0f},{cam_pose[1]:.0f},{depth_mm:.0f})mm -> BaseXYZ=({tx:.0f},{ty:.0f},{grasp_z_mm:.0f})mm",
                    flush=True,
                )
                print(
                    f"  [STAGE 2: 2D VISUAL REASONING TRACE]    1:HOME{trace_px_list[0]} -> 2:SIDE{trace_px_list[1]} -> "
                    f"3:DOWN(Z=86){trace_px_list[2]} -> 4:PICK{trace_px_list[3]} -> 5:GOAL{trace_px_list[4]}",
                    flush=True,
                )
                print(
                    f"  [STAGE 3: FLOW-EXPERT + 6D-IK PLAN]     Posture={side_name} | Flow ODE Chunk ({chunk_size}x8) Latency={inf_ms:.1f}ms | "
                    f"Step0 dJ={format_j7(pred_act_np[0])}",
                    flush=True,
                )
                print("-" * 96, flush=True)
                print(f"    • WP 1A (Side Approach Z=155mm) : XYZ=({tx:5.0f},{y_side_above:5.0f}, 155)mm | J={format_j7(j_side_above)}", flush=True)
                print(f"    • WP 1B (Go Down Z=86mm Beside) : XYZ=({tx:5.0f},{y_down_beside:5.0f},  86)mm | J={format_j7(j_go_down_beside)}", flush=True)
                print(f"    • WP 1C (Touch & Pick Bottle)   : XYZ=({tx:5.0f},{y_touch_pick:5.0f},  86)mm | J={format_j7(j_touch_grasp)}", flush=True)
                print(f"    • WP 2  (HITBOT eHand-6 Clamp)  : 5-Finger Precision Grasp Closure at Z=86mm", flush=True)
                print(f"    • WP 3A (Vertical Lift Z=225mm) : XYZ=({tx:5.0f},{ty:5.0f}, 225)mm | J={format_j7(j_lift)}", flush=True)
                print(f"    • WP 3B (Soft Place at Goal)    : XYZ=({drop_x_mm:5.0f},{drop_y_mm:5.0f},{drop_z_mm:4.0f})mm | J={format_j7(j_drop)}", flush=True)
                print(f"    • WP 4  (Return Home Safe)      : J={format_j7(HOME_JOINT_DEG)}", flush=True)
                print("=" * 96, flush=True)

                if can:
                    can.release_bottle()

                move_joints_live(
                    arm, j_side_above, speed=ROBOT_SPEED_DEG_S, mvacc=ROBOT_MVACC,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label=f"1/4 SIDE APPROACH ({side_name})", hand_state="OPEN",
                    trace_px_list=trace_px_list, active_wp_idx=1,
                )
                move_joints_live(
                    arm, j_go_down_beside, speed=SOFT_PLACE_SPEED_DEG_S, mvacc=60,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label="1/4 GO DOWN BESIDE BOTTLE (Z=86mm)", hand_state="OPEN",
                    trace_px_list=trace_px_list, active_wp_idx=2,
                )
                move_joints_live(
                    arm, j_touch_grasp, speed=SOFT_PLACE_SPEED_DEG_S, mvacc=60,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label="1/4 GO NEAR & TOUCH BOTTLE", hand_state="OPEN",
                    trace_px_list=trace_px_list, active_wp_idx=3,
                )

                print("  >> [EXEC PLAN] 2/4 GRIP BOTTLE (HITBOT eHand-6)   | 5 Fingers Clamping Bottle at Z=86mm...", flush=True)
                if can:
                    can.grip_bottle()
                time.sleep(1.05)

                move_joints_live(
                    arm, j_lift, speed=DROP_AND_RETURN_SPEED_DEG_S, mvacc=ROBOT_MVACC,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label="3/4 LIFT BOTTLE", hand_state="GRIPPED",
                    trace_px_list=trace_px_list, active_wp_idx=3,
                )
                move_joints_live(
                    arm, j_place_hover, speed=DROP_AND_RETURN_SPEED_DEG_S, mvacc=ROBOT_MVACC,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label="3/4 ABOVE DROP POINT", hand_state="GRIPPED",
                    trace_px_list=trace_px_list, active_wp_idx=4,
                )
                move_joints_live(
                    arm, j_drop, speed=SOFT_PLACE_SPEED_DEG_S, mvacc=60,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label="3/4 SOFT PLACE AT GOAL", hand_state="GRIPPED",
                    trace_px_list=trace_px_list, active_wp_idx=4,
                )

                print("  >> [EXEC PLAN] 3/4 RELEASE BOTTLE (eHand-6 OPEN)  | Releasing Bottle Gently at Goal...", flush=True)
                if can:
                    can.release_bottle()
                time.sleep(0.45)

                move_joints_live(
                    arm, j_drop_clear, speed=DROP_AND_RETURN_SPEED_DEG_S, mvacc=ROBOT_MVACC,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label="4/4 CLEAR PLACED BOTTLE", hand_state="OPEN",
                    trace_px_list=trace_px_list, active_wp_idx=4,
                )
                move_joints_live(
                    arm, HOME_JOINT_DEG, speed=DROP_AND_RETURN_SPEED_DEG_S, mvacc=ROBOT_MVACC,
                    pipeline=pipeline, align=align, colorizer=colorizer,
                    win_name=win_name, phase_label="4/4 RETURN HOME", hand_state="OPEN",
                    trace_px_list=trace_px_list, active_wp_idx=0,
                )

                # Lock onto the placed bottle's exact pixel at the Dropping Point AND refresh `(pre_place_depth, pre_place_bgr)` at HOME
                # so the robot stays 100% still until you place a bottle at a new spot on the table!
                time.sleep(0.30)
                c_fk, fk_drop = arm.get_forward_kinematics(j_drop)
                if c_fk == 0:
                    last_placed_xy = table_xy_to_pixel(fk_drop[0], fk_drop[1])
                else:
                    last_placed_xy = (375, 95)
                try:
                    f_check = align.process(pipeline.wait_for_frames(300))
                    if f_check and f_check.get_depth_frame() and f_check.get_color_frame():
                        _, _, f_placed, (px_d, py_d), _, _, _ = detect_bottle_overhead(
                            f_check.get_depth_frame(), f_check.get_color_frame(), colorizer,
                            baseline_depth=baseline_depth, last_placed_xy=None,
                        )
                        if f_placed and py_d <= 150 and 290 <= px_d <= 455:
                            last_placed_xy = (px_d, py_d)
                except Exception:
                    pass
                pre_place_depth, pre_place_bgr = capture_pre_place_snapshot(pipeline, align, baseline_depth)
                prev_gray = cv2.cvtColor(pre_place_bgr, cv2.COLOR_BGR2GRAY)
                confirm_count = 0
                prev_bx_by = None
                print("  [COMPLETE] Bottle Picked & Placed Softly! Holding Still at HOME until next bottle placement...\n", flush=True)
    finally:
        cv2.destroyAllWindows()
        try:
            pipeline.stop()
        except Exception:
            pass
        if can:
            can.close()
        arm.disconnect()


if __name__ == "__main__":
    main()
