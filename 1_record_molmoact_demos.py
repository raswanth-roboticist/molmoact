#!/usr/bin/env python3
"""
STEP 1: MOLMOACT 2 ACTION REASONING DEMONSTRATION RECORDER (KEYBOARD TELEOP + FREE-DRIVE + VISUAL TRACE HUD)
Based on Ai2 MolmoAct / MolmoAct 2 (https://allenai.org/blog/molmoact2)
Saves 10 Hz synchronized episodes (RGB + Depth + 2D Visual Trace + 9D State + 8D Action) into:
  C:\\Users\\OMEN\\Desktop\\Molmoact\\dataset\\episode_XXX\\
"""

import os
import sys
import subprocess

# Automatically switch to the Desktop .venv Python (with xarm, pyrealsense2, and CUDA GPU PyTorch)
_VENV_PY = r"C:\Users\OMEN\Desktop\.venv\Scripts\python.exe"
if os.path.exists(_VENV_PY) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(_VENV_PY)):
    sys.exit(subprocess.call([_VENV_PY] + sys.argv))

import json
import time
import msvcrt
import psutil
import cv2
import numpy as np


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

import importlib.util
from xarm.wrapper import XArmAPI
from teleop_hand import CandlelightFD, build_mode_frame, build_position_frame, HAND_ID

# Load OrbbecCameraStream from 3_run_molmoact_autonomous.py
_spec = importlib.util.spec_from_file_location(
    "molmoact_auto", os.path.join(os.path.dirname(os.path.abspath(__file__)), "3_run_molmoact_autonomous.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
OrbbecCameraStream = _mod.OrbbecCameraStream
_IdentityAlign = _mod._IdentityAlign
_ColorizerAdapter = _mod._ColorizerAdapter

ROBOT_IP = "192.168.1.230"
HOME_JOINT_DEG = [5.51, -34.06, 4.74, 30.41, 5.15, 64.11, 43.53]
FINGER_OFFSET_MM = 165.0
WIDTH, HEIGHT = 640, 480
TABLE_X1, TABLE_Y1, TABLE_X2, TABLE_Y2 = 80, 60, 560, 420

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)


def table_xy_to_pixel(tx, ty):
    """Inverse homography from xArm 7 base (tx, ty) mm to overhead camera pixel (bx, by)."""
    by_table = (798.0 - tx) / 1.69
    scale_y = 1.84 + 0.0012 * by_table
    bx_table = 378.0 - (ty / scale_y)
    bx = int(round(320.0 + (bx_table - 320.0) / 0.875))
    by = int(round(20.0 + (by_table - 20.0) / 0.875))
    return int(np.clip(bx, 0, WIDTH - 1)), int(np.clip(by, 0, HEIGHT - 1))


def get_next_episode_idx():
    existing_nums = set()
    for d in os.listdir(DATASET_DIR):
        if d.startswith("episode_") and os.path.isdir(os.path.join(DATASET_DIR, d)):
            try:
                existing_nums.add(int(d.split("_")[1]))
            except Exception:
                pass
    idx = 1
    while idx in existing_nums:
        idx += 1
    return idx


def read_camera(pipeline, align, colorizer, cx=320, cy=240):
    blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if not pipeline:
        return blank, blank.copy(), 0.0
    for _ in range(4):
        try:
            frames = pipeline.wait_for_frames(250)
            if frames is None:
                continue
            aligned = align.process(frames)
            df = aligned.get_depth_frame()
            cf = aligned.get_color_frame()
            if not df or not cf:
                continue
            color_img = np.asanyarray(cf.get_data()).copy()
            depth_img = np.asanyarray(colorizer.colorize(df).get_data()).copy()
            depth_arr = np.asanyarray(df.get_data())
            patch = depth_arr[cy - 25 : cy + 25, cx - 25 : cx + 25]
            valid = patch[(patch > 140) & (patch < 2000)]
            dist_m = (float(np.median(valid)) / 1000.0) if valid.size > 0 else 0.0
            finger_mm = max(0.0, (dist_m * 1000.0) - FINGER_OFFSET_MM) if dist_m > 0 else 0.0
            return color_img, depth_img, finger_mm
        except Exception:
            time.sleep(0.02)
    return blank, blank.copy(), 0.0


def main():
    print("=" * 88)
    print("  MOLMOACT 2 STEP 1: ACTION REASONING DEMO RECORDER (ORBBEC 3D + VISUAL TRACE)")
    print(f"  Saving Episodes To: {DATASET_DIR}")
    print("=" * 88)

    pipeline = None
    align = None
    colorizer = None
    try:
        pipeline = OrbbecCameraStream(width=WIDTH, height=HEIGHT)
        pipeline.start()
        align = _IdentityAlign()
        colorizer = _ColorizerAdapter()
        for _ in range(6):
            pipeline.wait_for_frames(250)
        print(f"  [OK] {pipeline.camera_name} Ready.")
    except Exception as e:
        print(f"  [WARN] Orbbec Camera Error: {e}")
        pipeline = None

    arm = None
    try:
        arm = XArmAPI(ROBOT_IP, is_radian=False)
        arm.clean_error()
        arm.clean_warn()
        arm.motion_enable(enable=True)
        arm.set_mode(0)
        arm.set_state(0)
        arm.set_servo_angle(angle=HOME_JOINT_DEG, speed=35, wait=True)
        print("  [OK] xArm 7 Connected & Moved to HOME.")
    except Exception as e:
        print(f"  [WARN] xArm 7 Error: {e}")

    can = None
    hand_positions = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    grip_state = 0.0
    try:
        can = CandlelightFD()
        can.init_can()
        can.calibrate_hand()
        print("  [OK] HITBOT eHand-6 Calibrated & OPEN.")
    except Exception as e:
        print(f"  [WARN] eHand-6 Error: {e}")

    win_name = "MolmoAct 2 Recorder (RGB + Visual Trace + Depth)"
    try:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 480)
    except Exception:
        pass

    ep_idx = get_next_episode_idx()
    recording = False
    ep_steps = []
    trace_history = []
    ep_folder = ""
    last_rec_t = 0.0
    free_drive = False
    last_saved_steps = []
    step_linear = 25.0
    step_angle = 12.0
    status_text = "MOLMOACT 2 READY: Use W/S/A/D/R/F + G/O keys! Press [E] to Start/Stop Recording."

    try:
        while True:
            color_img, depth_img, finger_mm = read_camera(pipeline, align, colorizer)
            raw_rgb = color_img.copy()

            arm_angles = list(HOME_JOINT_DEG)
            arm_pos = [414.0, 24.0, 122.0, 0.0, 0.0, 0.0]
            if arm:
                if arm.state == 4:
                    arm.clean_error()
                    arm.clean_warn()
                    arm.motion_enable(enable=True)
                    arm.set_mode(2 if free_drive else 0)
                    arm.set_state(0)
                code_a, a_read = arm.get_servo_angle()
                if code_a == 0 and a_read:
                    arm_angles = a_read[:7]
                code_p, p_read = arm.get_position()
                if code_p == 0 and p_read:
                    arm_pos = p_read[:6]

            hand_px, hand_py = table_xy_to_pixel(arm_pos[0], arm_pos[1])
            now = time.time()
            if recording and (now - last_rec_t) >= 0.10:
                last_rec_t = now
                step_id = len(ep_steps)
                img_name = f"frame_{step_id:04d}.jpg"
                cv2.imwrite(os.path.join(ep_folder, img_name), raw_rgb)
                state_9d = [round(float(a), 2) for a in arm_angles[:7]] + [float(grip_state), round(float(finger_mm), 1)]
                action_8d = [round(float(a), 2) for a in arm_angles[:7]] + [float(grip_state)]
                trace_history.append((hand_px, hand_py))
                ep_steps.append({
                    "step": step_id,
                    "image": img_name,
                    "state": state_9d,
                    "action": action_8d,
                    "hand_pixel": [hand_px, hand_py],
                    "arm_xyz": [round(float(arm_pos[0]), 1), round(float(arm_pos[1]), 1), round(float(arm_pos[2]), 1)],
                })

            # Draw MolmoAct Visual Trace Overlay on Camera View
            cv2.rectangle(color_img, (TABLE_X1, TABLE_Y1), (TABLE_X2, TABLE_Y2), (0, 255, 0), 2)
            cv2.putText(color_img, "MOLMOACT 2 WORKSPACE ZONE", (TABLE_X1 + 10, TABLE_Y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1)
            if len(trace_history) >= 2:
                for idx_t in range(1, len(trace_history)):
                    cv2.line(color_img, trace_history[idx_t - 1], trace_history[idx_t], (255, 200, 0), 2)
            cv2.circle(color_img, (hand_px, hand_py), 8, (0, 255, 255), -1)

            rec_col = (0, 0, 255) if recording else (0, 255, 128)
            rec_str = f"REC MOLMOACT EPISODE {ep_idx:03d} ({len(ep_steps)} steps) - Press [E] to Save" if recording else f"MolmoAct 2 Ready (Next: episode_{ep_idx:03d}) | Press [E] to Record"
            cv2.putText(color_img, rec_str, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, rec_col, 2)
            cv2.putText(
                color_img,
                f"XYZ:({arm_pos[0]:.0f},{arm_pos[1]:.0f},{arm_pos[2]:.0f})mm | TRACE_PX:({hand_px},{hand_py}) | GRIP:{'CLOSED[G]' if grip_state>0.5 else 'OPEN[O]'}",
                (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
            )
            cv2.putText(color_img, status_text, (12, HEIGHT - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)

            try:
                cv2.imshow(win_name, np.hstack((color_img, depth_img)))
            except Exception:
                pass

            k_code = cv2.waitKey(1) & 0xFF
            if k_code == 255 and msvcrt.kbhit():
                ch = msvcrt.getch()
                k_code = ch[0] if isinstance(ch, bytes) else ord(ch)
            if k_code == 255:
                continue
            if k_code in (27, ord("q")):
                break

            key = chr(k_code).lower() if k_code < 128 else ""
            if key == "w" and arm:
                arm.set_position(x=step_linear, relative=True, speed=60, wait=False)
            elif key == "s" and arm:
                arm.set_position(x=-step_linear, relative=True, speed=60, wait=False)
            elif key == "a" and arm:
                arm.set_position(y=step_linear, relative=True, speed=60, wait=False)
            elif key == "d" and arm:
                arm.set_position(y=-step_linear, relative=True, speed=60, wait=False)
            elif key == "r" and arm:
                arm.set_position(z=step_linear, relative=True, speed=60, wait=False)
            elif key == "f" and arm:
                arm.set_position(z=-step_linear, relative=True, speed=60, wait=False)
            elif key == "," and arm:
                arm_angles[0] += step_angle
                arm.set_servo_angle(angle=arm_angles[:7], speed=40, wait=False)
            elif key == "." and arm:
                arm_angles[0] -= step_angle
                arm.set_servo_angle(angle=arm_angles[:7], speed=40, wait=False)
            elif key == "g" and can:
                can.grip_bottle()
                grip_state = 1.0
                status_text = "HAND: GRIPPED BOTTLE (0x03 Stall Clamp)"
            elif key == "o" and can:
                can.release_bottle()
                grip_state = 0.0
                status_text = "HAND: OPENED FINGERS (0x02 Release)"
            elif key == "h" and arm:
                free_drive = not free_drive
                arm.clean_error()
                arm.set_mode(2 if free_drive else 0)
                arm.set_state(0)
                status_text = f"Free-Drive {'ON' if free_drive else 'OFF'}"
            elif key == "e":
                if not recording:
                    ep_idx = get_next_episode_idx()
                    recording = True
                    ep_steps = []
                    trace_history = []
                    ep_folder = os.path.join(DATASET_DIR, f"episode_{ep_idx:03d}")
                    os.makedirs(ep_folder, exist_ok=True)
                    status_text = f"RECORDING episode_{ep_idx:03d}..."
                else:
                    recording = False
                    if len(ep_steps) >= 5:
                        for i in range(len(ep_steps) - 1):
                            ep_steps[i]["action"] = ep_steps[i + 1]["state"][:8]
                        with open(os.path.join(ep_folder, "steps.json"), "w", encoding="utf-8") as f:
                            json.dump(ep_steps, f, indent=2)
                        last_saved_steps = list(ep_steps)
                        status_text = f"SAVED episode_{ep_idx:03d} ({len(ep_steps)} frames)!"
                        ep_idx = get_next_episode_idx()
            elif key == "0" and arm:
                free_drive = False
                arm.clean_error()
                arm.set_mode(0)
                arm.set_state(0)
                arm.set_servo_angle(angle=HOME_JOINT_DEG, speed=35, wait=True)
                if can:
                    can.release_bottle()
                    grip_state = 0.0
                status_text = "Returned to HOME."
    finally:
        cv2.destroyAllWindows()
        if pipeline:
            try:
                pipeline.stop()
            except Exception:
                pass
        if can:
            can.close()
        if arm:
            arm.clean_error()
            arm.set_mode(0)
            arm.set_state(0)
            arm.disconnect()


if __name__ == "__main__":
    main()
