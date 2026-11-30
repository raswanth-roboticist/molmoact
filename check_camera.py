#!/usr/bin/env python3
"""
STANDALONE CAMERA CHECKER & LIVE VIEWER (NO ROBOT / NO HAND REQUIRED)
Tests and opens your external wired 3D camera (Orbbec / RealSense / External USB)
and displays Live RGB + Depth + Bottle Detection in an OpenCV window + Terminal.
"""

import os
import sys
import subprocess

_VENV_PY = r"C:\Users\OMEN\Desktop\.venv\Scripts\python.exe"
if os.path.exists(_VENV_PY) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(_VENV_PY)):
    sys.exit(subprocess.call([_VENV_PY] + sys.argv))

import time
import msvcrt
import psutil

# Kill any older script holding the camera
my_pid = os.getpid()
parent_pid = os.getppid()
for p in psutil.process_iter(["pid", "name", "cmdline"]):
    try:
        if p.info["pid"] not in (my_pid, parent_pid) and "python" in (p.info["name"] or "").lower():
            cmd = " ".join(p.info["cmdline"] or [])
            if any(k in cmd for k in ["1_record", "3_run", "check_camera", "calibrate_camera"]):
                p.kill()
    except Exception:
        pass
time.sleep(0.3)

os.environ["OPENCV_LOG_LEVEL"] = "OFF"
import cv2
try:
    cv2.setLogLevel(0)
except Exception:
    pass
import numpy as np

from importlib.util import spec_from_file_location, module_from_spec

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = spec_from_file_location("molmoact_auto", os.path.join(BASE_DIR, "3_run_molmoact_autonomous.py"))
_mod = module_from_spec(_spec)
_spec.loader.exec_module(_mod)

OrbbecCameraStream = _mod.OrbbecCameraStream
_IdentityAlign = _mod._IdentityAlign
_ColorizerAdapter = _mod._ColorizerAdapter
detect_bottle_overhead = _mod.detect_bottle_overhead
capture_table_baseline = _mod.capture_table_baseline
draw_molmoact_visual_trace = _mod.draw_molmoact_visual_trace
table_xy_to_pixel = _mod.table_xy_to_pixel
TABLE_X1, TABLE_Y1, TABLE_X2, TABLE_Y2 = _mod.TABLE_X1, _mod.TABLE_Y1, _mod.TABLE_X2, _mod.TABLE_Y2
WIDTH, HEIGHT = _mod.WIDTH, _mod.HEIGHT


def check_windows_usb_cameras():
    print("=" * 84)
    print("  [1/2] CHECKING WINDOWS USB PORTS FOR CONNECTED CAMERAS...")
    print("=" * 84)
    try:
        txt = subprocess.check_output(["pnputil", "/enum-devices", "/connected"], text=True, errors="ignore")
        usb_blocks = [b.strip() for b in txt.split("\n\n") if "USB\\VID_" in b]
        for b in usb_blocks:
            lines = {l.split(":")[0].strip(): l.split(":", 1)[1].strip() for l in b.splitlines() if ":" in l}
            inst = lines.get("Instance ID", "")
            desc = lines.get("Device Description", "")
            if "04F2&PID_B627" in inst:
                print(f"  • [INTERNAL WEBCAM - BLOCKED] {desc} ({inst})")
            elif "1D50&PID_606F" in inst:
                print(f"  • [HAND CAN-FD USB ADAPTER]   {desc} ({inst})")
            elif "8087&PID_0AAA" in inst:
                pass
            else:
                print(f"  • [EXTERNAL USB DEVICE FOUND] {desc} ({inst})")
    except Exception as e:
        print(f"  [WARN] Could not query pnputil: {e}")


def main():
    check_windows_usb_cameras()
    print("\n" + "=" * 84)
    print("  [2/2] STARTING LIVE CAMERA VIEWER (Press [Q] or [ESC] to Quit)")
    print("=" * 84)

    pipeline = OrbbecCameraStream(width=WIDTH, height=HEIGHT)
    pipeline.start()
    align = _IdentityAlign()
    colorizer = _ColorizerAdapter()
    baseline_depth = capture_table_baseline(pipeline, align, num_frames=6)

    win_name = "Camera Check Alone (Live RGB + Depth + Bottle Detection)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 480)

    last_print = 0.0
    try:
        while True:
            raw = pipeline.wait_for_frames(500)
            if raw is None:
                continue
            frames = align.process(raw)
            df = frames.get_depth_frame()
            cf = frames.get_color_frame()
            if not df or not cf:
                continue

            color_img, depth_img, found, (bx, by), depth_mm, cam_pose, (tx, ty, tz) = detect_bottle_overhead(
                df, cf, colorizer, baseline_depth=baseline_depth
            )
            cv2.rectangle(color_img, (TABLE_X1, TABLE_Y1), (TABLE_X2, TABLE_Y2), (0, 255, 0), 2)

            now = time.time()
            if found:
                s_preview = 1.0 if ty >= 0 else -1.0
                px_home = table_xy_to_pixel(414.0, 24.0)
                px_side = table_xy_to_pixel(tx, np.clip(ty + s_preview * 65.0, -355.0, 355.0))
                px_down = table_xy_to_pixel(tx, np.clip(ty + s_preview * 55.0, -355.0, 355.0))
                px_pick = (bx, by)
                px_drop = table_xy_to_pixel(638.0, 20.0 * s_preview)
                trace_px_list = [px_home, px_side, px_down, px_pick, px_drop]
                draw_molmoact_visual_trace(color_img, trace_px_list)
                cv2.putText(
                    color_img,
                    f"LIVE BOTTLE DETECTED: Pixel=({bx},{by}) Depth={depth_mm:.0f}mm -> Table=({tx:.0f},{ty:.0f},86)mm",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 2,
                )
                if now - last_print >= 0.8:
                    print(
                        f"  [CAMERA LIVE] {pipeline.camera_name} | BOTTLE Pixel=({bx},{by}) | Depth={depth_mm:.0f}mm | Robot XYZ=({tx:.0f},{ty:.0f},86)mm",
                        flush=True,
                    )
                    last_print = now
            else:
                if pipeline.mode != "waiting_usb":
                    cv2.putText(
                        color_img,
                        f"CAMERA STREAMING ({pipeline.camera_name}) - Place bottle in green box",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 255, 255), 2,
                    )
                if now - last_print >= 1.5:
                    print(f"  [CAMERA STATUS] Mode={pipeline.mode} | Device={pipeline.camera_name}", flush=True)
                    last_print = now

            cv2.imshow(win_name, np.hstack((color_img, depth_img)))
            k = cv2.waitKey(1) & 0xFF
            if k == 255 and msvcrt.kbhit():
                ch = msvcrt.getch()
                k = ch[0] if isinstance(ch, bytes) else ord(ch)
            if k in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()


if __name__ == "__main__":
    main()
