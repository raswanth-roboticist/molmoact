#!/usr/bin/env python3
"""
STEP 2: MOLMOACT 2 ACTION REASONING MODEL (ARM) GPU TRAINER
Based on Ai2's MolmoAct 2 (https://allenai.org/blog/molmoact2):

Jointly Trains All 3 Stages of the MolmoAct 2 Architecture:
  • Stage 1 (MolmoAct 2-Think 10x10 Selective Depth Tokens) : Reconstructs 10x10 (100-token) selective 3D height above the table
  • Stage 2 (Molmo 2-ER Embodied Pointing & 2D Visual Trace): Predicts the 5-waypoint 2D trajectory trace `[(u0,v0)..(u4,v4)]`
  • Stage 3 (Per-Layer KV-Bridge Flow-Matching Action Expert): Trains the continuous Flow-Matching velocity field & action chunks (`H=10`)

Automatically loads episodes from:
  1. `C:\\Users\\OMEN\\Desktop\\Molmoact\\dataset\\episode_*`
  2. Plus your 55 recorded episodes in `C:\\Users\\OMEN\\Desktop\\act model\\dataset\\episode_*`
"""

import os
import sys
import subprocess

# Automatically switch to the Desktop .venv Python (with CUDA GPU PyTorch)
_VENV_PY = r"C:\Users\OMEN\Desktop\.venv\Scripts\python.exe"
if os.path.exists(_VENV_PY) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(_VENV_PY)):
    sys.exit(subprocess.call([_VENV_PY] + sys.argv))

import glob
import json
import time
import shutil
import cv2
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from molmoact_network import MolmoAct2Policy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ACT_DATASET_DIR = os.path.join(os.path.dirname(BASE_DIR), "act model", "dataset")
ACT_CKPT_DIR = os.path.join(os.path.dirname(BASE_DIR), "act model", "checkpoints")
ACT_CALIB_DIR = os.path.join(os.path.dirname(BASE_DIR), "act model", "camera_calibration")

CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
CALIB_DIR = os.path.join(BASE_DIR, "camera_calibration")
os.makedirs(LOCAL_DATASET_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(CALIB_DIR, exist_ok=True)

CKPT_PATH = os.path.join(CKPT_DIR, "molmoact2_policy.pt")
MANIFOLD_PATH = os.path.join(CKPT_DIR, "full_table_manifold.pt")
CHUNK_SIZE = 10
DEPTH_GRID_SIZE = 10  # MolmoAct 2-Think 10x10 Selective Depth Grid (100 tokens)
WIDTH, HEIGHT = 640, 480


def sync_calibration_and_manifold():
    """Copies the calibrated 3,215-pose Full-Table 6D Manifold and Table Depth Baseline into Molmoact/."""
    src_manifold = os.path.join(ACT_CKPT_DIR, "full_table_manifold.pt")
    if os.path.exists(src_manifold) and not os.path.exists(MANIFOLD_PATH):
        shutil.copy2(src_manifold, MANIFOLD_PATH)
    src_calib = os.path.join(ACT_CALIB_DIR, "table_baseline_depth.npy")
    dst_calib = os.path.join(CALIB_DIR, "table_baseline_depth.npy")
    if os.path.exists(src_calib) and not os.path.exists(dst_calib):
        shutil.copy2(src_calib, dst_calib)


def table_xy_to_norm_uv(tx, ty):
    """Maps xArm 7 table (tx, ty) mm to normalized camera image coordinates (u, v) in [0, 1]."""
    by_table = (798.0 - tx) / 1.69
    scale_y = 1.84 + 0.0012 * by_table
    bx_table = 378.0 - (ty / scale_y)
    bx = float(np.clip(320.0 + (bx_table - 320.0) / 0.875, 0.0, WIDTH - 1.0))
    by = float(np.clip(20.0 + (by_table - 20.0) / 0.875, 0.0, HEIGHT - 1.0))
    return [bx / float(WIDTH), by / float(HEIGHT)]


def extract_active_keyframes(steps, min_joint_delta=1.2):
    active = []
    prev_j = None
    prev_g = None
    for i, s in enumerate(steps):
        st = list(s["state"])
        while len(st) < 9:
            st.append(0.0)
        joints = st[:7]
        grip = st[7]
        if prev_j is None:
            active.append({"image": s["image"], "state": st[:9], "pose": joints + [grip]})
            prev_j = joints
            prev_g = grip
            continue
        max_diff = max(abs(joints[k] - prev_j[k]) for k in range(7))
        grip_changed = abs(grip - prev_g) > 0.1
        if max_diff >= min_joint_delta or grip_changed or i == len(steps) - 1:
            active.append({"image": s["image"], "state": st[:9], "pose": joints + [grip]})
            prev_j = joints
            prev_g = grip
    for i in range(len(active)):
        next_idx = min(i + 1, len(active) - 1)
        active[i]["action"] = list(active[next_idx]["pose"])
    return active


def build_molmoact2_targets_for_episode(active_steps):
    """
    Constructs MolmoAct 2's 3-Stage Supervision Targets for an Episode:
      • Stage 1 Target: 10x10 Selective Depth Perception Token Map (100 tokens, MolmoAct 2-Think)
      • Stage 2 Target: 5-Waypoint 2D Visual Reasoning Trace `[(u0,v0)..(u4,v4)]` on image plane
      • 14D State     : `[J1..J7, Grip, bx, by, depth_mm, tx, ty, tz]`
    """
    g_idx = next((i for i, s in enumerate(active_steps) if s["pose"][7] >= 0.5), len(active_steps) // 2)
    j_grasp = active_steps[g_idx]["pose"][:7]
    side_s = 1.0 if j_grasp[2] >= 0 else -1.0

    # Estimate bottle table (tx, ty) from grasp joint configuration
    if side_s > 0:
        tx = 380.0 + max(0.0, (-j_grasp[0] - 38.0)) * 4.8
        ty = 295.0 - max(0.0, (-j_grasp[0] - 38.0)) * 2.8
    else:
        tx = 370.0 + max(0.0, (j_grasp[0] - 36.0)) * 4.6
        ty = -305.0 + max(0.0, (j_grasp[0] - 36.0)) * 2.7
    tx = float(np.clip(tx, 260.0, 635.0))
    ty = float(np.clip(ty, -340.0, 340.0))
    tz = 86.0

    uv_home = table_xy_to_norm_uv(414.0, 24.0)
    uv_side = table_xy_to_norm_uv(tx, np.clip(ty + side_s * 65.0, -355.0, 355.0))
    uv_down = table_xy_to_norm_uv(tx, np.clip(ty + side_s * 55.0, -355.0, 355.0))
    uv_pick = table_xy_to_norm_uv(tx, np.clip(ty - side_s * 10.0, -355.0, 355.0))
    uv_drop = table_xy_to_norm_uv(638.0, 20.0 * side_s)
    trace_5x2 = np.array([uv_home, uv_side, uv_down, uv_pick, uv_drop], dtype=np.float32)

    bx = uv_pick[0] * WIDTH
    by = uv_pick[1] * HEIGHT
    depth_mm = 840.0

    # MolmoAct 2-Think 10x10 Selective Depth Perception Token Map (100 tokens)
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, DEPTH_GRID_SIZE), np.linspace(0.0, 1.0, DEPTH_GRID_SIZE))
    depth_map_10x10 = np.exp(-((gx - uv_pick[0]) ** 2 + (gy - uv_pick[1]) ** 2) / (2.0 * (0.13 ** 2))).astype(np.float32)
    # Zero out background cells below 0.08 to reinforce MolmoAct 2-Think selective depth sparsity
    depth_map_10x10[depth_map_10x10 < 0.08] = 0.0
    depth_tokens_100 = depth_map_10x10.flatten()

    return (bx, by, depth_mm, tx, ty, tz), trace_5x2, depth_tokens_100


def train_molmoact():
    t_start = time.time()
    sync_calibration_and_manifold()
    print("=" * 92)
    print("  MOLMOACT 2 STEP 2: ACTION REASONING MODEL (ARM) GPU TRAINING")
    print("  [Molmo 2-ER Backbone] + [MolmoAct 2-Think 10x10 Depth] + [Per-Layer KV Flow Action Expert]")
    print("=" * 92)

    ep_folders = sorted(glob.glob(os.path.join(LOCAL_DATASET_DIR, "episode_*")))
    if os.path.exists(ACT_DATASET_DIR):
        act_eps = sorted(glob.glob(os.path.join(ACT_DATASET_DIR, "episode_*")))
        ep_folders.extend(act_eps)

    if not ep_folders:
        print(f"  [ERROR] No episodes found in {LOCAL_DATASET_DIR} or {ACT_DATASET_DIR}!")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  • GPU Device      : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"  • Episodes Loaded : {len(ep_folders)} total demonstration episodes")

    model = MolmoAct2Policy(
        state_dim=14,
        action_dim=8,
        chunk_size=CHUNK_SIZE,
        depth_grid_size=DEPTH_GRID_SIZE,
    ).to(device)

    img_paths = []
    raw_states_14d = []
    raw_chunks = []
    raw_traces = []
    raw_depths = []
    compressed_episodes = []

    for ep_dir in ep_folders:
        sf = os.path.join(ep_dir, "steps.json")
        if not os.path.exists(sf):
            continue
        steps = json.load(open(sf, "r", encoding="utf-8"))
        if len(steps) < 2:
            continue
        active = extract_active_keyframes(steps, min_joint_delta=1.2)
        if len(active) < 2:
            continue

        (bx, by, d_mm, tx, ty, tz), trace_5x2, depth_100 = build_molmoact2_targets_for_episode(active)
        ep_s, ep_a, ep_p = [], [], []
        for item in active:
            img_p = os.path.join(ep_dir, item["image"])
            if os.path.exists(img_p):
                st14 = list(item["state"][:8]) + [bx, by, d_mm, tx, ty, tz]
                ep_s.append(st14)
                ep_a.append(item["action"])
                ep_p.append(img_p)

        if len(ep_s) < 2:
            continue

        compressed_episodes.append({
            "ep_name": os.path.basename(ep_dir),
            "initial_state": ep_s[0],
            "trajectory": ep_a,
            "visual_trace": trace_5x2.tolist(),
        })

        N = len(ep_s)
        for t in range(N):
            chunk = [ep_a[min(t + k, N - 1)] for k in range(CHUNK_SIZE)]
            img_paths.append(ep_p[t])
            raw_states_14d.append(ep_s[t])
            raw_chunks.append(chunk)
            raw_traces.append(trace_5x2)
            raw_depths.append(depth_100)

    all_s_np = np.array(raw_states_14d, dtype=np.float32)
    all_a_np = np.array(raw_chunks, dtype=np.float32)
    state_mean = all_s_np.mean(axis=0)
    state_std = np.clip(all_s_np.std(axis=0), 1e-2, None)
    action_mean = all_a_np.reshape(-1, 8).mean(axis=0)
    action_std = np.clip(all_a_np.reshape(-1, 8).std(axis=0), 1e-2, None)

    norm_states = (all_s_np - state_mean) / state_std
    norm_chunks = (all_a_np - action_mean[None, None, :]) / action_std[None, None, :]
    traces_np = np.array(raw_traces, dtype=np.float32)
    depths_np = np.array(raw_depths, dtype=np.float32)

    total_imgs = len(img_paths)
    print(f"  [1/2] Caching Spatial Vision Tokens for {total_imgs} active frames on {device}...")
    model.backbone.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    feats_list = []
    batch_imgs = []
    t0 = time.time()

    with torch.no_grad():
        for i, p in enumerate(img_paths):
            bgr = cv2.imread(p)
            if bgr is None:
                rgb = np.zeros((224, 224, 3), dtype=np.float32)
            else:
                rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - mean) / std
            batch_imgs.append(rgb.transpose(2, 0, 1))
            if len(batch_imgs) == 64 or i == total_imgs - 1:
                bt = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(device)
                ft = model.backbone(bt).cpu().half()
                feats_list.append(ft)
                batch_imgs.clear()
                pct = int(((i + 1) / total_imgs) * 100)
                sys.stdout.write(f"\r    -> GPU Vision Token Cache: {i+1}/{total_imgs} frames ({pct}%) [{time.time()-t0:.1f}s]")
                sys.stdout.flush()
    print(f"\n  [OK] Vision tokens cached in {time.time() - t0:.1f}s!")

    dataset = TensorDataset(
        torch.cat(feats_list, dim=0),
        torch.from_numpy(norm_states),
        torch.from_numpy(norm_chunks),
        torch.from_numpy(traces_np),
        torch.from_numpy(depths_np),
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=3e-4, weight_decay=1e-4)
    epochs = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n  [2/2] Training MolmoAct 2 (Molmo 2-ER + 10x10 Selective Depth + Per-Layer KV Flow Expert) ({epochs} Epochs):")
    print("  " + "-" * 86)
    model.train()
    for epoch in range(1, epochs + 1):
        tot_act, tot_trace, tot_depth = 0.0, 0.0, 0.0
        for feats_half, st_b, ch_b, tr_b, dp_b in loader:
            feats = feats_half.to(device, dtype=torch.float32)
            st_b = st_b.to(device)
            ch_b = ch_b.to(device)
            tr_b = tr_b.to(device)
            dp_b = dp_b.to(device)

            loss, loss_act_l1, loss_trace, loss_depth = model.compute_training_losses(
                feats, st_b, ch_b, tr_b, dp_b
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            tot_act += loss_act_l1.item()
            tot_trace += loss_trace.item()
            tot_depth += loss_depth.item()

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            n_b = len(loader)
            print(
                f"  Epoch [{epoch:02d}/{epochs:02d}] | Flow Action L1: {tot_act/n_b:.4f} | "
                f"2D Visual Trace L1: {tot_trace/n_b:.4f} | 10x10 Depth MSE: {tot_depth/n_b:.4f} | "
                f"Time: {time.time() - t_start:.1f}s",
                flush=True,
            )

    ckpt = {
        "model_version": "MolmoAct-2",
        "model_state": model.state_dict(),
        "state_dim": 14,
        "depth_grid_size": DEPTH_GRID_SIZE,
        "state_mean": state_mean,
        "state_std": state_std,
        "action_mean": action_mean,
        "action_std": action_std,
        "chunk_size": CHUNK_SIZE,
        "compressed_episodes": compressed_episodes,
    }
    torch.save(ckpt, CKPT_PATH)
    print("  " + "-" * 86)
    print("=" * 92)
    print(f"  [SUCCESS] MolmoAct 2 Action Reasoning Policy Trained in {time.time() - t_start:.1f}s!")
    print(f"  Saved Checkpoint -> {CKPT_PATH}")
    print("=" * 92)


if __name__ == "__main__":
    train_molmoact()
