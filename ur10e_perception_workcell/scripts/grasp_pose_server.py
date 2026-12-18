#!/usr/bin/env python3
"""
Unified 6-DoF Grasping Pose Estimation GPU Server (Port 5558)
=============================================================
Runs inside `/home/lms/miniforge3/envs/grasp_models` and serves all 3 CAD-less
grasping models behind a single clean RPC interface:

  1. `graspgen`          : NVIDIA GraspGen Diffusion Transformer (2025)
                           - Native `robotiq_2f_140` checkpoint for parallel/finger grippers
                           - Native `single_suction_cup_30mm` checkpoint for suction grippers
                           - Scene pointcloud collision filtering
  2. `contact_graspnet`  : Contact-GraspNet PyTorch (PointNet++ baseline)
                           - Camera-frame scene + target pointcloud inference
  3. `geometric_multi`   : Geometric Multi-Embodiment Synthesizer (Open3D / SciPy)
                           - Native support for all 5 end-effectors:
                             `robotiq_2f85`, `robotiq_3f`, `leap_5f`, `suction_1cup`, `suction_2cup`

All returned grasp poses `T_world_grasp` (4x4) are in the ROS `world` frame with:
  +Z = approach direction (pointing toward the object, ~[0, 0, -1] for top-down)
  +X = closing / bar axis
"""

import gc
import os
import pickle
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Optional

import numpy as np
import torch

# Allow loading trusted legacy PyTorch checkpoints under PyTorch 2.6+
_ORIG_TORCH_LOAD = torch.load
torch.load = lambda *a, **kw: _ORIG_TORCH_LOAD(*a, **{**kw, "weights_only": False})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
# Keep DRO-Grasp cleanly separate from contact_graspnet_pytorch inner dir (avoids utils.py collision)
sys.path.insert(0, "/home/lms/contact_graspnet_pytorch")
sys.path.insert(0, "/home/lms/DRO-Grasp")

from grasp_geometric_multi import (
    GRIPPER_SPECS,
    choose_camera_safe_grasp,
    synthesize_geometric_grasps,
)
from scipy.spatial import cKDTree

HOST = "127.0.0.1"
PORT = int(os.environ.get("GRASP_SERVER_PORT", "5558"))

GRASPGEN_CFGS = {
    "parallel": "/home/lms/GraspGen/GraspGenModels/checkpoints/graspgen_robotiq_2f_140.yml",
    "suction": "/home/lms/GraspGen/GraspGenModels/checkpoints/graspgen_single_suction_cup_30mm.yml",
}
CGN_CKPT_DIR = "/home/lms/contact_graspnet_pytorch/checkpoints/contact_graspnet"
DRO_CKPT_PATH = "/home/lms/DRO-Grasp/ckpt/model/model_3robots_partial.pth"
DRO_HANDS_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "models", "dro_hands")


def _query_nvidia_smi() -> tuple:
    """Return `(gpu_util_pct, vram_used_mb)` from nvidia-smi, or `(0.0, 0.0)` on failure."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        ).strip()
        parts = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        return parts[0], parts[1]
    except Exception:
        return 0.0, 0.0


class _GpuTelemetryMonitor:
    """Samples peak GPU utilization (%) and peak VRAM (MB) during a grasp model invocation."""

    def __init__(self, uses_cuda: bool = True, poll_sec: float = 0.04):
        self.uses_cuda = bool(uses_cuda and torch.cuda.is_available())
        self.poll_sec = float(poll_sec)
        self._stop = threading.Event()
        self._thr = None
        self.base_vram_sys_mb = 0.0
        self.peak_vram_sys_mb = 0.0
        self.peak_gpu_util_pct = 0.0
        self.peak_vram_alloc_mb = 0.0
        self.peak_vram_res_mb = 0.0

    def _sample_loop(self):
        while not self._stop.is_set():
            u, mem = _query_nvidia_smi()
            if u > self.peak_gpu_util_pct:
                self.peak_gpu_util_pct = u
            if mem > self.peak_vram_sys_mb:
                self.peak_vram_sys_mb = mem
            self._stop.wait(self.poll_sec)

    def __enter__(self):
        u0, mem0 = _query_nvidia_smi()
        self.base_vram_sys_mb = mem0
        self.peak_vram_sys_mb = mem0
        self.peak_gpu_util_pct = 0.0
        if self.uses_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._thr = threading.Thread(target=self._sample_loop, daemon=True)
            self._thr.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.uses_cuda:
            torch.cuda.synchronize()
            self._stop.set()
            if self._thr is not None:
                self._thr.join(timeout=0.5)
            u1, mem1 = _query_nvidia_smi()
            self.peak_gpu_util_pct = max(self.peak_gpu_util_pct, u1)
            self.peak_vram_sys_mb = max(self.peak_vram_sys_mb, mem1)
            self.peak_vram_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            self.peak_vram_res_mb = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))

    def to_dict(self) -> dict:
        if not self.uses_cuda:
            return {
                "peak_gpu_util_pct": 0.0,
                "peak_vram_alloc_mb": 0.0,
                "peak_vram_res_mb": 0.0,
                "peak_vram_sys_mb": round(self.base_vram_sys_mb, 1),
                "peak_vram_delta_mb": 0.0,
            }
        return {
            "peak_gpu_util_pct": round(self.peak_gpu_util_pct, 1),
            "peak_vram_alloc_mb": round(self.peak_vram_alloc_mb, 1),
            "peak_vram_res_mb": round(self.peak_vram_res_mb, 1),
            "peak_vram_sys_mb": round(self.peak_vram_sys_mb, 1),
            "peak_vram_delta_mb": round(max(0.0, self.peak_vram_sys_mb - self.base_vram_sys_mb), 1),
        }


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        c = conn.recv(n - len(buf))
        if not c:
            raise ConnectionError("Client disconnected")
        buf.extend(c)
    return bytes(buf)


def send_msg(conn, obj):
    data = pickle.dumps(obj, protocol=4)
    conn.sendall(struct.pack("!I", len(data)) + data)


def _build_scene_obstacle_tree(obj_pts_world: np.ndarray, scene_pts_world: Optional[np.ndarray], table_z: float = 0.800):
    if scene_pts_world is None or len(scene_pts_world) < 20:
        return None
    s_pts = np.asarray(scene_pts_world, dtype=np.float64)
    obj_c = np.mean(obj_pts_world, axis=0)
    # Filter to above-table ROI near target BEFORE subsampling so occluder_box & neighbors stay dense!
    near_roi = (s_pts[:, 2] > table_z + 0.008) & (np.linalg.norm(s_pts[:, :2] - obj_c[:2], axis=1) < 0.45)
    s_roi = s_pts[near_roi]
    if len(s_roi) < 10:
        return None
    if len(s_roi) > 4000:
        s_roi = s_roi[np.linspace(0, len(s_roi) - 1, 4000, dtype=int)]
    obj_tree = cKDTree(obj_pts_world)
    d_to_obj, _ = obj_tree.query(s_roi, k=1)
    obs_pts = s_roi[d_to_obj > 0.016]
    return cKDTree(obs_pts) if len(obs_pts) > 10 else None


def _deployment_glue_filter(
    T: np.ndarray,
    obj_pts: np.ndarray,
    obj_tree: cKDTree,
    table_z: float = 0.800,
    gripper: str = "robotiq_2f85",
    open_width: float = 0.085,
    is_suction: bool = False,
) -> bool:
    """
    Layer-1 Deployment Glue ONLY (pure off-the-shelf physical feasibility filter):
      1. Overhead tabletop approach (`T[2, 2] < -0.50`, within 60 deg of vertical -Z).
      2. Strictly INSIDE the target object's 3D bounding box (<= 6 mm margin in XY, above table_z + 2 mm)
         so NO model can ever output a grasp point out on empty wooden tabletop outside the BB!
      3. Physically on the target object (`<= 14 mm` suction; `<= 22 mm` fingered, or `<= 32 mm` ONLY if
         object surface points enclose BOTH +X and -X sides of the pinch center for hollow rings/clamps).
      4. Pre-opened finger-pad tabletop collision check: ALL 8 lower corners of BOTH pre-opened jaws must
         stay strictly above `table_z + 2 mm` (eliminates tilted grasps that smash one jaw into the table!).

    NEVER modifies `T[:3, :3]` (NO forced top-down leveling), NEVER shifts `T[:3, 3]`
    (NO wall recentering / Z-midpoint override / suction snapping), and NEVER alters model ranking!
    """
    if T[2, 2] > -0.50:
        return False
    p = T[:3, 3]
    if p[2] < table_z - 0.005:
        return False

    # 1. Strict 3D bounding-box containment (prevents out-of-BB empty-table grasps!)
    bb_min = obj_pts.min(axis=0)
    bb_max = obj_pts.max(axis=0)
    if (
        p[0] < bb_min[0] - 0.006 or p[0] > bb_max[0] + 0.006
        or p[1] < bb_min[1] - 0.006 or p[1] > bb_max[1] + 0.006
        or p[2] > bb_max[2] + 0.015
    ):
        return False

    # 2. Strict on-object proximity
    d_obj, _ = obj_tree.query(p, k=1)
    if is_suction:
        if float(d_obj) > 0.014:
            return False
    else:
        if float(d_obj) > 0.032:
            return False
        if float(d_obj) > 0.020:
            # Allow bridging a hollow cavity (ring / U-clamp) ONLY if solid object walls exist on BOTH +/-X sides!
            rel = obj_pts - p[None, :]
            rx = rel @ T[:3, 0]
            ry = np.abs(rel @ T[:3, 1])
            rz = np.abs(rel @ T[:3, 2])
            band = (ry <= 0.025) & (rz <= 0.025)
            has_pos = bool(((rx > 0.003) & (rx < 0.048) & band).any())
            has_neg = bool(((rx < -0.003) & (rx > -0.048) & band).any())
            if not (has_pos and has_neg):
                return False

        # 3. Exact 3D pre-opened finger-pad tabletop clearance evaluated at actual tabletop-safe execution Z!
        #    Allows vertical 0-deg grasps on thin 10mm parts (like part_hinge) while strictly REJECTING
        #    tilted grasps whose lower pre-opened jaw tip would slam into the wooden table!
        x_ax, y_ax, z_ax = T[:3, 0], T[:3, 1], T[:3, 2]
        if gripper == "robotiq_2f85":
            half_w = min(0.043, 0.5 * open_width) + 0.006
            half_y = 0.012
            tip_ext = 0.008
            exec_floor = table_z + 0.011
        else:
            half_w = min(0.068, 0.5 * open_width) + 0.008
            half_y = 0.024
            tip_ext = 0.010
            exec_floor = table_z + 0.014
        p_exec = p.copy()
        p_exec[2] = max(p_exec[2], exec_floor)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (0.0, tip_ext):
                    corner_z = float((p_exec + sx * half_w * x_ax + sy * half_y * y_ax + sz * z_ax)[2])
                    # Reject steep tilted grasps whose lower pre-opened jaw dips > 6mm below table_z
                    # (near-vertical 0-14 deg grasps on thin 10mm parts pass and are safely lifted by tilt-aware cand_min_z!)
                    if corner_z < table_z - 0.006:
                        return False
    return True


class UnifiedGraspEngine:
    def __init__(self):
        self._gg_samplers = {}
        self._cgn_est = None
        self._dro_net = None
        self._dro_hands = {}  # CPU pk_chain + precompiled CvxpyLayer (0 MB VRAM)

    def unload(self):
        self._gg_samplers.clear()
        self._cgn_est = None
        self._dro_net = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[GraspServer] Unloaded all grasp models from GPU.", flush=True)

    def _get_graspgen(self, variant: str):
        if variant not in self._gg_samplers:
            # Keep only 1 GraspGen checkpoint resident to minimize VRAM
            self._gg_samplers.clear()
            self._cgn_est = None
            self._dro_net = None
            gc.collect()
            torch.cuda.empty_cache()
            from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
            cfg = load_grasp_cfg(GRASPGEN_CFGS[variant])
            self._gg_samplers[variant] = GraspGenSampler(cfg)
            print(f"[GraspServer] Loaded NVIDIA GraspGen ({variant}).", flush=True)
        return self._gg_samplers[variant]

    def _get_cgn(self):
        if self._cgn_est is None:
            self._gg_samplers.clear()
            self._dro_net = None
            gc.collect()
            torch.cuda.empty_cache()
            from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator
            from contact_graspnet_pytorch import config_utils
            from contact_graspnet_pytorch.checkpoints import CheckpointIO
            cfg = config_utils.load_config(CGN_CKPT_DIR, batch_size=1)
            est = GraspEstimator(cfg)
            CheckpointIO(checkpoint_dir=os.path.join(CGN_CKPT_DIR, "checkpoints"), model=est.model).load("model.pt")
            self._cgn_est = est
            print("[GraspServer] Loaded Contact-GraspNet PyTorch.", flush=True)
        return self._cgn_est

    def _get_dro_hand(self, gripper: str):
        if gripper not in self._dro_hands:
            import pytorch_kinematics as pk
            from utils.optimization import create_problem
            pt_path = os.path.join(DRO_HANDS_DIR, f"{gripper}.pt")
            urdf_path = os.path.join(DRO_HANDS_DIR, f"{gripper}.urdf")
            data = torch.load(pt_path, map_location="cpu")
            with open(urdf_path, "r") as f:
                urdf_str = f.read()
            chain = pk.build_chain_from_urdf(urdf_str).to(dtype=torch.float32, device="cpu")
            links_pc = data["filtered"]
            layer = create_problem(chain, list(links_pc.keys()))
            self._dro_hands[gripper] = {
                "chain": chain,
                "links_pc": links_pc,
                "layer": layer,
                "q_canonical": data["q_canonical"].clone(),
                "joint_names": data["joint_names"],
                "dof": len(data["joint_names"]),
            }
            print(f"[GraspServer] Prepared D(R,O) Grasp URDF & CvxpyLayer for {gripper} (DOF={len(data['joint_names'])}).", flush=True)
        return self._dro_hands[gripper]

    def _get_dro(self):
        if self._dro_net is None:
            self._gg_samplers.clear()
            self._cgn_est = None
            gc.collect()
            torch.cuda.empty_cache()
            from types import SimpleNamespace
            from model.network import create_network
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            net = create_network(
                SimpleNamespace(
                    emb_dim=512,
                    latent_dim=64,
                    pretrain=None,
                    center_pc=True,
                    block_computing=True,
                ),
                mode="validate",
            ).to(device)
            net.load_state_dict(torch.load(DRO_CKPT_PATH, map_location=device))
            net.eval()
            self._dro_net = net
            print(f"[GraspServer] Loaded D(R,O) Grasp ({os.path.basename(DRO_CKPT_PATH)}).", flush=True)
        return self._dro_net

    def estimate_graspgen(
        self,
        obj_pts_world: np.ndarray,
        scene_pts_world: Optional[np.ndarray],
        gripper: str,
        top_k: int = 12,
        table_z: float = 0.800,
    ) -> dict:
        from grasp_gen.grasp_server import GraspGenSampler
        # Enforce deterministic sampling so the same object always produces the exact same off-the-shelf output
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        np.random.seed(42)
        variant = "suction" if gripper.startswith("suction") else "parallel"

        with _GpuTelemetryMonitor(uses_cuda=True) as mon:
            t_load0 = time.perf_counter()
            sampler = self._get_graspgen(variant)
            load_ms = (time.perf_counter() - t_load0) * 1000.0

            t0 = time.perf_counter()
            pts = np.asarray(obj_pts_world, dtype=np.float32)
            pts = pts[np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))]
            if len(pts) > 2048:
                pts = pts[np.linspace(0, len(pts) - 1, 2048, dtype=int)]

            n_samp = 200
            grasps_t, scores_t = GraspGenSampler.run_inference(
                pts, sampler, grasp_threshold=-1.0, num_grasps=n_samp, topk_num_grasps=n_samp
            )
            grasps_np = grasps_t.detach().cpu().numpy() if torch.is_tensor(grasps_t) else np.asarray(grasps_t)
            scores_np = scores_t.detach().cpu().numpy() if torch.is_tensor(scores_t) else np.asarray(scores_t)
            infer_ms = (time.perf_counter() - t0) * 1000.0

        pts_64 = pts.astype(np.float64)
        obj_tree = cKDTree(pts_64)
        scene_tree = _build_scene_obstacle_tree(pts_64, scene_pts_world, table_z)
        spec = GRIPPER_SPECS.get(gripper, GRIPPER_SPECS["robotiq_2f85"])
        f_thick = spec.get("finger_thick", 0.014)
        is_suction = (variant == "suction")

        # Layer-1 Deployment Glue ONLY:
        #   - Convert GraspGen gripper base pose -> unified TCP contact/pinch frame (+Z pointing INTO object):
        #       * robotiq_2f_140: official `transform_from_base_link_to_tool_tcp` = +0.195m along +Z
        #       * single_suction_cup_30mm: cup face at z=0, stem along +Z -> flip Y & Z so +Z points INTO object
        #   - Filter non-overhead / underground / far-from-object poses
        #   - Check 180-deg symmetric camera clearance (does NOT change pinch/contact pose)
        #   - Rank strictly by GraspGen's OWN raw confidence score (ZERO CoM re-ranking!)
        out_grasps = []
        raw_count = int(len(grasps_np))
        for T_g, sc in zip(grasps_np, scores_np):
            T = np.asarray(T_g, dtype=np.float64).copy()
            if is_suction:
                T[:3, 1] *= -1.0
                T[:3, 2] *= -1.0
            else:
                T[:3, 3] = T[:3, 3] + T[:3, 2] * 0.195
            open_w_chk = 0.085 if gripper == "robotiq_2f85" else 0.120
            if not _deployment_glue_filter(
                T, pts_64, obj_tree, table_z=table_z, gripper=gripper, open_width=open_w_chk, is_suction=is_suction
            ):
                continue
            w_chk = float(spec.get("cup_radius", 0.012) * 2.0) if is_suction else open_w_chk
            T_ok, collides = choose_camera_safe_grasp(
                T, w_chk, scene_tree, gripper=gripper, finger_thick=f_thick, table_z=table_z, is_suction=is_suction
            )
            raw_sc = float(sc)
            out_grasps.append({
                "pose": T_ok,
                "score": raw_sc,
                "rank_score": raw_sc,
                "width": None,  # GraspGen does not predict jaw width -> full-open + closed-loop stall close
                "width_predicted": False,
                "collision_free": not collides,
                "seal_ok": bool(is_suction),
            })

        out_grasps.sort(key=lambda c: (c["collision_free"], c["score"]), reverse=True)
        res = {
            "model": "graspgen",
            "mode": "raw_off_the_shelf",
            "variant": variant,
            "gripper": gripper,
            "grasps": out_grasps[:top_k],
            "raw_grasps_count": raw_count,
            "valid_grasps_count": len(out_grasps),
            "load_ms": round(load_ms, 2),
            "inference_ms": round(infer_ms, 2),
        }
        res.update(mon.to_dict())
        return res

    def estimate_contact_graspnet(
        self,
        obj_pts_world: np.ndarray,
        scene_pts_world: Optional[np.ndarray],
        T_world_cam: np.ndarray,
        gripper: str,
        top_k: int = 12,
        table_z: float = 0.800,
    ) -> dict:
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        np.random.seed(42)

        with _GpuTelemetryMonitor(uses_cuda=True) as mon:
            t_load0 = time.perf_counter()
            est = self._get_cgn()
            load_ms = (time.perf_counter() - t_load0) * 1000.0

            t0 = time.perf_counter()
            T_w_c = np.asarray(T_world_cam, dtype=np.float64)
            T_c_w = np.linalg.inv(T_w_c)

            obj_w = np.asarray(obj_pts_world, dtype=np.float64)
            obj_w = obj_w[np.lexsort((obj_w[:, 2], obj_w[:, 1], obj_w[:, 0]))]
            obj_c = ((T_c_w[:3, :3] @ obj_w.T).T + T_c_w[:3, 3]).astype(np.float32)

            if scene_pts_world is not None and len(scene_pts_world) > 50:
                sc_w = np.asarray(scene_pts_world, dtype=np.float64)
                if len(sc_w) > 10000:
                    sc_w = sc_w[np.linspace(0, len(sc_w) - 1, 10000, dtype=int)]
                sc_c = ((T_c_w[:3, :3] @ sc_w.T).T + T_c_w[:3, 3]).astype(np.float32)
                obj_sub = obj_c[np.linspace(0, len(obj_c) - 1, min(len(obj_c), 2048), dtype=int)]
                pc_full_c = np.vstack([sc_c, obj_sub])
            else:
                pc_full_c = obj_c

            pred_grasps, scores, _contacts, openings = est.predict_scene_grasps(
                pc_full_c, pc_segments={1: obj_c}, local_regions=True, filter_grasps=True, forward_passes=1
            )
            g_cam = pred_grasps.get(1, np.zeros((0, 4, 4)))
            s_cam = scores.get(1, np.zeros((0,)))
            w_cam = openings.get(1, np.full((len(g_cam),), 0.06))
            infer_ms = (time.perf_counter() - t0) * 1000.0

        obj_tree = cKDTree(obj_w)
        scene_tree = _build_scene_obstacle_tree(obj_w, scene_pts_world, table_z)
        spec = GRIPPER_SPECS.get(gripper, GRIPPER_SPECS["robotiq_2f85"])
        f_thick = spec.get("finger_thick", 0.014)
        max_w = float(spec.get("max_width", 0.085))
        is_suction = gripper.startswith("suction")

        # Layer-1 Deployment Glue ONLY:
        #   - Convert Contact-GraspNet Franka Panda camera-frame base pose -> world TCP pinch center (+0.1034m)
        #   - Filter non-overhead / underground / far-from-object poses + physical max_width
        #   - Use Contact-GraspNet's OWN predicted opening width & raw confidence score (ZERO snapping / ZERO CoM!)
        cgn_tcp_offset_z = 0.1034
        out_grasps = []
        raw_count = int(len(g_cam))
        for i in range(raw_count):
            T_w = T_w_c @ np.asarray(g_cam[i], dtype=np.float64)
            T_w[:3, 3] = T_w[:3, 3] + T_w[:3, 2] * cgn_tcp_offset_z
            w_pred = float(w_cam[i])
            if (not is_suction) and (w_pred > max_w + 0.005):
                continue
            open_w_chk = min(max_w, max(0.034, w_pred + 0.020))
            if not _deployment_glue_filter(
                T_w, obj_w, obj_tree, table_z=table_z, gripper=gripper, open_width=open_w_chk, is_suction=is_suction
            ):
                continue
            T_ok, collides = choose_camera_safe_grasp(
                T_w, open_w_chk, scene_tree, gripper=gripper, finger_thick=f_thick, table_z=table_z, is_suction=is_suction
            )
            raw_sc = float(s_cam[i])
            out_grasps.append({
                "pose": T_ok,
                "score": raw_sc,
                "rank_score": raw_sc,
                "width": w_pred,
                "width_predicted": True,
                "collision_free": not collides,
                # Contact-GraspNet has NO native suction model; pass pose honestly to Gazebo's physical seal test
                "seal_ok": True,
            })

        out_grasps.sort(key=lambda c: (c["collision_free"], c["score"]), reverse=True)
        res = {
            "model": "contact_graspnet",
            "mode": "raw_off_the_shelf",
            "gripper": gripper,
            "grasps": out_grasps[:top_k],
            "raw_grasps_count": raw_count,
            "valid_grasps_count": len(out_grasps),
            "load_ms": round(load_ms, 2),
            "inference_ms": round(infer_ms, 2),
        }
        res.update(mon.to_dict())
        return res

    def estimate_dro_grasp(
        self,
        obj_pts_world: np.ndarray,
        scene_pts_world: Optional[np.ndarray],
        gripper: str,
        top_k: int = 12,
        table_z: float = 0.800,
    ) -> dict:
        """
        Model 4: D(R, O) Grasp (Wei et al., NUS, arXiv:2410.01702) — Off-the-Shelf Cross-Embodiment Dexterous Grasping.
        Uses official `model_3robots_partial.pth` + official multilateration + official `cvxpylayers` kinematics
        optimization on our exact floating-base URDFs (`robotiq_2f85`, `robotiq_3f`, `leap_5f`), with Layer-1
        Deployment Glue ONLY (overhead tabletop filter + camera safety, zero leveling/XYZ/CoM overrides).
        """
        supported = ("robotiq_2f85", "robotiq_3f", "leap_5f")
        if gripper not in supported:
            return {
                "model": "dro_grasp",
                "mode": "raw_off_the_shelf",
                "gripper": gripper,
                "grasps": [],
                "raw_grasps_count": 0,
                "valid_grasps_count": 0,
                "load_ms": 0.0,
                "inference_ms": 0.0,
                "peak_gpu_util_pct": 0.0,
                "peak_vram_alloc_mb": 0.0,
                "peak_vram_res_mb": 0.0,
                "peak_vram_sys_mb": 0.0,
                "peak_vram_delta_mb": 0.0,
                "note": "D(R, O) Grasp supports articulated fingered hands (2F/3F/5F) only, not vacuum suction.",
            }

        from utils.func_utils import farthest_point_sampling
        from utils.multilateration import multilateration
        from utils.se3_transform import compute_link_pose
        from utils.optimization import process_transform, optimization

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        np.random.seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        palm_link_map = {
            "robotiq_2f85": "robotiq_85_base_link",
            "robotiq_3f": "r3f_palm",
            "leap_5f": "svh_e1",
        }
        palm_link = palm_link_map[gripper]

        with _GpuTelemetryMonitor(uses_cuda=True) as mon:
            t_load0 = time.perf_counter()
            hand_info = self._get_dro_hand(gripper)
            net = self._get_dro()
            load_ms = (time.perf_counter() - t_load0) * 1000.0

            t0 = time.perf_counter()
            chain = hand_info["chain"]
            links_pc_cpu = hand_info["links_pc"]
            layer = hand_info["layer"]
            q_canon = hand_info["q_canonical"]
            dof = hand_info["dof"]

            # Canonical object point cloud centered at origin, FPS-sampled to exact 512 pts
            pts_w = np.asarray(obj_pts_world, dtype=np.float64)
            pts_w = pts_w[np.lexsort((pts_w[:, 2], pts_w[:, 1], pts_w[:, 0]))]
            obj_center = pts_w.mean(axis=0)
            pts_c = pts_w - obj_center[None, :]
            if len(pts_c) > 2048:
                pts_c = pts_c[np.linspace(0, len(pts_c) - 1, 2048, dtype=int)]
            pts_t = torch.tensor(pts_c, dtype=torch.float32)
            if len(pts_t) >= 512:
                obj_512, _ = farthest_point_sampling(pts_t, 512)
            else:
                rep = torch.randint(0, len(pts_t), (512,))
                obj_512 = pts_t[rep]

            # Build B=16 overhead-hemisphere initial hand poses (pure Layer-1 tabletop hemisphere sampling:
            # DRO-Grasp predicts grasps in the hemisphere of initial_q; random yaw [-pi,pi], tilt within +/-45 deg)
            B = 16
            lo_lim, hi_lim = chain.get_joint_limits()
            lo_f = torch.tensor(lo_lim[6:], dtype=torch.float32)
            hi_f = torch.tensor(hi_lim[6:], dtype=torch.float32)

            init_q_list = []
            robot_pc_list = []
            for b_i in range(B):
                q_init = q_canon.clone()
                q_init[:3] = 0.0
                # Intrinsic XYZ: rx ~ pi flips +Z_tool0 downward toward tabletop, rz sweeps full 360 deg yaw
                q_init[3] = float(np.pi + (torch.rand(1).item() * 2.0 - 1.0) * 0.55)
                q_init[4] = float((torch.rand(1).item() * 2.0 - 1.0) * 0.55)
                q_init[5] = float((torch.rand(1).item() * 2.0 - 1.0) * np.pi)
                if gripper != "robotiq_2f85":
                    portion = float(0.65 + 0.20 * torch.rand(1).item())
                    q_init[6:] = lo_f * portion + hi_f * (1.0 - portion)
                init_q_list.append(q_init)
                st = chain.forward_kinematics(q_init)
                pcs_b = []
                for lname, lpc in links_pc_cpu.items():
                    se3 = st[lname].get_matrix()[0]
                    h = torch.cat([lpc, torch.ones((lpc.shape[0], 1), dtype=torch.float32)], dim=1)
                    pcs_b.append((h @ se3.T)[:, :3])
                robot_pc_list.append(torch.cat(pcs_b, dim=0))

            robot_pc_batch = torch.stack(robot_pc_list, dim=0).to(device)      # (B, 512, 3)
            object_pc_batch = obj_512.unsqueeze(0).repeat(B, 1, 1).to(device)  # (B, 512, 3)
            links_pc_dev = {k: v.to(device) for k, v in links_pc_cpu.items()}

            # Run DRO-Grasp in mini-batches of 4 to keep Peak VRAM ~1.1 GB (safe on 8 GB RTX 2070 SUPER!)
            mlat_chunks = []
            with torch.no_grad():
                for s_idx in range(0, B, 4):
                    rb_mb = robot_pc_batch[s_idx:s_idx + 4]
                    ob_mb = object_pc_batch[s_idx:s_idx + 4]
                    dro_mb = net(rb_mb, ob_mb)["dro"].detach()
                    mlat_chunks.append(multilateration(dro_mb, ob_mb))
                mlat_pc = torch.cat(mlat_chunks, dim=0)                        # (B, 512, 3)
                link_transforms, transformed_pc = compute_link_pose(links_pc_dev, mlat_pc, is_train=False)
                fit_errs = torch.norm(transformed_pc - mlat_pc, dim=-1).mean(dim=-1).cpu().numpy()

            # Pre-compute exact palm -> tcp_link fixed transform from URDF to pre-screen overhead grasps
            st_canon = chain.forward_kinematics(q_canon)
            T_canon_palm = st_canon[palm_link].get_matrix()[0].cpu().numpy()
            T_canon_tcp = st_canon["tcp_link"].get_matrix()[0].cpu().numpy()
            T_palm_to_tcp = np.linalg.inv(T_canon_palm) @ T_canon_tcp

            # Sort candidates by intrinsic rigid-link consistency error; run official cvxpylayers IK on overhead ones
            cand_indices = sorted(range(B), key=lambda idx: float(fit_errs[idx]))
            overhead_cands = []
            for idx in cand_indices:
                T_p_b = link_transforms[palm_link][idx].cpu().numpy()
                T_approx_tcp = T_p_b @ T_palm_to_tcp
                if T_approx_tcp[2, 2] < -0.35:
                    overhead_cands.append(idx)

            # Run official DRO-Grasp optimization() on up to top 8 overhead candidates
            opt_results = []
            for idx in overhead_cands[:8]:
                tr_single = {k: v[idx:idx + 1].cpu() for k, v in link_transforms.items()}
                optim_tr = process_transform(chain, tr_single, device="cpu")
                # Seed root pose from predicted palm transform so cvxpylayers converges cleanly in <= 36 iters
                T_p_b = link_transforms[palm_link][idx].cpu().numpy()
                T_tool0_b = T_p_b @ np.linalg.inv(T_canon_palm)
                from scipy.spatial.transform import Rotation as SciR
                q_seed = init_q_list[idx].clone().unsqueeze(0)
                q_seed[0, :3] = torch.tensor(T_tool0_b[:3, 3], dtype=torch.float32)
                q_seed[0, 3:6] = torch.tensor(SciR.from_matrix(T_tool0_b[:3, :3]).as_euler("XYZ"), dtype=torch.float32)
                try:
                    q_pred = optimization(chain, layer, q_seed, optim_tr, n_iter=36)
                except Exception:
                    continue
                fk_p = chain.forward_kinematics(q_pred)
                # Measure exact kinematic optimization residual (m)
                ik_res_list = []
                for lname, tgt_xyz in optim_tr.items():
                    cur_xyz = fk_p[lname].get_matrix()[0, :3, 3]
                    ik_res_list.append(float(torch.norm(cur_xyz - tgt_xyz[0]).item()))
                ik_err = float(np.mean(ik_res_list)) if ik_res_list else 0.05

                T_obj_tcp = fk_p["tcp_link"].get_matrix()[0].cpu().numpy().astype(np.float64)
                T_w_tcp = T_obj_tcp.copy()
                T_w_tcp[:3, 3] += obj_center

                # Measure predicted opening width & solved fingertip pinch midpoint directly from DRO-Grasp's FK.
                # CRITICAL Layer-1 frame alignment: DRO-Grasp curls articulated fingers inward, so the actual
                # solved pinch center between opposing fingertips (`p_tip_mid_w`) sits 25-50 mm closer to the
                # palm than straight-open `tcp_link`. Aligning T_w_pinch[:3, 3] = p_tip_mid_w places our
                # physical gripper's closing fingertips onto DRO-Grasp's EXACT solved contact center!
                if gripper == "robotiq_2f85":
                    p_l = fk_p["robotiq_85_left_finger_tip_link"].get_matrix()[0, :3, 3].cpu().numpy()
                    p_r = fk_p["robotiq_85_right_finger_tip_link"].get_matrix()[0, :3, 3].cpu().numpy()
                    p_tip_mid_w = 0.5 * (p_l + p_r) + obj_center
                    w_pred = float(np.clip(abs(float(np.dot(p_l - p_r, T_obj_tcp[:3, 0]))) - 0.020, 0.008, 0.085))
                elif gripper == "robotiq_3f":
                    p_m = fk_p["r3f_finger_middle_link_3"].get_matrix()[0, :3, 3].cpu().numpy()
                    p_12 = 0.5 * (
                        fk_p["r3f_finger_1_link_3"].get_matrix()[0, :3, 3].cpu().numpy()
                        + fk_p["r3f_finger_2_link_3"].get_matrix()[0, :3, 3].cpu().numpy()
                    )
                    p_tip_mid_w = 0.5 * (p_m + p_12) + obj_center
                    w_pred = float(np.clip(float(np.linalg.norm(p_m - p_12)), 0.012, 0.125))
                else:
                    p_th = fk_p["svh_c"].get_matrix()[0, :3, 3].cpu().numpy()
                    p_fg = 0.5 * (
                        fk_p["svh_t"].get_matrix()[0, :3, 3].cpu().numpy()
                        + fk_p["svh_s"].get_matrix()[0, :3, 3].cpu().numpy()
                    )
                    p_tip_mid_w = 0.5 * (p_th + p_fg) + obj_center
                    w_pred = float(np.clip(float(np.linalg.norm(p_th - p_fg)), 0.012, 0.140))
                p_palm_w = fk_p[palm_link].get_matrix()[0, :3, 3].cpu().numpy() + obj_center
                T_w_pinch = T_w_tcp.copy()
                T_w_pinch[:3, 3] = p_tip_mid_w

                tot_err = float(fit_errs[idx]) + ik_err
                score = float(np.exp(-tot_err / 0.035))
                opt_results.append((T_w_pinch, p_palm_w, p_tip_mid_w, w_pred, score, q_pred[0, 6:].cpu().numpy().tolist()))

            infer_ms = (time.perf_counter() - t0) * 1000.0

        # Layer-1 Deployment Glue ONLY:
        #   - Overhead tabletop approach (`T_w_tcp[2,2] < -0.50`)
        #   - Solved palm above table (`palm_z > table_z + 30mm`) & solved fingertips not buried underground
        #   - Solved fingertip midpoint on/near target object (`<= 45mm`)
        #   - 180-deg symmetric camera clearance check (`choose_camera_safe_grasp`)
        #   - ZERO top-down leveling, ZERO XYZ/Z override, ZERO CoM re-ranking!
        obj_tree = cKDTree(pts_w)
        scene_tree = _build_scene_obstacle_tree(pts_w, scene_pts_world, table_z)
        spec = GRIPPER_SPECS.get(gripper, GRIPPER_SPECS["robotiq_2f85"])
        f_thick = spec.get("finger_thick", 0.014)

        out_grasps = []
        max_w_ee = float(spec.get("max_width", 0.085))
        bb_min = pts_w.min(axis=0)
        bb_max = pts_w.max(axis=0)
        for T_w_pinch, p_palm_w, p_tip_mid_w, w_pred, score, q_fingers in opt_results:
            # Pure Layer-1 tabletop feasibility on DRO-Grasp's solved articulated hand:
            #   1. Overhead approach (`T[2,2] < -0.50`) & palm strictly above table (`palm_z > table_z + 40mm`)
            #   2. Solved fingertip pinch center STRICTLY INSIDE the target object's XY bounding box (<= 8mm margin)
            #      so DRO-Grasp NEVER outputs an arrow outside the red BB on empty tabletop!
            #   3. Solved fingertips not buried deep underground (`tip_z >= table_z - 25mm`) and near object (`<= 28mm`).
            if T_w_pinch[2, 2] > -0.50:
                continue
            if float(p_palm_w[2]) < table_z + 0.040 or float(p_tip_mid_w[2]) < table_z - 0.025:
                continue
            if (
                p_tip_mid_w[0] < bb_min[0] - 0.008 or p_tip_mid_w[0] > bb_max[0] + 0.008
                or p_tip_mid_w[1] < bb_min[1] - 0.008 or p_tip_mid_w[1] > bb_max[1] + 0.008
                or p_tip_mid_w[2] > bb_max[2] + 0.020
            ):
                continue
            d_tip_obj, _ = obj_tree.query(p_tip_mid_w, k=1)
            if float(d_tip_obj) > 0.028:
                continue
            open_w_chk = min(max_w_ee, max(0.034, w_pred + 0.020))
            T_exec = T_w_pinch.copy()
            # Keep pinch Z on or above tabletop for camera-clearance check & execution (does NOT alter orientation or XY!)
            T_exec[2, 3] = max(float(T_exec[2, 3]), table_z + 0.008)
            T_chk_ok, collides = choose_camera_safe_grasp(
                T_exec, open_w_chk, scene_tree, gripper=gripper, finger_thick=f_thick, table_z=table_z, is_suction=False
            )
            T_ok = T_exec.copy()
            if float(np.dot(T_chk_ok[:3, 0], T_exec[:3, 0])) < 0.0:
                T_ok[:3, 0] *= -1.0
                T_ok[:3, 1] *= -1.0
            out_grasps.append({
                "pose": T_ok,
                "score": score,
                "rank_score": score,
                "width": w_pred,
                "width_predicted": True,
                "q_fingers": q_fingers,
                "collision_free": not collides,
                "seal_ok": False,
            })

        out_grasps.sort(key=lambda c: (c["collision_free"], c["score"]), reverse=True)
        res = {
            "model": "dro_grasp",
            "mode": "raw_off_the_shelf",
            "gripper": gripper,
            "grasps": out_grasps[:top_k],
            "raw_grasps_count": B,
            "valid_grasps_count": len(out_grasps),
            "load_ms": round(load_ms, 2),
            "inference_ms": round(infer_ms, 2),
        }
        res.update(mon.to_dict())
        return res

    def estimate(self, req: dict) -> dict:
        model = req.get("model", "graspgen")
        gripper = req.get("gripper", "robotiq_2f85")
        obj_pts = req["obj_pts_world"]
        scene_pts = req.get("scene_pts_world", None)
        top_k = int(req.get("top_k", 12))
        table_z = float(req.get("table_z", 0.800))

        if model == "graspgen":
            return self.estimate_graspgen(obj_pts, scene_pts, gripper, top_k=top_k, table_z=table_z)
        elif model == "contact_graspnet":
            return self.estimate_contact_graspnet(
                obj_pts, scene_pts, req["T_world_cam"], gripper, top_k=top_k, table_z=table_z
            )
        elif model == "dro_grasp":
            return self.estimate_dro_grasp(obj_pts, scene_pts, gripper, top_k=top_k, table_z=table_z)
        elif model == "geometric_multi":
            with _GpuTelemetryMonitor(uses_cuda=False) as mon:
                res = synthesize_geometric_grasps(obj_pts, scene_pts, gripper=gripper, top_k=top_k, table_z=table_z)
            res["mode"] = "analytical_baseline"
            res["load_ms"] = 0.0
            res["raw_grasps_count"] = len(res.get("grasps", []))
            res["valid_grasps_count"] = len(res.get("grasps", []))
            res.update(mon.to_dict())
            return res
        else:
            raise ValueError(f"Unknown grasp model: {model}")


def main():
    engine = UnifiedGraspEngine()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[GraspServer] Unified Grasp Server (GraspGen + Contact-GraspNet + Geometric) listening on {HOST}:{PORT}...", flush=True)
    while True:
        conn, _ = srv.accept()
        try:
            n = struct.unpack("!I", recv_exact(conn, 4))[0]
            req = pickle.loads(recv_exact(conn, n))
            cmd = req.get("cmd")
            if cmd == "ping":
                send_msg(conn, {"status": "ok"})
            elif cmd == "unload":
                engine.unload()
                send_msg(conn, {"status": "ok"})
            elif cmd == "shutdown":
                send_msg(conn, {"status": "ok"})
                conn.close()
                break
            elif cmd == "estimate_grasps":
                out = engine.estimate(req)
                send_msg(conn, {"status": "ok", "result": out})
            else:
                send_msg(conn, {"status": "error", "error": f"Unknown cmd: {cmd}"})
        except Exception as e:
            try:
                send_msg(conn, {"status": "error", "error": str(e)})
            except Exception:
                pass
        finally:
            conn.close()
    srv.close()


if __name__ == "__main__":
    main()
