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
import sys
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
sys.path.insert(0, "/home/lms/contact_graspnet_pytorch")
sys.path.insert(0, "/home/lms/contact_graspnet_pytorch/contact_graspnet_pytorch")

from grasp_geometric_multi import (
    GRIPPER_SPECS,
    _check_finger_collision,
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
    if len(s_pts) > 4000:
        s_pts = s_pts[np.linspace(0, len(s_pts) - 1, 4000, dtype=int)]
    obj_tree = cKDTree(obj_pts_world)
    d_to_obj, _ = obj_tree.query(s_pts, k=1)
    obs_pts = s_pts[(d_to_obj > 0.016) & (s_pts[:, 2] > table_z + 0.008)]
    return cKDTree(obs_pts) if len(obs_pts) > 10 else None


def _refine_and_validate_grasp(
    T: np.ndarray,
    pts_64: np.ndarray,
    obj_tree: cKDTree,
    spec: dict,
    is_suction: bool,
    table_z: float = 0.800,
):
    """
    Validate tabletop approach angle, on-object proximity, and real pinch width along +X.
    Returns `(T_refined, actual_width)` or `None` if physically ungraspable for this gripper.
    """
    # 1. Enforce genuine overhead tabletop approach (thin parts <20mm require near-vertical <=25 deg
    #    so one finger does not hit the table while the opposing finger floats above the thin part!)
    obj_h = float(np.percentile(pts_64[:, 2], 95) - table_z)
    min_vert = -0.90 if (not is_suction and obj_h < 0.022) else (-0.75 if is_suction else -0.72)
    if T[2, 2] > min_vert:
        return None

    # 2. Must be physically on/near the target object (< 3.5 cm)
    d_obj, _ = obj_tree.query(T[:3, 3], k=1)
    if d_obj > 0.035:
        return None

    T_out = T.copy()
    if is_suction:
        # Snap suction contact point cleanly to local top surface patch
        rel = pts_64 - T_out[:3, 3]
        near_xy = np.linalg.norm(rel[:, :2], axis=1) < 0.018
        if int(near_xy.sum()) < 4:
            return None
        z_top = float(np.percentile(pts_64[near_xy, 2], 90))
        T_out[2, 3] = max(table_z + 0.008, z_top)
        return T_out, float(spec.get("cup_spacing", spec.get("cup_radius", 0.012) * 2.0))

    # 3. For parallel / multi-finger grippers: measure REAL object span along closing axis +X
    rel = pts_64 - T_out[:3, 3]
    px = rel @ T_out[:3, 0]
    py = rel @ T_out[:3, 1]
    in_band = np.abs(py) < 0.028
    if int(in_band.sum()) < 6:
        return None
    bx = px[in_band]
    bz = pts_64[in_band, 2]
    px_lo = float(np.percentile(bx, 3))
    px_hi = float(np.percentile(bx, 97))
    w_actual = px_hi - px_lo
    max_w = float(spec.get("max_width", 0.080))
    min_w = float(spec.get("min_width", 0.004))
    if w_actual < min_w or w_actual > max_w:
        return None

    # Center pinch midpoint accurately along +X closing axis and place Z at solid grip height
    T_out[:3, 3] = T_out[:3, 3] + T_out[:3, 0] * (0.5 * (px_lo + px_hi))
    z_mid = 0.5 * (float(np.percentile(bz, 15)) + float(np.percentile(bz, 85)))
    T_out[2, 3] = max(table_z + 0.010, min(z_mid, table_z + 0.045))
    return T_out, float(w_actual)


class UnifiedGraspEngine:
    def __init__(self):
        self._gg_samplers = {}
        self._cgn_est = None

    def unload(self):
        self._gg_samplers.clear()
        self._cgn_est = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[GraspServer] Unloaded all grasp models from GPU.", flush=True)

    def _get_graspgen(self, variant: str):
        if variant not in self._gg_samplers:
            # Keep only 1 GraspGen checkpoint resident to minimize VRAM
            self._gg_samplers.clear()
            self._cgn_est = None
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

    def estimate_graspgen(
        self,
        obj_pts_world: np.ndarray,
        scene_pts_world: Optional[np.ndarray],
        gripper: str,
        top_k: int = 12,
        table_z: float = 0.800,
    ) -> dict:
        from grasp_gen.grasp_server import GraspGenSampler
        variant = "suction" if gripper.startswith("suction") else "parallel"
        sampler = self._get_graspgen(variant)
        t0 = time.perf_counter()

        pts = np.asarray(obj_pts_world, dtype=np.float32)
        if len(pts) > 2048:
            pts = pts[np.linspace(0, len(pts) - 1, 2048, dtype=int)]

        # Run GraspGen in world coordinates with full 200-sample batch so top-down tabletop grasps aren't pruned before table filtering
        grasps_t, scores_t = GraspGenSampler.run_inference(
            pts, sampler, grasp_threshold=-1.0, num_grasps=200, topk_num_grasps=200
        )
        grasps_np = grasps_t.detach().cpu().numpy() if torch.is_tensor(grasps_t) else np.asarray(grasps_t)
        scores_np = scores_t.detach().cpu().numpy() if torch.is_tensor(scores_t) else np.asarray(scores_t)

        pts_64 = pts.astype(np.float64)
        obj_tree = cKDTree(pts_64)
        scene_tree = _build_scene_obstacle_tree(pts_64, scene_pts_world, table_z)
        spec = GRIPPER_SPECS.get(gripper, GRIPPER_SPECS["robotiq_2f85"])
        f_thick = spec.get("finger_thick", 0.014)
        is_suction = (variant == "suction")

        # Convert GraspGen frame -> unified TCP pinch/contact frame (+Z pointing INTO object, ~[0,0,-1] for top-down):
        #   - robotiq_2f_140: base at z=0, fingertips at z=+0.195m (+Z already points toward object; pinch at +0.185m)
        #   - single_suction_cup_30mm: cup contact face at z=0, stem extends along +Z (+0.069m) -> flip Y & Z so +Z points INTO object!
        out_grasps = []
        for T_g, sc in zip(grasps_np, scores_np):
            T = np.asarray(T_g, dtype=np.float64).copy()
            if is_suction:
                T[:3, 1] *= -1.0
                T[:3, 2] *= -1.0
            else:
                T[:3, 3] = T[:3, 3] + T[:3, 2] * 0.185
            refined = _refine_and_validate_grasp(T, pts_64, obj_tree, spec, is_suction=is_suction, table_z=table_z)
            if refined is None:
                continue
            T_ok, w_ok = refined
            collides = False if is_suction else _check_finger_collision(T_ok, w_ok, scene_tree, f_thick, table_z)
            if is_suction and scene_tree is not None:
                for h_off in (0.025, 0.055):
                    d_obs, _ = scene_tree.query(T_ok[:3, 3] - T_ok[:3, 2] * h_off, k=1)
                    if d_obs < 0.018:
                        collides = True
                        break
            out_grasps.append({
                "pose": T_ok,
                "score": float(sc) * (0.15 if collides else 1.0),
                "width": float(w_ok),
                "collision_free": not collides,
            })

        out_grasps.sort(key=lambda c: (c["collision_free"], c["score"]), reverse=True)
        return {
            "model": "graspgen",
            "variant": variant,
            "gripper": gripper,
            "grasps": out_grasps[:top_k],
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def estimate_contact_graspnet(
        self,
        obj_pts_world: np.ndarray,
        scene_pts_world: Optional[np.ndarray],
        T_world_cam: np.ndarray,
        gripper: str,
        top_k: int = 12,
        table_z: float = 0.800,
    ) -> dict:
        est = self._get_cgn()
        t0 = time.perf_counter()

        T_w_c = np.asarray(T_world_cam, dtype=np.float64)
        T_c_w = np.linalg.inv(T_w_c)

        obj_w = np.asarray(obj_pts_world, dtype=np.float64)
        obj_c = ((T_c_w[:3, :3] @ obj_w.T).T + T_c_w[:3, 3]).astype(np.float32)

        if scene_pts_world is not None and len(scene_pts_world) > 50:
            sc_w = np.asarray(scene_pts_world, dtype=np.float64)
            if len(sc_w) > 10000:
                sc_w = sc_w[np.linspace(0, len(sc_w) - 1, 10000, dtype=int)]
            sc_c = ((T_c_w[:3, :3] @ sc_w.T).T + T_c_w[:3, 3]).astype(np.float32)
            # Always include dense target points inside pc_full_c so thin parts aren't lost to uniform scene subsampling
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

        obj_tree = cKDTree(obj_w)
        scene_tree = _build_scene_obstacle_tree(obj_w, scene_pts_world, table_z)
        spec = GRIPPER_SPECS.get(gripper, GRIPPER_SPECS["robotiq_2f85"])
        f_thick = spec.get("finger_thick", 0.014)
        is_suction = gripper.startswith("suction")

        # Convert Contact-GraspNet Panda base pose -> unified TCP pinch center (gripper_depth = 0.1034m along +Z)
        cgn_tcp_offset_z = 0.1034

        out_grasps = []
        for i in range(len(g_cam)):
            T_w = T_w_c @ np.asarray(g_cam[i], dtype=np.float64)
            T_w[:3, 3] = T_w[:3, 3] + T_w[:3, 2] * cgn_tcp_offset_z
            refined = _refine_and_validate_grasp(T_w, obj_w, obj_tree, spec, is_suction=is_suction, table_z=table_z)
            if refined is None:
                continue
            T_ok, w_ok = refined
            collides = _check_finger_collision(T_ok, w_ok, scene_tree, f_thick, table_z)
            out_grasps.append({
                "pose": T_ok,
                "score": float(s_cam[i]) * (0.15 if collides else 1.0),
                "width": w_ok,
                "collision_free": not collides,
            })

        out_grasps.sort(key=lambda c: (c["collision_free"], c["score"]), reverse=True)
        return {
            "model": "contact_graspnet",
            "gripper": gripper,
            "grasps": out_grasps[:top_k],
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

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
        elif model == "geometric_multi":
            return synthesize_geometric_grasps(obj_pts, scene_pts, gripper=gripper, top_k=top_k, table_z=table_z)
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
