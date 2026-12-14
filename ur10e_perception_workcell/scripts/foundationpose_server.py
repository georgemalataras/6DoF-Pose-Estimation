#!/home/lms/miniforge3/envs/foundationpose/bin/python3
"""
NVIDIA FoundationPose Persistent Inference Server (Multi-Object + Tracking + Re-ID).

Supports:
1. Initial stochastic registration (`estimate`) for active parts.
2. Real-time continuous tracking (`track_step`) via FoundationPose `track_one()`.
3. Out-of-FOV Re-Identification & Color-Agnostic Geometric Disambiguation (`reid_and_register`)
   with incremental dynamic deployment ONLY for brand-new unseen parts (e.g. `part_pcb`).
4. Detailed latency & GPU VRAM telemetry for benchmarking against MegaPose.
"""

import json
import logging
import os
import pickle
import socket
import struct
import sys
import time

FOUNDATIONPOSE_DIR = "/home/lms/FoundationPose"
if FOUNDATIONPOSE_DIR not in sys.path:
    sys.path.insert(0, FOUNDATIONPOSE_DIR)

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import trimesh
import nvdiffrast.torch as dr

from estimater import ScorePredictor, PoseRefinePredictor, FoundationPose
from Utils import set_seed

HOST = "127.0.0.1"
PORT = 5555


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket) -> dict:
    raw_len = recv_exact(conn, 4)
    (msg_len,) = struct.unpack(">I", raw_len)
    payload = recv_exact(conn, msg_len)
    return pickle.loads(payload)


def send_msg(conn: socket.socket, obj: dict):
    payload = pickle.dumps(obj, protocol=4)
    conn.sendall(struct.pack(">I", len(payload)) + payload)


class MultiPartFoundationPoseEngine:
    """Holds shared Scorer/Refiner/Rasterizer and per-part FoundationPose estimators."""

    def __init__(self, manifest_path: str):
        set_seed(0)
        t0 = time.perf_counter()
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(manifest_path)))
        with open(manifest_path, "r") as f:
            self.manifest = json.load(f)
        self.manifest_by_id = {m["id"]: m for m in self.manifest}

        print("[FoundationPoseServer] Loading ScorePredictor & PoseRefinePredictor onto GPU...", flush=True)
        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()
        self.estimators = {}
        self.meshes = {}
        self.tf_to_center = {}

        # Load ONLY initially active parts; replacement parts (e.g. part_pcb) are deployed dynamically later
        for item in self.manifest:
            if item.get("active_initial", True):
                self._load_estimator(item["id"])

        self.cold_load_time_s = time.perf_counter() - t0
        self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        print(
            f"[FoundationPoseServer] Ready ({len(self.estimators)} active estimators) in "
            f"{self.cold_load_time_s:.2f}s | Peak VRAM: {self.peak_vram_mb:.1f} MB",
            flush=True,
        )

    def _load_estimator(self, part_id: str) -> float:
        if part_id in self.estimators:
            return 0.0
        t0 = time.perf_counter()
        item = self.manifest_by_id[part_id]
        mesh_path = os.path.join(self.base_dir, item["mesh_obj"])
        mesh = trimesh.load(mesh_path)
        est = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            debug_dir="/tmp/fp_debug",
            debug=0,
            glctx=self.glctx,
        )
        self.estimators[part_id] = est
        self.meshes[part_id] = mesh
        self.tf_to_center[part_id] = est.get_tf_to_centered_mesh().detach().cpu().numpy()
        dt = time.perf_counter() - t0
        print(f"[FoundationPoseServer] Deployed estimator '{part_id}' in {dt * 1000:.1f} ms", flush=True)
        return dt * 1000.0

    def estimate_batch(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, masks: dict, iteration: int = 5) -> dict:
        results = {}
        torch.cuda.reset_peak_memory_stats()
        for part_id, mask in masks.items():
            if part_id not in self.estimators:
                self._load_estimator(part_id)
            mask_bool = np.asarray(mask, dtype=bool)
            if mask_bool.sum() < 20:
                continue

            est = self.estimators[part_id]
            t0 = time.perf_counter()
            try:
                pose_uncentered = est.register(
                    K=K.astype(np.float64),
                    rgb=rgb,
                    depth=depth.astype(np.float64),
                    ob_mask=mask_bool,
                    iteration=iteration,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                pose_uncentered = np.asarray(pose_uncentered, dtype=np.float64)
                pose_centered = est.pose_last.detach().cpu().numpy().astype(np.float64)
                if pose_centered.ndim == 3:
                    pose_centered = pose_centered[0]
                vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                results[part_id] = {
                    "pose_centered_in_cam": pose_centered,
                    "pose_bottom_in_cam": pose_uncentered,
                    "latency_ms": dt_ms,
                    "vram_mb": vram_mb,
                    "method": "register",
                }
            except Exception as e:
                print(f"[FoundationPoseServer] Error estimating {part_id}: {e}", flush=True)
        torch.cuda.empty_cache()
        return results

    def track_step(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, cam_pred_poses: dict, iteration: int = 2) -> dict:
        """Continuous tracking via FoundationPose track_one() using FK-predicted camera poses."""
        results = {}
        depth_f64 = depth.astype(np.float64)
        K_f64 = K.astype(np.float64)
        for part_id, T_cam_pred in cam_pred_poses.items():
            if part_id not in self.estimators:
                continue
            est = self.estimators[part_id]
            t0 = time.perf_counter()
            try:
                est.pose_last = torch.as_tensor(T_cam_pred, device="cuda", dtype=torch.float32).reshape(1, 4, 4)
                pose_uncentered = est.track_one(rgb=rgb, depth=depth_f64, K=K_f64, iteration=iteration)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                pose_uncentered = np.asarray(pose_uncentered, dtype=np.float64)
                pose_centered = est.pose_last.detach().cpu().numpy().astype(np.float64)
                if pose_centered.ndim == 3:
                    pose_centered = pose_centered[0]
                results[part_id] = {
                    "pose_centered_in_cam": pose_centered,
                    "pose_bottom_in_cam": pose_uncentered,
                    "latency_ms": dt_ms,
                    "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                    "method": "track_one",
                }
            except Exception as e:
                print(f"[FoundationPoseServer] track_one error for {part_id}: {e}", flush=True)
        return results

    def _score_candidate(self, est: FoundationPose, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, pose_centered: np.ndarray) -> float:
        """Evaluate FoundationPose ScorePredictor for a single candidate pose."""
        scores, _ = self.scorer.predict(
            mesh=est.mesh,
            rgb=rgb,
            depth=depth.astype(np.float64),
            K=K.astype(np.float64),
            ob_in_cams=pose_centered.reshape(1, 4, 4).astype(np.float64),
            normal_map=None,
            mesh_tensors=est.mesh_tensors,
            glctx=self.glctx,
            mesh_diameter=est.diameter,
            get_vis=False,
        )
        return float(scores[0])

    def reid_and_register(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        blobs: list,
        known_last_cam_poses: dict,
        new_part_candidates: list,
    ) -> dict:
        """
        Phase 4 Re-Identification & Incremental New-Part Deployment:
        1. Uniquely colored known blobs -> Fast Re-ID via cached orientation + track_one() (NO register).
        2. Same-color / ambiguous blobs -> Color-agnostic 3D geometric matching via ScorePredictor.
        3. Unmatched brand-new blob -> Dynamic deployment + full stochastic register() ONLY for new part.
        """
        results = {}
        depth_f64 = depth.astype(np.float64)
        K_f64 = K.astype(np.float64)

        used_blobs = set()
        matched_parts = set()

        # Count how many blobs claim each unique HSV hue match
        hue_matches_per_part = {}
        for b_idx, blob in enumerate(blobs):
            for pid in blob.get("hue_candidates", []):
                hue_matches_per_part.setdefault(pid, []).append(b_idx)

        # 1. Fast Re-ID for uniquely colored known parts using track_one() (NO register)
        for pid, b_indices in hue_matches_per_part.items():
            if len(b_indices) == 1 and pid in self.estimators and pid in known_last_cam_poses:
                b_idx = b_indices[0]
                blob = blobs[b_idx]
                if len(blob.get("hue_candidates", [])) != 1:
                    continue
                est = self.estimators[pid]
                t0 = time.perf_counter()
                T_seed = np.array(known_last_cam_poses[pid], dtype=np.float64).copy()
                T_seed[:3, 3] = np.array(blob["centroid_cam"], dtype=np.float64)
                try:
                    est.pose_last = torch.as_tensor(T_seed, device="cuda", dtype=torch.float32).reshape(1, 4, 4)
                    pose_uncentered = est.track_one(rgb=rgb, depth=depth_f64, K=K_f64, iteration=4)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    pose_centered = est.pose_last.detach().cpu().numpy().astype(np.float64)
                    if pose_centered.ndim == 3:
                        pose_centered = pose_centered[0]

                    # Verify geometric alignment: 3D center stays near blob centroid
                    dist_to_blob = float(np.linalg.norm(pose_centered[:3, 3] - np.array(blob["centroid_cam"])))
                    if dist_to_blob < 0.06:
                        results[pid] = {
                            "pose_centered_in_cam": pose_centered,
                            "pose_bottom_in_cam": np.asarray(pose_uncentered, dtype=np.float64),
                            "latency_ms": dt_ms,
                            "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                            "method": "reid_track_one",
                            "blob_idx": b_idx,
                        }
                        used_blobs.add(b_idx)
                        matched_parts.add(pid)
                except Exception as e:
                    print(f"[FoundationPoseServer] Fast Re-ID track_one failed for {pid}: {e}", flush=True)

        # 2. First check if any remaining blob is the brand-new replacement part (e.g. part_pcb)
        #    by comparing 3D extents against new_part_candidates, and deploy+register() ONLY for it.
        rem_blobs = [i for i in range(len(blobs)) if i not in used_blobs]
        for new_pid in new_part_candidates:
            if not rem_blobs or new_pid not in self.manifest_by_id:
                continue
            new_ext = np.sort(np.array(self.manifest_by_id[new_pid]["extents"], dtype=np.float64))
            best_b = min(
                rem_blobs,
                key=lambda bi: float(np.linalg.norm(np.sort(np.array(blobs[bi]["world_extents"], dtype=np.float64))[:2] - new_ext[:2])),
            )
            best_diff = float(np.linalg.norm(np.sort(np.array(blobs[best_b]["world_extents"], dtype=np.float64))[:2] - new_ext[:2]))
            if best_diff < 0.055:
                deploy_ms = self._load_estimator(new_pid)
                est = self.estimators[new_pid]
                t0 = time.perf_counter()
                try:
                    pose_unc = est.register(
                        K=K_f64,
                        rgb=rgb,
                        depth=depth_f64,
                        ob_mask=np.asarray(blobs[best_b]["mask"], dtype=bool),
                        iteration=5,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    pose_cen = est.pose_last.detach().cpu().numpy().astype(np.float64)
                    if pose_cen.ndim == 3:
                        pose_cen = pose_cen[0]
                    results[new_pid] = {
                        "pose_centered_in_cam": pose_cen,
                        "pose_bottom_in_cam": np.asarray(pose_unc, dtype=np.float64),
                        "latency_ms": dt_ms,
                        "deploy_ms": deploy_ms,
                        "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                        "method": "new_part_register",
                        "blob_idx": best_b,
                    }
                    used_blobs.add(best_b)
                except Exception as e:
                    print(f"[FoundationPoseServer] New part register failed for {new_pid}: {e}", flush=True)

        # 3. Remaining ambiguous blobs (e.g. the 2 same-color parts!) vs remaining known parts
        #    Disambiguated purely via 3D geometry + FoundationPose ScorePredictor
        rem_blobs = [i for i in range(len(blobs)) if i not in used_blobs]
        rem_known = [pid for pid in known_last_cam_poses.keys() if pid not in matched_parts and pid in self.estimators]

        if rem_blobs and rem_known:
            score_mat = np.full((len(rem_blobs), len(rem_known)), -1e6, dtype=np.float64)
            cand_poses = {}

            for r_i, b_idx in enumerate(rem_blobs):
                blob = blobs[b_idx]
                b_ext = np.sort(np.array(blob["world_extents"], dtype=np.float64))
                for c_j, pid in enumerate(rem_known):
                    item = self.manifest_by_id[pid]
                    m_ext = np.sort(np.array(item["extents"], dtype=np.float64))
                    size_diff = float(np.linalg.norm(b_ext[:2] - m_ext[:2]))
                    est = self.estimators[pid]
                    T_seed = np.array(known_last_cam_poses[pid], dtype=np.float64).copy()
                    T_seed[:3, 3] = np.array(blob["centroid_cam"], dtype=np.float64)
                    try:
                        est.pose_last = torch.as_tensor(T_seed, device="cuda", dtype=torch.float32).reshape(1, 4, 4)
                        pose_unc = est.track_one(rgb=rgb, depth=depth_f64, K=K_f64, iteration=3)
                        pose_cen = est.pose_last.detach().cpu().numpy().astype(np.float64)
                        if pose_cen.ndim == 3:
                            pose_cen = pose_cen[0]
                        fp_score = self._score_candidate(est, rgb, depth, K, pose_cen)
                        combined = fp_score - 35.0 * size_diff
                        if np.isfinite(combined) and np.all(np.isfinite(pose_cen)):
                            score_mat[r_i, c_j] = combined
                            cand_poses[(r_i, c_j)] = (pose_cen, np.asarray(pose_unc, dtype=np.float64), fp_score, size_diff)
                    except Exception as e:
                        print(f"[FoundationPoseServer] Score candidate error ({pid}, blob {b_idx}): {e}", flush=True)

            score_mat = np.nan_to_num(score_mat, nan=-1e6, posinf=-1e6, neginf=-1e6)
            row_ind, col_ind = linear_sum_assignment(-score_mat)
            for r_i, c_j in zip(row_ind, col_ind):
                if (r_i, c_j) not in cand_poses:
                    continue
                pose_cen, pose_unc, fp_score, size_diff = cand_poses[(r_i, c_j)]
                b_idx = rem_blobs[r_i]
                pid = rem_known[c_j]
                results[pid] = {
                    "pose_centered_in_cam": pose_cen,
                    "pose_bottom_in_cam": pose_unc,
                    "latency_ms": 0.0,
                    "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                    "method": "reid_geom_score",
                    "fp_score": fp_score,
                    "blob_idx": b_idx,
                }
                used_blobs.add(b_idx)
                matched_parts.add(pid)

        torch.cuda.empty_cache()
        return results


def main():
    logging.getLogger().setLevel(logging.WARNING)
    manifest_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models",
        "parts_manifest.json",
    )

    os.makedirs("/tmp/fp_debug", exist_ok=True)
    engine = MultiPartFoundationPoseEngine(manifest_path)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[FoundationPoseServer] Listening on {HOST}:{PORT}...", flush=True)

    while True:
        conn, _ = srv.accept()
        try:
            req = recv_msg(conn)
            cmd = req.get("cmd", "estimate")
            if cmd == "ping":
                send_msg(conn, {
                    "status": "ok",
                    "cold_load_time_s": engine.cold_load_time_s,
                    "peak_vram_mb": engine.peak_vram_mb,
                })
            elif cmd == "shutdown":
                send_msg(conn, {"status": "bye"})
                conn.close()
                break
            elif cmd == "estimate":
                res = engine.estimate_batch(
                    rgb=req["rgb"],
                    depth=req["depth"],
                    K=req["K"],
                    masks=req["masks"],
                    iteration=req.get("iteration", 5),
                )
                send_msg(conn, {"status": "ok", "results": res})
            elif cmd == "set_poses":
                for pid, T_cam in req["cam_poses"].items():
                    if pid in engine.estimators:
                        engine.estimators[pid].pose_last = torch.as_tensor(
                            np.asarray(T_cam, dtype=np.float32), device="cuda", dtype=torch.float32
                        ).reshape(1, 4, 4)
                send_msg(conn, {"status": "ok"})
            elif cmd == "track_step":
                res = engine.track_step(
                    rgb=req["rgb"],
                    depth=req["depth"],
                    K=req["K"],
                    cam_pred_poses=req["cam_pred_poses"],
                    iteration=req.get("iteration", 2),
                )
                send_msg(conn, {"status": "ok", "results": res})
            elif cmd == "reid_and_register":
                res = engine.reid_and_register(
                    rgb=req["rgb"],
                    depth=req["depth"],
                    K=req["K"],
                    blobs=req["blobs"],
                    known_last_cam_poses=req["known_last_cam_poses"],
                    new_part_candidates=req.get("new_part_candidates", ["part_pcb"]),
                )
                send_msg(conn, {"status": "ok", "results": res})
            else:
                send_msg(conn, {"status": "error", "error": f"Unknown cmd: {cmd}"})
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                send_msg(conn, {"status": "error", "error": str(e)})
            except Exception:
                pass
        finally:
            conn.close()


if __name__ == "__main__":
    main()
