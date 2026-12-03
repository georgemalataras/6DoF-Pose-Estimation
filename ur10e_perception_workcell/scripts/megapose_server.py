#!/home/lms/miniforge3/envs/megapose/bin/python3
"""
MegaPose Persistent Inference Server (Multi-Object + Refiner Tracking + Re-ID).

Drop-in replacement for `foundationpose_server.py` using the exact same TCP RPC protocol:
1. Initial pose estimation (`estimate`) using MegaPose coarse + multi-hypothesis refiner (+ optional ICP).
2. Continuous tracking (`track_step`) via MegaPose `forward_refiner()` seeded from FK-predicted poses.
3. Out-of-FOV Re-Identification & Color-Agnostic Geometric Disambiguation (`reid_and_register`)
   using MegaPose refiner + coarse scoring model (`forward_scoring_model`), plus full registration
   ONLY for brand-new unseen parts (e.g. `part_t_connector`).
4. Detailed latency & GPU VRAM telemetry for apples-to-apples benchmarking against FoundationPose.
"""

import json
import logging
import os
import pickle
import socket
import struct
import sys
import time
from pathlib import Path

# MegaPose config.py expects CONDA_PREFIX to be set
os.environ.setdefault("CONDA_PREFIX", "/home/lms/miniforge3/envs/megapose")
os.environ.setdefault("MEGAPOSE_DATA_DIR", "/home/lms/megapose6d/local_data")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch
import trimesh

from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
from megapose.datasets.scene_dataset import ObjectData
from megapose.inference.types import ObservationTensor
from megapose.inference.utils import make_detections_from_object_data
from megapose.utils.load_model import NAMED_MODELS, load_named_model
from megapose.utils.tensor_collection import PandasTensorCollection

HOST = "127.0.0.1"
PORT = int(os.environ.get("POSE_SERVER_PORT", "5555"))
DEFAULT_MODEL = os.environ.get("MEGAPOSE_MODEL", "megapose-1.0-RGB-multi-hypothesis-icp")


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


class MultiPartMegaPoseEngine:
    """Holds shared MegaPose PoseEstimator (coarse + refiner + optional ICP) for all manifest parts."""

    def __init__(self, manifest_path: str, model_name: str = DEFAULT_MODEL):
        t0 = time.perf_counter()
        self.model_name = model_name
        self.model_info = NAMED_MODELS[model_name]
        self.requires_depth = bool(self.model_info.get("requires_depth", False))

        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(manifest_path)))
        with open(manifest_path, "r") as f:
            self.manifest = json.load(f)
        self.manifest_by_id = {m["id"]: m for m in self.manifest}

        # Build RigidObjectDataset (Panda3D uses preload_cache=False so unseen parts load lazily)
        rigid_objects = []
        self.T_bottom_to_centered = {}
        self.T_centered_to_bottom = {}
        for item in self.manifest:
            pid = item["id"]
            mesh_path = Path(self.base_dir) / item["mesh_obj"]
            rigid_objects.append(
                RigidObject(label=pid, mesh_path=mesh_path, mesh_units="m")
            )
            mesh = trimesh.load(str(mesh_path), force="mesh")
            bbox_center = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
            T_b2c = np.eye(4, dtype=np.float64)
            T_b2c[:3, 3] = bbox_center
            T_c2b = np.eye(4, dtype=np.float64)
            T_c2b[:3, 3] = -bbox_center
            self.T_bottom_to_centered[pid] = T_b2c
            self.T_centered_to_bottom[pid] = T_c2b

        self.object_dataset = RigidObjectDataset(rigid_objects)
        print(
            f"[MegaPoseServer] Loading model '{model_name}' ({len(rigid_objects)} CAD models) onto GPU...",
            flush=True,
        )
        # IMPORTANT: Do NOT initialize CUDA before load_named_model() forks Panda3D workers!
        self.pose_estimator = load_named_model(
            model_name=model_name,
            object_dataset=self.object_dataset,
            n_workers=4,
            bsz_images=128,
        ).cuda()
        self.pose_estimator.eval()

        self.cold_load_time_s = time.perf_counter() - t0
        self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        print(
            f"[MegaPoseServer] Ready ({model_name}) in {self.cold_load_time_s:.2f}s | "
            f"Peak VRAM: {self.peak_vram_mb:.1f} MB",
            flush=True,
        )

    def _make_observation(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray) -> ObservationTensor:
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth_in = None
        if self.requires_depth and depth is not None:
            depth_in = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0).astype(np.float32)
        return ObservationTensor.from_numpy(rgb_u8, depth_in, K.astype(np.float32)).cuda()

    @staticmethod
    def _mask_to_bbox(mask_bool: np.ndarray) -> list:
        ys, xs = np.where(mask_bool)
        return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    @staticmethod
    def _make_pose_collection(part_id: str, T_cam_bottom: np.ndarray) -> PandasTensorCollection:
        df = pd.DataFrame([{"label": part_id, "batch_im_id": 0, "instance_id": 0}])
        poses = torch.as_tensor(T_cam_bottom, dtype=torch.float32, device="cuda").reshape(1, 4, 4)
        return PandasTensorCollection(infos=df, poses=poses)

    def _run_full_registration(
        self,
        obs: ObservationTensor,
        part_id: str,
        bbox: list,
        iteration: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        det = make_detections_from_object_data([ObjectData(label=part_id, bbox_modal=bbox)]).cuda()
        params = dict(self.model_info["inference_parameters"])
        params["n_refiner_iterations"] = int(iteration)
        output, _ = self.pose_estimator.run_inference_pipeline(obs, detections=det, **params)
        pose_bottom = output.poses[0].detach().cpu().numpy().astype(np.float64)
        pose_centered = pose_bottom @ self.T_bottom_to_centered[part_id]
        return pose_centered, pose_bottom

    def _run_refiner_only(
        self,
        obs: ObservationTensor,
        part_id: str,
        T_cam_centered_init: np.ndarray,
        iteration: int = 2,
    ) -> tuple[np.ndarray, np.ndarray]:
        T_bot_init = np.asarray(T_cam_centered_init, dtype=np.float64) @ self.T_centered_to_bottom[part_id]
        data_TCO_init = self._make_pose_collection(part_id, T_bot_init)
        preds, _ = self.pose_estimator.forward_refiner(
            obs, data_TCO_init, n_iterations=int(iteration)
        )
        pose_bottom = preds[f"iteration={int(iteration)}"].poses[0].detach().cpu().numpy().astype(np.float64)
        pose_centered = pose_bottom @ self.T_bottom_to_centered[part_id]
        return pose_centered, pose_bottom

    def _score_candidate(self, obs: ObservationTensor, part_id: str, T_cam_bottom: np.ndarray) -> float:
        data_TCO = self._make_pose_collection(part_id, T_cam_bottom)
        scored, _ = self.pose_estimator.forward_scoring_model(obs, data_TCO)
        return float(scored.infos["pose_logit"].iloc[0])

    def estimate_batch(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, masks: dict, iteration: int = 5) -> dict:
        results = {}
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            obs = self._make_observation(rgb, depth, K)
            for part_id, mask in masks.items():
                if part_id not in self.manifest_by_id:
                    continue
                mask_bool = np.asarray(mask, dtype=bool)
                if mask_bool.sum() < 20:
                    continue
                bbox = self._mask_to_bbox(mask_bool)
                t0 = time.perf_counter()
                try:
                    pose_centered, pose_bottom = self._run_full_registration(
                        obs, part_id, bbox, iteration=iteration
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                    results[part_id] = {
                        "pose_centered_in_cam": pose_centered,
                        "pose_bottom_in_cam": pose_bottom,
                        "latency_ms": dt_ms,
                        "vram_mb": vram_mb,
                        "method": "megapose_register",
                    }
                except Exception as e:
                    print(f"[MegaPoseServer] Error estimating {part_id}: {e}", flush=True)
        torch.cuda.empty_cache()
        return results

    def track_step(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, cam_pred_poses: dict, iteration: int = 2) -> dict:
        """Continuous tracking via MegaPose forward_refiner() seeded from FK-predicted camera poses."""
        results = {}
        with torch.no_grad():
            obs = self._make_observation(rgb, depth, K)
            for part_id, T_cam_pred in cam_pred_poses.items():
                if part_id not in self.manifest_by_id:
                    continue
                t0 = time.perf_counter()
                try:
                    pose_centered, pose_bottom = self._run_refiner_only(
                        obs, part_id, T_cam_pred, iteration=iteration
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    results[part_id] = {
                        "pose_centered_in_cam": pose_centered,
                        "pose_bottom_in_cam": pose_bottom,
                        "latency_ms": dt_ms,
                        "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                        "method": "megapose_refiner_track",
                    }
                except Exception as e:
                    print(f"[MegaPoseServer] track_step error for {part_id}: {e}", flush=True)
        torch.cuda.empty_cache()
        return results

    @torch.no_grad()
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
        Phase 4 Re-Identification & Incremental New-Part Registration:
        1. Uniquely colored known blobs -> Fast Re-ID via cached orientation + MegaPose refiner.
        2. Brand-new replacement part (e.g. part_t_connector) -> Full MegaPose coarse+refiner(+ICP).
        3. Same-color / ambiguous blobs -> 3D geometric matching via MegaPose coarse scoring model.
        """
        results = {}
        obs = self._make_observation(rgb, depth, K)
        used_blobs = set()
        matched_parts = set()

        hue_matches_per_part = {}
        for b_idx, blob in enumerate(blobs):
            for pid in blob.get("hue_candidates", []):
                hue_matches_per_part.setdefault(pid, []).append(b_idx)

        # 1. Fast Re-ID for uniquely colored known parts using MegaPose refiner
        for pid, b_indices in hue_matches_per_part.items():
            if len(b_indices) == 1 and pid in self.manifest_by_id and pid in known_last_cam_poses:
                b_idx = b_indices[0]
                blob = blobs[b_idx]
                if len(blob.get("hue_candidates", [])) != 1:
                    continue
                t0 = time.perf_counter()
                T_seed = np.array(known_last_cam_poses[pid], dtype=np.float64).copy()
                T_seed[:3, 3] = np.array(blob["centroid_cam"], dtype=np.float64)
                try:
                    pose_centered, pose_bottom = self._run_refiner_only(obs, pid, T_seed, iteration=4)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    dist_to_blob = float(np.linalg.norm(pose_centered[:3, 3] - np.array(blob["centroid_cam"])))
                    if dist_to_blob < 0.06:
                        results[pid] = {
                            "pose_centered_in_cam": pose_centered,
                            "pose_bottom_in_cam": pose_bottom,
                            "latency_ms": dt_ms,
                            "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                            "method": "reid_megapose_refiner",
                            "blob_idx": b_idx,
                        }
                        used_blobs.add(b_idx)
                        matched_parts.add(pid)
                except Exception as e:
                    print(f"[MegaPoseServer] Fast Re-ID refiner failed for {pid}: {e}", flush=True)

        # 2. Brand-new replacement part (e.g. part_t_connector) -> full registration
        rem_blobs = [i for i in range(len(blobs)) if i not in used_blobs]
        for new_pid in new_part_candidates:
            if not rem_blobs or new_pid not in self.manifest_by_id:
                continue
            new_ext = np.sort(np.array(self.manifest_by_id[new_pid]["extents"], dtype=np.float64))
            best_b = min(
                rem_blobs,
                key=lambda bi: float(
                    np.linalg.norm(np.sort(np.array(blobs[bi]["world_extents"], dtype=np.float64))[:2] - new_ext[:2])
                ),
            )
            best_diff = float(
                np.linalg.norm(np.sort(np.array(blobs[best_b]["world_extents"], dtype=np.float64))[:2] - new_ext[:2])
            )
            if best_diff < 0.055:
                bbox = self._mask_to_bbox(np.asarray(blobs[best_b]["mask"], dtype=bool))
                t0 = time.perf_counter()
                try:
                    pose_cen, pose_bot = self._run_full_registration(obs, new_pid, bbox, iteration=5)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    results[new_pid] = {
                        "pose_centered_in_cam": pose_cen,
                        "pose_bottom_in_cam": pose_bot,
                        "latency_ms": dt_ms,
                        "deploy_ms": 0.0,
                        "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                        "method": "new_part_megapose_register",
                        "blob_idx": best_b,
                    }
                    used_blobs.add(best_b)
                except Exception as e:
                    print(f"[MegaPoseServer] New part register failed for {new_pid}: {e}", flush=True)

        # 3. Remaining ambiguous / same-color blobs vs remaining known parts
        rem_blobs = [i for i in range(len(blobs)) if i not in used_blobs]
        rem_known = [pid for pid in known_last_cam_poses.keys() if pid not in matched_parts and pid in self.manifest_by_id]

        if rem_blobs and rem_known:
            score_mat = np.full((len(rem_blobs), len(rem_known)), -1e6, dtype=np.float64)
            cand_poses = {}
            t_start_ambig = time.perf_counter()

            for r_i, b_idx in enumerate(rem_blobs):
                blob = blobs[b_idx]
                b_ext = np.sort(np.array(blob["world_extents"], dtype=np.float64))
                for c_j, pid in enumerate(rem_known):
                    item = self.manifest_by_id[pid]
                    m_ext = np.sort(np.array(item["extents"], dtype=np.float64))
                    size_diff = float(np.linalg.norm(b_ext[:2] - m_ext[:2]))
                    T_seed = np.array(known_last_cam_poses[pid], dtype=np.float64).copy()
                    T_seed[:3, 3] = np.array(blob["centroid_cam"], dtype=np.float64)
                    try:
                        pose_cen, pose_bot = self._run_refiner_only(obs, pid, T_seed, iteration=3)
                        mp_score = self._score_candidate(obs, pid, pose_bot)
                        combined = mp_score - 35.0 * size_diff
                        score_mat[r_i, c_j] = combined
                        cand_poses[(r_i, c_j)] = (pose_cen, pose_bot, mp_score, size_diff)
                    except Exception as e:
                        print(f"[MegaPoseServer] Score candidate error ({pid}, blob {b_idx}): {e}", flush=True)

            ambig_ms = (time.perf_counter() - t_start_ambig) * 1000.0
            score_mat = np.nan_to_num(score_mat, nan=-1e6, posinf=1e6, neginf=-1e6)
            row_ind, col_ind = linear_sum_assignment(-score_mat)
            per_match_ms = ambig_ms / max(len(row_ind), 1)
            for r_i, c_j in zip(row_ind, col_ind):
                if (r_i, c_j) not in cand_poses:
                    continue
                pose_cen, pose_bot, mp_score, _ = cand_poses[(r_i, c_j)]
                b_idx = rem_blobs[r_i]
                pid = rem_known[c_j]
                results[pid] = {
                    "pose_centered_in_cam": pose_cen,
                    "pose_bottom_in_cam": pose_bot,
                    "latency_ms": per_match_ms,
                    "vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                    "method": "reid_geom_score",
                    "mp_score": mp_score,
                    "blob_idx": b_idx,
                }
                used_blobs.add(b_idx)
                matched_parts.add(pid)

        torch.cuda.empty_cache()
        return results


def main():
    torch.multiprocessing.set_start_method("spawn", force=True)
    logging.getLogger().setLevel(logging.WARNING)
    manifest_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models",
        "parts_manifest.json",
    )
    model_name = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL

    engine = MultiPartMegaPoseEngine(manifest_path, model_name=model_name)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[MegaPoseServer] Listening on {HOST}:{PORT}...", flush=True)

    while True:
        conn, _ = srv.accept()
        try:
            req = recv_msg(conn)
            cmd = req.get("cmd", "estimate")
            if cmd == "ping":
                send_msg(conn, {
                    "status": "ok",
                    "backend": "megapose",
                    "model_name": engine.model_name,
                    "cold_load_time_s": engine.cold_load_time_s,
                    "peak_vram_mb": engine.peak_vram_mb,
                })
            elif cmd == "shutdown":
                send_msg(conn, {"status": "bye"})
                conn.close()
                try:
                    engine.pose_estimator.refiner_model.renderer.stop()
                except Exception:
                    pass
                srv.close()
                os._exit(0)
            elif cmd == "estimate":
                res = engine.estimate_batch(
                    rgb=req["rgb"],
                    depth=req["depth"],
                    K=req["K"],
                    masks=req["masks"],
                    iteration=req.get("iteration", 5),
                )
                send_msg(conn, {"status": "ok", "results": res})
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
                    new_part_candidates=req.get("new_part_candidates", ["part_t_connector"]),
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
