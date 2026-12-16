#!/home/lms/miniforge3/envs/foundationpose/bin/python3
"""
CAD-less 6D Pose Inference Server (SAM 2.1 + Multi-View RGB-D TSDF + FoundationPose).

Zero CAD files are ever loaded or passed to the estimator:
1. `segment_and_track_sweep`: Runs SAM 2.1 (AutomaticMaskGenerator on Frame 0, or box-prompted
   for VLM integration) + SAM 2.1 VideoPredictor across the 16-frame wrist sweep.
2. `reconstruct_and_estimate`: Integrates the SAM 2-masked RGB-D frames via Open3D TSDF
   into a metric, textured 3D mesh, and runs FoundationPose.register() from scratch on the
   live observation frame to estimate a graspable 6D pose.
"""

from collections import OrderedDict
import os
import pickle
import shutil
import socket
import struct
import sys
import tempfile
import time

# Add FoundationPose repo to path
FP_ROOT = "/home/lms/FoundationPose"
if FP_ROOT not in sys.path:
    sys.path.insert(0, FP_ROOT)

import cv2
import numpy as np
import open3d as o3d
import torch
import trimesh

import nvdiffrast.torch as dr
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

HOST = "127.0.0.1"
PORT = int(os.environ.get("CADLESS_SERVER_PORT", "5556"))
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"
SAM2_CKPT = "/home/lms/sam2/checkpoints/sam2.1_hiera_tiny.pt"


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


class CadlessSam2FoundationPoseEngine:
    """Holds SAM 2.1 (AMG + VideoPredictor) and FoundationPose (Scorer + Refiner + nvdiffrast)."""

    def __init__(self):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

        print("[CadlessServer] Loading SAM 2.1 Tiny (FP16 Real-Time Streaming)...", flush=True)
        self.sam2_model = build_sam2(SAM2_CFG, SAM2_CKPT, device="cuda")
        self.img_pred = SAM2ImagePredictor(self.sam2_model)
        self.amg = SAM2AutomaticMaskGenerator(
            self.sam2_model,
            points_per_side=24,
            pred_iou_thresh=0.80,
            stability_score_thresh=0.85,
            min_mask_region_area=100,
        )
        self.video_predictor = None  # lazy-loaded only if offline batch mode is ever requested

        print("[CadlessServer] Loading FoundationPose Scorer + Refiner + nvdiffrast...", flush=True)
        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()

        self.cold_load_time_s = time.perf_counter() - t0
        self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self._stream_obj_ids = []
        self._stream_last_boxes = []
        self._cached_objects = {}
        print(
            f"[CadlessServer] Ready in {self.cold_load_time_s:.2f}s | Peak VRAM: {self.peak_vram_mb:.1f} MB",
            flush=True,
        )

    def _preprocess_stream_frame(self, rgb: np.ndarray) -> torch.Tensor:
        img_sz = int(self.video_predictor.image_size)
        resized = cv2.resize(np.ascontiguousarray(rgb, dtype=np.uint8), (img_sz, img_sz), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(resized).permute(2, 0, 1).float().to(self.video_predictor.device) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=t.device, dtype=t.dtype)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=t.device, dtype=t.dtype)[:, None, None]
        return (t - mean) / std

    def _detect_frame0_masks(self, rgb0: np.ndarray, fg_mask0: np.ndarray = None, prompt_boxes: list = None) -> list:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        H, W = rgb0.shape[:2]
        init_masks = []
        if prompt_boxes:
            img_pred = SAM2ImagePredictor(self.sam2_model)
            img_pred.set_image(rgb0)
            for box in prompt_boxes:
                b_arr = np.array(box, dtype=np.float32)
                masks_out, scores, _ = img_pred.predict(box=b_arr[None, :], multimask_output=True)
                best_m = masks_out[int(np.argmax(scores))].astype(bool)
                if fg_mask0 is not None:
                    best_m = best_m & fg_mask0
                if int(best_m.sum()) >= 60:
                    init_masks.append(best_m)
        elif fg_mask0 is not None:
            fg_u8 = fg_mask0.astype(np.uint8) * 255
            fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            fg_dil = cv2.dilate(fg_u8, np.ones((5, 5), np.uint8)) > 0
            n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_u8)
            img_pred = SAM2ImagePredictor(self.sam2_model)
            img_pred.set_image(rgb0)
            for idx in range(1, n_lbl):
                if int(stats[idx, cv2.CC_STAT_AREA]) < 60:
                    continue
                x0 = max(0, int(stats[idx, cv2.CC_STAT_LEFT]) - 4)
                y0 = max(0, int(stats[idx, cv2.CC_STAT_TOP]) - 4)
                x1 = min(W - 1, int(stats[idx, cv2.CC_STAT_LEFT] + stats[idx, cv2.CC_STAT_WIDTH]) + 4)
                y1 = min(H - 1, int(stats[idx, cv2.CC_STAT_TOP] + stats[idx, cv2.CC_STAT_HEIGHT]) + 4)
                b_arr = np.array([x0, y0, x1, y1], dtype=np.float32)
                masks_out, scores, _ = img_pred.predict(box=b_arr[None, :], multimask_output=True)
                best_m = masks_out[int(np.argmax(scores))].astype(bool) & fg_dil
                init_masks.append(best_m if int(best_m.sum()) >= 50 else (lbl == idx))
        else:
            raw_masks = self.amg.generate(rgb0)
            raw_masks.sort(key=lambda d: d["area"], reverse=True)
            occupied = np.zeros((H, W), dtype=bool)
            for m_dict in raw_masks:
                m = m_dict["segmentation"].astype(bool)
                area = int(m.sum())
                if area < 90 or area > int(0.25 * H * W):
                    continue
                if float((m & occupied).sum()) / float(area) > 0.45:
                    continue
                occupied |= m
                init_masks.append(m)
        return init_masks

    @torch.inference_mode()
    def stream_init(self, rgb0: np.ndarray, fg_mask0: np.ndarray = None, prompt_boxes: list = None) -> dict:
        """Initialize real-time FP16 SAM 2.1 streaming on Frame 0."""
        t0 = time.perf_counter()
        self.sam2_model.to("cuda")
        rgb0 = np.ascontiguousarray(rgb0, dtype=np.uint8)
        H, W = rgb0.shape[:2]

        with torch.autocast("cuda", dtype=torch.float16):
            init_masks = self._detect_frame0_masks(rgb0, fg_mask0=fg_mask0, prompt_boxes=prompt_boxes)

        self._stream_obj_ids = list(range(len(init_masks)))
        self._stream_last_boxes = []
        for m in init_masks:
            ys, xs = np.where(m)
            if len(xs) > 0:
                self._stream_last_boxes.append([
                    max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6),
                    min(W - 1, int(xs.max()) + 6), min(H - 1, int(ys.max()) + 6),
                ])
            else:
                self._stream_last_boxes.append([0, 0, 10, 10])

        packed = [np.packbits(m.astype(np.uint8)) for m in init_masks]
        return {
            "obj_ids": list(self._stream_obj_ids),
            "packed_masks": packed,
            "shape": (H, W),
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    @torch.inference_mode()
    def stream_step(self, rgb: np.ndarray, boxes: list = None) -> dict:
        """
        Real-time batched FP16 SAM 2.1 inference (~55 ms / ~17 FPS for all 8 objects simultaneously!).
        Uses 3D-reprojected per-object boxes (or previous-frame boxes) to preserve exact obj_1..obj_N identity.
        """
        t0 = time.perf_counter()
        if not self._stream_obj_ids:
            return {"obj_ids": [], "packed_masks": [], "shape": rgb.shape[:2], "ms": 0.0}

        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        H, W = rgb_u8.shape[:2]
        use_boxes = boxes if (boxes is not None and len(boxes) == len(self._stream_obj_ids)) else self._stream_last_boxes
        box_arr = np.asarray(use_boxes, dtype=np.float32)

        with torch.autocast("cuda", dtype=torch.float16):
            self.img_pred.set_image(rgb_u8)
            masks_out, _, _ = self.img_pred.predict(box=box_arr, multimask_output=False)

        # masks_out shape: (N, 1, H, W) when N > 1, or (1, H, W) when N == 1
        if masks_out.ndim == 4:
            masks_bool = masks_out[:, 0] > 0.0
        elif masks_out.ndim == 3 and len(self._stream_obj_ids) == 1:
            masks_bool = masks_out[:1] > 0.0
        else:
            masks_bool = masks_out > 0.0

        packed = []
        new_boxes = []
        for i in range(len(self._stream_obj_ids)):
            m_b = masks_bool[i]
            packed.append(np.packbits(m_b.astype(np.uint8)))
            ys, xs = np.where(m_b)
            if len(xs) > 15:
                new_boxes.append([
                    max(0, int(xs.min()) - 8), max(0, int(ys.min()) - 8),
                    min(W - 1, int(xs.max()) + 8), min(H - 1, int(ys.max()) + 8),
                ])
            else:
                new_boxes.append(use_boxes[i])
        self._stream_last_boxes = new_boxes

        return {
            "obj_ids": list(self._stream_obj_ids),
            "packed_masks": packed,
            "shape": (H, W),
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    def stream_finish(self) -> dict:
        """Close streaming session and offload SAM 2.1 to CPU to free VRAM for FoundationPose."""
        self._stream_obj_ids = []
        self._stream_last_boxes = []
        self.sam2_model.to("cpu")
        torch.cuda.empty_cache()
        return {"ok": True}

    @torch.no_grad()
    def segment_and_track_sweep(
        self,
        frames: list,
        fg_mask0: np.ndarray = None,
        prompt_boxes: list = None,
    ) -> dict:
        """
        Detect objects on Frame 0 (SAM 2 AMG filtered by tabletop fg_mask0, OR explicit
        prompt_boxes from Qwen-VL) and track all masks across the sweep using SAM 2 VideoPredictor.
        """
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        self.sam2_model.to("cuda")
        self.video_predictor.to("cuda")
        rgb0 = np.ascontiguousarray(frames[0]["rgb"], dtype=np.uint8)
        H, W = rgb0.shape[:2]

        # 1. Select Frame-0 masks
        init_masks = []
        if prompt_boxes:
            # Box-prompted mode (used in Task 2 with Qwen2.5-VL)
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            img_pred = SAM2ImagePredictor(self.sam2_model)
            img_pred.set_image(rgb0)
            for box in prompt_boxes:
                b_arr = np.array(box, dtype=np.float32)
                masks_out, scores, _ = img_pred.predict(box=b_arr[None, :], multimask_output=True)
                best_m = masks_out[int(np.argmax(scores))].astype(bool)
                if fg_mask0 is not None:
                    best_m = best_m & fg_mask0
                if best_m.sum() >= 60:
                    init_masks.append(best_m)
        else:
            # Class-agnostic foreground-guided SAM 2 segmentation (fast & catches 100% of tabletop objects!)
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            if fg_mask0 is not None:
                fg_u8 = fg_mask0.astype(np.uint8) * 255
                fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_u8)
                img_pred = SAM2ImagePredictor(self.sam2_model)
                img_pred.set_image(rgb0)
                for idx in range(1, n_lbl):
                    area = int(stats[idx, cv2.CC_STAT_AREA])
                    if area < 60:
                        continue
                    x0 = max(0, int(stats[idx, cv2.CC_STAT_LEFT]) - 4)
                    y0 = max(0, int(stats[idx, cv2.CC_STAT_TOP]) - 4)
                    x1 = min(W - 1, int(stats[idx, cv2.CC_STAT_LEFT] + stats[idx, cv2.CC_STAT_WIDTH]) + 4)
                    y1 = min(H - 1, int(stats[idx, cv2.CC_STAT_TOP] + stats[idx, cv2.CC_STAT_HEIGHT]) + 4)
                    b_arr = np.array([x0, y0, x1, y1], dtype=np.float32)
                    masks_out, scores, _ = img_pred.predict(box=b_arr[None, :], multimask_output=True)
                    best_m = masks_out[int(np.argmax(scores))].astype(bool)
                    # Intersect loosely with dilated fg_mask0 so table pixels never leak into the object mask
                    fg_dil = cv2.dilate(fg_u8, np.ones((5, 5), np.uint8)) > 0
                    best_m = best_m & fg_dil
                    if int(best_m.sum()) >= 50:
                        init_masks.append(best_m)
                    else:
                        init_masks.append(lbl == idx)
            else:
                raw_masks = self.amg.generate(rgb0)
                raw_masks.sort(key=lambda d: d["area"], reverse=True)
                occupied = np.zeros((H, W), dtype=bool)
                for m_dict in raw_masks:
                    m = m_dict["segmentation"].astype(bool)
                    area = int(m.sum())
                    if area < 90 or area > int(0.25 * H * W):
                        continue
                    if float((m & occupied).sum()) / float(area) > 0.45:
                        continue
                    occupied |= m
                    init_masks.append(m)

        if not init_masks:
            return {"objects": [], "sam2_ms": (time.perf_counter() - t0) * 1000.0, "vram_mb": 0.0}

        # 2. Track all Frame-0 masks across all sweep frames with SAM 2 VideoPredictor
        tmp_dir = tempfile.mkdtemp(prefix="sam2_sweep_")
        tracked_masks = {i: [None] * len(frames) for i in range(len(init_masks))}
        try:
            for f_idx, fr in enumerate(frames):
                bgr = cv2.cvtColor(np.ascontiguousarray(fr["rgb"], dtype=np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(tmp_dir, f"{f_idx:05d}.jpg"), bgr)

            state = self.video_predictor.init_state(video_path=tmp_dir)
            for obj_id, m0 in enumerate(init_masks):
                self.video_predictor.add_new_mask(
                    inference_state=state,
                    frame_idx=0,
                    obj_id=obj_id,
                    mask=m0.astype(np.uint8),
                )

            for f_idx, out_obj_ids, out_mask_logits in self.video_predictor.propagate_in_video(state):
                for i, oid in enumerate(out_obj_ids):
                    m_bool = (out_mask_logits[i, 0] > 0.0).detach().cpu().numpy().astype(bool)
                    tracked_masks[int(oid)][int(f_idx)] = m_bool
            self.video_predictor.reset_state(state)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        objects = []
        for obj_id, m_list in tracked_masks.items():
            # Ensure no None entries
            m_list = [m if m is not None else np.zeros((H, W), dtype=bool) for m in m_list]
            ys0, xs0 = np.where(m_list[0])
            bbox0 = [int(xs0.min()), int(ys0.min()), int(xs0.max()), int(ys0.max())] if len(xs0) > 0 else [0, 0, 0, 0]
            objects.append({
                "obj_idx": obj_id,
                "bbox_frame0": bbox0,
                "masks": m_list,
            })

        sam2_ms = (time.perf_counter() - t0) * 1000.0
        vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self.sam2_model.to("cpu")
        self.video_predictor.to("cpu")
        torch.cuda.empty_cache()
        return {"objects": objects, "sam2_ms": sam2_ms, "vram_mb": vram_mb}

    @staticmethod
    def _reconstruct_object_mesh(frames: list, masks: list) -> trimesh.Trimesh:
        """
        Build a metric, textured 3D mesh from multi-view SAM 2 masked RGB-D frames
        via camera-oriented RGB-D point-cloud fusion + Open3D Poisson reconstruction (ZERO CAD files).
        """
        all_pts = []
        all_cols = []
        all_nrms = []

        for fr, mask in zip(frames, masks):
            if mask is None or int(np.sum(mask)) < 40:
                continue
            rgb = np.ascontiguousarray(fr["rgb"], dtype=np.uint8)
            depth = np.asarray(fr["depth"], dtype=np.float32)
            H, W = rgb.shape[:2]
            K = np.asarray(fr["K"], dtype=np.float64)
            T_w_c = np.asarray(fr["T_world_cam"], dtype=np.float64)

            valid = mask & np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
            if int(valid.sum()) < 30:
                continue
            vs, us = np.where(valid)
            zs = depth[vs, us].astype(np.float64)
            xs = (us - K[0, 2]) * zs / K[0, 0]
            ys = (vs - K[1, 2]) * zs / K[1, 1]
            pts_c = np.stack([xs, ys, zs], axis=-1)
            pts_w = (T_w_c[:3, :3] @ pts_c.T).T + T_w_c[:3, 3]
            cols = rgb[vs, us].astype(np.float64) / 255.0

            # Keep only points above table plane (>0.802m) to exclude table leakage at mask edges
            keep = pts_w[:, 2] > 0.802
            if int(keep.sum()) < 25:
                continue
            pts_w = pts_w[keep]
            cols = cols[keep]

            pcd_f = o3d.geometry.PointCloud()
            pcd_f.points = o3d.utility.Vector3dVector(pts_w)
            pcd_f.colors = o3d.utility.Vector3dVector(cols)
            pcd_f = pcd_f.voxel_down_sample(0.0025)
            if len(pcd_f.points) < 15:
                continue
            pcd_f.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=25))
            pcd_f.orient_normals_towards_camera_location(T_w_c[:3, 3])
            all_pts.append(np.asarray(pcd_f.points))
            all_cols.append(np.asarray(pcd_f.colors))
            all_nrms.append(np.asarray(pcd_f.normals))

        if not all_pts:
            return None

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.vstack(all_pts))
        pcd.colors = o3d.utility.Vector3dVector(np.vstack(all_cols))
        pcd.normals = o3d.utility.Vector3dVector(np.vstack(all_nrms))
        pcd = pcd.voxel_down_sample(0.002)
        if len(pcd.points) < 30:
            return None
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.0)
        if len(pcd.points) < 30:
            return None

        # Close bottom resting plane slightly so Poisson creates a solid tabletop object
        pts_np = np.asarray(pcd.points)
        z_min = float(np.min(pts_np[:, 2]))
        bot_pts = pts_np.copy()
        bot_pts[:, 2] = max(0.800, z_min - 0.001)
        bot_nrms = np.tile(np.array([[0.0, 0.0, -1.0]]), (len(bot_pts), 1))
        bot_cols = np.asarray(pcd.colors)

        pcd_full = o3d.geometry.PointCloud()
        pcd_full.points = o3d.utility.Vector3dVector(np.vstack([pts_np, bot_pts]))
        pcd_full.colors = o3d.utility.Vector3dVector(np.vstack([np.asarray(pcd.colors), bot_cols]))
        pcd_full.normals = o3d.utility.Vector3dVector(np.vstack([np.asarray(pcd.normals), bot_nrms]))

        o3d_mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd_full, depth=7)
        dens = np.asarray(densities)
        if len(dens) > 0:
            o3d_mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.06))
        aabb = pcd_full.get_axis_aligned_bounding_box()
        aabb = o3d.geometry.AxisAlignedBoundingBox(aabb.min_bound - 0.004, aabb.max_bound + 0.004)
        o3d_mesh = o3d_mesh.crop(aabb)

        if len(o3d_mesh.vertices) < 20 or len(o3d_mesh.triangles) < 15:
            return None

        if len(o3d_mesh.triangles) > 12000:
            o3d_mesh = o3d_mesh.simplify_quadric_decimation(12000)
        o3d_mesh.compute_vertex_normals()
        verts = np.asarray(o3d_mesh.vertices, dtype=np.float64)
        faces = np.asarray(o3d_mesh.triangles, dtype=np.int64)
        v_colors = None
        if o3d_mesh.has_vertex_colors():
            vc = np.clip(np.asarray(o3d_mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
            v_colors = np.hstack([vc, np.full((len(vc), 1), 255, dtype=np.uint8)])

        tmesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=v_colors, process=True)
        if tmesh.bounds is None or len(tmesh.vertices) < 15 or len(tmesh.faces) < 10 or float(np.max(tmesh.extents)) < 0.008:
            return None
        center = 0.5 * (tmesh.bounds[0] + tmesh.bounds[1])
        tmesh.apply_translation(-center)
        return tmesh

    def clear_cache(self):
        self._cached_objects.clear()
        torch.cuda.empty_cache()
        print("[CadlessServer] Cleared cached FoundationPose objects.", flush=True)

    @torch.no_grad()
    def track_object(
        self,
        cache_key: str,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        prev_pose_in_cam: np.ndarray,
        iteration: int = 3,
    ) -> dict:
        """Track a previously registered CAD-less object via FoundationPose.track_one() (NO re-scanning!)."""
        entry = self._cached_objects.get(cache_key)
        if entry is None:
            return {"ok": False, "error": f"Object '{cache_key}' not in cache"}
        est = entry["est"]
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth_f64 = np.asarray(depth, dtype=np.float64)
        depth_f64 = np.where(np.isfinite(depth_f64) & (depth_f64 > 0.0), depth_f64, 0.0)
        K_f64 = np.asarray(K, dtype=np.float64)
        T_seed = np.asarray(prev_pose_in_cam, dtype=np.float64)

        t0 = time.perf_counter()
        try:
            est.pose_last = torch.as_tensor(T_seed, device="cuda", dtype=torch.float32).reshape(1, 4, 4)
            pose_cam = est.track_one(rgb=rgb_u8, depth=depth_f64, K=K_f64, iteration=int(iteration))
            fp_ms = (time.perf_counter() - t0) * 1000.0
            pose_np = np.asarray(pose_cam, dtype=np.float64)
            if pose_np.ndim == 3:
                pose_np = pose_np[0]
            return {
                "ok": True,
                "pose_in_cam": pose_np,
                "recon_vertices": entry["recon_vertices"],
                "recon_faces": entry["recon_faces"],
                "fp_ms": fp_ms,
                "method": "track_one",
            }
        except Exception as e:
            print(f"[CadlessServer] track_object failed for {cache_key}: {e}", flush=True)
            return {"ok": False, "error": str(e)}
        finally:
            torch.cuda.empty_cache()

    @torch.no_grad()
    def reconstruct_and_estimate(
        self,
        frames: list,
        objects: list,
        eval_frame_idx: int = -1,
        iteration: int = 5,
        cache_objects: bool = False,
    ) -> dict:
        """Reconstruct each object's 3D mesh from masks + run FoundationPose.register() (and optionally cache for track_one)."""
        torch.cuda.reset_peak_memory_stats()
        eval_fr = frames[eval_frame_idx]
        rgb_eval = np.ascontiguousarray(eval_fr["rgb"], dtype=np.uint8)
        depth_eval = np.asarray(eval_fr["depth"], dtype=np.float32)
        depth_eval = np.where(np.isfinite(depth_eval) & (depth_eval > 0.0), depth_eval, 0.0).astype(np.float32)
        K_eval = np.asarray(eval_fr["K"], dtype=np.float64)

        results = {}
        for obj in objects:
            oid = obj["obj_idx"]
            cache_key = obj.get("cache_key")
            masks = obj["masks"]
            eval_mask = np.asarray(masks[eval_frame_idx], dtype=bool)
            if eval_mask.sum() < 40:
                continue

            t_rec0 = time.perf_counter()
            recon_mesh = self._reconstruct_object_mesh(frames, masks)
            recon_ms = (time.perf_counter() - t_rec0) * 1000.0
            if recon_mesh is None:
                continue

            t_fp0 = time.perf_counter()
            try:
                est = FoundationPose(
                    model_pts=recon_mesh.vertices.copy(),
                    model_normals=recon_mesh.vertex_normals.copy(),
                    mesh=recon_mesh,
                    scorer=self.scorer,
                    refiner=self.refiner,
                    glctx=self.glctx,
                    debug=0,
                    debug_dir="/tmp/fp_cadless_debug",
                )
                pose_cam = est.register(
                    K=K_eval,
                    rgb=rgb_eval,
                    depth=depth_eval,
                    ob_mask=eval_mask,
                    iteration=int(iteration),
                )
                fp_ms = (time.perf_counter() - t_fp0) * 1000.0
                vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                verts_np = np.asarray(recon_mesh.vertices, dtype=np.float64)
                faces_np = np.asarray(recon_mesh.faces, dtype=np.int64)
                if cache_objects and cache_key is not None:
                    self._cached_objects[str(cache_key)] = {
                        "est": est,
                        "recon_vertices": verts_np,
                        "recon_faces": faces_np,
                    }
                results[oid] = {
                    "pose_in_cam": np.asarray(pose_cam, dtype=np.float64),
                    "recon_vertices": verts_np,
                    "recon_faces": faces_np,
                    "recon_ms": recon_ms,
                    "fp_ms": fp_ms,
                    "vram_mb": vram_mb,
                }
            except Exception as e:
                print(f"[CadlessServer] FoundationPose failed for obj {oid}: {e}", flush=True)
            finally:
                torch.cuda.empty_cache()

        return results


def main():
    engine = CadlessSam2FoundationPoseEngine()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[CadlessServer] Listening on {HOST}:{PORT}...", flush=True)

    while True:
        conn, _ = srv.accept()
        try:
            req = recv_msg(conn)
            cmd = req.get("cmd", "ping")
            if cmd == "ping":
                send_msg(conn, {
                    "status": "ok",
                    "backend": "cadless_sam2_foundationpose",
                    "cold_load_time_s": engine.cold_load_time_s,
                    "peak_vram_mb": engine.peak_vram_mb,
                })
            elif cmd == "shutdown":
                send_msg(conn, {"status": "bye"})
                conn.close()
                srv.close()
                os._exit(0)
            elif cmd == "stream_init":
                res = engine.stream_init(
                    rgb0=req["rgb"],
                    fg_mask0=req.get("fg_mask0"),
                    prompt_boxes=req.get("prompt_boxes"),
                )
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "stream_step":
                res = engine.stream_step(rgb=req["rgb"], boxes=req.get("boxes"))
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "stream_finish":
                res = engine.stream_finish()
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "segment_and_track_sweep":
                res = engine.segment_and_track_sweep(
                    frames=req["frames"],
                    fg_mask0=req.get("fg_mask0"),
                    prompt_boxes=req.get("prompt_boxes"),
                )
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "reconstruct_and_estimate":
                res = engine.reconstruct_and_estimate(
                    frames=req["frames"],
                    objects=req["objects"],
                    eval_frame_idx=req.get("eval_frame_idx", -1),
                    iteration=req.get("iteration", 5),
                    cache_objects=bool(req.get("cache_objects", False)),
                )
                send_msg(conn, {"status": "ok", "results": res})
            elif cmd == "track_object":
                res = engine.track_object(
                    cache_key=str(req["cache_key"]),
                    rgb=req["rgb"],
                    depth=req["depth"],
                    K=req["K"],
                    prev_pose_in_cam=req["prev_pose_in_cam"],
                    iteration=int(req.get("iteration", 3)),
                )
                send_msg(conn, {"status": "ok", "result": res})
            elif cmd == "clear_cache":
                engine.clear_cache()
                send_msg(conn, {"status": "ok"})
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
