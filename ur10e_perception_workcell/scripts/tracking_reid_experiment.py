#!/usr/bin/env python3
"""
UR10e FoundationPose Tracking, Persistent Re-Identification & Benchmark Node.

4-Phase Randomized Experiment:
  Phase 1: Initial stochastic registration (`register()`) on 8 tabletop parts (2x4 grid) at OBSERVE_8.
  Phase 2: Continuous real-time tracking (`track_one()`) while arm sweeps across the table.
  Phase 3: Arm moves to HOME (out-of-FOV); 6 randomized perturbations applied in Gazebo:
             - 1 part replaced with unseen `part_pcb`
             - 2 non-adjacent parts swapped
             - 1 part rotated +20 deg
             - 1 edge part shifted 1 cm outward
             - 1 part recolored to match another part's color
             - 1 part partially occluded by `occluder_box`
  Phase 4: Arm returns to OBSERVE_8; Re-IDs all 7 surviving parts (including color-ambiguous
           geometric disambiguation) and dynamically deploys/registers ONLY `part_pcb`.

Logs per-frame and summary metrics (trans_err_mm, rot_err_deg, ADD, ADD-S, latency_ms,
VRAM_MB, visibility_pct, Re-ID accuracy) to `benchmark_logs/`.
"""

import collections
import csv
import datetime
import json
import math
import os
import pickle
import random
import socket
import struct
import subprocess
import sys
import threading
import time
import tkinter as tk
from PIL import Image as PILImage, ImageTk

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, TransformStamped
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField
from std_msgs.msg import ColorRGBA
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros


JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

POSES = {
    "HOME": [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0],
    # Elevated angled pose: cam at (0.3759, -0.3361, 1.50) looking at table -> all 8 parts in FOV
    "OBSERVE_8": [-1.3151, -1.9066, 1.4085, -0.7803, -0.9330, -0.9358],
}

# Full symmetric arc from Y=-0.336m across table midline (Y=0) to Y=+0.336m and back,
# continuously tilting the wrist so all 8 parts stay inside the 640x480 FOV
SWEEP_ARC = [
    [-1.0511, -2.0771, 1.5674, -1.1829, -0.9601,  0.2104],  # Y = -0.168
    [-0.5893, -2.1747, 1.6861, -1.5918, -1.2551,  1.0642],  # Y =  0.000 (midline)
    [ 0.0536, -2.0870, 1.6721, -1.7383, -1.7996,  1.9029],  # Y = +0.168
    [ 0.5424, -1.8812, 1.5181, -1.5217, -2.1993,  2.6370],  # Y = +0.336 (symmetric mirror)
    [ 0.0536, -2.0870, 1.6721, -1.7383, -1.7996,  1.9029],  # Y = +0.168
    [-0.5893, -2.1747, 1.6861, -1.5918, -1.2551,  1.0642],  # Y =  0.000
    [-1.0511, -2.0771, 1.5674, -1.1829, -0.9601,  0.2104],  # Y = -0.168
    [-1.3151, -1.9066, 1.4085, -0.7803, -0.9330, -0.9358],  # Back to OBSERVE_8 (Y = -0.336)
]

POSE_BACKEND = os.environ.get("POSE_BACKEND", "foundationpose").strip().lower()
MEGAPOSE_MODEL = os.environ.get("MEGAPOSE_MODEL", "megapose-1.0-RGB-multi-hypothesis-icp")
IS_MEGAPOSE = (POSE_BACKEND == "megapose")
BACKEND_DISPLAY = f"MegaPose ({MEGAPOSE_MODEL})" if IS_MEGAPOSE else "NVIDIA FoundationPose"
BACKEND_PREFIX = "megapose" if IS_MEGAPOSE else "foundationpose"
LEGACY_REID_MODE = os.environ.get("LEGACY_REID_MODE", "0") == "1"
BENCHMARK_LOG_DIR = os.environ.get("BENCHMARK_LOG_DIR", "/home/lms/ur10e_perception_workcell/benchmark_logs")

FP_PYTHON = (
    "/home/lms/miniforge3/envs/megapose/bin/python3"
    if IS_MEGAPOSE
    else "/home/lms/miniforge3/envs/foundationpose/bin/python3"
)
FP_HOST = "127.0.0.1"
FP_PORT = int(os.environ.get("POSE_SERVER_PORT", "5555"))
GZ_BIN = "/opt/ros/lyrical/opt/gz_tools_vendor/bin/gz"


class CalibratedKinematics:
    def __init__(self):
        self.pedestal_z = 0.75

    def _tf_mat(self, xyz, rpy, axis_rot=0.0):
        T = np.eye(4)
        rot = R.from_euler("xyz", rpy).as_matrix()
        if axis_rot != 0.0:
            rot = rot @ R.from_euler("z", axis_rot).as_matrix()
        T[:3, :3] = rot
        T[:3, 3] = xyz
        return T

    def fk_tool0(self, q):
        T = np.eye(4)
        T[2, 3] = self.pedestal_z
        T = T @ self._tf_mat([0, 0, 0], [0, 0, math.pi])
        T = T @ self._tf_mat([0, 0, 0.1807], [0, 0, 0], axis_rot=q[0])
        T = T @ self._tf_mat([0, 0, 0], [math.pi / 2.0, 0, 0], axis_rot=q[1])
        T = T @ self._tf_mat([-0.6127, 0, 0], [0, 0, 0], axis_rot=q[2])
        T = T @ self._tf_mat([-0.57155, 0, 0.17415], [0, 0, 0], axis_rot=q[3])
        T = T @ self._tf_mat([0, -0.11985, 0], [math.pi / 2.0, 0, 0], axis_rot=q[4])
        T = T @ self._tf_mat([0, 0.11655, 0], [math.pi / 2.0, math.pi, math.pi], axis_rot=q[5])
        T = T @ self._tf_mat([0, 0, 0], [0, -math.pi / 2.0, -math.pi / 2.0])
        T = T @ self._tf_mat([0, 0, 0], [math.pi / 2.0, 0, math.pi / 2.0])
        return T

    def fk_cam_opt(self, q):
        T = self.fk_tool0(q)
        T = T @ self._tf_mat([0.095, 0, 0.135], [0, -math.pi / 2.0, 0])
        T = T @ self._tf_mat([0, 0, 0], [-math.pi / 2.0, 0, -math.pi / 2.0])
        return T


def load_stl_sample_points(stl_path: str, n_samples: int = 800) -> tuple[np.ndarray, np.ndarray]:
    with open(stl_path, "rb") as f:
        f.read(80)
        n_tris = struct.unpack("<I", f.read(4))[0]
        raw = f.read(n_tris * 50)
    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.frombuffer(raw, dtype=dt)
    tris = data["v"].astype(np.float64)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    norms_len = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms_len
    tri_norms = cross / np.maximum(norms_len[:, None], 1e-12)
    probs = areas / np.maximum(areas.sum(), 1e-12)
    rng = np.random.default_rng(7)
    idx = rng.choice(len(tris), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    pts = (1.0 - r1) * v0[idx] + r1 * (1.0 - r2) * v1[idx] + r1 * r2 * v2[idx]
    return pts, tri_norms[idx]


def compute_pose_metrics(T_est_bot: np.ndarray, T_gt_bot: np.ndarray, local_pts: np.ndarray) -> dict:
    """Compute translation error (mm), geodesic rotation error (deg), ADD (mm), and ADD-S (mm)."""
    est_pts = (T_est_bot[:3, :3] @ local_pts.T).T + T_est_bot[:3, 3]
    gt_pts = (T_gt_bot[:3, :3] @ local_pts.T).T + T_gt_bot[:3, 3]

    # Compare bounding-box centers for translation error (robust to origin conventions)
    t_est = np.mean(est_pts, axis=0)
    t_gt = np.mean(gt_pts, axis=0)
    diff = (t_est - t_gt) * 1000.0
    trans_err_mm = float(np.linalg.norm(diff))

    R_rel = T_est_bot[:3, :3].T @ T_gt_bot[:3, :3]
    cos_val = float(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    rot_err_deg = float(math.degrees(math.acos(cos_val)))

    add_mm = float(np.mean(np.linalg.norm(est_pts - gt_pts, axis=1))) * 1000.0
    tree = cKDTree(gt_pts)
    dists, _ = tree.query(est_pts)
    adds_mm = float(np.mean(dists)) * 1000.0

    return {
        "dx_mm": float(diff[0]),
        "dy_mm": float(diff[1]),
        "dz_mm": float(diff[2]),
        "trans_err_mm": trans_err_mm,
        "rot_err_deg": rot_err_deg,
        "add_mm": add_mm,
        "adds_mm": adds_mm,
    }


def fp_rpc(payload: dict, timeout: float = 120.0) -> dict:
    s = socket.create_connection((FP_HOST, FP_PORT), timeout=timeout)
    try:
        data = pickle.dumps(payload, protocol=4)
        s.sendall(struct.pack(">I", len(data)) + data)
        raw_len = bytearray()
        while len(raw_len) < 4:
            chunk = s.recv(4 - len(raw_len))
            if not chunk:
                raise ConnectionError("FoundationPose server closed connection")
            raw_len.extend(chunk)
        (msg_len,) = struct.unpack(">I", bytes(raw_len))
        buf = bytearray()
        while len(buf) < msg_len:
            chunk = s.recv(min(65536, msg_len - len(buf)))
            if not chunk:
                raise ConnectionError("Incomplete response")
            buf.extend(chunk)
        return pickle.loads(bytes(buf))
    finally:
        s.close()


class FoundationPoseDashboard:
    """Thread-safe Live Tkinter Monitor showing FOV, Tracking Status, Re-ID, and Experiment Explanation."""

    STATUS_STYLES = {
        "INIT": ("#475569", "#e2e8f0"),
        "STANDBY": ("#475569", "#e2e8f0"),
        "TRACKED": ("#0f766e", "#ccfbf1"),
        "NOISY INIT": ("#78350f", "#fef3c7"),
        "NOISY TRACKED": ("#b45309", "#fef3c7"),
        "NOISY INIT FAIL": ("#c2410c", "#ffedd5"),
        "PAUSED (BLIND)": ("#92400e", "#fef3c7"),
        "RE-IDENTIFIED": ("#1d4ed8", "#dbeafe"),
        "DIVERGED": ("#be123c", "#ffe4e6"),
        "NOISY RE-ID": ("#6d28d9", "#ede9fe"),
        "NOISY DIVERGED": ("#9f1239", "#ffe4e6"),
        "NOISY RE-ID FAIL": ("#7f1d1d", "#fee2e2"),
        "NEW_REGISTERED": ("#6d28d9", "#ede9fe"),
        "INIT FAILED": ("#ea580c", "#ffedd5"),
        "RE-ID FAILED": ("#b91c1c", "#fee2e2"),
        "REPLACED": ("#991b1b", "#fee2e2"),
    }

    def __init__(self, manifest: list, pkg_share: str):
        self.manifest = manifest
        self.pkg_share = pkg_share
        self._lock = threading.Lock()
        self._phase_title = "Initializing System..."
        self._phase_desc = f"Starting Gazebo simulation, MoveIt controllers, and loading {BACKEND_DISPLAY} onto GPU."
        self._footer_text = f"Waiting for {BACKEND_DISPLAY} server..."
        self._gpu_text = "GPU Util: --%  |  VRAM: -- MB  |  Peak GPU: --%"
        self._rows = {}
        for item in manifest:
            pid = item["id"]
            self._rows[pid] = {
                "fov": "OUT" if not item.get("active_initial", True) else "OUT",
                "status": "STANDBY" if not item.get("active_initial", True) else "INIT",
                "event": "New Replacement Part" if not item.get("active_initial", True) else "—",
                "metrics": "—",
            }
        self._stop = False
        self._thread = threading.Thread(target=self._run_tk, daemon=True)
        self._thread.start()

    def set_phase(self, title: str, desc: str):
        with self._lock:
            self._phase_title = title
            self._phase_desc = desc

    def set_footer(self, text: str):
        with self._lock:
            self._footer_text = text

    def set_gpu_stats(self, text: str):
        with self._lock:
            self._gpu_text = text

    def update_part(self, pid: str, fov: str | None = None, status: str | None = None, event: str | None = None, metrics: str | None = None):
        with self._lock:
            r = self._rows.setdefault(pid, {"fov": "OUT", "status": "INIT", "event": "—", "metrics": "—"})
            if fov is not None:
                r["fov"] = fov
            if status is not None:
                r["status"] = status
            if event is not None:
                r["event"] = event
            if metrics is not None:
                r["metrics"] = metrics

    def close(self):
        self._stop = True

    def _run_tk(self):
        try:
            root = tk.Tk()
        except Exception:
            return
        root.title(f"{BACKEND_DISPLAY} — Live 6D Tracking & Re-ID Monitor")
        root.configure(bg="#0f172a")
        root.geometry("960x760")

        # Top Title & Explanation Banner
        top = tk.Frame(root, bg="#1e293b", padx=16, pady=12)
        top.pack(fill=tk.X, padx=12, pady=(12, 8))

        tk.Label(
            top,
            text=f"{BACKEND_DISPLAY}: 6D Tracking & Persistent Re-Identification",
            font=("DejaVu Sans", 14, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
            anchor="w",
        ).pack(fill=tk.X)

        phase_lbl = tk.Label(
            top, text="", font=("DejaVu Sans", 11, "bold"), fg="#38bdf8", bg="#1e293b", anchor="w", pady=4
        )
        phase_lbl.pack(fill=tk.X)

        desc_lbl = tk.Label(
            top, text="", font=("DejaVu Sans", 9), fg="#cbd5e1", bg="#1e293b", anchor="w", wraplength=870, justify=tk.LEFT
        )
        desc_lbl.pack(fill=tk.X)

        # Table Frame
        tbl = tk.Frame(root, bg="#1e293b", padx=10, pady=8)
        tbl.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)

        headers = ["Part", "Name", "Camera FOV", "Tracking / Re-ID Status", "Applied Perturbation", "Accuracy & Visibility"]
        widths = [6, 18, 12, 18, 22, 24]
        for c_idx, (h, w) in enumerate(zip(headers, widths)):
            tk.Label(
                tbl, text=h, font=("DejaVu Sans", 9, "bold"), fg="#94a3b8", bg="#1e293b", width=w, anchor="w"
            ).grid(row=0, column=c_idx, padx=4, pady=(2, 6), sticky="w")

        self._tk_imgs = []
        widgets = {}
        for r_idx, item in enumerate(self.manifest, start=1):
            pid = item["id"]
            thumb_path = os.path.join(self.pkg_share, item["thumbnail"])
            pil_img = PILImage.open(thumb_path).resize((38, 38), PILImage.Resampling.LANCZOS)
            tk_img = ImageTk.PhotoImage(pil_img)
            self._tk_imgs.append(tk_img)

            tk.Label(tbl, image=tk_img, bg="#1e293b").grid(row=r_idx, column=0, padx=4, pady=3, sticky="w")
            tk.Label(
                tbl, text=item["display_name"], font=("DejaVu Sans", 10, "bold"), fg="#f1f5f9", bg="#1e293b", anchor="w"
            ).grid(row=r_idx, column=1, padx=4, pady=3, sticky="w")

            fov_lbl = tk.Label(tbl, text="OUT", font=("DejaVu Sans", 9, "bold"), width=10, pady=2)
            fov_lbl.grid(row=r_idx, column=2, padx=4, pady=3, sticky="w")

            st_lbl = tk.Label(tbl, text="INIT", font=("DejaVu Sans", 9, "bold"), width=16, pady=2)
            st_lbl.grid(row=r_idx, column=3, padx=4, pady=3, sticky="w")

            ev_lbl = tk.Label(tbl, text="—", font=("DejaVu Sans", 9), fg="#e2e8f0", bg="#1e293b", anchor="w")
            ev_lbl.grid(row=r_idx, column=4, padx=4, pady=3, sticky="w")

            met_lbl = tk.Label(tbl, text="—", font=("DejaVu Sans Mono", 8), fg="#94a3b8", bg="#1e293b", anchor="w")
            met_lbl.grid(row=r_idx, column=5, padx=4, pady=3, sticky="w")

            widgets[pid] = (fov_lbl, st_lbl, ev_lbl, met_lbl)

        footer_lbl = tk.Label(
            root, text="", font=("DejaVu Sans Mono", 9), fg="#5eead4", bg="#0f172a", pady=4
        )
        footer_lbl.pack(fill=tk.X, padx=12)

        gpu_lbl = tk.Label(
            root, text="", font=("DejaVu Sans Mono", 9, "bold"), fg="#fbbf24", bg="#0f172a", pady=6
        )
        gpu_lbl.pack(fill=tk.X, padx=12)

        def refresh():
            if self._stop:
                root.destroy()
                return
            with self._lock:
                phase_lbl.config(text=self._phase_title)
                desc_lbl.config(text=self._phase_desc)
                footer_lbl.config(text=self._footer_text)
                gpu_lbl.config(text=self._gpu_text)
                for pid, (fov_lbl, st_lbl, ev_lbl, met_lbl) in widgets.items():
                    r = self._rows.get(pid, {})
                    fov_val = r.get("fov", "OUT")
                    if fov_val == "IN":
                        fov_lbl.config(text="IN FOV", bg="#15803d", fg="#dcfce7")
                    else:
                        fov_lbl.config(text="OUT OF FOV", bg="#334155", fg="#cbd5e1")
                    st_val = r.get("status", "INIT")
                    bg, fg = self.STATUS_STYLES.get(st_val, ("#334155", "#e2e8f0"))
                    st_lbl.config(text=st_val, bg=bg, fg=fg)
                    ev_lbl.config(text=r.get("event", "—"))
                    met_lbl.config(text=r.get("metrics", "—"))
            root.after(150, refresh)

        root.after(150, refresh)
        root.mainloop()


class TrackingReidExperimentNode(Node):
    def __init__(self):
        super().__init__("ur10e_tracking_reid_experiment")
        self.pkg_share = get_package_share_directory("ur10e_perception_workcell")
        manifest_path = os.path.join(self.pkg_share, "models", "parts_manifest.json")
        with open(manifest_path, "r") as f:
            self.manifest = json.load(f)
        self.parts_by_id = {p["id"]: p for p in self.manifest}

        self.kin = CalibratedKinematics()
        self.bridge = CvBridge()

        self._current_joints = None
        self._joint_history = collections.deque(maxlen=300)
        self._latest_rgb = None
        self._latest_rgb_stamp = 0.0
        self._latest_depth = None
        self._latest_depth_stamp = 0.0
        self._camera_info = None
        self._fp_proc = None
        self._fp_log = None
        self.dashboard = FoundationPoseDashboard(self.manifest, self.pkg_share)

        # Pre-load sampled STL points & normals for ADD / ADD-S & camera-facing visibility computation
        self._stl_points = {}
        self._stl_normals = {}
        for item in self.manifest:
            stl_path = os.path.join(self.pkg_share, item["mesh_stl"])
            pts_s, nrm_s = load_stl_sample_points(stl_path, n_samples=700)
            self._stl_points[item["id"]] = pts_s
            self._stl_normals[item["id"]] = nrm_s

        self._current_process_label = "Idle / Initializing"
        self._peak_gpu_pct = 0.0
        self._peak_gpu_vram_mb = 0.0
        self._peak_gpu_process = "Idle"
        self._gpu_stop = False
        self._gpu_thread = threading.Thread(target=self._gpu_monitor_loop, daemon=True)
        self._gpu_thread.start()

        # Ground-truth world poses (bottom-aligned mesh origin) & live estimated poses
        self.gt_poses = {}
        self.part_slot = {}
        self.part_status = {}
        self.est_centered = {}
        self.est_bottom = {}
        self.part_rgba_override = {}
        for item in self.manifest:
            if item.get("active_initial", True):
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = [float(item["x"]), float(item["y"]), float(item["z"])]
                self.gt_poses[item["id"]] = T
                self.part_slot[item["id"]] = (int(item["row"]), int(item["col"]))
                self.part_status[item["id"]] = "INIT"
                self.est_bottom[item["id"]] = T.copy()

        self.frame_logs = []
        self.cold_load_time_s = 0.0
        self.cold_vram_mb = 0.0
        self.perturbation_log = {}
        self.occluder_obb = None
        self.phase1_failed_ids = []
        self.phase1_noisy_failed_ids = []
        self.phase4_reid_failed_ids = []
        self.phase4_noisy_reid_failed_ids = []
        self.phase4_wrong_id_ids = []
        self.phase4_noisy_wrong_id_ids = []

        # Subscribers & Publishers
        self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.create_subscription(Image, "/wrist_camera/image", self._rgb_cb, qos_profile_sensor_data)
        self.create_subscription(Image, "/wrist_camera/depth_image", self._depth_cb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/wrist_camera/camera_info", self._cam_info_cb, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/wrist_camera/points", self._points_cb, qos_profile_sensor_data)

        self._noisy_tracking_mode = False
        self._noise_rng = np.random.default_rng(123)
        self._active_pc_pub = self.create_publisher(PointCloud2, "/wrist_camera/active_points", 10)
        self._parts_visual_pub = self.create_publisher(MarkerArray, "/workcell/parts_visual", 10)
        self._marker_pub = self.create_publisher(MarkerArray, "/foundationpose/markers", 10)
        self._tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self._traj_client = ActionClient(self, FollowJointTrajectory, "/joint_trajectory_controller/follow_joint_trajectory")

        self._viz_timer = self.create_timer(0.1, self._publish_viz_and_tf)

    def _joint_cb(self, msg: JointState):
        name_map = dict(zip(msg.name, msg.position))
        if all(j in name_map for j in JOINT_NAMES):
            q = [name_map[j] for j in JOINT_NAMES]
            self._current_joints = q
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self._joint_history.append((t, q))

    def _rgb_cb(self, msg: Image):
        self._latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        self._latest_rgb_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _depth_cb(self, msg: Image):
        self._latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        self._latest_depth_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _points_cb(self, msg: PointCloud2):
        if not self._noisy_tracking_mode:
            self._active_pc_pub.publish(msg)

    @staticmethod
    def _add_depth_noise(depth: np.ndarray, rng) -> np.ndarray:
        noisy = depth.copy()
        valid = np.isfinite(noisy) & (noisy > 0.1)
        noisy[valid] += rng.normal(0.0, 0.004, size=int(np.sum(valid))).astype(np.float32)
        drop = valid & (rng.random(noisy.shape) < 0.15)
        noisy[drop] = 0.0
        return noisy

    def _publish_noisy_pointcloud(self, rgb: np.ndarray, noisy_depth: np.ndarray, K: np.ndarray):
        H, W = noisy_depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = np.isfinite(noisy_depth) & (noisy_depth > 0.12) & (noisy_depth < 2.5)
        z = noisy_depth[valid].astype(np.float32)
        x = ((u[valid] - K[0, 2]) * z / K[0, 0]).astype(np.float32)
        y = ((v[valid] - K[1, 2]) * z / K[1, 1]).astype(np.float32)
        c = rgb[valid]
        rgb_u32 = (c[:, 0].astype(np.uint32) << 16) | (c[:, 1].astype(np.uint32) << 8) | c[:, 2].astype(np.uint32)
        rgb_f32 = rgb_u32.view(np.float32)

        pts = np.empty(len(z), dtype=[("x", np.float32), ("y", np.float32), ("z", np.float32), ("rgb", np.float32)])
        pts["x"] = x
        pts["y"] = y
        pts["z"] = z
        pts["rgb"] = rgb_f32

        pc = PointCloud2()
        pc.header.stamp = self.get_clock().now().to_msg()
        pc.header.frame_id = "wrist_camera_optical_frame"
        pc.height = 1
        pc.width = len(z)
        pc.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        pc.is_bigendian = False
        pc.point_step = 16
        pc.row_step = 16 * len(z)
        pc.is_dense = True
        pc.data = pts.tobytes()
        self._active_pc_pub.publish(pc)

    def _lookup_joints_at_stamp(self, stamp_sec: float) -> list:
        if not self._joint_history:
            return list(self._current_joints)
        hist = list(self._joint_history)
        best_i = min(range(len(hist)), key=lambda i: abs(hist[i][0] - stamp_sec))
        return list(hist[best_i][1])

    def _cam_info_cb(self, msg: CameraInfo):
        self._camera_info = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def _gpu_monitor_loop(self):
        while not self._gpu_stop:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                    timeout=1.5, text=True,
                ).strip().splitlines()[0]
                parts = [float(x.strip()) for x in out.split(",")]
                util_pct, mem_used, mem_tot = parts[0], parts[1], parts[2]
                vram_pct = 100.0 * mem_used / max(mem_tot, 1.0)
                if util_pct >= self._peak_gpu_pct:
                    self._peak_gpu_pct = util_pct
                    self._peak_gpu_process = self._current_process_label
                if mem_used > self._peak_gpu_vram_mb:
                    self._peak_gpu_vram_mb = mem_used
                self.dashboard.set_gpu_stats(
                    f"Live GPU: {util_pct:.0f}% (VRAM: {mem_used:.0f}/{mem_tot:.0f} MB = {vram_pct:.0f}%)  |  "
                    f"Process: {self._current_process_label}  |  Peak GPU: {self._peak_gpu_pct:.0f}% @ {self._peak_gpu_process}"
                )
            except Exception:
                pass
            time.sleep(0.4)

    def start_foundationpose_server(self) -> bool:
        try:
            resp = fp_rpc({"cmd": "ping"}, timeout=1.0)
            if resp.get("status") == "ok":
                self.cold_load_time_s = resp.get("cold_load_time_s", 0.0)
                self.cold_vram_mb = resp.get("peak_vram_mb", 0.0)
                return True
        except Exception:
            pass

        server_name = "megapose_server.py" if IS_MEGAPOSE else "foundationpose_server.py"
        server_script = os.path.join(self.pkg_share, "scripts", server_name)
        manifest_path = os.path.join(self.pkg_share, "models", "parts_manifest.json")
        self.get_logger().info(f"Launching {BACKEND_DISPLAY} server ({server_name})...")
        self._fp_log = open(f"/tmp/{BACKEND_PREFIX}_server.log", "w")
        cmd = [FP_PYTHON, server_script, manifest_path]
        env = os.environ.copy()
        if IS_MEGAPOSE:
            cmd.append(MEGAPOSE_MODEL)
            env["CONDA_PREFIX"] = "/home/lms/miniforge3/envs/megapose"
            env["MEGAPOSE_DATA_DIR"] = "/home/lms/megapose6d/local_data"
        self._fp_proc = subprocess.Popen(
            cmd,
            stdout=self._fp_log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        deadline = time.time() + 90.0
        while time.time() < deadline:
            try:
                resp = fp_rpc({"cmd": "ping"}, timeout=1.0)
                if resp.get("status") == "ok":
                    self.cold_load_time_s = resp.get("cold_load_time_s", 0.0)
                    self.cold_vram_mb = resp.get("peak_vram_mb", 0.0)
                    self.get_logger().info(
                        f"{BACKEND_DISPLAY} server ready (cold_load={self.cold_load_time_s:.2f}s, VRAM={self.cold_vram_mb:.1f} MB)"
                    )
                    return True
            except Exception:
                time.sleep(0.5)
        return False

    def stop_foundationpose_server(self):
        if self._fp_proc is not None:
            try:
                fp_rpc({"cmd": "shutdown"}, timeout=2.0)
            except Exception:
                pass
            self._fp_proc.terminate()
            self._fp_proc = None

    def wait_for_ready(self) -> bool:
        t0 = time.time()
        while rclpy.ok() and time.time() - t0 < 25.0:
            rclpy.spin_once(self, timeout_sec=0.1)
            if (
                self._current_joints is not None
                and self._latest_rgb is not None
                and self._latest_depth is not None
                and self._camera_info is not None
            ):
                break
        if self._current_joints is None or self._latest_rgb is None:
            return False
        self._traj_client.wait_for_server(timeout_sec=15.0)
        # Ensure all Gazebo DetachableJoints are detached so no part moves with the arm
        for pid in list(self.gt_poses.keys()):
            try:
                subprocess.run(
                    [GZ_BIN, "topic", "-t", f"/{pid}/detach", "-m", "gz.msgs.Empty", "-p", " "],
                    timeout=1.5, capture_output=True,
                )
            except Exception:
                pass
        return True

    def send_trajectory(self, label: str, q_goal: list, duration_sec: float = 3.5, wait: bool = True):
        goal = FollowJointTrajectory.Goal()
        traj = JointTrajectory()
        traj.joint_names = JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in q_goal]
        pt.velocities = [0.0] * 6
        sec = int(duration_sec)
        nsec = int((duration_sec - sec) * 1e9)
        pt.time_from_start = Duration(seconds=sec, nanoseconds=nsec).to_msg()
        traj.points = [pt]
        goal.trajectory = traj

        self.get_logger().info(f"[{label}] Moving ({duration_sec:.1f}s)...")
        fut = self._traj_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return None
        res_fut = gh.get_result_async()
        if wait:
            rclpy.spin_until_future_complete(self, res_fut, timeout_sec=duration_sec + 5.0)
        return res_fut

    def send_multi_trajectory(self, label: str, waypoints: list, sec_per_wp: float = 2.5):
        """Send a single smooth multi-waypoint JointTrajectory across the table."""
        goal = FollowJointTrajectory.Goal()
        traj = JointTrajectory()
        traj.joint_names = JOINT_NAMES
        t_acc = 0.0
        for idx, q_wp in enumerate(waypoints):
            t_acc += sec_per_wp
            pt = JointTrajectoryPoint()
            pt.positions = [float(x) for x in q_wp]
            if idx == len(waypoints) - 1:
                pt.velocities = [0.0] * 6
            sec = int(t_acc)
            nsec = int((t_acc - sec) * 1e9)
            pt.time_from_start = Duration(seconds=sec, nanoseconds=nsec).to_msg()
            traj.points.append(pt)
        goal.trajectory = traj

        self.get_logger().info(f"[{label}] Moving through {len(waypoints)} waypoints ({t_acc:.1f}s)...")
        fut = self._traj_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return None
        return gh.get_result_async()

    def _get_in_fov_parts(self, T_world_cam: np.ndarray, K: np.ndarray) -> set:
        """Return set of tracked part IDs currently inside the 640x480 camera FOV."""
        T_cam_w = np.linalg.inv(T_world_cam)
        in_fov_ids = set()
        for pid, T_cen in self.est_centered.items():
            p_c = T_cam_w @ np.array([T_cen[0, 3], T_cen[1, 3], T_cen[2, 3], 1.0])
            if p_c[2] > 0.12:
                u = K[0, 0] * p_c[0] / p_c[2] + K[0, 2]
                v = K[1, 1] * p_c[1] / p_c[2] + K[1, 2]
                if 0.0 <= u < 640.0 and 0.0 <= v < 480.0:
                    in_fov_ids.add(pid)
        return in_fov_ids

    def _track_while_moving(self, res_fut, phase_name: str, apply_noise: bool = False):
        """Continuously run track_one() for every part currently IN FOV while the robot moves."""
        while rclpy.ok() and res_fut is not None and not res_fut.done():
            cap = self._capture_rgbd()
            if cap is None:
                continue
            rgb_t, depth_t, K_t, q_t = cap
            depth_input = self._add_depth_noise(depth_t, self._noise_rng) if apply_noise else depth_t
            if apply_noise:
                self._publish_noisy_pointcloud(rgb_t, depth_input, K_t)
            T_w_cam_t = self.kin.fk_cam_opt(q_t)
            in_fov_ids = self._get_in_fov_parts(T_w_cam_t, K_t)

            # Update per-part status: parts leaving FOV switch individually to PAUSED (BLIND)
            active_badge = "NOISY TRACKED" if apply_noise else "TRACKED"
            for pid in list(self.est_centered.keys()):
                if pid not in in_fov_ids and self.part_status.get(pid) in ("TRACKED", "NOISY TRACKED", "DIVERGED", "NOISY DIVERGED"):
                    self.part_status[pid] = "PAUSED (BLIND)"
                    self.dashboard.update_part(pid, status="PAUSED (BLIND)")

            if not in_fov_ids:
                continue

            T_cam_w_t = np.linalg.inv(T_w_cam_t)
            cam_preds = {pid: T_cam_w_t @ self.est_centered[pid] for pid in in_fov_ids}
            tr_resp = fp_rpc({
                "cmd": "track_step",
                "rgb": rgb_t,
                "depth": depth_input,
                "K": K_t,
                "cam_pred_poses": cam_preds,
                "iteration": 2,
            })
            for pid, res in tr_resp["results"].items():
                self.part_status[pid] = active_badge
                self._record_metrics(phase_name, pid, res, T_w_cam_t, depth_t, K_t)

    def _capture_rgbd(self):
        self._latest_rgb = None
        self._latest_depth = None
        t0 = time.time()
        while rclpy.ok() and (time.time() - t0) < 3.0:
            rclpy.spin_once(self, timeout_sec=0.02)
            if (
                self._latest_rgb is not None
                and self._latest_depth is not None
                and self._current_joints is not None
                and abs(self._latest_rgb_stamp - self._latest_depth_stamp) < 0.08
            ):
                q_sync = self._lookup_joints_at_stamp(self._latest_depth_stamp)
                return (
                    self._latest_rgb.copy(),
                    self._latest_depth.copy(),
                    self._camera_info.copy(),
                    q_sync,
                )
        return None

    def _tabletop_foreground_mask(self, depth, K, T_world_cam):
        """Pure 3D tabletop height segmentation (color-agnostic) excluding occluder_box."""
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid_d = np.isfinite(depth) & (depth > 0.15) & (depth < 2.5)
        z_c = np.where(valid_d, depth, 0.0)
        x_c = (u - K[0, 2]) * z_c / K[0, 0]
        y_c = (v - K[1, 2]) * z_c / K[1, 1]
        pts_cam = np.stack([x_c, y_c, z_c, np.ones_like(z_c)], axis=-1).reshape(-1, 4)
        pts_world = (T_world_cam @ pts_cam.T).T.reshape(H, W, 4)

        # Fit dynamic tabletop plane z = a*x + b*y + c on the current depth frame so zero table pixels leak
        roi_table = (
            valid_d
            & (pts_world[..., 2] > 0.770)
            & (pts_world[..., 2] < 0.830)
            & (pts_world[..., 0] > 0.52)
            & (pts_world[..., 0] < 1.25)
            & (pts_world[..., 1] > -0.52)
            & (pts_world[..., 1] < 0.52)
        )
        z_thresh = 0.8045
        if int(np.sum(roi_table)) > 500:
            t_pts = pts_world[roi_table, :3]
            # Lowest 60% of Z points in table ROI belong strictly to the flat tabletop surface
            z_cut = float(np.percentile(t_pts[:, 2], 60.0))
            inliers = t_pts[t_pts[:, 2] <= z_cut + 0.0015]
            if len(inliers) > 200:
                step = max(1, len(inliers) // 4000)
                sub = inliers[::step]
                A = np.column_stack([sub[:, 0], sub[:, 1], np.ones(len(sub))])
                coef, _, _, _ = np.linalg.lstsq(A, sub[:, 2], rcond=None)
                z_plane = coef[0] * pts_world[..., 0] + coef[1] * pts_world[..., 1] + coef[2]
                z_thresh = z_plane + 0.0045

        fg_mask = (
            valid_d
            & (pts_world[..., 2] > z_thresh)
            & (pts_world[..., 2] < 0.960)
            & (pts_world[..., 0] > 0.52)
            & (pts_world[..., 0] < 1.25)
            & (pts_world[..., 1] > -0.52)
            & (pts_world[..., 1] < 0.52)
        )
        if self.occluder_obb is not None:
            occ_xy, occ_yaw_deg, box_sz = self.occluder_obb
            bx, by, bz = box_sz
            R_occ = R.from_euler("z", math.radians(occ_yaw_deg)).as_matrix()
            occ_center = np.array([float(occ_xy[0]), float(occ_xy[1]), 0.800 + bz * 0.5])
            rel = (R_occ.T @ (pts_world[..., :3].reshape(-1, 3) - occ_center).T).T.reshape(H, W, 3)
            in_occ = (
                (np.abs(rel[..., 0]) <= bx * 0.5 + 0.007)
                & (np.abs(rel[..., 1]) <= by * 0.5 + 0.007)
                & (np.abs(rel[..., 2]) <= bz * 0.5 + 0.010)
            )
            fg_mask &= ~in_occ
        return fg_mask, pts_cam.reshape(H, W, 4), pts_world

    def _segment_known_parts_hsv(self, rgb, depth, K, T_world_cam) -> dict:
        """Phase 1 segmentation: 3D tabletop connected components matched to known initial XY poses."""
        from scipy.optimize import linear_sum_assignment
        fg_mask, _, pts_world = self._tabletop_foreground_mask(depth, K, T_world_cam)
        fg_u8 = fg_mask.astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_u8)

        comp_masks, comp_xy = [], []
        for idx in range(1, n_lbl):
            if int(stats[idx, cv2.CC_STAT_AREA]) < 75:
                continue
            m = (lbl == idx)
            c_xy = np.median(pts_world[m, :2], axis=0)
            comp_masks.append(m)
            comp_xy.append(c_xy)

        pids = list(self.gt_poses.keys())
        masks = {}
        if comp_masks and pids:
            cost = np.zeros((len(pids), len(comp_masks)), dtype=np.float64)
            for i, pid in enumerate(pids):
                px, py = float(self.gt_poses[pid][0, 3]), float(self.gt_poses[pid][1, 3])
                for j, c_xy in enumerate(comp_xy):
                    cost[i, j] = math.hypot(px - float(c_xy[0]), py - float(c_xy[1]))
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] < 0.13:
                    masks[pids[i]] = comp_masks[j]
        return masks

    def _segment_color_agnostic_blobs(self, rgb, depth, K, T_world_cam, known_ids) -> list:
        """Phase 4 color-agnostic 3D tabletop clustering (pure geometry, zero color shortcuts)."""
        fg_mask, pts_cam, pts_world = self._tabletop_foreground_mask(depth, K, T_world_cam)
        fg_u8 = fg_mask.astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_u8)

        blobs = []
        for idx in range(1, n_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 75:
                continue
            m = (lbl == idx)
            c_cam = np.median(pts_cam[m, :3], axis=0)
            w_pts = pts_world[m, :3]
            w_ext = np.max(w_pts, axis=0) - np.min(w_pts, axis=0)
            blobs.append({
                "blob_id": len(blobs),
                "mask": m,
                "area": area,
                "centroid_cam": c_cam.tolist(),
                "world_extents": w_ext.tolist(),
                "hue_candidates": [],
            })
        return blobs

    def _compute_visibility_pct(self, pid: str, T_gt_bot: np.ndarray, depth: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray) -> float:
        pts_w = (T_gt_bot[:3, :3] @ self._stl_points[pid].T).T + T_gt_bot[:3, 3]
        nrm_w = (T_gt_bot[:3, :3] @ self._stl_normals[pid].T).T
        cam_pos = T_world_cam[:3, 3]
        v_to_cam = cam_pos[None, :] - pts_w
        v_to_cam /= np.maximum(np.linalg.norm(v_to_cam, axis=1, keepdims=True), 1e-6)
        # Only evaluate camera-facing surface points (excludes back faces & bottom face on table)
        front_facing = (np.sum(nrm_w * v_to_cam, axis=1) > 0.05) & (nrm_w[:, 2] > -0.5)
        if np.sum(front_facing) < 10:
            front_facing = np.ones(len(pts_w), dtype=bool)
        pts_w = pts_w[front_facing]

        T_cam_w = np.linalg.inv(T_world_cam)
        pts_c = (T_cam_w[:3, :3] @ pts_w.T).T + T_cam_w[:3, 3]
        valid = pts_c[:, 2] > 0.1
        pts_c = pts_c[valid]
        u = np.round(K[0, 0] * pts_c[:, 0] / pts_c[:, 2] + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * pts_c[:, 1] / pts_c[:, 2] + K[1, 2]).astype(int)
        H, W = depth.shape
        in_fov = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if np.sum(in_fov) == 0:
            return 0.0
        u, v, z_proj = u[in_fov], v[in_fov], pts_c[in_fov, 2]
        d_obs = depth[v, u]
        visible = np.isfinite(d_obs) & (np.abs(d_obs - z_proj) < 0.030)
        return float(100.0 * np.sum(visible) / len(z_proj))

    def _record_metrics(self, phase: str, pid: str, res: dict, T_world_cam: np.ndarray, depth: np.ndarray, K: np.ndarray):
        T_est_cen = T_world_cam @ res["pose_centered_in_cam"]
        T_est_bot = T_world_cam @ res["pose_bottom_in_cam"]

        # Drift guard during moving Phase 2 tracking: reject >2.5cm jump on stationary parts
        if phase == "phase2_track" and pid in self.est_centered:
            jump_m = float(np.linalg.norm(T_est_cen[:3, 3] - self.est_centered[pid][:3, 3]))
            if jump_m > 0.025:
                T_est_cen = self.est_centered[pid]
                T_est_bot = self.est_bottom[pid]

        self.est_centered[pid] = T_est_cen
        self.est_bottom[pid] = T_est_bot

        T_gt = self.gt_poses.get(pid)
        if T_gt is None:
            return
        m = compute_pose_metrics(T_est_bot, T_gt, self._stl_points[pid])
        vis_pct = self._compute_visibility_pct(pid, T_gt, depth, K, T_world_cam)
        if m["trans_err_mm"] >= 15.0 or m["adds_mm"] >= 10.0:
            self.part_status[pid] = "NOISY DIVERGED" if "noisy" in phase else "DIVERGED"
        row = {
            "timestamp": time.time(),
            "phase": phase,
            "part_id": pid,
            "method": res.get("method", ""),
            "status": self.part_status.get(pid, ""),
            "dx_mm": round(m["dx_mm"], 2),
            "dy_mm": round(m["dy_mm"], 2),
            "dz_mm": round(m["dz_mm"], 2),
            "trans_err_mm": round(m["trans_err_mm"], 2),
            "rot_err_deg": round(m["rot_err_deg"], 2),
            "add_mm": round(m["add_mm"], 2),
            "adds_mm": round(m["adds_mm"], 2),
            "latency_ms": round(res.get("latency_ms", 0.0), 2),
            "vram_mb": round(res.get("vram_mb", 0.0), 1),
            "visibility_pct": round(vis_pct, 1),
        }
        self.frame_logs.append(row)
        self.dashboard.update_part(
            pid,
            status=self.part_status.get(pid, "TRACKED"),
            metrics=f"{m['trans_err_mm']:.1f}mm | ADD-S:{m['adds_mm']:.1f}mm | Vis:{vis_pct:.0f}%",
        )
        return float(m["trans_err_mm"])

    # --- Gazebo live perturbation helpers ---
    def _gz_set_pose(self, model_name: str, x: float, y: float, z: float, yaw_deg: float = 0.0):
        q = R.from_euler("z", math.radians(yaw_deg)).as_quat()
        req = (
            f'name: "{model_name}", '
            f'position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
            f'orientation: {{x: {q[0]:.6f}, y: {q[1]:.6f}, z: {q[2]:.6f}, w: {q[3]:.6f}}}'
        )
        subprocess.run(
            [GZ_BIN, "service", "-s", "/world/table_scene/set_pose",
             "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
             "--timeout", "2000", "--req", req],
            capture_output=True, text=True, timeout=3.0,
        )

    def _gz_remove_model(self, model_name: str):
        req = f'name: "{model_name}", type: MODEL'
        subprocess.run(
            [GZ_BIN, "service", "-s", "/world/table_scene/remove",
             "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
             "--timeout", "2000", "--req", req],
            capture_output=True, text=True, timeout=3.0,
        )

    def _gz_spawn_sdf(self, sdf_path: str, model_name: str, x: float, y: float, z: float, yaw_deg: float = 0.0):
        q = R.from_euler("z", math.radians(yaw_deg)).as_quat()
        req = (
            f'sdf_filename: "{sdf_path}", name: "{model_name}", '
            f'pose: {{position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
            f'orientation: {{x: {q[0]:.6f}, y: {q[1]:.6f}, z: {q[2]:.6f}, w: {q[3]:.6f}}}}}'
        )
        subprocess.run(
            [GZ_BIN, "service", "-s", "/world/table_scene/create",
             "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
             "--timeout", "3000", "--req", req],
            capture_output=True, text=True, timeout=4.0,
        )

    def _place_occluder_for_part(self, cand_list, rng):
        """Spawn occluder_box in front of a candidate part, guaranteeing >= 20% OBSERVE_8 FOV occlusion."""
        def _radius(it):
            ext = it.get("extents", [0.08, 0.08, 0.04])
            return 0.5 * math.hypot(float(ext[0]), float(ext[1]))

        T_w_cam_obs = self.kin.fk_cam_opt(POSES["OBSERVE_8"])
        cam_obs = T_w_cam_obs[:3, 3]

        def _estimate_occlusion_frac(pid: str, occ_xy, occ_yaw_deg: float, box_size=(0.032, 0.055, 0.065)) -> float:
            Tp = self.gt_poses[pid]
            ext = self.parts_by_id[pid].get("extents", [0.06, 0.06, 0.03])
            hx, hy, hz = float(ext[0]) * 0.5, float(ext[1]) * 0.5, float(ext[2])
            xs = np.linspace(-hx * 0.9, hx * 0.9, 11)
            ys = np.linspace(-hy * 0.9, hy * 0.9, 11)
            zs = np.linspace(0.05 * hz, 0.95 * hz, 4)
            gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
            pts_local = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            pts_w = (Tp[:3, :3] @ pts_local.T).T + Tp[:3, 3]

            bx, by, bz = box_size
            R_occ = R.from_euler("z", math.radians(occ_yaw_deg)).as_matrix()
            occ_center = np.array([float(occ_xy[0]), float(occ_xy[1]), 0.800 + bz * 0.5])
            o_loc = R_occ.T @ (cam_obs - occ_center)
            p_loc = (R_occ.T @ (pts_w - occ_center).T).T
            d_loc = p_loc - o_loc

            half_b = np.array([bx * 0.5, by * 0.5, bz * 0.5])
            inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), 1e9)
            t1 = (-half_b - o_loc) * inv_d
            t2 = (half_b - o_loc) * inv_d
            tmin = np.max(np.minimum(t1, t2), axis=1)
            tmax = np.min(np.maximum(t1, t2), axis=1)
            hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin < 0.995) & (tmax > 0.0)
            return float(np.mean(hit))

        cands = list(cand_list)
        rng.shuffle(cands)
        chosen_occ = cands[0]
        chosen_occ_xy = None
        chosen_occ_yaw = 0.0
        chosen_occ_frac = 0.0
        chosen_box_size = (0.032, 0.055, 0.065)

        for box_sz in (
            (0.032, 0.055, 0.065),
            (0.036, 0.072, 0.088),
            (0.040, 0.085, 0.115),
            (0.044, 0.095, 0.145),
        ):
            for cand in cands:
                To = self.gt_poses[cand]
                part_pos = To[:3, 3]
                dir_xy = cam_obs[:2] - part_pos[:2]
                dir_xy /= max(np.linalg.norm(dir_xy), 1e-6)
                perp_xy = np.array([-dir_xy[1], dir_xy[0]])
                occ_yaw = math.degrees(math.atan2(dir_xy[1], dir_xy[0]))

                ext = self.parts_by_id[cand].get("extents", [0.06, 0.06, 0.03])
                u_loc = To[:2, :2].T @ dir_xy
                proj_half = 0.5 * (float(ext[0]) * abs(float(u_loc[0])) + float(ext[1]) * abs(float(u_loc[1])))
                d_min = proj_half + box_sz[0] * 0.5 + 0.012

                for d_off in (d_min, d_min + 0.012, d_min + 0.024):
                    for lat in (0.0, -0.012, 0.012):
                        cand_xy = part_pos[:2] + d_off * dir_xy + lat * perp_xy
                        clear = True
                        for other_pid, T_oth in self.gt_poses.items():
                            if other_pid == cand:
                                continue
                            r_oth = _radius(self.parts_by_id[other_pid])
                            if math.hypot(cand_xy[0] - float(T_oth[0, 3]), cand_xy[1] - float(T_oth[1, 3])) < (r_oth + max(box_sz[0], box_sz[1]) * 0.5 + 0.010):
                                clear = False
                                break
                        if not clear:
                            continue
                        frac = _estimate_occlusion_frac(cand, cand_xy, occ_yaw, box_size=box_sz)
                        if 0.25 <= frac <= 0.78:
                            chosen_occ = cand
                            chosen_occ_xy = cand_xy
                            chosen_occ_yaw = occ_yaw
                            chosen_occ_frac = frac
                            chosen_box_size = box_sz
                            break
                    if chosen_occ_xy is not None:
                        break
                if chosen_occ_xy is not None:
                    break
            if chosen_occ_xy is not None:
                break

        if chosen_occ_xy is None:
            To = self.gt_poses[chosen_occ]
            part_pos = To[:3, 3]
            dir_xy = cam_obs[:2] - part_pos[:2]
            dir_xy /= max(np.linalg.norm(dir_xy), 1e-6)
            chosen_occ_yaw = math.degrees(math.atan2(dir_xy[1], dir_xy[0]))
            chosen_occ_xy = part_pos[:2] + (_radius(self.parts_by_id[chosen_occ]) + 0.028) * dir_xy
            chosen_occ_frac = _estimate_occlusion_frac(chosen_occ, chosen_occ_xy, chosen_occ_yaw, box_size=chosen_box_size)

        occ_sdf = os.path.join(self.pkg_share, "models", "occluder_box", "model.sdf")
        if chosen_box_size != (0.032, 0.055, 0.065):
            bx, by, bz = chosen_box_size
            sdf_txt = open(occ_sdf).read().replace("0.032 0.055 0.065", f"{bx:.3f} {by:.3f} {bz:.3f}").replace("0 0 0.0325 0 0 0", f"0 0 {bz*0.5:.4f} 0 0 0")
            occ_sdf = "/tmp/occluder_box_scaled.sdf"
            with open(occ_sdf, "w") as f:
                f.write(sdf_txt)
        self._gz_spawn_sdf(occ_sdf, "occluder_box", float(chosen_occ_xy[0]), float(chosen_occ_xy[1]), 0.800, chosen_occ_yaw)
        self.occluder_obb = (chosen_occ_xy, chosen_occ_yaw, chosen_box_size)
        return chosen_occ, chosen_occ_frac, chosen_box_size

    def apply_legacy_perturbations(self, seed=None, target_reid_occ=None, run_idx=1):
        """Legacy Phase 3 (10 parts): 2 swap pairs (4 parts) + 2 shifted + 1 white recolor + 1 rotated (+55 deg) + 1 >25% occlusion."""
        import glob as _glob
        active_ids = list(self.gt_poses.keys())
        rng = random.Random(seed)

        init_occ_pid = getattr(self, "initial_occluded_pid", None)
        self._gz_remove_model("occluder_box")
        self.occluder_obb = None

        # Match exact paired Blind Re-ID FoundationPose perturbation tuple if present
        paired_pert = None
        legacy_fp_files = sorted(
            _glob.glob("/home/lms/ur10e_perception_workcell/benchmark_logs_blind/foundationpose_*_summary.json")
            or _glob.glob("/home/lms/ur10e_perception_workcell/benchmark_logs_legacy/foundationpose_*_summary.json")
        )
        if 1 <= run_idx <= len(legacy_fp_files):
            try:
                with open(legacy_fp_files[run_idx - 1], "r") as f:
                    paired_pert = json.load(f).get("perturbations")
            except Exception:
                paired_pert = None

        if paired_pert:
            reid_occ_pid = paired_pert.get("occluded_part", target_reid_occ or active_ids[0])
            swap_pairs = paired_pert.get("swap_pairs", [])
            swapped_parts = [p for pair in swap_pairs for p in pair]
            shifted_parts = paired_pert.get("shifted_parts", [])
            recolored_pid = paired_pert.get("recolored_part")
            rotated_pid = paired_pert.get("rotated_part")
            rot_deg = float(paired_pert.get("rotated_deg", 55.0))
        else:
            rem_occ = [p for p in active_ids if p != init_occ_pid]
            reid_occ_pid = target_reid_occ if (target_reid_occ in active_ids) else rng.choice(rem_occ)
            pool = [p for p in active_ids if p != reid_occ_pid]
            rng.shuffle(pool)
            swap_pairs = [[pool[0], pool[1]], [pool[2], pool[3]]]
            swapped_parts = pool[:4]
            shifted_parts = pool[4:6]
            recolored_pid = pool[6]
            rotated_pid = pool[7]
            rot_deg = 55.0

        # Lift swapped & shifted parts first to avoid ODE trimesh overlap
        move_pids = list(dict.fromkeys(swapped_parts + shifted_parts + ([recolored_pid] if recolored_pid else []) + ([rotated_pid] if rotated_pid else [])))
        for idx, pid in enumerate(move_pids):
            if pid in self.gt_poses:
                cur = self.gt_poses[pid]
                self._gz_set_pose(pid, float(cur[0, 3]), float(cur[1, 3]), 1.25 + idx * 0.10, 0.0)

        # 1. Apply 2 swap pairs (4 parts)
        for p1, p2 in swap_pairs:
            if p1 in self.gt_poses and p2 in self.gt_poses:
                T1, T2 = self.gt_poses[p1].copy(), self.gt_poses[p2].copy()
                T1_new, T2_new = T1.copy(), T2.copy()
                T1_new[:2, 3] = T2[:2, 3]
                T2_new[:2, 3] = T1[:2, 3]
                self.gt_poses[p1] = T1_new
                self.gt_poses[p2] = T2_new

        # 2. Apply 2 shifts (+2..3cm in-bounds)
        for pid in shifted_parts:
            if pid in self.gt_poses:
                T = self.gt_poses[pid].copy()
                dx = rng.choice([-1.0, 1.0]) * 0.025
                dy = rng.choice([-1.0, 1.0]) * 0.025
                T[0, 3] = float(np.clip(T[0, 3] + dx, 0.65, 1.07))
                T[1, 3] = float(np.clip(T[1, 3] + dy, -0.37, 0.39))
                self.gt_poses[pid] = T

        # 3. Apply 1 rotation (+55 deg)
        if rotated_pid and rotated_pid in self.gt_poses:
            T = self.gt_poses[rotated_pid].copy()
            old_yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
            T[:3, :3] = R.from_euler("z", math.radians(old_yaw + rot_deg)).as_matrix()
            self.gt_poses[rotated_pid] = T

        # 4. Place all moved/recolored parts in Gazebo
        for pid in move_pids:
            if pid not in self.gt_poses:
                continue
            T_new = self.gt_poses[pid]
            rx, ry = float(T_new[0, 3]), float(T_new[1, 3])
            new_yaw = math.degrees(math.atan2(T_new[1, 0], T_new[0, 0]))
            if pid == recolored_pid:
                self.part_rgba_override[pid] = [0.94, 0.94, 0.94, 1.0]
                self._gz_remove_model(pid)
                white_sdf = f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{pid}">
    <static>false</static>
    <link name="part_link">
      <inertial>
        <pose>0 0 0.006 0 0 0</pose>
        <mass>0.15</mass>
        <inertia>
          <ixx>0.0002</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>0.0002</iyy><iyz>0</iyz><izz>0.0003</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><mesh><uri>package://ur10e_perception_workcell/models/{pid}/meshes/{pid}_col.stl</uri><scale>1 1 1</scale></mesh></geometry>
      </collision>
      <visual name="visual">
        <geometry><mesh><uri>package://ur10e_perception_workcell/models/{pid}/meshes/{pid}.stl</uri><scale>1 1 1</scale></mesh></geometry>
        <material>
          <ambient>0.82 0.82 0.82 1.0</ambient>
          <diffuse>0.94 0.94 0.94 1.0</diffuse>
          <specular>0.3 0.3 0.3 1.0</specular>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""
                tmp_sdf_path = f"/tmp/{pid}_white.sdf"
                with open(tmp_sdf_path, "w") as f:
                    f.write(white_sdf)
                self._gz_spawn_sdf(tmp_sdf_path, pid, rx, ry, 0.801, new_yaw)
            else:
                self._gz_set_pose(pid, rx, ry, 0.801, new_yaw)
            self.part_status[pid] = "PAUSED (BLIND)"

        reid_occ_pid, occ_frac, _ = self._place_occluder_for_part([reid_occ_pid], rng)
        self.perturbation_log = {
            "mode": "legacy_4swaps_blind_reid",
            "replaced_part": None,
            "init_occluded_part": init_occ_pid,
            "occluded_part": reid_occ_pid,
            "reid_occlusion_pct": round(occ_frac * 100.0, 1),
            "swapped_parts": swapped_parts,
            "swap_pairs": swap_pairs,
            "shifted_parts": shifted_parts,
            "recolored_part": recolored_pid,
            "recolored_to": "white",
            "rotated_part": rotated_pid,
            "rotated_deg": rot_deg,
        }
        self.get_logger().info(f"[Phase 3 LEGACY] Applied 4-swap perturbations: {json.dumps(self.perturbation_log)}")
        time.sleep(1.0)

    def apply_randomized_perturbations(self, seed=None, target_reid_occ=None):
        """Phase 3 (10 parts): full non-overlapping tabletop shuffle + ±15..30 deg rotation on ALL parts + 1 white recolor + 1 round-robin >25% occlusion."""
        active_ids = list(self.gt_poses.keys())
        rng = random.Random(seed)

        # 1. Remove initial occluder
        init_occ_pid = getattr(self, "initial_occluded_pid", None)
        self._gz_remove_model("occluder_box")
        self.occluder_obb = None

        # 2. Designate round-robin occluded part for Phase 4 Re-ID
        rem_for_occ = [p for p in active_ids if p != init_occ_pid]
        if target_reid_occ and target_reid_occ in active_ids:
            reid_occ_pid = target_reid_occ
        else:
            reid_occ_pid = rng.choice(rem_for_occ) if rem_for_occ else rng.choice(active_ids)

        # 3. Pick 1 part (prefer colored RENEE, != reid_occ_pid) to recolor white
        renee_cands = [p for p in active_ids if p != reid_occ_pid and self.parts_by_id[p].get("is_renee", False)]
        recolored_pid = rng.choice(renee_cands) if renee_cands else rng.choice([p for p in active_ids if p != reid_occ_pid])

        # 4. Lift all 10 parts to distinct heights first so ZERO ODE overlap occurs during full shuffle
        for idx, pid in enumerate(active_ids):
            cur = self.gt_poses[pid]
            self._gz_set_pose(pid, float(cur[0, 3]), float(cur[1, 3]), 1.25 + idx * 0.10, 0.0)

        # 5. Sample new non-overlapping positions & ±15..30 deg yaw rotations (within convergence basin) for ALL 10 parts
        T_cam_w_obs = np.linalg.inv(self.kin.fk_cam_opt(POSES["OBSERVE_8"]))
        W_img, H_img = 640.0, 480.0
        fx_obs = W_img / (2.0 * math.tan(1.2 / 2.0))
        fy_obs = fx_obs
        cx_obs, cy_obs = W_img * 0.5, H_img * 0.5

        def _entire_in_fov(rx, ry, ryaw, ext, margin_px=15.0):
            hx, hy, hz = float(ext[0]) * 0.5, float(ext[1]) * 0.5, float(ext[2])
            corners = np.array([
                [-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0],
                [-hx, -hy, hz],  [hx, -hy, hz],  [hx, hy, hz],  [-hx, hy, hz],
            ], dtype=np.float64)
            Rz = R.from_euler("z", math.radians(ryaw)).as_matrix()
            cw = (Rz @ corners.T).T + np.array([rx, ry, 0.800])
            pts_c = (T_cam_w_obs @ np.hstack([cw, np.ones((8, 1))]).T).T
            if np.any(pts_c[:, 2] <= 0.1):
                return False
            u = fx_obs * (pts_c[:, 0] / pts_c[:, 2]) + cx_obs
            v = fy_obs * (pts_c[:, 1] / pts_c[:, 2]) + cy_obs
            return bool(np.all((u >= margin_px) & (u <= W_img - margin_px)) and np.all((v >= margin_px) & (v <= H_img - margin_px)))

        def _rad(pid):
            ext = self.parts_by_id[pid].get("extents", [0.08, 0.08, 0.04])
            return 0.5 * math.hypot(float(ext[0]), float(ext[1]))

        ordered_pids = sorted(active_ids, key=_rad, reverse=True)
        X_MIN, X_MAX = 0.64, 1.08
        Y_MIN, Y_MAX = -0.38, 0.40
        placed = []  # (pid, rx, ry, new_yaw, delta_yaw, r_i)
        rotations_deg = {}

        for pid in ordered_pids:
            r_i = _rad(pid)
            ext = self.parts_by_id[pid].get("extents", [0.08, 0.08, 0.04])
            T_old = self.gt_poses[pid]
            old_yaw = math.degrees(math.atan2(T_old[1, 0], T_old[0, 0]))
            delta_yaw = rng.choice([-1.0, 1.0]) * rng.uniform(15.0, 30.0)
            new_yaw = old_yaw + delta_yaw

            chosen = None
            for gap in (0.042, 0.030, 0.018):
                for _ in range(1000):
                    rx = rng.uniform(X_MIN, X_MAX)
                    ry = rng.uniform(Y_MIN, Y_MAX)
                    if not _entire_in_fov(rx, ry, new_yaw, ext, margin_px=15.0):
                        continue
                    if all(math.hypot(rx - px, ry - py) >= (r_i + pr + gap) for _, px, py, _, _, pr in placed):
                        chosen = (rx, ry)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                best_clr = -1e9
                for _ in range(800):
                    rx = rng.uniform(X_MIN, X_MAX)
                    ry = rng.uniform(Y_MIN, Y_MAX)
                    if not _entire_in_fov(rx, ry, new_yaw, ext, margin_px=12.0):
                        continue
                    clr = min((math.hypot(rx - px, ry - py) - (r_i + pr) for _, px, py, _, _, pr in placed), default=1.0)
                    if clr > best_clr:
                        best_clr = clr
                        chosen = (rx, ry)
                if chosen is None:
                    chosen = (float(T_old[0, 3]), float(T_old[1, 3]))
            placed.append((pid, chosen[0], chosen[1], new_yaw, delta_yaw, r_i))
            rotations_deg[pid] = round(delta_yaw, 1)

        # 6. Place all 10 parts at their new shuffled positions & rotated yaws (recoloring `recolored_pid` to white)
        for pid, rx, ry, new_yaw, delta_yaw, _ in placed:
            T_new = np.eye(4, dtype=np.float64)
            T_new[:3, :3] = R.from_euler("z", math.radians(new_yaw)).as_matrix()
            T_new[:3, 3] = [rx, ry, 0.800]
            self.gt_poses[pid] = T_new

            if pid == recolored_pid:
                self.part_rgba_override[pid] = [0.94, 0.94, 0.94, 1.0]
                self._gz_remove_model(pid)
                white_sdf = f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{pid}">
    <static>false</static>
    <link name="part_link">
      <inertial>
        <pose>0 0 0.006 0 0 0</pose>
        <mass>0.15</mass>
        <inertia>
          <ixx>0.0002</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>0.0002</iyy><iyz>0</iyz><izz>0.0003</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><mesh><uri>package://ur10e_perception_workcell/models/{pid}/meshes/{pid}_col.stl</uri><scale>1 1 1</scale></mesh></geometry>
      </collision>
      <visual name="visual">
        <geometry><mesh><uri>package://ur10e_perception_workcell/models/{pid}/meshes/{pid}.stl</uri><scale>1 1 1</scale></mesh></geometry>
        <material>
          <ambient>0.82 0.82 0.82 1.0</ambient>
          <diffuse>0.94 0.94 0.94 1.0</diffuse>
          <specular>0.3 0.3 0.3 1.0</specular>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""
                tmp_sdf_path = f"/tmp/{pid}_white.sdf"
                with open(tmp_sdf_path, "w") as f:
                    f.write(white_sdf)
                self._gz_spawn_sdf(tmp_sdf_path, pid, rx, ry, 0.801, new_yaw)
                self.part_status[pid] = "PAUSED (BLIND)"
            else:
                self._gz_set_pose(pid, rx, ry, 0.801, new_yaw)
                self.part_status[pid] = "PAUSED (BLIND)"

        # 7. Place new Phase 4 occluder (>25%) in front of `reid_occ_pid` at its new shuffled position
        reid_occ_pid, occ_frac, occ_box = self._place_occluder_for_part([reid_occ_pid], rng)

        self.perturbation_log = {
            "mode": "full_shuffle_and_rotate_all",
            "replaced_part": None,
            "init_occluded_part": init_occ_pid,
            "occluded_part": reid_occ_pid,
            "reid_occlusion_pct": round(occ_frac * 100.0, 1),
            "recolored_part": recolored_pid,
            "recolored_to": "white",
            "rotations_deg": rotations_deg,
        }
        self.get_logger().info(f"[Phase 3] Full Shuffle + ±15..30 deg Rotation on ALL 10 parts: {json.dumps(self.perturbation_log)}")
        time.sleep(1.0)

    def _publish_viz_and_tf(self):
        now = self.get_clock().now().to_msg()

        # Real-time geometric FOV check (10Hz, completely independent of FoundationPose)
        if self._current_joints is not None and self._camera_info is not None:
            T_cam_w = np.linalg.inv(self.kin.fk_cam_opt(self._current_joints))
            K = self._camera_info
            for item in self.manifest:
                pid = item["id"]
                T_gt = self.gt_poses.get(pid)
                if T_gt is None:
                    self.dashboard.update_part(pid, fov="OUT")
                    continue
                p_w = np.array([T_gt[0, 3], T_gt[1, 3], T_gt[2, 3] + item["extents"][2] * 0.5, 1.0])
                p_c = T_cam_w @ p_w
                if p_c[2] > 0.12:
                    u = K[0, 0] * p_c[0] / p_c[2] + K[0, 2]
                    v = K[1, 1] * p_c[1] / p_c[2] + K[1, 2]
                    in_fov = (0.0 <= u < 640.0) and (0.0 <= v < 480.0)
                    self.dashboard.update_part(pid, fov="IN" if in_fov else "OUT")
                else:
                    self.dashboard.update_part(pid, fov="OUT")

        mesh_markers = MarkerArray()
        del_mesh = Marker()
        del_mesh.header.frame_id = "world"
        del_mesh.header.stamp = now
        del_mesh.action = Marker.DELETEALL
        mesh_markers.markers.append(del_mesh)
        for idx, pid in enumerate(self.gt_poses):
            item = self.parts_by_id[pid]
            T_bot = self.est_bottom.get(pid, self.gt_poses[pid])
            q_bot = R.from_matrix(T_bot[:3, :3]).as_quat()
            r, g, b, _ = self.part_rgba_override.get(pid, item["rgba"])
            m = Marker()
            m.header.frame_id = "world"
            m.header.stamp = now
            m.ns = "workcell_cad_parts"
            m.id = idx
            m.type = Marker.MESH_RESOURCE
            m.action = Marker.ADD
            m.mesh_resource = f"package://ur10e_perception_workcell/{item['mesh_obj']}" if (item.get("textured", False) and pid not in self.part_rgba_override) else f"package://ur10e_perception_workcell/{item['mesh_stl']}"
            m.mesh_use_embedded_materials = bool(item.get("textured", False) and pid not in self.part_rgba_override)
            m.pose.position.x = float(T_bot[0, 3])
            m.pose.position.y = float(T_bot[1, 3])
            m.pose.position.z = float(T_bot[2, 3])
            m.pose.orientation.x = float(q_bot[0])
            m.pose.orientation.y = float(q_bot[1])
            m.pose.orientation.z = float(q_bot[2])
            m.pose.orientation.w = float(q_bot[3])
            m.scale.x = 1.0
            m.scale.y = 1.0
            m.scale.z = 1.0
            m.color = ColorRGBA(r=float(r), g=float(g), b=float(b), a=0.95)
            mesh_markers.markers.append(m)
        self._parts_visual_pub.publish(mesh_markers)

        visible_statuses = {"TRACKED", "NOISY TRACKED", "RE-IDENTIFIED", "NOISY RE-ID", "DIVERGED", "NOISY DIVERGED", "NEW_REGISTERED"}
        active_viz_items = [
            (pid, T) for pid, T in self.est_centered.items()
            if self.part_status.get(pid) in visible_statuses
        ]
        if not active_viz_items:
            del_arr = MarkerArray()
            dm = Marker()
            dm.header.frame_id = "world"
            dm.header.stamp = now
            dm.action = Marker.DELETEALL
            del_arr.markers.append(dm)
            self._marker_pub.publish(del_arr)
            return
        markers = MarkerArray()
        dm_fp = Marker()
        dm_fp.header.frame_id = "world"
        dm_fp.header.stamp = now
        dm_fp.action = Marker.DELETEALL
        markers.markers.append(dm_fp)
        transforms = []
        for idx, (pid, T) in enumerate(active_viz_items):
            item = self.parts_by_id[pid]
            pos = T[:3, 3]
            quat = R.from_matrix(T[:3, :3]).as_quat()
            dx, dy, dz = item["extents"]
            r, g, b, _ = self.part_rgba_override.get(pid, item["rgba"])

            tf_msg = TransformStamped()
            tf_msg.header.stamp = now
            tf_msg.header.frame_id = "world"
            tf_msg.child_frame_id = pid
            tf_msg.transform.translation.x = float(pos[0])
            tf_msg.transform.translation.y = float(pos[1])
            tf_msg.transform.translation.z = float(pos[2])
            tf_msg.transform.rotation.x = float(quat[0])
            tf_msg.transform.rotation.y = float(quat[1])
            tf_msg.transform.rotation.z = float(quat[2])
            tf_msg.transform.rotation.w = float(quat[3])
            transforms.append(tf_msg)

            hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
            corners_local = np.array([
                [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
            ])
            corners_world = (T[:3, :3] @ corners_local.T).T + T[:3, 3]
            edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
            bm = Marker()
            bm.header.frame_id = "world"
            bm.header.stamp = now
            bm.ns = "foundationpose_3d_boxes"
            bm.id = idx * 2
            bm.type = Marker.LINE_LIST
            bm.action = Marker.ADD
            bm.scale.x = 0.004
            br, bg, bb = float(r), float(g), float(b)
            if max(br, bg, bb) < 0.25:
                br, bg, bb = 0.65, 0.85, 0.98
            bm.color = ColorRGBA(r=br, g=bg, b=bb, a=1.0)
            for i0, i1 in edges:
                bm.points.append(Point(x=float(corners_world[i0,0]), y=float(corners_world[i0,1]), z=float(corners_world[i0,2])))
                bm.points.append(Point(x=float(corners_world[i1,0]), y=float(corners_world[i1,1]), z=float(corners_world[i1,2])))
            markers.markers.append(bm)

            tm = Marker()
            tm.header.frame_id = "world"
            tm.header.stamp = now
            tm.ns = "foundationpose_labels"
            tm.id = idx * 2 + 1
            tm.type = Marker.TEXT_VIEW_FACING
            tm.action = Marker.ADD
            tm.pose.position.x = float(pos[0])
            tm.pose.position.y = float(pos[1])
            tm.pose.position.z = float(pos[2] + hz + 0.030)
            tm.scale.z = 0.018
            tm.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            tm.text = item["display_name"]
            markers.markers.append(tm)

        self._tf_broadcaster.sendTransform(transforms)
        self._marker_pub.publish(markers)

    def save_benchmark_logs(self):
        if os.environ.get("FOUNDATIONPOSE_NO_LOGS", "0") == "1":
            self.get_logger().info("[Demo Mode] Skipping CSV/JSON benchmark log writing (FOUNDATIONPOSE_NO_LOGS=1).")
            return {}
        log_dir = BENCHMARK_LOG_DIR
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        ideal_csv_path = os.path.join(log_dir, f"{BACKEND_PREFIX}_{ts}_ideal_frames.csv")
        noisy_csv_path = os.path.join(log_dir, f"{BACKEND_PREFIX}_{ts}_noisy_frames.csv")
        json_path = os.path.join(log_dir, f"{BACKEND_PREFIX}_{ts}_summary.json")

        if self.frame_logs:
            fnames = list(self.frame_logs[0].keys())
            ideal_rows = [r for r in self.frame_logs if "noisy" not in r["phase"]]
            noisy_rows = [r for r in self.frame_logs if "noisy" in r["phase"]]
            with open(ideal_csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fnames)
                w.writeheader()
                w.writerows(ideal_rows)
            with open(noisy_csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fnames)
                w.writeheader()
                w.writerows(noisy_rows)

        is_rgbd = (
            ("RGBD" in MEGAPOSE_MODEL or "icp" in MEGAPOSE_MODEL.lower())
            if IS_MEGAPOSE
            else True
        )
        summary = {
            "method": BACKEND_DISPLAY,
            "input_modality": "RGB-D" if is_rgbd else "RGB",
            "input_2d_requirement": "2D Bounding Box" if IS_MEGAPOSE else "2D Segmentation Mask",
            "model_free_supported": False if IS_MEGAPOSE else True,
            "native_tracker": False if IS_MEGAPOSE else True,
            "cold_load_time_s": round(self.cold_load_time_s, 3),
            "cold_vram_mb": round(self.cold_vram_mb, 1),
            "peak_gpu_util_pct": round(self._peak_gpu_pct, 1),
            "peak_gpu_process": self._peak_gpu_process,
            "peak_system_vram_mb": round(self._peak_gpu_vram_mb, 1),
            "phase1_init_failures": list(self.phase1_failed_ids),
            "phase1_init_failure_count": len(self.phase1_failed_ids),
            "phase1_noisy_init_failures": list(self.phase1_noisy_failed_ids),
            "phase1_noisy_init_failure_count": len(self.phase1_noisy_failed_ids),
            "phase4_reid_failures": list(self.phase4_reid_failed_ids),
            "phase4_reid_failure_count": len(self.phase4_reid_failed_ids),
            "phase4_wrong_ids": list(self.phase4_wrong_id_ids),
            "phase4_wrong_id_count": len(self.phase4_wrong_id_ids),
            "phase4_noisy_reid_failures": list(self.phase4_noisy_reid_failed_ids),
            "phase4_noisy_reid_failure_count": len(self.phase4_noisy_reid_failed_ids),
            "phase4_noisy_wrong_ids": list(self.phase4_noisy_wrong_id_ids),
            "phase4_noisy_wrong_id_count": len(self.phase4_noisy_wrong_id_ids),
            "perturbations": self.perturbation_log,
            "phases": {},
        }
        thin_ids = {"part_hinge", "part_hinge_cover", "part_pcb", "part_pcb_cover"}
        for ph in ("phase1_register", "phase1_noisy_depth", "phase2_track", "phase2_noisy_track", "phase4_reid", "phase4_noisy_reid"):
            rows = [r for r in self.frame_logs if r["phase"] == ph]
            if not rows:
                continue
            trans = [r["trans_err_mm"] for r in rows]
            rots = [r["rot_err_deg"] for r in rows]
            adds = [r["adds_mm"] for r in rows]
            lats = [r["latency_ms"] for r in rows]
            succ = [1.0 if (r["trans_err_mm"] < 15.0 and r["adds_mm"] < 10.0) else 0.0 for r in rows]
            graspable = [1.0 if (r["trans_err_mm"] < 10.0 and r["adds_mm"] < 6.0) else 0.0 for r in rows]
            thin_rows = [r for r in rows if r["part_id"] in thin_ids]
            summary["phases"][ph] = {
                "samples": len(rows),
                "mean_trans_err_mm": round(float(np.mean(trans)), 2),
                "std_trans_err_mm": round(float(np.std(trans)), 2),
                "p95_trans_err_mm": round(float(np.percentile(trans, 95)), 2),
                "max_trans_err_mm": round(float(np.max(trans)), 2),
                "mean_rot_err_deg": round(float(np.mean(rots)), 2),
                "mean_adds_mm": round(float(np.mean(adds)), 2),
                "std_adds_mm": round(float(np.std(adds)), 2),
                "p95_adds_mm": round(float(np.percentile(adds, 95)), 2),
                "mean_latency_ms": round(float(np.mean(lats)), 2),
                "peak_vram_mb": round(float(max(r["vram_mb"] for r in rows)), 1),
                "success_rate_pct": round(100.0 * float(np.mean(succ)), 1),
                "graspable_rate_pct": round(100.0 * float(np.mean(graspable)), 1),
                "thin_parts_mean_adds_mm": round(float(np.mean([r["adds_mm"] for r in thin_rows])), 2) if thin_rows else None,
            }

        # Scalability estimate (1 vs 4 vs 10 parts) from Phase 1 mean registration latency
        p1 = summary["phases"].get("phase1_register")
        if p1:
            per_part_ms = p1["mean_latency_ms"]
            summary["scalability_ms"] = {
                "1_part": round(per_part_ms, 1),
                "4_parts": round(per_part_ms * 4.0, 1),
                "10_parts": round(per_part_ms * 10.0, 1),
            }

        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        self.get_logger().info(f"Benchmark saved:\n  Ideal CSV : {ideal_csv_path}\n  Noisy CSV : {noisy_csv_path}\n  JSON      : {json_path}")
        self.get_logger().info(f"Summary:\n{json.dumps(summary, indent=2)}")
        return summary

    def randomize_initial_layout(self, respawn_ids=None, seed=None, target_init_occ=None, target_reid_occ=None):
        """Randomly place all 10 parts within metric tabletop bounds with guaranteed non-overlapping clearance."""
        respawn_ids = set(respawn_ids or [])
        rng = random.Random(seed)
        active_items = [item for item in self.manifest if item.get("active_initial", True)]

        # Lift existing parts to distinct heights first so no two trimeshes overlap during rearrangement
        for idx, item in enumerate(active_items):
            pid = item["id"]
            if pid not in respawn_ids:
                cur = self.gt_poses.get(pid)
                cx = float(cur[0, 3]) if cur is not None else float(item["x"])
                cy = float(cur[1, 3]) if cur is not None else float(item["y"])
                self._gz_set_pose(pid, cx, cy, 1.25 + idx * 0.10, 0.0)

        self.gt_poses.clear()
        self.part_slot.clear()
        self.est_centered.clear()
        self.est_bottom.clear()
        self.part_rgba_override.clear()
        self.frame_logs.clear()
        self.phase1_failed_ids = []
        self.phase1_noisy_failed_ids = []
        self.phase4_reid_failed_ids = []
        self.phase4_noisy_reid_failed_ids = []
        self.phase4_wrong_id_ids = []
        self.phase4_noisy_wrong_id_ids = []

        # Precompute OBSERVE_8 camera projection to guarantee every part's entire 3D bbox is inside FOV
        T_cam_w_obs = np.linalg.inv(self.kin.fk_cam_opt(POSES["OBSERVE_8"]))
        W_img, H_img = 640.0, 480.0
        fx_obs = W_img / (2.0 * math.tan(1.2 / 2.0))
        fy_obs = fx_obs
        cx_obs, cy_obs = W_img * 0.5, H_img * 0.5

        def _entire_part_in_observe_fov(rx: float, ry: float, ryaw: float, ext, margin_px: float = 28.0) -> bool:
            hx, hy, hz = float(ext[0]) * 0.5, float(ext[1]) * 0.5, float(ext[2])
            corners_local = np.array([
                [-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0],
                [-hx, -hy, hz],  [hx, -hy, hz],  [hx, hy, hz],  [-hx, hy, hz],
            ], dtype=np.float64)
            Rz = R.from_euler("z", math.radians(ryaw)).as_matrix()
            corners_w = (Rz @ corners_local.T).T + np.array([rx, ry, 0.800])
            corners_h = np.hstack([corners_w, np.ones((8, 1))])
            pts_c = (T_cam_w_obs @ corners_h.T).T
            if np.any(pts_c[:, 2] <= 0.1):
                return False
            u = fx_obs * (pts_c[:, 0] / pts_c[:, 2]) + cx_obs
            v = fy_obs * (pts_c[:, 1] / pts_c[:, 2]) + cy_obs
            return bool(
                np.all((u >= margin_px) & (u <= W_img - margin_px))
                and np.all((v >= margin_px) & (v <= H_img - margin_px))
            )

        # Sort largest footprint first for reliable Poisson-disc / rejection sampling
        def _radius(it):
            ext = it.get("extents", [0.08, 0.08, 0.04])
            return 0.5 * math.hypot(float(ext[0]), float(ext[1]))

        ordered_items = sorted(active_items, key=_radius, reverse=True)
        placed = []  # list of (item, rx, ry, ryaw, radius)
        X_MIN, X_MAX = 0.64, 1.08
        Y_MIN, Y_MAX = -0.38, 0.40

        for item in ordered_items:
            r_i = _radius(item)
            ext = item.get("extents", [0.08, 0.08, 0.04])
            # All 10 parts placed freely anywhere on the table (occluder adapts to guarantee >25% occlusion anywhere)
            x_lo = X_MIN
            chosen = None
            for gap in (0.042, 0.030, 0.018):
                for _ in range(1000):
                    rx = rng.uniform(x_lo, X_MAX)
                    ry = rng.uniform(Y_MIN, Y_MAX)
                    ryaw = rng.uniform(-180.0, 180.0)
                    if not _entire_part_in_observe_fov(rx, ry, ryaw, ext, margin_px=15.0):
                        continue
                    if all(math.hypot(rx - px, ry - py) >= (r_i + pr + gap) for _, px, py, _, pr in placed):
                        chosen = (rx, ry, ryaw)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                # Max-clearance fallback inside FOV (never blindly drop onto occupied slot)
                best_min_clr = -1e9
                for _ in range(800):
                    rx = rng.uniform(x_lo, X_MAX)
                    ry = rng.uniform(Y_MIN, Y_MAX)
                    ryaw = rng.uniform(-180.0, 180.0)
                    if not _entire_part_in_observe_fov(rx, ry, ryaw, ext, margin_px=12.0):
                        continue
                    clr = min((math.hypot(rx - px, ry - py) - (r_i + pr) for _, px, py, _, pr in placed), default=1.0)
                    if clr > best_min_clr:
                        best_min_clr = clr
                        chosen = (rx, ry, ryaw)
                if chosen is None:
                    chosen = (float(item["x"]), float(item["y"]), rng.uniform(-180.0, 180.0))
            placed.append((item, chosen[0], chosen[1], chosen[2], r_i))

        # Assign dynamic row (0=front 5, 1=back 5) and col (0..4 by Y) from sampled metric positions
        by_x = sorted(placed, key=lambda p: p[1])
        back_ids = {p[0]["id"] for p in by_x[len(by_x) // 2 :]}
        by_y = sorted(placed, key=lambda p: p[2], reverse=True)
        col_map = {p[0]["id"]: min(4, (idx * 5) // len(by_y)) for idx, p in enumerate(by_y)}

        for item, rx, ry, ryaw, _ in placed:
            pid = item["id"]
            if pid in respawn_ids:
                sdf_p = os.path.join(self.pkg_share, "models", pid, "model.sdf")
                self._gz_spawn_sdf(sdf_p, pid, rx, ry, 0.801, ryaw)
            else:
                self._gz_set_pose(pid, rx, ry, 0.801, ryaw)

            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R.from_euler("z", math.radians(ryaw)).as_matrix()
            T[:3, 3] = [rx, ry, 0.800]
            self.gt_poses[pid] = T
            self.part_slot[pid] = (1 if pid in back_ids else 0, col_map[pid])
            self.est_bottom[pid] = T.copy()
            self.part_status[pid] = "INIT"
            self.dashboard.update_part(pid, status="INIT", event="—", metrics="—")

        # Spawn initial partial occluder in front of designated part (1 unique part per run across 10 runs)
        if target_init_occ and target_init_occ in self.gt_poses:
            occ_cands = [target_init_occ]
        else:
            occ_cands = [pid for pid in self.gt_poses if self.part_slot[pid][0] == 1]
        chosen_occ, chosen_occ_frac, chosen_box_size = self._place_occluder_for_part(occ_cands, rng)
        self.initial_occluded_pid = chosen_occ
        self.dashboard.update_part(self.initial_occluded_pid, status="INIT", event=f"OCCLUDED ({chosen_occ_frac*100:.0f}%)", metrics="—")
        self.get_logger().info(
            f"[Init] Spawned initial occluder_box in front of {self.initial_occluded_pid} "
            f"(predicted OBSERVE_8 FOV occlusion: {chosen_occ_frac*100:.1f}%, box={chosen_box_size})"
        )
        time.sleep(0.8)

    def reset_table_for_next_run(self, seed=None, target_init_occ=None, target_reid_occ=None):
        """Reset Gazebo tabletop models, ground truth, and UI, then randomize initial layout."""
        self.get_logger().info("[Reset] Restoring & randomizing Gazebo tabletop layout for next run...")
        p = self.perturbation_log
        self._gz_remove_model("occluder_box")
        self.occluder_obb = None
        if p.get("recolored_part"):
            self._gz_remove_model(p["recolored_part"])

        respawn_ids = {
            pid for pid in (p.get("replaced_part"), p.get("recolored_part"))
            if pid and pid in self.parts_by_id
        }

        for item in self.manifest:
            if not item.get("active_initial", True):
                self.dashboard.update_part(item["id"], fov="OUT", status="STANDBY", event="New Replacement Part", metrics="—")

        self.randomize_initial_layout(
            respawn_ids=respawn_ids,
            seed=seed,
            target_init_occ=target_init_occ,
            target_reid_occ=target_reid_occ,
        )

    def run_experiment(self):
        if not self.wait_for_ready() or not self.start_foundationpose_server():
            return
        num_runs = int(
            os.environ.get(
                "MEGAPOSE_NUM_RUNS",
                os.environ.get("FOUNDATIONPOSE_NUM_RUNS", os.environ.get("NUM_RUNS", "1")),
            )
        )
        all_summaries = []
        self.dashboard.set_footer(
            f"Cold Load: {self.cold_load_time_s:.2f}s  |  Base VRAM: {self.cold_vram_mb:.0f} MB  |  GPU: RTX 2070 SUPER  |  Planned Runs: {num_runs}"
        )
        all_active_pids = [item["id"] for item in self.manifest if item.get("active_initial", True)]
        free_random = os.environ.get("FOUNDATIONPOSE_RANDOM_SEED", "0") == "1"
        try:
          for run_idx in range(1, num_runs + 1):
            run_tag = f"[Run {run_idx}/{num_runs}] " if num_runs > 1 else ""
            if free_random:
                init_seed = None
                pert_seed = None
                noise_seed = None
                pair_occ = random.sample(all_active_pids, 2)
                target_init_occ, target_reid_occ = pair_occ[0], pair_occ[1]
            else:
                init_seed = 1000 + run_idx
                pert_seed = 2000 + run_idx
                noise_seed = 123 + run_idx
                # Round-robin occlusion schedule: every part is occluded exactly once in Init and once in Phase 3 Re-ID
                target_init_occ = all_active_pids[(run_idx - 1) % len(all_active_pids)]
                target_reid_occ = all_active_pids[run_idx % len(all_active_pids)]
            if run_idx == 1:
                self.randomize_initial_layout(
                    seed=init_seed,
                    target_init_occ=target_init_occ,
                    target_reid_occ=target_reid_occ,
                )
            else:
                self.send_trajectory("HOME", POSES["HOME"], duration_sec=2.5, wait=True)
                self.reset_table_for_next_run(
                    seed=init_seed,
                    target_init_occ=target_init_occ,
                    target_reid_occ=target_reid_occ,
                )

            # --- PHASE 1a (IDEAL): Initial Registration at OBSERVE_8 (Clean RGB-D + Real PointCloud) ---
            self._noisy_tracking_mode = False
            self._current_process_label = f"{run_tag}[IDEAL] Phase 1a: Clean Registration"
            self.dashboard.set_phase(
                f"{run_tag}[IDEAL / CLEAN RGB-D] Phase 1a / 4 — Clean 6D Registration (OBSERVE_8)",
                f"Using IDEAL camera RGB-D (Real PointCloud in RViz2) for initial {BACKEND_DISPLAY} 6D registration on all 10 tabletop parts.",
            )
            self.get_logger().info(f"=== PHASE 1a [IDEAL]: Clean {BACKEND_DISPLAY} Registration (10 Parts) ===")
            self.send_trajectory("OBSERVE_8", POSES["OBSERVE_8"], duration_sec=3.5, wait=True)
            time.sleep(0.5)
            rgb, depth, K, q = self._capture_rgbd()
            T_w_cam = self.kin.fk_cam_opt(q)
            masks = self._segment_known_parts_hsv(rgb, depth, K, T_w_cam)
            self.get_logger().info(f"[Phase 1a IDEAL] Segmented {len(masks)}/10 parts.")
            resp = fp_rpc({"cmd": "estimate", "rgb": rgb, "depth": depth, "K": K, "masks": masks, "iteration": 5}, timeout=240.0)
            for pid, res in resp["results"].items():
                self.part_status[pid] = "TRACKED"
                self._record_metrics("phase1_register", pid, res, T_w_cam, depth, K)
            self.phase1_failed_ids = [pid for pid in self.gt_poses if pid not in resp["results"]]
            for pid in self.phase1_failed_ids:
                self.part_status[pid] = "INIT FAILED"
                self.dashboard.update_part(pid, status="INIT FAILED", metrics="Phase 1 Init Failed")
                self.get_logger().warning(f"[Phase 1a IDEAL] Initial tracking/registration FAILED for {pid}")
            self._publish_viz_and_tf()

            # --- PHASE 2a (IDEAL): Clean-Depth Symmetric Table Sweep (Real PointCloud in RViz2) ---
            self._current_process_label = f"{run_tag}[IDEAL] Phase 2a: Clean Sweep"
            self.dashboard.set_phase(
                f"{run_tag}[IDEAL / CLEAN RGB-D] Phase 2a / 4 — Clean Symmetric Tracking Sweep",
                f"Sweeping UR10e across the table midline using CLEAN camera depth (Real PointCloud2 in RViz2) and {BACKEND_DISPLAY} tracking.",
            )
            self.get_logger().info("=== PHASE 2a [IDEAL]: Clean-Depth Symmetric Sweep (Real PointCloud) ===")
            sweep_fut = self.send_multi_trajectory("SYMMETRIC_SWEEP", SWEEP_ARC, sec_per_wp=2.2)
            self._track_while_moving(sweep_fut, "phase2_track", apply_noise=False)
            saved_clean_p2_cen = {k: v.copy() for k, v in self.est_centered.items()}
            saved_clean_p2_bot = {k: v.copy() for k, v in self.est_bottom.items()}
            saved_clean_status = dict(self.part_status)

            # --- PHASE 1b (NOISY): Activate Noisy PointCloud & Re-Register FROM SCRATCH (4mm + 15% Dropout) ---
            self._noise_rng = np.random.default_rng(noise_seed)
            self._noisy_tracking_mode = True
            self.est_centered.clear()
            self.est_bottom = {pid: T.copy() for pid, T in self.gt_poses.items()}
            for pid in self.gt_poses:
                self.part_status[pid] = "NOISY INIT"
                self.dashboard.update_part(pid, status="NOISY INIT", metrics="Re-registering (Noisy)...")
            self._publish_viz_and_tf()

            self._current_process_label = f"{run_tag}[NOISY] Phase 1b: Noisy Registration"
            self.dashboard.set_phase(
                f"{run_tag}[NOISY RGB-D: 4mm + 15% Dropout] Phase 1b / 4 — Noisy Registration (From Scratch)",
                f"Switched RViz2 to NOISY PointCloud2 (4mm Gaussian + 15% depth dropout). Running {BACKEND_DISPLAY} 6D registration from scratch.",
            )
            self.get_logger().info("=== PHASE 1b [NOISY]: Noisy-Depth Registration From Scratch (4mm + 15%) ===")
            time.sleep(0.4)
            rgb_n, depth_n, K_n, q_n = self._capture_rgbd()
            T_w_cam_n = self.kin.fk_cam_opt(q_n)
            noisy_depth = self._add_depth_noise(depth_n, self._noise_rng)
            self._publish_noisy_pointcloud(rgb_n, noisy_depth, K_n)
            masks_n = self._segment_known_parts_hsv(rgb_n, depth_n, K_n, T_w_cam_n)
            noisy_resp = fp_rpc({"cmd": "estimate", "rgb": rgb_n, "depth": noisy_depth, "K": K_n, "masks": masks_n, "iteration": 5}, timeout=240.0)
            for pid, res in noisy_resp["results"].items():
                self.part_status[pid] = "NOISY TRACKED"
                self._record_metrics("phase1_noisy_depth", pid, res, T_w_cam_n, depth_n, K_n)
            self.phase1_noisy_failed_ids = [pid for pid in self.gt_poses if pid not in noisy_resp["results"]]
            for pid in self.phase1_noisy_failed_ids:
                self.part_status[pid] = "NOISY INIT FAIL"
                self.dashboard.update_part(pid, status="NOISY INIT FAIL", metrics="Noisy Init Failed")
            self._publish_viz_and_tf()

            # --- PHASE 2b (NOISY): Noisy-Depth Symmetric Table Sweep (seeded directly from Phase 1b Noisy poses!) ---
            self._current_process_label = f"{run_tag}[NOISY] Phase 2b: Noisy Sweep"
            self.dashboard.set_phase(
                f"{run_tag}[NOISY RGB-D: 4mm + 15% Dropout] Phase 2b / 4 — Noisy Symmetric Tracking Sweep",
                f"Sweeping UR10e across the table midline seeded from NOISY Phase 1b 6DoF poses with live NOISY PointCloud2 in RViz2.",
            )
            self.get_logger().info("=== PHASE 2b [NOISY]: Noisy-Depth Symmetric Sweep (Noisy PointCloud) ===")
            noisy_sweep_fut = self.send_multi_trajectory("NOISY_SWEEP", SWEEP_ARC, sec_per_wp=2.2)
            self._track_while_moving(noisy_sweep_fut, "phase2_noisy_track", apply_noise=True)
            saved_noisy_p2_cen = {k: v.copy() for k, v in self.est_centered.items()}

            # Restore Clean PointCloud & pause tracking before transiting to HOME
            self._noisy_tracking_mode = False
            self.est_centered = saved_clean_p2_cen
            self.est_bottom = saved_clean_p2_bot
            self.part_status = saved_clean_status
            self._publish_viz_and_tf()

            # --- PHASE 3: Transit to HOME (Tracking OFF during transit!) + 10-Part Shuffle ---
            for pid in list(self.gt_poses.keys()):
                if self.part_status.get(pid) != "INIT FAILED":
                    self.part_status[pid] = "PAUSED (BLIND)"
                    self.dashboard.update_part(pid, status="PAUSED (BLIND)")
            self._publish_viz_and_tf()
            self._current_process_label = f"{run_tag}Phase 3: Transit to HOME (Tracking OFF)"
            self.dashboard.set_phase(
                f"{run_tag}Phase 3 / 4 — Moving to HOME (Tracking OFF) & Blind Table Shuffle",
                "Tracking paused during pose-to-pose transit to HOME, then applying 10-part perturbations: swap 4 parts, shift 2 +2cm, recolor 1 white, rotate 1 +55 deg, and move occlusion.",
            )
            self.get_logger().info("=== PHASE 3: Moving HOME (Tracking OFF) + 10-Part Perturbations ===")
            self.send_trajectory("HOME", POSES["HOME"], duration_sec=3.5, wait=True)
            self._current_process_label = f"{run_tag}Phase 3: HOME Shuffle"
            if LEGACY_REID_MODE:
                self.apply_legacy_perturbations(seed=pert_seed, target_reid_occ=target_reid_occ, run_idx=run_idx)
            else:
                self.apply_randomized_perturbations(seed=pert_seed, target_reid_occ=target_reid_occ)

            # Update dashboard with exact applied perturbations
            p = self.perturbation_log
            if LEGACY_REID_MODE:
                for pid in self.gt_poses:
                    tags = []
                    if pid in p.get("swapped_parts", []):
                        tags.append("Swapped")
                    if pid in p.get("shifted_parts", []):
                        tags.append("Shifted")
                    if pid == p.get("rotated_part"):
                        tags.append(f"Rot +{p.get('rotated_deg', 55.0):.0f}°")
                    if pid == p.get("recolored_part"):
                        tags.append("White")
                    if pid == p.get("occluded_part"):
                        tags.append(f"Occ {p['reid_occlusion_pct']:.0f}%")
                    self.dashboard.update_part(pid, event=" + ".join(tags) if tags else "—")
            else:
                rots = p.get("rotations_deg", {})
                for pid in self.gt_poses:
                    dyaw = rots.get(pid, 0.0)
                    tags = [f"Shuffled ({dyaw:+.0f}°)"]
                    if pid == p.get("recolored_part"):
                        tags.append("White")
                    if pid == p.get("occluded_part"):
                        tags.append(f"Occ {p['reid_occlusion_pct']:.0f}%")
                    self.dashboard.update_part(pid, event=" + ".join(tags))

            # --- PHASE 4a (IDEAL): Return to OBSERVE_8 -> Fast 6D Pose Recovery (Ideal RGB-D) ---
            self._noisy_tracking_mode = False
            self._current_process_label = f"{run_tag}[IDEAL] Phase 4a: Clean Re-ID"
            self.dashboard.set_phase(
                f"{run_tag}[IDEAL / CLEAN RGB-D] Phase 4a / 4 — Fast 6D Pose Recovery (Re-ID)",
                "Returning to OBSERVE_8 and recovering 6D poses via fast local refinement (prior yaw + new 3D centroid) after swaps, +2cm shifts, white recolor, >25% occlusion & +30 deg rotation.",
            )
            self.get_logger().info("=== PHASE 4a [IDEAL]: Returning to OBSERVE_8 -> Clean Fast 6D Re-ID ===")
            self.send_trajectory("OBSERVE_8", POSES["OBSERVE_8"], duration_sec=3.5, wait=True)
            time.sleep(0.6)
            rgb4, depth4, K4, q4 = self._capture_rgbd()
            T_w_cam4 = self.kin.fk_cam_opt(q4)
            T_cam_w4 = np.linalg.inv(T_w_cam4)

            if LEGACY_REID_MODE:
                blobs4 = self._segment_color_agnostic_blobs(rgb4, depth4, K4, T_w_cam4, list(self.gt_poses.keys()))
                self.get_logger().info(f"[Phase 4a LEGACY IDEAL] Segmented {len(blobs4)} color-agnostic blobs -> blind Re-ID.")
                known_last_cam_clean = {pid: (T_cam_w4 @ T_cen) for pid, T_cen in saved_clean_p2_cen.items()}
                reid_resp = fp_rpc({
                    "cmd": "reid_and_register",
                    "rgb": rgb4,
                    "depth": depth4,
                    "K": K4,
                    "blobs": blobs4,
                    "known_last_cam_poses": known_last_cam_clean,
                    "new_part_candidates": [],
                }, timeout=600.0)
            else:
                masks4 = self._segment_known_parts_hsv(rgb4, depth4, K4, T_w_cam4)
                self.get_logger().info(f"[Phase 4a IDEAL] Segmented {len(masks4)}/10 tabletop parts for Pose Recovery.")

                # Build camera-frame 3D centroid of each segmented part mask (pure depth, no GT leak)
                H4, W4 = depth4.shape
                u4, v4 = np.meshgrid(np.arange(W4), np.arange(H4))
                valid4 = np.isfinite(depth4) & (depth4 > 0.15) & (depth4 < 2.5)
                zc4 = np.where(valid4, depth4, 0.0)
                xc4 = (u4 - K4[0, 2]) * zc4 / K4[0, 0]
                yc4 = (v4 - K4[1, 2]) * zc4 / K4[1, 1]
                pts_cam4 = np.stack([xc4, yc4, zc4], axis=-1)

                # Add a controlled random 1-2 cm tabletop XY offset (simulating imperfect detector centroid)
                # to test BOTH translation alignment AND ±15..30 deg rotation refinement in Phase 4!
                rng_p4 = random.Random(None if free_random else (3000 + run_idx))
                seed_xy_offsets = {}
                for pid in masks4:
                    axis = rng_p4.choice([0, 1])  # world X or Y
                    mag = rng_p4.choice([-1.0, 1.0]) * rng_p4.uniform(0.010, 0.020)
                    off_w = np.zeros(3, dtype=np.float64)
                    off_w[axis] = mag
                    seed_xy_offsets[pid] = off_w

                cam_preds_clean = {}
                for pid, T_cen in saved_clean_p2_cen.items():
                    if pid not in masks4:
                        continue
                    m = masks4[pid] & valid4
                    if int(np.sum(m)) < 30:
                        continue
                    c_cam = np.median(pts_cam4[m], axis=0)
                    c_w = (T_w_cam4[:3, :3] @ c_cam) + T_w_cam4[:3, 3] + seed_xy_offsets[pid]
                    c_cam_off = (T_cam_w4[:3, :3] @ c_w) + T_cam_w4[:3, 3]
                    T_seed = (T_cam_w4 @ T_cen).copy()
                    T_seed[:3, 3] = c_cam_off
                    cam_preds_clean[pid] = T_seed

                reid_resp = fp_rpc({
                    "cmd": "track_step",
                    "rgb": rgb4,
                    "depth": depth4,
                    "K": K4,
                    "cam_pred_poses": cam_preds_clean,
                    "iteration": 5,
                })
            self.est_centered.clear()
            self.phase4_wrong_id_ids = []
            reid_results = reid_resp.get("results", {})
            if "error" in reid_resp:
                self.get_logger().error(f"[Phase 4a IDEAL] Server error: {reid_resp['error']}")
            for pid, res in reid_results.items():
                self.part_status[pid] = "RE-IDENTIFIED"
                self._record_metrics("phase4_reid", pid, res, T_w_cam4, depth4, K4)
                if self.part_status.get(pid) == "DIVERGED":
                    self.phase4_wrong_id_ids.append(pid)
            self._publish_viz_and_tf()

            self.phase4_reid_failed_ids = []
            for pid in list(self.gt_poses.keys()):
                if pid in self.phase1_failed_ids:
                    self.part_status[pid] = "INIT FAILED"
                    self.dashboard.update_part(pid, status="INIT FAILED")
                elif pid not in reid_results:
                    self.phase4_reid_failed_ids.append(pid)
                    self.part_status[pid] = "RE-ID FAILED"
                    self.dashboard.update_part(pid, status="RE-ID FAILED")
            time.sleep(1.2)

            # --- PHASE 4b (NOISY): Fast 6D Pose Recovery from Noisy prior poses (4mm + 15% Dropout) ---
            self._noisy_tracking_mode = True
            noisy_depth4 = self._add_depth_noise(depth4, self._noise_rng)
            self._publish_noisy_pointcloud(rgb4, noisy_depth4, K4)
            self.est_centered.clear()
            self._publish_viz_and_tf()
            for pid in self.gt_poses:
                if pid in self.phase1_noisy_failed_ids:
                    self.part_status[pid] = "NOISY INIT FAIL"
                    self.dashboard.update_part(pid, status="NOISY INIT FAIL")
                else:
                    self.part_status[pid] = "NOISY INIT"
                    self.dashboard.update_part(pid, status="NOISY INIT")

            self._current_process_label = f"{run_tag}[NOISY] Phase 4b: Noisy Re-ID"
            self.dashboard.set_phase(
                f"{run_tag}[NOISY RGB-D: 4mm + 15% Dropout] Phase 4b / 4 — Noisy Fast 6D Re-ID",
                "Switched RViz2 to NOISY PointCloud2. Running fast local 6D pose recovery from NOISY prior poses on 4mm+15% noisy depth.",
            )
            self.get_logger().info("=== PHASE 4b [NOISY]: Noisy Fast 6D Re-ID (4mm + 15% Dropout) ===")
            if LEGACY_REID_MODE:
                blobs4n = self._segment_color_agnostic_blobs(rgb4, noisy_depth4, K4, T_w_cam4, list(self.gt_poses.keys()))
                self.get_logger().info(f"[Phase 4b LEGACY NOISY] Segmented {len(blobs4n)} color-agnostic blobs -> blind Re-ID.")
                known_last_cam_noisy = {pid: (T_cam_w4 @ T_cen) for pid, T_cen in saved_noisy_p2_cen.items()}
                noisy_reid_resp = fp_rpc({
                    "cmd": "reid_and_register",
                    "rgb": rgb4,
                    "depth": noisy_depth4,
                    "K": K4,
                    "blobs": blobs4n,
                    "known_last_cam_poses": known_last_cam_noisy,
                    "new_part_candidates": [],
                }, timeout=600.0)
            else:
                valid4n = np.isfinite(noisy_depth4) & (noisy_depth4 > 0.15) & (noisy_depth4 < 2.5)
                zc4n = np.where(valid4n, noisy_depth4, 0.0)
                xc4n = (u4 - K4[0, 2]) * zc4n / K4[0, 0]
                yc4n = (v4 - K4[1, 2]) * zc4n / K4[1, 1]
                pts_cam4n = np.stack([xc4n, yc4n, zc4n], axis=-1)

                cam_preds_noisy = {}
                for pid, T_cen in saved_noisy_p2_cen.items():
                    if pid not in masks4:
                        continue
                    m = masks4[pid] & valid4n
                    if int(np.sum(m)) < 30:
                        continue
                    c_cam = np.median(pts_cam4n[m], axis=0)
                    c_w = (T_w_cam4[:3, :3] @ c_cam) + T_w_cam4[:3, 3] + seed_xy_offsets[pid]
                    c_cam_off = (T_cam_w4[:3, :3] @ c_w) + T_cam_w4[:3, 3]
                    T_seed = (T_cam_w4 @ T_cen).copy()
                    T_seed[:3, 3] = c_cam_off
                    cam_preds_noisy[pid] = T_seed

                noisy_reid_resp = fp_rpc({
                    "cmd": "track_step",
                    "rgb": rgb4,
                    "depth": noisy_depth4,
                    "K": K4,
                    "cam_pred_poses": cam_preds_noisy,
                    "iteration": 5,
                })
            self.phase4_noisy_wrong_id_ids = []
            noisy_reid_results = noisy_reid_resp.get("results", {})
            if "error" in noisy_reid_resp:
                self.get_logger().error(f"[Phase 4b NOISY] Server error: {noisy_reid_resp['error']}")
            for pid, res in noisy_reid_results.items():
                self.part_status[pid] = "NOISY RE-ID"
                self._record_metrics("phase4_noisy_reid", pid, res, T_w_cam4, depth4, K4)
                if self.part_status.get(pid) == "NOISY DIVERGED":
                    self.phase4_noisy_wrong_id_ids.append(pid)
            self._publish_viz_and_tf()

            self.phase4_noisy_reid_failed_ids = []
            for pid in list(self.gt_poses.keys()):
                if pid in self.phase1_noisy_failed_ids:
                    self.part_status[pid] = "NOISY INIT FAIL"
                    self.dashboard.update_part(pid, status="NOISY INIT FAIL")
                elif pid not in noisy_reid_results:
                    self.phase4_noisy_reid_failed_ids.append(pid)
                    self.part_status[pid] = "NOISY RE-ID FAIL"
                    self.dashboard.update_part(pid, status="NOISY RE-ID FAIL")
            self._noisy_tracking_mode = False

            self._current_process_label = f"{run_tag}Done"
            run_summary = self.save_benchmark_logs()
            all_summaries.append(run_summary)
            true_reid_cnt = len(reid_results) - len(self.phase4_wrong_id_ids)
            n_true_reid_cnt = len(noisy_reid_results) - len(self.phase4_noisy_wrong_id_ids)
            init_ok_cnt = len(self.gt_poses) - len(self.phase1_failed_ids)
            n_init_ok_cnt = len(self.gt_poses) - len(self.phase1_noisy_failed_ids)
            self.dashboard.set_footer(
                f"{run_tag}Ideal Re-ID: {true_reid_cnt}/{init_ok_cnt} (Diverged: {len(self.phase4_wrong_id_ids)})  |  Noisy Re-ID: {n_true_reid_cnt}/{n_init_ok_cnt} (Diverged: {len(self.phase4_noisy_wrong_id_ids)})  |  Max GPU: {self._peak_gpu_pct:.0f}%"
            )

          if num_runs > 1 and all_summaries:
              agg = {
                  "method": BACKEND_DISPLAY,
                  "num_runs": len(all_summaries),
                  "total_phase1_init_failures": int(sum(s.get("phase1_init_failure_count", 0) for s in all_summaries)),
                  "total_phase1_noisy_init_failures": int(sum(s.get("phase1_noisy_init_failure_count", 0) for s in all_summaries)),
                  "total_phase4_reid_failures": int(sum(s.get("phase4_reid_failure_count", 0) for s in all_summaries)),
                  "total_phase4_wrong_ids": int(sum(s.get("phase4_wrong_id_count", 0) for s in all_summaries)),
                  "total_phase4_noisy_reid_failures": int(sum(s.get("phase4_noisy_reid_failure_count", 0) for s in all_summaries)),
                  "total_phase4_noisy_wrong_ids": int(sum(s.get("phase4_noisy_wrong_id_count", 0) for s in all_summaries)),
                  "phases": {},
              }
              for ph in ("phase1_register", "phase1_noisy_depth", "phase2_track", "phase2_noisy_track", "phase4_reid", "phase4_noisy_reid"):
                  ph_list = [s["phases"][ph] for s in all_summaries if ph in s["phases"]]
                  if not ph_list:
                      continue
                  agg["phases"][ph] = {
                      "mean_trans_err_mm": round(float(np.mean([p["mean_trans_err_mm"] for p in ph_list])), 2),
                      "std_trans_err_mm": round(float(np.std([p["mean_trans_err_mm"] for p in ph_list])), 2),
                      "mean_adds_mm": round(float(np.mean([p["mean_adds_mm"] for p in ph_list])), 2),
                      "mean_rot_err_deg": round(float(np.mean([p["mean_rot_err_deg"] for p in ph_list])), 2),
                      "mean_latency_ms": round(float(np.mean([p["mean_latency_ms"] for p in ph_list])), 2),
                      "mean_success_rate_pct": round(float(np.mean([p["success_rate_pct"] for p in ph_list])), 1),
                      "mean_graspable_rate_pct": round(float(np.mean([p["graspable_rate_pct"] for p in ph_list])), 1),
                      "thin_parts_mean_adds_mm": round(float(np.mean([p["thin_parts_mean_adds_mm"] for p in ph_list if p.get("thin_parts_mean_adds_mm") is not None])), 2),
                  }
              agg_path = os.path.join(BENCHMARK_LOG_DIR, f"{BACKEND_PREFIX}_aggregate_{num_runs}runs.json")
              with open(agg_path, "w") as f:
                  json.dump(agg, f, indent=2)
              self.get_logger().info(f"Saved {num_runs}-run aggregate to {agg_path}:\n{json.dumps(agg, indent=2)}")

          self._current_process_label = "Idle (All Runs Complete)"
          self.dashboard.set_phase(
              f"All {num_runs} Experiment Run(s) Complete",
              "Benchmark CSV/JSON logs and multi-run aggregate statistics have been saved to benchmark_logs/.",
          )
          self.get_logger().info("Experiment complete! Holding RViz visualization (Ctrl+C to exit).")
          while rclpy.ok():
              rclpy.spin_once(self, timeout_sec=0.2)
        finally:
            self._gpu_stop = True
            self.dashboard.close()
            self.stop_foundationpose_server()


def main(args=None):
    rclpy.init(args=args)
    node = TrackingReidExperimentNode()
    try:
        node.run_experiment()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_foundationpose_server()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
