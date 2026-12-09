#!/usr/bin/env python3
"""
ROS 2 CAD-less 6D Pose Estimation Experiment (Task 1: SAM 2.1 + FoundationPose Model-Free).

Evaluates 3 progressively abstract test sets (5 objects each, ZERO CAD files given to estimator):
  - Test 1: 5 existing RENEE & Masterly industrial parts (evaluated CAD-less)
  - Test 2: 5 unusual non-COCO mechanical shapes with out-of-distribution colors
  - Test 3: 5 purely abstract procedural shapes, ALL matte monochrome light-grey

Pipeline per test set:
  1. Spawn the 5 objects at randomized non-overlapping in-FOV poses in Gazebo.
  2. Sweep UR10e wrist camera across SWEEP_ARC capturing 16 synchronized RGB-D + FK frames.
  3. Run SAM 2.1 (AutomaticMaskGenerator on Frame 0 + VideoPredictor across all 16 frames).
  4. Reconstruct each object's 3D mesh via Open3D TSDF and run FoundationPose.register() from scratch.
  5. Evaluate Trans Err, ADD-S, Rot Err, and Graspable (<10mm & <6mm ADD-S) on the tailored Tk UI + RViz2.
"""

import base64
import csv
import datetime
import json
import math
import os
import pickle
import queue
import random
import socket
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point, TransformStamped
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import ColorRGBA
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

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
    "OBSERVE_8": [-1.3151, -1.9066, 1.4085, -0.7803, -0.9330, -0.9358],
}

SWEEP_ARC = [
    [-1.0511, -2.0771, 1.5674, -1.1829, -0.9601,  0.2104],
    [-0.5893, -2.1747, 1.6861, -1.5918, -1.2551,  1.0642],
    [ 0.0536, -2.0870, 1.6721, -1.7383, -1.7996,  1.9029],
    [ 0.5424, -1.8812, 1.5181, -1.5217, -2.1993,  2.6370],
    [ 0.0536, -2.0870, 1.6721, -1.7383, -1.7996,  1.9029],
    [-0.5893, -2.1747, 1.6861, -1.5918, -1.2551,  1.0642],
    [-1.0511, -2.0771, 1.5674, -1.1829, -0.9601,  0.2104],
    [-1.3151, -1.9066, 1.4085, -0.7803, -0.9330, -0.9358],
]

FP_PYTHON = "/home/lms/miniforge3/envs/foundationpose/bin/python3"
SRV_HOST = "127.0.0.1"
SRV_PORT = int(os.environ.get("CADLESS_SERVER_PORT", "5556"))
GZ_BIN = "/opt/ros/lyrical/opt/gz_tools_vendor/bin/gz"

TEST_TITLES = {
    1: "Test 1 / 3 — Novel Industrial Parts (RENEE & Masterly, CAD-less)",
    2: "Test 2 / 3 — Unusual Non-COCO Mechanical Shapes & Colors",
    3: "Test 3 / 3 — Purely Abstract Monochrome Procedural Objects",
}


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


def srv_rpc(payload: dict, timeout: float = 180.0) -> dict:
    s = socket.create_connection((SRV_HOST, SRV_PORT), timeout=timeout)
    data = pickle.dumps(payload, protocol=4)
    s.sendall(struct.pack(">I", len(data)) + data)
    buf = bytearray()
    while len(buf) < 4:
        c = s.recv(4 - len(buf))
        if not c:
            raise ConnectionError("Server closed connection")
        buf.extend(c)
    (msg_len,) = struct.unpack(">I", bytes(buf))
    payload_buf = bytearray()
    while len(payload_buf) < msg_len:
        c = s.recv(msg_len - len(payload_buf))
        if not c:
            raise ConnectionError("Server closed during payload")
        payload_buf.extend(c)
    s.close()
    return pickle.loads(bytes(payload_buf))


def load_stl_sample_points(stl_path: str, n_samples: int = 1200) -> np.ndarray:
    with open(stl_path, "rb") as f:
        f.read(80)
        n_tris = struct.unpack("<I", f.read(4))[0]
        raw = f.read(n_tris * 50)
    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.frombuffer(raw, dtype=dt)
    tris = data["v"].astype(np.float64)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / np.maximum(areas.sum(), 1e-12)
    rng = np.random.default_rng(7)
    idx = rng.choice(len(tris), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    return (1.0 - r1) * v0[idx] + r1 * (1.0 - r2) * v1[idx] + r1 * r2 * v2[idx]


def compute_cadless_metrics(est_pts_world: np.ndarray, gt_pts_world: np.ndarray) -> dict:
    """Compare CAD-less reconstructed+registered surface points against hidden Gazebo GT surface."""
    # Use 3D bounding-box center (robust to single-sided camera scan vertex density)
    t_est = 0.5 * (np.min(est_pts_world, axis=0) + np.max(est_pts_world, axis=0))
    t_gt = 0.5 * (np.min(gt_pts_world, axis=0) + np.max(gt_pts_world, axis=0))
    diff = (t_est - t_gt) * 1000.0
    trans_err_mm = float(np.linalg.norm(diff))

    tree_gt = cKDTree(gt_pts_world)
    d_e2g, _ = tree_gt.query(est_pts_world)
    adds_mm = float(np.mean(d_e2g)) * 1000.0

    # Principal-axis alignment error (deg) between reconstructed surface and GT surface
    def _pca_axes(pts):
        centered = pts - np.mean(pts, axis=0)
        cov = np.cov(centered.T)
        vals, vecs = np.linalg.eigh(cov)
        return vecs[:, np.argsort(vals)[::-1]]

    ax_est = _pca_axes(est_pts_world)
    ax_gt = _pca_axes(gt_pts_world)
    cos_main = abs(float(np.clip(np.dot(ax_est[:, 0], ax_gt[:, 0]), -1.0, 1.0)))
    rot_err_deg = float(math.degrees(math.acos(cos_main)))

    return {
        "trans_err_mm": trans_err_mm,
        "adds_mm": adds_mm,
        "rot_err_deg": rot_err_deg,
    }


class CadlessDashboard:
    """Tailored live Tk Monitor matching the approved UI layout."""

    STATE_COLORS = {
        "PENDING": "#475569",
        "SCANNING": "#d97706",
        "SAM2 TRACKED": "#2563eb",
        "RECONSTRUCTING": "#7c3aed",
        "POSE ESTIMATED": "#0d9488",
        "FAILED": "#dc2626",
    }

    GRASP_COLORS = {
        "GRASPABLE": "#059669",
        "NOT GRASPABLE": "#dc2626",
        "PENDING": "#475569",
    }

    def __init__(self, pkg_share: str):
        self.pkg_share = pkg_share
        self._q = queue.Queue()
        self._stop = False
        self._ready = threading.Event()
        self._frame_lock = threading.Lock()
        self._pending_frame = None
        self._playback_frames = []
        self._playback_title = ""
        self._playback_idx = 0
        self._last_playback_t = 0.0
        self._thread = threading.Thread(target=self._run_tk, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=4.0)

    def _run_tk(self):
        try:
            import tkinter as tk
            self.tk = tk
            self.root = tk.Tk()
            self.root.title("SAM 2.1 + FoundationPose (CAD-less) — Live 6D Pose & Graspability Monitor")
            self.root.configure(bg="#0b1220")
            self.root.geometry("1640x760")

            # Elevated Header Bar
            hdr = tk.Frame(self.root, bg="#0f172a", padx=22, pady=12)
            hdr.pack(fill="x", side="top")
            hdr_top = tk.Frame(hdr, bg="#0f172a")
            hdr_top.pack(fill="x")
            tk.Label(
                hdr_top,
                text="CAD-less 6D Pose Estimation  •  SAM 2.1 + FoundationPose Model-Free",
                font=("DejaVu Sans", 14, "bold"), fg="#f8fafc", bg="#0f172a", anchor="w",
            ).pack(side="left")
            tk.Label(
                hdr_top,
                text="ZERO-CAD MODE",
                font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg="#38bdf8", padx=10, pady=3,
            ).pack(side="right")

            self.phase_lbl = tk.Label(
                hdr, text="Initializing workcell...",
                font=("DejaVu Sans", 10, "bold"), fg="#38bdf8", bg="#0f172a", anchor="w",
            )
            self.phase_lbl.pack(fill="x", pady=(4, 1))
            self.sub_lbl = tk.Label(
                hdr, text="Zero CAD files provided. Live SAM 2.1 streaming -> 3D Poisson Reconstruction -> 6D Pose.",
                font=("DejaVu Sans", 9), fg="#94a3b8", bg="#0f172a", anchor="w",
            )
            self.sub_lbl.pack(fill="x")

            tk.Frame(self.root, bg="#1e293b", height=2).pack(fill="x", side="top")

            # Pack elevated Footer BEFORE main body so it is never clipped
            ftr = tk.Frame(self.root, bg="#0f172a", padx=22, pady=10)
            ftr.pack(fill="x", side="bottom")
            tk.Frame(self.root, bg="#1e293b", height=2).pack(fill="x", side="bottom")
            self.footer_lbl = tk.Label(
                ftr, text="Pipeline: Live SAM 2.1 Streaming (FP16) -> Open3D Poisson -> FoundationPose Model-Free",
                font=("DejaVu Sans", 9, "bold"), fg="#38bdf8", bg="#0f172a",
            )
            self.footer_lbl.pack(fill="x")
            self.gpu_lbl = tk.Label(
                ftr, text="GPU: --", font=("DejaVu Sans", 9, "bold"), fg="#facc15", bg="#0f172a",
            )
            self.gpu_lbl.pack(fill="x", pady=(2, 0))

            # Centered Balanced Two-Card Body
            body = tk.Frame(self.root, bg="#0b1220", padx=22, pady=16)
            body.pack(fill="both", expand=True)
            body.grid_columnconfigure(0, weight=5)
            body.grid_columnconfigure(1, weight=5)
            body.grid_rowconfigure(0, weight=1)

            # LEFT CARD: 8-Part Evaluation Table
            left_card = tk.Frame(
                body, bg="#111c30", padx=16, pady=14,
                highlightbackground="#24324a", highlightthickness=1,
            )
            left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
            tk.Label(
                left_card, text="6D Pose & Graspability Evaluation (8 Parts)",
                font=("DejaVu Sans", 11, "bold"), fg="#e2e8f0", bg="#111c30", anchor="w",
            ).pack(fill="x", pady=(0, 10))
            tk.Frame(left_card, bg="#24324a", height=1).pack(fill="x", pady=(0, 10))

            self.tbl = tk.Frame(left_card, bg="#111c30")
            self.tbl.pack(fill="both", expand=True, anchor="nw")

            cols = [("Part", 6), ("Object Name", 17), ("State", 16), ("Pose Errors (vs. GT)", 28), ("Graspable (<10mm / <6mm)", 23)]
            for c_idx, (title, w) in enumerate(cols):
                tk.Label(
                    self.tbl, text=title, width=w, font=("DejaVu Sans", 9, "bold"),
                    fg="#94a3b8", bg="#111c30", anchor="w",
                ).grid(row=0, column=c_idx, padx=5, pady=(0, 8), sticky="w")

            self.rows = {}
            self._thumbs = {}

            # RIGHT CARD: SAM 2.1 Live Stream Output (Large Centered 720x540 4:3)
            right_card = tk.Frame(
                body, bg="#111c30", padx=16, pady=14,
                highlightbackground="#24324a", highlightthickness=1,
            )
            right_card.grid(row=0, column=1, sticky="nsew")

            sam_hdr = tk.Frame(right_card, bg="#111c30")
            sam_hdr.pack(fill="x", pady=(0, 10))
            self.sam_title_lbl = tk.Label(
                sam_hdr,
                text="SAM 2.1 Raw Output (2D Masks + Track IDs)",
                font=("DejaVu Sans", 11, "bold"), fg="#38bdf8", bg="#111c30", anchor="w",
            )
            self.sam_title_lbl.pack(side="left")
            tk.Label(
                sam_hdr, text="LIVE", font=("DejaVu Sans", 8, "bold"),
                fg="#ffffff", bg="#059669", padx=8, pady=2,
            ).pack(side="right")
            tk.Frame(right_card, bg="#24324a", height=1).pack(fill="x", pady=(0, 12))

            img_wrap = tk.Frame(
                right_card, bg="#0b1220",
                highlightbackground="#334155", highlightthickness=1,
            )
            img_wrap.pack(expand=True)
            self.sam_img_lbl = tk.Label(
                img_wrap, text="Waiting for wrist camera feed...",
                font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0b1220",
                padx=20, pady=20,
            )
            self.sam_img_lbl.pack()
            self._sam_photo = None

            tk.Label(
                right_card,
                text="Class-agnostic SAM 2.1 output only: 2D Binary Masks + Track IDs (obj_1 .. obj_8)  •  No GT names",
                font=("DejaVu Sans", 8), fg="#64748b", bg="#111c30", anchor="center",
            ).pack(fill="x", pady=(10, 0))

            self._ready.set()
            self._poll()
            self.root.mainloop()
        except Exception as e:
            print(f"[Dashboard] Disabled ({e})", flush=True)
            self._ready.set()

    def _poll(self):
        if self._stop:
            try:
                self.root.destroy()
            except Exception:
                pass
            return
        try:
            while True:
                fn = self._q.get_nowait()
                fn()
        except queue.Empty:
            pass

        # Render latest live frame (atomic drop-old-frames slot -> smooth 15+ FPS, zero backlog)
        frame_to_show = None
        with self._frame_lock:
            if self._pending_frame is not None:
                frame_to_show = self._pending_frame
                self._pending_frame = None
            elif self._playback_frames:
                now_t = time.time()
                if (now_t - self._last_playback_t) >= 0.25:
                    self._last_playback_t = now_t
                    idx = self._playback_idx % len(self._playback_frames)
                    self._playback_idx += 1
                    frame_to_show = (
                        self._playback_frames[idx],
                        f"{self._playback_title}  [view {idx + 1}/{len(self._playback_frames)}]",
                    )

        if frame_to_show is not None and hasattr(self, "sam_img_lbl"):
            ppm_bytes, title = frame_to_show
            if title and hasattr(self, "sam_title_lbl"):
                self.sam_title_lbl.config(text=title)
            photo = self.tk.PhotoImage(data=ppm_bytes)
            self._sam_photo = photo
            self.sam_img_lbl.config(image=photo, text="", width=720, height=540, padx=0, pady=0)

        self.root.after(33, self._poll)

    def load_test_items(self, items: list):
        def _do():
            if not hasattr(self, "tbl"):
                return
            for w in self.tbl.grid_slaves():
                if int(w.grid_info()["row"]) > 0:
                    w.destroy()
            self.rows.clear()
            self._thumbs.clear()

            for idx, item in enumerate(items, start=1):
                pid = item["id"]
                row_bg = "#111c30" if idx % 2 == 1 else "#16233b"
                tpath = os.path.join(self.pkg_share, item["thumbnail"])
                if os.path.exists(tpath):
                    im = self.tk.PhotoImage(file=tpath).subsample(4, 4)
                    self._thumbs[pid] = im
                    lbl_img = self.tk.Label(self.tbl, image=im, bg=row_bg)
                else:
                    lbl_img = self.tk.Label(self.tbl, text="?", width=5, bg=row_bg, fg="#e2e8f0")
                lbl_img.grid(row=idx, column=0, padx=5, pady=4, sticky="w")

                self.tk.Label(
                    self.tbl, text=item["display_name"], width=17,
                    font=("DejaVu Sans", 9, "bold"), fg="#f1f5f9", bg=row_bg, anchor="w",
                ).grid(row=idx, column=1, padx=5, pady=4, sticky="w")

                st_lbl = self.tk.Label(
                    self.tbl, text="PENDING", width=16, font=("DejaVu Sans", 8, "bold"),
                    fg="#ffffff", bg=self.STATE_COLORS["PENDING"], padx=5, pady=5,
                )
                st_lbl.grid(row=idx, column=2, padx=5, pady=4, sticky="w")

                err_lbl = self.tk.Label(
                    self.tbl, text="Pending scan...", width=28,
                    font=("DejaVu Sans", 9), fg="#94a3b8", bg=row_bg, anchor="w",
                )
                err_lbl.grid(row=idx, column=3, padx=5, pady=4, sticky="w")

                gr_lbl = self.tk.Label(
                    self.tbl, text="PENDING", width=16, font=("DejaVu Sans", 8, "bold"),
                    fg="#ffffff", bg=self.GRASP_COLORS["PENDING"], padx=5, pady=5,
                )
                gr_lbl.grid(row=idx, column=4, padx=5, pady=4, sticky="w")

                self.rows[pid] = {"state": st_lbl, "errors": err_lbl, "grasp": gr_lbl}
        self._q.put(_do)

    def set_phase(self, title: str, sub: str = None):
        def _do():
            if hasattr(self, "phase_lbl"):
                self.phase_lbl.config(text=title)
            if sub and hasattr(self, "sub_lbl"):
                self.sub_lbl.config(text=sub)
        self._q.put(_do)

    def update_row(self, pid: str, state: str = None, errors: str = None, grasp: str = None):
        def _do():
            if pid not in self.rows:
                return
            r = self.rows[pid]
            if state is not None:
                bg = self.STATE_COLORS.get(state.split(" (")[0], "#475569")
                r["state"].config(text=state, bg=bg)
            if errors is not None:
                fg = "#e2e8f0" if "Trans:" in errors else "#94a3b8"
                r["errors"].config(text=errors, fg=fg)
            if grasp is not None:
                r["grasp"].config(text=grasp, bg=self.GRASP_COLORS.get(grasp, "#475569"))
        self._q.put(_do)

    @staticmethod
    def _rgb_to_ppm(rgb_img: np.ndarray, w: int = 720, h: int = 540) -> bytes:
        rgb_u8 = np.ascontiguousarray(rgb_img, dtype=np.uint8)
        resized = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        return f"P6\n{w} {h}\n255\n".encode("ascii") + resized.tobytes()

    def set_sam_image(self, rgb_img: np.ndarray, title: str = None):
        """Push a live RGB frame to the Tk Dashboard at high FPS using native PPM (<0.5 ms)."""
        ppm = self._rgb_to_ppm(rgb_img)
        with self._frame_lock:
            self._pending_frame = (ppm, title)

    def set_sam_playback(self, frames_rgb: list, title: str):
        """Loop smoothly through SAM 2.1 tracked sweep frames in the right-hand panel."""
        ppms = [self._rgb_to_ppm(fr) for fr in frames_rgb]
        with self._frame_lock:
            self._playback_frames = ppms
            self._playback_title = title
            self._playback_idx = 0
            self._last_playback_t = 0.0
            self._pending_frame = (ppms[0], f"{title}  [view 1/{len(ppms)}]") if ppms else None

    def stop_sam_playback(self):
        with self._frame_lock:
            self._playback_frames = []
            self._playback_title = ""
            self._playback_idx = 0

    def set_footer(self, txt: str):
        def _do():
            if hasattr(self, "footer_lbl"):
                self.footer_lbl.config(text=txt)
        self._q.put(_do)

    def set_gpu(self, txt: str):
        def _do():
            if hasattr(self, "gpu_lbl"):
                self.gpu_lbl.config(text=txt)
        self._q.put(_do)

    def close(self):
        self._stop = True


class CadlessExperimentNode(Node):
    def __init__(self):
        super().__init__("ur10e_cadless_experiment")
        self.pkg_share = get_package_share_directory("ur10e_perception_workcell")
        with open(os.path.join(self.pkg_share, "models", "cadless_parts_manifest.json"), "r") as f:
            self.manifest = json.load(f)

        self.kin = CalibratedKinematics()
        self.dashboard = CadlessDashboard(self.pkg_share)

        self._latest_rgb = None
        self._latest_depth = None
        self._latest_rgb_stamp = 0.0
        self._latest_depth_stamp = 0.0
        self._camera_info = None
        self._current_joints = None
        self._joint_history = []
        self._server_proc = None
        self._gpu_stop = False
        self._current_process = "Initializing"
        self._live_cam_preview = True
        self._live_cam_title = "Wrist Camera Live Feed"
        self._last_ui_rgb_t = 0.0

        self.gt_poses = {}
        self.active_items = []
        self.gt_surface_pts = {}
        self.est_boxes = {}  # pid -> (T_world_box, extents, is_graspable)

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, "/wrist_camera/image", self._on_rgb, qos)
        self.create_subscription(Image, "/wrist_camera/depth_image", self._on_depth, qos)
        self.create_subscription(CameraInfo, "/wrist_camera/camera_info", self._on_info, qos)
        self.create_subscription(PointCloud2, "/wrist_camera/points", self._on_points, qos)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)

        self._traj_client = ActionClient(self, FollowJointTrajectory, "/joint_trajectory_controller/follow_joint_trajectory")
        self._active_pc_pub = self.create_publisher(PointCloud2, "/wrist_camera/active_points", 5)
        self._sam_overlay_pub = self.create_publisher(Image, "/sam2/overlay", 5)
        self._marker_pub = self.create_publisher(MarkerArray, "/foundationpose/markers", 10)
        self._parts_visual_pub = self.create_publisher(MarkerArray, "/workcell/parts_visual", 10)
        self._tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.create_timer(0.15, self._publish_viz)

        threading.Thread(target=self._gpu_monitor_loop, daemon=True).start()
        threading.Thread(target=self._viz_keepalive_loop, daemon=True).start()

    def _on_points(self, msg: PointCloud2):
        self._active_pc_pub.publish(msg)

    def _viz_keepalive_loop(self):
        while not self._gpu_stop:
            try:
                self._publish_viz()
            except Exception:
                pass
            time.sleep(0.35)

    def _gpu_monitor_loop(self):
        while not self._gpu_stop:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                    text=True, timeout=2.0,
                ).strip()
                u, used, tot = [float(x.strip()) for x in out.split(",")]
                self.dashboard.set_gpu(
                    f"VRAM: {used:.0f} / {tot:.0f} MB ({100*used/tot:.0f}%)  |  GPU Util: {u:.0f}%  |  Process: {self._current_process}"
                )
            except Exception:
                pass
            time.sleep(0.8)

    def _on_rgb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "bgr8":
            arr = arr[:, :, ::-1].copy()
        elif msg.encoding == "rgba8":
            arr = arr[:, :, :3].copy()
        self._latest_rgb = arr
        self._latest_rgb_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._live_cam_preview:
            now_t = time.time()
            if (now_t - self._last_ui_rgb_t) >= 0.065:  # ~15 FPS live stream
                self._last_ui_rgb_t = now_t
                self.dashboard.set_sam_image(arr, title=self._live_cam_title)

    def _on_depth(self, msg: Image):
        if msg.encoding == "32FC1":
            arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        else:
            arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) * 0.001
        self._latest_depth = arr
        self._latest_depth_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_info(self, msg: CameraInfo):
        self._camera_info = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_joints(self, msg: JointState):
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(j in name_to_pos for j in JOINT_NAMES):
            q = [name_to_pos[j] for j in JOINT_NAMES]
            self._current_joints = q
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self._joint_history.append((st, q))
            if len(self._joint_history) > 120:
                self._joint_history.pop(0)

    def _lookup_joints(self, stamp: float):
        if not self._joint_history:
            return self._current_joints
        best = min(self._joint_history, key=lambda x: abs(x[0] - stamp))
        return best[1]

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
                q = self._lookup_joints(self._latest_depth_stamp)
                return self._latest_rgb.copy(), self._latest_depth.copy(), self._camera_info.copy(), list(q)
        return None

    def wait_for_ready(self) -> bool:
        self.get_logger().info("Waiting for camera, joint_states, and trajectory controller...")
        t0 = time.time()
        while rclpy.ok() and (time.time() - t0) < 40.0:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._camera_info is not None and self._current_joints is not None and self._traj_client.wait_for_server(timeout_sec=0.1):
                return True
        return False

    def start_server(self) -> bool:
        try:
            resp = srv_rpc({"cmd": "ping"}, timeout=1.0)
            if resp.get("status") == "ok":
                return True
        except Exception:
            pass

        srv_path = os.path.join(self.pkg_share, "scripts", "cadless_sam2_fp_server.py")
        if not os.path.exists(srv_path):
            srv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cadless_sam2_fp_server.py")
        self.get_logger().info("Launching CAD-less SAM 2.1 + FoundationPose server...")
        self._server_proc = subprocess.Popen(
            [FP_PYTHON, srv_path],
            cwd="/home/lms/ur10e_perception_workcell",
        )
        t0 = time.time()
        while (time.time() - t0) < 60.0:
            try:
                resp = srv_rpc({"cmd": "ping"}, timeout=1.5)
                if resp.get("status") == "ok":
                    self.get_logger().info(f"CAD-less server ready (cold_load={resp['cold_load_time_s']:.2f}s)")
                    return True
            except Exception:
                time.sleep(0.6)
        return False

    def stop_server(self):
        try:
            srv_rpc({"cmd": "shutdown"}, timeout=2.0)
        except Exception:
            pass
        if self._server_proc is not None:
            self._server_proc.terminate()
            self._server_proc = None

    def send_trajectory(self, wp_list: list, sec_per_wp: float = 2.0, wait: bool = True):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory()
        goal.trajectory.joint_names = JOINT_NAMES
        t_acc = 0.0
        for q in wp_list:
            t_acc += sec_per_wp
            pt = JointTrajectoryPoint()
            pt.positions = q
            sec = int(t_acc)
            nsec = int((t_acc - sec) * 1e9)
            pt.time_from_start = Duration(sec=sec, nanosec=nsec)
            goal.trajectory.points.append(pt)
        fut = self._traj_client.send_goal_async(goal)
        while rclpy.ok() and not fut.done():
            rclpy.spin_once(self, timeout_sec=0.05)
        gh = fut.result()
        res_fut = gh.get_result_async()
        if wait:
            while rclpy.ok() and not res_fut.done():
                rclpy.spin_once(self, timeout_sec=0.05)
        return res_fut

    # --- Gazebo helpers ---
    def _gz_set_pose(self, name: str, x: float, y: float, z: float, yaw_deg: float):
        q = R.from_euler("z", math.radians(yaw_deg)).as_quat()
        req = (
            f'name: "{name}", '
            f'position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
            f'orientation: {{x: {q[0]:.6f}, y: {q[1]:.6f}, z: {q[2]:.6f}, w: {q[3]:.6f}}}'
        )
        subprocess.run(
            [GZ_BIN, "service", "-s", "/world/table_scene/set_pose",
             "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
             "--timeout", "2000", "--req", req],
            capture_output=True, text=True, timeout=3.0,
        )

    def _gz_remove(self, name: str):
        subprocess.run(
            [GZ_BIN, "service", "-s", "/world/table_scene/remove",
             "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
             "--timeout", "2000", "--req", f'name: "{name}", type: MODEL'],
            capture_output=True, text=True, timeout=3.0,
        )

    def _gz_spawn(self, sdf_path: str, name: str, x: float, y: float, z: float, yaw_deg: float):
        q = R.from_euler("z", math.radians(yaw_deg)).as_quat()
        req = (
            f'sdf_filename: "{sdf_path}", name: "{name}", '
            f'pose: {{position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
            f'orientation: {{x: {q[0]:.6f}, y: {q[1]:.6f}, z: {q[2]:.6f}, w: {q[3]:.6f}}}}}'
        )
        subprocess.run(
            [GZ_BIN, "service", "-s", "/world/table_scene/create",
             "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
             "--timeout", "3000", "--req", req],
            capture_output=True, text=True, timeout=4.0,
        )

    def setup_test_scene(self, test_set: int):
        # For Test 1, the 8 RENEE/Masterly parts are ALREADY spawned by sim.launch.py -> just lift & move them!
        # For Test 2 & 3, remove previous test models and spawn the new unique t2_*/t3_* models.
        self.active_items = [m for m in self.manifest if m["test_set"] == test_set]
        active_id_set = {m["id"] for m in self.active_items}

        if test_set == 1:
            for idx, item in enumerate(self.active_items):
                self._gz_set_pose(item["id"], 0.85, -0.3 + 0.08 * idx, 1.30 + idx * 0.08, 0.0)
            for old_pid in ("part_pcb_cover", "part_itl", "occluder_box"):
                self._gz_remove(old_pid)
        else:
            for item in self.manifest:
                if item["id"] not in active_id_set:
                    self._gz_remove(item["id"])
            for old_pid in ("part_pcb_cover", "part_itl", "occluder_box"):
                self._gz_remove(old_pid)
        time.sleep(0.8)
        self.gt_poses.clear()
        self.gt_surface_pts.clear()
        self.est_boxes.clear()
        self.dashboard.load_test_items(self.active_items)

        T_cam_w_obs = np.linalg.inv(self.kin.fk_cam_opt(POSES["OBSERVE_8"]))
        fx = 640.0 / (2.0 * math.tan(1.2 / 2.0))
        cx, cy = 320.0, 240.0

        rng = random.Random(7000 + test_set)
        placed = []
        for item in self.active_items:
            pid = item["id"]
            ext = item["extents"]
            rad = 0.5 * math.hypot(ext[0], ext[1])
            chosen = None
            for gap in (0.042, 0.028, 0.018):
                for _ in range(800):
                    rx = rng.uniform(0.65, 1.06)
                    ry = rng.uniform(-0.34, 0.34)
                    ryaw = rng.uniform(-180.0, 180.0)
                    p_c = T_cam_w_obs @ np.array([rx, ry, 0.800 + ext[2] * 0.5, 1.0])
                    u, v = fx * p_c[0] / p_c[2] + cx, fx * p_c[1] / p_c[2] + cy
                    if not (55 <= u <= 585 and 45 <= v <= 435):
                        continue
                    if all(math.hypot(rx - px, ry - py) >= (rad + pr + gap) for px, py, pr in placed):
                        chosen = (rx, ry, ryaw)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                chosen = (0.85, -0.30 + 0.085 * len(placed), 0.0)
            placed.append((chosen[0], chosen[1], rad))

            if test_set == 1:
                self._gz_set_pose(pid, chosen[0], chosen[1], 0.802, chosen[2])
            else:
                sdf_path = os.path.join(self.pkg_share, "models", pid, "model.sdf")
                self._gz_spawn(sdf_path, pid, chosen[0], chosen[1], 0.802, chosen[2])
            time.sleep(0.12)

            T_gt = np.eye(4, dtype=np.float64)
            T_gt[:3, :3] = R.from_euler("z", math.radians(chosen[2])).as_matrix()
            T_gt[:3, 3] = [chosen[0], chosen[1], 0.800]
            self.gt_poses[pid] = T_gt

            stl_path = os.path.join(self.pkg_share, item["mesh_stl"])
            pts = load_stl_sample_points(stl_path, n_samples=1500)
            self.gt_surface_pts[pid] = (T_gt[:3, :3] @ pts.T).T + T_gt[:3, 3]
        time.sleep(0.8)

    def _tabletop_fg_mask(self, depth: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray) -> np.ndarray:
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
        zc = np.where(valid, depth, 0.0)
        xc = (u - K[0, 2]) * zc / K[0, 0]
        yc = (v - K[1, 2]) * zc / K[1, 1]
        pts_cam = np.stack([xc, yc, zc, np.ones_like(zc)], axis=-1).reshape(-1, 4)
        pts_w = (T_world_cam @ pts_cam.T).T[:, :3].reshape(H, W, 3)
        # Fit tabletop plane robustly so thin 8-10mm parts are never clipped
        on_tbl = (
            valid
            & (pts_w[..., 0] > 0.55) & (pts_w[..., 0] < 1.20)
            & (pts_w[..., 1] > -0.46) & (pts_w[..., 1] < 0.46)
            & (pts_w[..., 2] > 0.785) & (pts_w[..., 2] < 0.815)
        )
        z_thresh = 0.8035
        if int(on_tbl.sum()) > 500:
            sub = pts_w[on_tbl][::max(1, int(on_tbl.sum()) // 2000)]
            A = np.column_stack([sub[:, 0], sub[:, 1], np.ones(len(sub))])
            coef, _, _, _ = np.linalg.lstsq(A, sub[:, 2], rcond=None)
            z_thresh = coef[0] * pts_w[..., 0] + coef[1] * pts_w[..., 1] + coef[2] + 0.0035
        return (
            valid
            & (pts_w[..., 2] > z_thresh)
            & (pts_w[..., 2] < 0.960)
            & (pts_w[..., 0] > 0.52) & (pts_w[..., 0] < 1.22)
            & (pts_w[..., 1] > -0.48) & (pts_w[..., 1] < 0.48)
        )

    def _render_and_publish_live_sam(self, rgb: np.ndarray, obj_ids: list, masks: list, title: str):
        """Draw strictly SAM 2.1 raw output (2D binary masks + obj_1..obj_N) live onto Tk UI & /sam2/overlay."""
        palette = [
            (16, 185, 129), (56, 189, 248), (249, 115, 22), (168, 85, 247),
            (234, 179, 8), (236, 72, 153), (34, 211, 238), (132, 204, 22),
        ]
        vis = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
        for k, (oid_raw, m_raw) in enumerate(zip(obj_ids, masks)):
            oid = int(oid_raw) + 1  # 1-based: obj_1, obj_2, ...
            mask = np.asarray(m_raw, dtype=bool)
            if int(mask.sum()) < 20:
                continue
            col = palette[k % len(palette)]
            vis[mask] = (0.50 * vis[mask].astype(np.float32) + 0.50 * np.array(col, dtype=np.float32)).astype(np.uint8)
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 2)
            ys, xs = np.where(mask)
            cx, cy = int(np.median(xs)), int(np.median(ys))
            lbl = f"obj_{oid}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tx = max(2, min(vis.shape[1] - tw - 8, cx - tw // 2))
            ty = max(th + 6, min(vis.shape[0] - 4, cy + th // 2))
            cv2.rectangle(vis, (tx - 3, ty - th - 4), (tx + tw + 4, ty + 3), (15, 23, 42), -1)
            cv2.putText(vis, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

        self.dashboard.set_sam_image(vis, title=title)
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "wrist_camera_optical_frame"
        msg.height, msg.width = vis.shape[:2]
        msg.encoding = "rgb8"
        msg.step = vis.shape[1] * 3
        msg.data = vis.tobytes()
        self._sam_overlay_pub.publish(msg)

    def _publish_viz(self):
        now = self.get_clock().now().to_msg()
        # Ground-truth cad visuals in RViz2
        mesh_arr = MarkerArray()
        dm = Marker(); dm.header.frame_id = "world"; dm.header.stamp = now; dm.action = Marker.DELETEALL
        mesh_arr.markers.append(dm)
        for idx, item in enumerate(self.active_items):
            pid = item["id"]
            if pid not in self.gt_poses:
                continue
            T = self.gt_poses[pid]
            q = R.from_matrix(T[:3, :3]).as_quat()
            r, g, b, _ = item["rgba"]
            m = Marker()
            m.header.frame_id = "world"; m.header.stamp = now
            m.ns = "workcell_cad_parts"; m.id = idx; m.type = Marker.MESH_RESOURCE; m.action = Marker.ADD
            m.mesh_resource = f"package://ur10e_perception_workcell/{item['mesh_obj']}" if item.get("textured", False) else f"package://ur10e_perception_workcell/{item['mesh_stl']}"
            m.mesh_use_embedded_materials = bool(item.get("textured", False))
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(T[0, 3]), float(T[1, 3]), float(T[2, 3])
            m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            m.scale.x = m.scale.y = m.scale.z = 1.0
            m.color = ColorRGBA(r=float(r), g=float(g), b=float(b), a=0.95)
            mesh_arr.markers.append(m)
        self._parts_visual_pub.publish(mesh_arr)

        # Estimated CAD-less 3D boxes & TFs
        box_arr = MarkerArray()
        db = Marker(); db.header.frame_id = "world"; db.header.stamp = now; db.action = Marker.DELETEALL
        box_arr.markers.append(db)
        tfs = []
        for idx, (pid, (T_box, ext, is_grasp)) in enumerate(self.est_boxes.items()):
            q = R.from_matrix(T_box[:3, :3]).as_quat()
            tf_m = TransformStamped()
            tf_m.header.stamp = now; tf_m.header.frame_id = "world"; tf_m.child_frame_id = pid
            tf_m.transform.translation.x, tf_m.transform.translation.y, tf_m.transform.translation.z = float(T_box[0, 3]), float(T_box[1, 3]), float(T_box[2, 3])
            tf_m.transform.rotation.x, tf_m.transform.rotation.y, tf_m.transform.rotation.z, tf_m.transform.rotation.w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            tfs.append(tf_m)

            hx, hy, hz = ext[0] * 0.5, ext[1] * 0.5, ext[2] * 0.5
            cl = np.array([[-hx,-hy,-hz],[hx,-hy,-hz],[hx,hy,-hz],[-hx,hy,-hz],[-hx,-hy,hz],[hx,-hy,hz],[hx,hy,hz],[-hx,hy,hz]])
            cw = (T_box[:3, :3] @ cl.T).T + T_box[:3, 3]
            bm = Marker(); bm.header.frame_id = "world"; bm.header.stamp = now
            bm.ns = "foundationpose_3d_boxes"; bm.id = idx * 2; bm.type = Marker.LINE_LIST; bm.action = Marker.ADD
            bm.scale.x = 0.004
            bm.color = ColorRGBA(r=0.06, g=0.85, b=0.45, a=1.0) if is_grasp else ColorRGBA(r=0.95, g=0.22, b=0.22, a=1.0)
            for i0, i1 in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
                bm.points.append(Point(x=float(cw[i0,0]), y=float(cw[i0,1]), z=float(cw[i0,2])))
                bm.points.append(Point(x=float(cw[i1,0]), y=float(cw[i1,1]), z=float(cw[i1,2])))
            box_arr.markers.append(bm)

            tm = Marker(); tm.header.frame_id = "world"; tm.header.stamp = now
            tm.ns = "foundationpose_labels"; tm.id = idx * 2 + 1; tm.type = Marker.TEXT_VIEW_FACING; tm.action = Marker.ADD
            tm.pose.position.x, tm.pose.position.y, tm.pose.position.z = float(T_box[0, 3]), float(T_box[1, 3]), float(T_box[2, 3] + hz + 0.03)
            tm.scale.z = 0.018
            tm.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            dname = next((it["display_name"] for it in self.active_items if it["id"] == pid), pid)
            tm.text = dname
            box_arr.markers.append(tm)
        if tfs:
            self._tf_broadcaster.sendTransform(tfs)
        self._marker_pub.publish(box_arr)

    def run_experiment(self):
        if not self.wait_for_ready() or not self.start_server():
            return

        raw_sets = os.environ.get("CADLESS_TEST_SETS", "1,2,3")
        test_sets = [int(x.strip()) for x in raw_sets.split(",") if x.strip()]
        all_summaries = {}

        try:
            for ts in test_sets:
                self._current_process = f"Test {ts}: Setup"
                self.dashboard.stop_sam_playback()
                self._live_cam_preview = True
                self._live_cam_title = f"Test {ts} — Live Wrist Camera Feed"
                self.dashboard.set_phase(TEST_TITLES[ts], "Spawning 8 objects on tabletop (zero CAD given to estimator)...")
                self.setup_test_scene(ts)

                # Move to OBSERVE_8
                self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=3.0, wait=True)
                time.sleep(0.5)

                # --- Stage 1 & 2: Live Streaming SAM 2.1 Tracking during 9-View Orbital Scan ---
                self._current_process = f"Test {ts}: Live SAM 2.1 Streaming Scan"
                self.dashboard.set_phase(TEST_TITLES[ts], "Stage 1–2 / 3 — Live SAM 2.1 streaming segmentation & tracking during wrist scan...")

                scan_wps = [
                    POSES["OBSERVE_8"],
                    SWEEP_ARC[0],
                    SWEEP_ARC[1],
                    SWEEP_ARC[2],
                    SWEEP_ARC[3],
                    SWEEP_ARC[4],
                    SWEEP_ARC[5],
                    SWEEP_ARC[6],
                    POSES["OBSERVE_8"],
                ]
                frames = []
                tracked_masks = {}  # obj_id -> list of static-viewpoint masks for 3D reconstruction
                obj_world_pts = {}  # obj_id -> (N, 3) initial 3D world points from Frame 0 for 3D-consistent prompting
                sam2_total_ms = 0.0
                stream_active = False

                def _unpack_masks(res_dict):
                    H_m, W_m = res_dict["shape"]
                    n_pix = H_m * W_m
                    return [np.unpackbits(pm)[:n_pix].reshape(H_m, W_m).astype(bool) for pm in res_dict["packed_masks"]]

                def _project_obj_boxes(T_w_c_cur, K_cur, H_c, W_c):
                    T_c_w = np.linalg.inv(T_w_c_cur)
                    R_cw, t_cw = T_c_w[:3, :3], T_c_w[:3, 3]
                    boxes = []
                    for oid in sorted(obj_world_pts.keys()):
                        pts_w = obj_world_pts[oid]
                        pts_c = (R_cw @ pts_w.T).T + t_cw
                        valid = pts_c[:, 2] > 0.10
                        if int(valid.sum()) < 5:
                            boxes.append([0, 0, 10, 10])
                            continue
                        pc = pts_c[valid]
                        us = K_cur[0, 0] * (pc[:, 0] / pc[:, 2]) + K_cur[0, 2]
                        vs = K_cur[1, 1] * (pc[:, 1] / pc[:, 2]) + K_cur[1, 2]
                        x0 = max(0, int(np.min(us)) - 10)
                        y0 = max(0, int(np.min(vs)) - 10)
                        x1 = min(W_c - 1, int(np.max(us)) + 10)
                        y1 = min(H_c - 1, int(np.max(vs)) + 10)
                        boxes.append([x0, y0, max(x0 + 4, x1), max(y0 + 4, y1)])
                    return boxes

                for f_idx, wp in enumerate(scan_wps, start=1):
                    if f_idx > 1:
                        res_fut = self.send_trajectory([wp], sec_per_wp=1.45, wait=False)
                        last_stream_stamp = 0.0
                        while rclpy.ok() and not res_fut.done():
                            rclpy.spin_once(self, timeout_sec=0.005)
                            if (
                                stream_active
                                and self._latest_rgb is not None
                                and self._latest_rgb_stamp > last_stream_stamp
                                and self._camera_info is not None
                            ):
                                last_stream_stamp = self._latest_rgb_stamp
                                rgb_live = self._latest_rgb.copy()
                                q_live = self._lookup_joints(self._latest_rgb_stamp)
                                T_live = self.kin.fk_cam_opt(q_live)
                                boxes_live = _project_obj_boxes(T_live, self._camera_info, rgb_live.shape[0], rgb_live.shape[1])
                                t_rpc0 = time.perf_counter()
                                step_res = srv_rpc({"cmd": "stream_step", "rgb": rgb_live, "boxes": boxes_live}, timeout=15.0)["result"]
                                step_masks = _unpack_masks(step_res)
                                wall_ms = (time.perf_counter() - t_rpc0) * 1000.0
                                sam2_total_ms += float(step_res["ms"])
                                fps_est = 1000.0 / max(wall_ms, 1.0)
                                self._render_and_publish_live_sam(
                                    rgb_live,
                                    step_res["obj_ids"],
                                    step_masks,
                                    title=f"SAM 2.1 Live Stream — {len(step_res['obj_ids'])} Masks ({fps_est:.1f} FPS | view {f_idx}/{len(scan_wps)})",
                                )

                    # Settle cleanly at static viewpoint so RGB, Depth & joint_states are 100% synchronized
                    t_settle = time.time()
                    while rclpy.ok() and (time.time() - t_settle) < 0.30:
                        rclpy.spin_once(self, timeout_sec=0.01)
                    cap = self._capture_rgbd()
                    if cap is None:
                        continue
                    rgb, depth, K, q = cap
                    T_w_c = self.kin.fk_cam_opt(q)
                    frames.append({"rgb": rgb, "depth": depth, "K": K, "T_world_cam": T_w_c})

                    if not stream_active:
                        # Initialize SAM 2.1 live stream immediately on Frame 0!
                        fg0 = self._tabletop_fg_mask(depth, K, T_w_c)
                        init_res = srv_rpc({"cmd": "stream_init", "rgb": rgb, "fg_mask0": fg0}, timeout=60.0)["result"]
                        init_masks = _unpack_masks(init_res)
                        sam2_total_ms += float(init_res["ms"])
                        stream_active = len(init_res["obj_ids"]) > 0
                        self._live_cam_preview = False
                        H0, W0 = depth.shape
                        u0, v0 = np.meshgrid(np.arange(W0), np.arange(H0))
                        for oid, m0 in zip(init_res["obj_ids"], init_masks):
                            tracked_masks[int(oid)] = [m0]
                            val = m0 & np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
                            if int(val.sum()) >= 10:
                                zm = depth[val]
                                xm = (u0[val] - K[0, 2]) * zm / K[0, 0]
                                ym = (v0[val] - K[1, 2]) * zm / K[1, 1]
                                pc = np.stack([xm, ym, zm], axis=-1)[::max(1, int(val.sum()) // 120)]
                                obj_world_pts[int(oid)] = (T_w_c[:3, :3] @ pc.T).T + T_w_c[:3, 3]
                        self._render_and_publish_live_sam(
                            rgb,
                            init_res["obj_ids"],
                            init_masks,
                            title=f"SAM 2.1 Live Stream — {len(init_res['obj_ids'])} Masks Initialized (view 1/{len(scan_wps)})",
                        )
                    else:
                        boxes_st = _project_obj_boxes(T_w_c, K, rgb.shape[0], rgb.shape[1])
                        t_rpc0 = time.perf_counter()
                        step_res = srv_rpc({"cmd": "stream_step", "rgb": rgb, "boxes": boxes_st}, timeout=15.0)["result"]
                        step_masks = _unpack_masks(step_res)
                        wall_ms = (time.perf_counter() - t_rpc0) * 1000.0
                        sam2_total_ms += float(step_res["ms"])
                        fps_est = 1000.0 / max(wall_ms, 1.0)
                        for oid, m_t in zip(step_res["obj_ids"], step_masks):
                            tracked_masks.setdefault(int(oid), []).append(m_t)
                        self._render_and_publish_live_sam(
                            rgb,
                            step_res["obj_ids"],
                            step_masks,
                            title=f"SAM 2.1 Live Stream — {len(step_res['obj_ids'])} Masks ({fps_est:.1f} FPS | view {f_idx}/{len(scan_wps)})",
                        )

                    for item in self.active_items:
                        self.dashboard.update_row(
                            item["id"],
                            state=f"SCANNING ({len(frames)}/{len(scan_wps)})",
                            errors="Live SAM 2.1 streaming...",
                        )

                srv_rpc({"cmd": "stream_finish"}, timeout=15.0)

                sam_objs = []
                for oid, m_list in tracked_masks.items():
                    if len(m_list) == len(frames):
                        ys0, xs0 = np.where(m_list[0])
                        bbox0 = [int(xs0.min()), int(ys0.min()), int(xs0.max()), int(ys0.max())] if len(xs0) > 0 else [0, 0, 0, 0]
                        sam_objs.append({"obj_idx": oid, "bbox_frame0": bbox0, "masks": m_list})
                sam_resp = {"objects": sam_objs, "sam2_ms": sam2_total_ms}
                self.get_logger().info(f"[Test {ts}] SAM 2 live-streamed {len(sam_objs)} objects ({sam2_total_ms:.1f} ms total)")

                # Match each SAM 2 tracked object to its hidden GT row purely for Dashboard display & metric scoring
                eval_fr = frames[-1]
                T_w_c_eval = eval_fr["T_world_cam"]
                K_eval = eval_fr["K"]
                d_eval = eval_fr["depth"]
                H, W = d_eval.shape
                u_g, v_g = np.meshgrid(np.arange(W), np.arange(H))
                obj_centroids_xy = []
                for obj in sam_objs:
                    m_last = np.asarray(obj["masks"][-1], dtype=bool) & np.isfinite(d_eval) & (d_eval > 0.15)
                    if int(m_last.sum()) < 20:
                        obj_centroids_xy.append(np.array([99.0, 99.0]))
                        continue
                    z_m = d_eval[m_last]
                    x_m = (u_g[m_last] - K_eval[0, 2]) * z_m / K_eval[0, 0]
                    y_m = (v_g[m_last] - K_eval[1, 2]) * z_m / K_eval[1, 1]
                    pts_c = np.stack([x_m, y_m, z_m, np.ones_like(z_m)], axis=-1)
                    pts_w = (T_w_c_eval @ pts_c.T).T[:, :3]
                    obj_centroids_xy.append(np.median(pts_w[:, :2], axis=0))

                oid_to_pid = {}
                pids = [it["id"] for it in self.active_items]
                if sam_objs and pids:
                    cost = np.zeros((len(pids), len(sam_objs)), dtype=np.float64)
                    for i, pid in enumerate(pids):
                        px, py = float(self.gt_poses[pid][0, 3]), float(self.gt_poses[pid][1, 3])
                        for j, cxy in enumerate(obj_centroids_xy):
                            cost[i, j] = math.hypot(px - float(cxy[0]), py - float(cxy[1]))
                    ri, ci = linear_sum_assignment(cost)
                    for i, j in zip(ri, ci):
                        if cost[i, j] < 0.14:
                            oid_to_pid[sam_objs[j]["obj_idx"]] = pids[i]
                            self.dashboard.update_row(pids[i], state="SAM2 TRACKED", errors="Reconstructing 3D mesh...")

                # --- Stage 3: CAD-less 3D Reconstruction + FoundationPose.register() ---
                self._current_process = f"Test {ts}: 3D Recon + 6D Pose"
                self.dashboard.set_phase(TEST_TITLES[ts], "Stage 3 / 3 — Building CAD-less 3D meshes & running FoundationPose Model-Free...")
                for pid in oid_to_pid.values():
                    self.dashboard.update_row(pid, state="RECONSTRUCTING")

                pose_resp = srv_rpc({
                    "cmd": "reconstruct_and_estimate",
                    "frames": frames,
                    "objects": sam_objs,
                    "eval_frame_idx": -1,
                    "iteration": 5,
                }, timeout=240.0)["results"]

                test_rows = []
                grasp_cnt = 0
                for oid, pid in oid_to_pid.items():
                    if oid not in pose_resp:
                        self.dashboard.update_row(pid, state="FAILED", errors="Pose estimation failed", grasp="NOT GRASPABLE")
                        continue
                    res = pose_resp[oid]
                    T_world_est = T_w_c_eval @ res["pose_in_cam"]
                    v_local = res["recon_vertices"]
                    est_pts_w = (T_world_est[:3, :3] @ v_local.T).T + T_world_est[:3, 3]
                    m = compute_cadless_metrics(est_pts_w, self.gt_surface_pts[pid])
                    is_grasp = (m["trans_err_mm"] < 10.0 and m["adds_mm"] < 6.0)
                    if is_grasp:
                        grasp_cnt += 1

                    ext_est = np.max(v_local, axis=0) - np.min(v_local, axis=0)
                    self.est_boxes[pid] = (T_world_est, ext_est, is_grasp)
                    err_str = f"Trans: {m['trans_err_mm']:.1f}mm | ADD-S: {m['adds_mm']:.1f}mm | Rot: {m['rot_err_deg']:.1f}°"
                    self.dashboard.update_row(
                        pid,
                        state="POSE ESTIMATED",
                        errors=err_str,
                        grasp="GRASPABLE" if is_grasp else "NOT GRASPABLE",
                    )
                    test_rows.append({
                        "test_set": ts,
                        "part_id": pid,
                        "trans_err_mm": round(m["trans_err_mm"], 2),
                        "adds_mm": round(m["adds_mm"], 2),
                        "rot_err_deg": round(m["rot_err_deg"], 2),
                        "graspable": is_grasp,
                        "recon_ms": round(res["recon_ms"], 1),
                        "fp_ms": round(res["fp_ms"], 1),
                    })

                for pid in pids:
                    if pid not in oid_to_pid.values():
                        self.dashboard.update_row(pid, state="FAILED", errors="SAM 2 missed object", grasp="NOT GRASPABLE")

                self.dashboard.set_footer(
                    f"Test {ts}  |  Graspable: {grasp_cnt} / {len(self.active_items)}  |  Scan: {len(frames)} Frames  |  SAM2: {sam_resp['sam2_ms']:.0f} ms"
                )

                all_summaries[f"test_{ts}"] = {
                    "objects_total": len(self.active_items),
                    "sam2_detected": len(oid_to_pid),
                    "graspable_count": grasp_cnt,
                    "graspable_rate_pct": round(100.0 * grasp_cnt / max(len(self.active_items), 1), 1),
                    "mean_trans_err_mm": round(float(np.mean([r["trans_err_mm"] for r in test_rows])), 2) if test_rows else None,
                    "mean_adds_mm": round(float(np.mean([r["adds_mm"] for r in test_rows])), 2) if test_rows else None,
                    "mean_rot_err_deg": round(float(np.mean([r["rot_err_deg"] for r in test_rows])), 2) if test_rows else None,
                    "per_object": test_rows,
                }
                self.get_logger().info(f"[Test {ts}] Summary:\n{json.dumps(all_summaries[f'test_{ts}'], indent=2)}")
                time.sleep(3.5)

            if os.environ.get("CADLESS_SAVE_LOGS", "0") == "1":
                out_dir = "/home/lms/ur10e_perception_workcell/benchmark_logs_cadless"
                os.makedirs(out_dir, exist_ok=True)
                ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                out_json = os.path.join(out_dir, f"cadless_sam2_fp_{ts_str}_summary.json")
                out_csv = os.path.join(out_dir, f"cadless_sam2_fp_{ts_str}_results.csv")
                with open(out_json, "w") as f:
                    json.dump(all_summaries, f, indent=2)
                csv_rows = [r for s in all_summaries.values() for r in s.get("per_object", [])]
                if csv_rows:
                    with open(out_csv, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                        w.writeheader()
                        w.writerows(csv_rows)
                self.get_logger().info(f"Saved CAD-less logs -> {out_csv} & {out_json}")

            self._current_process = "All Tests Complete"
            self.dashboard.set_phase("CAD-less Benchmark Complete (Test 1–3)", "Inspect RViz2 & Dashboard, press Ctrl+C to exit.")
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.2)
        finally:
            self._gpu_stop = True
            self.dashboard.close()
            self.stop_server()


def main(args=None):
    rclpy.init(args=args)
    node = CadlessExperimentNode()
    try:
        node.run_experiment()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_server()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
