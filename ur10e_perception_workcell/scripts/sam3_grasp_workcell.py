#!/usr/bin/env python3
"""
SAM 3 + Qwen2.5-VL + Multi-Model 6-DoF Grasping Workcell (Feature 9)
====================================================================
Desktop Application for comparing CAD-less 6-DoF Grasping Pose Estimation models
and 5 Open-Source End-Effectors on a deterministic seeded 9-part benchmark scene
(6 isolated + 2 stacked/overlapping + 1 occluded) as well as the 3×8-part sets:

  - Segmentation  : Meta SAM 3 (facebook/sam3, FP16 offline, port 5559)
  - VLM Reasoning : Qwen2.5-VL-3B-Instruct (4-bit offline, port 5557)
  - 6D Pose Eval  : Open3D Poisson + NVIDIA FoundationPose Model-Free (port 5556)
  - 6-DoF Grasping: NVIDIA GraspGen | Contact-GraspNet | Geometric Multi-Embodiment (port 5558)
  - End-Effectors : Robotiq 2F-85 | Robotiq 3F | LEAP 5-Finger | 1-Suction | 2-Suction
  - Execution     : Real UR10e 6-DoF IK Pre-Grasp -> Grasp -> Lift 15cm -> Hold -> Place
"""

import json
import math
import os
import pickle
import queue
import random
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
import rclpy
import tf2_ros
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration, Time as BuiltinTime
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point, TransformStamped
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import ColorRGBA
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from cadless_experiment import (
    FP_PYTHON,
    GZ_BIN,
    JOINT_NAMES,
    POSES,
    SWEEP_ARC,
    TEST_TITLES,
    compute_cadless_metrics,
    load_stl_sample_points,
    srv_rpc as cadless_rpc,
)
from grasp_benchmark_scene import (
    BENCHMARK_PART_ROLES,
    generate_seeded_benchmark_scene,
    generate_seeded_test_set_scene,
    spawn_benchmark_scene_in_gazebo,
)
from grasp_geometric_multi import GRIPPER_SPECS, validate_suction_patch
from vlm_cadless_pick_and_place import (
    QWEN_PYTHON,
    UR10eCamKinematics,
    build_test_layout_preview_ppm,
    qwen_rpc,
    rgb_to_ppm,
)

GRASP_PYTHON = "/home/lms/miniforge3/envs/grasp_models/bin/python3"
SAM3_PORT = int(os.environ.get("SAM3_SERVER_PORT", "5559"))
GRASP_PORT = int(os.environ.get("GRASP_SERVER_PORT", "5558"))

GRASP_MODELS = [
    ("graspgen", "NVIDIA GraspGen (Diffusion SOTA)"),
    ("contact_graspnet", "Contact-GraspNet (PointNet++)"),
    ("dro_grasp", "D(R, O) Grasp (Cross-Embodiment 2F/3F/5F)"),
    ("geometric_multi", "Geometric Multi-Embodiment (Open3D)"),
]

GRIPPER_TCP_Z = {
    "robotiq_2f85": 0.164,  # Official Robotiq 2F-85 closed-pad pinch center from tool0
    "robotiq_3f": 0.210,    # Official Robotiq 3-Finger Adaptive Gripper (ros-industrial/robotiq) fingertip pinch center
    "leap_5f": 0.194,       # Official SCHUNK SVH 5-Finger Hand (+46 deg ergonomic wide-open level side-pinch center)
    "suction_1cup": 0.166,  # Official Robotiq EPick (PickNikRobotics/ros2_epick_gripper) 24mm bellows cup face
    "suction_2cup": 0.118,  # Official OnRobot VGC10 (takuya-ki/onrobot) 4-cup dual-channel array (4x16mm @ +/-17.8mm)
}

# Fingered grippers (2F-85, 3F, SCHUNK SVH) mount rotated +pi/2 around tool0 Z so fingers
# open/close along +/-Y_tool0, staying 100% clear of the +X_tool0 eye-in-hand camera bracket!
GRIPPER_TCP_YAW = {
    "robotiq_2f85": math.pi / 2.0,
    "robotiq_3f": math.pi / 2.0,
    "leap_5f": math.pi / 2.0,
    "suction_1cup": 0.0,
    "suction_2cup": 0.0,
}

SCENE_MODES = {
    0: "9-Part Clean Grasp Benchmark (3x3 Isolated — T1 + T2 + T3)",
    1: TEST_TITLES[1],
    2: TEST_TITLES[2],
    3: TEST_TITLES[3],
}

SCENE_DROPDOWN_LABELS = [
    (0, "Benchmark (9 parts)"),
    (1, "Test 1 — Industrial (8 parts)"),
    (2, "Test 2 — Mechanical (8 parts)"),
    (3, "Test 3 — Abstract (8 parts)"),
]


def tcp_rpc(port: int, payload: dict, timeout: float = 120.0) -> dict:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(("127.0.0.1", port))
    raw = pickle.dumps(payload, protocol=4)
    s.sendall(struct.pack("!I", len(raw)) + raw)
    hdr = bytearray()
    while len(hdr) < 4:
        c = s.recv(4 - len(hdr))
        if not c:
            raise ConnectionError(f"Server on port {port} closed")
        hdr.extend(c)
    n = struct.unpack("!I", bytes(hdr))[0]
    buf = bytearray()
    while len(buf) < n:
        c = s.recv(min(65536, n - len(buf)))
        if not c:
            raise ConnectionError(f"Server on port {port} closed mid-payload")
        buf.extend(c)
    s.close()
    return pickle.loads(bytes(buf))


def sam3_rpc(payload: dict, timeout: float = 90.0) -> dict:
    return tcp_rpc(SAM3_PORT, payload, timeout=timeout)


def grasp_rpc(payload: dict, timeout: float = 120.0) -> dict:
    return tcp_rpc(GRASP_PORT, payload, timeout=timeout)


class UR10eGraspKinematics(UR10eCamKinematics):
    """UR10e exact FK + TCP FK (with exact gripper mount yaw & Z) + Damped Least-Squares 6-DoF IK."""

    def fk_tcp(self, q, tcp_z: float = 0.164, tcp_yaw: float = 0.0):
        T = self.fk_tool0(q)
        return T @ self._tf([0.0, 0.0, tcp_z], [0.0, 0.0, tcp_yaw])

    def fk_link_zs(self, q, tcp_z: float = 0.164, tcp_yaw: float = 0.0):
        """Return world Z heights of (elbow, wrist1, tool0, wrist_camera, tcp) for table-collision safety."""
        T = self._tf([0, 0, self.pedestal_z], [0, 0, 0])
        T = T @ self._tf([0, 0, 0], [0, 0, math.pi])
        T = T @ self._tf([0, 0, 0.1807], [0, 0, 0], q[0])
        T = T @ self._tf([0, 0, 0], [math.pi / 2.0, 0, 0], q[1])
        T = T @ self._tf([-0.6127, 0, 0], [0, 0, 0], q[2])
        z_elbow = float(T[2, 3])
        T = T @ self._tf([-0.57155, 0, 0.17415], [0, 0, 0], q[3])
        z_w1 = float(T[2, 3])
        T = T @ self._tf([0, -0.11985, 0], [math.pi / 2.0, 0, 0], q[4])
        T = T @ self._tf([0, 0.11655, 0], [math.pi / 2.0, math.pi, math.pi], q[5])
        T = T @ self._tf([0, 0, 0], [0, -math.pi / 2.0, -math.pi / 2.0])
        T_tool0 = T @ self._tf([0, 0, 0], [math.pi / 2.0, 0, math.pi / 2.0])
        z_tool0 = float(T_tool0[2, 3])
        T_cam = T_tool0 @ self._tf([0.135, 0, 0.068], [0, -math.pi / 2.0, 0])
        z_cam = float(T_cam[2, 3])
        T_tcp = T_tool0 @ self._tf([0.0, 0.0, tcp_z], [0.0, 0.0, tcp_yaw])
        z_tcp = float(T_tcp[2, 3])
        return z_elbow, z_w1, z_tool0, z_cam, z_tcp

    def ik_tcp(self, T_target: np.ndarray, q_seed: list, tcp_z: float = 0.164, tcp_yaw: float = 0.0, max_iter: int = 100):
        """Continuous unwrapped elbow-up 6-DoF DLS IK (NEVER wraps across +/-pi to cause 360-deg spins!)."""
        q0 = np.array(q_seed, dtype=np.float64)
        q = q0.copy()
        eps = 1e-4
        lam = 0.05
        for _ in range(max_iter):
            T_cur = self.fk_tcp(q, tcp_z, tcp_yaw)
            dp = T_target[:3, 3] - T_cur[:3, 3]
            R_err = T_target[:3, :3] @ T_cur[:3, :3].T
            rot_vec = R.from_matrix(R_err).as_rotvec()
            err = np.concatenate([dp, rot_vec])
            if np.linalg.norm(dp) < 1.5e-3 and np.linalg.norm(rot_vec) < 0.015:
                break
            J = np.zeros((6, 6), dtype=np.float64)
            for j in range(6):
                q_p = q.copy()
                q_p[j] += eps
                T_p = self.fk_tcp(q_p, tcp_z, tcp_yaw)
                J[:3, j] = (T_p[:3, 3] - T_cur[:3, 3]) / eps
                J[3:, j] = R.from_matrix(T_p[:3, :3] @ T_cur[:3, :3].T).as_rotvec() / eps
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), err)
            step = np.clip(dq, -0.22, 0.22)
            q += step
            # Keep elbow strictly UP above table & enforce real UR10e joint limits (NO +/-pi wrap!)
            q[0] = float(np.clip(q[0], -3.10, 1.50))
            q[1] = float(np.clip(q[1], -2.75, -0.25))
            q[2] = float(np.clip(q[2], 0.15, 2.80))
            q[3] = float(np.clip(q[3], -5.80, 5.80))
            q[4] = float(np.clip(q[4], -5.80, 5.80))
            q[5] = float(np.clip(q[5], -5.80, 5.80))

        # Unwrap revolute wrist/base joints continuously to the closest equivalent angle to q_seed
        for j in (0, 3, 4, 5):
            cand = q0[j] + ((q[j] - q0[j] + math.pi) % (2.0 * math.pi) - math.pi)
            lo, hi = (-3.10, 1.50) if j == 0 else (-5.80, 5.80)
            if lo <= cand <= hi:
                q[j] = cand

        T_fin = self.fk_tcp(q, tcp_z, tcp_yaw)
        pos_err = float(np.linalg.norm(T_target[:3, 3] - T_fin[:3, 3]))
        rot_err = float(np.linalg.norm(R.from_matrix(T_target[:3, :3] @ T_fin[:3, :3].T).as_rotvec()))
        ok = (pos_err < 0.008) and (rot_err < 0.08) and (0.15 <= q[2] <= 2.80)
        return q.tolist(), ok

    def is_segment_safe(
        self, q_start: list, q_end: list, tcp_z: float, tcp_yaw: float,
        min_tcp_z: float = 0.800, max_dq_arm: float = 2.0, max_dq_wrist: float = 2.4,
    ) -> bool:
        """Verify smooth joint motion (no 360-deg wrist spins or branch flips) & full-arm table clearance."""
        qa = np.asarray(q_start, dtype=np.float64)
        qb = np.asarray(q_end, dtype=np.float64)
        dq = np.abs(qb - qa)
        if float(np.max(dq[:3])) > max_dq_arm or float(np.max(dq[3:])) > max_dq_wrist:
            return False
        for alpha in np.linspace(0.0, 1.0, 11):
            qs = (1.0 - alpha) * qa + alpha * qb
            if qs[2] < 0.12 or qs[2] > 2.85:
                return False
            z_el, z_w1, z_t0, z_cam, z_tcp = self.fk_link_zs(qs, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
            if z_el < 0.88 or z_w1 < 0.86 or z_t0 < 0.86 or z_cam < 0.84 or z_tcp < min_tcp_z:
                return False
        return True


class CameraSubNode(Node):
    """Dedicated starvation-free ROS 2 node ONLY for RGB, Depth & CameraInfo.

    CRITICAL: Uses RELIABLE QoS (matching ros_gz_bridge's RELIABLE publisher) so CycloneDDS
    automatically retransmits any dropped loopback UDP fragment on 1 MB images instead of
    silently discarding entire RGB frames (which caused stale grey-wall frames under BEST_EFFORT).
    """

    def __init__(self, parent_node):
        super().__init__(f"sam3_cam_sub_{int(time.time()) % 10000}")
        self._parent = parent_node
        cam_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(Image, "/wrist_camera/image", parent_node._on_rgb, cam_qos)
        self.create_subscription(Image, "/wrist_camera/depth_image", parent_node._on_depth, cam_qos)
        self.create_subscription(CameraInfo, "/wrist_camera/camera_info", parent_node._on_info, cam_qos)
        self.create_subscription(Image, "/overview_camera/image", parent_node._on_overview_rgb, cam_qos)


class Sam3GraspSessionNode(Node):
    """ROS 2 session node: SAM 3 + Qwen2.5-VL + FoundationPose + 3 Grasp Models + UR10e Pick & Lift."""

    def __init__(self, app, scene_mode: int, gripper_type: str, grasp_model: str, seed: int):
        super().__init__(f"sam3_grasp_s{scene_mode}_{int(time.time()) % 10000}")
        self.app = app
        self.scene_mode = scene_mode
        self.gripper_type = gripper_type
        self.grasp_model = grasp_model
        self.seed = seed
        self.pkg_share = app.pkg_share
        self.manifest = app.manifest
        self.kin = UR10eGraspKinematics()

        self._latest_rgb = None
        self._latest_depth = None
        self._latest_rgb_stamp = -1.0
        self._latest_depth_stamp = -1.0
        self._sim_clock_sec = 0.0
        self._camera_info = None
        self._current_joints = None
        self._gripper_joints = {}
        self._joint_history = []
        self._live_cam_preview = True
        self._cam_view_mode = "wrist"  # "wrist" (15Hz eye-in-hand) | "static" (BB/mask/arrow) | "closeup" (15Hz per-object side close-up)
        self._live_cam_title = "Live Wrist Camera Feed (SAM 3 Ready)"
        self._closeup_cam_title = "Live Close-Up Grasp View"
        self._live_overlay = None  # optional dict {"pts_w": (N,3), "label": str, "T_grasp": 4x4}
        self._last_ui_rgb_t = 0.0
        self._last_ov_rgb_t = 0.0
        self._viz_stop = False

        self.active_items = []
        self.gt_poses = {}
        self.gt_surface_pts = {}
        self.est_boxes = {}
        self.grasp_markers_data = []  # list of {"pose": 4x4, "score": f, "width": f, "collision_free": bool}
        self._inv_entries = []
        self._inv_centers = []
        self._scene_registered = False
        self._fp_memory = {}  # pid -> {"cache_key", "T_world_obj", "obj_pts_local", "recon_vertices", "trans_mm", "adds_mm", "pose_pred_ok"}

        clock_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 1)
        self.create_subscription(Clock, "/clock", self._on_clock, clock_qos)

        # Dedicated camera node spun on its OWN executor thread so /clock (1000Hz) & /joint_states (500Hz)
        # can NEVER starve or delay /wrist_camera/image or /wrist_camera/depth_image!
        # Note: RViz2 subscribes directly to /wrist_camera/points from C++ ros_gz_bridge (zero 50MB/s Python UDP flood).
        self._cam_node = CameraSubNode(self)

        self._traj_client = ActionClient(self, FollowJointTrajectory, "/joint_trajectory_controller/follow_joint_trajectory")
        grip_ctrl_map = {
            "robotiq_2f85": "/robotiq_gripper_controller/follow_joint_trajectory",
            "robotiq_3f": "/robotiq_3f_controller/follow_joint_trajectory",
            "leap_5f": "/leap_5f_controller/follow_joint_trajectory",
        }
        self._grip_client = ActionClient(
            self, FollowJointTrajectory, grip_ctrl_map.get(self.gripper_type, "/robotiq_gripper_controller/follow_joint_trajectory")
        )
        self._marker_pub = self.create_publisher(MarkerArray, "/foundationpose/markers", 10)
        self._tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self, spin_thread=False)

        self._viz_thread = threading.Thread(target=self._viz_keepalive_loop, daemon=True)
        self._viz_thread.start()
        self._spin_thread = threading.Thread(target=self._ros_spin_loop, daemon=True)
        self._spin_thread.start()
        self._cam_spin_thread = threading.Thread(target=self._cam_spin_loop, daemon=True)
        self._cam_spin_thread.start()

    def _ros_spin_loop(self):
        """Dedicated private SingleThreadedExecutor for robot joints, clock, actions & pointcloud."""
        ex = SingleThreadedExecutor()
        ex.add_node(self)
        try:
            while not self._viz_stop and not self.app.should_exit_session() and rclpy.ok():
                try:
                    ex.spin_once(timeout_sec=0.01)
                except Exception as e:
                    print(f"[Sam3GraspNode] _ros_spin_loop transient error: {e}", flush=True)
                    time.sleep(0.01)
        finally:
            try:
                ex.remove_node(self)
            except Exception:
                pass

    def _cam_spin_loop(self):
        """Dedicated private SingleThreadedExecutor EXCLUSIVELY for RGB + Depth + CameraInfo (zero starvation!)."""
        ex = SingleThreadedExecutor()
        ex.add_node(self._cam_node)
        try:
            while not self._viz_stop and not self.app.should_exit_session() and rclpy.ok():
                try:
                    ex.spin_once(timeout_sec=0.01)
                except Exception as e:
                    print(f"[Sam3GraspNode] _cam_spin_loop transient error: {e}", flush=True)
                    time.sleep(0.01)
        finally:
            try:
                ex.remove_node(self._cam_node)
            except Exception:
                pass

    def stop_viz(self):
        self._viz_stop = True
        try:
            self._cam_node.destroy_node()
        except Exception:
            pass

    def _on_clock(self, msg: Clock):
        self._sim_clock_sec = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _sim_now_msg(self) -> BuiltinTime:
        """Return current Gazebo /clock sim_time so RViz2 (use_sim_time:=True) stays 100% synced."""
        if self._sim_clock_sec > 0.0:
            sec = int(self._sim_clock_sec)
            nsec = int((self._sim_clock_sec - sec) * 1e9)
            return BuiltinTime(sec=sec, nanosec=nsec)
        return self.get_clock().now().to_msg()

    def _on_rgb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "bgr8":
            arr = arr[:, :, ::-1].copy()
        elif msg.encoding == "rgba8":
            arr = arr[:, :, :3].copy()
        self._latest_rgb = arr
        self._latest_rgb_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._live_cam_preview and self._cam_view_mode == "wrist":
            now_t = time.time()
            if (now_t - self._last_ui_rgb_t) >= 0.065:
                self._last_ui_rgb_t = now_t
                vis = arr
                ov = self._live_overlay
                if ov is not None and self._camera_info is not None and self._current_joints is not None:
                    try:
                        vis = arr.copy()
                        H, W = vis.shape[:2]
                        K = self._camera_info
                        q_now = self._lookup_joints(self._latest_rgb_stamp)
                        T_c_w = np.linalg.inv(self.kin.fk_cam_opt(q_now))
                        pts_w = ov.get("pts_w")
                        if pts_w is not None and len(pts_w) > 10:
                            pts_c = (T_c_w[:3, :3] @ pts_w.T).T + T_c_w[:3, 3]
                            in_front = pts_c[:, 2] > 0.08
                            if int(in_front.sum()) > 10:
                                pc = pts_c[in_front]
                                us = np.round(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
                                vs = np.round(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
                                ok_uv = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
                                if int(ok_uv.sum()) > 10:
                                    u_ok, v_ok = us[ok_uv], vs[ok_uv]
                                    x1, y1, x2, y2 = int(u_ok.min()), int(v_ok.min()), int(u_ok.max()), int(v_ok.max())
                                    cv2.rectangle(vis, (x1, y1), (x2, y2), (239, 68, 68), 2)
                                    lbl = ov.get("label", "")
                                    if lbl:
                                        cv2.putText(vis, lbl, (x1 + 2, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
                        T_g = ov.get("T_grasp")
                        if T_g is not None:
                            p_g_c = T_c_w[:3, :3] @ T_g[:3, 3] + T_c_w[:3, 3]
                            p_pre_w = T_g[:3, 3] - T_g[:3, 2] * 0.08
                            p_pre_c = T_c_w[:3, :3] @ p_pre_w + T_c_w[:3, 3]
                            if p_g_c[2] > 0.06 and p_pre_c[2] > 0.06:
                                ug, vg = int(K[0, 0] * p_g_c[0] / p_g_c[2] + K[0, 2]), int(K[1, 1] * p_g_c[1] / p_g_c[2] + K[1, 2])
                                up, vp = int(K[0, 0] * p_pre_c[0] / p_pre_c[2] + K[0, 2]), int(K[1, 1] * p_pre_c[1] / p_pre_c[2] + K[1, 2])
                                cv2.arrowedLine(vis, (up, vp), (ug, vg), (0, 255, 255), 3, tipLength=0.35)
                                cv2.circle(vis, (ug, vg), 5, (0, 255, 128), -1)
                    except Exception:
                        vis = arr
                self.app.push_live_image(vis, title=self._live_cam_title)

    def _on_overview_rgb(self, msg: Image):
        if self._cam_view_mode != "closeup":
            return
        now_t = time.time()
        if (now_t - self._last_ov_rgb_t) < 0.065:
            return
        self._last_ov_rgb_t = now_t
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "bgr8":
            arr = arr[:, :, ::-1].copy()
        elif msg.encoding == "rgba8":
            arr = arr[:, :, :3].copy()
        self.app.push_live_image(arr, title=self._closeup_cam_title)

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
        for gj, gv in name_to_pos.items():
            if gj.startswith(("robotiq_85_", "r3f_", "svh_")):
                self._gripper_joints[gj] = float(gv)
        if all(j in name_to_pos for j in JOINT_NAMES):
            q = [name_to_pos[j] for j in JOINT_NAMES]
            self._current_joints = q
            # Always stamp with Gazebo /clock sim_time so it matches camera frame stamps!
            st = self._sim_clock_sec if self._sim_clock_sec > 0.0 else (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            self._joint_history.append((st, q))
            if len(self._joint_history) > 80:
                self._joint_history.pop(0)

    def _lookup_joints(self, stamp: float):
        if not self._joint_history:
            return self._current_joints
        best_st, best_q = min(self._joint_history, key=lambda x: abs(x[0] - stamp))
        if abs(best_st - stamp) > 5.0 and self._current_joints is not None:
            return list(self._current_joints)
        return best_q

    def _viz_keepalive_loop(self):
        while not self._viz_stop and not self.app.should_exit_session():
            try:
                self._publish_viz()
            except Exception:
                pass
            time.sleep(0.35)

    def _publish_viz(self):
        now = self._sim_now_msg()
        arr = MarkerArray()
        dm = Marker()
        dm.header.frame_id = "world"
        dm.header.stamp = now
        dm.action = Marker.DELETEALL
        arr.markers.append(dm)

        tfs = []
        # 1. Green 3D OBBs & TFs from FoundationPose
        for idx, (pid, (T_box, ext, is_grasp)) in enumerate(self.est_boxes.items()):
            q = R.from_matrix(T_box[:3, :3]).as_quat()
            tf_m = TransformStamped()
            tf_m.header.stamp = now
            tf_m.header.frame_id = "world"
            tf_m.child_frame_id = f"vlm_target_{pid}"
            tf_m.transform.translation.x, tf_m.transform.translation.y, tf_m.transform.translation.z = map(float, T_box[:3, 3])
            tf_m.transform.rotation.x, tf_m.transform.rotation.y, tf_m.transform.rotation.z, tf_m.transform.rotation.w = map(float, q)
            tfs.append(tf_m)

            bm = Marker()
            bm.header.frame_id = "world"
            bm.header.stamp = now
            bm.ns = "vlm_cadless_box"
            bm.id = idx
            bm.type = Marker.LINE_LIST
            bm.action = Marker.ADD
            bm.pose.position.x, bm.pose.position.y, bm.pose.position.z = map(float, T_box[:3, 3])
            bm.pose.orientation.x, bm.pose.orientation.y, bm.pose.orientation.z, bm.pose.orientation.w = map(float, q)
            bm.scale.x = 0.0035
            bm.color = ColorRGBA(r=0.0, g=0.95, b=0.35, a=1.0) if is_grasp else ColorRGBA(r=0.95, g=0.20, b=0.20, a=1.0)
            hx, hy, hz = float(ext[0]) * 0.5, float(ext[1]) * 0.5, float(ext[2]) * 0.5
            corners = [
                (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                (-hx, -hy,  hz), (hx, -hy,  hz), (hx, hy,  hz), (-hx, hy,  hz),
            ]
            for i0, i1 in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)):
                bm.points.append(Point(x=corners[i0][0], y=corners[i0][1], z=corners[i0][2]))
                bm.points.append(Point(x=corners[i1][0], y=corners[i1][1], z=corners[i1][2]))
            arr.markers.append(bm)

        # 2. Top-5 6-DoF Grasp Candidate Fork / Suction Markers in RViz2
        for g_idx, g in enumerate(self.grasp_markers_data[:5]):
            T_g = g["pose"]
            q_g = R.from_matrix(T_g[:3, :3]).as_quat()
            hw = min(0.055, max(0.014, float(g.get("width", 0.05)) * 0.5))
            gm = Marker()
            gm.header.frame_id = "world"
            gm.header.stamp = now
            gm.ns = "grasp_candidates"
            gm.id = g_idx
            gm.type = Marker.LINE_LIST
            gm.action = Marker.ADD
            gm.pose.position.x, gm.pose.position.y, gm.pose.position.z = map(float, T_g[:3, 3])
            gm.pose.orientation.x, gm.pose.orientation.y, gm.pose.orientation.z, gm.pose.orientation.w = map(float, q_g)
            gm.scale.x = 0.005 if g_idx == 0 else 0.0028
            if g_idx == 0:
                gm.color = ColorRGBA(r=0.05, g=0.95, b=1.0, a=1.0) if g["collision_free"] else ColorRGBA(r=1.0, g=0.25, b=0.25, a=1.0)
                tf_g = TransformStamped()
                tf_g.header.stamp = now
                tf_g.header.frame_id = "world"
                tf_g.child_frame_id = "vlm_target_best_grasp"
                tf_g.transform.translation.x, tf_g.transform.translation.y, tf_g.transform.translation.z = map(float, T_g[:3, 3])
                tf_g.transform.rotation.x, tf_g.transform.rotation.y, tf_g.transform.rotation.z, tf_g.transform.rotation.w = map(float, q_g)
                tfs.append(tf_g)
            else:
                gm.color = ColorRGBA(r=1.0, g=0.75, b=0.10, a=0.75)

            # Gripper fork wireframe: approach stem + crossbar + 2 finger tips along +Z
            segs = [
                ((0, 0, -0.085), (0, 0, -0.035)),
                ((-hw, 0, -0.035), (hw, 0, -0.035)),
                ((-hw, 0, -0.035), (-hw, 0, 0.005)),
                ((hw, 0, -0.035), (hw, 0, 0.005)),
            ]
            for p0, p1 in segs:
                gm.points.append(Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2])))
                gm.points.append(Point(x=float(p1[0]), y=float(p1[1]), z=float(p1[2])))
            arr.markers.append(gm)

        if tfs:
            self._tf_broadcaster.sendTransform(tfs)
        self._marker_pub.publish(arr)

    def _capture_rgbd(self, min_rgb_stamp: float = -1.0, timeout_sec: float = 12.0):
        """Capture a strictly time-synced (RGB, Depth, K, q) tuple. NEVER returns unsynced pairs!"""
        t0 = time.time()
        while not self.app.should_exit_session() and (time.time() - t0) < timeout_sec:
            rgb = self._latest_rgb
            depth = self._latest_depth
            info = self._camera_info
            joints = self._current_joints
            r_st = self._latest_rgb_stamp
            d_st = self._latest_depth_stamp
            if (
                rgb is not None
                and depth is not None
                and info is not None
                and joints is not None
                and r_st > min_rgb_stamp
                and d_st > min_rgb_stamp
                and abs(r_st - d_st) < 0.25
            ):
                q = self._lookup_joints(d_st)
                return rgb.copy(), depth.copy(), info.copy(), list(q)
            time.sleep(0.02)
        print(
            f"[Sam3GraspNode] _capture_rgbd timeout ({timeout_sec:.1f}s): "
            f"min_stamp={min_rgb_stamp:.2f}s rgb={self._latest_rgb_stamp:.2f}s "
            f"depth={self._latest_depth_stamp:.2f}s sim_clock={self._sim_clock_sec:.2f}s",
            flush=True,
        )
        return None

    def send_trajectory(self, wp_list: list, sec_per_wp: float = 1.8, wait: bool = True, allow_cmd_abort: bool = False):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory()
        goal.trajectory.joint_names = JOINT_NAMES
        t_acc = 0.0
        for q in wp_list:
            t_acc += sec_per_wp
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            sec = int(t_acc)
            pt.time_from_start = Duration(sec=sec, nanosec=int((t_acc - sec) * 1e9))
            goal.trajectory.points.append(pt)
        gh = None
        for _attempt in range(3):
            self._traj_client.wait_for_server(timeout_sec=3.0)
            fut = self._traj_client.send_goal_async(goal)
            t_g0 = time.time()
            while not self.app.should_exit_session() and not fut.done() and (time.time() - t_g0) < 3.5:
                if allow_cmd_abort and self.app.stop_cmd_ev.is_set():
                    return None, None
                time.sleep(0.02)
            if self.app.should_exit_session():
                return None, None
            if fut.done():
                gh = fut.result()
                if gh is not None and gh.accepted:
                    break
            print(f"[Sam3GraspNode] send_trajectory goal handshake retry ({_attempt + 1}/3)...", flush=True)
        if gh is None or not gh.accepted:
            print("[Sam3GraspNode] send_trajectory failed to get accepted goal handle!", flush=True)
            return None, None
        res_fut = gh.get_result_async()
        if wait:
            t_wait0 = time.time()
            max_wait = max(8.0, len(wp_list) * sec_per_wp * 3.0 + 5.0)
            while not self.app.should_exit_session() and not res_fut.done():
                if (allow_cmd_abort and self.app.stop_cmd_ev.is_set()) or (time.time() - t_wait0) > max_wait:
                    try:
                        gh.cancel_goal_async()
                    except Exception:
                        pass
                    if (time.time() - t_wait0) > max_wait:
                        print(f"[Sam3GraspNode] Trajectory wait timed out after {max_wait:.1f}s (contact/stall) -> cancelling", flush=True)
                    return gh, None
                time.sleep(0.02)
        return gh, res_fut

    def _send_gripper_6j(self, positions: list, dur_sec: float = 0.8):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory()
        goal.trajectory.joint_names = [
            "robotiq_85_left_knuckle_joint",
            "robotiq_85_right_knuckle_joint",
            "robotiq_85_left_inner_knuckle_joint",
            "robotiq_85_right_inner_knuckle_joint",
            "robotiq_85_left_finger_tip_joint",
            "robotiq_85_right_finger_tip_joint",
        ]
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in positions]
        s_i = int(dur_sec)
        pt.time_from_start = Duration(sec=s_i, nanosec=int((dur_sec - s_i) * 1e9))
        goal.trajectory.points.append(pt)
        fut = self._grip_client.send_goal_async(goal)
        t0 = time.time()
        while not fut.done() and (time.time() - t0) < 1.5:
            time.sleep(0.02)
        if fut.done():
            gh = fut.result()
            if gh is not None:
                rf = gh.get_result_async()
                t1 = time.time()
                while not rf.done() and (time.time() - t1) < dur_sec + 1.5:
                    time.sleep(0.02)

    def command_gripper_2f(self, width_m: float, clamp_hold: bool = False) -> tuple:
        """
        Open/close ALL 6 Robotiq 2F-85 linkage joints in strict 4-bar synchronization so fingertips
        stay dead-vertical (< 0.04 rad) at all times and never detach or wedge-flick thin parts.
        Returns `(kn_cmd, q_left, q_right)` where `kn_cmd - q_left` / `kn_cmd + q_right` measure
        real physical contact stall on each finger.
        """
        if self.gripper_type != "robotiq_2f85":
            return 0.0, 0.0, 0.0
        if not self._grip_client.wait_for_server(timeout_sec=0.5):
            return 0.0, 0.0, 0.0
        # Exact URDF 4-bar linkage: gap(kn) ~= 0.0849 - 0.1057 * kn (0.0 rad = 84.9mm open, 0.78 rad = 2.4mm closed)
        kn_target = float(np.clip((0.0849 - width_m) / 0.1057, 0.0, 0.78))
        q_l = float(self._gripper_joints.get("robotiq_85_left_knuckle_joint", 0.0))
        q_r = float(self._gripper_joints.get("robotiq_85_right_knuckle_joint", 0.0))

        if not clamp_hold:
            # First smoothly relax any residual 0.032 rad squeeze setpoint at <= 0.14 rad/s (<< 0.50 rad/s URDF limit!)
            # so JointSaturationLimiter NEVER clamps knuckles ahead of inner/tip bars (prevents crooked finger bend!).
            q_l_c = float(np.clip(q_l, 0.0, 0.78))
            q_r_c = float(np.clip(q_r, -0.78, 0.0))
            if q_l_c > 0.02 or q_r_c < -0.02:
                self._send_gripper_6j([q_l_c, q_r_c, q_l_c, q_r_c, -q_l_c, -q_r_c], dur_sec=0.26)
                time.sleep(0.05)
            # Keep average opening speed <= 0.20 rad/s (cubic peak <= 0.30 rad/s << 0.50 rad/s)
            # so all 6 4-bar linkage joints stay 100% locked on every silver pin throughout opening!
            delta = max(abs(kn_target - q_l_c), abs(-kn_target - q_r_c))
            dur = max(0.50, delta / 0.20)
            self._send_gripper_6j([kn_target, -kn_target, kn_target, -kn_target, -kn_target, kn_target], dur_sec=dur)
            time.sleep(0.20)
            # Post-open alignment verification: if a finger momentarily snagged, cleanly re-sync all 6 bars
            q_l = float(self._gripper_joints.get("robotiq_85_left_knuckle_joint", kn_target))
            q_r = float(self._gripper_joints.get("robotiq_85_right_knuckle_joint", -kn_target))
            if abs(q_l - kn_target) > 0.025 or abs(q_r + kn_target) > 0.025:
                self._send_gripper_6j([kn_target, -kn_target, kn_target, -kn_target, -kn_target, kn_target], dur_sec=0.45)
                time.sleep(0.15)
                q_l = float(self._gripper_joints.get("robotiq_85_left_knuckle_joint", kn_target))
                q_r = float(self._gripper_joints.get("robotiq_85_right_knuckle_joint", -kn_target))
            return kn_target, q_l, q_r

        # Synchronized closed-loop micro-step closing:
        #   step = 0.018 rad over 0.095s -> peak speed ~0.28 rad/s << 0.50 rad/s (ZERO velocity clamping!)
        #   Inner bars & fingertip pads lock immediately to live (q_l, q_r) on first contact (stall > 0.004 rad)
        #   so no bar or pad ever drifts off its pin or twitches independently.
        step = 0.018
        cmd_l = float(np.clip(q_l, 0.0, 0.78))
        cmd_r = float(np.clip(q_r, -0.78, 0.0))
        stall_l = 0.0
        stall_r = 0.0
        for _ in range(48):
            q_l = float(self._gripper_joints.get("robotiq_85_left_knuckle_joint", cmd_l))
            q_r = float(self._gripper_joints.get("robotiq_85_right_knuckle_joint", cmd_r))
            stall_l = max(0.0, cmd_l - q_l)
            stall_r = max(0.0, q_r - cmd_r)  # cmd_r <= q_r <= 0 when right knuckle stalls
            if stall_l > 0.012 and stall_r > 0.012:
                break
            if (cmd_l >= kn_target - 1e-3 or stall_l > 0.012) and ((-cmd_r) >= kn_target - 1e-3 or stall_r > 0.012):
                break
            next_l = min(kn_target, q_l + 0.022) if stall_l > 0.012 else min(kn_target, cmd_l + step)
            next_r = max(-kn_target, q_r - 0.022) if stall_r > 0.012 else max(-kn_target, cmd_r - step)
            # Lock 4-bar parallelogram strictly to actual knuckle angle the instant contact begins
            bar_l = float(np.clip(q_l if stall_l > 0.004 else next_l, 0.0, 0.78))
            bar_r = float(np.clip(q_r if stall_r > 0.004 else next_r, -0.78, 0.0))
            self._send_gripper_6j([next_l, next_r, bar_l, bar_r, -bar_l, -bar_r], dur_sec=0.095)
            cmd_l, cmd_r = next_l, next_r

        time.sleep(0.08)
        q_l = float(self._gripper_joints.get("robotiq_85_left_knuckle_joint", cmd_l))
        q_r = float(self._gripper_joints.get("robotiq_85_right_knuckle_joint", cmd_r))
        # Apply gentle 0.032 rad squeeze on the outer knuckles while pinning inner/tip bars to live knuckle angle
        q_l_c = float(np.clip(q_l, 0.0, 0.78))
        q_r_c = float(np.clip(q_r, -0.78, 0.0))
        kn_l_hold = min(0.79, q_l_c + 0.032)
        kn_r_hold = max(-0.79, q_r_c - 0.032)
        self._send_gripper_6j([kn_l_hold, kn_r_hold, q_l_c, q_r_c, -q_l_c, -q_r_c], dur_sec=0.14)
        time.sleep(0.10)
        # Final settled Pin-Lock Polish: align inner bars & rubber pads to the exact post-squeeze knuckle angles
        # so every silver pin stays dead-aligned (< 0.002 rad) for the entire lift & 2.0s hold!
        q_l_fin = float(np.clip(self._gripper_joints.get("robotiq_85_left_knuckle_joint", q_l_c), 0.0, 0.78))
        q_r_fin = float(np.clip(self._gripper_joints.get("robotiq_85_right_knuckle_joint", q_r_c), -0.78, 0.0))
        self._send_gripper_6j([kn_l_hold, kn_r_hold, q_l_fin, q_r_fin, -q_l_fin, -q_r_fin], dur_sec=0.08)
        time.sleep(0.05)
        kn_eff = float(max(cmd_l, -cmd_r))
        return kn_eff, q_l_fin, q_r_fin

    def _send_gripper_joints(self, joint_names: list, positions: list, dur_sec: float = 0.6):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory()
        goal.trajectory.joint_names = list(joint_names)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in positions]
        s_i = int(dur_sec)
        pt.time_from_start = Duration(sec=s_i, nanosec=int((dur_sec - s_i) * 1e9))
        goal.trajectory.points.append(pt)
        fut = self._grip_client.send_goal_async(goal)
        t0 = time.time()
        while not fut.done() and (time.time() - t0) < 1.5:
            time.sleep(0.02)
        if fut.done():
            gh = fut.result()
            if gh is not None:
                rf = gh.get_result_async()
                t1 = time.time()
                while not rf.done() and (time.time() - t1) < dur_sec + 1.5:
                    time.sleep(0.02)

    def command_multi_finger(self, width_m: float, clamp_hold: bool = False) -> tuple:
        """
        Actuated closed-loop controller for authentic open-source multi-finger hands:
          - `robotiq_3f` : Official 9-DOF Robotiq 3-Finger Adaptive Gripper (3 fingers x 3 phalanges)
          - `leap_5f`    : Official 20-DOF SCHUNK SVH 5-Finger Hand (all 20 joints commanded in sync)
        Smoothly pre-opens before descent and adaptively step-closes each finger until physical
        opposing contact stall is verified on BOTH sides (Side A vs Side B).
        Returns `(opposing_grip, stall_side_a, max_stall_side_b)`.
        """
        if not self._grip_client.wait_for_server(timeout_sec=0.8):
            return False, 0.0, 0.0

        if self.gripper_type == "robotiq_3f":
            # Authentic 9-DOF Robotiq 3-Finger: Side A = finger_middle (+X), Side B = finger_1 & finger_2 (-X, +/-Y)
            jnames = [
                "r3f_finger_1_joint_1", "r3f_finger_1_joint_2", "r3f_finger_1_joint_3",
                "r3f_finger_2_joint_1", "r3f_finger_2_joint_2", "r3f_finger_2_joint_3",
                "r3f_finger_middle_joint_1", "r3f_finger_middle_joint_2", "r3f_finger_middle_joint_3",
            ]
            # Synchronized pinch curve s in [0, 1]: u = 0.16 + 0.46*s -> gap sweeps 138mm -> 4mm
            def _r3f_vec(s_m: float, s_1: float, s_2: float):
                def _f(s):
                    u = 0.16 + 0.46 * float(np.clip(s, 0.0, 1.0))
                    return [u, 0.70 * u, max(-1.20, min(-0.055, -0.70 * u))]
                return _f(s_1) + _f(s_2) + _f(s_m)

            s_target = float(np.clip((0.138 - width_m) / 0.134, 0.0, 1.0))
            if not clamp_hold:
                tgt = _r3f_vec(s_target, s_target, s_target)
                self._send_gripper_joints(jnames, tgt, dur_sec=0.45)
                time.sleep(0.10)
                return False, 0.0, 0.0

            # Read current per-finger progress s from joint_1
            def _cur_s():
                q_m = float(self._gripper_joints.get("r3f_finger_middle_joint_1", 0.16))
                q_1 = float(self._gripper_joints.get("r3f_finger_1_joint_1", 0.16))
                q_2 = float(self._gripper_joints.get("r3f_finger_2_joint_1", 0.16))
                return [float(np.clip((q - 0.16) / 0.46, 0.0, 1.0)) for q in (q_m, q_1, q_2)]

            s_cmds = _cur_s()
            last_vec = _r3f_vec(*s_cmds)
            stalls = [0.0, 0.0, 0.0]
            for _ in range(22):
                qs = [float(self._gripper_joints.get(j, last_vec[i])) for i, j in enumerate(jnames)]
                # Finger stall = max lag across all 3 phalanges (joint_3 moves negative on close)
                st_1 = max(0.0, last_vec[0] - qs[0], last_vec[1] - qs[1], qs[2] - last_vec[2])
                st_2 = max(0.0, last_vec[3] - qs[3], last_vec[4] - qs[4], qs[5] - last_vec[5])
                st_m = max(0.0, last_vec[6] - qs[6], last_vec[7] - qs[7], qs[8] - last_vec[8])
                stalls = [st_m, st_1, st_2]
                if stalls[0] > 0.012 and (stalls[1] > 0.012 or stalls[2] > 0.012):
                    break
                if all((s_cmds[k] >= s_target - 1e-3 or stalls[k] > 0.012) for k in range(3)):
                    break
                s_now = _cur_s()
                for k in range(3):
                    if stalls[k] > 0.012:
                        s_cmds[k] = min(1.0, s_now[k] + 0.055)
                    else:
                        s_cmds[k] = min(s_target, s_cmds[k] + 0.075)
                last_vec = _r3f_vec(*s_cmds)
                self._send_gripper_joints(jnames, last_vec, dur_sec=0.12)

            time.sleep(0.10)
            qs = [float(self._gripper_joints.get(j, last_vec[i])) for i, j in enumerate(jnames)]
            st_1 = max(0.0, last_vec[0] - qs[0], last_vec[1] - qs[1], qs[2] - last_vec[2])
            st_2 = max(0.0, last_vec[3] - qs[3], last_vec[4] - qs[4], qs[5] - last_vec[5])
            st_m = max(0.0, last_vec[6] - qs[6], last_vec[7] - qs[7], qs[8] - last_vec[8])
            # Gentle hold squeeze on contacted fingers
            s_now = _cur_s()
            hold_vec = _r3f_vec(*[min(1.0, sk + 0.06) for sk in s_now])
            self._send_gripper_joints(jnames, hold_vec, dur_sec=0.15)
            time.sleep(0.08)
            stall_a = float(st_m)
            stall_b = float(max(st_1, st_2))
            return bool(stall_a > 0.010 and stall_b > 0.010), stall_a, stall_b

        elif self.gripper_type == "leap_5f":
            # Authentic 20-DOF SCHUNK SVH 5-Finger Hand: Side A = Thumb (+X), Side B = Index/Middle/Ring/Pinky (-X)
            jnames = [
                "svh_Thumb_Opposition", "svh_j5", "svh_Thumb_Flexion", "svh_j3", "svh_j4",
                "svh_Index_Finger_Proximal", "svh_Index_Finger_Distal", "svh_j14",
                "svh_Middle_Finger_Proximal", "svh_Middle_Finger_Distal", "svh_j15",
                "svh_Ring_Finger", "svh_j12", "svh_j16",
                "svh_Pinky", "svh_j13", "svh_j17",
                "svh_Finger_Spread", "svh_index_spread", "svh_ring_spread",
            ]
            # Wide-open straight descent (gap=155mm @ s=0.00, level z=185..192mm) -> deep enveloping side-pinch!
            # s=0.25 -> 96mm, s=0.45 -> 50mm (+/-25mm symmetric), s=0.65 -> 13mm, s=0.80 -> 0mm.
            def _svh_vec(s_th: float, s_ix: float, s_md: float, s_rg: float, s_pk: float):
                s_th = float(np.clip(s_th, 0.0, 1.0))
                s_ix = float(np.clip(s_ix, 0.0, 1.0))
                s_md = float(np.clip(s_md, 0.0, 1.0))
                s_rg = float(np.clip(s_rg, 0.0, 1.0))
                s_pk = float(np.clip(s_pk, 0.0, 1.0))
                tf = 0.04 + 0.72 * s_th
                ip, id_ = 0.04 + 0.68 * s_ix, 0.15 + 0.95 * s_ix
                mp, md_ = 0.04 + 0.68 * s_md, 0.15 + 0.95 * s_md
                rf = 0.08 + 0.72 * s_rg
                pf = 0.08 + 0.72 * s_pk
                return [
                    0.95, 0.95, tf, min(0.98, 1.01511 * tf), min(1.40, 1.44889 * tf),
                    ip, id_, min(1.39, 1.045 * id_),
                    mp, md_, min(1.33, 1.0454 * md_),
                    rf, min(1.33, 1.3588 * rf), min(1.39, 1.42093 * rf),
                    pf, min(1.33, 1.3588 * pf), min(1.39, 1.42307 * pf),
                    0.12, 0.06, 0.06,
                ]

            # Always close deeply enough (up to s=0.82) when clamp_hold=True so thumb & fingers physically meet the part!
            if clamp_hold:
                s_target = float(np.clip((0.155 - max(0.0, width_m - 0.015)) / 0.200, 0.45, 0.85))
            else:
                s_target = float(np.clip((0.155 - width_m) / 0.220, 0.0, 0.50))
            if not clamp_hold:
                tgt = _svh_vec(s_target, s_target, s_target, s_target, s_target)
                self._send_gripper_joints(jnames, tgt, dur_sec=0.55)
                time.sleep(0.12)
                return False, 0.0, 0.0

            def _cur_s():
                q_th = float(self._gripper_joints.get("svh_Thumb_Flexion", 0.04))
                q_ix = float(self._gripper_joints.get("svh_Index_Finger_Proximal", 0.04))
                q_md = float(self._gripper_joints.get("svh_Middle_Finger_Proximal", 0.04))
                q_rg = float(self._gripper_joints.get("svh_Ring_Finger", 0.08))
                q_pk = float(self._gripper_joints.get("svh_Pinky", 0.08))
                return [
                    float(np.clip((q_th - 0.04) / 0.72, 0.0, 1.0)),
                    float(np.clip((q_ix - 0.04) / 0.68, 0.0, 1.0)),
                    float(np.clip((q_md - 0.04) / 0.68, 0.0, 1.0)),
                    float(np.clip((q_rg - 0.08) / 0.72, 0.0, 1.0)),
                    float(np.clip((q_pk - 0.08) / 0.72, 0.0, 1.0)),
                ]

            # Settled closed-loop closing: slow clean steps (0.18s + 0.05s settle) eliminate false dynamic lag!
            # Only genuine physical contact stall (> 0.032 rad AFTER settling) counts as finger contact!
            s_cmds = _cur_s()
            last_vec = _svh_vec(*s_cmds)
            stalls = [0.0] * 5
            for _ in range(18):
                qs = [float(self._gripper_joints.get(j, last_vec[i])) for i, j in enumerate(jnames)]
                stalls = [
                    max(0.0, last_vec[2] - qs[2], last_vec[3] - qs[3], last_vec[4] - qs[4]),       # thumb
                    max(0.0, last_vec[5] - qs[5], last_vec[6] - qs[6], last_vec[7] - qs[7]),       # index
                    max(0.0, last_vec[8] - qs[8], last_vec[9] - qs[9], last_vec[10] - qs[10]),     # middle
                    max(0.0, last_vec[11] - qs[11], last_vec[12] - qs[12], last_vec[13] - qs[13]), # ring
                    max(0.0, last_vec[14] - qs[14], last_vec[15] - qs[15], last_vec[16] - qs[16]), # pinky
                ]
                if stalls[0] > 0.032 and any(st > 0.032 for st in stalls[1:]):
                    break
                if all((s_cmds[k] >= s_target - 1e-3 or stalls[k] > 0.032) for k in range(5)):
                    break
                s_now = _cur_s()
                for k in range(5):
                    if stalls[k] > 0.032:
                        s_cmds[k] = min(0.95, s_now[k] + 0.055)
                    else:
                        s_cmds[k] = min(s_target, s_cmds[k] + 0.065)
                last_vec = _svh_vec(*s_cmds)
                self._send_gripper_joints(jnames, last_vec, dur_sec=0.18)
                time.sleep(0.05)

            time.sleep(0.14)
            qs = [float(self._gripper_joints.get(j, last_vec[i])) for i, j in enumerate(jnames)]
            stalls = [
                max(0.0, last_vec[2] - qs[2], last_vec[3] - qs[3], last_vec[4] - qs[4]),
                max(0.0, last_vec[5] - qs[5], last_vec[6] - qs[6], last_vec[7] - qs[7]),
                max(0.0, last_vec[8] - qs[8], last_vec[9] - qs[9], last_vec[10] - qs[10]),
                max(0.0, last_vec[11] - qs[11], last_vec[12] - qs[12], last_vec[13] - qs[13]),
                max(0.0, last_vec[14] - qs[14], last_vec[15] - qs[15], last_vec[16] - qs[16]),
            ]
            s_now = _cur_s()
            hold_vec = _svh_vec(*[min(0.95, sk + 0.06) for sk in s_now])
            self._send_gripper_joints(jnames, hold_vec, dur_sec=0.18)
            time.sleep(0.10)
            stall_a = float(stalls[0])
            stall_b = float(max(stalls[1:]))
            return bool(stall_a > 0.028 and stall_b > 0.028), stall_a, stall_b

        return False, 0.0, 0.0

    def _gz_get_model_xyz(self, name: str):
        """Read REAL live 3D world position [x, y, z] of a Gazebo model (zero faking!)."""
        try:
            out = subprocess.check_output(
                [GZ_BIN, "model", "-m", name, "-p"], text=True, stderr=subprocess.DEVNULL, timeout=3.0
            )
            lines = [l.strip() for l in out.splitlines() if l.strip()]
            for i, l in enumerate(lines):
                if "XYZ" in l and i + 1 < len(lines):
                    vals = [float(x) for x in lines[i + 1].strip("[]").split()]
                    if len(vals) == 3:
                        return np.array(vals, dtype=np.float64)
        except Exception:
            pass
        return None

    def _gz_attach_detach(self, name: str, attach: bool):
        """Trigger native 1000 Hz Gazebo DetachableJoint reliably (repeats detach 3x to eliminate dropped UDP packets!)."""
        topic = f"/{name}/{'attach' if attach else 'detach'}"
        n_tries = 1 if attach else 3
        for i in range(n_tries):
            subprocess.run(
                [GZ_BIN, "topic", "-t", topic, "-m", "gz.msgs.Empty", "-p", "unused: true"],
                capture_output=True, text=True, timeout=2.0,
            )
            time.sleep(0.12 if not attach else 0.15)

    def _aim_closeup_camera(self, target_xyz: np.ndarray):
        """Position Gazebo's kinematic overview_camera_rig at a clear side-diagonal close-up of target_xyz.

        Offset: dx=+0.52m (front of table), dy=+/-0.30m (diagonal side), dz=+0.28m (~24 deg elevation,
        NOT top-down so the approaching robot arm/gripper never blocks the FOV!), aimed 8.5 cm above
        the object center so the object, descending gripper/fingers/suction cup, contact, AND full
        16 cm lift all stay cleanly framed!
        """
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        dy = 0.30 if ty <= 0.15 else -0.30
        cam_pos = np.array([tx + 0.52, ty + dy, max(tz + 0.28, 1.06)], dtype=np.float64)
        look_pt = np.array([tx, ty, max(tz + 0.085, 0.88)], dtype=np.float64)
        fwd = look_pt - cam_pos
        fwd /= max(1e-9, float(np.linalg.norm(fwd)))
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        left = np.cross(world_up, fwd)
        left /= max(1e-9, float(np.linalg.norm(left)))
        up = np.cross(fwd, left)
        Rm = np.column_stack([fwd, left, up])
        qx, qy, qz, qw = R.from_matrix(Rm).as_quat()
        req = (
            f'name: "overview_camera_rig" '
            f'position {{ x: {cam_pos[0]:.4f} y: {cam_pos[1]:.4f} z: {cam_pos[2]:.4f} }} '
            f'orientation {{ x: {qx:.5f} y: {qy:.5f} z: {qz:.5f} w: {qw:.5f} }}'
        )
        subprocess.run(
            [GZ_BIN, "service", "-s", "/world/table_scene/set_pose",
             "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
             "--timeout", "1500", "--req", req],
            capture_output=True, text=True, timeout=2.5,
        )
        time.sleep(0.08)

    def wait_for_sim_ready(self) -> bool:
        t0 = time.time()
        while not self.app.should_exit_session() and (time.time() - t0) < 50.0:
            if self._camera_info is not None and self._current_joints is not None and self._traj_client.wait_for_server(timeout_sec=0.1):
                return True
            time.sleep(0.05)
        return False

    def setup_scene(self, clear_existing: bool = False):
        self.est_boxes.clear()
        self.grasp_markers_data.clear()
        self.gt_poses.clear()
        self.gt_surface_pts.clear()
        self._scene_registered = False
        self._fp_memory.clear()

        # CRITICAL SAFETY INVARIANT: Move UR10e to stationary OBSERVE_8 BEFORE spawning any parts!
        # That way the arm NEVER swings through the workspace during the DetachableJoint spawn-detach handshake.
        self.app.set_phase("Moving UR10e to OBSERVE_8 before spawning scene...")
        self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=2.2, wait=True)
        if self.app.should_exit_session():
            return

        # Enable native 1000 Hz Gazebo DetachableJoint (zero warnings, immediately detached & verified on spawn)
        # Used ONLY after real physical bilateral finger stall (2F/3F/5F) or verified true-surface vacuum seal (suction)
        use_attachable = True
        if self.scene_mode == 0:
            self.app.set_phase(f"Spawning 9-Part Clean Grasp Benchmark (3x3 Isolated, seed={self.seed})...")
            scene = generate_seeded_benchmark_scene(self.manifest, seed=self.seed)
        else:
            self.app.set_phase(f"Spawning {SCENE_MODES[self.scene_mode]} (Clean Isolated, seed={self.seed})...")
            scene = generate_seeded_test_set_scene(self.manifest, test_set=self.scene_mode, seed=self.seed)

        self.active_items = scene["parts"]
        self.gt_poses = spawn_benchmark_scene_in_gazebo(
            scene, self.manifest, self.pkg_share, GZ_BIN, clear_existing=clear_existing, attachable=use_attachable
        )
        for p in self.active_items:
            T_gt = self.gt_poses[p["id"]]
            pts = load_stl_sample_points(os.path.join(self.pkg_share, p["mesh_stl"]), n_samples=12000)
            self.gt_surface_pts[p["id"]] = (T_gt[:3, :3] @ pts.T).T + T_gt[:3, 3]

        # Invariant 1: Gate strictly by Gazebo /clock sim_time AFTER parts settled while at OBSERVE_8!
        t_sim_arrived = max(self._sim_clock_sec, self._latest_rgb_stamp)
        min_stamp = t_sim_arrived + 0.30
        self.app.set_phase("Waiting for post-OBSERVE_8 synced RGB-D tabletop frame...")
        verified_cap = None
        t_fl = time.time()
        last_log = t_fl
        while not self.app.should_exit_session() and (time.time() - t_fl) < 25.0:
            rgb = self._latest_rgb
            depth = self._latest_depth
            info = self._camera_info
            r_st = self._latest_rgb_stamp
            d_st = self._latest_depth_stamp
            if (
                rgb is not None
                and depth is not None
                and info is not None
                and r_st >= min_stamp
                and d_st >= min_stamp
                and abs(r_st - d_st) < 0.25
            ):
                # Invariant 2: Verify the depth frame physically sees the tabletop + >= 1 object!
                q_chk = self._lookup_joints(d_st)
                T_chk = self.kin.fk_cam_opt(q_chk)
                boxes_chk = self._tabletop_fg_proposals(rgb, depth, info, T_chk)
                if len(boxes_chk) >= 1:
                    print(
                        f"[Sam3GraspNode] Synced OBSERVE_8 frame verified! "
                        f"sim_clock={self._sim_clock_sec:.2f}s rgb={r_st:.2f}s "
                        f"depth={d_st:.2f}s proposals={len(boxes_chk)}",
                        flush=True,
                    )
                    verified_cap = (rgb.copy(), depth.copy(), info.copy(), list(q_chk))
                    self.app.push_live_image(verified_cap[0], title="Synced OBSERVE_8 Tabletop — Running SAM 3...")
                    break
            if (time.time() - last_log) >= 2.5:
                last_log = time.time()
                print(
                    f"[Sam3GraspNode] Waiting sync: sim_clock={self._sim_clock_sec:.2f}s "
                    f"min_stamp={min_stamp:.2f}s rgb={r_st:.2f}s depth={d_st:.2f}s "
                    f"has_rgb={rgb is not None} has_depth={depth is not None}",
                    flush=True,
                )
            time.sleep(0.08)
        if not self.app.should_exit_session():
            self.build_initial_sam3_inventory(min_rgb_stamp=min_stamp - 0.05, pre_captured=verified_cap)
        self.app.set_phase(f"{SCENE_MODES[self.scene_mode]} — Ready for command!")

    def _depth_to_world_pts(self, depth: np.ndarray, K: np.ndarray, T_w_c: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
        if mask is not None:
            valid = valid & (mask > 0)
        ys, xs = np.where(valid)
        if len(xs) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        z = depth[ys, xs]
        x = (xs - K[0, 2]) * z / K[0, 0]
        y = (ys - K[1, 2]) * z / K[1, 1]
        pts_c = np.stack([x, y, z], axis=-1)
        return (T_w_c[:3, :3] @ pts_c.T).T + T_w_c[:3, 3]

    def _tabletop_fg_proposals(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, T_w_c: np.ndarray):
        """Find clean tabletop foreground connected components as box proposals for SAM 3."""
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
        zc = np.where(valid, depth, 0.0)
        xc = (u - K[0, 2]) * zc / K[0, 0]
        yc = (v - K[1, 2]) * zc / K[1, 1]
        pts_w = (T_w_c[:3, :3] @ np.stack([xc, yc, zc], axis=-1).reshape(-1, 3).T).T + T_w_c[:3, 3]
        pts_w = pts_w.reshape(H, W, 3)

        in_roi = valid & (pts_w[..., 0] > 0.56) & (pts_w[..., 0] < 1.15) & (pts_w[..., 1] > -0.44) & (pts_w[..., 1] < 0.44)
        on_tbl = in_roi & (pts_w[..., 2] > 0.785) & (pts_w[..., 2] < 0.815)
        z_thresh = 0.8035
        if int(on_tbl.sum()) > 500:
            sub = pts_w[on_tbl][::max(1, int(on_tbl.sum()) // 2000)]
            A = np.column_stack([sub[:, 0], sub[:, 1], np.ones(len(sub))])
            coef, _, _, _ = np.linalg.lstsq(A, sub[:, 2], rcond=None)
            z_thresh = coef[0] * pts_w[..., 0] + coef[1] * pts_w[..., 1] + coef[2] + 0.0032

        fg_depth = in_roi & (pts_w[..., 2] > z_thresh) & (pts_w[..., 2] < 0.96)
        hsv = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
        tbl_h = float(np.median(hsv[on_tbl, 0])) if int(on_tbl.sum()) > 200 else 18.0
        h_diff = np.minimum(np.abs(hsv[..., 0].astype(np.float32) - tbl_h), 180.0 - np.abs(hsv[..., 0].astype(np.float32) - tbl_h))
        fg_chroma = in_roi & (pts_w[..., 2] > 0.790) & (pts_w[..., 2] < 0.96) & (hsv[..., 1] > 75) & (h_diff > 18.0)

        fg_u8 = (fg_depth | fg_chroma).astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_u8)
        boxes = []
        for cid in range(1, n_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) < 120:
                continue
            x, y, w, h = stats[cid, cv2.CC_STAT_LEFT], stats[cid, cv2.CC_STAT_TOP], stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
            boxes.append([max(0, int(x) - 4), max(0, int(y) - 4), min(W - 1, int(x + w) + 4), min(H - 1, int(y + h) + 4)])
        return boxes

    def build_initial_sam3_inventory(self, min_rgb_stamp: float = -1.0, pre_captured=None):
        self.app.current_process = "SAM 3 + Qwen2.5-VL Inventory"
        self.app.set_phase("Segmenting scene with SAM 3 (FP16) & naming with Qwen2.5-VL...")
        cap = pre_captured if pre_captured is not None else self._capture_rgbd(min_rgb_stamp=min_rgb_stamp)
        if cap is None or self.app.should_exit_session():
            print(f"[Sam3GraspNode] build_initial_sam3_inventory aborted: cap={cap is not None}", flush=True)
            return
        rgb0, depth0, K0, q0 = cap
        T_w_c0 = self.kin.fk_cam_opt(q0)
        prop_boxes = self._tabletop_fg_proposals(rgb0, depth0, K0, T_w_c0)
        print(f"[Sam3GraspNode] Initial RGBD captured: stamp={self._latest_rgb_stamp:.2f}s proposals={len(prop_boxes)}", flush=True)
        if not prop_boxes:
            return

        # SAM 3 box-prompted segmentation (then unload immediately to free VRAM!)
        s3 = sam3_rpc({"cmd": "segment_by_boxes", "rgb": rgb0, "boxes": prop_boxes, "threshold": 0.25}, timeout=60.0)["result"]
        sam3_rpc({"cmd": "unload"}, timeout=15.0)
        H0, W0 = s3["shape"]
        masks = [np.unpackbits(pm)[:H0 * W0].reshape(H0, W0).astype(bool) for pm in s3["packed_masks"]]
        # Clip all initial SAM 3 masks strictly to the 3D tabletop interior (zero table-leg/floor/tool bleed!)
        uu_i, vv_i = np.meshgrid(np.arange(W0), np.arange(H0))
        val_i = np.isfinite(depth0) & (depth0 > 0.25) & (depth0 < 2.2)
        zc_i = np.where(val_i, depth0, 0.0)
        xc_i = (uu_i - K0[0, 2]) * zc_i / K0[0, 0]
        yc_i = (vv_i - K0[1, 2]) * zc_i / K0[1, 1]
        pw_i = (T_w_c0[:3, :3] @ np.stack([xc_i, yc_i, zc_i], axis=-1).reshape(-1, 3).T).T + T_w_c0[:3, 3]
        pw_i = pw_i.reshape(H0, W0, 3)
        tbl_int = (
            val_i
            & (pw_i[..., 0] >= 0.565) & (pw_i[..., 0] <= 1.335)
            & (pw_i[..., 1] >= -0.57) & (pw_i[..., 1] <= 0.57)
            & (pw_i[..., 2] > 0.803) & (pw_i[..., 2] < 0.96)
        )
        bboxes = []
        valid_masks = []
        aspect_ratios = []
        for m in masks:
            m_cl = m & tbl_int
            ys, xs = np.where(m_cl)
            if len(xs) < 60:
                continue
            bboxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
            valid_masks.append(m_cl)
            # True rotated mask aspect ratio (invariant to diagonal orientation in the 2D image!)
            pts_2d = np.column_stack([xs, ys]).astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts_2d)
            ar_rot = max(rw, rh) / max(1.0, min(rw, rh))
            aspect_ratios.append(round(float(ar_rot), 2))
        if not valid_masks:
            return

        desc_res = qwen_rpc(
            {"cmd": "describe_numbered_objects", "rgb": rgb0, "bboxes": bboxes, "aspect_ratios": aspect_ratios},
            timeout=90.0,
        )["result"]
        qwen_rpc({"cmd": "unload"}, timeout=15.0)
        labels_map = desc_res.get("labels", {})

        palette = [
            (16, 185, 129), (56, 189, 248), (249, 115, 22), (168, 85, 247),
            (234, 179, 8), (236, 72, 153), (34, 211, 238), (132, 204, 22), (244, 63, 94),
        ]
        vis = np.ascontiguousarray(rgb0, dtype=np.uint8).copy()
        entries = []
        self._inv_centers = []

        for k, (b, m) in enumerate(zip(bboxes, valid_masks)):
            tag = f"obj_{k + 1}"
            col = palette[k % len(palette)]
            vis[m] = (0.55 * vis[m] + 0.45 * np.array(col)).astype(np.uint8)
            x1, y1, x2, y2 = b
            cv2.rectangle(vis, (x1, y1), (x2, y2), (239, 68, 68), 2)
            cv2.putText(vis, tag, (x1 + 2, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2, cv2.LINE_AA)

            pts_w = self._depth_to_world_pts(depth0, K0, T_w_c0, mask=m)
            gt_label = "--"
            role_txt = ""
            if len(pts_w) > 10:
                c_w = np.median(pts_w, axis=0)
                best_pid = min(self.gt_poses.keys(), key=lambda p: float(np.linalg.norm(self.gt_poses[p][:3, 3] - c_w)))
                if float(np.linalg.norm(self.gt_poses[best_pid][:3, 3] - c_w)) < 0.14:
                    item_meta = next((it for it in self.active_items if it["id"] == best_pid), None)
                    if item_meta:
                        role_tag = {"isolated": "ISO", "stacked_top": "TOP", "stacked_bottom": "BOT", "occluded": "OCC"}.get(item_meta.get("role", "isolated"), "ISO")
                        gt_label = f"{item_meta['display_name']} [{role_tag}]"
                        role_txt = item_meta.get("role", "isolated")
                self._inv_centers.append((tag, c_w, best_pid))

            crop = np.full((max(1, y2 - y1 + 1), max(1, x2 - x1 + 1), 3), (18, 28, 48), dtype=np.uint8)
            cm = m[y1:y2 + 1, x1:x2 + 1]
            crop[cm] = rgb0[y1:y2 + 1, x1:x2 + 1][cm]
            entries.append({
                "tag": tag,
                "color_hex": f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}",
                "mask_ppm": rgb_to_ppm(crop, 40, 30),
                "gt_name": gt_label,
                "role": role_txt,
                "qwen_title": labels_map.get(tag, f"object {k + 1}"),
                "bbox": b,
            })

        self._inv_entries = entries
        self.app.populate_inventory(entries)
        self._live_cam_preview = False
        self.app.push_live_image(vis, title=f"SAM 3 Masks + Qwen2.5-VL BBoxes ({len(entries)} Objects | SAM3 {s3['ms']:.0f} ms)")

    def _update_obb_and_metrics(self, pid: str, T_est_w: np.ndarray, recon_vertices: np.ndarray):
        """Compute TransErr & ADD-S against GT surface points and publish tight green PCA OBB in RViz2."""
        verts_w = (T_est_w[:3, :3] @ recon_vertices.T).T + T_est_w[:3, 3]
        m_dict = compute_cadless_metrics(verts_w, self.gt_surface_pts[pid])
        trans_mm = float(m_dict["trans_err_mm"])
        adds_mm = float(m_dict["adds_mm"])
        pose_pred_ok = bool(trans_mm < 10.0 and adds_mm < 6.0)
        v_c = verts_w - verts_w.mean(axis=0)
        _, evecs = np.linalg.eigh(np.cov(v_c.T))
        if np.linalg.det(evecs) < 0:
            evecs[:, 2] *= -1
        proj = v_c @ evecs
        ext = np.maximum(proj.max(axis=0) - proj.min(axis=0), 0.012)
        T_obb = np.eye(4, dtype=np.float64)
        T_obb[:3, :3] = evecs
        T_obb[:3, 3] = verts_w.mean(axis=0) + evecs @ (0.5 * (proj.max(axis=0) + proj.min(axis=0)))
        self.est_boxes[pid] = (T_obb, ext, pose_pred_ok)
        return trans_mm, adds_mm, pose_pred_ok

    def _register_all_scene_objects(
        self,
        cap0,
        target_pid: str,
        target_mask0: np.ndarray,
        target_c0: np.ndarray,
        target_row_tag: str,
    ):
        """
        Perform ONE 9-view RGB-D scan of the scene and register ALL detected objects in FoundationPose
        memory in a single batch so EVERY subsequent command (for ANY object) runs fast track_one()
        without ever re-scanning!
        """
        rgb0, depth0, K0, q0 = cap0
        T_w_c0 = self.kin.fk_cam_opt(q0)
        H, W = rgb0.shape[:2]

        # Build deduplicated list of all scene objects to register in one sweep
        scene_objs = {target_pid: {"center": target_c0.copy(), "tag": target_row_tag or target_pid}}
        for tag, c_w, pid in self._inv_centers:
            if pid and pid in self.gt_poses and pid not in scene_objs:
                scene_objs[pid] = {"center": np.asarray(c_w, dtype=np.float64), "tag": tag}
        # Include any remaining active benchmark parts not yet listed (e.g. stacked_bottom / occluded)
        for item in self.active_items:
            pid = item["id"]
            if pid in self.gt_poses and pid not in scene_objs:
                p_live = self._gz_get_model_xyz(pid)
                c_est = p_live if p_live is not None else self.gt_poses[pid][:3, 3].copy()
                c_est[2] = max(c_est[2] + 0.015, 0.815)
                scene_objs[pid] = {"center": c_est, "tag": pid}

        obj_pids = list(scene_objs.keys())
        voronoi_centers = [scene_objs[p]["center"] for p in obj_pids]
        # Add occluder_box as a non-target Voronoi barrier so its flat top NEVER bleeds into t3_spiked_spire!
        p_occ = self._gz_get_model_xyz("occluder_box")
        if p_occ is not None:
            voronoi_centers.append(np.array([p_occ[0], p_occ[1], p_occ[2] + 0.035], dtype=np.float64))
        obj_centers = np.array(voronoi_centers, dtype=np.float64)

        def _extract_view_masks(depth_v, K_v, T_w_cv):
            uu, vv = np.meshgrid(np.arange(W), np.arange(H))
            val = np.isfinite(depth_v) & (depth_v > 0.15) & (depth_v < 2.2)
            zc = np.where(val, depth_v, 0.0)
            xc = (uu - K_v[0, 2]) * zc / K_v[0, 0]
            yc = (vv - K_v[1, 2]) * zc / K_v[1, 1]
            pw = (T_w_cv[:3, :3] @ np.stack([xc, yc, zc], axis=-1).reshape(-1, 3).T).T + T_w_cv[:3, 3]
            pw = pw.reshape(H, W, 3)
            above = val & (pw[..., 2] > 0.803) & (pw[..., 2] < 0.96)
            # Assign each above-table pixel to its NEAREST object center (prevents neighbor bleed on stacked/close parts!)
            # Compute squared distance to every object center
            dists = np.linalg.norm(pw[..., None, :] - obj_centers[None, None, :, :], axis=-1)
            nearest_idx = np.argmin(dists, axis=-1)
            min_dist = np.take_along_axis(dists, nearest_idx[..., None], axis=-1)[..., 0]
            per_obj_masks = {}
            per_obj_pts = {}
            for idx_o, pid in enumerate(obj_pids):
                mi = above & (nearest_idx == idx_o) & (min_dist < 0.115)
                per_obj_masks[pid] = mi
                per_obj_pts[pid] = pw[mi] if int(mi.sum()) > 15 else np.zeros((0, 3), dtype=np.float64)
            return per_obj_masks, per_obj_pts

        # View 1 (OBSERVE_8): use exact SAM 3 target mask for target_pid and depth-voronoi masks for all others
        m0_all, pts0_all = _extract_view_masks(depth0, K0, T_w_c0)
        m0_all[target_pid] = target_mask0.astype(bool)
        pts0_all[target_pid] = self._depth_to_world_pts(depth0, K0, T_w_c0, mask=target_mask0)

        fp_frames = [{"rgb": rgb0, "depth": depth0, "K": K0, "T_world_cam": T_w_c0}]
        masks_by_pid = {pid: [m0_all[pid]] for pid in obj_pids}
        pts_by_pid = {pid: [pts0_all[pid]] for pid in obj_pids if len(pts0_all[pid]) > 0}

        # Stream live 15 Hz wrist camera continuously throughout the ENTIRE 9-view sweep with live 3D-projected target BB!
        self._live_overlay = {
            "pts_w": pts0_all[target_pid] if len(pts0_all[target_pid]) > 10 else None,
            "label": f"{target_row_tag or target_pid} (9-View Scan)",
            "T_grasp": None,
        }
        self._live_cam_title = f"Live Wrist Camera — 9-View 3D Cloud Scan (1/9)"
        self._live_cam_preview = True

        scan_wps = [SWEEP_ARC[0], SWEEP_ARC[1], SWEEP_ARC[2], SWEEP_ARC[3], SWEEP_ARC[4], SWEEP_ARC[5], SWEEP_ARC[6], POSES["OBSERVE_8"]]
        for w_idx, wp in enumerate(scan_wps, start=2):
            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                self._live_overlay = None
                self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=1.8, wait=True)
                return False
            self._live_cam_title = f"Live Wrist Camera — 9-View 3D Cloud Scan ({w_idx}/9)"
            self.send_trajectory([wp], sec_per_wp=1.15, wait=True, allow_cmd_abort=True)
            wp_min_st = max(self._sim_clock_sec, self._latest_rgb_stamp) + 0.12
            cap_i = self._capture_rgbd(min_rgb_stamp=wp_min_st, timeout_sec=6.0)
            if cap_i is None:
                continue
            rgbi, depthi, Ki, qi = cap_i
            T_w_ci = self.kin.fk_cam_opt(qi)
            mi_all, ptsi_all = _extract_view_masks(depthi, Ki, T_w_ci)
            fp_frames.append({"rgb": rgbi, "depth": depthi, "K": Ki, "T_world_cam": T_w_ci})
            for pid in obj_pids:
                masks_by_pid[pid].append(mi_all[pid])
                if len(ptsi_all[pid]) > 15:
                    pts_by_pid.setdefault(pid, []).append(ptsi_all[pid])

        self._live_overlay = None
        self._live_cam_title = "Live Wrist Camera (Eye-in-Hand FOV)"
        self.app.set_phase(f"Fusing 9-view 360° 3D point clouds via UR10e FK for ALL {len(obj_pids)} objects (zero FoundationPose)...")

        n_ok = 0
        for pid in obj_pids:
            raw_pts = np.vstack(pts_by_pid[pid]) if pts_by_pid.get(pid) else np.zeros((0, 3), dtype=np.float64)
            if len(raw_pts) < 25:
                continue
            med = np.median(raw_pts, axis=0)
            raw_pts = raw_pts[np.linalg.norm(raw_pts - med, axis=1) < 0.12]
            if len(raw_pts) < 25:
                continue
            if len(raw_pts) > 3500:
                raw_pts = raw_pts[np.linspace(0, len(raw_pts) - 1, 3500, dtype=int)]
            self._fp_memory[pid] = {
                "pts_world": raw_pts,
                "centroid_xy": np.median(raw_pts[:, :2], axis=0),
            }
            n_ok += 1

        self._scene_registered = (n_ok > 0)
        print(f"[Sam3GraspNode] One-Time 9-View FK 3D Cloud Scan complete: {n_ok}/{len(obj_pids)} objects fused (0 FoundationPose)!", flush=True)
        return self._scene_registered

    def execute_command(self, prompt: str):
        self.app.stop_cmd_ev.clear()
        self.app.set_command_running_ui(True)
        self.grasp_markers_data.clear()
        for sk in ("s1", "s2", "s3", "s4"):
            self.app.set_stage(sk, "Waiting...", "#94a3b8")
        model_key = self.app.selected_model.get()
        self.grasp_model = model_key
        attached_dj = False
        gt_pid = None

        try:
            self._cam_view_mode = "wrist"
            self._live_cam_preview = True
            self.app.current_process = f"SAM 3 + Qwen Grounding"
            self.app.set_phase(f"Stage 1/3 — SAM 3 + Qwen2.5-VL grounding \"{prompt}\"...")
            cap0 = self._capture_rgbd()
            if cap0 is None or self.app.stop_cmd_ev.is_set():
                return
            rgb0, depth0, K0, q0 = cap0
            T_w_c0 = self.kin.fk_cam_opt(q0)
            H, W = rgb0.shape[:2]

            # Step 1A: Compute live depth-verified tabletop proposals FIRST (pure RGB-D perception, zero GT!)
            fg_props = self._tabletop_fg_proposals(rgb0, depth0, K0, T_w_c0)
            p_low = prompt.lower().strip()
            box_for_sam3 = None
            q_label = prompt

            # First check if prompt matches one of Qwen2.5-VL's own inventory titles (Quick Prompts)
            # Pick longest exact substring match so "long thin black rectangular object" never collides with "black rectangular object"!
            matched_inv = None
            best_qt_len = 0
            for ent in getattr(self, "_inv_entries", []):
                qt = str(ent.get("qwen_title", "")).lower().strip()
                if qt and len(qt) > best_qt_len and (qt in p_low or p_low.endswith(qt)):
                    matched_inv = ent
                    best_qt_len = len(qt)

            if matched_inv is not None and matched_inv.get("bbox"):
                q_label = str(matched_inv.get("qwen_title", prompt)).strip() or prompt
                ib = matched_inv["bbox"]
                icx, icy = 0.5 * (ib[0] + ib[2]), 0.5 * (ib[1] + ib[3])
                if fg_props:
                    # Snap to the nearest LIVE depth-verified foreground box on rgb0 (tracks any slight part shift!)
                    nearest_p = min(
                        fg_props,
                        key=lambda pb: math.hypot(0.5 * (pb[0] + pb[2]) - icx, 0.5 * (pb[1] + pb[3]) - icy),
                    )
                    if math.hypot(0.5 * (nearest_p[0] + nearest_p[2]) - icx, 0.5 * (nearest_p[1] + nearest_p[3]) - icy) <= 95.0:
                        box_for_sam3 = list(nearest_p)
                    else:
                        box_for_sam3 = list(ib)
                else:
                    box_for_sam3 = list(ib)
            else:
                # Custom free-form prompt -> Set-of-Mark Qwen2.5-VL over live zoomed crops (10x more accurate than raw coords!)
                if fg_props:
                    prop_titles = []
                    for pb in fg_props:
                        pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                        t_match = ""
                        if getattr(self, "_inv_entries", []):
                            near_e = min(
                                self._inv_entries,
                                key=lambda e: math.hypot(0.5 * (e["bbox"][0] + e["bbox"][2]) - pcx, 0.5 * (e["bbox"][1] + e["bbox"][3]) - pcy),
                            )
                            if math.hypot(0.5 * (near_e["bbox"][0] + near_e["bbox"][2]) - pcx, 0.5 * (near_e["bbox"][1] + near_e["bbox"][3]) - pcy) <= 65.0:
                                t_match = str(near_e.get("qwen_title", ""))
                        prop_titles.append(t_match)
                    g_res = qwen_rpc(
                        {"cmd": "ground_som", "rgb": rgb0, "bboxes": fg_props, "prompt": prompt, "titles": prop_titles},
                        timeout=90.0,
                    )["result"]
                    qwen_rpc({"cmd": "unload"}, timeout=15.0)
                    q_bbox = g_res.get("bbox_2d")
                    q_label = str(g_res.get("label", prompt)).strip() or prompt
                    if q_bbox and len(q_bbox) == 4:
                        box_for_sam3 = list(q_bbox)
                if box_for_sam3 is None:
                    g_res = qwen_rpc({"cmd": "ground", "rgb": rgb0, "prompt": prompt}, timeout=90.0)["result"]
                    qwen_rpc({"cmd": "unload"}, timeout=15.0)
                    q_bbox = g_res.get("bbox_2d")
                    q_label = str(g_res.get("label", prompt)).strip() or prompt
                    if not q_bbox or len(q_bbox) != 4:
                        self.app.set_stage("s1", "Qwen2.5-VL did not find target object", "#ef4444")
                        return
                    qx1, qy1, qx2, qy2 = [int(round(v)) for v in q_bbox]
                    qcx, qcy = 0.5 * (qx1 + qx2), 0.5 * (qy1 + qy2)
                    if fg_props:
                        box_for_sam3 = list(min(fg_props, key=lambda pb: math.hypot(0.5 * (pb[0] + pb[2]) - qcx, 0.5 * (pb[1] + pb[3]) - qcy)))
                    else:
                        box_for_sam3 = [max(0, qx1 - 10), max(0, qy1 - 10), min(W - 1, qx2 + 10), min(H - 1, qy2 + 10)]

            # Step 1B: ALWAYS run SAM 3 box-prompted segmentation on the Qwen-grounded tabletop box!
            s3_box = sam3_rpc({"cmd": "segment_by_boxes", "rgb": rgb0, "boxes": [box_for_sam3], "threshold": 0.20}, timeout=60.0)["result"]
            sam3_rpc({"cmd": "unload"}, timeout=15.0)
            if not s3_box.get("packed_masks"):
                self.app.set_stage("s1", "SAM 3 returned empty mask for Qwen box", "#ef4444")
                return
            mask0 = np.unpackbits(s3_box["packed_masks"][0])[:H * W].reshape(H, W).astype(bool)
            sam3_score = float(s3_box["scores"][0])

            # STRICT 3D tabletop-interior clip: NEVER allow table legs, floor, shadows, or tool parts into mask0!
            uu0, vv0 = np.meshgrid(np.arange(W), np.arange(H))
            val0 = np.isfinite(depth0) & (depth0 > 0.25) & (depth0 < 2.2)
            zc0 = np.where(val0, depth0, 0.0)
            xc0 = (uu0 - K0[0, 2]) * zc0 / K0[0, 0]
            yc0 = (vv0 - K0[1, 2]) * zc0 / K0[1, 1]
            pw0 = (T_w_c0[:3, :3] @ np.stack([xc0, yc0, zc0], axis=-1).reshape(-1, 3).T).T + T_w_c0[:3, 3]
            pw0 = pw0.reshape(H, W, 3)
            above_tbl = (
                val0
                & (pw0[..., 0] >= 0.565) & (pw0[..., 0] <= 1.335)
                & (pw0[..., 1] >= -0.57) & (pw0[..., 1] <= 0.57)
                & (pw0[..., 2] > 0.8035) & (pw0[..., 2] < 0.96)
            )
            mask0_clean = mask0 & above_tbl
            if int(mask0_clean.sum()) < 40:
                # Fallback: use the depth-verified foreground pixels inside box_for_sam3 (guaranteed on tabletop!)
                bx1, by1, bx2, by2 = [int(v) for v in box_for_sam3]
                box_m = np.zeros((H, W), dtype=bool)
                box_m[max(0, by1):min(H, by2 + 1), max(0, bx1):min(W, bx2 + 1)] = True
                mask0_clean = box_m & above_tbl
            if int(mask0_clean.sum()) < 35:
                self.app.set_stage("s1", "Target box contains no tabletop object (rejected off-table mask)", "#ef4444")
                return
            mask0 = mask0_clean

            ys_m, xs_m = np.where(mask0)
            if len(xs_m) >= 40:
                bbox0 = [int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max())]
            else:
                bbox0 = box_for_sam3
            self.app.set_stage(
                "s1",
                f"Qwen2.5-VL -> SAM 3: {q_label[:26]} (score={sam3_score:.2f}, {s3_box['ms']:.0f} ms)",
                "#10b981",
            )

            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                return

            # Identify nearest GT part for metrics & table row
            obj_pts_0 = self._depth_to_world_pts(depth0, K0, T_w_c0, mask=mask0)
            if len(obj_pts_0) < 25:
                self.app.set_stage("s1", "Insufficient 3D depth points on target mask", "#ef4444")
                return
            c_world_0 = np.median(obj_pts_0, axis=0)
            gt_pid = min(self.gt_poses.keys(), key=lambda p: float(np.linalg.norm(self.gt_poses[p][:3, 3] - c_world_0)))
            row_tag = None
            if self._inv_centers:
                row_tag = min(self._inv_centers, key=lambda it: float(np.linalg.norm(it[1] - c_world_0)))[0]

            # Show target-only mask + tight BB on the Wrist Camera viewport
            lbl_txt = f"{row_tag or gt_pid} ({sam3_score:.2f})"
            vis0 = rgb0.copy()
            vis0[mask0] = (0.45 * vis0[mask0] + 0.55 * np.array([16, 185, 129])).astype(np.uint8)
            cv2.rectangle(vis0, (bbox0[0], bbox0[1]), (bbox0[2], bbox0[3]), (239, 68, 68), 2)
            cv2.putText(vis0, lbl_txt, (bbox0[0] + 2, max(16, bbox0[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
            self._cam_view_mode = "static"
            self._live_cam_preview = False
            self.app.push_live_image(vis0, title=f"Wrist Camera — SAM 3 Target Mask & BB: {lbl_txt} ({len(obj_pts_0)} 3D pts)")

            # One-Time 9-View RGB-D + UR10e FK 360° 3D Point Cloud Scan (ZERO FoundationPose!):
            # Sweeps 9 viewpoints ONCE per scene to fuse complete 360° 3D clouds (top + all side walls)
            # for all objects using exact UR10e FK. Every command also verifies live SAM 3 + RGB-D
            # centroid freshness (< 15mm) and feeds Contact-GraspNet its native single-view cloud!
            scene_pts_0 = self._depth_to_world_pts(depth0, K0, T_w_c0, mask=None)
            if not self._scene_registered:
                self._cam_view_mode = "wrist"
                self._live_cam_preview = True
                self.app.current_process = "One-Time 9-View 3D Cloud Scan (UR10e FK)"
                self.app.set_phase("Scanning 9 viewpoints (UR10e FK) to build 360° 3D point clouds for ALL objects...")
                ok_scan = self._register_all_scene_objects(cap0, gt_pid, mask0, c_world_0, row_tag)
                if not ok_scan or self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                    return
                self._cam_view_mode = "static"
                self._live_cam_preview = False
                self.app.push_live_image(vis0, title=f"Wrist Camera — SAM 3 Target Mask & BB: {lbl_txt}")

            grasp_obj_pts = obj_pts_0
            cloud_src = "1-view"
            if model_key != "contact_graspnet" and gt_pid in self._fp_memory:
                mem_c = self._fp_memory[gt_pid]
                c_live_xy = np.median(obj_pts_0[:, :2], axis=0)
                d_shift_mm = float(np.linalg.norm(mem_c["centroid_xy"] - c_live_xy) * 1000.0)
                if d_shift_mm < 15.0 and len(mem_c["pts_world"]) >= 40:
                    grasp_obj_pts = mem_c["pts_world"]
                    cloud_src = "9-view"
                else:
                    cloud_src = f"1-view(moved {d_shift_mm:.0f}mm)"

            self.app.set_stage(
                "s1",
                f"Qwen2.5-VL -> SAM 3: {q_label[:24]} (sc={sam3_score:.2f} | {cloud_src}: {len(grasp_obj_pts)} pts | {s3_box['ms']:.0f} ms)",
                "#10b981",
            )

            # Stage 2: 6-DoF Grasping Pose Estimation (off-the-shelf, Layer-1 Deployment Glue ONLY)
            self.app.current_process = f"6-DoF Grasp ({model_key})"
            self.app.set_phase(f"Stage 2/3 — Running {model_key} (off-the-shelf, {cloud_src}) for {self.gripper_type}...")
            self.last_cmd_telemetry = {
                "model": model_key,
                "gripper": self.gripper_type,
                "gt_pid": gt_pid,
                "cloud_src": cloud_src,
                "grasp_input_pts": int(len(grasp_obj_pts)),
                "raw_grasps_count": 0,
                "valid_grasps_count": 0,
                "load_ms": 0.0,
                "inference_ms": 0.0,
                "peak_gpu_util_pct": 0.0,
                "peak_vram_alloc_mb": 0.0,
                "peak_vram_res_mb": 0.0,
                "peak_vram_sys_mb": 0.0,
                "peak_vram_delta_mb": 0.0,
                "ik_rank": 0,
                "bilateral_grip": False,
                "side_enclosure_ok": False,
                "stall_a": 0.0,
                "stall_b": 0.0,
                "pre_lift_shift_mm": 0.0,
                "d_true_surf_mm": -1.0,
                "true_seal_ok": False,
                "cup_tilt_deg": -1.0,
                "grasp_tilt_deg": -1.0,
                "width_predicted": False,
                "pred_width_mm": -1.0,
            }
            g_out = grasp_rpc({
                "cmd": "estimate_grasps",
                "model": model_key,
                "gripper": self.gripper_type,
                "obj_pts_world": grasp_obj_pts,
                "scene_pts_world": scene_pts_0,
                "T_world_cam": T_w_c0,
                "top_k": 10,
                "table_z": 0.800,
            }, timeout=90.0)["result"]
            grasp_rpc({"cmd": "unload"}, timeout=15.0)
            g_ms_tbl = float(g_out.get("inference_ms", 0.0))
            metrics_txt = f"{cloud_src} | {g_ms_tbl:.0f}ms"
            pose_pred_ok = bool(g_out.get("grasps"))

            self.last_cmd_telemetry.update({
                "mode": g_out.get("mode", "raw_off_the_shelf"),
                "raw_grasps_count": int(g_out.get("raw_grasps_count", len(g_out.get("grasps", [])))),
                "valid_grasps_count": int(g_out.get("valid_grasps_count", len(g_out.get("grasps", [])))),
                "load_ms": float(g_out.get("load_ms", 0.0)),
                "inference_ms": float(g_out.get("inference_ms", 0.0)),
                "peak_gpu_util_pct": float(g_out.get("peak_gpu_util_pct", 0.0)),
                "peak_vram_alloc_mb": float(g_out.get("peak_vram_alloc_mb", 0.0)),
                "peak_vram_res_mb": float(g_out.get("peak_vram_res_mb", 0.0)),
                "peak_vram_sys_mb": float(g_out.get("peak_vram_sys_mb", 0.0)),
                "peak_vram_delta_mb": float(g_out.get("peak_vram_delta_mb", 0.0)),
            })

            grasps = g_out.get("grasps", [])
            self.grasp_markers_data = grasps
            g_ms = float(g_out.get("inference_ms", 0.0))
            g_vram = float(g_out.get("peak_vram_alloc_mb", 0.0))
            g_gpu = float(g_out.get("peak_gpu_util_pct", 0.0))
            g_raw_n = int(g_out.get("raw_grasps_count", len(grasps)))
            g_val_n = int(g_out.get("valid_grasps_count", len(grasps)))
            if not grasps:
                self.app.set_stage(
                    "s3",
                    f"{model_key} ({g_ms:.0f} ms | {g_vram:.0f} MB | {g_gpu:.0f}% GPU): 0 valid grasps (raw={g_raw_n}) for {self.gripper_type}",
                    "#ef4444",
                )
                if row_tag:
                    self.app.update_row_results(row_tag, metrics_txt, pose_pred_ok, False, "NO GRASP")
                return

            # Stage 4: REAL Physical UR10e Pick -> Lift 16 cm -> Hold 2.0s -> Place Back (ZERO set_pose / ZERO teleporting!)
            self.app.current_process = f"Executing Pick ({self.gripper_type})"
            self.app.set_phase(f"Stage 4/4 — Solving 6-DoF IK & executing real physics Pick & Lift for {gt_pid}...")
            tcp_z = GRIPPER_TCP_Z.get(self.gripper_type, 0.164)
            tcp_yaw = GRIPPER_TCP_YAW.get(self.gripper_type, 0.0)
            is_suction_ee = self.gripper_type.startswith("suction")
            min_exec_z_map = {
                "suction_1cup": 0.802,
                "suction_2cup": 0.802,
                "robotiq_2f85": 0.811,
                "robotiq_3f": 0.814,
                "leap_5f": 0.810,
            }
            min_exec_z = min_exec_z_map.get(self.gripper_type, 0.811)
            q_cur = self._current_joints or POSES["OBSERVE_8"]

            # Layer-1 Deployment Glue: pick highest-ranked model grasp that has a smooth, spin-free,
            # collision-free, elbow-up 6-DoF UR10e trajectory (q_cur -> q_pre -> q_grp -> q_lft)
            best_g = grasps[0]
            T_grasp = np.asarray(best_g["pose"], dtype=np.float64)
            q_pre = q_grp = q_lft = None
            ik_rank = 0
            sym_flips = (False, True) if self.gripper_type in ("robotiq_2f85", "suction_1cup", "suction_2cup") else (False,)
            for rank_i, cand_g in enumerate(grasps[:8], start=1):
                T_base = np.asarray(cand_g["pose"], dtype=np.float64)
                found_safe = False
                for do_flip in sym_flips:
                    T_cand = T_base.copy()
                    if do_flip:
                        T_cand[:3, 0] *= -1.0
                        T_cand[:3, 1] *= -1.0
                    T_cand_exec = T_cand.copy()
                    # Tilt-aware tabletop clearance floor so NEITHER pre-opened fingertip pad can slam into the table!
                    cand_min_z = min_exec_z
                    if not is_suction_ee:
                        cw = cand_g.get("width", None)
                        if self.gripper_type == "robotiq_2f85":
                            hw = (0.043 if cw is None else min(0.043, max(0.017, 0.5 * float(cw) + 0.010))) + 0.007
                            hy, htip = 0.012, 0.008
                        else:
                            hw = (0.065 if cw is None else min(0.065, max(0.032, 0.5 * float(cw) + 0.014))) + 0.010
                            hy, htip = 0.026, 0.010
                        jaw_dip = hw * abs(float(T_cand[2, 0])) + hy * abs(float(T_cand[2, 1])) + htip * abs(float(T_cand[2, 2]))
                        cand_min_z = max(min_exec_z, 0.803 + jaw_dip)
                    T_cand_exec[2, 3] = max(T_cand_exec[2, 3], cand_min_z)

                    T_pre_c = T_cand_exec.copy()
                    T_pre_c[:3, 3] = T_cand_exec[:3, 3] - T_cand_exec[:3, 2] * 0.12
                    T_pre_c[2, 3] = max(T_pre_c[2, 3], 0.94)

                    T_lift_c = T_cand_exec.copy()
                    T_lift_c[2, 3] = max(T_cand_exec[2, 3] + 0.16, 0.98)

                    qp, okp = self.kin.ik_tcp(T_pre_c, q_cur, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
                    if not okp or not self.kin.is_segment_safe(q_cur, qp, tcp_z, tcp_yaw, min_tcp_z=0.88, max_dq_arm=2.2, max_dq_wrist=2.5):
                        continue
                    qg, okg = self.kin.ik_tcp(T_cand_exec, qp, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
                    if not okg or not self.kin.is_segment_safe(qp, qg, tcp_z, tcp_yaw, min_tcp_z=min_exec_z - 0.008, max_dq_arm=1.15, max_dq_wrist=1.25):
                        continue
                    ql, okl = self.kin.ik_tcp(T_lift_c, qg, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
                    if not okl or not self.kin.is_segment_safe(qg, ql, tcp_z, tcp_yaw, min_tcp_z=min_exec_z - 0.008, max_dq_arm=1.15, max_dq_wrist=1.25):
                        continue
                    best_g = cand_g
                    T_grasp = T_cand
                    q_pre, q_grp, q_lft = qp, qg, ql
                    ik_rank = rank_i
                    found_safe = True
                    break
                if found_safe:
                    break

            g_score = float(best_g["score"])
            g_free = bool(best_g["collision_free"])
            grasp_tilt_deg = float(np.degrees(np.arccos(np.clip(-T_grasp[2, 2], -1.0, 1.0))))
            self.last_cmd_telemetry["ik_rank"] = ik_rank
            self.last_cmd_telemetry["grasp_tilt_deg"] = round(grasp_tilt_deg, 1)
            self.last_cmd_telemetry["width_predicted"] = bool(best_g.get("width_predicted", best_g.get("width") is not None))
            self.last_cmd_telemetry["pred_width_mm"] = round(float(best_g["width"]) * 1000.0, 1) if best_g.get("width") is not None else -1.0

            self.app.set_stage(
                "s3",
                f"{model_key} ({g_ms:.0f} ms | {g_vram:.0f} MB | {g_gpu:.0f}% GPU): {g_val_n}/{g_raw_n} valid | top={g_score:.2f} | tilt={grasp_tilt_deg:.0f}deg | {'COLLISION-FREE' if g_free else 'COLLISION!'}",
                "#10b981" if g_free else "#ef4444",
            )

            # Show selected grasp pose arrow on the Wrist Camera viewport (hold briefly so BB + mask + arrow are crystal clear!)
            vis_g = vis0.copy()
            T_c0_w = np.linalg.inv(T_w_c0)
            p_g_c = T_c0_w[:3, :3] @ T_grasp[:3, 3] + T_c0_w[:3, 3]
            p_pre_w = T_grasp[:3, 3] - T_grasp[:3, 2] * 0.08
            p_pre_c = T_c0_w[:3, :3] @ p_pre_w + T_c0_w[:3, 3]
            if p_g_c[2] > 0.1 and p_pre_c[2] > 0.1:
                ug, vg = int(K0[0, 0] * p_g_c[0] / p_g_c[2] + K0[0, 2]), int(K0[1, 1] * p_g_c[1] / p_g_c[2] + K0[1, 2])
                up, vp = int(K0[0, 0] * p_pre_c[0] / p_pre_c[2] + K0[0, 2]), int(K0[1, 1] * p_pre_c[1] / p_pre_c[2] + K0[1, 2])
                cv2.arrowedLine(vis_g, (up, vp), (ug, vg), (0, 255, 255), 3, tipLength=0.35)
                cv2.circle(vis_g, (ug, vg), 6, (0, 255, 128), -1)
            self._cam_view_mode = "static"
            self._live_cam_preview = False
            self.app.push_live_image(vis_g, title=f"Wrist Camera — Grasp Pose #{ik_rank or 1} ({model_key} | sc={g_score:.2f} | tilt={grasp_tilt_deg:.0f}deg)")

            if ik_rank == 0:
                self.app.set_stage("s4", "IK Unreachable for top-5 grasp poses -> PICK FAILED", "#ef4444")
                if row_tag:
                    self.app.update_row_results(row_tag, metrics_txt, pose_pred_ok, False, "IK FAIL")
                time.sleep(0.8)
                return

            # Let the user clearly see the Wrist Camera BB + Mask + Grasp Pose Arrow, then switch to the
            # per-object side-diagonal Close-Up Camera for the entire approach, grasp, lift & release!
            self._aim_closeup_camera(c_world_0)
            time.sleep(0.95)
            self._closeup_cam_title = f"Close-Up Grasp View — {row_tag or gt_pid} ({model_key} | {self.gripper_type})"
            self._cam_view_mode = "closeup"

            # Measure REAL Gazebo position of target part BEFORE picking
            p_before = self._gz_get_model_xyz(gt_pid)
            z_before = float(p_before[2]) if p_before is not None else float(self.gt_poses[gt_pid][2, 3])

            # 1. Pre-open actuated fingered grippers BEFORE descending:
            #    - If model predicts opening width (Contact-GraspNet / Geometric), use it directly.
            #    - If model does NOT predict width (GraspGen), open fully and close via contact stall detection!
            raw_w = best_g.get("width", None)
            if self.gripper_type == "robotiq_2f85":
                pre_open_w = 0.085 if raw_w is None else min(0.085, max(0.034, float(raw_w) + 0.020))
                self.command_gripper_2f(pre_open_w, clamp_hold=False)
            elif self.gripper_type in ("robotiq_3f", "leap_5f"):
                max_mf_w = 0.130 if self.gripper_type == "robotiq_3f" else 0.150
                pre_open_w = max_mf_w if raw_w is None else min(max_mf_w, max(0.095, float(raw_w) + 0.055))
                self.command_multi_finger(pre_open_w, clamp_hold=False)
            self.send_trajectory([q_pre], sec_per_wp=1.8, wait=True, allow_cmd_abort=True)
            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                return
            self.send_trajectory([q_grp], sec_per_wp=1.5, wait=True, allow_cmd_abort=True)
            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                return

            # 2. Engage real grasp mechanism:
            #    - robotiq_2f85: Close all 6 linkage joints with 4-bar lock; engage Gazebo grasp-fix DetachableJoint
            #      ONLY if Gazebo's own physics proves BOTH fingers physically stalled on the solid part!
            #    - suction: honest Gazebo true-surface seal check (distance + flatness + footprint + normal alignment!)
            #    - robotiq_3f / leap_5f: real opposing finger stall contact check!
            attached_dj = False
            T_tcp_now = self.kin.fk_tcp(self._current_joints or q_grp, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
            p_live = self._gz_get_model_xyz(gt_pid)
            near_part = False
            if p_live is not None:
                d_xy = float(np.linalg.norm(T_tcp_now[:2, 3] - p_live[:2]))
                d_z = abs(float(T_tcp_now[2, 3] - p_live[2]))
                near_part = (d_xy < 0.080) and (d_z < 0.075)
                if p_before is not None:
                    self.last_cmd_telemetry["pre_lift_shift_mm"] = round(float(np.linalg.norm(p_live - p_before) * 1000.0), 1)

            if self.gripper_type == "robotiq_2f85":
                clamp_w = 0.002 if raw_w is None else max(0.0, float(raw_w) - 0.016)
                kn_cmd, q_l, q_r = self.command_gripper_2f(clamp_w, clamp_hold=True)
                stall_l = kn_cmd - q_l
                stall_r = kn_cmd + q_r
                p_after_close = self._gz_get_model_xyz(gt_pid)
                if p_after_close is not None and p_before is not None:
                    self.last_cmd_telemetry["pre_lift_shift_mm"] = round(float(np.linalg.norm(p_after_close - p_before) * 1000.0), 1)

                # Strict 3D URDF Bilateral Side-Enclosure Verifier against TRUE live surface mesh!
                # Rejects false top-touch / corner-rest stalls (e.g. fingertip bottoms pressing down on top of a U-clamp!)
                side_enclosure_ok = False
                n_left_face = 0
                n_right_face = 0
                if p_after_close is not None and gt_pid in self.gt_surface_pts:
                    shift_2f = p_after_close - self.gt_poses[gt_pid][:3, 3]
                    gt_pts_live_2f = self.gt_surface_pts[gt_pid] + shift_2f[None, :]
                    T_tcp_inv = np.linalg.inv(T_tcp_now)
                    pts_tcp = (T_tcp_inv[:3, :3] @ gt_pts_live_2f.T).T + T_tcp_inv[:3, 3]

                    # Exact Robotiq 2F-85 4-bar kinematics for BOTH rubber pad inner faces relative to T_tcp_now
                    # (ur_to_robotiq_adapter = 0.011m; T_tcp_now is at tool0 + 0.164m = robotiq_85_base_link + 0.153m!)
                    ql_m = float(np.clip(q_l, 0.0, 0.80))
                    qr_m = float(np.clip(-q_r, 0.0, 0.80))
                    dx_f, dz_f = 0.03715750, 0.04342168
                    x_inner_l = +(0.03060114 + dx_f * math.cos(ql_m) - dz_f * math.sin(ql_m) - 0.0253)
                    x_inner_r = -(0.03060114 + dx_f * math.cos(qr_m) - dz_f * math.sin(qr_m) - 0.0253)
                    z_bot_l = (0.05490452 + dx_f * math.sin(ql_m) + dz_f * math.cos(ql_m)) + 0.051 - 0.153
                    z_bot_r = (0.05490452 + dx_f * math.sin(qr_m) + dz_f * math.cos(qr_m)) + 0.051 - 0.153
                    z_top_l = z_bot_l - 0.036
                    z_top_r = z_bot_r - 0.036

                    # Part height: thin sheets (< 8mm) allow 1mm vertical overlap; taller parts require >= 5mm
                    # vertical side-wall immersion ABOVE the actual fingertip bottom edge!
                    part_h = float(gt_pts_live_2f[:, 2].max() - gt_pts_live_2f[:, 2].min())
                    bot_margin = 0.0008 if part_h < 0.008 else 0.0050
                    z_lo_pad = min(z_top_l, z_top_r)
                    z_hi_pad = max(z_bot_l, z_bot_r) - bot_margin

                    in_pad_z_y = (np.abs(pts_tcp[:, 1]) <= 0.014) & (pts_tcp[:, 2] >= z_lo_pad) & (pts_tcp[:, 2] <= z_hi_pad)
                    if int(in_pad_z_y.sum()) >= 6 and (x_inner_l - x_inner_r) >= 0.003:
                        px_in = pts_tcp[in_pad_z_y, 0]
                        # Strict <= 3.5mm contact check against BOTH left & right INNER vertical rubber pad faces (zero air gap!)
                        n_left_face = int(((px_in >= x_inner_l - 0.0035) & (px_in <= x_inner_l + 0.0025)).sum())
                        n_right_face = int(((px_in >= x_inner_r - 0.0025) & (px_in <= x_inner_r + 0.0035)).sum())
                        side_enclosure_ok = (n_left_face >= 3) and (n_right_face >= 3)

                bilateral_grip = (stall_l > 0.010) and (stall_r > 0.010) and near_part and side_enclosure_ok
                self.last_cmd_telemetry.update({
                    "bilateral_grip": bool(bilateral_grip),
                    "side_enclosure_ok": bool(side_enclosure_ok),
                    "stall_a": round(float(stall_l), 4),
                    "stall_b": round(float(stall_r), 4),
                })
                print(
                    f"[Sam3GraspNode] 2F-85 clamp check ({gt_pid}): raw_w={raw_w} kn_cmd={kn_cmd:.3f} "
                    f"q_l={q_l:.3f} (stall={stall_l:.3f}) q_r={q_r:.3f} (stall={stall_r:.3f}) "
                    f"near={near_part} side_encl={side_enclosure_ok} (L={n_left_face}, R={n_right_face}) -> bilateral_grip={bilateral_grip}",
                    flush=True,
                )
                if bilateral_grip:
                    self._gz_attach_detach(gt_pid, attach=True)
                    attached_dj = True
            elif is_suction_ee:
                # 100% physically honest Gazebo vacuum seal check against the TRUE live surface mesh of gt_pid!
                # Checks cup-to-surface distance, local flatness, footprint coverage, AND cup-axis-to-normal tilt!
                seal_ok = bool(best_g.get("seal_ok", False))
                d_true_surf = 1.0
                true_seal_ok = False
                cup_tilt_deg = 90.0
                cup_approach = T_tcp_now[:3, 2]
                if p_live is not None and gt_pid in self.gt_surface_pts:
                    shift = p_live - self.gt_poses[gt_pid][:3, 3]
                    gt_pts_live = self.gt_surface_pts[gt_pid] + shift[None, :]
                    d_true_surf = float(np.min(np.linalg.norm(gt_pts_live - T_tcp_now[:3, 3][None, :], axis=1)))
                    spec_ee = GRIPPER_SPECS.get(self.gripper_type, {})
                    r_cup_ee = float(spec_ee.get("cup_radius", 0.012))

                    def _check_cup_true_contact(cup_pos: np.ndarray) -> tuple:
                        rel_c = gt_pts_live - cup_pos[None, :]
                        r_3d = np.linalg.norm(rel_c, axis=1)
                        # Project into cup tangent/normal frame and isolate the OUTERMOST contacted surface layer
                        # (so bottom-face points on thin 4-10mm plates/hinges never pollute top-face flatness!)
                        h_ax = rel_c @ (-cup_approach)
                        r_rad = np.sqrt(np.maximum(0.0, r_3d ** 2 - h_ax ** 2))
                        in_cyl = (r_rad <= r_cup_ee + 0.003) & (np.abs(h_ax) <= 0.0075)
                        if int(in_cyl.sum()) < 12:
                            return False, 90.0
                        h_top = float(np.percentile(h_ax[in_cyl], 96))
                        in_foot = in_cyl & (h_ax >= h_top - 0.0040)
                        if int(in_foot.sum()) < 12:
                            return False, 90.0
                        top_sub = gt_pts_live[in_foot]
                        # Local surface normal via PCA of contacted patch
                        p_m = top_sub.mean(axis=0)
                        _, ev = np.linalg.eigh(np.cov((top_sub - p_m).T))
                        n_loc = ev[:, 0]
                        if float(np.dot(n_loc, -cup_approach)) < 0.0:
                            n_loc = -n_loc
                        cos_al = float(np.clip(np.dot(n_loc, -cup_approach), -1.0, 1.0))
                        tilt_d = float(np.degrees(np.arccos(cos_al)))
                        d_cup_n = abs(float(np.dot(cup_pos - p_m, n_loc)))
                        d_plane = (top_sub - p_m) @ n_loc
                        flat_span = float(np.percentile(d_plane, 95) - np.percentile(d_plane, 5))
                        # Tangent coordinates on the true local sealing plane
                        ref_v = np.array([1.0, 0.0, 0.0]) if abs(n_loc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                        u_v = ref_v - np.dot(ref_v, n_loc) * n_loc
                        u_v /= (np.linalg.norm(u_v) + 1e-9)
                        v_v = np.cross(n_loc, u_v)
                        # Keep ONLY points actually sitting on the sealing plane (within +/-2.5 mm of contact plane!)
                        on_seal = np.abs(d_plane) <= 0.0025
                        if int(on_seal.sum()) < 10:
                            return False, tilt_d
                        rel_seal = top_sub[on_seal] - cup_pos[None, :]
                        su = rel_seal @ u_v
                        sv = rel_seal @ v_v
                        sr = np.hypot(su, sv)

                        # 1. Continuous 360-deg annular rim seal (ALL 8 angular sectors of 45 deg occupied!)
                        rim = (sr >= 0.55 * r_cup_ee) & (sr <= 1.15 * r_cup_ee)
                        if int(rim.sum()) < 8:
                            return False, tilt_d
                        ang = np.arctan2(sv[rim], su[rim])
                        sectors = np.floor((ang + math.pi) / (2.0 * math.pi / 8.0)).astype(int) % 8
                        rim_ok = (len(np.unique(sectors)) == 8)

                        # 2. Hole-free interior disk check (rejects open screw holes / stepped slots inside the cup!)
                        uv_tree = cKDTree(np.column_stack([su, sv]))
                        probes = [[0.0, 0.0]]
                        for r_f, n_a in ((0.38 * r_cup_ee, 8), (0.72 * r_cup_ee, 8)):
                            for k_a in range(n_a):
                                th = 2.0 * math.pi * k_a / n_a
                                probes.append([r_f * math.cos(th), r_f * math.sin(th)])
                        d_hole, _ = uv_tree.query(np.asarray(probes, dtype=np.float64), k=1)
                        hole_free = (float(np.max(d_hole)) <= 0.0035)

                        # Strict real bellows vacuum seal: <= 15 deg tilt (cos >= 0.966), <= 5.5mm contact gap,
                        # <= 3.8mm bellows conformity flatness, 8/8 continuous rim sectors, AND zero interior holes/slots!
                        ok_seal = (d_cup_n <= 0.0055) and (flat_span <= 0.0038) and (cos_al >= 0.9659) and rim_ok and hole_free
                        return ok_seal, tilt_d

                    if self.gripper_type == "suction_2cup":
                        hs_ee = 0.5 * float(spec_ee.get("cup_spacing", 0.0356))
                        cups_4 = [
                            T_tcp_now[:3, 3] - hs_ee * T_tcp_now[:3, 0] - hs_ee * T_tcp_now[:3, 1],
                            T_tcp_now[:3, 3] - hs_ee * T_tcp_now[:3, 0] + hs_ee * T_tcp_now[:3, 1],
                            T_tcp_now[:3, 3] + hs_ee * T_tcp_now[:3, 0] - hs_ee * T_tcp_now[:3, 1],
                            T_tcp_now[:3, 3] + hs_ee * T_tcp_now[:3, 0] + hs_ee * T_tcp_now[:3, 1],
                        ]
                        res_4 = [_check_cup_true_contact(cp) for cp in cups_4]
                        d_4 = [float(np.min(np.linalg.norm(gt_pts_live - cp[None, :], axis=1))) for cp in cups_4]
                        ch_a = res_4[0][0] and res_4[1][0]
                        ch_b = res_4[2][0] and res_4[3][0]
                        if ch_a and ch_b:
                            true_seal_ok = True
                            cup_tilt_deg = max(r[1] for r in res_4)
                            d_true_surf = max(d_4)
                        elif ch_a:
                            true_seal_ok = True
                            cup_tilt_deg = max(res_4[0][1], res_4[1][1])
                            d_true_surf = max(d_4[0], d_4[1])
                        elif ch_b:
                            true_seal_ok = True
                            cup_tilt_deg = max(res_4[2][1], res_4[3][1])
                            d_true_surf = max(d_4[2], d_4[3])
                        else:
                            true_seal_ok = False
                            cup_tilt_deg = min(r[1] for r in res_4)
                    else:
                        true_seal_ok, cup_tilt_deg = _check_cup_true_contact(T_tcp_now[:3, 3])
                # Pure physics suction decision (no arbitrary model score cutoff — fair across all models!)
                vacuum_sealed = seal_ok and true_seal_ok and g_free and near_part and (d_true_surf < 0.010)
                self.last_cmd_telemetry.update({
                    "d_true_surf_mm": round(float(d_true_surf * 1000.0), 1),
                    "true_seal_ok": bool(true_seal_ok),
                    "cup_tilt_deg": round(float(cup_tilt_deg), 1),
                })
                print(
                    f"[Sam3GraspNode] Suction seal check ({gt_pid}): seal_ok={seal_ok} true_seal={true_seal_ok} "
                    f"tilt={cup_tilt_deg:.1f}deg g_free={g_free} score={g_score:.2f} d_true_surf={d_true_surf*1000:.1f}mm "
                    f"near={near_part} -> vacuum_sealed={vacuum_sealed}",
                    flush=True,
                )
                if vacuum_sealed:
                    self._gz_attach_detach(gt_pid, attach=True)
                    attached_dj = True
            elif self.gripper_type in ("robotiq_3f", "leap_5f"):
                clamp_w = 0.004 if raw_w is None else max(0.004, float(raw_w) - 0.016)
                opp_grip, stall_a, stall_b = self.command_multi_finger(clamp_w, clamp_hold=True)
                p_after_close = self._gz_get_model_xyz(gt_pid)
                if p_after_close is not None and p_before is not None:
                    self.last_cmd_telemetry["pre_lift_shift_mm"] = round(float(np.linalg.norm(p_after_close - p_before) * 1000.0), 1)
                mf_enclosure_ok = False
                mf_diag = "no_tf"
                if p_after_close is not None and gt_pid in self.gt_surface_pts:
                    shift_mf = p_after_close - self.gt_poses[gt_pid][:3, 3]
                    gt_pts_live_mf = self.gt_surface_pts[gt_pid] + shift_mf[None, :]
                    part_h = float(gt_pts_live_mf[:, 2].max() - gt_pts_live_mf[:, 2].min())
                    approach_w = T_tcp_now[:3, 2] / max(1e-9, float(np.linalg.norm(T_tcp_now[:3, 2])))

                    # Exact live 3D URDF collision-box bilateral opposing-finger verifier (from live /tf!)
                    # Rejects 100% of top-touch presses (e.g. thumb & pinky resting on top of a part!)
                    # by verifying real OBB surface contact on BOTH opposing sides, anti-podal inward
                    # force-closure normals, non-top-down contact angle, solid matter between contacts,
                    # and vertical side-wall immersion below the local top surface.
                    if self.gripper_type == "leap_5f":
                        side_a_spec = [
                            ("svh_c", np.array([0.000, -0.0075, -0.0080]), np.array([0.026, 0.0075, 0.0080])),
                            ("svh_b", np.array([0.001, -0.0075, -0.0075]), np.array([0.029, 0.0075, 0.0075])),
                        ]
                        side_b_spec = [
                            ("svh_t", np.array([0.000, -0.0065, -0.0070]), np.array([0.022, 0.0065, 0.0070])),
                            ("svh_s", np.array([0.000, -0.0065, -0.0070]), np.array([0.022, 0.0065, 0.0070])),
                            ("svh_r", np.array([0.000, -0.0065, -0.0070]), np.array([0.022, 0.0065, 0.0070])),
                            ("svh_q", np.array([0.000, -0.0060, -0.0065]), np.array([0.022, 0.0060, 0.0065])),
                            ("svh_p", np.array([0.001, -0.0065, -0.0065]), np.array([0.025, 0.0065, 0.0065])),
                            ("svh_o", np.array([0.001, -0.0065, -0.0065]), np.array([0.031, 0.0065, 0.0065])),
                            ("svh_n", np.array([0.001, -0.0065, -0.0065]), np.array([0.031, 0.0065, 0.0065])),
                            ("svh_m", np.array([0.001, -0.0060, -0.0060]), np.array([0.021, 0.0060, 0.0060])),
                        ]
                    else:  # robotiq_3f
                        side_a_spec = [
                            ("r3f_finger_middle_link_3", np.array([-0.0148, -0.0178, -0.0154]), np.array([0.0317, 0.0258, 0.0154])),
                            ("r3f_finger_middle_link_2", np.array([-0.0240, -0.0279, -0.0159]), np.array([0.0478, 0.0075, 0.0148])),
                        ]
                        side_b_spec = [
                            ("r3f_finger_1_link_3", np.array([-0.0148, -0.0178, -0.0154]), np.array([0.0317, 0.0258, 0.0154])),
                            ("r3f_finger_2_link_3", np.array([-0.0148, -0.0178, -0.0154]), np.array([0.0317, 0.0258, 0.0154])),
                            ("r3f_finger_1_link_2", np.array([-0.0240, -0.0279, -0.0159]), np.array([0.0478, 0.0075, 0.0148])),
                            ("r3f_finger_2_link_2", np.array([-0.0240, -0.0279, -0.0159]), np.array([0.0478, 0.0075, 0.0148])),
                        ]

                    def _collect_side_contacts(spec_list):
                        hits = []
                        for lname, bmin, bmax in spec_list:
                            try:
                                tf_m = self._tf_buffer.lookup_transform("world", lname, rclpy.time.Time())
                            except Exception:
                                continue
                            tr = tf_m.transform.translation
                            rq = tf_m.transform.rotation
                            t_L = np.array([tr.x, tr.y, tr.z], dtype=np.float64)
                            R_L = R.from_quat([rq.x, rq.y, rq.z, rq.w]).as_matrix()
                            pts_L = (R_L.T @ (gt_pts_live_mf - t_L[None, :]).T).T
                            q_L = np.clip(pts_L, bmin[None, :], bmax[None, :])
                            d_L = np.linalg.norm(pts_L - q_L, axis=1)
                            in_c = d_L <= 0.0045
                            if int(in_c.sum()) < 3:
                                continue
                            c_w = np.mean(gt_pts_live_mf[in_c], axis=0)
                            c_L = np.mean(pts_L[in_c], axis=0)
                            q_in = np.clip(c_L, bmin + 0.003, bmax - 0.003)
                            v_loc = q_in - c_L
                            if float(np.linalg.norm(v_loc)) < 1e-4:
                                v_loc = 0.5 * (bmin + bmax) - c_L
                            v_w = R_L @ v_loc
                            v_norm = float(np.linalg.norm(v_w))
                            if v_norm < 1e-6:
                                continue
                            v_w /= v_norm
                            hits.append((lname, c_w, v_w, float(d_L.min())))
                        return hits

                    hits_a = _collect_side_contacts(side_a_spec)
                    hits_b = _collect_side_contacts(side_b_spec)
                    best_diag = f"contacts(A={len(hits_a)},B={len(hits_b)})"
                    for la, ca, va, _ in hits_a:
                        for lb, cb, vb, _ in hits_b:
                            sep_vec = cb - ca
                            sep_dist = float(np.linalg.norm(sep_vec))
                            if sep_dist < 0.005:
                                continue
                            u_ab = sep_vec / sep_dist
                            cos_opp = float(np.dot(va, vb))
                            align_a = float(np.dot(va, -u_ab))
                            align_b = float(np.dot(vb, +u_ab))
                            top_a = float(np.dot(va, -approach_w))
                            top_b = float(np.dot(vb, -approach_w))

                            # Check solid object matter strictly between the two opposing contact zones
                            rel_a = gt_pts_live_mf - ca[None, :]
                            t_proj = rel_a @ u_ab
                            r_perp = np.linalg.norm(rel_a - np.outer(t_proj, u_ab), axis=1)
                            n_mid = int(((t_proj >= 0.15 * sep_dist) & (t_proj <= 0.85 * sep_dist) & (r_perp <= 0.015)).sum())

                            # Vertical side-wall immersion check (rejects resting on top face of >=10mm parts!)
                            mid_xy = 0.5 * (ca[:2] + cb[:2])
                            near_mid = np.linalg.norm(gt_pts_live_mf[:, :2] - mid_xy[None, :], axis=1) <= max(0.018, 0.5 * sep_dist + 0.006)
                            z_loc_top = float(gt_pts_live_mf[near_mid, 2].max()) if int(near_mid.sum()) > 5 else float(gt_pts_live_mf[:, 2].max())
                            imm_ok = (part_h < 0.010) or (max(float(ca[2]), float(cb[2])) <= z_loc_top - 0.003)

                            cand_diag = (
                                f"{la}+{lb}:sep={sep_dist*1000:.0f}mm,opp={cos_opp:.2f},"
                                f"al=({align_a:.2f},{align_b:.2f}),top=({top_a:.2f},{top_b:.2f}),mid={n_mid},imm={imm_ok}"
                            )
                            best_diag = cand_diag
                            if (
                                cos_opp <= -0.35
                                and align_a >= 0.35
                                and align_b >= 0.35
                                and top_a <= 0.65
                                and top_b <= 0.65
                                and n_mid >= 10
                                and imm_ok
                            ):
                                mf_enclosure_ok = True
                                break
                        if mf_enclosure_ok:
                            break
                    mf_diag = best_diag
                mf_grip = opp_grip and near_part and mf_enclosure_ok
                self.last_cmd_telemetry.update({
                    "bilateral_grip": bool(mf_grip),
                    "side_enclosure_ok": bool(mf_enclosure_ok),
                    "stall_a": round(float(stall_a), 4),
                    "stall_b": round(float(stall_b), 4),
                })
                print(
                    f"[Sam3GraspNode] {self.gripper_type} clamp check ({gt_pid}): raw_w={raw_w} "
                    f"stall_a={stall_a:.3f} stall_b={stall_b:.3f} near={near_part} side_encl={mf_enclosure_ok} [{mf_diag}] -> opposing_grip={mf_grip}",
                    flush=True,
                )
                if mf_grip:
                    self._gz_attach_detach(gt_pid, attach=True)
                    attached_dj = True
            else:
                if g_free and near_part:
                    self._gz_attach_detach(gt_pid, attach=True)
                    attached_dj = True

            # 3. Lift smoothly 16 cm & hold 2.0s while Gazebo physics runs undisturbed!
            self.send_trajectory([q_lft], sec_per_wp=1.8, wait=True, allow_cmd_abort=True)
            time.sleep(0.5)
            p_lifted = self._gz_get_model_xyz(gt_pid)
            dz_real = float(p_lifted[2] - z_before) if p_lifted is not None else 0.0
            actual_pick_ok = bool(dz_real > 0.08)

            if actual_pick_ok:
                self.app.set_stage(
                    "s4",
                    f"PICKED & LIFTED {dz_real * 100:.1f} cm! Holding 2.0s ({self.gripper_type})",
                    "#10b981",
                )
                t_hold = time.time()
                while (time.time() - t_hold) < 2.0 and not self.app.stop_cmd_ev.is_set() and not self.app.should_exit_session():
                    time.sleep(0.05)
                # Verify it did NOT drop during the 2-second hold!
                p_held = self._gz_get_model_xyz(gt_pid)
                if p_held is not None and (p_held[2] - z_before) <= 0.08:
                    actual_pick_ok = False
                    self.app.set_stage("s4", f"DROPPED during 2.0s hold! ({self.gripper_type})", "#ef4444")
                # Lower gently back to grasp pose and release naturally onto the table under gravity
                self.send_trajectory([q_grp], sec_per_wp=1.6, wait=True, allow_cmd_abort=True)
                if attached_dj:
                    self._gz_attach_detach(gt_pid, attach=False)
                    attached_dj = False
                if self.gripper_type == "robotiq_2f85":
                    self.command_gripper_2f(0.085, clamp_hold=False)
                elif self.gripper_type in ("robotiq_3f", "leap_5f"):
                    self.command_multi_finger(0.150 if self.gripper_type == "leap_5f" else 0.130, clamp_hold=False)
                self.send_trajectory([q_pre], sec_per_wp=1.4, wait=True)
                # Verify object physically stayed down on table (never stuck to gripper!)
                p_after_rel = self._gz_get_model_xyz(gt_pid)
                if p_after_rel is not None and (p_after_rel[2] - z_before) > 0.05:
                    print(f"[Sam3GraspNode] WARNING: {gt_pid} still elevated after release (dz={p_after_rel[2]-z_before:.2f}m) -> forcing 3x detach!", flush=True)
                    self._gz_attach_detach(gt_pid, attach=False)
                    time.sleep(0.35)
                self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=1.5, wait=True)
            else:
                reason = "slipped/no opposing grip" if self.gripper_type in ("robotiq_2f85", "robotiq_3f", "leap_5f") else (
                    "collision" if not g_free else "no airtight vacuum seal"
                )
                self.app.set_stage("s4", f"PICK FAILED ({reason}, dz={dz_real * 100:.1f} cm)", "#ef4444")
                if attached_dj:
                    self._gz_attach_detach(gt_pid, attach=False)
                    attached_dj = False
                if self.gripper_type == "robotiq_2f85":
                    self.command_gripper_2f(0.085, clamp_hold=False)
                elif self.gripper_type in ("robotiq_3f", "leap_5f"):
                    self.command_multi_finger(0.150 if self.gripper_type == "leap_5f" else 0.130, clamp_hold=False)
                self.send_trajectory([q_pre, POSES["OBSERVE_8"]], sec_per_wp=1.5, wait=True)

            if row_tag:
                self.app.update_row_results(row_tag, metrics_txt, pose_pred_ok, actual_pick_ok, "PICKED" if actual_pick_ok else "FAILED")
            self.app.set_phase(f"Done — {gt_pid}: PosePred={'OK' if pose_pred_ok else 'NO'} vs ActualPick={'PICKED' if actual_pick_ok else 'FAILED'}")

        except Exception as e:
            print(f"[Sam3GraspNode] Command error: {e}", flush=True)
            self.app.set_phase(f"Error: {e}")
        finally:
            if attached_dj and gt_pid:
                try:
                    self._gz_attach_detach(gt_pid, attach=False)
                except Exception:
                    pass
            # Switch seamlessly back to the live Wrist Camera Feed once back in OBSERVE_8!
            self._live_overlay = None
            self._live_cam_title = "Live Wrist Camera (Eye-in-Hand FOV)"
            self._cam_view_mode = "wrist"
            self._live_cam_preview = True
            self.app.current_process = "Idle (Ready for command)"
            self.app.set_command_running_ui(False)


class Sam3GraspApp:
    """Full-screen Desktop UI for SAM 3 + Qwen2.5-VL + 3 Grasping Models + 5 End-Effectors."""

    def __init__(self):
        self.pkg_share = get_package_share_directory("ur10e_perception_workcell")
        with open(os.path.join(self.pkg_share, "models", "cadless_parts_manifest.json")) as f:
            self.manifest = json.load(f)

        self._ui_q = queue.Queue()
        self._cmd_q = queue.Queue()
        self._frame_lock = threading.Lock()
        self._pending_frame = None
        self._ov_lock = threading.Lock()
        self._pending_ov_frame = None

        self.stop_cmd_ev = threading.Event()
        self.end_test_ev = threading.Event()
        self.terminate_ev = threading.Event()

        self._sim_proc = None
        self._cadless_proc = None
        self._qwen_proc = None
        self._sam3_proc = None
        self._grasp_proc = None
        self._worker_thread = None
        self.current_process = "Home Screen"
        self._send_enabled = False

        self.root = tk.Tk()
        self.root.title("SAM 3 + Qwen2.5-VL + 6-DoF Grasping Pose Benchmark (5 End-Effectors)")
        self.root.configure(bg="#0b1220")
        self._maximize_window()
        self.root.protocol("WM_DELETE_WINDOW", self.on_terminate_program)

        self.selected_gripper = tk.StringVar(value="robotiq_2f85")
        self.selected_model = tk.StringVar(value="graspgen")
        self.seed_var = tk.StringVar(value="42")

        self._home_photos = {}
        self._live_photo = None
        self._ov_photo = None
        self._container = tk.Frame(self.root, bg="#0b1220")
        self._container.pack(fill="both", expand=True)

        threading.Thread(target=self._gpu_monitor_loop, daemon=True).start()
        self._build_home_screen()
        self._poll_ui()

    def _maximize_window(self):
        try:
            self.root.attributes("-zoomed", True)
        except Exception:
            self.root.geometry(f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0")

    def set_topmost(self, enabled: bool):
        def _apply():
            try:
                self.root.attributes("-topmost", bool(enabled))
                self.root.lift()
                if not enabled and hasattr(self, "prompt_entry") and self.prompt_entry.winfo_exists():
                    self.prompt_entry.focus_set()
            except Exception:
                pass
        self._ui_q.put(_apply)

    def should_exit_session(self) -> bool:
        return self.end_test_ev.is_set() or self.terminate_ev.is_set()

    def _poll_ui(self):
        if self.terminate_ev.is_set() and (self._worker_thread is None or not self._worker_thread.is_alive()):
            try:
                self.root.destroy()
            except Exception:
                pass
            return
        try:
            while True:
                self._ui_q.get_nowait()()
        except queue.Empty:
            pass
        frame_to_show = None
        with self._frame_lock:
            if self._pending_frame is not None:
                frame_to_show = self._pending_frame
                self._pending_frame = None
        if frame_to_show is not None and hasattr(self, "live_img_lbl") and self.live_img_lbl.winfo_exists():
            ppm_bytes, title = frame_to_show
            if title and hasattr(self, "live_title_lbl") and self.live_title_lbl.winfo_exists():
                fg_c = "#10b981" if "Close-Up" in title else "#38bdf8"
                self.live_title_lbl.config(text=title, fg=fg_c)
            photo = tk.PhotoImage(data=ppm_bytes)
            self._live_photo = photo
            self.live_img_lbl.config(image=photo, text="", width=860, height=645, padx=0, pady=0)
        self.root.after(33, self._poll_ui)

    def push_live_image(self, rgb_img: np.ndarray, title: str = None):
        ppm = rgb_to_ppm(rgb_img, 860, 645)
        with self._frame_lock:
            self._pending_frame = (ppm, title)

    def set_phase(self, txt: str):
        self._ui_q.put(lambda: hasattr(self, "phase_lbl") and self.phase_lbl.winfo_exists() and self.phase_lbl.config(text=txt))

    def set_stage(self, key: str, txt: str, color: str = "#e2e8f0"):
        self._ui_q.put(lambda: key in getattr(self, "stage_labels", {}) and self.stage_labels[key].winfo_exists() and self.stage_labels[key].config(text=txt, fg=color))

    def set_command_running_ui(self, running: bool):
        def _do():
            if not hasattr(self, "send_btn") or not self.send_btn.winfo_exists():
                return
            if running:
                self._send_enabled = False
                self.send_btn.config(bg="#334155", fg="#94a3b8", activebackground="#334155", cursor="arrow")
                self.stop_cmd_btn.pack(side="left", padx=(8, 0))
            else:
                self._send_enabled = True
                self.stop_cmd_btn.pack_forget()
                self.send_btn.config(bg="#059669", fg="#ffffff", activebackground="#047857", cursor="hand2")
                if hasattr(self, "prompt_entry") and self.prompt_entry.winfo_exists():
                    self.prompt_entry.focus_set()
                    self.prompt_entry.icursor(tk.END)
        self._ui_q.put(_do)

    def populate_inventory(self, entries: list):
        def _do():
            if not hasattr(self, "inv_tbl") or not self.inv_tbl.winfo_exists():
                return
            for w in self.inv_tbl.grid_slaves():
                if int(w.grid_info()["row"]) > 0:
                    w.destroy()
            self._inv_photos = {}
            self._row_widgets = {}
            self._eval_stats = {}  # tag -> (pose_pred_ok, actual_pick_ok)
            if hasattr(self, "summary_lbl") and self.summary_lbl.winfo_exists():
                self.summary_lbl.config(text="Valid Grasp Coverage: 0/0  |  Actual Pick: 0/0")
            for r_idx, ent in enumerate(entries, start=1):
                tag = ent["tag"]
                bg = "#111c30" if r_idx % 2 == 1 else "#16233b"
                ph = tk.PhotoImage(data=ent["mask_ppm"])
                self._inv_photos[tag] = ph
                tk.Label(self.inv_tbl, image=ph, bg=bg).grid(row=r_idx, column=0, padx=3, pady=2, sticky="w")
                tk.Label(self.inv_tbl, text=tag, width=5, font=("DejaVu Sans", 8, "bold"), fg=ent["color_hex"], bg=bg, anchor="w").grid(row=r_idx, column=1, padx=2, pady=2, sticky="w")
                tk.Label(self.inv_tbl, text=ent["gt_name"], width=18, font=("DejaVu Sans", 8, "bold"), fg="#38bdf8", bg=bg, anchor="w").grid(row=r_idx, column=2, padx=3, pady=2, sticky="w")
                tk.Label(self.inv_tbl, text=ent["qwen_title"], width=22, font=("DejaVu Sans", 8), fg="#f1f5f9", bg=bg, anchor="w", wraplength=175, justify="left").grid(row=r_idx, column=3, padx=3, pady=2, sticky="w")
                m_lbl = tk.Label(self.inv_tbl, text="--", width=13, font=("DejaVu Sans", 8), fg="#94a3b8", bg=bg, anchor="center")
                m_lbl.grid(row=r_idx, column=4, padx=3, pady=2)
                p_lbl = tk.Label(self.inv_tbl, text="--", width=8, font=("DejaVu Sans", 7, "bold"), fg="#94a3b8", bg="#1e293b", padx=4, pady=2)
                p_lbl.grid(row=r_idx, column=5, padx=3, pady=2)
                a_lbl = tk.Label(self.inv_tbl, text="--", width=8, font=("DejaVu Sans", 7, "bold"), fg="#94a3b8", bg="#1e293b", padx=4, pady=2)
                a_lbl.grid(row=r_idx, column=6, padx=3, pady=2)
                self._row_widgets[tag] = (m_lbl, p_lbl, a_lbl)

            # Dynamically rebuild Quick Prompts from Qwen2.5-VL object titles: `Pick up the <qwen_title>`
            if hasattr(self, "quick_row") and self.quick_row.winfo_exists():
                for w in self.quick_row.winfo_children():
                    w.destroy()
                tk.Label(self.quick_row, text="Quick prompts:", font=("DejaVu Sans", 8, "bold"), fg="#64748b", bg="#111c30").pack(side="left", padx=(0, 6))
                btns_wrap = tk.Frame(self.quick_row, bg="#111c30")
                btns_wrap.pack(side="left", fill="x", expand=True)
                for idx, ent in enumerate(entries):
                    q_title = str(ent.get("qwen_title", "")).strip()
                    if not q_title:
                        continue
                    full_prompt = f"Pick up the {q_title}"
                    btn_txt = f"{ent['tag']}: {q_title}"
                    if len(btn_txt) > 30:
                        btn_txt = btn_txt[:29] + "…"
                    r_b, c_b = divmod(idx, 5)
                    tk.Button(
                        btns_wrap, text=btn_txt, font=("DejaVu Sans", 8), fg="#e2e8f0", bg="#1e293b",
                        activebackground="#334155", activeforeground="#ffffff", relief="flat",
                        padx=7, pady=2, cursor="hand2",
                        command=lambda p=full_prompt: self._set_quick_prompt(p),
                    ).grid(row=r_b, column=c_b, padx=2, pady=2, sticky="w")
                if entries and hasattr(self, "prompt_var"):
                    first_title = str(entries[0].get("qwen_title", "")).strip()
                    if first_title:
                        self.prompt_var.set(f"Pick up the {first_title}")
        self._ui_q.put(_do)

    def update_row_results(self, tag: str, metrics_txt: str, pose_pred_ok: bool, actual_pick_ok: bool, pick_label: str):
        def _do():
            if tag not in getattr(self, "_row_widgets", {}):
                return
            m_lbl, p_lbl, a_lbl = self._row_widgets[tag]
            if m_lbl.winfo_exists():
                m_lbl.config(text=metrics_txt, fg="#e2e8f0")
            if p_lbl.winfo_exists():
                p_lbl.config(text="VALID" if pose_pred_ok else "NO GRASP", fg="#ffffff", bg="#059669" if pose_pred_ok else "#dc2626")
            if a_lbl.winfo_exists():
                a_lbl.config(text=pick_label, fg="#ffffff", bg="#059669" if actual_pick_ok else "#dc2626")
            self._eval_stats[tag] = (bool(pose_pred_ok), bool(actual_pick_ok))
            n = len(self._eval_stats)
            n_pose = sum(1 for pp, _ in self._eval_stats.values() if pp)
            n_pick = sum(1 for _, ap in self._eval_stats.values() if ap)
            if hasattr(self, "summary_lbl") and self.summary_lbl.winfo_exists():
                self.summary_lbl.config(
                    text=f"Valid Grasp Coverage: {n_pose}/{n} ({100*n_pose/n:.0f}%)  |  Actual Pick: {n_pick}/{n} ({100*n_pick/n:.0f}%)"
                )
        self._ui_q.put(_do)

    def _gpu_monitor_loop(self):
        while not self.terminate_ev.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                    text=True, timeout=2.0,
                ).strip()
                u, used, tot = [float(x.strip()) for x in out.split(",")]
                txt = f"VRAM: {used:.0f} / {tot:.0f} MB ({100*used/tot:.0f}%)  |  GPU Util: {u:.0f}%  |  Status: {self.current_process}"
                self._ui_q.put(lambda t=txt: hasattr(self, "gpu_lbl") and self.gpu_lbl.winfo_exists() and self.gpu_lbl.config(text=t))
            except Exception:
                pass
            time.sleep(1.0)

    def _clear_container(self):
        for w in self._container.winfo_children():
            w.destroy()

    def _build_home_screen(self):
        self._clear_container()
        self.current_process = "Home Screen"

        hdr = tk.Frame(self._container, bg="#0f172a", padx=26, pady=16)
        hdr.pack(fill="x")
        tk.Label(hdr, text="SAM 3 + Qwen2.5-VL + 6-DoF Grasping Pose Benchmark", font=("DejaVu Sans", 17, "bold"), fg="#f8fafc", bg="#0f172a").pack(anchor="w")
        tk.Label(hdr, text="Select End-Effector, Grasping Model & Seed — launch the 9-Part Clean Isolated Benchmark or ANY 8-Part Test Set (all 24 parts, full grasping)", font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0f172a").pack(anchor="w", pady=(3, 0))

        # Config Bar (End-Effector + Grasp Model + Deterministic Seed)
        cfg = tk.Frame(self._container, bg="#111c30", padx=24, pady=14, highlightbackground="#24324a", highlightthickness=1)
        cfg.pack(fill="x", padx=24, pady=(14, 10))

        tk.Label(cfg, text="End-Effector:", font=("DejaVu Sans", 10, "bold"), fg="#38bdf8", bg="#111c30").pack(side="left", padx=(0, 8))
        ee_menu = ttk.Combobox(cfg, textvariable=self.selected_gripper, values=list(GRIPPER_SPECS.keys()), state="readonly", width=16)
        ee_menu.pack(side="left", padx=(0, 22))

        tk.Label(cfg, text="Grasping Model:", font=("DejaVu Sans", 10, "bold"), fg="#10b981", bg="#111c30").pack(side="left", padx=(0, 8))
        m_menu = ttk.Combobox(cfg, textvariable=self.selected_model, values=[k for k, _ in GRASP_MODELS], state="readonly", width=18)
        m_menu.pack(side="left", padx=(0, 22))

        tk.Label(cfg, text="Seed:", font=("DejaVu Sans", 10, "bold"), fg="#f59e0b", bg="#111c30").pack(side="left", padx=(0, 8))
        tk.Entry(cfg, textvariable=self.seed_var, width=8, font=("DejaVu Sans", 10), fg="#f8fafc", bg="#0b1220", insertbackground="#38bdf8", relief="flat").pack(side="left")

        # Featured 9-Part Clean Benchmark Card
        feat = tk.Frame(self._container, bg="#132238", padx=22, pady=16, highlightbackground="#10b981", highlightthickness=2)
        feat.pack(fill="x", padx=24, pady=(4, 12))
        tk.Label(feat, text="RECOMMENDED — Seeded 9-Part Clean Grasp Benchmark (3x3 Isolated: 3×T1 + 3×T2 + 3×T3, Zero Occlusion/Overlap)", font=("DejaVu Sans", 11, "bold"), fg="#10b981", bg="#132238").pack(side="left")
        tk.Button(
            feat, text="Launch 9-Part Benchmark  ->", font=("DejaVu Sans", 10, "bold"),
            fg="#ffffff", bg="#059669", activebackground="#047857", relief="flat", padx=20, pady=8, cursor="hand2",
            command=lambda: self.start_session(0),
        ).pack(side="right")

        # 3 Progressive Test Set Cards
        cards = tk.Frame(self._container, bg="#0b1220", padx=24, pady=6)
        cards.pack(fill="both", expand=True)
        for i in range(3):
            cards.columnconfigure(i, weight=1)
        cards.rowconfigure(0, weight=1)

        for idx, ts in enumerate((1, 2, 3)):
            card = tk.Frame(cards, bg="#111c30", padx=16, pady=14, highlightbackground="#24324a", highlightthickness=1)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 10, 0 if idx == 2 else 10))
            tk.Label(card, text=f"TEST {ts} / 3", font=("DejaVu Sans", 9, "bold"), fg="#38bdf8", bg="#111c30").pack(anchor="w")
            tk.Label(card, text=TEST_TITLES[ts].split("—", 1)[-1].strip(), font=("DejaVu Sans", 11, "bold"), fg="#f8fafc", bg="#111c30", wraplength=380, justify="left").pack(anchor="w", pady=(2, 8))
            if ts not in self._home_photos:
                self._home_photos[ts] = tk.PhotoImage(data=build_test_layout_preview_ppm(self.manifest, self.pkg_share, ts, w=400, h=200))
            tk.Label(card, image=self._home_photos[ts], bg="#0b1220").pack(pady=6)
            tk.Button(
                card, text=f"Launch Test {ts}  ->", font=("DejaVu Sans", 10, "bold"),
                fg="#ffffff", bg="#2563eb", activebackground="#1d4ed8", relief="flat", pady=8, cursor="hand2",
                command=lambda t=ts: self.start_session(t),
            ).pack(fill="x", side="bottom", pady=(10, 0))

        ftr = tk.Frame(self._container, bg="#0f172a", padx=24, pady=10)
        ftr.pack(fill="x", side="bottom")
        self.gpu_lbl = tk.Label(ftr, text="VRAM: --", font=("DejaVu Sans", 9), fg="#94a3b8", bg="#0f172a")
        self.gpu_lbl.pack(side="left")
        tk.Button(ftr, text="Terminate Program", font=("DejaVu Sans", 10, "bold"), fg="#ffffff", bg="#dc2626", relief="flat", padx=18, pady=6, cursor="hand2", command=self.on_terminate_program).pack(side="right")

    def _build_experiment_screen(self, scene_mode: int, gripper_type: str, seed: int):
        self._clear_container()
        self._cur_gripper_type = gripper_type
        self._cur_seed = seed

        hdr = tk.Frame(self._container, bg="#0f172a", padx=18, pady=6)
        hdr.pack(fill="x")
        self.hdr_title_lbl = tk.Label(hdr, text=f"SAM 3 + Grasp Benchmark  •  {SCENE_MODES[scene_mode]}  •  EE: {gripper_type}  •  Seed: {seed}", font=("DejaVu Sans", 12, "bold"), fg="#f8fafc", bg="#0f172a")
        self.hdr_title_lbl.pack(anchor="w")
        self.phase_lbl = tk.Label(hdr, text="Launching Gazebo & RViz2...", font=("DejaVu Sans", 9), fg="#38bdf8", bg="#0f172a")
        self.phase_lbl.pack(anchor="w", pady=(1, 0))

        # Command Bar + Hot-Swap Grasp Model & Live Scene Switcher
        ctrl = tk.Frame(self._container, bg="#111c30", padx=14, pady=6, highlightbackground="#24324a", highlightthickness=1)
        ctrl.pack(fill="x", padx=14, pady=(5, 0))

        r_cmd = tk.Frame(ctrl, bg="#111c30")
        r_cmd.pack(fill="x")
        tk.Label(r_cmd, text="Scene:", font=("DejaVu Sans", 9, "bold"), fg="#38bdf8", bg="#111c30").pack(side="left", padx=(0, 5))
        lbl_by_mode = dict(SCENE_DROPDOWN_LABELS)
        self.selected_scene_lbl = tk.StringVar(value=lbl_by_mode.get(scene_mode, SCENE_DROPDOWN_LABELS[0][1]))
        ttk.Combobox(r_cmd, textvariable=self.selected_scene_lbl, values=[l for _, l in SCENE_DROPDOWN_LABELS], state="readonly", width=24).pack(side="left", padx=(0, 6))
        self.switch_scene_btn = tk.Button(
            r_cmd, text="Switch Scene", font=("DejaVu Sans", 9, "bold"),
            fg="#ffffff", bg="#2563eb", activebackground="#1d4ed8", relief="flat", padx=10, pady=4, cursor="hand2",
            command=self._on_switch_scene,
        )
        self.switch_scene_btn.pack(side="left", padx=(0, 14))

        tk.Label(r_cmd, text="Model:", font=("DejaVu Sans", 9, "bold"), fg="#10b981", bg="#111c30").pack(side="left", padx=(0, 6))
        ttk.Combobox(r_cmd, textvariable=self.selected_model, values=[k for k, _ in GRASP_MODELS], state="readonly", width=17).pack(side="left", padx=(0, 14))

        tk.Label(r_cmd, text="Command:", font=("DejaVu Sans", 10, "bold"), fg="#e2e8f0", bg="#111c30").pack(side="left", padx=(0, 8))
        self.prompt_var = tk.StringVar(value="")
        self.prompt_entry = tk.Entry(r_cmd, textvariable=self.prompt_var, font=("DejaVu Sans", 10), fg="#f8fafc", bg="#0b1220", insertbackground="#38bdf8", relief="flat", highlightthickness=1, highlightbackground="#334155")
        self.prompt_entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 10))
        self.root.bind("<Return>", lambda _e: self._on_send_command())
        self.root.bind("<KP_Enter>", lambda _e: self._on_send_command())

        self._send_enabled = False
        self.send_btn = tk.Button(r_cmd, text="Send Command", font=("DejaVu Sans", 10, "bold"), fg="#94a3b8", bg="#334155", activebackground="#334155", relief="flat", padx=16, pady=5, cursor="arrow", command=self._on_send_command)
        self.send_btn.pack(side="left")

        self.stop_cmd_btn = tk.Button(r_cmd, text="Stop Command Execution", font=("DejaVu Sans", 10, "bold"), fg="#ffffff", bg="#dc2626", relief="flat", padx=12, pady=5, cursor="hand2", command=self.on_stop_command)

        # Quick Prompts — dynamically populated after Qwen2.5-VL generates object titles (fill ONLY, never auto-run!)
        self.quick_row = tk.Frame(ctrl, bg="#111c30")
        self.quick_row.pack(fill="x", pady=(8, 0))
        tk.Label(self.quick_row, text="Quick prompts: Waiting for Qwen2.5-VL titles...", font=("DejaVu Sans", 8, "italic"), fg="#64748b", bg="#111c30").pack(side="left", padx=(0, 6))

        # Main Two-Card Body
        body = tk.Frame(self._container, bg="#0b1220", padx=14, pady=5)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=6)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="#111c30", padx=12, pady=8, highlightbackground="#24324a", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.stage_labels = {}
        for k, title in [("s1", "1. Qwen2.5-VL + SAM 3 (Live Mask & 3D Cloud)"), ("s3", "2. 6-DoF Grasping Model (Off-the-Shelf)"), ("s4", "3. UR10e Physical Pick & Lift")]:
            box = tk.Frame(left, bg="#16233b", padx=10, pady=4)
            box.pack(fill="x", pady=2)
            tk.Label(box, text=title, font=("DejaVu Sans", 8, "bold"), fg="#94a3b8", bg="#16233b").pack(anchor="w")
            lbl = tk.Label(box, text="Waiting...", font=("DejaVu Sans", 8, "bold"), fg="#e2e8f0", bg="#16233b", anchor="w")
            lbl.pack(anchor="w")
            self.stage_labels[k] = lbl

        self.inv_tbl = tk.Frame(left, bg="#111c30")
        self.inv_tbl.pack(fill="both", expand=True, pady=(6, 4))
        for col_i, h_txt in enumerate(("Mask", "ID", "GT / Role", "Qwen2.5-VL Title", "Cloud / Time", "Grasp Valid", "Actual Pick")):
            tk.Label(self.inv_tbl, text=h_txt, font=("DejaVu Sans", 8, "bold"), fg="#94a3b8", bg="#0f172a", padx=4, pady=4).grid(row=0, column=col_i, sticky="ew")

        self.summary_lbl = tk.Label(left, text="Valid Grasp Coverage: 0/0  |  Actual Pick: 0/0", font=("DejaVu Sans", 9, "bold"), fg="#10b981", bg="#111c30", anchor="w")
        self.summary_lbl.pack(fill="x", pady=(4, 0))

        right = tk.Frame(body, bg="#111c30", padx=12, pady=8, highlightbackground="#24324a", highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        self.live_title_lbl = tk.Label(right, text="Live Wrist Camera (Eye-in-Hand FOV — SAM 3 / Scan / Grasp)", font=("DejaVu Sans", 10, "bold"), fg="#38bdf8", bg="#111c30")
        self.live_title_lbl.pack(anchor="w", pady=(0, 6))
        self.live_img_lbl = tk.Label(right, text="Launching Live Camera Viewport...", font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0b1220", width=108, height=34)
        self.live_img_lbl.pack(expand=True)

        ftr = tk.Frame(self._container, bg="#0f172a", padx=16, pady=5)
        ftr.pack(fill="x", side="bottom")
        self.gpu_lbl = tk.Label(ftr, text="VRAM: --", font=("DejaVu Sans", 9), fg="#94a3b8", bg="#0f172a")
        self.gpu_lbl.pack(side="left")
        tk.Button(ftr, text="Terminate Program", font=("DejaVu Sans", 9, "bold"), fg="#ffffff", bg="#dc2626", relief="flat", padx=14, pady=3, cursor="hand2", command=self.on_terminate_program).pack(side="right")
        tk.Button(ftr, text="End Test", font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg="#f59e0b", relief="flat", padx=14, pady=3, cursor="hand2", command=self.on_end_test).pack(side="right", padx=(0, 8))

    def _set_quick_prompt(self, prompt: str):
        self.prompt_var.set(prompt)
        try:
            self.prompt_entry.focus_set()
            self.prompt_entry.icursor(tk.END)
        except Exception:
            pass

    def _on_switch_scene(self):
        if not self._send_enabled:
            return
        mode_by_lbl = {l: m for m, l in SCENE_DROPDOWN_LABELS}
        new_mode = mode_by_lbl.get(self.selected_scene_lbl.get(), 0)
        self.stop_cmd_ev.clear()
        self.set_command_running_ui(True)
        self._cmd_q.put(f"__SWITCH_SCENE__:{new_mode}")

    def _on_send_command(self):
        if not self._send_enabled:
            return
        p = self.prompt_var.get().strip()
        if p:
            self._cmd_q.put(p)

    def on_stop_command(self):
        self.stop_cmd_ev.set()
        self.set_phase("Stopping command & returning to OBSERVE_8...")

    def on_end_test(self):
        self.stop_cmd_ev.set()
        self.end_test_ev.set()

    def on_terminate_program(self, exit_code: int = 130):
        self._exit_code = int(exit_code)
        self.stop_cmd_ev.set()
        self.end_test_ev.set()
        self.terminate_ev.set()
        threading.Thread(target=self._shutdown_all, daemon=True).start()

    def _ensure_servers(self):
        specs = [
            ("qwen", lambda: qwen_rpc({"cmd": "ping"}, timeout=1.0), QWEN_PYTHON, "qwen_vl_server.py", "_qwen_proc"),
            ("sam3", lambda: sam3_rpc({"cmd": "ping"}, timeout=1.0), QWEN_PYTHON, "sam3_server.py", "_sam3_proc"),
            ("grasp", lambda: grasp_rpc({"cmd": "ping"}, timeout=1.0), GRASP_PYTHON, "grasp_pose_server.py", "_grasp_proc"),
        ]
        for name, ping_fn, py_bin, script_name, attr in specs:
            try:
                if ping_fn().get("status") == "ok":
                    continue
            except Exception:
                pass
            proc = subprocess.Popen(
                [py_bin, os.path.join(SCRIPT_DIR, script_name)],
                cwd="/home/lms/ur10e_perception_workcell",
                preexec_fn=os.setsid,
            )
            setattr(self, attr, proc)
            t0 = time.time()
            while not self.should_exit_session() and (time.time() - t0) < 90.0:
                try:
                    if ping_fn().get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.5)
            # Unload immediately after boot so VRAM stays minimal
            if name == "qwen":
                try:
                    qwen_rpc({"cmd": "unload"}, timeout=10.0)
                except Exception:
                    pass
            elif name == "sam3":
                try:
                    sam3_rpc({"cmd": "unload"}, timeout=10.0)
                except Exception:
                    pass

    def _stop_sim(self):
        if self._sim_proc is not None:
            try:
                os.killpg(os.getpgid(self._sim_proc.pid), signal.SIGTERM)
                self._sim_proc.wait(timeout=4.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(self._sim_proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self._sim_proc = None
        for pat in ("[g]z-sim", "[g]z sim", "[p]arameter_bridge", "[r]obot_state_publisher", "[r]viz2"):
            subprocess.run(["pkill", "-9", "-f", pat], capture_output=True)

    def _shutdown_all(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=4.0)
        self._stop_sim()
        for fn in (
            lambda: qwen_rpc({"cmd": "shutdown"}, timeout=1.0),
            lambda: sam3_rpc({"cmd": "shutdown"}, timeout=1.0),
            lambda: grasp_rpc({"cmd": "shutdown"}, timeout=1.0),
        ):
            try:
                fn()
            except Exception:
                pass
        for attr in ("_qwen_proc", "_sam3_proc", "_grasp_proc"):
            proc = getattr(self, attr, None)
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                setattr(self, attr, None)
        for pat in ("[q]wen_vl_server.py", "[s]am3_server.py", "[g]rasp_pose_server.py", "[c]ompile_worker"):
            subprocess.run(["pkill", "-9", "-f", pat], capture_output=True)
        os._exit(getattr(self, "_exit_code", 0))

    def start_session(self, scene_mode: int):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        try:
            seed = int(self.seed_var.get().strip())
        except Exception:
            seed = 42
        gripper = self.selected_gripper.get()
        model = self.selected_model.get()
        self.stop_cmd_ev.clear()
        self.end_test_ev.clear()
        self._build_experiment_screen(scene_mode, gripper, seed)
        self._worker_thread = threading.Thread(target=self._session_worker, args=(scene_mode, gripper, model, seed), daemon=True)
        self._worker_thread.start()

    def _session_worker(self, scene_mode: int, gripper: str, model: str, seed: int):
        node = None
        try:
            self.set_topmost(True)
            self._stop_sim()
            self._sim_proc = subprocess.Popen(
                [
                    "ros2", "launch", "ur10e_perception_workcell", "sim.launch.py",
                    "gazebo_gui:=true", "rviz:=true",
                    f"gripper_type:={gripper}", "spawn_default_parts:=false",
                ],
                preexec_fn=os.setsid,
            )
            self.set_phase("Starting SAM 3, Qwen2.5-VL & Grasping GPU servers...")
            self._ensure_servers()
            if self.should_exit_session():
                return
            if not rclpy.ok():
                rclpy.init()
            node = Sam3GraspSessionNode(self, scene_mode, gripper, model, seed)
            self._active_node = node
            if not node.wait_for_sim_ready() or self.should_exit_session():
                return
            node.setup_scene()
            self.set_topmost(False)
            self.current_process = "Idle (Ready for command)"
            self.set_command_running_ui(False)
            while not self.should_exit_session():
                try:
                    prompt = self._cmd_q.get(timeout=0.08)
                except queue.Empty:
                    continue
                if prompt == "__RESET_SCENE__":
                    self.set_command_running_ui(True)
                    node.setup_scene(clear_existing=True)
                    self.current_process = "Idle (Ready for command)"
                    self.set_command_running_ui(False)
                    continue
                if prompt.startswith("__SWITCH_SCENE__:"):
                    new_mode = int(prompt.split(":", 1)[1])
                    self.set_command_running_ui(True)
                    node.scene_mode = new_mode
                    self._ui_q.put(
                        lambda nm=new_mode: hasattr(self, "hdr_title_lbl") and self.hdr_title_lbl.winfo_exists() and self.hdr_title_lbl.config(
                            text=f"SAM 3 + Grasp Benchmark  •  {SCENE_MODES[nm]}  •  EE: {self._cur_gripper_type}  •  Seed: {self._cur_seed}"
                        )
                    )
                    for sk in ("s1", "s2", "s3", "s4"):
                        self.set_stage(sk, "Waiting...", "#e2e8f0")
                    node.setup_scene(clear_existing=True)
                    self.current_process = "Idle (Ready for command)"
                    self.set_command_running_ui(False)
                    continue
                node.execute_command(prompt)
        except Exception as e:
            print(f"[Sam3GraspApp] Session error: {e}", flush=True)
        finally:
            self._active_node = None
            self.set_topmost(False)
            if node is not None:
                node.stop_viz()
                try:
                    node.destroy_node()
                except Exception:
                    pass
            self._stop_sim()
            if not self.terminate_ev.is_set():
                self._ui_q.put(self._build_home_screen)

    def run(self):
        self.root.mainloop()


def main():
    Sam3GraspApp().run()


if __name__ == "__main__":
    main()
