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
    ("geometric_multi", "Geometric Multi-Embodiment (Open3D)"),
]

GRIPPER_TCP_Z = {
    "robotiq_2f85": 0.164,  # Official Robotiq 2F-85 closed-pad pinch center from tool0
    "robotiq_3f": 0.210,    # Official Robotiq 3-Finger Adaptive Gripper (ros-industrial/robotiq) fingertip pinch center
    "leap_5f": 0.194,       # Official SCHUNK SVH 5-Finger Hand (+46 deg ergonomic wide-open level side-pinch center)
    "suction_1cup": 0.166,  # Official Robotiq EPick (PickNikRobotics/ros2_epick_gripper) 24mm bellows cup face
    "suction_2cup": 0.166,  # Official OnRobot VGC10 (takuya-ki/onrobot) dual 22mm suction cups (55mm spacing along +X)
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

    def ik_tcp(self, T_target: np.ndarray, q_seed: list, tcp_z: float = 0.164, tcp_yaw: float = 0.0, max_iter: int = 90):
        q = np.array(q_seed, dtype=np.float64).copy()
        eps = 1e-4
        lam = 0.04
        for _ in range(max_iter):
            T_cur = self.fk_tcp(q, tcp_z, tcp_yaw)
            dp = T_target[:3, 3] - T_cur[:3, 3]
            R_err = T_target[:3, :3] @ T_cur[:3, :3].T
            rot_vec = R.from_matrix(R_err).as_rotvec()
            err = np.concatenate([dp, rot_vec])
            if np.linalg.norm(dp) < 1.5e-3 and np.linalg.norm(rot_vec) < 0.015:
                return q.tolist(), True
            J = np.zeros((6, 6), dtype=np.float64)
            for j in range(6):
                q_p = q.copy()
                q_p[j] += eps
                T_p = self.fk_tcp(q_p, tcp_z, tcp_yaw)
                J[:3, j] = (T_p[:3, 3] - T_cur[:3, 3]) / eps
                J[3:, j] = R.from_matrix(T_p[:3, :3] @ T_cur[:3, :3].T).as_rotvec() / eps
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), err)
            step = np.clip(dq, -0.25, 0.25)
            q += step
            # Wrap to [-pi, pi]
            q = (q + math.pi) % (2.0 * math.pi) - math.pi
            # Keep elbow above table (UR10e shoulder_lift in [-2.8, -0.2])
            q[1] = float(np.clip(q[1], -2.85, -0.20))
        T_fin = self.fk_tcp(q, tcp_z, tcp_yaw)
        ok = (np.linalg.norm(T_target[:3, 3] - T_fin[:3, 3]) < 0.012)
        return q.tolist(), ok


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
        self._live_cam_title = "Live Wrist Camera Feed (SAM 3 Ready)"
        self._last_ui_rgb_t = 0.0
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
        if self._live_cam_preview:
            now_t = time.time()
            if (now_t - self._last_ui_rgb_t) >= 0.065:
                self._last_ui_rgb_t = now_t
                self.app.push_live_image(arr, title=self._live_cam_title)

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
        fut = self._traj_client.send_goal_async(goal)
        while not self.app.should_exit_session() and not fut.done():
            if allow_cmd_abort and self.app.stop_cmd_ev.is_set():
                return None, None
            time.sleep(0.02)
        if self.app.should_exit_session():
            return None, None
        gh = fut.result()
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
            # First zero any residual squeeze setpoint offset so knuckles & inner/tip bars begin
            # opening in 100% simultaneous lockstep (no autonomous pad twitch on release!).
            q_l_c = float(np.clip(q_l, 0.0, 0.78))
            q_r_c = float(np.clip(q_r, -0.78, 0.0))
            if q_l_c > 0.02 or q_r_c < -0.02:
                self._send_gripper_6j([q_l_c, q_r_c, q_l_c, q_r_c, -q_l_c, -q_r_c], dur_sec=0.06)
            # Official Robotiq 2F-85 knuckles have URDF velocity limit 0.50 rad/s while inner/tip joints are
            # continuous (unlimited). Keep average speed <= 0.24 rad/s (cubic peak <= 0.36 rad/s << 0.50 rad/s)
            # so gz_ros_control NEVER velocity-clamps the knuckles and all 6 linkage bars stay dead-locked on
            # every silver pin (< 0.002 rad) throughout the entire open/close stroke!
            delta = max(abs(kn_target - q_l_c), abs(-kn_target - q_r_c))
            dur = max(0.40, delta / 0.24)
            self._send_gripper_6j([kn_target, -kn_target, kn_target, -kn_target, -kn_target, kn_target], dur_sec=dur)
            time.sleep(0.08)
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
        """Trigger native 1000 Hz Gazebo DetachableJoint (ONLY for vacuum suction / fixed-mesh non-2F EEs)."""
        topic = f"/{name}/{'attach' if attach else 'detach'}"
        subprocess.run(
            [GZ_BIN, "topic", "-t", topic, "-m", "gz.msgs.Empty", "-p", "unused: true"],
            capture_output=True, text=True, timeout=2.0,
        )
        time.sleep(0.15)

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
        try:
            cadless_rpc({"cmd": "clear_cache"}, timeout=10.0)
        except Exception:
            pass

        # CRITICAL SAFETY INVARIANT: Move UR10e to stationary OBSERVE_8 BEFORE spawning any parts!
        # That way the arm NEVER swings through the workspace during the DetachableJoint spawn-detach handshake.
        self.app.set_phase("Moving UR10e to OBSERVE_8 before spawning scene...")
        self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=2.2, wait=True)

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
            pts = load_stl_sample_points(os.path.join(self.pkg_share, p["mesh_stl"]), n_samples=3000)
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
        for m in masks:
            m_cl = m & tbl_int
            ys, xs = np.where(m_cl)
            if len(xs) < 60:
                continue
            bboxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
            valid_masks.append(m_cl)
        if not valid_masks:
            return

        desc_res = qwen_rpc({"cmd": "describe_numbered_objects", "rgb": rgb0, "bboxes": bboxes}, timeout=90.0)["result"]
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

        scan_wps = [SWEEP_ARC[0], SWEEP_ARC[1], SWEEP_ARC[2], SWEEP_ARC[3], SWEEP_ARC[4], SWEEP_ARC[5], SWEEP_ARC[6], POSES["OBSERVE_8"]]
        for w_idx, wp in enumerate(scan_wps, start=2):
            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=1.8, wait=True)
                return False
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

            # Render live target mask + tight BB overlay in UI throughout the initial 9-view scan
            m_tgt = mi_all[target_pid]
            if int(m_tgt.sum()) > 60:
                vis_i = rgbi.copy()
                vis_i[m_tgt] = (0.45 * vis_i[m_tgt] + 0.55 * np.array([16, 185, 129])).astype(np.uint8)
                ys_i, xs_i = np.where(m_tgt)
                bx1, by1, bx2, by2 = int(xs_i.min()), int(ys_i.min()), int(xs_i.max()), int(ys_i.max())
                cv2.rectangle(vis_i, (bx1, by1), (bx2, by2), (239, 68, 68), 2)
                cv2.putText(
                    vis_i,
                    f"{target_row_tag or target_pid} (All-Scene Reg {w_idx}/9)",
                    (bx1 + 2, max(16, by1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA,
                )
                self.app.push_live_image(vis_i, title=f"One-Time 9-View Scene Registration ({w_idx}/9) — All {len(obj_pids)} Objects")

        self._live_cam_preview = False
        self.app.set_phase(f"Stage 2/4 — Registering ALL {len(obj_pids)} objects in FoundationPose memory (one-time)...")

        # Batch-register ALL objects in FoundationPose & keep them cached in server memory for instant tracking!
        batch_objs = [
            {"obj_idx": idx_o, "cache_key": pid, "masks": masks_by_pid[pid]}
            for idx_o, pid in enumerate(obj_pids)
        ]
        fp_results = cadless_rpc({
            "cmd": "reconstruct_and_estimate",
            "frames": fp_frames,
            "objects": batch_objs,
            "eval_frame_idx": -1,
            "iteration": 5,
            "cache_objects": True,
        }, timeout=240.0).get("results", {})

        T_w_c_eval = fp_frames[-1]["T_world_cam"]
        n_ok = 0
        for idx_o, pid in enumerate(obj_pids):
            fp_res = fp_results.get(idx_o) if isinstance(fp_results, dict) else None
            if fp_res is None or "pose_in_cam" not in fp_res:
                continue
            T_est_w = T_w_c_eval @ fp_res["pose_in_cam"]
            verts = fp_res["recon_vertices"]
            trans_mm, adds_mm, pose_pred_ok = self._update_obb_and_metrics(pid, T_est_w, verts)

            # Store clean multi-view fused point cloud in object-local frame so tracked poses reconstruct exact geometry!
            raw_pts = np.vstack(pts_by_pid[pid]) if pts_by_pid.get(pid) else np.zeros((0, 3), dtype=np.float64)
            if len(raw_pts) > 25:
                med = np.median(raw_pts, axis=0)
                raw_pts = raw_pts[np.linalg.norm(raw_pts - med, axis=1) < 0.12]
                if len(raw_pts) > 3500:
                    raw_pts = raw_pts[np.linspace(0, len(raw_pts) - 1, 3500, dtype=int)]
                T_inv = np.linalg.inv(T_est_w)
                pts_local = (T_inv[:3, :3] @ raw_pts.T).T + T_inv[:3, 3]
            else:
                pts_local = verts.copy()

            self._fp_memory[pid] = {
                "cache_key": pid,
                "T_world_obj": T_est_w,
                "obj_pts_local": pts_local,
                "recon_vertices": verts,
                "trans_mm": trans_mm,
                "adds_mm": adds_mm,
                "pose_pred_ok": pose_pred_ok,
            }
            n_ok += 1

        self._scene_registered = (n_ok > 0)
        print(f"[Sam3GraspNode] One-Time Scene Registration complete: {n_ok}/{len(obj_pids)} objects cached in FoundationPose memory!", flush=True)
        return self._scene_registered

    def execute_command(self, prompt: str):
        self.app.stop_cmd_ev.clear()
        self.app.set_command_running_ui(True)
        self.grasp_markers_data.clear()
        for sk in ("s1", "s2", "s3", "s4"):
            self.app.set_stage(sk, "Waiting...", "#94a3b8")
        model_key = self.app.selected_model.get()
        self.grasp_model = model_key

        try:
            self.app.current_process = f"SAM 3 + Qwen Grounding"
            self.app.set_phase(f"Stage 1/4 — SAM 3 + Qwen2.5-VL grounding \"{prompt}\"...")
            cap0 = self._capture_rgbd()
            if cap0 is None or self.app.stop_cmd_ev.is_set():
                return
            rgb0, depth0, K0, q0 = cap0
            T_w_c0 = self.kin.fk_cam_opt(q0)
            H, W = rgb0.shape[:2]

            # Step 1A: ALWAYS run Qwen2.5-VL semantic grounding FIRST on every command!
            g_res = qwen_rpc({"cmd": "ground", "rgb": rgb0, "prompt": prompt}, timeout=90.0)["result"]
            qwen_rpc({"cmd": "unload"}, timeout=15.0)
            q_bbox = g_res.get("bbox_2d")
            q_label = str(g_res.get("label", prompt)).strip() or prompt
            if not q_bbox or len(q_bbox) != 4:
                self.app.set_stage("s1", "Qwen2.5-VL did not find target object", "#ef4444")
                return

            # Pad Qwen box & snap to matching depth-verified foreground proposal box so edges/rims are never clipped
            qx1, qy1, qx2, qy2 = [int(round(v)) for v in q_bbox]
            qcx, qcy = 0.5 * (qx1 + qx2), 0.5 * (qy1 + qy2)
            box_for_sam3 = [max(0, qx1 - 10), max(0, qy1 - 10), min(W - 1, qx2 + 10), min(H - 1, qy2 + 10)]
            fg_props = self._tabletop_fg_proposals(rgb0, depth0, K0, T_w_c0)
            if fg_props:
                best_p = None
                best_iou = 0.0
                for pb in fg_props:
                    ix1, iy1 = max(qx1, pb[0]), max(qy1, pb[1])
                    ix2, iy2 = min(qx2, pb[2]), min(qy2, pb[3])
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    area_q = max(1, (qx2 - qx1) * (qy2 - qy1))
                    area_p = max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                    iou = inter / float(area_q + area_p - inter)
                    in_center = (pb[0] <= qcx <= pb[2]) and (pb[1] <= qcy <= pb[3])
                    score_m = iou + (0.25 if in_center else 0.0)
                    if score_m > best_iou:
                        best_iou = score_m
                        best_p = pb
                if best_p is not None and best_iou >= 0.25:
                    # Use the exact tight depth-verified proposal box (prevents SAM 3 from bleeding onto wooden table!)
                    box_for_sam3 = list(best_p)
                else:
                    # Qwen box landed off-table (e.g. dark table leg/shadow)! First try matching a known
                    # tabletop Qwen inventory title from Quick Prompts; otherwise snap to nearest tabletop proposal.
                    p_low = prompt.lower().strip()
                    matched_inv = None
                    for ent in getattr(self, "_inv_entries", []):
                        qt = str(ent.get("qwen_title", "")).lower().strip()
                        if qt and (qt in p_low or p_low.endswith(qt)):
                            matched_inv = ent
                            break
                    if matched_inv is not None and matched_inv.get("bbox"):
                        box_for_sam3 = list(matched_inv["bbox"])
                    else:
                        # Snap to nearest real tabletop foreground proposal so we NEVER segment a table leg/floor!
                        nearest_p = min(
                            fg_props,
                            key=lambda pb: math.hypot(0.5 * (pb[0] + pb[2]) - qcx, 0.5 * (pb[1] + pb[3]) - qcy),
                        )
                        box_for_sam3 = list(nearest_p)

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

            # Show target-only mask + tight BB in UI (and keep BB+mask visible throughout 9-view scan!)
            lbl_txt = f"{row_tag or gt_pid} ({sam3_score:.2f})"
            vis0 = rgb0.copy()
            vis0[mask0] = (0.45 * vis0[mask0] + 0.55 * np.array([16, 185, 129])).astype(np.uint8)
            cv2.rectangle(vis0, (bbox0[0], bbox0[1]), (bbox0[2], bbox0[3]), (239, 68, 68), 2)
            cv2.putText(vis0, lbl_txt, (bbox0[0] + 2, max(16, bbox0[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
            self._live_cam_preview = False
            self.app.push_live_image(vis0, title=f"SAM 3 Target Mask & BB — {lbl_txt}")

            # Stage 2: One-Time All-Object Registration (1st command) -> Persistent FoundationPose Tracking (all later commands!)
            scene_pts_0 = self._depth_to_world_pts(depth0, K0, T_w_c0, mask=None)
            pose_pred_ok = False
            metrics_txt = "FP failed"
            fused_obj_pts = obj_pts_0

            if not self._scene_registered:
                self.app.current_process = "One-Time 9-View Registration (All Objects)"
                self.app.set_phase(f"Stage 2/4 — First command: 9-view scan & FoundationPose registration for ALL scene objects...")
                ok_reg = self._register_all_scene_objects(cap0, gt_pid, mask0, c_world_0, row_tag)
                if not ok_reg or self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                    return
                mem = self._fp_memory.get(gt_pid)
                if mem is not None:
                    T_est_w = mem["T_world_obj"]
                    fused_obj_pts = (T_est_w[:3, :3] @ mem["obj_pts_local"].T).T + T_est_w[:3, 3]
                    trans_mm, adds_mm, pose_pred_ok = mem["trans_mm"], mem["adds_mm"], mem["pose_pred_ok"]
                    metrics_txt = f"{trans_mm:.1f} / {adds_mm:.1f} mm"
                    self.app.set_stage(
                        "s2",
                        f"FoundationPose REGISTER (All {len(self._fp_memory)} objs cached): Trans={trans_mm:.1f}mm | ADD-S={adds_mm:.1f}mm -> Pred={'GRASPABLE' if pose_pred_ok else 'NO'}",
                        "#10b981" if pose_pred_ok else "#f59e0b",
                    )
                else:
                    self.app.set_stage("s2", "FoundationPose registration failed for target", "#ef4444")
            elif gt_pid in self._fp_memory:
                # FAST PERSISTENT MEMORY TRACKING — ZERO 9-view re-scanning!
                self.app.current_process = "FoundationPose Tracking (Memory)"
                self.app.set_phase(f"Stage 2/4 — Tracking cached {gt_pid} via FoundationPose.track_one() (no re-scan)...")
                mem = self._fp_memory[gt_pid]
                T_c0_w_trk = np.linalg.inv(T_w_c0)
                T_prev_cam = T_c0_w_trk @ mem["T_world_obj"]
                trk_res = cadless_rpc({
                    "cmd": "track_object",
                    "cache_key": mem["cache_key"],
                    "rgb": rgb0,
                    "depth": depth0,
                    "K": K0,
                    "prev_pose_in_cam": T_prev_cam,
                    "iteration": 3,
                }, timeout=30.0).get("result", {})

                if trk_res.get("ok") and "pose_in_cam" in trk_res:
                    T_est_w = T_w_c0 @ trk_res["pose_in_cam"]
                    # If object moved far (>10cm) since last pose, re-seed translation to live c_world_0 and re-track once
                    if float(np.linalg.norm(T_est_w[:3, 3] - c_world_0)) > 0.10:
                        T_reseed_w = mem["T_world_obj"].copy()
                        T_reseed_w[:3, 3] = c_world_0
                        trk_res2 = cadless_rpc({
                            "cmd": "track_object",
                            "cache_key": mem["cache_key"],
                            "rgb": rgb0,
                            "depth": depth0,
                            "K": K0,
                            "prev_pose_in_cam": T_c0_w_trk @ T_reseed_w,
                            "iteration": 5,
                        }, timeout=30.0).get("result", {})
                        if trk_res2.get("ok") and "pose_in_cam" in trk_res2:
                            T_est_w = T_w_c0 @ trk_res2["pose_in_cam"]
                            trk_res = trk_res2
                    mem["T_world_obj"] = T_est_w
                    verts = trk_res["recon_vertices"]
                    trans_mm, adds_mm, pose_pred_ok = self._update_obb_and_metrics(gt_pid, T_est_w, verts)
                    mem["trans_mm"], mem["adds_mm"], mem["pose_pred_ok"] = trans_mm, adds_mm, pose_pred_ok
                    metrics_txt = f"{trans_mm:.1f} / {adds_mm:.1f} mm"
                    fused_obj_pts = (T_est_w[:3, :3] @ mem["obj_pts_local"].T).T + T_est_w[:3, 3]
                    fp_ms = float(trk_res.get("fp_ms", 0.0))
                    print(
                        f"[Sam3GraspNode] FoundationPose TRACK ({gt_pid}) in {fp_ms:.0f} ms (NO re-scan): "
                        f"Trans={trans_mm:.1f}mm ADD-S={adds_mm:.1f}mm",
                        flush=True,
                    )
                    self.app.set_stage(
                        "s2",
                        f"FoundationPose TRACK ({fp_ms:.0f} ms, memory): Trans={trans_mm:.1f}mm | ADD-S={adds_mm:.1f}mm -> Pred={'GRASPABLE' if pose_pred_ok else 'NO'}",
                        "#10b981" if pose_pred_ok else "#f59e0b",
                    )
                else:
                    # Keep cached pose as fallback
                    T_est_w = mem["T_world_obj"]
                    fused_obj_pts = (T_est_w[:3, :3] @ mem["obj_pts_local"].T).T + T_est_w[:3, 3]
                    trans_mm, adds_mm, pose_pred_ok = mem["trans_mm"], mem["adds_mm"], mem["pose_pred_ok"]
                    metrics_txt = f"{trans_mm:.1f} / {adds_mm:.1f} mm"
                    self.app.set_stage("s2", f"FoundationPose TRACK fallback (cached): {metrics_txt}", "#f59e0b")
            else:
                # Target wasn't visible during initial scene sweep -> single-object fallback registration & cache it
                self.app.current_process = "FoundationPose Register (New Target)"
                self.app.set_phase(f"Stage 2/4 — Registering previously unseen target {gt_pid}...")
                fp_frames = [{"rgb": rgb0, "depth": depth0, "K": K0, "T_world_cam": T_w_c0}]
                fp_results = cadless_rpc({
                    "cmd": "reconstruct_and_estimate",
                    "frames": fp_frames,
                    "objects": [{"obj_idx": 0, "cache_key": gt_pid, "masks": [mask0.astype(bool)]}],
                    "eval_frame_idx": -1,
                    "iteration": 5,
                    "cache_objects": True,
                }, timeout=90.0).get("results", {})
                fp_res = fp_results.get(0) if isinstance(fp_results, dict) else None
                if fp_res is not None and "pose_in_cam" in fp_res:
                    T_est_w = T_w_c0 @ fp_res["pose_in_cam"]
                    verts = fp_res["recon_vertices"]
                    trans_mm, adds_mm, pose_pred_ok = self._update_obb_and_metrics(gt_pid, T_est_w, verts)
                    metrics_txt = f"{trans_mm:.1f} / {adds_mm:.1f} mm"
                    T_inv = np.linalg.inv(T_est_w)
                    self._fp_memory[gt_pid] = {
                        "cache_key": gt_pid,
                        "T_world_obj": T_est_w,
                        "obj_pts_local": (T_inv[:3, :3] @ obj_pts_0.T).T + T_inv[:3, 3],
                        "recon_vertices": verts,
                        "trans_mm": trans_mm,
                        "adds_mm": adds_mm,
                        "pose_pred_ok": pose_pred_ok,
                    }
                    self.app.set_stage("s2", f"FoundationPose REGISTER (new): Trans={trans_mm:.1f}mm | ADD-S={adds_mm:.1f}mm -> Pred={'GRASPABLE' if pose_pred_ok else 'NO'}", "#10b981" if pose_pred_ok else "#f59e0b")
                else:
                    self.app.set_stage("s2", "FoundationPose failed for unseen target", "#ef4444")

            # Stage 3: 6-DoF Grasping Pose Estimation (selected model + selected end-effector!)
            self.app.current_process = f"6-DoF Grasp ({model_key})"
            self.app.set_phase(f"Stage 3/4 — Running {model_key} for {self.gripper_type}...")
            g_out = grasp_rpc({
                "cmd": "estimate_grasps",
                "model": model_key,
                "gripper": self.gripper_type,
                "obj_pts_world": fused_obj_pts,
                "scene_pts_world": scene_pts_0,
                "T_world_cam": T_w_c0,
                "top_k": 10,
                "table_z": 0.800,
            }, timeout=90.0)["result"]
            grasp_rpc({"cmd": "unload"}, timeout=15.0)

            grasps = g_out.get("grasps", [])
            self.grasp_markers_data = grasps
            if not grasps:
                self.app.set_stage("s3", f"{model_key}: 0 valid grasps for {self.gripper_type} ({g_out['inference_ms']:.0f} ms)", "#ef4444")
                if row_tag:
                    self.app.update_row_results(row_tag, metrics_txt, pose_pred_ok, False, "NO GRASP")
                return

            best_g = grasps[0]
            T_grasp = np.asarray(best_g["pose"], dtype=np.float64)
            g_score = float(best_g["score"])
            g_free = bool(best_g["collision_free"])
            self.app.set_stage(
                "s3",
                f"{model_key} ({g_out['inference_ms']:.0f} ms): {len(grasps)} grasps | top={g_score:.2f} | {'COLLISION-FREE' if g_free else 'COLLISION!'}",
                "#10b981" if g_free else "#ef4444",
            )

            # Project best grasp pose onto live camera image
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
            self.app.push_live_image(vis_g, title=f"Top 6-DoF Grasp ({model_key} | score={g_score:.2f} | {self.gripper_type})")

            # Stage 4: REAL Physical UR10e Pick -> Lift 16 cm -> Hold 2.0s -> Place Back (ZERO set_pose / ZERO teleporting!)
            self.app.current_process = f"Executing Pick ({self.gripper_type})"
            self.app.set_phase(f"Stage 4/4 — Solving 6-DoF IK & executing real physics Pick & Lift for {gt_pid}...")
            tcp_z = GRIPPER_TCP_Z.get(self.gripper_type, 0.164)
            tcp_yaw = GRIPPER_TCP_YAW.get(self.gripper_type, 0.0)

            T_grasp_exec = T_grasp.copy()
            # Keep fingertip bottoms safely above the z=0.800 table plane:
            # 2F-85 pinch center at 0.810 => bottom=0.8005m; suction cup face can contact flat parts down to z=0.804m!
            is_suction_ee = self.gripper_type.startswith("suction")
            min_exec_z_map = {
                "suction_1cup": 0.802,
                "suction_2cup": 0.802,
                "robotiq_2f85": 0.811,
                "robotiq_3f": 0.814,
                "leap_5f": 0.810,
            }
            min_exec_z = min_exec_z_map.get(self.gripper_type, 0.811)
            T_grasp_exec[2, 3] = max(T_grasp_exec[2, 3], min_exec_z)

            T_pre = T_grasp_exec.copy()
            T_pre[:3, 3] = T_grasp_exec[:3, 3] - T_grasp_exec[:3, 2] * 0.12
            T_pre[2, 3] = max(T_pre[2, 3], 0.93)

            T_lift = T_grasp_exec.copy()
            T_lift[2, 3] = max(T_grasp_exec[2, 3] + 0.16, 0.98)

            q_cur = self._current_joints or POSES["OBSERVE_8"]
            q_pre, ok_pre = self.kin.ik_tcp(T_pre, q_cur, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
            q_grp, ok_grp = self.kin.ik_tcp(T_grasp_exec, q_pre, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
            q_lft, ok_lft = self.kin.ik_tcp(T_lift, q_grp, tcp_z=tcp_z, tcp_yaw=tcp_yaw)

            if not (ok_pre and ok_grp and ok_lft):
                self.app.set_stage("s4", "IK Unreachable for top grasp pose -> PICK FAILED", "#ef4444")
                if row_tag:
                    self.app.update_row_results(row_tag, metrics_txt, pose_pred_ok, False, "IK FAIL")
                return

            # Measure REAL Gazebo position of target part BEFORE picking
            p_before = self._gz_get_model_xyz(gt_pid)
            z_before = float(p_before[2]) if p_before is not None else float(self.gt_poses[gt_pid][2, 3])

            # 1. Pre-open actuated fingered grippers to smart aperture BEFORE descending so fingers
            #    never bump into hollow ring walls or adjacent branches of Y-manifolds / starfish!
            obj_w = float(best_g.get("width", 0.04))
            if self.gripper_type == "robotiq_2f85":
                pre_open_w = min(0.085, max(0.034, obj_w + 0.020))
                self.command_gripper_2f(pre_open_w, clamp_hold=False)
            elif self.gripper_type in ("robotiq_3f", "leap_5f"):
                max_mf_w = 0.130 if self.gripper_type == "robotiq_3f" else 0.150
                pre_open_w = min(max_mf_w, max(0.095, obj_w + 0.055))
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
            #    - suction / fixed-mesh 3F & 5F: native 1000 Hz DetachableJoint ONLY if real TCP touched the part!
            min_score = 0.15 if model_key == "contact_graspnet" else 0.30
            attached_dj = False
            T_tcp_now = self.kin.fk_tcp(self._current_joints or q_grp, tcp_z=tcp_z, tcp_yaw=tcp_yaw)
            p_live = self._gz_get_model_xyz(gt_pid)
            near_part = False
            if p_live is not None:
                d_xy = float(np.linalg.norm(T_tcp_now[:2, 3] - p_live[:2]))
                d_z = abs(float(T_tcp_now[2, 3] - p_live[2]))
                near_part = (d_xy < 0.080) and (d_z < 0.075)

            if self.gripper_type == "robotiq_2f85":
                kn_cmd, q_l, q_r = self.command_gripper_2f(max(0.0, obj_w - 0.014), clamp_hold=True)
                stall_l = kn_cmd - q_l
                stall_r = kn_cmd + q_r
                bilateral_grip = (stall_l > 0.010) and (stall_r > 0.010) and near_part
                print(
                    f"[Sam3GraspNode] 2F-85 clamp check ({gt_pid}): obj_w={obj_w*1000:.1f}mm kn_cmd={kn_cmd:.3f} "
                    f"q_l={q_l:.3f} (stall={stall_l:.3f}) q_r={q_r:.3f} (stall={stall_r:.3f}) "
                    f"near={near_part} -> bilateral_grip={bilateral_grip}",
                    flush=True,
                )
                if bilateral_grip:
                    self._gz_attach_detach(gt_pid, attach=True)
                    attached_dj = True
            elif is_suction_ee:
                # 100% physically honest Gazebo vacuum seal check against the TRUE live surface mesh of gt_pid!
                # Prevents levitating occluded parts across an air gap or sealing on sharp pyramid tips/thin edges.
                seal_ok = bool(best_g.get("seal_ok", False))
                d_true_surf = 1.0
                true_seal_ok = False
                if p_live is not None and gt_pid in self.gt_surface_pts:
                    shift = p_live - self.gt_poses[gt_pid][:3, 3]
                    gt_pts_live = self.gt_surface_pts[gt_pid] + shift[None, :]
                    d_true_surf = float(np.min(np.linalg.norm(gt_pts_live - T_tcp_now[:3, 3][None, :], axis=1)))
                    spec_ee = GRIPPER_SPECS.get(self.gripper_type, {})
                    r_cup_ee = float(spec_ee.get("cup_radius", 0.012))

                    def _check_cup_true_contact(cup_pos: np.ndarray) -> bool:
                        rel_c = gt_pts_live - cup_pos[None, :]
                        r_xy = np.hypot(rel_c[:, 0], rel_c[:, 1])
                        # Select true surface points physically touching the cup rim plane (|dz| <= 7mm)
                        # without letting adjacent PCB connectors/pins hijack z_hi!
                        in_foot = (r_xy <= r_cup_ee + 0.004) & (np.abs(rel_c[:, 2]) <= 0.0075)
                        if int(in_foot.sum()) < 4:
                            return False
                        top_sub = gt_pts_live[in_foot]
                        d_cup_z = abs(float(cup_pos[2]) - float(np.median(top_sub[:, 2])))
                        z_flat = float(np.percentile(top_sub[:, 2], 90) - np.percentile(top_sub[:, 2], 10))
                        span_x = float(top_sub[:, 0].max() - top_sub[:, 0].min())
                        span_y = float(top_sub[:, 1].max() - top_sub[:, 1].min())
                        return (d_cup_z < 0.009) and (z_flat <= 0.0055) and (min(span_x, span_y) >= 1.20 * r_cup_ee)

                    if self.gripper_type == "suction_2cup":
                        sp_ee = float(spec_ee.get("cup_spacing", 0.055))
                        c1 = T_tcp_now[:3, 3] + 0.5 * sp_ee * T_tcp_now[:3, 0]
                        c2 = T_tcp_now[:3, 3] - 0.5 * sp_ee * T_tcp_now[:3, 0]
                        true_seal_ok = _check_cup_true_contact(c1) and _check_cup_true_contact(c2)
                    else:
                        true_seal_ok = _check_cup_true_contact(T_tcp_now[:3, 3])
                vacuum_sealed = seal_ok and true_seal_ok and g_free and (g_score >= min_score) and near_part and (d_true_surf < 0.010)
                print(
                    f"[Sam3GraspNode] Suction seal check ({gt_pid}): seal_ok={seal_ok} true_seal={true_seal_ok} "
                    f"g_free={g_free} score={g_score:.2f} d_true_surf={d_true_surf*1000:.1f}mm near={near_part} -> vacuum_sealed={vacuum_sealed}",
                    flush=True,
                )
                if vacuum_sealed:
                    self._gz_attach_detach(gt_pid, attach=True)
                    attached_dj = True
            elif self.gripper_type in ("robotiq_3f", "leap_5f"):
                opp_grip, stall_a, stall_b = self.command_multi_finger(max(0.004, obj_w - 0.016), clamp_hold=True)
                mf_grip = opp_grip and near_part
                print(
                    f"[Sam3GraspNode] {self.gripper_type} clamp check ({gt_pid}): obj_w={obj_w*1000:.1f}mm "
                    f"stall_a={stall_a:.3f} stall_b={stall_b:.3f} near={near_part} -> opposing_grip={mf_grip}",
                    flush=True,
                )
                if mf_grip:
                    self._gz_attach_detach(gt_pid, attach=True)
                    attached_dj = True
            else:
                if g_free and g_score >= min_score and near_part:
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
                if self.gripper_type == "robotiq_2f85":
                    self.command_gripper_2f(0.085, clamp_hold=False)
                elif self.gripper_type in ("robotiq_3f", "leap_5f"):
                    self.command_multi_finger(0.150 if self.gripper_type == "leap_5f" else 0.130, clamp_hold=False)
                self.send_trajectory([q_pre, POSES["OBSERVE_8"]], sec_per_wp=1.5, wait=True)
            else:
                reason = "slipped/no opposing grip" if self.gripper_type in ("robotiq_2f85", "robotiq_3f", "leap_5f") else (
                    "collision" if not g_free else ("low score" if g_score < min_score else "no contact")
                )
                self.app.set_stage("s4", f"PICK FAILED ({reason}, dz={dz_real * 100:.1f} cm)", "#ef4444")
                if attached_dj:
                    self._gz_attach_detach(gt_pid, attach=False)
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
                self.live_title_lbl.config(text=title)
            photo = tk.PhotoImage(data=ppm_bytes)
            self._live_photo = photo
            self.live_img_lbl.config(image=photo, text="", width=640, height=480, padx=0, pady=0)
        self.root.after(33, self._poll_ui)

    def push_live_image(self, rgb_img: np.ndarray, title: str = None):
        ppm = rgb_to_ppm(rgb_img, 640, 480)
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
                self.summary_lbl.config(text="Pose Pred: 0/0  |  Actual Pick: 0/0  |  Pose↔Pick Agreement: --")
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
                p_lbl.config(text="GRASPABLE" if pose_pred_ok else "NO", fg="#ffffff", bg="#059669" if pose_pred_ok else "#dc2626")
            if a_lbl.winfo_exists():
                a_lbl.config(text=pick_label, fg="#ffffff", bg="#059669" if actual_pick_ok else "#dc2626")
            self._eval_stats[tag] = (bool(pose_pred_ok), bool(actual_pick_ok))
            n = len(self._eval_stats)
            n_pose = sum(1 for pp, _ in self._eval_stats.values() if pp)
            n_pick = sum(1 for _, ap in self._eval_stats.values() if ap)
            n_agree = sum(1 for pp, ap in self._eval_stats.values() if pp == ap)
            if hasattr(self, "summary_lbl") and self.summary_lbl.winfo_exists():
                self.summary_lbl.config(
                    text=f"Pose Pred: {n_pose}/{n} ({100*n_pose/n:.0f}%)  |  Actual Pick: {n_pick}/{n} ({100*n_pick/n:.0f}%)  |  Pose↔Pick Agreement: {n_agree}/{n} ({100*n_agree/n:.0f}%)"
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

        hdr = tk.Frame(self._container, bg="#0f172a", padx=22, pady=12)
        hdr.pack(fill="x")
        self.hdr_title_lbl = tk.Label(hdr, text=f"SAM 3 + Grasp Benchmark  •  {SCENE_MODES[scene_mode]}  •  EE: {gripper_type}  •  Seed: {seed}", font=("DejaVu Sans", 13, "bold"), fg="#f8fafc", bg="#0f172a")
        self.hdr_title_lbl.pack(anchor="w")
        self.phase_lbl = tk.Label(hdr, text="Launching Gazebo & RViz2...", font=("DejaVu Sans", 10), fg="#38bdf8", bg="#0f172a")
        self.phase_lbl.pack(anchor="w", pady=(2, 0))

        # Command Bar + Hot-Swap Grasp Model & Live Scene Switcher
        ctrl = tk.Frame(self._container, bg="#111c30", padx=18, pady=10, highlightbackground="#24324a", highlightthickness=1)
        ctrl.pack(fill="x", padx=20, pady=(10, 0))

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
        body = tk.Frame(self._container, bg="#0b1220", padx=20, pady=10)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=5)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="#111c30", padx=14, pady=12, highlightbackground="#24324a", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.stage_labels = {}
        for k, title in [("s1", "1. SAM 3 + Qwen2.5-VL"), ("s2", "2. FoundationPose (6D Pose Pred)"), ("s3", "3. 6-DoF Grasping Pose"), ("s4", "4. UR10e Physical Pick & Lift")]:
            box = tk.Frame(left, bg="#16233b", padx=10, pady=4)
            box.pack(fill="x", pady=2)
            tk.Label(box, text=title, font=("DejaVu Sans", 8, "bold"), fg="#94a3b8", bg="#16233b").pack(anchor="w")
            lbl = tk.Label(box, text="Waiting...", font=("DejaVu Sans", 8, "bold"), fg="#e2e8f0", bg="#16233b", anchor="w")
            lbl.pack(anchor="w")
            self.stage_labels[k] = lbl

        self.inv_tbl = tk.Frame(left, bg="#111c30")
        self.inv_tbl.pack(fill="both", expand=True, pady=(8, 4))
        for col_i, h_txt in enumerate(("Mask", "ID", "GT / Role", "Qwen2.5-VL Title", "Trans / ADD-S", "Pose Pred", "Actual Pick")):
            tk.Label(self.inv_tbl, text=h_txt, font=("DejaVu Sans", 8, "bold"), fg="#94a3b8", bg="#0f172a", padx=4, pady=4).grid(row=0, column=col_i, sticky="ew")

        self.summary_lbl = tk.Label(left, text="Pose Pred: 0/0  |  Actual Pick: 0/0  |  Pose↔Pick Agreement: --", font=("DejaVu Sans", 9, "bold"), fg="#10b981", bg="#111c30", anchor="w")
        self.summary_lbl.pack(fill="x", pady=(4, 0))

        right = tk.Frame(body, bg="#111c30", padx=14, pady=12, highlightbackground="#24324a", highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        self.live_title_lbl = tk.Label(right, text="Live Wrist Camera (SAM 3 + 6-DoF Grasp Overlay)", font=("DejaVu Sans", 11, "bold"), fg="#38bdf8", bg="#111c30")
        self.live_title_lbl.pack(anchor="w", pady=(0, 8))
        self.live_img_lbl = tk.Label(right, text="Launching Gazebo & RViz2...", font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0b1220", padx=24, pady=24)
        self.live_img_lbl.pack(expand=True)

        ftr = tk.Frame(self._container, bg="#0f172a", padx=20, pady=8)
        ftr.pack(fill="x", side="bottom")
        self.gpu_lbl = tk.Label(ftr, text="VRAM: --", font=("DejaVu Sans", 9), fg="#94a3b8", bg="#0f172a")
        self.gpu_lbl.pack(side="left")
        tk.Button(ftr, text="Terminate Program", font=("DejaVu Sans", 9, "bold"), fg="#ffffff", bg="#dc2626", relief="flat", padx=14, pady=5, cursor="hand2", command=self.on_terminate_program).pack(side="right")
        tk.Button(ftr, text="End Test", font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg="#f59e0b", relief="flat", padx=14, pady=5, cursor="hand2", command=self.on_end_test).pack(side="right", padx=(0, 8))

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

    def on_terminate_program(self):
        self.stop_cmd_ev.set()
        self.end_test_ev.set()
        self.terminate_ev.set()
        threading.Thread(target=self._shutdown_all, daemon=True).start()

    def _ensure_servers(self):
        specs = [
            ("cadless", lambda: cadless_rpc({"cmd": "ping"}, timeout=1.0), FP_PYTHON, "cadless_sam2_fp_server.py", "_cadless_proc"),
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
            proc = subprocess.Popen([py_bin, os.path.join(SCRIPT_DIR, script_name)], cwd="/home/lms/ur10e_perception_workcell")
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
        for pat in ("[g]z-sim", "[p]arameter_bridge", "[r]obot_state_publisher", "[r]viz2"):
            subprocess.run(["pkill", "-9", "-f", pat], capture_output=True)

    def _shutdown_all(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=6.0)
        self._stop_sim()
        for fn in (
            lambda: cadless_rpc({"cmd": "shutdown"}, timeout=1.0),
            lambda: qwen_rpc({"cmd": "shutdown"}, timeout=1.0),
            lambda: sam3_rpc({"cmd": "shutdown"}, timeout=1.0),
            lambda: grasp_rpc({"cmd": "shutdown"}, timeout=1.0),
        ):
            try:
                fn()
            except Exception:
                pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        os._exit(0)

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
            self.set_phase("Starting SAM 3, Qwen2.5-VL, FoundationPose & Grasping GPU servers...")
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
