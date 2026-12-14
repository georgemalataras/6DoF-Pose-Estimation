#!/usr/bin/env python3
"""
ROS 2 CAD-less 6D Pose Estimation Desktop App (Task 1: SAM 2.1 + FoundationPose Model-Free).

Flow:
  1. Home Screen with 3 visual Test Set Cards (8 parts each, ZERO CAD files given to estimator):
       - Test 1: 8 existing RENEE & Masterly industrial parts (evaluated CAD-less)
       - Test 2: 8 unusual non-COCO mechanical shapes with vibrant colors
       - Test 3: 8 purely abstract procedural shapes, ALL matte monochrome light-grey
  2. Selecting a test launches Gazebo + RViz2 + SAM 2.1/FoundationPose server, spawns the 8 parts
     in a collision-free 2x4 grid, runs live FP16 SAM 2.1 streaming across 9 viewpoints ->
     Open3D Poisson Reconstruction -> FoundationPose Model-Free 6D Pose + Graspability check.
  3. Always-active [End Test] (returns cleanly to Home Screen) and [Terminate Program] buttons.
  4. CSV/JSON logging is OFF by default (set CADLESS_SAVE_LOGS=1 to opt in).
"""

import csv
import datetime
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
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

TEST_TITLES = {
    1: "Test 1 / 3 — Novel Industrial Parts (RENEE & Masterly, CAD-less)",
    2: "Test 2 / 3 — Unusual Non-COCO Mechanical Shapes & Colors",
    3: "Test 3 / 3 — Purely Abstract Monochrome Procedural Objects",
}

TEST_CARD_SUBTITLES = {
    1: "8 real industrial RENEE & Masterly parts\nevaluated completely CAD-less (0 meshes).",
    2: "8 unusual non-COCO mechanical geometries\nwith distinct colors & asymmetric profiles.",
    3: "8 purely abstract procedural shapes,\nall matte monochrome light-grey (hardest!).",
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
    r2 = np.random.default_rng(11).random(n_samples)[:, None]
    return (1.0 - r1) * v0[idx] + r1 * (1.0 - r2) * v1[idx] + r1 * r2 * v2[idx]


def compute_cadless_metrics(est_pts_world: np.ndarray, gt_pts_world: np.ndarray) -> dict:
    """Compare CAD-less reconstructed+registered surface points against hidden Gazebo GT surface."""
    t_est = 0.5 * (np.min(est_pts_world, axis=0) + np.max(est_pts_world, axis=0))
    t_gt = 0.5 * (np.min(gt_pts_world, axis=0) + np.max(gt_pts_world, axis=0))
    diff = (t_est - t_gt) * 1000.0
    trans_err_mm = float(np.linalg.norm(diff))

    tree_gt = cKDTree(gt_pts_world)
    d_e2g, _ = tree_gt.query(est_pts_world)
    adds_mm = float(np.mean(d_e2g)) * 1000.0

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


def rgb_to_ppm(rgb_img: np.ndarray, w: int, h: int) -> bytes:
    rgb_u8 = np.ascontiguousarray(rgb_img, dtype=np.uint8)
    resized = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    return f"P6\n{w} {h}\n255\n".encode("ascii") + resized.tobytes()


def build_test_layout_preview_ppm(manifest: list, pkg_share: str, test_set: int, w: int = 440, h: int = 250) -> bytes:
    """Build a crisp 4x2 visual preview card of all 8 parts in a test set."""
    items = [m for m in manifest if m["test_set"] == test_set][:8]
    canvas = np.full((h, w, 3), (18, 28, 48), dtype=np.uint8)
    cell_w, cell_h = w // 4, h // 2
    for idx, it in enumerate(items):
        r, c = divmod(idx, 4)
        x0, y0 = c * cell_w + 6, r * cell_h + 6
        cw, ch = cell_w - 12, cell_h - 12
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (28, 42, 68), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (51, 65, 85), 1)
        tpath = os.path.join(pkg_share, it["thumbnail"])
        if os.path.exists(tpath):
            im = cv2.imread(tpath, cv2.IMREAD_COLOR)
            if im is not None:
                im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                im_h = ch - 22
                im_w = min(cw - 8, im_h)
                im_r = cv2.resize(im_rgb, (im_w, im_h), interpolation=cv2.INTER_AREA)
                px = x0 + (cw - im_w) // 2
                py = y0 + 3
                canvas[py:py + im_h, px:px + im_w] = im_r
        name = it["display_name"][:14]
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        tx = x0 + max(2, (cw - tw) // 2)
        cv2.putText(canvas, name, (tx, y0 + ch - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (226, 232, 240), 1, cv2.LINE_AA)
    return f"P6\n{w} {h}\n255\n".encode("ascii") + canvas.tobytes()


class CadlessSessionNode(Node):
    """Per-test ROS 2 node created when a test starts and destroyed cleanly on End Test."""

    def __init__(self, app, test_set: int):
        super().__init__(f"cadless_sam2_session_t{test_set}_{int(time.time()) % 10000}")
        self.app = app
        self.test_set = test_set
        self.pkg_share = app.pkg_share
        self.manifest = app.manifest
        self.kin = CalibratedKinematics()

        self._latest_rgb = None
        self._latest_depth = None
        self._latest_rgb_stamp = 0.0
        self._latest_depth_stamp = 0.0
        self._camera_info = None
        self._current_joints = None
        self._joint_history = []
        self._live_cam_preview = True
        self._live_cam_title = "Live Wrist Camera Feed"
        self._last_ui_rgb_t = 0.0
        self._viz_stop = False

        self.active_items = []
        self.gt_poses = {}
        self.gt_surface_pts = {}
        self.est_boxes = {}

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

        self._viz_thread = threading.Thread(target=self._viz_keepalive_loop, daemon=True)
        self._viz_thread.start()

    def stop_viz(self):
        self._viz_stop = True

    def _on_points(self, msg: PointCloud2):
        self._active_pc_pub.publish(msg)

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
        return min(self._joint_history, key=lambda x: abs(x[0] - stamp))[1]

    def _viz_keepalive_loop(self):
        while not self._viz_stop and not self.app.should_exit_session():
            try:
                self._publish_viz()
            except Exception:
                pass
            time.sleep(0.35)

    def _publish_viz(self):
        now = self.get_clock().now().to_msg()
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

            bm = Marker()
            bm.header.frame_id = "world"; bm.header.stamp = now; bm.ns = "cadless_box"; bm.id = idx
            bm.type = Marker.LINE_LIST; bm.action = Marker.ADD
            bm.pose.position.x, bm.pose.position.y, bm.pose.position.z = float(T_box[0, 3]), float(T_box[1, 3]), float(T_box[2, 3])
            bm.pose.orientation.x, bm.pose.orientation.y, bm.pose.orientation.z, bm.pose.orientation.w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            bm.scale.x = 0.0035
            bm.color = ColorRGBA(r=0.0, g=0.95, b=0.35, a=1.0) if is_grasp else ColorRGBA(r=0.95, g=0.20, b=0.20, a=1.0)
            hx, hy, hz = float(ext[0]) * 0.5, float(ext[1]) * 0.5, float(ext[2]) * 0.5
            corners = [
                (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                (-hx, -hy,  hz), (hx, -hy,  hz), (hx, hy,  hz), (-hx, hy,  hz),
            ]
            edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
            for i0, i1 in edges:
                bm.points.append(Point(x=corners[i0][0], y=corners[i0][1], z=corners[i0][2]))
                bm.points.append(Point(x=corners[i1][0], y=corners[i1][1], z=corners[i1][2]))
            box_arr.markers.append(bm)

            tm = Marker()
            tm.header.frame_id = "world"; tm.header.stamp = now; tm.ns = "cadless_lbl"; tm.id = idx
            tm.type = Marker.TEXT_VIEW_FACING; tm.action = Marker.ADD
            tm.pose.position.x, tm.pose.position.y, tm.pose.position.z = float(T_box[0, 3]), float(T_box[1, 3]), float(T_box[2, 3] + ext[2] * 0.5 + 0.035)
            tm.scale.z = 0.022
            tm.color = ColorRGBA(r=0.1, g=1.0, b=0.45, a=1.0) if is_grasp else ColorRGBA(r=1.0, g=0.3, b=0.3, a=1.0)
            tm.text = pid
            box_arr.markers.append(tm)
        if tfs:
            self._tf_broadcaster.sendTransform(tfs)
        self._marker_pub.publish(box_arr)

    def _capture_rgbd(self):
        self._latest_rgb = None
        self._latest_depth = None
        t0 = time.time()
        while not self.app.should_exit_session() and (time.time() - t0) < 5.0:
            rclpy.spin_once(self, timeout_sec=0.01)
            if (
                self._latest_rgb is not None
                and self._latest_depth is not None
                and self._current_joints is not None
                and abs(self._latest_rgb_stamp - self._latest_depth_stamp) < 0.25
            ):
                q = self._lookup_joints(self._latest_depth_stamp)
                return self._latest_rgb.copy(), self._latest_depth.copy(), self._camera_info.copy(), list(q)
        if self._latest_rgb is not None and self._latest_depth is not None and self._current_joints is not None:
            q = self._lookup_joints(self._latest_depth_stamp)
            return self._latest_rgb.copy(), self._latest_depth.copy(), self._camera_info.copy(), list(q)
        return None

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
            pt.time_from_start = Duration(sec=sec, nanosec=int((t_acc - sec) * 1e9))
            goal.trajectory.points.append(pt)
        fut = self._traj_client.send_goal_async(goal)
        while not self.app.should_exit_session() and not fut.done():
            rclpy.spin_once(self, timeout_sec=0.02)
        if self.app.should_exit_session():
            return None
        res_fut = fut.result().get_result_async()
        if wait:
            while not self.app.should_exit_session() and not res_fut.done():
                rclpy.spin_once(self, timeout_sec=0.02)
        return res_fut

    def _gz_remove(self, name: str):
        subprocess.run([GZ_BIN, "service", "-s", "/world/table_scene/remove", "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", f'name: "{name}", type: MODEL'], capture_output=True, text=True, timeout=3.0)

    def _gz_spawn(self, sdf_path: str, name: str, x: float, y: float, z: float, yaw_deg: float):
        q = R.from_euler("z", math.radians(yaw_deg)).as_quat()
        req = f'sdf_filename: "{sdf_path}", name: "{name}", pose: {{position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, orientation: {{x: {q[0]:.5f}, y: {q[1]:.5f}, z: {q[2]:.5f}, w: {q[3]:.5f}}}}}'
        subprocess.run([GZ_BIN, "service", "-s", "/world/table_scene/create", "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", req], capture_output=True, text=True, timeout=4.0)

    def wait_for_sim_ready(self) -> bool:
        t0 = time.time()
        while not self.app.should_exit_session() and (time.time() - t0) < 50.0:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._camera_info is not None and self._current_joints is not None and self._traj_client.wait_for_server(timeout_sec=0.1):
                return True
        return False

    def _tabletop_fg_mask(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray) -> np.ndarray:
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
        zc = np.where(valid, depth, 0.0)
        xc = (u - K[0, 2]) * zc / K[0, 0]
        yc = (v - K[1, 2]) * zc / K[1, 1]
        pts_cam = np.stack([xc, yc, zc, np.ones_like(zc)], axis=-1).reshape(-1, 4)
        pts_w = (T_world_cam @ pts_cam.T).T[:, :3].reshape(H, W, 3)

        in_roi = valid & (pts_w[..., 0] > 0.56) & (pts_w[..., 0] < 1.18) & (pts_w[..., 1] > -0.44) & (pts_w[..., 1] < 0.44)
        on_tbl = in_roi & (pts_w[..., 2] > 0.785) & (pts_w[..., 2] < 0.815)
        z_thresh = 0.8025
        if int(on_tbl.sum()) > 500:
            sub = pts_w[on_tbl][::max(1, int(on_tbl.sum()) // 2000)]
            A = np.column_stack([sub[:, 0], sub[:, 1], np.ones(len(sub))])
            coef, _, _, _ = np.linalg.lstsq(A, sub[:, 2], rcond=None)
            z_thresh = coef[0] * pts_w[..., 0] + coef[1] * pts_w[..., 1] + coef[2] + 0.0028

        fg_depth = in_roi & (pts_w[..., 2] > z_thresh) & (pts_w[..., 2] < 0.960)
        hsv = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
        tbl_hsv = hsv[on_tbl] if int(on_tbl.sum()) > 200 else np.array([[18, 65, 175]])
        tbl_h = float(np.median(tbl_hsv[:, 0]))
        h_diff = np.minimum(np.abs(hsv[..., 0].astype(np.float32) - tbl_h), 180.0 - np.abs(hsv[..., 0].astype(np.float32) - tbl_h))
        fg_chroma = in_roi & (pts_w[..., 2] > 0.790) & (pts_w[..., 2] < 0.960) & (hsv[..., 1] > 75) & (h_diff > 18.0)

        fg_u8 = (fg_depth | fg_chroma).astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return fg_u8 > 0

    def _render_and_publish_live_sam(self, rgb: np.ndarray, obj_ids: list, masks: list, title: str):
        palette = [
            (16, 185, 129), (56, 189, 248), (249, 115, 22), (168, 85, 247),
            (234, 179, 8), (236, 72, 153), (34, 211, 238), (132, 204, 22),
        ]
        vis = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
        for k, (oid_raw, m_raw) in enumerate(zip(obj_ids, masks)):
            oid = int(oid_raw) + 1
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

        self.app.push_live_image(vis, title=title)
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "wrist_camera_optical_frame"
        msg.height, msg.width = vis.shape[:2]
        msg.encoding = "rgb8"
        msg.step = vis.shape[1] * 3
        msg.data = vis.tobytes()
        self._sam_overlay_pub.publish(msg)

    def run_test(self):
        ts = self.test_set
        items = [it for it in self.manifest if it["test_set"] == ts]
        self.active_items = items
        self.app.load_test_items(items)

        # 1. Clean collision-free 2x4 grid spawn FIRST (before moving arm to OBSERVE_8)
        self.app.current_process = f"Test {ts}: Spawning 8 Parts"
        self.app.set_phase(TEST_TITLES[ts], "Spawning 8 objects in collision-free 2x4 grid (zero CAD given to estimator)...")
        for old_pid in ("part_pcb_cover", "part_itl", "occluder_box"):
            self._gz_remove(old_pid)
        for it in self.manifest:
            self._gz_remove(it["id"])
        time.sleep(0.45)

        grid_slots = [
            (0.70, -0.27), (0.70, -0.09), (0.70, 0.09), (0.70, 0.27),
            (0.94, -0.27), (0.94, -0.09), (0.94, 0.09), (0.94, 0.27),
        ]
        rng = random.Random(int(time.time()) % 10000 + ts)
        rng.shuffle(grid_slots)
        for idx, item in enumerate(items):
            if self.app.should_exit_session():
                return
            pid = item["id"]
            gx, gy = grid_slots[idx]
            sx, sy = gx + rng.uniform(-0.012, 0.012), gy + rng.uniform(-0.012, 0.012)
            syaw = rng.uniform(-180.0, 180.0)
            self._gz_spawn(os.path.join(self.pkg_share, "models", pid, "model.sdf"), pid, sx, sy, 0.801, syaw)
            time.sleep(0.10)
            T_gt = np.eye(4, dtype=np.float64)
            T_gt[:3, :3] = R.from_euler("z", math.radians(syaw)).as_matrix()
            T_gt[:3, 3] = [sx, sy, 0.800]
            self.gt_poses[pid] = T_gt
            pts = load_stl_sample_points(os.path.join(self.pkg_share, item["mesh_stl"]), n_samples=1500)
            self.gt_surface_pts[pid] = (T_gt[:3, :3] @ pts.T).T + T_gt[:3, 3]

        # 2. Move to OBSERVE_8 and flush DDS camera queue
        self.app.set_phase(TEST_TITLES[ts], "Moving UR10e to observation pose...")
        self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=2.2, wait=True)
        t_flush = time.time()
        while not self.app.should_exit_session() and (time.time() - t_flush) < 0.75:
            rclpy.spin_once(self, timeout_sec=0.01)
        if self.app.should_exit_session():
            return

        # 3. Live FP16 SAM 2.1 Streaming across 9 static viewpoints
        self.app.current_process = f"Test {ts}: Live SAM 2.1 Streaming"
        self.app.set_phase(TEST_TITLES[ts], "Stage 1–2 / 3 — Live SAM 2.1 streaming segmentation & tracking during wrist scan...")
        scan_wps = [POSES["OBSERVE_8"], SWEEP_ARC[0], SWEEP_ARC[1], SWEEP_ARC[2], SWEEP_ARC[3], SWEEP_ARC[4], SWEEP_ARC[5], SWEEP_ARC[6], POSES["OBSERVE_8"]]
        frames = []
        tracked_masks = {}
        obj_world_pts = {}
        stream_active = False

        def _unpack(res_dict):
            Hm, Wm = res_dict["shape"]
            return [np.unpackbits(pm)[:Hm * Wm].reshape(Hm, Wm).astype(bool) for pm in res_dict["packed_masks"]]

        def _proj_boxes(T_wc, K_c, Hc, Wc):
            T_cw = np.linalg.inv(T_wc)
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
            out = []
            for oid in sorted(obj_world_pts.keys()):
                pts_c = (R_cw @ obj_world_pts[oid].T).T + t_cw
                val = pts_c[:, 2] > 0.10
                if int(val.sum()) < 5:
                    out.append([0, 0, 10, 10])
                    continue
                pc = pts_c[val]
                us = K_c[0, 0] * (pc[:, 0] / pc[:, 2]) + K_c[0, 2]
                vs = K_c[1, 1] * (pc[:, 1] / pc[:, 2]) + K_c[1, 2]
                x0, y0 = max(0, int(np.min(us)) - 10), max(0, int(np.min(vs)) - 10)
                x1, y1 = min(Wc - 1, int(np.max(us)) + 10), min(Hc - 1, int(np.max(vs)) + 10)
                out.append([x0, y0, max(x0 + 4, x1), max(y0 + 4, y1)])
            return out

        try:
            for f_idx, wp in enumerate(scan_wps, start=1):
                if self.app.should_exit_session():
                    return
                if f_idx > 1:
                    res_fut = self.send_trajectory([wp], sec_per_wp=1.45, wait=False)
                    if res_fut is None:
                        return
                    last_st = 0.0
                    while not self.app.should_exit_session() and not res_fut.done():
                        rclpy.spin_once(self, timeout_sec=0.005)
                        if stream_active and self._latest_rgb is not None and self._latest_rgb_stamp > last_st and self._camera_info is not None:
                            last_st = self._latest_rgb_stamp
                            rgb_l = self._latest_rgb.copy()
                            T_l = self.kin.fk_cam_opt(self._lookup_joints(self._latest_rgb_stamp))
                            b_l = _proj_boxes(T_l, self._camera_info, rgb_l.shape[0], rgb_l.shape[1])
                            t0_r = time.perf_counter()
                            sr = srv_rpc({"cmd": "stream_step", "rgb": rgb_l, "boxes": b_l}, timeout=15.0)["result"]
                            ms_l = _unpack(sr)
                            fps = 1000.0 / max((time.perf_counter() - t0_r) * 1000.0, 1.0)
                            self._render_and_publish_live_sam(rgb_l, sr["obj_ids"], ms_l, title=f"SAM 2.1 Live Stream — {len(sr['obj_ids'])} Masks ({fps:.1f} FPS | view {f_idx}/9)")

                t_set = time.time()
                while not self.app.should_exit_session() and (time.time() - t_set) < 0.28:
                    rclpy.spin_once(self, timeout_sec=0.01)
                cap = self._capture_rgbd()
                if cap is None or self.app.should_exit_session():
                    continue
                rgb, depth, K, q = cap
                T_wc = self.kin.fk_cam_opt(q)
                frames.append({"rgb": rgb, "depth": depth, "K": K, "T_world_cam": T_wc})

                if not stream_active:
                    fg0 = self._tabletop_fg_mask(rgb, depth, K, T_wc)
                    init_res = srv_rpc({"cmd": "stream_init", "rgb": rgb, "fg_mask0": fg0}, timeout=60.0)["result"]
                    init_ms = _unpack(init_res)
                    stream_active = len(init_res["obj_ids"]) > 0
                    self._live_cam_preview = False
                    H0, W0 = depth.shape
                    u0, v0 = np.meshgrid(np.arange(W0), np.arange(H0))
                    for oid, m0 in zip(init_res["obj_ids"], init_ms):
                        tracked_masks[int(oid)] = [m0]
                        val = m0 & np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
                        if int(val.sum()) >= 10:
                            zm = depth[val]
                            xm = (u0[val] - K[0, 2]) * zm / K[0, 0]
                            ym = (v0[val] - K[1, 2]) * zm / K[1, 1]
                            pc = np.stack([xm, ym, zm], axis=-1)[::max(1, int(val.sum()) // 120)]
                            obj_world_pts[int(oid)] = (T_wc[:3, :3] @ pc.T).T + T_wc[:3, 3]
                    self._render_and_publish_live_sam(rgb, init_res["obj_ids"], init_ms, title=f"SAM 2.1 Live Stream — {len(init_res['obj_ids'])} Masks (view 1/9)")
                else:
                    b_st = _proj_boxes(T_wc, K, rgb.shape[0], rgb.shape[1])
                    t0_r = time.perf_counter()
                    sr = srv_rpc({"cmd": "stream_step", "rgb": rgb, "boxes": b_st}, timeout=15.0)["result"]
                    ms_st = _unpack(sr)
                    fps = 1000.0 / max((time.perf_counter() - t0_r) * 1000.0, 1.0)
                    for oid, mt in zip(sr["obj_ids"], ms_st):
                        tracked_masks.setdefault(int(oid), []).append(mt)
                    self._render_and_publish_live_sam(rgb, sr["obj_ids"], ms_st, title=f"SAM 2.1 Live Stream — {len(sr['obj_ids'])} Masks ({fps:.1f} FPS | view {f_idx}/9)")

                for it in items:
                    self.app.update_row(it["id"], state=f"SCANNING ({len(frames)}/9)", errors="Live SAM 2.1 streaming...")
        finally:
            if stream_active:
                try:
                    srv_rpc({"cmd": "stream_finish"}, timeout=10.0)
                except Exception:
                    pass

        if self.app.should_exit_session() or not frames:
            return

        sam_objs = [{"obj_idx": oid, "masks": ml} for oid, ml in tracked_masks.items() if len(ml) == len(frames)]
        eval_fr = frames[-1]
        T_wce, Ke, de = eval_fr["T_world_cam"], eval_fr["K"], eval_fr["depth"]
        He, We = de.shape
        ug, vg = np.meshgrid(np.arange(We), np.arange(He))
        centroids = []
        for obj in sam_objs:
            ml = np.asarray(obj["masks"][-1], dtype=bool) & np.isfinite(de) & (de > 0.15)
            if int(ml.sum()) < 20:
                centroids.append(np.array([99.0, 99.0]))
                continue
            zm = de[ml]
            xm = (ug[ml] - Ke[0, 2]) * zm / Ke[0, 0]
            ym = (vg[ml] - Ke[1, 2]) * zm / Ke[1, 1]
            pc = np.stack([xm, ym, zm, np.ones_like(zm)], axis=-1)
            pw = (T_wce @ pc.T).T[:, :3]
            centroids.append(np.median(pw[:, :2], axis=0))

        oid_to_pid = {}
        pids = [it["id"] for it in items]
        if sam_objs and pids:
            cost = np.zeros((len(pids), len(sam_objs)), dtype=np.float64)
            for i, pid in enumerate(pids):
                px, py = float(self.gt_poses[pid][0, 3]), float(self.gt_poses[pid][1, 3])
                for j, cxy in enumerate(centroids):
                    cost[i, j] = math.hypot(px - float(cxy[0]), py - float(cxy[1]))
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] < 0.14:
                    oid_to_pid[sam_objs[j]["obj_idx"]] = pids[i]
                    self.app.update_row(pids[i], state="RECONSTRUCTING", errors="Building 3D mesh + 6D pose...")

        # 4. Stage 3: Open3D Poisson + FoundationPose Model-Free
        self.app.current_process = f"Test {ts}: 3D Recon + 6D Pose"
        self.app.set_phase(TEST_TITLES[ts], "Stage 3 / 3 — Building CAD-less 3D meshes & running FoundationPose Model-Free...")
        pose_resp = srv_rpc({
            "cmd": "reconstruct_and_estimate",
            "frames": frames,
            "objects": sam_objs,
            "eval_frame_idx": -1,
            "iteration": 5,
        }, timeout=240.0)["results"]

        if self.app.should_exit_session():
            return

        n_ok = 0
        trans_list, adds_list = [], []
        rows_log = []
        for oid, pid in oid_to_pid.items():
            if oid not in pose_resp:
                self.app.update_row(pid, state="FAILED", errors="Reconstruction / FP failed", grasp="NOT GRASPABLE")
                continue
            r_est = pose_resp[oid]
            pose_w = eval_fr["T_world_cam"] @ np.asarray(r_est["pose_in_cam"], dtype=np.float64)
            verts = np.asarray(r_est["recon_vertices"], dtype=np.float64)
            est_pts = (pose_w[:3, :3] @ verts.T).T + pose_w[:3, 3]
            met = compute_cadless_metrics(est_pts, self.gt_surface_pts[pid])
            is_grasp = (met["trans_err_mm"] < 10.0) and (met["adds_mm"] < 6.0)
            n_ok += int(is_grasp)
            trans_list.append(met["trans_err_mm"])
            adds_list.append(met["adds_mm"])

            # Tight PCA-aligned 3D OBB for RViz2
            xy_c = est_pts[:, :2] - np.mean(est_pts[:, :2], axis=0)
            evals, evecs = np.linalg.eigh(np.cov(xy_c.T))
            umaj = evecs[:, np.argmax(evals)]
            umin = np.array([-umaj[1], umaj[0]])
            R_obb = np.eye(3, dtype=np.float64)
            R_obb[:2, 0], R_obb[:2, 1] = umaj, umin
            ploc = (R_obb.T @ est_pts.T).T
            lmin, lmax = np.percentile(ploc, 1, axis=0), np.percentile(ploc, 99, axis=0)
            ext = np.maximum(lmax - lmin, 0.008)
            T_box = np.eye(4, dtype=np.float64)
            T_box[:3, :3], T_box[:3, 3] = R_obb, R_obb @ (0.5 * (lmin + lmax))
            self.est_boxes[pid] = (T_box, ext, is_grasp)

            self.app.update_row(
                pid,
                state="POSE ESTIMATED",
                errors=f"Trans: {met['trans_err_mm']:.1f}mm | ADD-S: {met['adds_mm']:.1f}mm | Rot: {met['rot_err_deg']:.1f}°",
                grasp="GRASPABLE" if is_grasp else "NOT GRASPABLE",
            )
            rows_log.append({"test_set": ts, "part_id": pid, **met, "graspable": is_grasp})

        pct = 100.0 * n_ok / max(len(items), 1)
        mt = float(np.mean(trans_list)) if trans_list else 0.0
        ma = float(np.mean(adds_list)) if adds_list else 0.0
        self.app.set_footer(f"Test {ts} Complete — Graspable: {n_ok}/{len(items)} ({pct:.1f}%)  |  Mean Trans: {mt:.2f} mm  |  Mean ADD-S: {ma:.2f} mm")
        self.app.set_phase(TEST_TITLES[ts], "Evaluation complete! Inspect RViz2 or click [End Test] to choose another test.")
        self.app.current_process = "Complete (Idle)"

        # Optional CSV/JSON logging (OFF by default; opt-in via CADLESS_SAVE_LOGS=1)
        if os.environ.get("CADLESS_SAVE_LOGS", "0") == "1" and rows_log:
            log_dir = "/home/lms/ur10e_perception_workcell/cadless_benchmark_logs"
            os.makedirs(log_dir, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            with open(os.path.join(log_dir, f"cadless_t{ts}_{stamp}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_log[0].keys()))
                w.writeheader()
                w.writerows(rows_log)

        # Stay alive cleanly keeping RViz2 markers/TFs published until user clicks End Test or Terminate
        while not self.app.should_exit_session():
            rclpy.spin_once(self, timeout_sec=0.05)


class CadlessExperimentApp:
    """Task 1 Desktop App: Home Screen (3 Test Cards) <-> Live SAM 2.1 + FoundationPose Screen."""

    STATE_COLORS = {
        "PENDING": "#475569",
        "SCANNING": "#d97706",
        "SAM2 TRACKED": "#2563eb",
        "RECONSTRUCTING": "#7c3aed",
        "POSE ESTIMATED": "#0d9488",
        "FAILED": "#dc2626",
    }
    GRASP_COLORS = {"GRASPABLE": "#059669", "NOT GRASPABLE": "#dc2626", "PENDING": "#475569"}

    def __init__(self):
        self.pkg_share = get_package_share_directory("ur10e_perception_workcell")
        with open(os.path.join(self.pkg_share, "models", "cadless_parts_manifest.json"), "r") as f:
            self.manifest = json.load(f)

        self._ui_q = queue.Queue()
        self._frame_lock = threading.Lock()
        self._pending_frame = None
        self.end_test_ev = threading.Event()
        self.terminate_ev = threading.Event()

        self._sim_proc = None
        self._srv_proc = None
        self._worker_thread = None
        self.current_process = "Home Screen"

        self.root = tk.Tk()
        self.root.title("SAM 2.1 + FoundationPose (CAD-less) — Live 6D Pose & Graspability Monitor")
        self.root.configure(bg="#0b1220")
        self._maximize_window()
        self.root.protocol("WM_DELETE_WINDOW", self.on_terminate_program)

        self._home_photos = {}
        self._thumbs = {}
        self._live_photo = None
        self.rows = {}

        self._container = tk.Frame(self.root, bg="#0b1220")
        self._container.pack(fill="both", expand=True)

        threading.Thread(target=self._gpu_monitor_loop, daemon=True).start()
        self._build_home_screen()
        self._poll_ui()

    def _maximize_window(self):
        try:
            self.root.attributes("-zoomed", True)
        except Exception:
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            self.root.geometry(f"{sw}x{sh}+0+0")

    def set_topmost(self, enabled: bool):
        def _apply():
            try:
                self.root.attributes("-topmost", bool(enabled))
                self.root.lift()
                if not enabled:
                    self.root.focus_force()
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
                fn = self._ui_q.get_nowait()
                fn()
        except queue.Empty:
            pass

        frame_to_show = None
        with self._frame_lock:
            if self._pending_frame is not None:
                frame_to_show = self._pending_frame
                self._pending_frame = None
        if frame_to_show is not None and hasattr(self, "sam_img_lbl") and self.sam_img_lbl.winfo_exists():
            ppm, title = frame_to_show
            if title and hasattr(self, "sam_title_lbl") and self.sam_title_lbl.winfo_exists():
                self.sam_title_lbl.config(text=title)
            photo = tk.PhotoImage(data=ppm)
            self._live_photo = photo
            self.sam_img_lbl.config(image=photo, text="", width=700, height=525, padx=0, pady=0)

        self.root.after(33, self._poll_ui)

    def push_live_image(self, rgb_img: np.ndarray, title: str = None):
        ppm = rgb_to_ppm(rgb_img, 700, 525)
        with self._frame_lock:
            self._pending_frame = (ppm, title)

    def set_phase(self, title: str, sub: str = None):
        def _do():
            if hasattr(self, "phase_lbl") and self.phase_lbl.winfo_exists():
                self.phase_lbl.config(text=title)
            if sub and hasattr(self, "sub_lbl") and self.sub_lbl.winfo_exists():
                self.sub_lbl.config(text=sub)
        self._ui_q.put(_do)

    def set_footer(self, txt: str):
        self._ui_q.put(lambda: hasattr(self, "footer_lbl") and self.footer_lbl.winfo_exists() and self.footer_lbl.config(text=txt))

    def load_test_items(self, items: list):
        def _do():
            if not hasattr(self, "tbl") or not self.tbl.winfo_exists():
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
                    im = tk.PhotoImage(file=tpath).subsample(4, 4)
                    self._thumbs[pid] = im
                    lbl_img = tk.Label(self.tbl, image=im, bg=row_bg)
                else:
                    lbl_img = tk.Label(self.tbl, text="?", width=5, bg=row_bg, fg="#e2e8f0")
                lbl_img.grid(row=idx, column=0, padx=5, pady=4, sticky="w")
                tk.Label(self.tbl, text=item["display_name"], width=17, font=("DejaVu Sans", 9, "bold"), fg="#f1f5f9", bg=row_bg, anchor="w").grid(row=idx, column=1, padx=5, pady=4, sticky="w")
                st_lbl = tk.Label(self.tbl, text="PENDING", width=16, font=("DejaVu Sans", 8, "bold"), fg="#ffffff", bg=self.STATE_COLORS["PENDING"], padx=5, pady=5)
                st_lbl.grid(row=idx, column=2, padx=5, pady=4, sticky="w")
                err_lbl = tk.Label(self.tbl, text="Pending scan...", width=28, font=("DejaVu Sans", 9), fg="#94a3b8", bg=row_bg, anchor="w")
                err_lbl.grid(row=idx, column=3, padx=5, pady=4, sticky="w")
                gr_lbl = tk.Label(self.tbl, text="PENDING", width=16, font=("DejaVu Sans", 8, "bold"), fg="#ffffff", bg=self.GRASP_COLORS["PENDING"], padx=5, pady=5)
                gr_lbl.grid(row=idx, column=4, padx=5, pady=4, sticky="w")
                self.rows[pid] = {"state": st_lbl, "errors": err_lbl, "grasp": gr_lbl}
        self._ui_q.put(_do)

    def update_row(self, pid: str, state: str = None, errors: str = None, grasp: str = None):
        def _do():
            if pid not in self.rows:
                return
            r = self.rows[pid]
            if not r["state"].winfo_exists():
                return
            if state is not None:
                r["state"].config(text=state, bg=self.STATE_COLORS.get(state.split(" (")[0], "#475569"))
            if errors is not None:
                r["errors"].config(text=errors, fg="#e2e8f0" if "Trans:" in errors else "#94a3b8")
            if grasp is not None:
                r["grasp"].config(text=grasp, bg=self.GRASP_COLORS.get(grasp, "#475569"))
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
            time.sleep(0.9)

    def _clear_container(self):
        for w in self._container.winfo_children():
            w.destroy()

    def _build_home_screen(self):
        self._clear_container()
        self.current_process = "Home Screen (Select Test)"

        hdr = tk.Frame(self._container, bg="#0f172a", padx=28, pady=16)
        hdr.pack(fill="x", side="top")
        tk.Label(hdr, text="CAD-less 6D Pose Estimation (SAM 2.1 + FoundationPose)  •  Select Test", font=("DejaVu Sans", 16, "bold"), fg="#f8fafc", bg="#0f172a", anchor="w").pack(fill="x")
        tk.Label(hdr, text="Choose a test set below to launch Gazebo, RViz2, Live SAM 2.1 Streaming & FoundationPose Model-Free (Zero CAD).", font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0f172a", anchor="w").pack(fill="x", pady=(4, 0))
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="top")

        ftr = tk.Frame(self._container, bg="#0f172a", padx=24, pady=12)
        ftr.pack(fill="x", side="bottom")
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="bottom")
        self.gpu_lbl = tk.Label(ftr, text="GPU: --", font=("DejaVu Sans", 9, "bold"), fg="#facc15", bg="#0f172a", anchor="w")
        self.gpu_lbl.pack(side="left")
        tk.Button(ftr, text="Terminate Program", font=("DejaVu Sans", 10, "bold"), fg="#ffffff", bg="#dc2626", activebackground="#b91c1c", relief="flat", padx=18, pady=7, cursor="hand2", command=self.on_terminate_program).pack(side="right")

        cards_wrap = tk.Frame(self._container, bg="#0b1220", padx=28, pady=28)
        cards_wrap.pack(fill="both", expand=True)
        for c in range(3):
            cards_wrap.grid_columnconfigure(c, weight=1)
        cards_wrap.grid_rowconfigure(0, weight=1)

        accent = {1: "#38bdf8", 2: "#10b981", 3: "#a855f7"}
        self._home_photos.clear()
        for idx, ts in enumerate((1, 2, 3)):
            card = tk.Frame(cards_wrap, bg="#111c30", padx=18, pady=18, highlightbackground="#24324a", highlightthickness=1)
            card.grid(row=0, column=idx, sticky="nsew", padx=12)
            tk.Label(card, text=f"TEST {ts}", font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg=accent[ts], padx=10, pady=2).pack(anchor="w")
            tk.Label(card, text=TEST_TITLES[ts].split("—", 1)[-1].strip(), font=("DejaVu Sans", 12, "bold"), fg="#f8fafc", bg="#111c30", anchor="w", wraplength=420, justify="left").pack(fill="x", pady=(8, 4))
            tk.Label(card, text=TEST_CARD_SUBTITLES[ts], font=("DejaVu Sans", 9), fg="#94a3b8", bg="#111c30", anchor="w", justify="left").pack(fill="x", pady=(0, 12))
            ppm = build_test_layout_preview_ppm(self.manifest, self.pkg_share, ts, w=440, h=250)
            photo = tk.PhotoImage(data=ppm)
            self._home_photos[ts] = photo
            img_lbl = tk.Label(card, image=photo, bg="#0b1220", cursor="hand2", highlightbackground="#334155", highlightthickness=1)
            img_lbl.pack(pady=(4, 16))
            img_lbl.bind("<Button-1>", lambda _e, t=ts: self.start_test_session(t))
            tk.Button(card, text=f"Launch Test {ts}", font=("DejaVu Sans", 11, "bold"), fg="#0f172a", bg=accent[ts], activebackground="#e2e8f0", relief="flat", padx=18, pady=9, cursor="hand2", command=lambda t=ts: self.start_test_session(t)).pack(fill="x", side="bottom")

    def _build_experiment_screen(self, test_set: int):
        self._clear_container()

        hdr = tk.Frame(self._container, bg="#0f172a", padx=22, pady=12)
        hdr.pack(fill="x", side="top")
        hdr_top = tk.Frame(hdr, bg="#0f172a")
        hdr_top.pack(fill="x")
        tk.Label(hdr_top, text="CAD-less 6D Pose Estimation  •  SAM 2.1 + FoundationPose Model-Free", font=("DejaVu Sans", 14, "bold"), fg="#f8fafc", bg="#0f172a", anchor="w").pack(side="left")
        tk.Label(hdr_top, text="ZERO-CAD MODE", font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg="#38bdf8", padx=10, pady=3).pack(side="right")
        self.phase_lbl = tk.Label(hdr, text=TEST_TITLES[test_set], font=("DejaVu Sans", 10, "bold"), fg="#38bdf8", bg="#0f172a", anchor="w")
        self.phase_lbl.pack(fill="x", pady=(4, 1))
        self.sub_lbl = tk.Label(hdr, text="Launching Gazebo, RViz2 & SAM 2.1 + FoundationPose server...", font=("DejaVu Sans", 9), fg="#94a3b8", bg="#0f172a", anchor="w")
        self.sub_lbl.pack(fill="x")
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="top")

        # Always-Active Footer with End Test & Terminate Program bottom-right
        ftr = tk.Frame(self._container, bg="#0f172a", padx=22, pady=10)
        ftr.pack(fill="x", side="bottom")
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="bottom")

        ftr_left = tk.Frame(ftr, bg="#0f172a")
        ftr_left.pack(side="left", fill="x", expand=True)
        self.footer_lbl = tk.Label(ftr_left, text="Pipeline: Live SAM 2.1 Streaming (FP16) -> Open3D Poisson -> FoundationPose Model-Free", font=("DejaVu Sans", 9, "bold"), fg="#38bdf8", bg="#0f172a", anchor="w")
        self.footer_lbl.pack(fill="x")
        self.gpu_lbl = tk.Label(ftr_left, text="GPU: --", font=("DejaVu Sans", 9, "bold"), fg="#facc15", bg="#0f172a", anchor="w")
        self.gpu_lbl.pack(fill="x", pady=(2, 0))

        tk.Button(ftr, text="Terminate Program", font=("DejaVu Sans", 9, "bold"), fg="#ffffff", bg="#dc2626", activebackground="#b91c1c", relief="flat", padx=14, pady=6, cursor="hand2", command=self.on_terminate_program).pack(side="right", padx=(8, 0))
        tk.Button(ftr, text="End Test", font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg="#f59e0b", activebackground="#d97706", relief="flat", padx=14, pady=6, cursor="hand2", command=self.on_end_test).pack(side="right")

        # Two-Card Body
        body = tk.Frame(self._container, bg="#0b1220", padx=22, pady=14)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=5)
        body.grid_columnconfigure(1, weight=5)
        body.grid_rowconfigure(0, weight=1)

        left_card = tk.Frame(body, bg="#111c30", padx=16, pady=14, highlightbackground="#24324a", highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        tk.Label(left_card, text="6D Pose & Graspability Evaluation (8 Parts)", font=("DejaVu Sans", 11, "bold"), fg="#e2e8f0", bg="#111c30", anchor="w").pack(fill="x", pady=(0, 10))
        tk.Frame(left_card, bg="#24324a", height=1).pack(fill="x", pady=(0, 10))
        self.tbl = tk.Frame(left_card, bg="#111c30")
        self.tbl.pack(fill="both", expand=True, anchor="nw")
        for c_idx, (title, w) in enumerate([("Part", 6), ("Object Name", 17), ("State", 16), ("Pose Errors (vs. GT)", 28), ("Graspable (<10mm / <6mm)", 23)]):
            tk.Label(self.tbl, text=title, width=w, font=("DejaVu Sans", 9, "bold"), fg="#94a3b8", bg="#111c30", anchor="w").grid(row=0, column=c_idx, padx=5, pady=(0, 8), sticky="w")

        right_card = tk.Frame(body, bg="#111c30", padx=16, pady=14, highlightbackground="#24324a", highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew")
        sam_hdr = tk.Frame(right_card, bg="#111c30")
        sam_hdr.pack(fill="x", pady=(0, 10))
        self.sam_title_lbl = tk.Label(sam_hdr, text="SAM 2.1 Raw Output (2D Masks + Track IDs)", font=("DejaVu Sans", 11, "bold"), fg="#38bdf8", bg="#111c30", anchor="w")
        self.sam_title_lbl.pack(side="left")
        tk.Label(sam_hdr, text="LIVE", font=("DejaVu Sans", 8, "bold"), fg="#ffffff", bg="#059669", padx=8, pady=2).pack(side="right")
        tk.Frame(right_card, bg="#24324a", height=1).pack(fill="x", pady=(0, 10))
        img_wrap = tk.Frame(right_card, bg="#0b1220", highlightbackground="#334155", highlightthickness=1)
        img_wrap.pack(expand=True)
        self.sam_img_lbl = tk.Label(img_wrap, text="Launching Gazebo & RViz2...", font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0b1220", padx=24, pady=24)
        self.sam_img_lbl.pack()
        tk.Label(right_card, text="Class-agnostic SAM 2.1 output only: 2D Binary Masks + Track IDs", font=("DejaVu Sans", 8), fg="#64748b", bg="#111c30", anchor="center").pack(fill="x", pady=(10, 0))

    # ---------------- Lifecycle & Subprocess Control ----------------
    def on_end_test(self):
        self.end_test_ev.set()
        self.set_phase("Ending test...", "Shutting down Gazebo & RViz2 and returning to Home Screen...")

    def on_terminate_program(self):
        self.end_test_ev.set()
        self.terminate_ev.set()
        threading.Thread(target=self._shutdown_all_and_exit, daemon=True).start()

    def _ensure_server(self):
        try:
            if srv_rpc({"cmd": "ping"}, timeout=1.0).get("status") == "ok":
                return
        except Exception:
            pass
        srv = os.path.join(SCRIPT_DIR, "cadless_sam2_fp_server.py")
        self._srv_proc = subprocess.Popen([FP_PYTHON, srv], cwd="/home/lms/ur10e_perception_workcell")
        t0 = time.time()
        while not self.should_exit_session() and (time.time() - t0) < 60.0:
            try:
                if srv_rpc({"cmd": "ping"}, timeout=1.5).get("status") == "ok":
                    return
            except Exception:
                time.sleep(0.5)

    def _stop_sim_processes(self):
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

    def _stop_server(self):
        try:
            srv_rpc({"cmd": "shutdown"}, timeout=1.5)
        except Exception:
            pass
        if self._srv_proc is not None:
            try:
                self._srv_proc.terminate()
            except Exception:
                pass
            self._srv_proc = None

    def _shutdown_all_and_exit(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=6.0)
        self._stop_sim_processes()
        self._stop_server()
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        os._exit(0)

    def start_test_session(self, test_set: int):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self.end_test_ev.clear()
        self._build_experiment_screen(test_set)
        self._worker_thread = threading.Thread(target=self._session_worker, args=(test_set,), daemon=True)
        self._worker_thread.start()

    def _session_worker(self, test_set: int):
        node = None
        try:
            self.current_process = f"Launching Test {test_set}"
            self.set_topmost(True)
            self._stop_sim_processes()
            self._sim_proc = subprocess.Popen(
                ["ros2", "launch", "ur10e_perception_workcell", "sim.launch.py", "gazebo_gui:=true", "rviz:=true"],
                preexec_fn=os.setsid,
            )
            self._ensure_server()
            if self.should_exit_session():
                return
            if not rclpy.ok():
                rclpy.init()
            node = CadlessSessionNode(self, test_set)
            if not node.wait_for_sim_ready() or self.should_exit_session():
                return
            threading.Timer(2.5, lambda: self.set_topmost(False)).start()
            node.run_test()
        except Exception as e:
            print(f"[CadlessApp] Session error: {e}", flush=True)
        finally:
            self.set_topmost(False)
            if node is not None:
                node.stop_viz()
                try:
                    node.destroy_node()
                except Exception:
                    pass
            self._stop_sim_processes()
            if not self.terminate_ev.is_set():
                self._ui_q.put(self._build_home_screen)

    def run(self):
        self.root.mainloop()


def main():
    app = CadlessExperimentApp()
    app.run()


if __name__ == "__main__":
    main()
