#!/usr/bin/env python3
"""
Task 2 — Full Interactive Desktop App:
  Home Screen (3 Test Layout Cards) -> Launch Gazebo + RViz2 for Selected Test ->
  Natural-Language Command (Qwen2.5-VL -> Live SAM 2.1 -> CAD-less 6D Pose) ->
  Always-Active [Stop Command Execution], [End Test], and [Terminate Program].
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

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point, TransformStamped
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import ColorRGBA
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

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

QWEN_PYTHON = "/home/lms/miniforge3/envs/qwen_vl/bin/python3"
QWEN_HOST = "127.0.0.1"
QWEN_PORT = int(os.environ.get("QWEN_SERVER_PORT", "5557"))

TEST_CARD_SUBTITLES = {
    1: "8 real industrial RENEE & Masterly parts\nevaluated completely CAD-less (0 meshes).",
    2: "8 unusual non-COCO mechanical geometries\nwith distinct colors & asymmetric profiles.",
    3: "8 purely abstract procedural shapes,\nall matte monochrome light-grey (hardest!).",
}

QUICK_PROMPTS = {
    1: [
        ("Green PCB", "Pick the green rectangular circuit board"),
        ("Blue Block", "Pick the blue industrial part"),
        ("Black Hinge (holes)", "Pick the elongated black hinge with screw holes"),
        ("Black Cover (smooth)", "Pick the smooth rounded black hinge cover"),
        ("White Relay", "Pick the small light grey electrical relay"),
    ],
    2: [
        ("Turquoise U-Clamp", "Pick the turquoise U-shaped clamp"),
        ("Orange Y-Manifold", "Pick the orange Y-shaped three-way manifold"),
        ("Pink C-Collar", "Pick the pink C-shaped open collar"),
        ("Purple Z-Crank", "Pick the purple Z-shaped crank"),
    ],
    3: [
        ("3-Armed Starfish", "Pick the three-armed starfish shaped object"),
        ("Twisted Ring", "Pick the hollow circular ring object"),
        ("Spiked Spire", "Pick the pointed cone spire object"),
        ("Zigzag Wedge", "Pick the zigzag stepped wedge object"),
    ],
}


def qwen_rpc(payload: dict, timeout: float = 90.0) -> dict:
    s = socket.create_connection((QWEN_HOST, QWEN_PORT), timeout=timeout)
    data = pickle.dumps(payload, protocol=4)
    s.sendall(struct.pack(">I", len(data)) + data)
    raw_len = bytearray()
    while len(raw_len) < 4:
        c = s.recv(4 - len(raw_len))
        if not c:
            raise ConnectionError("QwenVL server closed")
        raw_len.extend(c)
    (msg_len,) = struct.unpack(">I", bytes(raw_len))
    buf = bytearray()
    while len(buf) < msg_len:
        c = s.recv(msg_len - len(buf))
        if not c:
            raise ConnectionError("QwenVL server closed mid-payload")
        buf.extend(c)
    s.close()
    return pickle.loads(bytes(buf))


def rgb_to_ppm(rgb_img: np.ndarray, w: int, h: int) -> bytes:
    rgb_u8 = np.ascontiguousarray(rgb_img, dtype=np.uint8)
    resized = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_AREA)
    return f"P6\n{w} {h}\n255\n".encode("ascii") + resized.tobytes()


def build_test_layout_preview_ppm(manifest: list, pkg_share: str, test_set: int, w: int = 440, h: int = 240) -> bytes:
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


class UR10eCamKinematics:
    """Exact calibrated UR10e FK + Camera optical frame."""

    def __init__(self):
        self.pedestal_z = 0.75

    @staticmethod
    def _tf(xyz, rpy, axis_rot=0.0):
        T = np.eye(4)
        T[:3, :3] = R.from_euler("xyz", rpy).as_matrix()
        T[:3, 3] = xyz
        if axis_rot != 0.0:
            Rz = np.eye(4)
            Rz[:3, :3] = R.from_euler("z", axis_rot).as_matrix()
            T = T @ Rz
        return T

    def fk_tool0(self, q):
        T = self._tf([0, 0, self.pedestal_z], [0, 0, 0])
        T = T @ self._tf([0, 0, 0], [0, 0, math.pi])
        T = T @ self._tf([0, 0, 0.1807], [0, 0, 0], q[0])
        T = T @ self._tf([0, 0, 0], [math.pi / 2.0, 0, 0], q[1])
        T = T @ self._tf([-0.6127, 0, 0], [0, 0, 0], q[2])
        T = T @ self._tf([-0.57155, 0, 0.17415], [0, 0, 0], q[3])
        T = T @ self._tf([0, -0.11985, 0], [math.pi / 2.0, 0, 0], q[4])
        T = T @ self._tf([0, 0.11655, 0], [math.pi / 2.0, math.pi, math.pi], q[5])
        T = T @ self._tf([0, 0, 0], [0, -math.pi / 2.0, -math.pi / 2.0])
        T = T @ self._tf([0, 0, 0], [math.pi / 2.0, 0, math.pi / 2.0])
        return T

    def fk_cam_opt(self, q):
        T = self.fk_tool0(q)
        T = T @ self._tf([0.095, 0, 0.135], [0, -math.pi / 2.0, 0])
        T = T @ self._tf([0, 0, 0], [-math.pi / 2.0, 0, -math.pi / 2.0])
        return T


class VlmSessionNode(Node):
    """Per-test ROS 2 node created when a test starts and destroyed cleanly on End Test."""

    def __init__(self, app, test_set: int):
        super().__init__(f"vlm_cadless_session_t{test_set}_{int(time.time()) % 10000}")
        self.app = app
        self.test_set = test_set
        self.pkg_share = app.pkg_share
        self.manifest = app.manifest
        self.kin = UR10eCamKinematics()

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
        self._pose_memory = {}  # pid -> cached 6D pose, OBB, metrics & centroid (cleared on new test)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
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

        box_arr = MarkerArray()
        db = Marker(); db.header.frame_id = "world"; db.header.stamp = now; db.action = Marker.DELETEALL
        box_arr.markers.append(db)
        tfs = []
        for idx, (pid, (T_box, ext, is_grasp)) in enumerate(self.est_boxes.items()):
            q = R.from_matrix(T_box[:3, :3]).as_quat()
            tf_m = TransformStamped()
            tf_m.header.stamp = now; tf_m.header.frame_id = "world"; tf_m.child_frame_id = f"vlm_target_{pid}"
            tf_m.transform.translation.x, tf_m.transform.translation.y, tf_m.transform.translation.z = float(T_box[0, 3]), float(T_box[1, 3]), float(T_box[2, 3])
            tf_m.transform.rotation.x, tf_m.transform.rotation.y, tf_m.transform.rotation.z, tf_m.transform.rotation.w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            tfs.append(tf_m)
            # Crisp tight Oriented 3D Wireframe Bounding Box (12 edges LINE_LIST, bright green!)
            bm = Marker()
            bm.header.frame_id = "world"; bm.header.stamp = now; bm.ns = "vlm_cadless_box"; bm.id = idx
            bm.type = Marker.LINE_LIST; bm.action = Marker.ADD
            bm.pose.position.x, bm.pose.position.y, bm.pose.position.z = float(T_box[0, 3]), float(T_box[1, 3]), float(T_box[2, 3])
            bm.pose.orientation.x, bm.pose.orientation.y, bm.pose.orientation.z, bm.pose.orientation.w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            bm.scale.x = 0.0035  # crisp 3.5mm wireframe lines
            bm.color = ColorRGBA(r=0.0, g=0.95, b=0.35, a=1.0) if is_grasp else ColorRGBA(r=0.95, g=0.20, b=0.20, a=1.0)
            hx, hy, hz = float(ext[0]) * 0.5, float(ext[1]) * 0.5, float(ext[2]) * 0.5
            corners = [
                (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                (-hx, -hy,  hz), (hx, -hy,  hz), (hx, hy,  hz), (-hx, hy,  hz),
            ]
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            for i0, i1 in edges:
                bm.points.append(Point(x=corners[i0][0], y=corners[i0][1], z=corners[i0][2]))
                bm.points.append(Point(x=corners[i1][0], y=corners[i1][1], z=corners[i1][2]))
            box_arr.markers.append(bm)

            # Compact 3D Text label right above the box
            tm = Marker()
            tm.header.frame_id = "world"; tm.header.stamp = now; tm.ns = "vlm_cadless_lbl"; tm.id = idx
            tm.type = Marker.TEXT_VIEW_FACING; tm.action = Marker.ADD
            tm.pose.position.x, tm.pose.position.y, tm.pose.position.z = float(T_box[0, 3]), float(T_box[1, 3]), float(T_box[2, 3] + ext[2] * 0.5 + 0.035)
            tm.scale.z = 0.022
            tm.color = ColorRGBA(r=0.1, g=1.0, b=0.45, a=1.0) if is_grasp else ColorRGBA(r=1.0, g=0.3, b=0.3, a=1.0)
            tm.text = pid
            box_arr.markers.append(tm)
        if tfs:
            self._tf_broadcaster.sendTransform(tfs)
        self._marker_pub.publish(box_arr)

    def _capture_rgbd(self, min_rgb_stamp: float = -1.0):
        self._latest_rgb = None
        self._latest_depth = None
        t0 = time.time()
        while not self.app.should_exit_session() and (time.time() - t0) < 5.0:
            rclpy.spin_once(self, timeout_sec=0.01)
            if (
                self._latest_rgb is not None
                and self._latest_depth is not None
                and self._current_joints is not None
                and self._latest_rgb_stamp > min_rgb_stamp
                and abs(self._latest_rgb_stamp - self._latest_depth_stamp) < 0.25
            ):
                q = self._lookup_joints(self._latest_depth_stamp)
                return self._latest_rgb.copy(), self._latest_depth.copy(), self._camera_info.copy(), list(q)
        if self._latest_rgb is not None and self._latest_depth is not None and self._current_joints is not None:
            q = self._lookup_joints(self._latest_depth_stamp)
            return self._latest_rgb.copy(), self._latest_depth.copy(), self._camera_info.copy(), list(q)
        return None

    def send_trajectory(self, wp_list: list, sec_per_wp: float = 2.0, wait: bool = True, allow_cmd_abort: bool = False):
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
            if allow_cmd_abort and self.app.stop_cmd_ev.is_set():
                return None, None
            rclpy.spin_once(self, timeout_sec=0.02)
        if self.app.should_exit_session():
            return None, None
        gh = fut.result()
        res_fut = gh.get_result_async()
        if wait:
            while not self.app.should_exit_session() and not res_fut.done():
                if allow_cmd_abort and self.app.stop_cmd_ev.is_set():
                    try:
                        gh.cancel_goal_async()
                    except Exception:
                        pass
                    return gh, None
                rclpy.spin_once(self, timeout_sec=0.02)
        return gh, res_fut

    def _gz_set_pose(self, name: str, x: float, y: float, z: float, yaw_deg: float):
        q = R.from_euler("z", math.radians(yaw_deg)).as_quat()
        req = f'name: "{name}", position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, orientation: {{x: {q[0]:.5f}, y: {q[1]:.5f}, z: {q[2]:.5f}, w: {q[3]:.5f}}}'
        subprocess.run([GZ_BIN, "service", "-s", "/world/table_scene/set_pose", "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", req], capture_output=True, text=True, timeout=3.0)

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

    def setup_scene(self):
        self.app.set_phase(f"Spawning {TEST_TITLES[self.test_set]}...")
        self.est_boxes.clear()
        self.gt_poses.clear()
        self.gt_surface_pts.clear()
        self._pose_memory.clear()

        items = [it for it in self.manifest if it["test_set"] == self.test_set]
        self.active_items = items

        # 1. Remove ALL existing tabletop models FIRST (before moving arm to OBSERVE_8!)
        for old_pid in ("part_pcb_cover", "part_itl", "occluder_box"):
            self._gz_remove(old_pid)
        for it in self.manifest:
            self._gz_remove(it["id"])
        time.sleep(0.45)

        # 2. Guaranteed collision-free 2x4 jittered grid (24cm X-spacing, 18cm Y-spacing -> ZERO overlaps, 100% in FOV!)
        grid_slots = [
            (0.70, -0.27), (0.70, -0.09), (0.70, 0.09), (0.70, 0.27),
            (0.94, -0.27), (0.94, -0.09), (0.94, 0.09), (0.94, 0.27),
        ]
        rng = random.Random(int(time.time()) % 10000 + self.test_set)
        rng.shuffle(grid_slots)

        for idx, item in enumerate(items):
            if self.app.should_exit_session():
                return
            pid = item["id"]
            gx, gy = grid_slots[idx]
            sx = gx + rng.uniform(-0.012, 0.012)
            sy = gy + rng.uniform(-0.012, 0.012)
            syaw = rng.uniform(-180.0, 180.0)

            self._gz_spawn(os.path.join(self.pkg_share, "models", pid, "model.sdf"), pid, sx, sy, 0.801, syaw)
            time.sleep(0.10)
            T_gt = np.eye(4, dtype=np.float64)
            T_gt[:3, :3] = R.from_euler("z", math.radians(syaw)).as_matrix()
            T_gt[:3, 3] = [sx, sy, 0.800]
            self.gt_poses[pid] = T_gt
            pts = load_stl_sample_points(os.path.join(self.pkg_share, item["mesh_stl"]), n_samples=1500)
            self.gt_surface_pts[pid] = (T_gt[:3, :3] @ pts.T).T + T_gt[:3, 3]

        # 3. NOW move robot cleanly to OBSERVE_8 once all 8 parts are already settled on the tabletop!
        self.app.set_phase(f"Moving UR10e to observation pose for {TEST_TITLES[self.test_set]}...")
        self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=2.2, wait=True)
        # Wait for >= 3 brand-new camera frames AFTER arriving at OBSERVE_8 (using camera's own clock!)
        prev_cam_stamp = self._latest_rgb_stamp
        fresh_frames = 0
        t_flush = time.time()
        while not self.app.should_exit_session() and (time.time() - t_flush) < 4.0:
            rclpy.spin_once(self, timeout_sec=0.01)
            if self._latest_rgb_stamp > prev_cam_stamp + 1e-4:
                prev_cam_stamp = self._latest_rgb_stamp
                fresh_frames += 1
                if fresh_frames >= 3 and (time.time() - t_flush) >= 0.45:
                    break
        if not self.app.should_exit_session():
            self.build_initial_semantic_inventory(min_rgb_stamp=prev_cam_stamp)
        self.app.set_phase(f"{TEST_TITLES[self.test_set]} — Ready for your command!")

    def _tabletop_fg_mask(self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray) -> np.ndarray:
        """
        Hybrid Depth + Color-Chroma tabletop foreground mask:
          - Depth plane catches 100% of raised objects (including matte monochrome grey Test 3!)
          - Chroma/saturation catches 100% of ultra-thin flat colored objects (e.g., 5mm green PCB)
            while rejecting dark-beige shadows!
        """
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = np.isfinite(depth) & (depth > 0.15) & (depth < 2.2)
        zc = np.where(valid, depth, 0.0)
        xc = (u - K[0, 2]) * zc / K[0, 0]
        yc = (v - K[1, 2]) * zc / K[1, 1]
        pts_cam = np.stack([xc, yc, zc, np.ones_like(zc)], axis=-1).reshape(-1, 4)
        pts_w = (T_world_cam @ pts_cam.T).T[:, :3].reshape(H, W, 3)

        in_roi = (
            valid
            & (pts_w[..., 0] > 0.56) & (pts_w[..., 0] < 1.18)
            & (pts_w[..., 1] > -0.44) & (pts_w[..., 1] < 0.44)
        )
        on_tbl = in_roi & (pts_w[..., 2] > 0.785) & (pts_w[..., 2] < 0.815)
        z_thresh = 0.8025
        if int(on_tbl.sum()) > 500:
            sub = pts_w[on_tbl][::max(1, int(on_tbl.sum()) // 2000)]
            A = np.column_stack([sub[:, 0], sub[:, 1], np.ones(len(sub))])
            coef, _, _, _ = np.linalg.lstsq(A, sub[:, 2], rcond=None)
            z_thresh = coef[0] * pts_w[..., 0] + coef[1] * pts_w[..., 1] + coef[2] + 0.0028

        fg_depth = in_roi & (pts_w[..., 2] > z_thresh) & (pts_w[..., 2] < 0.960)

        # High-saturation chroma check on tabletop catches ultra-thin colored boards (PCB) without catching shadows
        hsv = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
        tbl_hsv = hsv[on_tbl] if int(on_tbl.sum()) > 200 else np.array([[18, 65, 175]])
        tbl_h = float(np.median(tbl_hsv[:, 0]))
        h_diff = np.minimum(np.abs(hsv[..., 0].astype(np.float32) - tbl_h), 180.0 - np.abs(hsv[..., 0].astype(np.float32) - tbl_h))
        fg_chroma = in_roi & (pts_w[..., 2] > 0.790) & (pts_w[..., 2] < 0.960) & (hsv[..., 1] > 75) & (h_diff > 18.0)

        fg_u8 = (fg_depth | fg_chroma).astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return fg_u8 > 0

    def build_initial_semantic_inventory(self, min_rgb_stamp: float = -1.0):
        """
        1. Hybrid Depth+Chroma foreground -> SAM 2.1 produces 8 single-piece, razor-sharp 2D masks
           (catches thin green PCB as 1 solid piece AND monochrome Test 3 objects, ZERO shadows/giant boxes!).
        2. Send zoomed-in 4x2 raw RGB contact sheet to Qwen2.5-VL -> accurate, distinct semantic titles!
        """
        self.app.current_process = "SAM 2.1 -> Zoomed Qwen2.5-VL Inventory"
        self.app.set_phase("Segmenting 8 objects with SAM 2.1 & running zoomed Qwen2.5-VL semantic reasoning...")
        rgb0 = depth0 = K0 = q0 = fg0 = None
        for attempt in range(2):
            cap = self._capture_rgbd(min_rgb_stamp=min_rgb_stamp if attempt == 0 else self._latest_rgb_stamp)
            if cap is None or self.app.should_exit_session():
                return
            rgb0, depth0, K0, q0 = cap
            T_w_c0 = self.kin.fk_cam_opt(q0)
            fg0 = self._tabletop_fg_mask(rgb0, depth0, K0, T_w_c0)
            print(f"[VlmNode] Initial capture attempt {attempt+1}: rgb_stamp={self._latest_rgb_stamp:.2f}, depth_stamp={self._latest_depth_stamp:.2f}, fg_px={int(fg0.sum())}", flush=True)
            if int(fg0.sum()) >= 150:
                break
            t_wait = time.time()
            while not self.app.should_exit_session() and (time.time() - t_wait) < 1.0:
                rclpy.spin_once(self, timeout_sec=0.01)
        init_res = cadless_rpc({"cmd": "stream_init", "rgb": rgb0, "fg_mask0": fg0}, timeout=45.0)["result"]
        cadless_rpc({"cmd": "stream_finish"}, timeout=10.0)
        if not init_res.get("packed_masks") or self.app.should_exit_session():
            return

        H0, W0 = init_res["shape"]
        raw_masks = [np.unpackbits(pm)[:H0 * W0].reshape(H0, W0).astype(bool) for pm in init_res["packed_masks"]]
        u0, v0 = np.meshgrid(np.arange(W0), np.arange(H0))

        # Keep ONLY the largest connected component of each mask so no mask can ever span 2 separate objects!
        bboxes = []
        valid_masks = []
        for m in raw_masks:
            n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            if n_cc <= 1:
                continue
            best_cc = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
            if int(cc_stats[best_cc, cv2.CC_STAT_AREA]) < 80:
                continue
            clean_m = cc_lbl == best_cc
            ys, xs = np.where(clean_m)
            bboxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
            valid_masks.append(clean_m)

        if not valid_masks:
            return

        # Step 2: Zoomed 4x2 raw RGB contact sheet -> Qwen2.5-VL names every single object with 4x clarity!
        desc_res = qwen_rpc({"cmd": "describe_numbered_objects", "rgb": rgb0, "bboxes": bboxes}, timeout=90.0)["result"]
        qwen_rpc({"cmd": "unload"}, timeout=15.0)
        labels_map = desc_res.get("labels", {})

        palette = [
            (16, 185, 129), (56, 189, 248), (249, 115, 22), (168, 85, 247),
            (234, 179, 8), (236, 72, 153), (34, 211, 238), (132, 204, 22),
        ]

        vis = np.ascontiguousarray(rgb0, dtype=np.uint8).copy()
        u0, v0 = np.meshgrid(np.arange(W0), np.arange(H0))
        self._inv_centers = []
        entries = []

        for k, (b, m) in enumerate(zip(bboxes, valid_masks)):
            tag = f"obj_{k + 1}"
            col = palette[k % len(palette)]
            col_hex = f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}"
            qwen_title = labels_map.get(tag, f"object {k + 1}")

            # Overlay SAM 2.1 mask + RED Qwen2.5-VL bbox
            vis[m] = (0.50 * vis[m].astype(np.float32) + 0.50 * np.array(col, dtype=np.float32)).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 2)
            bx0, by0, bx1, by1 = [int(v) for v in b]
            cv2.rectangle(vis, (bx0, by0), (bx1, by1), (239, 68, 68), 2)
            ys, xs = np.where(m)
            cx, cy = int(np.median(xs)), int(np.median(ys))
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tx = max(2, min(W0 - tw - 8, cx - tw // 2))
            ty = max(th + 6, min(H0 - 4, cy + th // 2))
            cv2.rectangle(vis, (tx - 3, ty - th - 4), (tx + tw + 4, ty + 3), (15, 23, 42), -1)
            cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

            x0, y0, x1, y1 = max(0, bx0 - 4), max(0, by0 - 4), min(W0, bx1 + 5), min(H0, by1 + 5)
            crop_rgb = np.full((y1 - y0, x1 - x0, 3), (15, 23, 42), dtype=np.uint8)
            sub_m = m[y0:y1, x0:x1]
            crop_rgb[sub_m] = rgb0[y0:y1, x0:x1][sub_m]
            c_cnts, _ = cv2.findContours(sub_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop_rgb, c_cnts, -1, col, 2)
            ch, cw = crop_rgb.shape[:2]
            side = max(ch, cw, 1)
            sq = np.full((side, side, 3), (15, 23, 42), dtype=np.uint8)
            sq[(side - ch) // 2:(side - ch) // 2 + ch, (side - cw) // 2:(side - cw) // 2 + cw] = crop_rgb
            mask_ppm = rgb_to_ppm(sq, 42, 42)

            val = m & np.isfinite(depth0) & (depth0 > 0.15) & (depth0 < 2.2)
            if int(val.sum()) >= 10:
                zm = depth0[val]
                xm = (u0[val] - K0[0, 2]) * zm / K0[0, 0]
                ym = (v0[val] - K0[1, 2]) * zm / K0[1, 1]
                pc = np.stack([xm, ym, zm], axis=-1)
                pw = (T_w_c0[:3, :3] @ pc.T).T + T_w_c0[:3, 3]
                c_xy = np.median(pw[:, :2], axis=0)
            else:
                c_xy = np.array([99.0, 99.0])

            self._inv_centers.append((tag, c_xy))
            gt_name = "--"
            if self.gt_poses and c_xy[0] < 50.0:
                nearest_pid = min(self.gt_poses.keys(), key=lambda p: math.hypot(float(self.gt_poses[p][0, 3] - c_xy[0]), float(self.gt_poses[p][1, 3] - c_xy[1])))
                if math.hypot(float(self.gt_poses[nearest_pid][0, 3] - c_xy[0]), float(self.gt_poses[nearest_pid][1, 3] - c_xy[1])) < 0.14:
                    gt_name = next((it["display_name"] for it in self.active_items if it["id"] == nearest_pid), nearest_pid)
            entries.append({
                "tag": tag,
                "gt_name": gt_name,
                "mask_ppm": mask_ppm,
                "qwen_title": qwen_title,
                "color_hex": col_hex,
                "bbox_2d": [bx0, by0, bx1, by1],
                "c_xy": c_xy.copy(),
                "metrics_txt": "--",
                "graspable": None,
            })

        self._inv_entries = entries
        self._live_cam_preview = False
        self.app.push_live_image(vis, title=f"Qwen2.5-VL Red BBoxes + SAM 2.1 Masks ({len(entries)} Objects | {desc_res['vlm_ms']:.0f} ms)")
        self.app.populate_semantic_inventory(list(self._inv_entries))
        self.app.current_process = "Idle (Ready for command)"

    @staticmethod
    def _make_mask_cutout_ppm(rgb: np.ndarray, mask: np.ndarray, col: tuple) -> bytes:
        H, W = mask.shape[:2]
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return rgb_to_ppm(np.full((42, 42, 3), (15, 23, 42), dtype=np.uint8), 42, 42)
        x0, y0, x1, y1 = max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4), min(W, int(xs.max()) + 5), min(H, int(ys.max()) + 5)
        crop_rgb = np.full((y1 - y0, x1 - x0, 3), (15, 23, 42), dtype=np.uint8)
        sub_m = mask[y0:y1, x0:x1]
        crop_rgb[sub_m] = rgb[y0:y1, x0:x1][sub_m]
        c_cnts, _ = cv2.findContours(sub_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop_rgb, c_cnts, -1, col, 2)
        ch, cw = crop_rgb.shape[:2]
        side = max(ch, cw, 1)
        sq = np.full((side, side, 3), (15, 23, 42), dtype=np.uint8)
        sq[(side - ch) // 2:(side - ch) // 2 + ch, (side - cw) // 2:(side - cw) // 2 + cw] = crop_rgb
        return rgb_to_ppm(sq, 42, 42)

    def _heal_inventory_with_grounded_target(self, rgb0, m0, vlm_lbl, gt_name, target_xy0, metrics_txt, is_graspable):
        """
        Dynamically heal & update the Semantic Inventory table when a VLM command produces a cleaner,
        unified SAM 2.1 mask (e.g., merging split obj_8 + obj_9 PCB rows into one crisp row!).
        """
        if not hasattr(self, "_inv_entries"):
            self._inv_entries = []
        matching_idxs = [
            i for i, e in enumerate(self._inv_entries)
            if (e.get("gt_name") == gt_name and gt_name != "--")
            or math.hypot(float(e["c_xy"][0] - target_xy0[0]), float(e["c_xy"][1] - target_xy0[1])) < 0.085
        ]
        col = (16, 185, 129)
        col_hex = "#10b981"
        if matching_idxs:
            keep_i = matching_idxs[0]
            col_hex = self._inv_entries[keep_i]["color_hex"]
            col = (int(col_hex[1:3], 16), int(col_hex[3:5], 16), int(col_hex[5:7], 16))
            new_ppm = self._make_mask_cutout_ppm(rgb0, m0, col)
            ent = self._inv_entries[keep_i]
            ent["mask_ppm"] = new_ppm
            ent["qwen_title"] = vlm_lbl
            ent["gt_name"] = gt_name
            ent["c_xy"] = target_xy0.copy()
            ent["metrics_txt"] = metrics_txt
            ent["graspable"] = is_graspable
            # Remove any duplicate split fragments (e.g., obj_9) and re-number cleanly
            for drop_i in reversed(matching_idxs[1:]):
                self._inv_entries.pop(drop_i)
        else:
            new_ppm = self._make_mask_cutout_ppm(rgb0, m0, col)
            self._inv_entries.append({
                "tag": f"obj_{len(self._inv_entries) + 1}",
                "gt_name": gt_name,
                "mask_ppm": new_ppm,
                "qwen_title": vlm_lbl,
                "color_hex": col_hex,
                "c_xy": target_xy0.copy(),
                "metrics_txt": metrics_txt,
                "graspable": is_graspable,
            })
        for idx_e, e in enumerate(self._inv_entries, start=1):
            e["tag"] = f"obj_{idx_e}"
        self.app.populate_semantic_inventory(list(self._inv_entries))

    def _render_vlm_sam_overlay(self, rgb: np.ndarray, bbox: list = None, label: str = "", mask: np.ndarray = None, title: str = ""):
        vis = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
        if mask is not None and int(mask.sum()) >= 20:
            col = (16, 185, 129)
            vis[mask] = (0.48 * vis[mask].astype(np.float32) + 0.52 * np.array(col, dtype=np.float32)).astype(np.uint8)
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 2)
        if bbox is not None:
            x0, y0, x1, y1 = [int(v) for v in bbox]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (239, 68, 68), 2)
            tag = f"Qwen2.5-VL: {label[:32]}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            ty = max(th + 6, y0 - 4)
            cv2.rectangle(vis, (x0, ty - th - 4), (min(vis.shape[1] - 1, x0 + tw + 8), ty + 3), (15, 23, 42), -1)
            cv2.putText(vis, tag, (x0 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (239, 68, 68), 1, cv2.LINE_AA)
        self.app.push_live_image(vis, title=title)
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "wrist_camera_optical_frame"
        msg.height, msg.width = vis.shape[:2]
        msg.encoding = "rgb8"
        msg.step = vis.shape[1] * 3
        msg.data = vis.tobytes()
        self._sam_overlay_pub.publish(msg)

    def _return_to_observe_on_abort(self):
        try:
            cadless_rpc({"cmd": "stream_finish"}, timeout=4.0)
        except Exception:
            pass
        if not self.app.should_exit_session():
            self.app.set_phase("Command stopped — returning robot to observation pose...")
            self._live_cam_preview = True
            self._live_cam_title = "Returning to Observation Pose..."
            self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=2.0, wait=True, allow_cmd_abort=False)
            self._live_cam_title = "Live Wrist Camera Feed — Ready"
            self.app.set_phase(f"{TEST_TITLES[self.test_set]} — Ready for your command!")

    @staticmethod
    def _box_iou(a: list, b: list) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        if inter <= 0:
            return 0.0
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return float(inter) / float(area_a + area_b - inter)

    def _resolve_candidates_with_ambiguity(self, prompt: str, q_res: dict) -> list:
        """
        2-layer ambiguity detector:
          1. Qwen2.5-VL multi-candidate output (deduplicated with IoU < 0.30).
          2. Deterministic Inventory Token-Overlap fallback when prompt lacks spatial/distinguishing cues.
        """
        cands = list(q_res.get("candidates") or [])
        if not cands and q_res.get("bbox_2d") is not None:
            cands = [{"bbox_2d": q_res["bbox_2d"], "label": q_res.get("label", prompt)}]
        if not cands:
            return []

        # Layer 2: Check if 2+ distinct inventory items match the prompt equally well
        p_words = set(w.strip(".,!?;:\"'()") for w in prompt.lower().split())
        disambig_cues = {"left", "right", "top", "bottom", "center", "upper", "lower", "hole", "holes", "smooth", "cover", "front", "back", "near", "far"}
        stop_words = {"pick", "the", "a", "an", "up", "object", "part", "item", "shape", "get", "grab", "find", "please", "with", "on", "in", "of", "to"}
        p_tokens = {w for w in p_words if len(w) >= 3 and w not in stop_words}

        if p_tokens and not (p_words & disambig_cues) and hasattr(self, "_inv_entries"):
            scored = []
            for ent in self._inv_entries:
                b_ent = ent.get("bbox_2d")
                if not b_ent:
                    continue
                t_words = set(w.strip(".,!?;:\"'()") for w in f"{ent.get('qwen_title', '')} {ent.get('gt_name', '')}".lower().split())
                t_tokens = {w for w in t_words if len(w) >= 3 and w not in stop_words}
                if not t_tokens:
                    continue
                score = float(len(p_tokens & t_tokens)) / float(len(p_tokens))
                scored.append((score, ent))
            scored.sort(key=lambda x: x[0], reverse=True)
            if len(scored) >= 2 and scored[0][0] >= 0.50:
                top_sc = scored[0][0]
                for sc, ent in scored:
                    if sc >= max(0.50, top_sc - 0.15):
                        if all(self._box_iou(ent["bbox_2d"], c["bbox_2d"]) < 0.30 for c in cands):
                            cands.append({"bbox_2d": ent["bbox_2d"], "label": f"{ent['qwen_title']} ({ent['tag']})"})
                    if len(cands) >= 6:
                        break
        return cands

    def _render_ambiguity_candidates(self, rgb: np.ndarray, candidates: list, prompt: str):
        vis = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
        colors = [
            (245, 158, 11), (56, 189, 248), (168, 85, 247),
            (16, 185, 129), (236, 72, 153), (234, 179, 8),
        ]
        letters = ["A", "B", "C", "D", "E", "F"]
        for i, c in enumerate(candidates[:6]):
            col = colors[i % len(colors)]
            x0, y0, x1, y1 = [int(v) for v in c["bbox_2d"]]
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 3)
            tag = f"[{letters[i]}] {c.get('label', '')[:22]}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 8, y0 - 5)
            cv2.rectangle(vis, (x0, ty - th - 5), (min(vis.shape[1] - 1, x0 + tw + 10), ty + 4), (15, 23, 42), -1)
            cv2.putText(vis, tag, (x0 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        opts_str = "/".join(letters[:min(len(candidates), 6)])
        self.app.push_live_image(vis, title=f"Ambiguous Request — Choose [{opts_str}] for \"{prompt[:26]}\"")

    def execute_command(self, prompt: str):
        self.app.stop_cmd_ev.clear()
        self.app.set_command_running_ui(True)
        self._live_cam_preview = True
        self.app.set_phase(f"Executing: \"{prompt}\"")
        self.app.set_stage("vlm", "Running Qwen2.5-VL-3B-Instruct...", "#f59e0b")
        self.app.set_stage("sam", "Pending VLM bbox...", "#94a3b8")
        self.app.set_stage("pose", "Pending scan...", "#94a3b8")
        stream_started = False

        try:
            # 1. Ensure robot is at OBSERVE_8
            self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=2.0, wait=True, allow_cmd_abort=True)
            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                self._return_to_observe_on_abort()
                return

            t_s = time.time()
            while not self.app.should_exit_session() and not self.app.stop_cmd_ev.is_set() and (time.time() - t_s) < 0.25:
                rclpy.spin_once(self, timeout_sec=0.01)
            cap0 = self._capture_rgbd()
            if cap0 is None or self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                self._return_to_observe_on_abort()
                return
            rgb0, depth0, K0, q0 = cap0
            T_w_c0 = self.kin.fk_cam_opt(q0)

            # 2. Qwen2.5-VL Visual Grounding (+ immediate VRAM unload for FoundationPose)
            self.app.current_process = "Qwen2.5-VL Grounding"
            q_res = qwen_rpc({"cmd": "ground", "rgb": rgb0, "prompt": prompt}, timeout=90.0)["result"]
            qwen_rpc({"cmd": "unload"}, timeout=15.0)
            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                self._return_to_observe_on_abort()
                return

            vlm_ms = float(q_res.get("vlm_ms", 0.0))
            candidates = self._resolve_candidates_with_ambiguity(prompt, q_res)
            if not candidates:
                self.app.set_stage("vlm", f"Could not ground target ({vlm_ms:.0f} ms)", "#ef4444")
                return

            if len(candidates) >= 2:
                self._live_cam_preview = False
                self._render_ambiguity_candidates(rgb0, candidates, prompt)
                self.app.set_stage("vlm", f"Ambiguous ({len(candidates)} matches) — awaiting user clarification...", "#f59e0b")
                self.app.set_phase("Ambiguous command — please select [A] or [B] above to confirm target!")
                chosen_idx = self.app.request_user_clarification(candidates, prompt)
                if chosen_idx is None or self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                    self._return_to_observe_on_abort()
                    return
                bbox = candidates[chosen_idx]["bbox_2d"]
                vlm_lbl = candidates[chosen_idx].get("label") or prompt
            else:
                bbox = candidates[0]["bbox_2d"]
                vlm_lbl = candidates[0].get("label") or prompt

            self._live_cam_preview = False
            self._render_vlm_sam_overlay(rgb0, bbox=bbox, label=vlm_lbl, title=f"Qwen2.5-VL Grounded ({vlm_ms:.0f} ms)")

            # 3. SAM 2.1 Live Streaming Scan on target
            self.app.current_process = "SAM 2.1 Live Stream (Target)"
            init_res = cadless_rpc({"cmd": "stream_init", "rgb": rgb0, "prompt_boxes": [bbox]}, timeout=30.0)["result"]
            stream_started = True
            H0, W0 = init_res["shape"]
            if not init_res["packed_masks"]:
                self.app.set_stage("sam", "SAM 2 failed to segment bbox", "#ef4444")
                return
            m0 = np.unpackbits(init_res["packed_masks"][0])[:H0 * W0].reshape(H0, W0).astype(bool)
            self._render_vlm_sam_overlay(rgb0, bbox=bbox, label=vlm_lbl, mask=m0, title="Qwen2.5-VL BBox + SAM 2.1 Target Mask")

            u0, v0 = np.meshgrid(np.arange(W0), np.arange(H0))
            val0 = m0 & np.isfinite(depth0) & (depth0 > 0.15) & (depth0 < 2.2)
            if int(val0.sum()) < 15:
                self.app.set_stage("sam", "Empty depth inside target mask", "#ef4444")
                return
            zm = depth0[val0]
            xm = (u0[val0] - K0[0, 2]) * zm / K0[0, 0]
            ym = (v0[val0] - K0[1, 2]) * zm / K0[1, 1]
            pc0 = np.stack([xm, ym, zm], axis=-1)[::max(1, int(val0.sum()) // 150)]
            target_pts_w0 = (T_w_c0[:3, :3] @ pc0.T).T + T_w_c0[:3, 3]
            target_xy0 = np.median(target_pts_w0[:, :2], axis=0)

            best_pid = min(self.gt_poses.keys(), key=lambda p: math.hypot(float(self.gt_poses[p][0, 3] - target_xy0[0]), float(self.gt_poses[p][1, 3] - target_xy0[1])))
            vlm_selected_name = next((it["display_name"] for it in self.active_items if it["id"] == best_pid), best_pid)
            self.app.set_stage("vlm", f"Selected: {vlm_selected_name} | bbox={bbox} ({vlm_ms:.0f} ms)", "#10b981")

            # --- Scene Pose Memory Check: if this object was ALREADY scanned & hasn't moved (<25mm), recall instantly! ---
            mem = self._pose_memory.get(best_pid)
            if mem is not None and math.hypot(float(mem["target_xy0"][0] - target_xy0[0]), float(mem["target_xy0"][1] - target_xy0[1])) < 0.025:
                cadless_rpc({"cmd": "stream_finish"}, timeout=10.0)
                stream_started = False
                self._render_vlm_sam_overlay(rgb0, bbox=bbox, label=f"{vlm_lbl} [MEMORY]", mask=m0, title=f"Scene Memory Hit — {vlm_selected_name} (No Re-Scan Needed!)")
                self.app.set_stage("sam", "Recalled from Scene Memory (skipped 9-view scan!)", "#10b981")
                met = mem["metrics"]
                is_graspable = mem["is_graspable"]
                self.est_boxes = {best_pid: (mem["T_box"], mem["ext"], is_graspable)}
                self.app.set_stage(
                    "pose",
                    f"[MEMORY] Trans: {met['trans_err_mm']:.1f}mm | ADD-S: {met['adds_mm']:.1f}mm | Rot: {met['rot_err_deg']:.1f}°  ->  {'GRASPABLE' if is_graspable else 'NOT GRASPABLE'}",
                    "#10b981" if is_graspable else "#ef4444",
                )
                self.app.set_phase(f"{TEST_TITLES[self.test_set]} — Recalled {vlm_selected_name} from memory! Ready for next command.")
                return

            def _proj_box(T_wc, K_c):
                T_cw = np.linalg.inv(T_wc)
                pts_c = (T_cw[:3, :3] @ target_pts_w0.T).T + T_cw[:3, 3]
                v = pts_c[:, 2] > 0.10
                if int(v.sum()) < 5:
                    return bbox
                pc = pts_c[v]
                us = K_c[0, 0] * (pc[:, 0] / pc[:, 2]) + K_c[0, 2]
                vs = K_c[1, 1] * (pc[:, 1] / pc[:, 2]) + K_c[1, 2]
                return [max(0, int(np.min(us)) - 12), max(0, int(np.min(vs)) - 12), min(W0 - 1, int(np.max(us)) + 12), min(H0 - 1, int(np.max(vs)) + 12)]

            frames = [{"rgb": rgb0, "depth": depth0, "K": K0, "T_world_cam": T_w_c0}]
            target_masks = [m0]
            scan_wps = [SWEEP_ARC[0], SWEEP_ARC[1], SWEEP_ARC[2], SWEEP_ARC[3], SWEEP_ARC[4], SWEEP_ARC[5], SWEEP_ARC[6], POSES["OBSERVE_8"]]

            for idx, wp in enumerate(scan_wps, start=2):
                if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                    self._return_to_observe_on_abort()
                    return
                gh, res_fut = self.send_trajectory([wp], sec_per_wp=1.35, wait=False, allow_cmd_abort=True)
                if res_fut is None:
                    self._return_to_observe_on_abort()
                    return
                last_st = 0.0
                while not self.app.should_exit_session() and not res_fut.done():
                    if self.app.stop_cmd_ev.is_set():
                        try:
                            gh.cancel_goal_async()
                        except Exception:
                            pass
                        self._return_to_observe_on_abort()
                        return
                    rclpy.spin_once(self, timeout_sec=0.005)
                    if self._latest_rgb is not None and self._latest_rgb_stamp > last_st and self._camera_info is not None:
                        last_st = self._latest_rgb_stamp
                        rgb_l = self._latest_rgb.copy()
                        T_l = self.kin.fk_cam_opt(self._lookup_joints(self._latest_rgb_stamp))
                        cur_box = _proj_box(T_l, self._camera_info)
                        t0_s = time.perf_counter()
                        sr = cadless_rpc({"cmd": "stream_step", "rgb": rgb_l, "boxes": [cur_box]}, timeout=10.0)["result"]
                        if sr.get("packed_masks"):
                            ml = np.unpackbits(sr["packed_masks"][0])[:H0 * W0].reshape(H0, W0).astype(bool)
                            fps = 1000.0 / max((time.perf_counter() - t0_s) * 1000.0, 1.0)
                            self._render_vlm_sam_overlay(rgb_l, bbox=cur_box, label=vlm_lbl, mask=ml, title=f"Target Only — Qwen BBox + SAM 2.1 Live ({fps:.1f} FPS | view {idx}/9)")
                            self.app.set_stage("sam", f"Tracking target live @ {fps:.1f} FPS (view {idx}/9)", "#38bdf8")

                t_s = time.time()
                while not self.app.should_exit_session() and not self.app.stop_cmd_ev.is_set() and (time.time() - t_s) < 0.25:
                    rclpy.spin_once(self, timeout_sec=0.01)
                if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                    self._return_to_observe_on_abort()
                    return
                cap = self._capture_rgbd()
                if cap is not None:
                    rgb_s, dep_s, K_s, q_s = cap
                    T_s = self.kin.fk_cam_opt(q_s)
                    st_box = _proj_box(T_s, K_s)
                    sr = cadless_rpc({"cmd": "stream_step", "rgb": rgb_s, "boxes": [st_box]}, timeout=10.0)["result"]
                    if sr.get("packed_masks"):
                        ms = np.unpackbits(sr["packed_masks"][0])[:H0 * W0].reshape(H0, W0).astype(bool)
                        frames.append({"rgb": rgb_s, "depth": dep_s, "K": K_s, "T_world_cam": T_s})
                        target_masks.append(ms)
                        self._render_vlm_sam_overlay(rgb_s, bbox=st_box, label=vlm_lbl, mask=ms, title=f"Target Only — Qwen BBox + SAM 2.1 (view {idx}/9)")

            cadless_rpc({"cmd": "stream_finish"}, timeout=10.0)
            stream_started = False
            self.app.set_stage("sam", f"Tracked target across {len(frames)} viewpoints", "#10b981")

            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                self._return_to_observe_on_abort()
                return

            # 4. CAD-less 3D Reconstruction + FoundationPose Model-Free
            self.app.current_process = "3D Recon + FoundationPose"
            self.app.set_stage("pose", "Reconstructing 3D mesh & running FoundationPose...", "#a855f7")
            pose_resp = cadless_rpc({
                "cmd": "reconstruct_and_estimate",
                "frames": frames,
                "objects": [{"obj_idx": 0, "masks": target_masks}],
                "eval_frame_idx": -1,
                "iteration": 5,
            }, timeout=120.0)["results"]

            if self.app.stop_cmd_ev.is_set() or self.app.should_exit_session():
                self._return_to_observe_on_abort()
                return

            if 0 not in pose_resp:
                self.app.set_stage("pose", "6D Pose estimation failed", "#ef4444")
                return

            r_est = pose_resp[0]
            pose_world = frames[-1]["T_world_cam"] @ np.asarray(r_est["pose_in_cam"], dtype=np.float64)
            verts = np.asarray(r_est["recon_vertices"], dtype=np.float64)
            est_pts = (pose_world[:3, :3] @ verts.T).T + pose_world[:3, 3]
            met = compute_cadless_metrics(est_pts, self.gt_surface_pts[best_pid])
            is_graspable = (met["trans_err_mm"] < 10.0) and (met["adds_mm"] < 6.0)

            # Compute tight Oriented 3D Bounding Box (OBB) aligned with the object's principal XY axes
            xy_c = est_pts[:, :2] - np.mean(est_pts[:, :2], axis=0)
            eigvals, eigvecs = np.linalg.eigh(np.cov(xy_c.T))
            u_maj = eigvecs[:, np.argmax(eigvals)]
            u_min = np.array([-u_maj[1], u_maj[0]])
            R_obb = np.eye(3, dtype=np.float64)
            R_obb[:2, 0] = u_maj
            R_obb[:2, 1] = u_min
            pts_loc = (R_obb.T @ est_pts.T).T
            l_min, l_max = np.percentile(pts_loc, 1, axis=0), np.percentile(pts_loc, 99, axis=0)
            ext = np.maximum(l_max - l_min, 0.008)
            center_w = R_obb @ (0.5 * (l_min + l_max))
            T_box = np.eye(4, dtype=np.float64)
            T_box[:3, :3] = R_obb
            T_box[:3, 3] = center_w
            self.est_boxes = {best_pid: (T_box, ext, is_graspable)}
            self._pose_memory[best_pid] = {
                "T_box": T_box.copy(),
                "ext": ext.copy(),
                "is_graspable": is_graspable,
                "metrics": dict(met),
                "target_xy0": target_xy0.copy(),
            }

            self.app.set_stage(
                "pose",
                f"Trans: {met['trans_err_mm']:.1f}mm | ADD-S: {met['adds_mm']:.1f}mm | Rot: {met['rot_err_deg']:.1f}°  ->  {'GRASPABLE' if is_graspable else 'NOT GRASPABLE'}",
                "#10b981" if is_graspable else "#ef4444",
            )
            # Dynamically heal & update the Semantic Inventory table (merges split rows + updates mask & title!)
            self._heal_inventory_with_grounded_target(
                rgb0, m0, vlm_lbl, vlm_selected_name, target_xy0,
                f"T:{met['trans_err_mm']:.1f}mm A:{met['adds_mm']:.1f}mm",
                is_graspable,
            )
            self.app.set_phase(f"{TEST_TITLES[self.test_set]} — Done! Ready for next command.")
        except Exception as e:
            if not self.app.should_exit_session():
                self.app.set_stage("pose", f"Recovered from error: {e}", "#ef4444")
                self.app.set_phase(f"{TEST_TITLES[self.test_set]} — Recovered cleanly, returning to observation pose...")
                try:
                    self.send_trajectory([POSES["OBSERVE_8"]], sec_per_wp=2.0, wait=True, allow_cmd_abort=False)
                except Exception:
                    pass
        finally:
            if stream_started:
                try:
                    cadless_rpc({"cmd": "stream_finish"}, timeout=4.0)
                except Exception:
                    pass
            self.app.current_process = "Idle"
            self.app.set_command_running_ui(False)


class VlmExperimentApp:
    """Main Tkinter Desktop Application managing Home Screen <-> Active Test Session lifecycle."""

    def __init__(self):
        self.pkg_share = get_package_share_directory("ur10e_perception_workcell")
        with open(os.path.join(self.pkg_share, "models", "cadless_parts_manifest.json"), "r") as f:
            self.manifest = json.load(f)

        self._ui_q = queue.Queue()
        self._cmd_q = queue.Queue()
        self._frame_lock = threading.Lock()
        self._pending_frame = None

        self.stop_cmd_ev = threading.Event()
        self.end_test_ev = threading.Event()
        self.terminate_ev = threading.Event()
        self._clarify_ev = threading.Event()
        self._clarify_choice = None

        self._sim_proc = None
        self._cadless_proc = None
        self._qwen_proc = None
        self._worker_thread = None
        self.current_process = "Home Screen"

        self.root = tk.Tk()
        self.root.title("Qwen2.5-VL + SAM 2.1 + FoundationPose (CAD-less)")
        self.root.configure(bg="#0b1220")
        self._maximize_window()
        self.root.protocol("WM_DELETE_WINDOW", self.on_terminate_program)

        self._home_photos = {}
        self._live_photo = None
        self._container = tk.Frame(self.root, bg="#0b1220")
        self._container.pack(fill="both", expand=True)

        self._gpu_thread = threading.Thread(target=self._gpu_monitor_loop, daemon=True)
        self._gpu_thread.start()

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
                if not enabled and hasattr(self, "prompt_entry") and self.prompt_entry.winfo_exists():
                    self.prompt_entry.focus_set()
            except Exception:
                pass
        self._ui_q.put(_apply)

    def should_exit_session(self) -> bool:
        return self.end_test_ev.is_set() or self.terminate_ev.is_set()

    # ---------------- UI Thread Helpers ----------------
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
        if frame_to_show is not None and hasattr(self, "live_img_lbl") and self.live_img_lbl.winfo_exists():
            ppm_bytes, title = frame_to_show
            if title and hasattr(self, "live_title_lbl") and self.live_title_lbl.winfo_exists():
                self.live_title_lbl.config(text=title)
            photo = tk.PhotoImage(data=ppm_bytes)
            self._live_photo = photo
            self.live_img_lbl.config(image=photo, text="", width=680, height=510, padx=0, pady=0)

        self.root.after(33, self._poll_ui)

    def push_live_image(self, rgb_img: np.ndarray, title: str = None):
        ppm = rgb_to_ppm(rgb_img, 680, 510)
        with self._frame_lock:
            self._pending_frame = (ppm, title)

    def set_phase(self, txt: str):
        self._ui_q.put(lambda: hasattr(self, "phase_lbl") and self.phase_lbl.winfo_exists() and self.phase_lbl.config(text=txt))

    def set_stage(self, key: str, txt: str, color: str = "#e2e8f0"):
        self._ui_q.put(lambda: key in getattr(self, "stage_labels", {}) and self.stage_labels[key].winfo_exists() and self.stage_labels[key].config(text=txt, fg=color))

    def populate_semantic_inventory(self, entries: list):
        """Populate Left Card table with SAM 2.1 mask cutouts + Qwen2.5-VL semantic titles."""
        def _do():
            if not hasattr(self, "inv_tbl") or not self.inv_tbl.winfo_exists():
                return
            for w in self.inv_tbl.grid_slaves():
                if int(w.grid_info()["row"]) > 0:
                    w.destroy()
            self._inv_photos = {}
            self._inv_err_lbls = {}
            self._inv_grasp_lbls = {}
            self._grasp_results = {}
            for r_idx, ent in enumerate(entries, start=1):
                tag = ent["tag"]
                row_bg = "#111c30" if r_idx % 2 == 1 else "#16233b"
                ph = tk.PhotoImage(data=ent["mask_ppm"])
                self._inv_photos[tag] = ph
                tk.Label(self.inv_tbl, image=ph, bg=row_bg).grid(row=r_idx, column=0, padx=4, pady=2, sticky="w")
                tk.Label(
                    self.inv_tbl, text=tag, width=5, font=("DejaVu Sans", 8, "bold"),
                    fg=ent["color_hex"], bg=row_bg, anchor="w",
                ).grid(row=r_idx, column=1, padx=3, pady=2, sticky="w")
                tk.Label(
                    self.inv_tbl, text=ent.get("gt_name", "--"), width=13, font=("DejaVu Sans", 8, "bold"),
                    fg="#38bdf8", bg=row_bg, anchor="w",
                ).grid(row=r_idx, column=2, padx=4, pady=2, sticky="w")
                tk.Label(
                    self.inv_tbl, text=ent["qwen_title"], width=28, font=("DejaVu Sans", 8),
                    fg="#f1f5f9", bg=row_bg, anchor="w", wraplength=210, justify="left",
                ).grid(row=r_idx, column=3, padx=4, pady=2, sticky="w")
                m_txt = ent.get("metrics_txt", "--")
                gr_val = ent.get("graspable", None)
                err_lbl = tk.Label(
                    self.inv_tbl, text=m_txt, width=16, font=("DejaVu Sans", 8),
                    fg="#e2e8f0" if m_txt != "--" else "#94a3b8", bg=row_bg, anchor="w",
                )
                err_lbl.grid(row=r_idx, column=4, padx=4, pady=2, sticky="w")
                if gr_val is None:
                    gr_text, gr_fg, gr_bg = "PENDING", "#94a3b8", "#1e293b"
                elif gr_val:
                    gr_text, gr_fg, gr_bg = "GRASPABLE", "#ffffff", "#059669"
                    self._grasp_results[tag] = True
                else:
                    gr_text, gr_fg, gr_bg = "NO", "#ffffff", "#dc2626"
                    self._grasp_results[tag] = False
                gr_lbl = tk.Label(
                    self.inv_tbl, text=gr_text, width=10, font=("DejaVu Sans", 8, "bold"),
                    fg=gr_fg, bg=gr_bg, padx=4, pady=2,
                )
                gr_lbl.grid(row=r_idx, column=5, padx=4, pady=2, sticky="w")
                self._inv_err_lbls[tag] = err_lbl
                self._inv_grasp_lbls[tag] = gr_lbl
            if hasattr(self, "grasp_pct_lbl") and self.grasp_pct_lbl.winfo_exists():
                n_tot = len(self._grasp_results)
                n_ok = sum(1 for v in self._grasp_results.values() if v)
                if n_tot > 0:
                    self.grasp_pct_lbl.config(text=f"Graspable Rate: {n_ok} / {n_tot} ({100.0 * n_ok / n_tot:.1f}%)")
                else:
                    self.grasp_pct_lbl.config(text="Graspable Rate: 0 / 0 (--)")
        self._ui_q.put(_do)

    def update_inventory_row(self, tag: str, metrics_txt: str, graspable: bool):
        def _do():
            e_lbl = getattr(self, "_inv_err_lbls", {}).get(tag)
            g_lbl = getattr(self, "_inv_grasp_lbls", {}).get(tag)
            if e_lbl is not None and e_lbl.winfo_exists():
                e_lbl.config(text=metrics_txt, fg="#e2e8f0")
            if g_lbl is not None and g_lbl.winfo_exists():
                g_lbl.config(
                    text="GRASPABLE" if graspable else "NO",
                    fg="#ffffff",
                    bg="#059669" if graspable else "#dc2626",
                )
            if not hasattr(self, "_grasp_results"):
                self._grasp_results = {}
            self._grasp_results[tag] = bool(graspable)
            n_tot = len(self._grasp_results)
            n_ok = sum(1 for v in self._grasp_results.values() if v)
            pct = 100.0 * n_ok / max(n_tot, 1)
            if hasattr(self, "grasp_pct_lbl") and self.grasp_pct_lbl.winfo_exists():
                self.grasp_pct_lbl.config(text=f"Graspable Rate: {n_ok} / {n_tot} ({pct:.1f}%)")
        self._ui_q.put(_do)

    def request_user_clarification(self, candidates: list, prompt: str):
        """Show a sleek Disambiguation Banner ([A]..[F] buttons) and block worker safely until user clicks or aborts."""
        self._clarify_choice = None
        self._clarify_ev.clear()
        letters = ["A", "B", "C", "D", "E", "F"]
        btn_colors = ["#f59e0b", "#38bdf8", "#a855f7", "#10b981", "#ec4899", "#eab308"]

        def _pick(idx):
            self._clarify_choice = idx
            self._clarify_ev.set()

        def _show():
            if not hasattr(self, "clarify_bar") or not self.clarify_bar.winfo_exists():
                return
            for w in self.clarify_bar.winfo_children():
                w.destroy()
            tk.Label(
                self.clarify_bar,
                text=f"Ambiguous \"{prompt[:26]}\" ({min(len(candidates), 6)} matches):",
                font=("DejaVu Sans", 9, "bold"), fg="#fbbf24", bg="#1e1b2e",
            ).pack(side="left", padx=(4, 8))
            for i, c in enumerate(candidates[:6]):
                lbl = f"[{letters[i]}] {c.get('label', '')[:18]}"
                tk.Button(
                    self.clarify_bar, text=lbl, font=("DejaVu Sans", 8, "bold"),
                    fg="#0f172a", bg=btn_colors[i % len(btn_colors)], relief="flat",
                    padx=8, pady=3, cursor="hand2",
                    command=lambda idx=i: _pick(idx),
                ).pack(side="left", padx=3)
            tk.Button(
                self.clarify_bar, text="Cancel", font=("DejaVu Sans", 8, "bold"),
                fg="#ffffff", bg="#475569", relief="flat", padx=8, pady=3, cursor="hand2",
                command=lambda: _pick(None),
            ).pack(side="left", padx=5)
            self.clarify_bar.pack(fill="x", padx=22, pady=(6, 0), before=self._body_frame)

        def _hide():
            if hasattr(self, "clarify_bar") and self.clarify_bar.winfo_exists():
                self.clarify_bar.pack_forget()

        self._ui_q.put(_show)
        while not self._clarify_ev.is_set() and not self.stop_cmd_ev.is_set() and not self.should_exit_session():
            time.sleep(0.05)
        self._ui_q.put(_hide)
        return self._clarify_choice

    def set_command_running_ui(self, running: bool):
        def _do():
            if not hasattr(self, "send_btn") or not self.send_btn.winfo_exists():
                return
            if running:
                self._send_enabled = False
                self.send_btn.config(
                    bg="#334155", fg="#94a3b8",
                    activebackground="#334155", activeforeground="#94a3b8",
                    cursor="arrow",
                )
                self.stop_cmd_btn.pack(side="left", padx=(8, 0))
            else:
                self._send_enabled = True
                self.stop_cmd_btn.pack_forget()
                self.send_btn.config(
                    bg="#059669", fg="#ffffff",
                    activebackground="#047857", activeforeground="#ffffff",
                    cursor="hand2",
                )
                if hasattr(self, "prompt_entry") and self.prompt_entry.winfo_exists():
                    self.prompt_entry.focus_set()
                    self.prompt_entry.icursor(tk.END)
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

    # ---------------- Screens ----------------
    def _clear_container(self):
        for w in self._container.winfo_children():
            w.destroy()

    def _build_home_screen(self):
        self._clear_container()
        self.current_process = "Home Screen (Select Test)"

        # Header
        hdr = tk.Frame(self._container, bg="#0f172a", padx=28, pady=16)
        hdr.pack(fill="x", side="top")
        tk.Label(
            hdr,
            text="VLM-Guided CAD-less 6D Pose Estimation  •  Select Experiment",
            font=("DejaVu Sans", 16, "bold"), fg="#f8fafc", bg="#0f172a", anchor="w",
        ).pack(fill="x")
        tk.Label(
            hdr,
            text="Choose a test set below to launch Gazebo, RViz2, Qwen2.5-VL (4-bit), SAM 2.1 Live Stream & FoundationPose Model-Free.",
            font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0f172a", anchor="w",
        ).pack(fill="x", pady=(4, 0))
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="top")

        # Footer with Terminate Program bottom-right
        ftr = tk.Frame(self._container, bg="#0f172a", padx=24, pady=12)
        ftr.pack(fill="x", side="bottom")
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="bottom")
        self.gpu_lbl = tk.Label(ftr, text="GPU: --", font=("DejaVu Sans", 9, "bold"), fg="#facc15", bg="#0f172a", anchor="w")
        self.gpu_lbl.pack(side="left")
        tk.Button(
            ftr, text="Terminate Program", font=("DejaVu Sans", 10, "bold"),
            fg="#ffffff", bg="#dc2626", activebackground="#b91c1c", relief="flat",
            padx=18, pady=7, cursor="hand2",
            command=self.on_terminate_program,
        ).pack(side="right")

        # 3 Test Cards side-by-side
        cards_wrap = tk.Frame(self._container, bg="#0b1220", padx=28, pady=28)
        cards_wrap.pack(fill="both", expand=True)
        for c in range(3):
            cards_wrap.grid_columnconfigure(c, weight=1)
        cards_wrap.grid_rowconfigure(0, weight=1)

        accent = {1: "#38bdf8", 2: "#10b981", 3: "#a855f7"}
        self._home_photos.clear()
        for idx, ts in enumerate((1, 2, 3)):
            card = tk.Frame(
                cards_wrap, bg="#111c30", padx=18, pady=18,
                highlightbackground="#24324a", highlightthickness=1,
            )
            card.grid(row=0, column=idx, sticky="nsew", padx=12)

            tk.Label(
                card, text=f"TEST {ts}", font=("DejaVu Sans", 9, "bold"),
                fg="#0f172a", bg=accent[ts], padx=10, pady=2,
            ).pack(anchor="w")
            tk.Label(
                card, text=TEST_TITLES[ts].split("—", 1)[-1].strip(),
                font=("DejaVu Sans", 12, "bold"), fg="#f8fafc", bg="#111c30", anchor="w", wraplength=420, justify="left",
            ).pack(fill="x", pady=(8, 4))
            tk.Label(
                card, text=TEST_CARD_SUBTITLES[ts],
                font=("DejaVu Sans", 9), fg="#94a3b8", bg="#111c30", anchor="w", justify="left",
            ).pack(fill="x", pady=(0, 12))

            ppm = build_test_layout_preview_ppm(self.manifest, self.pkg_share, ts, w=440, h=250)
            photo = tk.PhotoImage(data=ppm)
            self._home_photos[ts] = photo
            img_lbl = tk.Label(card, image=photo, bg="#0b1220", cursor="hand2", highlightbackground="#334155", highlightthickness=1)
            img_lbl.pack(pady=(4, 16))
            img_lbl.bind("<Button-1>", lambda _e, t=ts: self.start_test_session(t))

            tk.Button(
                card, text=f"Launch Test {ts}", font=("DejaVu Sans", 11, "bold"),
                fg="#0f172a", bg=accent[ts], activebackground="#e2e8f0", relief="flat",
                padx=18, pady=9, cursor="hand2",
                command=lambda t=ts: self.start_test_session(t),
            ).pack(fill="x", side="bottom")

    def _build_experiment_screen(self, test_set: int):
        self._clear_container()

        # Header
        hdr = tk.Frame(self._container, bg="#0f172a", padx=22, pady=10)
        hdr.pack(fill="x", side="top")
        top_row = tk.Frame(hdr, bg="#0f172a")
        top_row.pack(fill="x")
        tk.Label(
            top_row,
            text=f"VLM-Guided CAD-less 6D Pose  •  {TEST_TITLES[test_set]}",
            font=("DejaVu Sans", 14, "bold"), fg="#f8fafc", bg="#0f172a", anchor="w",
        ).pack(side="left")
        tk.Label(
            top_row, text="ZERO-CAD VLM",
            font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg="#a855f7", padx=10, pady=3,
        ).pack(side="right")

        self.phase_lbl = tk.Label(
            hdr, text="Launching Gazebo, RViz2 & Perception Servers...",
            font=("DejaVu Sans", 10, "bold"), fg="#38bdf8", bg="#0f172a", anchor="w",
        )
        self.phase_lbl.pack(fill="x", pady=(4, 0))
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="top")

        # Footer with ALWAYS-ACTIVE End Test + Terminate Program on bottom-right
        ftr = tk.Frame(self._container, bg="#0f172a", padx=22, pady=10)
        ftr.pack(fill="x", side="bottom")
        tk.Frame(self._container, bg="#1e293b", height=2).pack(fill="x", side="bottom")
        self.gpu_lbl = tk.Label(ftr, text="GPU: --", font=("DejaVu Sans", 9, "bold"), fg="#facc15", bg="#0f172a", anchor="w")
        self.gpu_lbl.pack(side="left")

        tk.Button(
            ftr, text="Terminate Program", font=("DejaVu Sans", 9, "bold"),
            fg="#ffffff", bg="#dc2626", activebackground="#b91c1c", relief="flat",
            padx=14, pady=6, cursor="hand2",
            command=self.on_terminate_program,
        ).pack(side="right", padx=(8, 0))
        tk.Button(
            ftr, text="End Test", font=("DejaVu Sans", 9, "bold"),
            fg="#0f172a", bg="#f59e0b", activebackground="#d97706", relief="flat",
            padx=14, pady=6, cursor="hand2",
            command=self.on_end_test,
        ).pack(side="right")

        # Command Bar (NO scene switcher buttons!)
        ctrl = tk.Frame(self._container, bg="#111c30", padx=20, pady=10, highlightbackground="#24324a", highlightthickness=1)
        ctrl.pack(fill="x", padx=22, pady=(12, 0))

        r_cmd = tk.Frame(ctrl, bg="#111c30")
        r_cmd.pack(fill="x")
        tk.Label(r_cmd, text="Command:", font=("DejaVu Sans", 10, "bold"), fg="#e2e8f0", bg="#111c30").pack(side="left", padx=(0, 8))
        default_p = QUICK_PROMPTS[test_set][0][1]
        self.prompt_var = tk.StringVar(value=default_p)
        self.prompt_entry = tk.Entry(
            r_cmd, textvariable=self.prompt_var, font=("DejaVu Sans", 10),
            fg="#f8fafc", bg="#0b1220", insertbackground="#38bdf8",
            relief="flat", highlightthickness=1, highlightbackground="#334155",
        )
        self.prompt_entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 10))
        self.root.bind("<Return>", lambda _e: self._on_send_command())
        self.root.bind("<KP_Enter>", lambda _e: self._on_send_command())

        self._send_enabled = False
        self.send_btn = tk.Button(
            r_cmd, text="Send Command", font=("DejaVu Sans", 10, "bold"),
            fg="#94a3b8", bg="#334155", activebackground="#334155", activeforeground="#94a3b8",
            relief="flat", padx=18, pady=5, cursor="arrow",
            command=self._on_send_command,
        )
        self.send_btn.pack(side="left")

        self.stop_cmd_btn = tk.Button(
            r_cmd, text="Stop Command Execution", font=("DejaVu Sans", 10, "bold"),
            fg="#ffffff", bg="#dc2626", activebackground="#b91c1c", relief="flat",
            padx=14, pady=5, cursor="hand2",
            command=self.on_stop_command,
        )
        # Hidden until a command is actively executing

        q_row = tk.Frame(ctrl, bg="#111c30")
        q_row.pack(fill="x", pady=(8, 0))
        tk.Label(q_row, text="Quick prompts:", font=("DejaVu Sans", 8, "bold"), fg="#64748b", bg="#111c30").pack(side="left", padx=(0, 6))
        for short_name, full_p in QUICK_PROMPTS[test_set]:
            tk.Button(
                q_row, text=short_name, font=("DejaVu Sans", 8),
                fg="#cbd5e1", bg="#1e293b", activebackground="#334155", relief="flat",
                padx=8, pady=2, cursor="hand2",
                command=lambda p=full_p: self._set_quick_prompt(p),
            ).pack(side="left", padx=3)

        # Hidden Disambiguation Banner (packed dynamically only when 2+ candidates match)
        self.clarify_bar = tk.Frame(self._container, bg="#1e1b2e", padx=14, pady=8, highlightbackground="#f59e0b", highlightthickness=1)

        # Two-Card Main Body
        body = tk.Frame(self._container, bg="#0b1220", padx=22, pady=12)
        self._body_frame = body
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=5)
        body.grid_columnconfigure(1, weight=5)
        body.grid_rowconfigure(0, weight=1)

        left_card = tk.Frame(body, bg="#111c30", padx=16, pady=14, highlightbackground="#24324a", highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        tk.Label(left_card, text="Live VLM -> SAM 2.1 -> CAD-less 6D Pose Pipeline", font=("DejaVu Sans", 11, "bold"), fg="#e2e8f0", bg="#111c30", anchor="w").pack(fill="x", pady=(0, 8))
        tk.Frame(left_card, bg="#24324a", height=1).pack(fill="x", pady=(0, 10))

        self.stage_labels = {}
        for key, title in [
            ("vlm", "1. Qwen2.5-VL Grounding"),
            ("sam", "2. SAM 2.1 Live Stream"),
            ("pose", "3. CAD-less 6D Pose (Zero CAD)"),
        ]:
            row = tk.Frame(left_card, bg="#16233b", padx=10, pady=8)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=title, width=28, font=("DejaVu Sans", 9, "bold"), fg="#38bdf8", bg="#16233b", anchor="w").pack(side="left")
            val_lbl = tk.Label(row, text="Waiting...", font=("DejaVu Sans", 9), fg="#cbd5e1", bg="#16233b", anchor="w")
            val_lbl.pack(side="left", fill="x", expand=True)
            self.stage_labels[key] = val_lbl

        tk.Frame(left_card, bg="#24324a", height=1).pack(fill="x", pady=(10, 8))
        tk.Label(
            left_card, text="Detected Objects (SAM 2.1 Masks + Qwen2.5-VL Semantic Reasoning)",
            font=("DejaVu Sans", 10, "bold"), fg="#e2e8f0", bg="#111c30", anchor="w",
        ).pack(fill="x", pady=(0, 6))
        self.inv_tbl = tk.Frame(left_card, bg="#111c30")
        self.inv_tbl.pack(fill="both", expand=True)
        for c_i, (col_t, col_w) in enumerate([
            ("Mask", 5), ("ID", 5), ("GT Name", 13), ("Qwen2.5-VL Title", 28), ("Trans / ADD-S", 16), ("Graspable", 10),
        ]):
            tk.Label(
                self.inv_tbl, text=col_t, width=col_w, font=("DejaVu Sans", 8, "bold"),
                fg="#94a3b8", bg="#111c30", anchor="w",
            ).grid(row=0, column=c_i, padx=4, pady=(0, 4), sticky="w")
        self._inv_photos = {}
        self._inv_err_lbls = {}
        self._inv_grasp_lbls = {}
        self._grasp_results = {}
        self.grasp_pct_lbl = tk.Label(
            left_card, text="Graspable Rate: 0 / 0 (--)",
            font=("DejaVu Sans", 9, "bold"), fg="#10b981", bg="#111c30", anchor="w",
        )
        self.grasp_pct_lbl.pack(fill="x", pady=(6, 0))

        right_card = tk.Frame(body, bg="#111c30", padx=16, pady=14, highlightbackground="#24324a", highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew")
        sam_hdr = tk.Frame(right_card, bg="#111c30")
        sam_hdr.pack(fill="x", pady=(0, 8))
        self.live_title_lbl = tk.Label(sam_hdr, text="Live Wrist Camera (Qwen2.5-VL BBox + SAM 2.1 Mask)", font=("DejaVu Sans", 11, "bold"), fg="#38bdf8", bg="#111c30", anchor="w")
        self.live_title_lbl.pack(side="left")
        tk.Label(sam_hdr, text="LIVE", font=("DejaVu Sans", 8, "bold"), fg="#ffffff", bg="#059669", padx=8, pady=2).pack(side="right")
        tk.Frame(right_card, bg="#24324a", height=1).pack(fill="x", pady=(0, 10))

        img_wrap = tk.Frame(right_card, bg="#0b1220", highlightbackground="#334155", highlightthickness=1)
        img_wrap.pack(expand=True)
        self.live_img_lbl = tk.Label(img_wrap, text="Launching Gazebo & RViz2...", font=("DejaVu Sans", 10), fg="#94a3b8", bg="#0b1220", padx=24, pady=24)
        self.live_img_lbl.pack()

    # ---------------- User Actions ----------------
    def _set_quick_prompt(self, prompt: str):
        self.prompt_var.set(prompt)
        try:
            self.prompt_entry.focus_set()
            self.prompt_entry.icursor(tk.END)
        except Exception:
            pass

    def _on_send_command(self):
        if not getattr(self, "_send_enabled", False):
            return
        if not hasattr(self, "send_btn") or not self.send_btn.winfo_exists():
            return
        p = self.prompt_var.get().strip()
        if p:
            self._cmd_q.put(p)

    def on_stop_command(self):
        self.stop_cmd_ev.set()
        self.set_phase("Stopping command execution & returning robot to observation pose...")

    def on_end_test(self):
        self.stop_cmd_ev.set()
        self.end_test_ev.set()
        self.set_phase("Ending test & shutting down Gazebo / RViz2...")

    def on_terminate_program(self):
        self.stop_cmd_ev.set()
        self.end_test_ev.set()
        self.terminate_ev.set()
        threading.Thread(target=self._shutdown_all_and_exit, daemon=True).start()

    # ---------------- Subprocess Management ----------------
    def _ensure_inference_servers(self):
        # 1. SAM 2.1 + FoundationPose server (port 5556)
        try:
            if cadless_rpc({"cmd": "ping"}, timeout=1.0).get("status") != "ok":
                raise RuntimeError()
        except Exception:
            srv = os.path.join(SCRIPT_DIR, "cadless_sam2_fp_server.py")
            self._cadless_proc = subprocess.Popen([FP_PYTHON, srv], cwd="/home/lms/ur10e_perception_workcell")
            t0 = time.time()
            while not self.should_exit_session() and (time.time() - t0) < 60.0:
                try:
                    if cadless_rpc({"cmd": "ping"}, timeout=1.5).get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.5)

        # 2. Qwen2.5-VL-3B-Instruct 4-bit server (port 5557, offline)
        try:
            if qwen_rpc({"cmd": "ping"}, timeout=1.0).get("status") != "ok":
                raise RuntimeError()
        except Exception:
            qsrv = os.path.join(SCRIPT_DIR, "qwen_vl_server.py")
            self._qwen_proc = subprocess.Popen([QWEN_PYTHON, qsrv], cwd="/home/lms/ur10e_perception_workcell")
            t0 = time.time()
            while not self.should_exit_session() and (time.time() - t0) < 90.0:
                try:
                    if qwen_rpc({"cmd": "ping"}, timeout=1.5).get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.6)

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

    def _stop_inference_servers(self):
        for fn in (lambda: cadless_rpc({"cmd": "shutdown"}, timeout=1.5), lambda: qwen_rpc({"cmd": "shutdown"}, timeout=1.5)):
            try:
                fn()
            except Exception:
                pass
        for p in (self._cadless_proc, self._qwen_proc):
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass
        self._cadless_proc = None
        self._qwen_proc = None

    def _shutdown_all_and_exit(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=6.0)
        self._stop_sim_processes()
        self._stop_inference_servers()
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        os._exit(0)

    # ---------------- Test Session Lifecycle ----------------
    def start_test_session(self, test_set: int):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self.stop_cmd_ev.clear()
        self.end_test_ev.clear()
        while not self._cmd_q.empty():
            try:
                self._cmd_q.get_nowait()
            except queue.Empty:
                break
        self._build_experiment_screen(test_set)
        self._worker_thread = threading.Thread(target=self._session_worker, args=(test_set,), daemon=True)
        self._worker_thread.start()

    def _session_worker(self, test_set: int):
        node = None
        try:
            self.current_process = f"Launching Test {test_set} (Gazebo + RViz2)"
            self.set_phase(f"Launching Gazebo & RViz2 for {TEST_TITLES[test_set]}...")
            self.set_topmost(True)
            self._stop_sim_processes()
            self._sim_proc = subprocess.Popen(
                ["ros2", "launch", "ur10e_perception_workcell", "sim.launch.py", "gazebo_gui:=true", "rviz:=true"],
                preexec_fn=os.setsid,
            )

            self.set_phase("Loading Qwen2.5-VL (4-bit) & SAM 2.1 + FoundationPose servers...")
            self._ensure_inference_servers()
            if self.should_exit_session():
                return

            if not rclpy.ok():
                rclpy.init()
            node = VlmSessionNode(self, test_set)

            self.set_phase("Waiting for UR10e controllers & wrist camera...")
            if not node.wait_for_sim_ready() or self.should_exit_session():
                return
            threading.Timer(2.5, lambda: self.set_topmost(False)).start()

            node.setup_scene()
            self.current_process = "Idle (Ready for command)"
            self.set_command_running_ui(False)

            while not self.should_exit_session():
                rclpy.spin_once(node, timeout_sec=0.05)
                try:
                    prompt = self._cmd_q.get_nowait()
                except queue.Empty:
                    continue
                node.execute_command(prompt)
        except Exception as e:
            print(f"[VlmApp] Session error: {e}", flush=True)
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
    app = VlmExperimentApp()
    app.run()


if __name__ == "__main__":
    main()
