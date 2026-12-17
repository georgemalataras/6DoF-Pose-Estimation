#!/usr/bin/env python3
"""
Build Official-Format Floating-Base URDFs & 512-pt Link Point Clouds for D(R, O) Grasp
======================================================================================
Generates standalone floating-base URDFs + precomputed `links_pc` `.pt` tensors for our
3 articulated open-source end-effectors directly from our live ROS 2 xacros:
  1. `robotiq_2f85` (Official Robotiq 2F-85)
  2. `robotiq_3f`   (Official Robotiq 3-Finger Adaptive)
  3. `leap_5f`      (Official SCHUNK SVH 5-Finger Hand)

Each generated URDF has:
  - 6-DoF virtual floating base (prismatic X,Y,Z + intrinsic XYZ revolute RX,RY,RZ -> `tool0`)
  - Exact `tcp_link` frame matching our UR10e workcell kinematics (`GRIPPER_TCP_Z` & `GRIPPER_TCP_YAW`)
  - All mesh paths resolved to absolute filesystem paths
  - All `continuous` joints converted to bounded `revolute` joints (required by DRO-Grasp's `cvxpylayers` IK)
  - 512 FPS-sampled contact-link points stored in `models/dro_hands/<gripper>.pt`
"""
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh

sys.path.insert(0, "/home/lms/DRO-Grasp")
import pytorch_kinematics as pk
from utils.func_utils import farthest_point_sampling
from utils.mesh_utils import as_mesh, parse_origin, apply_transform, create_primitive_mesh

PKG_DIR = "/home/lms/ur10e_perception_workcell/ur10e_perception_workcell"
INSTALL_SHARE = "/home/lms/ur10e_perception_workcell/install/ur10e_perception_workcell/share/ur10e_perception_workcell"
ROBOTIQ_SHARE = "/opt/ros/lyrical/share/robotiq_description"
OUT_DIR = os.path.join(PKG_DIR, "models", "dro_hands")

FLOATING_BASE_XML = """
  <link name="world_virtual"/>
  <link name="v_x"/>
  <link name="v_y"/>
  <link name="v_z"/>
  <link name="v_rx"/>
  <link name="v_ry"/>
  <link name="tool0"/>

  <joint name="virtual_joint_x" type="prismatic">
    <parent link="world_virtual"/><child link="v_x"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-1.0" upper="1.0" effort="100" velocity="1.0"/>
  </joint>
  <joint name="virtual_joint_y" type="prismatic">
    <parent link="v_x"/><child link="v_y"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="100" velocity="1.0"/>
  </joint>
  <joint name="virtual_joint_z" type="prismatic">
    <parent link="v_y"/><child link="v_z"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="100" velocity="1.0"/>
  </joint>
  <joint name="virtual_joint_rx" type="revolute">
    <parent link="v_z"/><child link="v_rx"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-6.2832" upper="6.2832" effort="100" velocity="1.0"/>
  </joint>
  <joint name="virtual_joint_ry" type="revolute">
    <parent link="v_rx"/><child link="v_ry"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-6.2832" upper="6.2832" effort="100" velocity="1.0"/>
  </joint>
  <joint name="virtual_joint_rz" type="revolute">
    <parent link="v_ry"/><child link="tool0"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-6.2832" upper="6.2832" effort="100" velocity="1.0"/>
  </joint>
"""

XACRO_WRAPPERS = {
    "robotiq_2f85": f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="dro_robotiq_2f85">
  <xacro:include filename="{ROBOTIQ_SHARE}/urdf/ur_to_robotiq_adapter.urdf.xacro"/>
  <xacro:include filename="{ROBOTIQ_SHARE}/urdf/robotiq_2f_85_macro.urdf.xacro"/>
  {FLOATING_BASE_XML}
  <xacro:ur_to_robotiq prefix="" connected_to="tool0" rotation="1.570796"/>
  <xacro:robotiq_gripper name="RobotiqGripper" prefix="" parent="gripper_mount_link" sim_ignition="false" include_ros2_control="false">
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </xacro:robotiq_gripper>
  <link name="tcp_link"/>
  <joint name="tcp_joint" type="fixed">
    <parent link="tool0"/><child link="tcp_link"/>
    <origin xyz="0 0 0.164" rpy="0 0 1.570796"/>
  </joint>
</robot>
""",
    "robotiq_3f": f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="dro_robotiq_3f">
  <xacro:include filename="{PKG_DIR}/urdf/end_effectors.xacro"/>
  {FLOATING_BASE_XML}
  <xacro:ur10e_robotiq_3f prefix="" parent="tool0"/>
</robot>
""",
    "leap_5f": f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="dro_leap_5f">
  <xacro:include filename="{PKG_DIR}/urdf/end_effectors.xacro"/>
  {FLOATING_BASE_XML}
  <xacro:ur10e_leap_5f prefix="" parent="tool0"/>
</robot>
""",
}

# Links excluded from DRO-Grasp hand surface point cloud (non-contact mounting flanges/adapters)
EXCLUDED_LINKS = {
    "robotiq_2f85": {"world_virtual", "v_x", "v_y", "v_z", "v_rx", "v_ry", "tool0", "gripper_mount_link", "ur_to_robotiq_link", "tcp_link"},
    "robotiq_3f": {"world_virtual", "v_x", "v_y", "v_z", "v_rx", "v_ry", "tool0", "tcp_link"},
    "leap_5f": {"world_virtual", "v_x", "v_y", "v_z", "v_rx", "v_ry", "tool0", "svh_wrist_adapter_link", "svh_base_link", "tcp_link"},
}


def _resolve_mesh_uri(uri: str) -> str:
    if uri.startswith("file://"):
        return uri[len("file://"):]
    if uri.startswith("package://ur10e_perception_workcell/"):
        rel = uri[len("package://ur10e_perception_workcell/"):]
        p1 = os.path.join(PKG_DIR, rel)
        return p1 if os.path.exists(p1) else os.path.join(INSTALL_SHARE, rel)
    if uri.startswith("package://robotiq_description/"):
        rel = uri[len("package://robotiq_description/"):]
        return os.path.join(ROBOTIQ_SHARE, rel)
    return uri


def _sanitize_urdf_xml(urdf_str: str) -> str:
    root = ET.fromstring(urdf_str)
    # Remove ros2_control / gazebo tags not needed for kinematics
    for tag in ("ros2_control", "gazebo"):
        for el in list(root.findall(tag)):
            root.remove(el)
    # Resolve mesh URIs to absolute paths
    for mesh_el in root.iter("mesh"):
        fn = mesh_el.attrib.get("filename", "")
        if fn:
            mesh_el.attrib["filename"] = _resolve_mesh_uri(fn)
    # Convert continuous joints -> bounded revolute joints (required by DRO-Grasp cvxpylayers)
    for j in root.findall("joint"):
        jtype = j.attrib.get("type", "")
        if jtype == "continuous":
            j.attrib["type"] = "revolute"
            lim = j.find("limit")
            if lim is None:
                lim = ET.SubElement(j, "limit")
            if "lower" not in lim.attrib:
                lim.attrib["lower"] = "-0.85"
            if "upper" not in lim.attrib:
                lim.attrib["upper"] = "0.85"
            lim.attrib.setdefault("effort", "50.0")
            lim.attrib.setdefault("velocity", "2.0")
        elif jtype == "revolute":
            lim = j.find("limit")
            if lim is None:
                lim = ET.SubElement(j, "limit", {"lower": "-1.57", "upper": "1.57", "effort": "50.0", "velocity": "2.0"})
        # Remove mimic tags so pytorch_kinematics exposes clean independent joint optimization
        for m in list(j.findall("mimic")):
            j.remove(m)
    return ET.tostring(root, encoding="unicode")


def _load_link_meshes(urdf_path: str, link_names: list, excluded: set) -> dict:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    meshes = {}
    for link in root.findall("link"):
        lname = link.attrib["name"]
        if lname not in link_names or lname in excluded:
            continue
        # Prefer visual meshes (richer geometry), fallback to collision primitives
        parts = []
        for vis in link.findall("./visual"):
            geom = vis.find("geometry")
            if geom is None:
                continue
            xyz, rot = parse_origin(vis)
            mesh_el = geom.find("mesh")
            if mesh_el is not None:
                mpath = mesh_el.attrib["filename"]
                if not os.path.exists(mpath):
                    continue
                m = as_mesh(trimesh.load(mpath, force="mesh"))
                if m is None or len(m.faces) == 0:
                    continue
                sc = mesh_el.attrib.get("scale", "1 1 1")
                svec = np.fromstring(sc, sep=" ")
                if len(svec) == 3 and not np.allclose(svec, 1.0):
                    m.apply_scale(svec)
                m = apply_transform(m, xyz, rot)
                parts.append(m)
            else:
                for prim in geom:
                    parts.append(create_primitive_mesh(prim, xyz, rot))
        if parts:
            meshes[lname] = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    return meshes


def build_one(gripper: str, num_points: int = 512):
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".xacro", delete=False) as tf:
        tf.write(XACRO_WRAPPERS[gripper])
        tmp_xacro = tf.name
    try:
        cmd = (
            f"source /opt/ros/lyrical/setup.bash && "
            f"source /home/lms/ur10e_perception_workcell/install/setup.bash && "
            f"xacro {tmp_xacro}"
        )
        raw_urdf = subprocess.check_output(["bash", "-c", cmd], text=True)
    finally:
        os.unlink(tmp_xacro)

    clean_urdf = _sanitize_urdf_xml(raw_urdf)
    urdf_path = os.path.join(OUT_DIR, f"{gripper}.urdf")
    with open(urdf_path, "w") as f:
        f.write(clean_urdf)

    chain = pk.build_chain_from_urdf(clean_urdf).to(dtype=torch.float32, device="cpu")
    link_names = chain.get_link_names()
    jnames = chain.get_joint_parameter_names()
    lo, hi = chain.get_joint_limits()
    print(f"\n=== [{gripper}] DOF={len(jnames)} (6 root + {len(jnames)-6} finger) ===")
    print(f"  Joints: {jnames}")

    # Canonical open hand pose (matching DRO-Grasp HandModel.get_canonical_q)
    q_canon = torch.tensor(lo, dtype=torch.float32) * 0.75 + torch.tensor(hi, dtype=torch.float32) * 0.25
    q_canon[:6] = 0.0
    if gripper == "robotiq_2f85":
        # Open 2F-85 cleanly with 4-bar lock (0.12 rad slightly open)
        q_canon[6:] = 0.0
        for idx_j, jn in enumerate(jnames):
            if "left_knuckle" in jn or "left_inner_knuckle" in jn:
                q_canon[idx_j] = 0.12
            elif "right_knuckle" in jn or "right_inner_knuckle" in jn:
                q_canon[idx_j] = -0.12
            elif "left_finger_tip" in jn:
                q_canon[idx_j] = -0.12
            elif "right_finger_tip" in jn:
                q_canon[idx_j] = 0.12

    meshes = _load_link_meshes(urdf_path, link_names, EXCLUDED_LINKS[gripper])
    print(f"  Contact links ({len(meshes)}): {list(meshes.keys())}")

    np.random.seed(42)
    torch.manual_seed(42)
    status = chain.forward_kinematics(q_canon)
    orig_links_pc = {}
    all_pts_list = []
    link_order = list(meshes.keys())
    for l_idx, lname in enumerate(link_order):
        v_np, _ = trimesh.sample.sample_surface(meshes[lname], num_points)
        v_t = torch.tensor(v_np, dtype=torch.float32)
        orig_links_pc[lname] = v_t
        se3 = status[lname].get_matrix()[0]
        v_h = torch.cat([v_t, torch.ones((num_points, 1), dtype=torch.float32)], dim=1)
        v_w = (v_h @ se3.T)[:, :3]
        idx_col = torch.full((num_points, 1), float(l_idx), dtype=torch.float32)
        all_pts_list.append(torch.cat([v_w, idx_col], dim=1))

    all_pts = torch.cat(all_pts_list, dim=0)
    sampled_pc, sampled_indices = farthest_point_sampling(all_pts, num_points)
    sampled_indices = [int(i) for i in sampled_indices]

    filtered_links_pc = {}
    total_f = 0
    for l_idx, lname in enumerate(link_order):
        mask = [i % num_points for i in sampled_indices if l_idx * num_points <= i < (l_idx + 1) * num_points]
        # Ensure every link present in filtered_links_pc has >= 3 pts for valid Kabsch SVD
        if len(mask) >= 3:
            filtered_links_pc[lname] = orig_links_pc[lname][mask]
            total_f += len(mask)
        else:
            print(f"  [note] skipping tiny link {lname} ({len(mask)} FPS pts)")

    # Top up or trim to EXACT 512 points (required by DRO-Grasp block_computing=4 -> 512 % 4 == 0!)
    if total_f != num_points:
        diff = num_points - total_f
        biggest = max(filtered_links_pc.keys(), key=lambda k: len(filtered_links_pc[k]))
        if diff > 0:
            extra = orig_links_pc[biggest][:diff]
            filtered_links_pc[biggest] = torch.cat([filtered_links_pc[biggest], extra], dim=0)
        else:
            filtered_links_pc[biggest] = filtered_links_pc[biggest][:diff]
    total_check = sum(len(v) for v in filtered_links_pc.values())
    assert total_check == num_points, f"Expected {num_points}, got {total_check}"

    # Verify tcp_link exists in chain
    assert "tcp_link" in status, f"tcp_link missing from {gripper} URDF!"
    T_tool_tcp = status["tcp_link"].get_matrix()[0].numpy()
    print(f"  Verified total filtered pts = {total_check} across {len(filtered_links_pc)} links | tcp_z={T_tool_tcp[2,3]:.3f}m")
    for k, v in filtered_links_pc.items():
        print(f"    - {k:36s}: {v.shape[0]} pts")

    pt_path = os.path.join(OUT_DIR, f"{gripper}.pt")
    torch.save({
        "gripper": gripper,
        "urdf_path": urdf_path,
        "joint_names": jnames,
        "q_canonical": q_canon,
        "original": orig_links_pc,
        "filtered": filtered_links_pc,
    }, pt_path)
    print(f"  Saved: {urdf_path} & {pt_path}")


if __name__ == "__main__":
    for g in ("robotiq_2f85", "robotiq_3f", "leap_5f"):
        build_one(g, num_points=512)
    print("\nALL 3 DRO-GRASP HAND ASSETS BUILT SUCCESSFULLY!")
