#!/usr/bin/env python3
"""
Model 3: Geometric Multi-Embodiment 6-DoF Grasp Synthesizer (CAD-less, Open3D)
==============================================================================
Synthesizes collision-free 6-DoF grasp poses directly from a segmented target
3D point cloud + scene point cloud (for table/obstacle collision rejection),
supporting ALL 5 open-source end-effectors:

  1. `robotiq_2f85`  : Parallel 2-finger gripper (antipodal force-closure pairs, width <= 80 mm)
  2. `robotiq_3f`    : 3-finger gripper (enveloping/tri-contact centroid + principal-axis alignment, width <= 115 mm)
  3. `leap_5f`       : 5-finger anthropomorphic hand (power/enveloping palm-down & angled grasps, width <= 120 mm)
  4. `suction_1cup`  : Single vacuum cup (flattest upward-facing surface patch >= 22 mm diameter)
  5. `suction_2cup`  : Dual vacuum cup bar (two coplanar flat patches separated by 55 mm along bar axis)

Convention for returned grasp pose `T_world_grasp` (4x4):
  - Origin `T[:3, 3]`: TCP grasp contact / pinch center in `world` frame.
  - `+Z` axis `T[:3, 2]`: Approach direction (pointing FROM wrist TOWARD object, i.e., ~[0, 0, -1] for top-down).
  - `+X` axis `T[:3, 0]`: Gripper closing axis (for 2F/3F/5F) or dual-cup bar axis (for `suction_2cup`).
  - `+Y` axis `T[:3, 1]`: `Z x X` (right-handed frame).
"""

import math
import time
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

GRIPPER_SPECS = {
    "robotiq_2f85": {
        "display": "Parallel 2-Finger (Robotiq 2F-85)",
        "type": "parallel",
        "max_width": 0.080,
        "min_width": 0.006,
        "finger_thick": 0.014,
        "finger_len": 0.045,
        "palm_clearance": 0.065,
    },
    "robotiq_3f": {
        "display": "3-Finger Adaptive (Robotiq 3F)",
        "type": "multi_finger",
        "max_width": 0.115,
        "min_width": 0.010,
        "finger_thick": 0.016,
        "finger_len": 0.065,
        "palm_clearance": 0.080,
    },
    "leap_5f": {
        "display": "5-Finger Hand (SCHUNK SVH)",
        "type": "multi_finger",
        "max_width": 0.100,
        "min_width": 0.010,
        "finger_thick": 0.014,
        "finger_len": 0.065,
        "palm_clearance": 0.080,
    },
    "suction_1cup": {
        "display": "1-Suction Cup (Robotiq EPick)",
        "type": "suction_1",
        "cup_radius": 0.012,
        "cup_clearance": 0.030,
    },
    "suction_2cup": {
        "display": "4-Cup Dual-Channel (OnRobot VGC10)",
        "type": "suction_2",
        "cup_radius": 0.008,
        "cup_spacing": 0.0356,
        "cup_clearance": 0.030,
    },
}


def _estimate_normals_pca(pts: np.ndarray, k: int = 16) -> np.ndarray:
    """Fast pure-NumPy/SciPy outward-oriented (upward-biased) normal estimation."""
    n = len(pts)
    if n < 5:
        out = np.zeros_like(pts)
        out[:, 2] = 1.0
        return out
    tree = cKDTree(pts)
    k_eff = min(k, n)
    _, idxs = tree.query(pts, k=k_eff)
    centroid = pts.mean(axis=0)
    normals = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        nbrs = pts[idxs[i]]
        cov = np.cov((nbrs - nbrs.mean(axis=0)).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        nv = eigvecs[:, 0]
        # Orient outward from object centroid (and upward if ambiguous)
        if np.dot(nv, pts[i] - centroid) < 0:
            nv = -nv
        if nv[2] < -0.2:
            nv = -nv
        normals[i] = nv / (np.linalg.norm(nv) + 1e-9)
    return normals


def _make_grasp_frame(center: np.ndarray, approach: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    """Build orthonormal right-handed 4x4 grasp pose with +Z = approach, +X ≈ x_hint."""
    z = approach / (np.linalg.norm(approach) + 1e-9)
    x = x_hint - np.dot(x_hint, z) * z
    if np.linalg.norm(x) < 1e-5:
        alt = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = alt - np.dot(alt, z) * z
    x = x / (np.linalg.norm(x) + 1e-9)
    y = np.cross(z, x)
    y = y / (np.linalg.norm(y) + 1e-9)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    T[:3, 3] = center
    return T


def _camera_bracket_clearance(
    T: np.ndarray,
    scene_tree: Optional[cKDTree],
    gripper: str = "robotiq_2f85",
    table_z: float = 0.800,
) -> float:
    """
    Compute minimum clearance (m) of the UR10e eye-in-hand camera housing & gkouvas flange bracket
    (mounted flush at tool0 x=+0.092, y in [-0.045, +0.045], z in [0.015, 0.048]) against both
    the tabletop plane and all scene obstacles (e.g., occluder_box, neighboring parts).
    Returns negative/small value if colliding.
    """
    tcp_z_map = {
        "robotiq_2f85": 0.164,
        "robotiq_3f": 0.210,
        "leap_5f": 0.194,
        "suction_1cup": 0.166,
        "suction_2cup": 0.118,
    }
    tz = tcp_z_map.get(gripper, 0.164)
    c = T[:3, 3]
    x_tcp, y_tcp, z_tcp = T[:3, 0], T[:3, 1], T[:3, 2]

    # Map tool0 axes into world frame:
    # Fingered grippers (2F-85, 3F, SCHUNK SVH) mount at yaw=+pi/2 -> x_tool0 = -y_tcp, y_tool0 = +x_tcp
    if gripper in ("robotiq_2f85", "robotiq_3f", "leap_5f"):
        x_tool, y_tool = -y_tcp, x_tcp
    else:
        x_tool, y_tool = x_tcp, y_tcp
    z_tool = z_tcp
    p_tool0 = c - z_tool * tz

    # Sample the extended flange-mounted camera housing + riser volume (x=0.135, z in [0.050, 0.082])
    cam_pts = []
    for yt in (-0.045, 0.0, 0.045):
        for zt in (0.052, 0.068, 0.082):
            cam_pts.append(p_tool0 + x_tool * 0.135 + y_tool * yt + z_tool * zt)
    cam_pts.append(p_tool0 + x_tool * 0.148 + z_tool * 0.074)
    cam_pts = np.asarray(cam_pts, dtype=np.float64)

    min_tbl = float(np.min(cam_pts[:, 2]) - (table_z + 0.012))
    if min_tbl < 0.0:
        return min_tbl

    min_obs = 1.0
    if scene_tree is not None:
        dists, _ = scene_tree.query(cam_pts, k=1)
        # Camera box half-thickness ~15mm + 12mm safety margin = 27mm
        min_obs = float(np.min(dists) - 0.027)
    return min(min_tbl, min_obs)


def _check_finger_collision(
    T: np.ndarray,
    width: float,
    scene_tree: Optional[cKDTree],
    finger_thick: float = 0.014,
    table_z: float = 0.800,
    gripper: str = "robotiq_2f85",
) -> bool:
    """Return True if pre-opened finger tips, pad corners, palm, OR camera bracket collide with table or obstacles."""
    c = T[:3, 3]
    x_ax = T[:3, 0]
    y_ax = T[:3, 1]
    z_ax = T[:3, 2]
    # Use actual pre-opened jaw half-width + pad thickness & tip extension so tilted grasps NEVER slam one jaw into the table!
    if gripper == "robotiq_2f85":
        half_w = max(min(0.043, width * 0.5 + 0.010) + finger_thick * 0.5, 0.028)
        half_y = 0.012
        tip_ext = 0.008
    elif gripper in ("robotiq_3f", "leap_5f"):
        half_w = max(min(0.068, width * 0.5 + 0.014) + finger_thick * 0.5, 0.036)
        half_y = 0.026
        tip_ext = 0.010
    else:
        half_w = max(width * 0.5 + finger_thick * 0.6, 0.024)
        half_y = 0.012
        tip_ext = 0.005

    # Check ALL 8 lower corners of BOTH pre-opened fingertip pads against tabletop plane at execution Z!
    p_exec = c.copy()
    p_exec[2] = max(p_exec[2], table_z + (0.011 if gripper == "robotiq_2f85" else 0.014))
    p_left = p_exec + x_ax * half_w
    p_right = p_exec - x_ax * half_w
    jaw_zs = [float(p_exec[2])]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (0.0, tip_ext):
                corner = p_exec + sx * half_w * x_ax + sy * half_y * y_ax + sz * z_ax
                jaw_zs.append(float(corner[2]))
    if min(jaw_zs) < table_z - 0.006:
        return True

    # Check eye-in-hand camera housing & standoff bracket against table & scene obstacles!
    if _camera_bracket_clearance(T, scene_tree, gripper=gripper, table_z=table_z) < 0.0:
        return True

    if scene_tree is not None:
        # Sample finger exterior clearance points & pre-grasp palm point
        probes = [
            p_left + x_ax * 0.008,
            p_right - x_ax * 0.008,
            p_left + x_ax * 0.016 - z_ax * 0.015,
            p_right - x_ax * 0.016 - z_ax * 0.015,
            c - z_ax * 0.055,
            c - z_ax * 0.085,
        ]
        for pr in probes:
            d, _ = scene_tree.query(pr, k=1)
            if d < 0.012:
                return True
    return False


def validate_suction_patch(
    p_query: np.ndarray,
    pts_64: np.ndarray,
    r_cup: float = 0.012,
    table_z: float = 0.800,
):
    """
    Physically verify that a circular vacuum cup of radius `r_cup` can form an AIRTIGHT seal at `p_query`:
      1. Enough 3D surface points inside the cup footprint (`r_xy <= r_cup + 2mm`, `|dz| <= 9mm`).
      2. Flat local plane (RMS residual <= 2.8 mm, 95th pct <= 4.5 mm) facing upward (`n_z >= 0.86`).
      3. Full-rim 4-quadrant airtight coverage: all 4 quadrants occupied AND surface reaches >= 0.62*r_cup
         along +u, -u, +v, -v (rejects half-hanging over thin 12mm edges!).
      4. Self-object stem clearance: no tall walls/overhangs intrude into the vertical plunger cylinder above.
    Returns `(p_snap, n_surf, flat_score)` or `None` if no airtight seal is physically possible.
    """
    rel = pts_64 - p_query[None, :]
    r_xy = np.hypot(rel[:, 0], rel[:, 1])
    in_cyl = (r_xy <= (r_cup + 0.0025)) & (np.abs(rel[:, 2]) <= 0.010)
    if int(in_cyl.sum()) < 8:
        return None
    patch = pts_64[in_cyl]
    p_mean = patch.mean(axis=0)
    cov = np.cov((patch - p_mean).T)
    evals, evecs = np.linalg.eigh(cov)
    n_surf = evecs[:, 0]
    if n_surf[2] < 0.0:
        n_surf = -n_surf
    n_surf = n_surf / (np.linalg.norm(n_surf) + 1e-9)
    if n_surf[2] < 0.88:
        return None

    # Local flatness check; snap genuinely horizontal tabletop faces to exact vertical [0, 0, 1]
    if n_surf[2] >= 0.90 and float(np.std(patch[:, 2])) <= 0.0045:
        n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d_n = (patch - p_mean) @ n_surf
    rms_n = float(np.sqrt(np.mean(d_n ** 2)))
    p95_n = float(np.percentile(np.abs(d_n), 95))
    if rms_n > 0.0028 or p95_n > 0.0048:
        return None

    # Snap contact center orthogonally onto the flat surface plane (allow ultra-thin 2-3.5mm PCBs!)
    p_snap = p_query - float(np.dot(p_query - p_mean, n_surf)) * n_surf
    if p_snap[2] < table_z + 0.0018:
        return None

    # Build tangent frame (u_ax, v_ax) and check full-rim 4-quadrant airtight coverage!
    ref = np.array([1.0, 0.0, 0.0]) if abs(n_surf[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_ax = ref - np.dot(ref, n_surf) * n_surf
    u_ax /= (np.linalg.norm(u_ax) + 1e-9)
    v_ax = np.cross(n_surf, u_ax)

    # Re-gather exact in-plane patch points around p_snap
    rel_s = pts_64 - p_snap[None, :]
    h_s = rel_s @ n_surf
    u_s = rel_s @ u_ax
    v_s = rel_s @ v_ax
    rad_s = np.hypot(u_s, v_s)

    on_plane = (np.abs(h_s) <= 0.0030) & (rad_s <= (r_cup + 0.002))
    if int(on_plane.sum()) < 10:
        return None
    up, vp = u_s[on_plane], v_s[on_plane]
    rp = rad_s[on_plane]

    # 1. Continuous 360-deg annular rim seal check (8 angular sectors of 45 deg each):
    #    Rejects edge-perching, notches, and stepped slots where vacuum air leaks under the lip!
    rim_mask = (rp >= 0.55 * r_cup) & (rp <= 1.15 * r_cup)
    if int(rim_mask.sum()) < 8:
        return None
    ang_rim = np.arctan2(vp[rim_mask], up[rim_mask])  # [-pi, pi]
    sec_idx = np.floor((ang_rim + math.pi) / (2.0 * math.pi / 8.0)).astype(int) % 8
    if len(np.unique(sec_idx)) < 8:
        return None

    # 2. Hole-free interior disk check: verify NO open screw hole / slot >= 6mm sits inside the cup!
    uv_plane = np.column_stack([up, vp])
    uv_tree = cKDTree(uv_plane)
    probes_uv = [[0.0, 0.0]]
    for r_f, n_a in ((0.38 * r_cup, 8), (0.72 * r_cup, 8)):
        for k_a in range(n_a):
            th = 2.0 * math.pi * k_a / n_a
            probes_uv.append([r_f * math.cos(th), r_f * math.sin(th)])
    d_holes, _ = uv_tree.query(np.asarray(probes_uv, dtype=np.float64), k=1)
    if float(np.max(d_holes)) > 0.0038:
        return None

    # Self-object plunger/stem clearance above the suction patch (matches real 9mm plunger + 12mm bellows cup)
    stem_hit = (h_s > 0.008) & (h_s < 0.115) & (rad_s < (r_cup + 0.0015))
    if int(stem_hit.sum()) > 3:
        return None

    flat_score = float(np.clip(1.0 - rms_n / 0.0028, 0.0, 1.0))
    return p_snap, n_surf, flat_score


def choose_camera_safe_grasp(
    T: np.ndarray,
    width: float,
    scene_tree: Optional[cKDTree],
    gripper: str = "robotiq_2f85",
    finger_thick: float = 0.014,
    table_z: float = 0.800,
    is_suction: bool = False,
):
    """
    For symmetric grippers (2F, 1-cup, 2-cup), evaluate BOTH 0 deg and 180 deg rotation
    around +Z (identical finger pinch, opposite camera bracket side!) and return
    `(T_best, collides)` with maximum camera & finger clearance from obstacles like occluder_box.
    """
    cands = [T]
    if gripper in ("robotiq_2f85", "suction_1cup", "suction_2cup"):
        T_flip = T.copy()
        T_flip[:3, 0] *= -1.0
        T_flip[:3, 1] *= -1.0
        cands.append(T_flip)

    best_T = T
    best_col = True
    best_clr = -1e9
    for Tc in cands:
        clr = _camera_bracket_clearance(Tc, scene_tree, gripper=gripper, table_z=table_z)
        if is_suction:
            col = (clr < 0.0)
            if not col and scene_tree is not None:
                for h_off in (0.025, 0.055):
                    d_obs, _ = scene_tree.query(Tc[:3, 3] - Tc[:3, 2] * h_off, k=1)
                    if d_obs < 0.018:
                        col = True
                        break
        else:
            col = _check_finger_collision(Tc, width, scene_tree, finger_thick, table_z, gripper=gripper)
        if (not col and best_col) or (col == best_col and clr > best_clr):
            best_T, best_col, best_clr = Tc, col, clr
    return best_T, best_col


def synthesize_geometric_grasps(
    obj_pts_world: np.ndarray,
    scene_pts_world: Optional[np.ndarray] = None,
    gripper: str = "robotiq_2f85",
    top_k: int = 12,
    table_z: float = 0.800,
) -> Dict:
    """
    Synthesize ranked 6-DoF grasp poses for any of the 5 open-source end-effectors.
    Returns:
      {
        "model": "geometric_multi",
        "gripper": gripper,
        "grasps": [ {"pose": 4x4, "score": float, "width": float, "collision_free": bool}, ... ],
        "inference_ms": float,
      }
    """
    t0 = time.perf_counter()
    if gripper not in GRIPPER_SPECS:
        raise ValueError(f"Unknown gripper '{gripper}'. Expected one of {list(GRIPPER_SPECS)}")
    spec = GRIPPER_SPECS[gripper]

    pts = np.asarray(obj_pts_world, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 12:
        return {"model": "geometric_multi", "gripper": gripper, "grasps": [], "inference_ms": 0.0}

    # Canonical ordering before subsampling guarantees 100% deterministic top grasp pose!
    pts = pts[np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))]
    pts_dense = pts if len(pts) <= 3500 else pts[np.linspace(0, len(pts) - 1, 3500, dtype=int)]
    if len(pts) > 800:
        idx = np.linspace(0, len(pts) - 1, 800, dtype=int)
        pts = pts[idx]

    # Build dense tabletop scene obstacle KDTree (filter above-table ROI BEFORE subsampling!)
    scene_tree = None
    if scene_pts_world is not None and len(scene_pts_world) > 20:
        s_pts = np.asarray(scene_pts_world, dtype=np.float64)
        obj_c = pts.mean(axis=0)
        near_roi = (s_pts[:, 2] > table_z + 0.008) & (np.linalg.norm(s_pts[:, :2] - obj_c[:2], axis=1) < 0.45)
        s_roi = s_pts[near_roi]
        if len(s_roi) > 4000:
            s_roi = s_roi[np.linspace(0, len(s_roi) - 1, 4000, dtype=int)]
        if len(s_roi) > 10:
            obj_tree = cKDTree(pts)
            d_to_obj, _ = obj_tree.query(s_roi, k=1)
            obs_pts = s_roi[d_to_obj > 0.016]
            if len(obs_pts) > 10:
                scene_tree = cKDTree(obs_pts)

    centroid = pts.mean(axis=0)
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
    obj_h = max(z_max - z_min, 0.004)
    xy = pts[:, :2] - centroid[:2]
    cov_xy = np.cov(xy.T)
    evals, evecs = np.linalg.eigh(cov_xy)
    minor_xy = np.array([evecs[0, 0], evecs[1, 0], 0.0])  # narrowest horizontal axis
    major_xy = np.array([evecs[0, 1], evecs[1, 1], 0.0])  # longest horizontal axis

    candidates = []

    if spec["type"] in ("parallel", "multi_finger"):
        max_w = spec["max_width"]
        min_w = spec["min_width"]
        # Sample centroid + 4 local limb/rim centers (for hollow rings, Y-manifolds, starfish!)
        probe_centers = [centroid]
        for ang_d in (0, 90, 180, 270):
            ang = math.radians(ang_d) if "math" in globals() else np.deg2rad(ang_d)
            d_vec = np.array([np.cos(ang), np.sin(ang)])
            proj_r = (pts[:, :2] - centroid[:2]) @ d_vec
            far_mask = proj_r > np.percentile(proj_r, 72)
            if int(far_mask.sum()) >= 12:
                probe_centers.append(pts[far_mask].mean(axis=0))

        # Sample yaw angles around Z + top-down approach (vertical preferred for tabletop clearance!)
        base_yaw = float(np.arctan2(minor_xy[1], minor_xy[0]))
        yaws = [base_yaw + np.deg2rad(d) for d in (0, 20, -20, 40, -40, 60, -60, 90)]
        tilts = [np.array([0.0, 0.0, -1.0])]
        band = 0.014 if spec["type"] == "parallel" else 0.036

        for pc_ref in probe_centers:
            for yaw in yaws:
                x_dir = np.array([np.cos(yaw), np.sin(yaw), 0.0])
                y_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
                proj_x = (pts - pc_ref) @ x_dir
                proj_y = (pts - pc_ref) @ y_dir

                # Slice points inside the real finger pad corridor
                in_band = (np.abs(proj_y) < band) & (np.abs(proj_x) < max_w * 0.60)
                if int(in_band.sum()) < 10:
                    continue
                bx = proj_x[in_band]
                bz = pts[in_band, 2]
                px_lo, px_hi = float(np.percentile(bx, 3)), float(np.percentile(bx, 97))
                width = px_hi - px_lo
                if width < min_w or width > (max_w - 0.004):
                    continue
                # Ensure fingers don't collide with other parts of the same object just outside [px_lo, px_hi]
                finger_clear = (np.abs(proj_y) < band + 0.006) & (
                    ((proj_x > px_hi + 0.004) & (proj_x < px_hi + 0.022)) |
                    ((proj_x < px_lo - 0.004) & (proj_x > px_lo - 0.022))
                )
                if int(finger_clear.sum()) > 5:
                    continue

                cx_off = 0.5 * (px_lo + px_hi)
                z_top_b = float(np.percentile(bz, 90))
                z_base_b = table_z if float(np.percentile(pts[:, 2], 5)) < table_z + 0.028 else float(np.percentile(pts[:, 2], 5))
                gz = max(table_z + 0.010, min(0.5 * (z_base_b + z_top_b), table_z + 0.045))
                g_center = np.array([pc_ref[0] + cx_off * x_dir[0], pc_ref[1] + cx_off * x_dir[1], gz])

                for app in tilts:
                    T = _make_grasp_frame(g_center, app, x_dir)
                    T, collides = choose_camera_safe_grasp(
                        T, width, scene_tree, gripper=gripper, finger_thick=spec["finger_thick"], table_z=table_z
                    )

                    # Score: prefer solid narrow grip, close to centroid, vertical approach, enough object height
                    width_score = 1.0 - abs(width / max_w - 0.42)
                    center_pen = float(np.linalg.norm(g_center[:2] - centroid[:2])) * 3.0
                    vert_score = float(-app[2])
                    height_bonus = min(1.0, obj_h / 0.022)
                    if spec["type"] == "parallel" and obj_h < 0.014:
                        height_bonus *= 0.72
                    score = float(np.clip(0.45 * width_score + 0.30 * vert_score + 0.25 * height_bonus - center_pen, 0.05, 0.99))
                    if collides:
                        score *= 0.15
                    candidates.append({
                        "pose": T,
                        "score": score,
                        "width": float(width),
                        "collision_free": not collides,
                    })

    elif spec["type"] == "suction_1":
        normals = _estimate_normals_pca(pts, k=16)
        r_cup = spec["cup_radius"]
        # Evaluate ALL upward-facing surface candidates (including recessed flat floors like t2_u_clamp!)
        up_mask = normals[:, 2] > 0.85
        idxs = np.where(up_mask)[0]
        if len(idxs) > 120:
            idxs = idxs[np.linspace(0, len(idxs) - 1, 120, dtype=int)]
        for i in idxs:
            p = pts[i]
            seal = validate_suction_patch(p, pts, r_cup=r_cup, table_z=table_z)
            if seal is None:
                continue
            p_snap, n_surf, flat_score = seal
            T = _make_grasp_frame(p_snap, -n_surf, major_xy)
            T, collides = choose_camera_safe_grasp(
                T, r_cup * 2.0, scene_tree, gripper=gripper, table_z=table_z, is_suction=True
            )
            center_score = float(np.clip(1.0 - np.linalg.norm(p_snap[:2] - centroid[:2]) / 0.075, 0.0, 1.0))
            vert_score = float(n_surf[2])
            score = float(np.clip(0.50 * flat_score + 0.35 * center_score + 0.15 * vert_score, 0.05, 0.99))
            if collides:
                score *= 0.15
            candidates.append({
                "pose": T,
                "score": score,
                "width": float(r_cup * 2.0),
                "collision_free": not collides,
                "seal_ok": True,
            })

    elif spec["type"] == "suction_2":
        # Authentic OnRobot VGC10 4-Cup Dual-Channel Array (2x2 cups @ +/-17.8 mm, 16 mm diameter):
        #   - Prefers all 4 cups sealed on coplanar flat patches (4/4)
        #   - Also supports real VGC10 Dual-Channel mode (Channel A = 2 cups at x=-17.8mm, y=+/-17.8mm)
        #     ONLY when the 2 inactive Channel B cups have strictly zero collision above the object/table!
        tree = cKDTree(pts_dense)
        r_cup = spec["cup_radius"]
        hs = 0.5 * spec["cup_spacing"]  # 0.0178 m
        base_yaw = float(np.arctan2(major_xy[1], major_xy[0]))
        top_pts = pts_dense[pts_dense[:, 2] >= (z_max - 0.012)]
        cx_t = float(np.median(top_pts[:, 0])) if len(top_pts) > 20 else float(centroid[0])
        cy_t = float(np.median(top_pts[:, 1])) if len(top_pts) > 20 else float(centroid[1])
        cup_offs = [(-hs, -hs), (-hs, +hs), (+hs, -hs), (+hs, +hs)]

        for d_deg in (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90):
            yaw = base_yaw + np.deg2rad(d_deg)
            ax_x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            ax_y = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            for sx in (-0.032, -0.016, 0.0, 0.016, 0.032):
                for sy in (-0.018, 0.0, 0.018):
                    center_q = np.array([cx_t, cy_t, z_max]) + sx * ax_x + sy * ax_y
                    seals = []
                    cup_q_pos = []
                    for ox, oy in cup_offs:
                        pq = center_q + ox * ax_x + oy * ax_y
                        cup_q_pos.append(pq)
                        d_q, i_q = tree.query(pq, k=1)
                        if d_q <= 0.018:
                            seals.append(validate_suction_patch(pts_dense[i_q], pts_dense, r_cup=r_cup, table_z=table_z))
                        else:
                            seals.append(None)

                    # Evaluate 4-cup full seal first, else Channel A (0,1) or Channel B (2,3) 2-cup seal
                    active_idxs = None
                    if all(s is not None for s in seals):
                        zs_4 = [s[0][2] for s in seals]
                        ns_4 = [s[1] for s in seals]
                        if (max(zs_4) - min(zs_4)) <= 0.0045 and min(float(np.dot(ns_4[0], n)) for n in ns_4[1:]) >= 0.94:
                            active_idxs = (0, 1, 2, 3)
                    if active_idxs is None:
                        for pair_idx, idle_idx in (((0, 1), (2, 3)), ((2, 3), (0, 1))):
                            s_a, s_b = seals[pair_idx[0]], seals[pair_idx[1]]
                            if s_a is None or s_b is None:
                                continue
                            if abs(s_a[0][2] - s_b[0][2]) > 0.0045 or float(np.dot(s_a[1], s_b[1])) < 0.94:
                                continue
                            z_seal = 0.5 * (s_a[0][2] + s_b[0][2])
                            # Inactive cups must NOT crash into higher part geometry or below tabletop
                            if z_seal < table_z + 0.005:
                                continue
                            idle_hit = False
                            for ii in idle_idx:
                                c_idle = cup_q_pos[ii]
                                xy_d = np.linalg.norm(pts[:, :2] - c_idle[:2][None, :], axis=1)
                                if int(((xy_d <= r_cup + 0.004) & (pts[:, 2] > z_seal + 0.002)).sum()) > 3:
                                    idle_hit = True
                                    break
                            if not idle_hit:
                                active_idxs = pair_idx
                                break
                    if active_idxs is None:
                        continue

                    act_seals = [seals[i] for i in active_idxs]
                    avg_n = np.mean([s[1] for s in act_seals], axis=0)
                    avg_n /= max(1e-9, float(np.linalg.norm(avg_n)))
                    z_plane = float(np.mean([s[0][2] for s in act_seals]))
                    # Exact TCP center = square center at z_plane so every active cup lands dead-on its patch!
                    center = np.array([center_q[0], center_q[1], z_plane], dtype=np.float64)
                    T = _make_grasp_frame(center, -avg_n, ax_x)
                    T, collides = choose_camera_safe_grasp(
                        T, spec["cup_spacing"], scene_tree, gripper=gripper, table_z=table_z, is_suction=True
                    )
                    flat_score = float(np.mean([s[2] for s in act_seals]))
                    ch_bonus = 0.25 if len(active_idxs) == 4 else 0.0
                    center_bonus = float(np.clip(1.0 - np.linalg.norm(center[:2] - centroid[:2]) / 0.075, 0.0, 1.0))
                    score = float(np.clip(0.45 * flat_score + 0.30 * center_bonus + ch_bonus, 0.05, 0.99))
                    if collides:
                        score *= 0.15
                    candidates.append({
                        "pose": T,
                        "score": score,
                        "width": float(spec["cup_spacing"]),
                        "collision_free": not collides,
                        "seal_ok": True,
                    })

    # Sort collision-free first, then by descending score
    candidates.sort(key=lambda c: (c["collision_free"], c["score"]), reverse=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model": "geometric_multi",
        "gripper": gripper,
        "grasps": candidates[:top_k],
        "inference_ms": round(dt_ms, 2),
    }


if __name__ == "__main__":
    # Quick synthetic smoke test on a flat PCB-like slab (120x100x12 mm)
    rng = np.random.default_rng(42)
    xs = rng.uniform(-0.06, 0.06, 600)
    ys = rng.uniform(-0.05, 0.05, 600)
    zs = np.full(600, 0.812) + rng.normal(0, 0.0005, 600)
    slab = np.column_stack([xs + 0.75, ys, zs])
    for g in GRIPPER_SPECS:
        res = synthesize_geometric_grasps(slab, gripper=g)
        top = res["grasps"][0]["score"] if res["grasps"] else 0.0
        print(f"  {g:14s}: {len(res['grasps']):2d} grasps | top_score={top:.3f} | {res['inference_ms']:.1f} ms")
