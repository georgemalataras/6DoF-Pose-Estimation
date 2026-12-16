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
        "min_width": 0.012,
        "finger_thick": 0.018,
        "finger_len": 0.060,
        "palm_clearance": 0.075,
    },
    "leap_5f": {
        "display": "5-Finger Hand (LEAP Hand)",
        "type": "multi_finger",
        "max_width": 0.125,
        "min_width": 0.015,
        "finger_thick": 0.018,
        "finger_len": 0.065,
        "palm_clearance": 0.080,
    },
    "suction_1cup": {
        "display": "1-Suction Cup (Single Vacuum)",
        "type": "suction_1",
        "cup_radius": 0.012,
        "cup_clearance": 0.030,
    },
    "suction_2cup": {
        "display": "2-Suction Cups (Dual Vacuum Bar)",
        "type": "suction_2",
        "cup_radius": 0.011,
        "cup_spacing": 0.055,
        "cup_clearance": 0.035,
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
    Compute minimum clearance (m) of the UR10e eye-in-hand camera housing & bracket
    (mounted at tool0 x=+0.095, y in [-0.045, +0.045], z in [0.04, 0.148]) against both
    the tabletop plane and all scene obstacles (e.g., occluder_box, neighboring parts).
    Returns negative/small value if colliding.
    """
    tcp_z_map = {
        "robotiq_2f85": 0.164,
        "robotiq_3f": 0.155,
        "leap_5f": 0.160,
        "suction_1cup": 0.121,
        "suction_2cup": 0.126,
    }
    tz = tcp_z_map.get(gripper, 0.164)
    c = T[:3, 3]
    x_tcp, y_tcp, z_tcp = T[:3, 0], T[:3, 1], T[:3, 2]

    # Map tool0 axes into world frame:
    # robotiq_2f85 has ur_to_robotiq_joint yaw=+pi/2 -> x_tool0 = -y_tcp, y_tool0 = +x_tcp
    if gripper == "robotiq_2f85":
        x_tool, y_tool = -y_tcp, x_tcp
    else:
        x_tool, y_tool = x_tcp, y_tcp
    z_tool = z_tcp
    p_tool0 = c - z_tool * tz

    # Sample the full camera housing + bracket standoff volume
    cam_pts = []
    for yt in (-0.045, 0.0, 0.045):
        for zt in (0.060, 0.105, 0.145):
            cam_pts.append(p_tool0 + x_tool * 0.095 + y_tool * yt + z_tool * zt)
    # Also outer camera lens front edge
    cam_pts.append(p_tool0 + x_tool * 0.112 + z_tool * 0.140)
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
    """Return True if finger tips, palm, OR eye-in-hand camera bracket collide with table or scene obstacles."""
    c = T[:3, 3]
    x_ax = T[:3, 0]
    z_ax = T[:3, 2]
    # Check both OPEN-approach finger exterior (0.044m) and closed finger width
    half_w = max(width * 0.5 + finger_thick * 0.6, 0.024)

    # Check both finger tips and wrist standoff against table plane
    p_left = c + x_ax * half_w
    p_right = c - x_ax * half_w
    if min(p_left[2], p_right[2], c[2]) < table_z + 0.002:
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

    # Subsample for speed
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
        tree = cKDTree(pts)
        r_cup = spec["cup_radius"]
        # Evaluate top-surface candidate points
        top_mask = (pts[:, 2] >= z_max - max(0.015, 0.35 * obj_h)) & (normals[:, 2] > 0.72)
        idxs = np.where(top_mask)[0]
        if len(idxs) > 80:
            idxs = idxs[np.linspace(0, len(idxs) - 1, 80, dtype=int)]
        for i in idxs:
            p = pts[i]
            nv = normals[i]
            nbr_ids = tree.query_ball_point(p, r_cup)
            if len(nbr_ids) < 6:
                continue
            nbrs = pts[nbr_ids]
            # Flatness = RMS deviation from tangent plane at p
            plane_dev = float(np.sqrt(np.mean(((nbrs - p) @ nv) ** 2)))
            if plane_dev > 0.0045:  # too curved / pointy for vacuum seal!
                continue
            approach = -nv
            T = _make_grasp_frame(p, approach, major_xy)
            # Check suction cup shaft clearance above p
            collides = False
            if scene_tree is not None:
                for h_off in (0.025, 0.055):
                    d, _ = scene_tree.query(p + nv * h_off, k=1)
                    if d < r_cup + 0.006:
                        collides = True
                        break
            flat_score = float(np.clip(1.0 - plane_dev / 0.0045, 0.0, 1.0))
            center_score = float(np.clip(1.0 - np.linalg.norm(p[:2] - centroid[:2]) / 0.08, 0.0, 1.0))
            density_score = min(1.0, len(nbr_ids) / 18.0)
            score = float(np.clip(0.50 * flat_score + 0.30 * center_score + 0.20 * density_score, 0.05, 0.99))
            if collides:
                score *= 0.15
            candidates.append({
                "pose": T,
                "score": score,
                "width": float(r_cup * 2.0),
                "collision_free": not collides,
            })

    elif spec["type"] == "suction_2":
        normals = _estimate_normals_pca(pts, k=16)
        tree = cKDTree(pts)
        r_cup = spec["cup_radius"]
        spacing = spec["cup_spacing"]
        base_yaw = float(np.arctan2(major_xy[1], major_xy[0]))
        for d_deg in (0, 15, -15, 30, -30, 45, -45, 90):
            yaw = base_yaw + np.deg2rad(d_deg)
            bar_ax = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            for shift in (-0.015, 0.0, 0.015):
                mid = np.array([centroid[0] + shift * bar_ax[0], centroid[1] + shift * bar_ax[1], z_max])
                p1_q = mid + 0.5 * spacing * bar_ax
                p2_q = mid - 0.5 * spacing * bar_ax
                d1, i1 = tree.query(p1_q, k=1)
                d2, i2 = tree.query(p2_q, k=1)
                if d1 > 0.018 or d2 > 0.018:
                    continue
                p1, p2 = pts[i1], pts[i2]
                # Both cups must hit coplanar, upward-facing flat patches
                if abs(p1[2] - p2[2]) > 0.006:
                    continue
                n1, n2 = normals[i1], normals[i2]
                if n1[2] < 0.78 or n2[2] < 0.78 or float(np.dot(n1, n2)) < 0.88:
                    continue
                nbr1 = tree.query_ball_point(p1, r_cup)
                nbr2 = tree.query_ball_point(p2, r_cup)
                if len(nbr1) < 5 or len(nbr2) < 5:
                    continue
                dev1 = float(np.sqrt(np.mean(((pts[nbr1] - p1) @ n1) ** 2)))
                dev2 = float(np.sqrt(np.mean(((pts[nbr2] - p2) @ n2) ** 2)))
                if max(dev1, dev2) > 0.0045:
                    continue
                avg_n = (n1 + n2) / (np.linalg.norm(n1 + n2) + 1e-9)
                center = 0.5 * (p1 + p2)
                T = _make_grasp_frame(center, -avg_n, p1 - p2)
                collides = False
                if scene_tree is not None:
                    for pt_c in (p1, p2, center):
                        d, _ = scene_tree.query(pt_c + avg_n * 0.035, k=1)
                        if d < r_cup + 0.006:
                            collides = True
                            break
                flat_score = float(np.clip(1.0 - max(dev1, dev2) / 0.0045, 0.0, 1.0))
                level_score = float(np.clip(1.0 - abs(p1[2] - p2[2]) / 0.006, 0.0, 1.0))
                score = float(np.clip(0.60 * flat_score + 0.40 * level_score, 0.05, 0.99))
                if collides:
                    score *= 0.15
                candidates.append({
                    "pose": T,
                    "score": score,
                    "width": float(spacing),
                    "collision_free": not collides,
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
