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


def _check_finger_collision(
    T: np.ndarray,
    width: float,
    scene_tree: Optional[cKDTree],
    finger_thick: float = 0.014,
    table_z: float = 0.800,
) -> bool:
    """Return True if finger tips or approach palm collide with table or scene obstacles."""
    c = T[:3, 3]
    x_ax = T[:3, 0]
    z_ax = T[:3, 2]
    half_w = width * 0.5 + finger_thick * 0.6

    # Check both finger tips and wrist standoff against table plane
    p_left = c + x_ax * half_w
    p_right = c - x_ax * half_w
    if min(p_left[2], p_right[2], c[2]) < table_z + 0.002:
        return True

    if scene_tree is not None:
        # Sample finger exterior clearance points & pre-grasp palm point
        probes = [
            p_left + x_ax * 0.008,
            p_right - x_ax * 0.008,
            c - z_ax * 0.055,
            c - z_ax * 0.085,
        ]
        for pr in probes:
            d, _ = scene_tree.query(pr, k=1)
            if d < 0.010:
                return True
    return False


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

    # Build scene obstacle KDTree excluding the target object itself (points > 1.5 cm from target)
    scene_tree = None
    if scene_pts_world is not None and len(scene_pts_world) > 20:
        s_pts = np.asarray(scene_pts_world, dtype=np.float64)
        if len(s_pts) > 4000:
            s_pts = s_pts[np.linspace(0, len(s_pts) - 1, 4000, dtype=int)]
        obj_tree = cKDTree(pts)
        d_to_obj, _ = obj_tree.query(s_pts, k=1)
        obs_pts = s_pts[(d_to_obj > 0.016) & (s_pts[:, 2] > table_z + 0.008)]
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
        # Sample yaw angles around Z + slight tilt approaches (top-down & +/-15 deg)
        base_yaw = float(np.arctan2(minor_xy[1], minor_xy[0]))
        yaws = [base_yaw + np.deg2rad(d) for d in (0, 15, -15, 30, -30, 45, -45, 90)]
        tilts = [np.array([0.0, 0.0, -1.0]), np.array([0.22, 0.0, -0.975]), np.array([-0.22, 0.0, -0.975]),
                 np.array([0.0, 0.22, -0.975]), np.array([0.0, -0.22, -0.975])]

        for yaw in yaws:
            x_dir = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            y_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            proj_x = (pts - centroid) @ x_dir
            proj_y = (pts - centroid) @ y_dir

            # Slice points near the grasp corridor (|y| < 2.2 cm for 2F, 4.0 cm for 3F/5F)
            band = 0.022 if spec["type"] == "parallel" else 0.042
            in_band = np.abs(proj_y) < band
            if int(in_band.sum()) < 8:
                continue
            bx = proj_x[in_band]
            bz = pts[in_band, 2]
            width = float(np.percentile(bx, 96) - np.percentile(bx, 4))
            if width < min_w or width > max_w:
                continue

            cx_off = 0.5 * (float(np.percentile(bx, 96)) + float(np.percentile(bx, 4)))
            gz = max(table_z + 0.008, float(np.percentile(bz, 50)))
            g_center = np.array([centroid[0] + cx_off * x_dir[0], centroid[1] + cx_off * x_dir[1], gz])

            for app in tilts:
                T = _make_grasp_frame(g_center, app, x_dir)
                collides = _check_finger_collision(T, width, scene_tree, spec["finger_thick"], table_z)

                # Score: prefer small width margin, close to centroid, vertical approach, enough object height
                width_score = 1.0 - abs(width / max_w - 0.45)
                center_pen = float(np.linalg.norm(g_center[:2] - centroid[:2])) * 4.0
                vert_score = float(-app[2])
                height_bonus = min(1.0, obj_h / 0.022)  # thin flat parts (<12mm) harder for 2F parallel!
                if spec["type"] == "parallel" and obj_h < 0.014:
                    height_bonus *= 0.65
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
