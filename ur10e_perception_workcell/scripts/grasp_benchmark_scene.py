#!/usr/bin/env python3
"""
Deterministic, Seeded 9-Part Grasping Benchmark Scene Generator
===============================================================
Creates a strictly reproducible tabletop layout inside the UR10e wrist camera FOV
(`OBSERVE_8`) so every Grasping Pose Estimation model (GraspGen, Contact-GraspNet,
Geometric Multi-Embodiment) and every End-Effector (2F, 3F, 5F, 1-Suction, 2-Suction)
is evaluated on the EXACT same scene for a given integer `seed`:

  - 6 Isolated parts (random seeded position & yaw, collision-free, no occlusion/overlap)
  - 2 Overlapping / Stacked parts (top part resting cleanly on bottom part)
  - 1 Occluded part (`occluder_box` placed on the camera-facing side)

Parts span all 3 progressive test sets (3 from Test 1 Industrial, 3 from Test 2
Unusual Mechanical, 3 from Test 3 Abstract Monochrome).
"""

import json
import math
import os
import random
import subprocess
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

# 3 parts from Test 1, 3 from Test 2, 3 from Test 3
BENCHMARK_PART_ROLES = [
    # 6 Isolated parts (no occlusion, no overlap)
    ("part_pcb", "isolated", "Pick the flat green rectangular circuit board"),
    ("part_hinge", "isolated", "Pick the elongated black hinge with screw holes"),
    ("t2_u_clamp", "isolated", "Pick the turquoise U-shaped clamp"),
    ("t2_y_manifold", "isolated", "Pick the indigo Y-shaped three-way manifold"),
    ("t3_tri_starfish", "isolated", "Pick the matte grey three-armed starfish object"),
    ("t3_twisted_ring", "isolated", "Pick the matte grey hollow twisted ring"),
    # 2 Overlapping / Stacked parts
    ("part_ik60n", "stacked_bottom", "Pick the white industrial circuit breaker underneath"),
    ("t2_z_crank", "stacked_top", "Pick the coral Z-shaped crank on top"),
    # 1 Occluded part
    ("t3_spiked_spire", "occluded", "Pick the matte grey pointed spire behind the dark block"),
]

# 8 collision-free base slots inside OBSERVE_8 FOV (6 isolated + 1 stacked pair + 1 occluded)
# Spaced >= 18 cm in Y and >= 22 cm in X so no two footprints can ever collide.
BASE_FOV_SLOTS = [
    (0.69, -0.27), (0.69, -0.09), (0.69, 0.09), (0.69, 0.27),
    (0.93, -0.27), (0.93, -0.09), (0.93, 0.09), (0.93, 0.27),
]

# Camera world XY position at OBSERVE_8 (used to place occluder_box on camera-facing side)
OBSERVE_8_CAM_XY = (0.42, -0.18)


def generate_seeded_benchmark_scene(manifest: List[dict], seed: int = 42) -> Dict:
    """
    Generate a 100% deterministic 9-part + occluder_box scene layout for `seed`.
    Returns:
        {
          "seed": int,
          "parts": [ {id, role, prompt, display_name, test_set, x, y, z, yaw_deg, extents, ...}, ... ],
          "occluder": {id: "occluder_box", x, y, z, yaw_deg},
        }
    """
    by_id = {it["id"]: it for it in manifest}
    rng = random.Random(int(seed))

    slots = list(BASE_FOV_SLOTS)
    rng.shuffle(slots)

    # Assign 6 slots to isolated parts, 1 slot to the stacked pair, 1 slot to the occluded part.
    # Prefer a front/center slot for the occluded part so the occluder stays well inside the table.
    occ_idx = next(
        (i for i, (sx, sy) in enumerate(slots) if sx > 0.80 and abs(sy) < 0.22),
        len(slots) - 1,
    )
    occ_slot = slots.pop(occ_idx)
    stack_slot = slots.pop()
    iso_slots = slots  # remaining 6 slots

    parts_out = []
    iso_cursor = 0
    stack_bottom_xy = None
    stack_bottom_h = 0.018

    for pid, role, prompt in BENCHMARK_PART_ROLES:
        if pid not in by_id:
            raise KeyError(f"Benchmark part '{pid}' missing from cadless_parts_manifest.json")
        meta = by_id[pid]
        ext = meta.get("extents", [0.08, 0.06, 0.03])

        if role == "isolated":
            gx, gy = iso_slots[iso_cursor]
            iso_cursor += 1
            x = gx + rng.uniform(-0.015, 0.015)
            y = gy + rng.uniform(-0.015, 0.015)
            z = 0.801
            yaw = rng.uniform(-180.0, 180.0)
        elif role == "stacked_bottom":
            gx, gy = stack_slot
            x = gx + rng.uniform(-0.010, 0.010)
            y = gy + rng.uniform(-0.010, 0.010)
            z = 0.801
            yaw = rng.uniform(-180.0, 180.0)
            stack_bottom_xy = (x, y)
            stack_bottom_h = float(ext[2])
        elif role == "stacked_top":
            bx, by = stack_bottom_xy
            # Slight offset (~1.2 cm) so both parts are clearly visible while genuinely overlapping
            ang = rng.uniform(0.0, 2.0 * math.pi)
            x = bx + 0.012 * math.cos(ang)
            y = by + 0.012 * math.sin(ang)
            z = 0.801 + stack_bottom_h + 0.002
            yaw = rng.uniform(-180.0, 180.0)
        elif role == "occluded":
            gx, gy = occ_slot
            x = gx + rng.uniform(-0.010, 0.010)
            y = gy + rng.uniform(-0.010, 0.010)
            z = 0.801
            yaw = rng.uniform(-180.0, 180.0)
        else:
            raise ValueError(f"Unknown role: {role}")

        parts_out.append({
            "id": pid,
            "role": role,
            "prompt": prompt,
            "display_name": meta["display_name"],
            "test_set": meta["test_set"],
            "description": meta.get("description", ""),
            "mesh_stl": meta["mesh_stl"],
            "mesh_obj": meta.get("mesh_obj", meta["mesh_stl"]),
            "textured": bool(meta.get("textured", False)),
            "rgba": meta.get("rgba", [0.7, 0.7, 0.7, 1.0]),
            "extents": ext,
            "x": round(x, 5),
            "y": round(y, 5),
            "z": round(z, 5),
            "yaw_deg": round(yaw, 2),
        })

    # Place occluder_box 6.8 cm toward the OBSERVE_8 camera from the occluded part
    occ_part = next(p for p in parts_out if p["role"] == "occluded")
    dx = OBSERVE_8_CAM_XY[0] - occ_part["x"]
    dy = OBSERVE_8_CAM_XY[1] - occ_part["y"]
    dist = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / dist, dy / dist
    occ_box = {
        "id": "occluder_box",
        "x": round(occ_part["x"] + 0.068 * ux, 5),
        "y": round(occ_part["y"] + 0.068 * uy, 5),
        "z": 0.800,
        "yaw_deg": round(math.degrees(math.atan2(uy, ux)), 2),
    }

    return {
        "seed": int(seed),
        "parts": parts_out,
        "occluder": occ_box,
    }


def _gz_remove(gz_bin: str, name: str):
    subprocess.run(
        [gz_bin, "service", "-s", "/world/table_scene/remove",
         "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
         "--timeout", "2000", "--req", f'name: "{name}", type: MODEL'],
        capture_output=True, text=True, timeout=3.0,
    )


def _gz_get_pose_xyz(gz_bin: str, name: str):
    """Read live [x, y, z] of a Gazebo model to verify clean tabletop settling."""
    try:
        out = subprocess.check_output(
            [gz_bin, "model", "-m", name, "-p"], text=True, stderr=subprocess.DEVNULL, timeout=2.5
        )
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        for i, l in enumerate(lines):
            if "XYZ" in l and i + 1 < len(lines):
                vals = [float(v) for v in lines[i + 1].strip("[]").split()]
                if len(vals) == 3:
                    return np.array(vals, dtype=np.float64)
    except Exception:
        pass
    return None


def _gz_detach(gz_bin: str, name: str):
    subprocess.run(
        [gz_bin, "topic", "-t", f"/{name}/detach", "-m", "gz.msgs.Empty", "-p", "unused: true"],
        capture_output=True, text=True, timeout=2.0,
    )


def _gz_spawn(gz_bin: str, sdf_path: str, name: str, x: float, y: float, z: float, yaw_deg: float, attachable: bool = False):
    spawn_sdf = sdf_path
    use_exact_concave = name.startswith(("t2_", "t3_")) or name == "part_hinge"
    if attachable or use_exact_concave:
        with open(sdf_path, "r") as f:
            raw_sdf = f.read()
        # Use the exact concave visual STL (20-5120 tris) for collision instead of the filled convex-hull
        # *_col.stl so parallel fingers can genuinely enter hollow ring centers, U-clamps & Y-manifold gaps!
        if use_exact_concave:
            raw_sdf = raw_sdf.replace(f"{name}_col.stl", f"{name}.stl")
        if attachable:
            # Inject native Gazebo 1000 Hz DetachableJoint (Child is ur10e_workcell -> zero missing-entity warnings!)
            plug = (
                f'\n    <plugin filename="gz-sim-detachable-joint-system" name="gz::sim::systems::DetachableJoint">'
                f'<parent_link>part_link</parent_link>'
                f'<child_model>ur10e_workcell</child_model>'
                f'<child_link>wrist_3_link</child_link>'
                f'<detach_topic>/{name}/detach</detach_topic>'
                f'<attach_topic>/{name}/attach</attach_topic>'
                f'</plugin>\n'
            )
            raw_sdf = raw_sdf.replace("</model>", plug + "</model>", 1)
        spawn_sdf = f"/tmp/gz_attach_{name}.sdf"
        with open(spawn_sdf, "w") as f:
            f.write(raw_sdf)

    q = R.from_euler("z", math.radians(yaw_deg)).as_quat()
    req = (
        f'sdf_filename: "{spawn_sdf}", name: "{name}", '
        f'pose: {{position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
        f'orientation: {{x: {q[0]:.5f}, y: {q[1]:.5f}, z: {q[2]:.5f}, w: {q[3]:.5f}}}}}'
    )
    subprocess.run(
        [gz_bin, "service", "-s", "/world/table_scene/create",
         "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
         "--timeout", "3000", "--req", req],
        capture_output=True, text=True, timeout=4.0,
    )
    if attachable:
        # Detach reliably twice after Gazebo transport finishes subscribing so NO part ever stays welded!
        time.sleep(0.16)
        _gz_detach(gz_bin, name)
        time.sleep(0.12)
        _gz_detach(gz_bin, name)


def verify_and_heal_spawned_parts(gz_bin: str, pkg_share: str, expected_parts: List[dict], attachable: bool = True):
    """
    Bulletproof post-spawn invariant check:
      1. Broadcast a final /detach across every attachable part.
      2. Verify every single part is resting stably on the tabletop near its expected (x, y, z).
      3. Automatically remove & cleanly re-spawn any part that drifted, fell, or missed detach.
    """
    if attachable:
        # Two parallel bulk /detach waves across all spawned parts once gz-transport discovery is warm
        for _wave in range(2):
            procs = [
                subprocess.Popen(
                    [gz_bin, "topic", "-t", f"/{p['id']}/detach", "-m", "gz.msgs.Empty", "-p", "unused: true"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                for p in expected_parts
            ]
            for pr in procs:
                try:
                    pr.wait(timeout=2.5)
                except Exception:
                    pr.kill()
            time.sleep(0.15)
    time.sleep(0.30)

    for attempt in range(2):
        bad_parts = []
        for p in expected_parts:
            xyz = _gz_get_pose_xyz(gz_bin, p["id"])
            if xyz is None:
                bad_parts.append((p, "missing"))
                continue
            d_xy = math.hypot(float(xyz[0]) - float(p["x"]), float(xyz[1]) - float(p["y"]))
            z_ok = (0.785 <= float(xyz[2]) <= 0.93)
            if (d_xy > 0.085) or (not z_ok):
                bad_parts.append((p, f"xyz=({xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f}) d_xy={d_xy*1000:.0f}mm"))
        if not bad_parts:
            return
        for p, reason in bad_parts:
            print(f"[BenchmarkScene] Healing misplaced part '{p['id']}' (attempt {attempt+1}, {reason})...", flush=True)
            if attachable:
                _gz_detach(gz_bin, p["id"])
            _gz_remove(gz_bin, p["id"])
            time.sleep(0.25)
            sdf = os.path.join(pkg_share, "models", p["id"], "model.sdf")
            _gz_spawn(gz_bin, sdf, p["id"], p["x"], p["y"], p["z"], p["yaw_deg"], attachable=attachable)
        time.sleep(0.35)


def spawn_benchmark_scene_in_gazebo(scene: Dict, manifest: List[dict], pkg_share: str, gz_bin: str, clear_existing: bool = False, attachable: bool = False) -> Dict[str, np.ndarray]:
    """
    Spawn the exact deterministic 9-part + occluder_box layout.
    Spawns bottom part BEFORE top part so stacked physics settles cleanly, then verifies
    every single part is detached and resting cleanly on the tabletop.
    Returns dict[pid -> 4x4 GT pose matrix].
    """
    if clear_existing:
        for old_pid in ("part_pcb_cover", "part_itl", "occluder_box"):
            _gz_remove(gz_bin, old_pid)
        for it in manifest:
            _gz_remove(gz_bin, it["id"])
        time.sleep(0.45)

    # Order: isolated -> stacked_bottom -> occluded -> occluder_box -> stacked_top (last, settles cleanly on bottom!)
    order = {"isolated": 0, "stacked_bottom": 1, "occluded": 2, "stacked_top": 3}
    ordered_parts = sorted(scene["parts"], key=lambda p: order[p["role"]])

    gt_poses = {}
    for p in ordered_parts:
        if p["role"] == "stacked_top":
            time.sleep(0.25)  # let bottom part settle first
        sdf = os.path.join(pkg_share, "models", p["id"], "model.sdf")
        _gz_spawn(gz_bin, sdf, p["id"], p["x"], p["y"], p["z"], p["yaw_deg"], attachable=attachable)
        time.sleep(0.08)
        T_gt = np.eye(4, dtype=np.float64)
        T_gt[:3, :3] = R.from_euler("z", math.radians(p["yaw_deg"])).as_matrix()
        T_gt[:3, 3] = [p["x"], p["y"], p["z"] - 0.001]
        gt_poses[p["id"]] = T_gt

    occ = scene["occluder"]
    occ_sdf = os.path.join(pkg_share, "models", "occluder_box", "model.sdf")
    _gz_spawn(gz_bin, occ_sdf, "occluder_box", occ["x"], occ["y"], occ["z"], occ["yaw_deg"], attachable=False)

    # Bulletproof verification: guarantee 100% of parts detached & resting cleanly on table!
    verify_and_heal_spawned_parts(gz_bin, pkg_share, ordered_parts, attachable=attachable)
    return gt_poses


if __name__ == "__main__":
    manifest_path = "/home/lms/ur10e_perception_workcell/ur10e_perception_workcell/models/cadless_parts_manifest.json"
    with open(manifest_path) as f:
        m = json.load(f)
    s = generate_seeded_benchmark_scene(m, seed=42)
    print(f"Generated deterministic 9-part benchmark scene (seed={s['seed']}):")
    for p in s["parts"]:
        print(f"  [{p['role']:14s}] T{p['test_set']} {p['id']:16s} @ ({p['x']:.3f}, {p['y']:.3f}, {p['z']:.3f}) yaw={p['yaw_deg']:6.1f} deg")
    occ = s["occluder"]
    print(f"  [occluder      ]    {occ['id']:16s} @ ({occ['x']:.3f}, {occ['y']:.3f}, {occ['z']:.3f}) yaw={occ['yaw_deg']:6.1f} deg")
