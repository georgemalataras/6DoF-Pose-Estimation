#!/usr/bin/env python3
"""
Generate Gazebo/RViz2 CAD models, convex-hull collisions, thumbnails, and manifest
for the 3-level progressive CAD-less benchmark:
  - Test 1: 5 existing RENEE & Masterly industrial parts (evaluated CAD-less)
  - Test 2: 5 unusual non-COCO mechanical shapes with vibrant out-of-distribution colors
  - Test 3: 5 purely abstract procedural shapes, ALL matte monochrome light-grey
"""

import json
import math
import os
import sys
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PKG_DIR, "models")
THUMB_DIR = os.path.join(MODELS_DIR, "thumbnails")
os.makedirs(THUMB_DIR, exist_ok=True)


def _ground_z(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    b = mesh.bounds
    cx = 0.5 * (b[0][0] + b[1][0])
    cy = 0.5 * (b[0][1] + b[1][1])
    mesh.apply_translation([-cx, -cy, -b[0][2]])
    return mesh


def build_test2_specs():
    # 1. Magenta L-Bracket
    b1 = trimesh.creation.box([0.090, 0.045, 0.016]); b1.apply_translation([0, 0, 0.008])
    b2 = trimesh.creation.box([0.020, 0.045, 0.065]); b2.apply_translation([-0.035, 0, 0.0325])
    rib = trimesh.creation.box([0.035, 0.010, 0.035])
    rib.apply_transform(trimesh.transformations.rotation_matrix(math.radians(45), [0, 1, 0]))
    rib.apply_translation([-0.018, 0, 0.024])
    m1 = _ground_z(trimesh.util.concatenate([b1, b2, rib]))

    # 2. Turquoise U-Clamp
    base = trimesh.creation.box([0.085, 0.050, 0.018]); base.apply_translation([0, 0, 0.009])
    arm1 = trimesh.creation.box([0.018, 0.050, 0.052]); arm1.apply_translation([-0.0335, 0, 0.026])
    arm2 = trimesh.creation.box([0.018, 0.050, 0.052]); arm2.apply_translation([0.0335, 0, 0.026])
    m2 = _ground_z(trimesh.util.concatenate([base, arm1, arm2]))

    # 3. Orange Step-Block
    s1 = trimesh.creation.box([0.095, 0.055, 0.018]); s1.apply_translation([0, 0, 0.009])
    s2 = trimesh.creation.box([0.060, 0.055, 0.020]); s2.apply_translation([-0.0175, 0, 0.028])
    s3 = trimesh.creation.box([0.028, 0.035, 0.024]); s3.apply_translation([-0.0335, 0.008, 0.050])
    m3 = _ground_z(trimesh.util.concatenate([s1, s2, s3]))

    # 4. Lime Cross-Coupler
    c1 = trimesh.creation.box([0.105, 0.028, 0.024])
    c2 = trimesh.creation.box([0.028, 0.095, 0.024])
    hub = trimesh.creation.cylinder(radius=0.022, height=0.038, sections=24)
    hub.apply_translation([0, 0, 0.007])
    m4 = _ground_z(trimesh.util.concatenate([c1, c2, hub]))

    # 5. Matte-White T-Housing
    stem = trimesh.creation.cylinder(radius=0.018, height=0.080, sections=24)
    stem.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), [0, 1, 0]))
    cross = trimesh.creation.cylinder(radius=0.018, height=0.095, sections=24)
    cross.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), [1, 0, 0]))
    cross.apply_translation([0.040, 0, 0])
    flange = trimesh.creation.box([0.012, 0.044, 0.044]); flange.apply_translation([-0.040, 0, 0])
    m5 = _ground_z(trimesh.util.concatenate([stem, cross, flange]))

    # 6. Indigo Y-Manifold
    hub6 = trimesh.creation.cylinder(radius=0.018, height=0.032, sections=24)
    arms6 = []
    for ang_deg, length in [(0, 0.055), (125, 0.052), (-125, 0.052)]:
        arm = trimesh.creation.cylinder(radius=0.014, height=length, sections=20)
        arm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), [0, 1, 0]))
        arm.apply_translation([length * 0.5, 0, 0])
        arm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(ang_deg), [0, 0, 1]))
        arms6.append(arm)
    m6 = _ground_z(trimesh.util.concatenate([hub6] + arms6))

    # 7. Gold Slotted C-Collar
    segs7 = []
    for k in range(18):
        ang = math.radians(-140 + k * (280.0 / 17.0))
        x, y = 0.036 * math.cos(ang), 0.036 * math.sin(ang)
        b = trimesh.creation.box([0.018, 0.016, 0.032])
        b.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 0, 1]))
        b.apply_translation([x, y, 0.016])
        segs7.append(b)
    tab7 = trimesh.creation.box([0.022, 0.014, 0.032]); tab7.apply_translation([-0.048, 0, 0.016])
    segs7.append(tab7)
    m7 = _ground_z(trimesh.util.concatenate(segs7))

    # 8. Coral Offset Z-Crank
    p1 = trimesh.creation.box([0.042, 0.032, 0.016]); p1.apply_translation([-0.032, -0.018, 0.008])
    p2 = trimesh.creation.box([0.020, 0.058, 0.034]); p2.apply_translation([0.0, 0.0, 0.017])
    p3 = trimesh.creation.box([0.042, 0.032, 0.024]); p3.apply_translation([0.032, 0.018, 0.012])
    m8 = _ground_z(trimesh.util.concatenate([p1, p2, p3]))

    return [
        ("t2_l_bracket", "Magenta L-Bracket", m1, [0.86, 0.15, 0.47, 1.0], "magenta L-shaped bracket"),
        ("t2_u_clamp", "Turquoise U-Clamp", m2, [0.08, 0.72, 0.65, 1.0], "turquoise U-shaped clamp"),
        ("t2_step_block", "Orange Step-Block", m3, [0.98, 0.45, 0.09, 1.0], "orange stepped block"),
        ("t2_cross_coupler", "Lime Cross-Coupler", m4, [0.52, 0.80, 0.09, 1.0], "lime green cross-shaped coupler"),
        ("t2_t_housing", "White T-Housing", m5, [0.92, 0.93, 0.95, 1.0], "matte white T-shaped cylindrical housing"),
        ("t2_y_manifold", "Indigo Y-Manifold", m6, [0.39, 0.40, 0.95, 1.0], "indigo Y-shaped 3-way manifold"),
        ("t2_c_collar", "Gold C-Collar", m7, [0.92, 0.70, 0.03, 1.0], "gold slotted C-shaped collar ring"),
        ("t2_z_crank", "Coral Z-Crank", m8, [0.96, 0.25, 0.37, 1.0], "coral red Z-shaped offset crank"),
    ]


def build_test3_specs():
    mono_rgba = [0.83, 0.85, 0.88, 1.0]  # All 5 objects share identical matte light-grey color!

    # 1. Twisted Helical Blob
    segs = []
    for k in range(28):
        t = k / 27.0
        ang = t * 2.2 * math.pi
        r = 0.018 + 0.008 * math.sin(t * math.pi)
        x = (t - 0.5) * 0.115
        y = 0.018 * math.cos(ang)
        z = 0.022 + 0.014 * math.sin(ang)
        sph = trimesh.creation.icosphere(subdivisions=2, radius=r)
        sph.apply_translation([x, y, z])
        segs.append(sph)
    m1 = _ground_z(trimesh.util.concatenate(segs))

    # 2. Asymmetric Faceted Crystal Shard
    rng = np.random.default_rng(42)
    pts = np.array([
        [-0.055, -0.025, 0.0], [0.050, -0.020, 0.0], [0.035, 0.032, 0.0], [-0.040, 0.028, 0.0],
        [-0.020, -0.015, 0.058], [0.045, 0.010, 0.042], [0.005, 0.038, 0.030], [-0.048, 0.005, 0.025],
    ])
    pts += rng.uniform(-0.004, 0.004, size=pts.shape)
    m2 = _ground_z(trimesh.convex.convex_hull(pts))

    # 3. Multi-Lobe Organic Widget
    lobes = [
        ([-0.035, -0.010, 0.022], [1.4, 0.9, 0.85], 0.022),
        ([-0.005, 0.008, 0.025], [1.0, 1.2, 0.95], 0.020),
        ([0.028, -0.005, 0.028], [1.2, 0.85, 1.1], 0.024),
        ([0.042, 0.018, 0.018], [0.8, 0.8, 0.8], 0.016),
    ]
    l_meshes = []
    for pos, sc, rad in lobes:
        s = trimesh.creation.icosphere(subdivisions=2, radius=rad)
        s.apply_scale(sc)
        s.apply_translation(pos)
        l_meshes.append(s)
    m3 = _ground_z(trimesh.util.concatenate(l_meshes))

    # 4. Perforated Abstract Arch
    arch_segs = []
    for k in range(15):
        ang = math.pi * k / 14.0
        x = 0.045 * math.cos(ang)
        z = 0.048 * math.sin(ang)
        b = trimesh.creation.box([0.018, 0.034, 0.018])
        b.apply_transform(trimesh.transformations.rotation_matrix(-ang, [0, 1, 0]))
        b.apply_translation([x, 0, z])
        arch_segs.append(b)
    wing = trimesh.creation.box([0.030, 0.055, 0.014])
    wing.apply_translation([0.048, 0.012, 0.007])
    arch_segs.append(wing)
    m4 = _ground_z(trimesh.util.concatenate(arch_segs))

    # 5. Serrated Zig-Zag Wedge
    zigs = []
    for k in range(4):
        b = trimesh.creation.box([0.030, 0.036, 0.020 + k * 0.009])
        b.apply_transform(trimesh.transformations.rotation_matrix(math.radians(22 if k % 2 == 0 else -22), [0, 0, 1]))
        b.apply_translation([-0.042 + k * 0.026, 0.010 if k % 2 == 0 else -0.010, (0.020 + k * 0.009) * 0.5])
        zigs.append(b)
    m5 = _ground_z(trimesh.util.concatenate(zigs))

    # 6. Tri-Prong Starfish
    parts6 = [trimesh.creation.icosphere(subdivisions=2, radius=0.020)]
    for ang_deg, length, r_tip in [(10, 0.058, 0.011), (135, 0.048, 0.014), (-110, 0.042, 0.016)]:
        for s in range(1, 6):
            frac = s / 5.0
            rad = 0.019 * (1 - frac) + r_tip * frac
            sp = trimesh.creation.icosphere(subdivisions=2, radius=rad)
            sp.apply_translation([math.cos(math.radians(ang_deg)) * length * frac,
                                  math.sin(math.radians(ang_deg)) * length * frac,
                                  0.008 * math.sin(frac * math.pi)])
            parts6.append(sp)
    m6 = _ground_z(trimesh.util.concatenate(parts6))

    # 7. Hollow Twisted Ring
    rsegs7 = []
    for k in range(24):
        ang = 2.0 * math.pi * k / 24.0
        rad_xy = 0.038 + 0.006 * math.cos(2 * ang)
        x, y = rad_xy * math.cos(ang), rad_xy * math.sin(ang)
        z = 0.018 + 0.006 * math.sin(3 * ang)
        b = trimesh.creation.box([0.016, 0.016, 0.022])
        b.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 0, 1]))
        b.apply_translation([x, y, z])
        rsegs7.append(b)
    m7 = _ground_z(trimesh.util.concatenate(rsegs7))

    # 8. Tilted Spiked Spire
    pts8 = np.array([
        [-0.042, -0.032, 0.0], [0.046, -0.024, 0.0], [0.028, 0.038, 0.0], [-0.036, 0.030, 0.0],
        [0.018, 0.012, 0.068], [-0.024, -0.010, 0.036],
    ])
    body8 = trimesh.convex.convex_hull(pts8)
    fin8 = trimesh.creation.box([0.038, 0.010, 0.032])
    fin8.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-25), [0, 1, 0]))
    fin8.apply_translation([-0.025, 0.006, 0.024])
    m8 = _ground_z(trimesh.util.concatenate([body8, fin8]))

    return [
        ("t3_helical_blob", "Twisted Helical Blob", m1, mono_rgba, "curved twisted worm-like helical object"),
        ("t3_crystal_shard", "Faceted Crystal Shard", m2, mono_rgba, "sharp angular faceted polyhedron wedge"),
        ("t3_organic_lobe", "Multi-Lobe Organic", m3, mono_rgba, "lumpy multi-lobed organic peanut-like object"),
        ("t3_abstract_arch", "Perforated Abstract Arch", m4, mono_rgba, "horseshoe arch shape with hollow gap"),
        ("t3_zigzag_wedge", "Serrated Zig-Zag Wedge", m5, mono_rgba, "stepped zig-zag serrated block"),
        ("t3_tri_starfish", "Tri-Prong Starfish", m6, mono_rgba, "asymmetric three-armed starfish-like organic shape"),
        ("t3_twisted_ring", "Hollow Twisted Ring", m7, mono_rgba, "irregular closed ring with a central hole"),
        ("t3_spiked_spire", "Tilted Spiked Spire", m8, mono_rgba, "tilted sharp spire pyramid with side fin"),
    ]


def render_thumbnail(mesh: trimesh.Trimesh, rgba: list, out_path: str, size: int = 160):
    canvas = np.full((size, size, 3), (157, 185, 203), dtype=np.uint8)  # #cbb99d BGR
    faces = mesh.faces[np.linspace(0, len(mesh.faces) - 1, 3500, dtype=int)] if len(mesh.faces) > 3500 else mesh.faces
    verts = mesh.vertices.copy()
    center = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
    verts -= center
    rot = R.from_euler("xyz", [-28, 12, 38], degrees=True).as_matrix()
    v_rot = (rot @ verts.T).T
    span = max(float(np.max(mesh.bounds[1] - mesh.bounds[0])), 1e-4)
    scale = (size * 0.68) / span
    pts2d = np.empty((len(v_rot), 2), dtype=np.int32)
    pts2d[:, 0] = np.round(v_rot[:, 0] * scale + size * 0.5).astype(np.int32)
    pts2d[:, 1] = np.round(-v_rot[:, 2] * scale + size * 0.52).astype(np.int32)

    tri_v = v_rot[faces]
    normals = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light_dir = np.array([0.35, -0.75, 0.55])
    light_dir /= np.linalg.norm(light_dir)
    shade = np.clip(0.42 + 0.58 * np.abs(normals @ light_dir), 0.25, 1.0)
    order = np.argsort(tri_v[:, :, 1].mean(axis=1))[::-1]
    bgr_base = np.array([rgba[2] * 255.0, rgba[1] * 255.0, rgba[0] * 255.0], dtype=np.float32)

    for fi in order:
        c = tuple(int(np.clip(v, 0, 255)) for v in (bgr_base * shade[fi]))
        cv2.fillConvexPoly(canvas, pts2d[faces[fi]], c, lineType=cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def export_part_model(pid: str, display_name: str, mesh: trimesh.Trimesh, rgba: list, desc: str, test_set: int) -> dict:
    pdir = os.path.join(MODELS_DIR, pid)
    mdir = os.path.join(pdir, "meshes")
    os.makedirs(mdir, exist_ok=True)

    stl_path = os.path.join(mdir, f"{pid}.stl")
    col_path = os.path.join(mdir, f"{pid}_col.stl")
    obj_path = os.path.join(mdir, f"{pid}.obj")
    mesh.export(stl_path)
    mesh.convex_hull.export(col_path)
    mesh.export(obj_path)

    r, g, b, a = rgba
    sdf_txt = f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{pid}">
    <static>false</static>
    <link name="part_link">
      <inertial>
        <pose>0 0 0.015 0 0 0</pose>
        <mass>0.18</mass>
        <inertia>
          <ixx>0.0002</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>0.0002</iyy><iyz>0</iyz><izz>0.0003</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><mesh><uri>package://ur10e_perception_workcell/models/{pid}/meshes/{pid}_col.stl</uri><scale>1 1 1</scale></mesh></geometry>
      </collision>
      <visual name="visual">
        <geometry><mesh><uri>package://ur10e_perception_workcell/models/{pid}/meshes/{pid}.stl</uri><scale>1 1 1</scale></mesh></geometry>
        <material>
          <ambient>{r*0.85:.3f} {g*0.85:.3f} {b*0.85:.3f} {a:.2f}</ambient>
          <diffuse>{r:.3f} {g:.3f} {b:.3f} {a:.2f}</diffuse>
          <specular>0.25 0.25 0.25 1.0</specular>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""
    with open(os.path.join(pdir, "model.sdf"), "w") as f:
        f.write(sdf_txt)
    with open(os.path.join(pdir, "model.config"), "w") as f:
        f.write(f'<?xml version="1.0"?>\n<model><name>{pid}</name><version>1.0</version><sdf version="1.8">model.sdf</sdf></model>\n')

    thumb_rel = f"models/thumbnails/{pid}.png"
    render_thumbnail(mesh, rgba, os.path.join(PKG_DIR, thumb_rel))

    ext = (mesh.bounds[1] - mesh.bounds[0]).round(4).tolist()
    return {
        "id": pid,
        "display_name": display_name,
        "test_set": test_set,
        "description": desc,
        "mesh_stl": f"models/{pid}/meshes/{pid}.stl",
        "mesh_obj": f"models/{pid}/meshes/{pid}.obj",
        "thumbnail": thumb_rel,
        "extents": ext,
        "rgba": rgba,
    }


def main():
    with open(os.path.join(MODELS_DIR, "parts_manifest.json"), "r") as f:
        base_manifest = {m["id"]: m for m in json.load(f)}

    t1_ids = [
        ("part_9505", "blue industrial relay socket 9505"),
        ("part_dpa51", "grey monitoring relay DPA51"),
        ("part_lc1d25", "tall dark grey contactor LC1D25"),
        ("part_pcb", "flat green circuit board PCB"),
        ("part_hinge", "dark elongated flat hinge"),
        ("part_ik60n", "white industrial circuit breaker IK60N"),
        ("part_sirius", "tall dark industrial motor starter SIRIUS"),
        ("part_hinge_cover", "dark elongated protective hinge cover"),
    ]
    manifest = []
    for pid, desc in t1_ids:
        m = dict(base_manifest[pid])
        m["test_set"] = 1
        m["description"] = desc
        manifest.append(m)

    for pid, dname, mesh, rgba, desc in build_test2_specs():
        manifest.append(export_part_model(pid, dname, mesh, rgba, desc, test_set=2))

    for pid, dname, mesh, rgba, desc in build_test3_specs():
        manifest.append(export_part_model(pid, dname, mesh, rgba, desc, test_set=3))

    out_json = os.path.join(MODELS_DIR, "cadless_parts_manifest.json")
    with open(out_json, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated {len(manifest)} entries across Test 1, 2, 3 -> {out_json}")


if __name__ == "__main__":
    main()
