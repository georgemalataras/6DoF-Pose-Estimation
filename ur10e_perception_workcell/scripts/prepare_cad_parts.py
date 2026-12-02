#!/usr/bin/env python3
"""Prepare scaled CAD models, Gazebo SDFs, FoundationPose OBJ meshes, and 3D UI thumbnails for 8-part Tracking & Re-ID."""

import json
import os
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def load_dae_solid(path: str) -> trimesh.Trimesh:
    """Parse a COLLADA (.dae) file into a clean, watertight Trimesh."""
    tree = ET.parse(path)
    root = tree.getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    meshes = []
    for geom in root.findall(".//c:geometry", ns):
        m = geom.find("c:mesh", ns)
        if m is None:
            continue
        verts_el = m.find("c:vertices", ns)
        pos_id = None
        for inp in verts_el.findall("c:input", ns):
            if inp.attrib.get("semantic") == "POSITION":
                pos_id = inp.attrib["source"].lstrip("#")
        pos_arr = None
        for src in m.findall("c:source", ns):
            if src.attrib.get("id") == pos_id:
                fa = src.find("c:float_array", ns)
                pos_arr = np.fromstring(fa.text, sep=" ").reshape(-1, 3)
        for prim_tag in ["c:triangles", "c:polylist"]:
            for prim in m.findall(prim_tag, ns):
                inputs = prim.findall("c:input", ns)
                stride = max(int(i.attrib["offset"]) for i in inputs) + 1
                v_off = [int(i.attrib["offset"]) for i in inputs if i.attrib["semantic"] == "VERTEX"][0]
                p_vals = np.fromstring(prim.find("c:p", ns).text, sep=" ", dtype=int)
                if prim_tag == "c:triangles":
                    v_idx = p_vals[v_off::stride].reshape(-1, 3)
                    meshes.append(trimesh.Trimesh(vertices=pos_arr, faces=v_idx, process=True))
                else:
                    vcounts = np.fromstring(prim.find("c:vcount", ns).text, sep=" ", dtype=int)
                    faces = []
                    cur = 0
                    for vc in vcounts:
                        poly = p_vals[cur + v_off : cur + vc * stride : stride]
                        for k in range(1, vc - 1):
                            faces.append([poly[0], poly[k], poly[k + 1]])
                        cur += vc * stride
                    meshes.append(trimesh.Trimesh(vertices=pos_arr, faces=np.array(faces), process=True))
    return trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREE_CAD_DIR = os.path.join(BASE_DIR, "models", "FREE_CAD_PARTS")
CADS1_PARTS_DIR = os.path.join(BASE_DIR, "models", "CADS 1", "CADS", "parts")
RENEE_DIR = "/home/lms/renee_small_parts_meshes"
MODELS_DIR = os.path.join(BASE_DIR, "models")
THUMBNAILS_DIR = os.path.join(MODELS_DIR, "part_thumbnails")
os.makedirs(THUMBNAILS_DIR, exist_ok=True)

# 2 rows x 5 columns grid on the table (top surface at Z = 0.800m)
# 4 RENEE thin/textureless parts + 6 CADS 1 textured industrial parts = 10 parts
PARTS_SPEC = [
    {
        "id": "part_hinge",
        "display_name": "Hinge",
        "dae_path": os.path.join(RENEE_DIR, "dae", "upper_hinge.dae"),
        "scale": 1.0,
        "euler_deg": [0, 0, 0],
        "row": 0, "col": 0, "x": 0.72, "y": 0.36,
        "active_initial": True,
        "is_renee": True,
        "rgba": [0.05, 0.05, 0.06, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_hinge_cover",
        "display_name": "Hinge Cover",
        "dae_path": os.path.join(RENEE_DIR, "dae", "upper_hinge_cover.dae"),
        "scale": 1.0,
        "euler_deg": [0, 0, 90],
        "row": 0, "col": 1, "x": 0.72, "y": 0.18,
        "active_initial": True,
        "is_renee": True,
        "rgba": [0.05, 0.05, 0.06, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_pcb",
        "display_name": "PCB",
        "dae_path": os.path.join(RENEE_DIR, "dae", "pcb.dae"),
        "scale": 0.85,
        "euler_deg": [0, 0, 0],
        "row": 0, "col": 2, "x": 0.72, "y": 0.00,
        "active_initial": True,
        "is_renee": True,
        "rgba": [0.0002, 0.8002, 0.0039, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_pcb_cover",
        "display_name": "PCB Cover",
        "dae_path": os.path.join(RENEE_DIR, "dae", "pcb_cover.dae"),
        "scale": 0.65,
        "euler_deg": [0, 0, 90],
        "row": 0, "col": 3, "x": 0.72, "y": -0.18,
        "active_initial": True,
        "is_renee": True,
        "rgba": [0.8006, 0.7101, 0.0093, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_9505",
        "display_name": "9505",
        "glb_path": os.path.join(CADS1_PARTS_DIR, "9505", "9505.glb"),
        "scale": 1.0,
        "euler_deg": [90, 0, 0],
        "row": 0, "col": 4, "x": 0.72, "y": -0.36,
        "active_initial": True,
        "is_renee": False,
        "rgba": [0.12, 0.42, 0.78, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_dpa51",
        "display_name": "DPA51",
        "glb_path": os.path.join(CADS1_PARTS_DIR, "DPA51", "DPA51.glb"),
        "scale": 1.0,
        "euler_deg": [90, 0, 0],
        "row": 1, "col": 0, "x": 0.96, "y": 0.36,
        "active_initial": True,
        "is_renee": False,
        "rgba": [0.82, 0.82, 0.80, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_ik60n",
        "display_name": "IK60N",
        "glb_path": os.path.join(CADS1_PARTS_DIR, "IK60N", "IK60N.glb"),
        "scale": 1.0,
        "euler_deg": [90, 0, 0],
        "row": 1, "col": 1, "x": 0.96, "y": 0.18,
        "active_initial": True,
        "is_renee": False,
        "rgba": [0.90, 0.90, 0.88, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_itl",
        "display_name": "ITL",
        "glb_path": os.path.join(CADS1_PARTS_DIR, "ITL", "ITL.glb"),
        "scale": 1.0,
        "euler_deg": [90, 0, 0],
        "row": 1, "col": 2, "x": 0.96, "y": 0.00,
        "active_initial": True,
        "is_renee": False,
        "rgba": [0.90, 0.90, 0.88, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_lc1d25",
        "display_name": "LC1D25",
        "glb_path": os.path.join(CADS1_PARTS_DIR, "LC1D25", "LC1D25.glb"),
        "scale": 1.0,
        "euler_deg": [90, 0, 0],
        "row": 1, "col": 3, "x": 0.96, "y": -0.18,
        "active_initial": True,
        "is_renee": False,
        "rgba": [0.14, 0.15, 0.16, 1.0],
        "hsv_ranges": [],
    },
    {
        "id": "part_sirius",
        "display_name": "SIRIUS",
        "glb_path": os.path.join(CADS1_PARTS_DIR, "SIRIUS", "SIRIUS_factory.glb"),
        "scale": 1.0,
        "euler_deg": [90, 0, 0],
        "row": 1, "col": 4, "x": 0.96, "y": -0.36,
        "active_initial": True,
        "is_renee": False,
        "rgba": [0.05, 0.05, 0.06, 1.0],
        "hsv_ranges": [],
    },
]


def render_thumbnail(mesh: trimesh.Trimesh, rgba: list, out_path: str, textured: bool = False):
    """Solid Z-sorted (Painter's algorithm) 3D thumbnail renderer using ALL faces (zero holes!)."""
    import cv2

    S = 240
    # Soft warm tabletop tan background (#cbb99d -> RGB 203, 185, 157)
    img = np.full((S, S, 3), [203, 185, 157], dtype=np.uint8)

    # Use a solid decimated copy (~8000 faces) only if ultra-dense so Painter's sort is fast & 100% watertight
    m_ren = mesh
    if len(mesh.faces) > 12000:
        import open3d as o3d
        o3m = o3d.geometry.TriangleMesh()
        o3m.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
        o3m.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))
        o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=8000)
        m_ren = trimesh.Trimesh(vertices=np.asarray(o3m.vertices), faces=np.asarray(o3m.triangles), process=False)

    verts = np.asarray(m_ren.vertices, dtype=np.float64)
    faces = np.asarray(m_ren.faces, dtype=np.int32)
    center = (verts.min(axis=0) + verts.max(axis=0)) * 0.5
    v = verts - center
    scale = max(float(np.linalg.norm(v, axis=1).max()), 1e-6)
    v = v / scale

    # Isometric camera view (elev=30 deg, azim=-45 deg)
    az = np.radians(-45.0)
    el = np.radians(30.0)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    vc = (Rx @ (Rz @ v.T)).T

    tris = vc[faces]  # (F, 3, 3)
    # Face normals & back-to-front depth sort (Painter's algorithm)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, np.maximum(n_len, 1e-9))

    light_dir = np.array([0.35, -0.45, 0.82])
    light_dir /= np.linalg.norm(light_dir)
    shade = np.clip(0.42 + 0.58 * np.abs(nrm @ light_dir), 0.30, 1.0)

    base_rgb = np.array(rgba[:3], dtype=np.float64)
    order = np.argsort(tris[:, :, 2].mean(axis=1))  # back-to-front

    # Project to 240x240 image (fill ~78% of thumbnail)
    pad_scale = S * 0.42
    pts2d = np.empty((len(faces), 3, 2), dtype=np.int32)
    pts2d[:, :, 0] = np.round(tris[:, :, 0] * pad_scale + S * 0.5).astype(np.int32)
    pts2d[:, :, 1] = np.round(-tris[:, :, 1] * pad_scale + S * 0.5).astype(np.int32)

    # Render in BGR for cv2, then save RGB
    img_bgr = img[:, :, ::-1].copy()
    for fi in order:
        col_rgb = np.clip(base_rgb * shade[fi] * 255.0, 0, 255).astype(int)
        col_bgr = (int(col_rgb[2]), int(col_rgb[1]), int(col_rgb[0]))
        cv2.fillConvexPoly(img_bgr, pts2d[fi], col_bgr, lineType=cv2.LINE_AA)

    cv2.imwrite(out_path, img_bgr)


def write_model_sdf(part_id: str, rgba: list, extents: list, out_path: str):
    r, g, b, a = rgba
    dx, dy, dz = extents
    mass = 0.15
    ixx = (1.0 / 12.0) * mass * (dy * dy + dz * dz)
    iyy = (1.0 / 12.0) * mass * (dx * dx + dz * dz)
    izz = (1.0 / 12.0) * mass * (dx * dx + dy * dy)
    sdf = f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{part_id}">
    <static>false</static>
    <link name="part_link">
      <inertial>
        <pose>0 0 {dz / 2.0:.5f} 0 0 0</pose>
        <mass>{mass}</mass>
        <inertia>
          <ixx>{ixx:.7f}</ixx>
          <ixy>0</ixy>
          <ixz>0</ixz>
          <iyy>{iyy:.7f}</iyy>
          <iyz>0</iyz>
          <izz>{izz:.7f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry>
          <mesh>
            <uri>package://ur10e_perception_workcell/models/{part_id}/meshes/{part_id}_col.stl</uri>
            <scale>1 1 1</scale>
          </mesh>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>1.0</mu>
              <mu2>1.0</mu2>
            </ode>
          </friction>
          <contact>
            <ode>
              <kp>1000000.0</kp>
              <kd>100.0</kd>
            </ode>
          </contact>
        </surface>
      </collision>
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>package://ur10e_perception_workcell/models/{part_id}/meshes/{part_id}.glb</uri>
            <scale>1 1 1</scale>
          </mesh>
        </geometry>
      </visual>
    </link>
  </model>
</sdf>
"""
    with open(out_path, "w") as f:
        f.write(sdf)


def write_occluder_sdf(out_dir: str):
    """Create neutral dark-gray occluder block SDF for partial occlusion testing."""
    os.makedirs(out_dir, exist_ok=True)
    sdf = """<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="occluder_box">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <pose>0 0 0.0325 0 0 0</pose>
        <geometry>
          <box>
            <size>0.032 0.055 0.065</size>
          </box>
        </geometry>
      </collision>
      <visual name="visual">
        <pose>0 0 0.0325 0 0 0</pose>
        <geometry>
          <box>
            <size>0.032 0.055 0.065</size>
          </box>
        </geometry>
        <material>
          <ambient>0.22 0.22 0.24 1.0</ambient>
          <diffuse>0.30 0.30 0.33 1.0</diffuse>
          <specular>0.1 0.1 0.1 1.0</specular>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""
    with open(os.path.join(out_dir, "model.sdf"), "w") as f:
        f.write(sdf)


def main():
    manifest = []
    for spec in PARTS_SPEC:
        part_id = spec["id"]
        part_dir = os.path.join(MODELS_DIR, part_id)
        mesh_dir = os.path.join(part_dir, "meshes")
        os.makedirs(mesh_dir, exist_ok=True)
        out_stl = os.path.join(mesh_dir, f"{part_id}.stl")
        out_col = os.path.join(mesh_dir, f"{part_id}_col.stl")
        out_obj = os.path.join(mesh_dir, f"{part_id}.obj")
        out_glb = os.path.join(mesh_dir, f"{part_id}.glb")

        if spec.get("glb_path"):
            scene = trimesh.load(spec["glb_path"])
            if any(spec["euler_deg"]):
                rot = trimesh.transformations.euler_matrix(
                    np.radians(spec["euler_deg"][0]),
                    np.radians(spec["euler_deg"][1]),
                    np.radians(spec["euler_deg"][2]),
                )
                scene.apply_transform(rot)
            bounds = scene.bounds
            cx = (bounds[0][0] + bounds[1][0]) / 2.0
            cy = (bounds[0][1] + bounds[1][1]) / 2.0
            z_min = bounds[0][2]
            T_shift = np.eye(4)
            T_shift[:3, 3] = [-cx, -cy, -z_min]
            scene.apply_transform(T_shift)
            scene.export(out_glb)
            scene.export(out_obj)
            mtl_path = os.path.join(mesh_dir, "material.mtl")
            if os.path.exists(mtl_path):
                mtl_txt = open(mtl_path).read()
                for fn in os.listdir(mesh_dir):
                    if fn.endswith(".png") and fn.count(".") > 1:
                        new_fn = fn[:-4].replace(".", "_").lower() + ".png"
                        os.replace(os.path.join(mesh_dir, fn), os.path.join(mesh_dir, new_fn))
                        mtl_txt = mtl_txt.replace(fn, new_fn)
                with open(mtl_path, "w") as f:
                    f.write(mtl_txt.rstrip() + "\n")
            mesh = scene.to_mesh() if hasattr(scene, "to_mesh") else trimesh.load(spec["glb_path"], force="mesh")
            mesh.export(out_stl)
            mesh.convex_hull.export(out_col)
            extents = mesh.extents.tolist()
            textured = True

            # Decimate ultra-dense meshes (>45k faces, e.g. LC1D25 126k faces) for FoundationPose/MegaPose GPU memory
            if len(mesh.faces) > 45000:
                import open3d as o3d
                o3m = o3d.geometry.TriangleMesh()
                o3m.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
                o3m.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))
                mat_d = getattr(mesh.visual, "material", None)
                tex_d = getattr(mat_d, "baseColorTexture", None) if mat_d is not None else None
                if tex_d is None and mat_d is not None:
                    tex_d = getattr(mat_d, "image", None)
                if getattr(mesh.visual, "uv", None) is not None and tex_d is not None:
                    img = np.asarray(tex_d)
                    H_t, W_t = img.shape[:2]
                    uv = mesh.visual.uv
                    px = np.clip((uv[:, 0] % 1.0) * (W_t - 1), 0, W_t - 1).astype(int)
                    py = np.clip((1.0 - (uv[:, 1] % 1.0)) * (H_t - 1), 0, H_t - 1).astype(int)
                    v_rgb = img[py, px, :3].astype(np.float64) / 255.0
                    o3m.vertex_colors = o3d.utility.Vector3dVector(v_rgb)
                o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=22000)
                o3m.compute_vertex_normals()
                dec = trimesh.Trimesh(
                    vertices=np.asarray(o3m.vertices),
                    faces=np.asarray(o3m.triangles),
                    process=False,
                )
                if o3m.has_vertex_colors():
                    vc_u8 = np.clip(np.asarray(o3m.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
                    vc_rgba = np.column_stack([vc_u8, np.full(len(vc_u8), 255, dtype=np.uint8)])
                    dec.visual.vertex_colors = vc_rgba
                dec.export(out_obj)
                print(f"  -> Decimated {part_id} OBJ: {len(mesh.faces)} -> {len(dec.faces)} faces for GPU VRAM safety")
        else:
            if spec.get("dae_path"):
                mesh = load_dae_solid(spec["dae_path"])
            elif spec.get("stl_rel"):
                src_stl = os.path.join(FREE_CAD_DIR, spec["stl_rel"])
                mesh = trimesh.load(src_stl, force="mesh")
            else:
                mesh = trimesh.creation.box(extents=spec["box_size"])

            mesh.apply_scale(spec["scale"])
            if any(spec["euler_deg"]):
                rot = trimesh.transformations.euler_matrix(
                    np.radians(spec["euler_deg"][0]),
                    np.radians(spec["euler_deg"][1]),
                    np.radians(spec["euler_deg"][2]),
                )
                mesh.apply_transform(rot)

            bounds = mesh.bounds
            cx = (bounds[0][0] + bounds[1][0]) / 2.0
            cy = (bounds[0][1] + bounds[1][1]) / 2.0
            z_min = bounds[0][2]
            mesh.apply_translation([-cx, -cy, -z_min])

            extents = mesh.extents.tolist()
            mesh.export(out_stl)
            mesh.convex_hull.export(out_col)

            rgba_u8 = [int(round(c * 255)) for c in spec["rgba"]]
            pbr = trimesh.visual.material.PBRMaterial(
                baseColorFactor=rgba_u8,
                metallicFactor=0.15,
                roughnessFactor=0.55,
            )
            mesh_vis = mesh.copy()
            mesh_vis.visual = trimesh.visual.TextureVisuals(material=pbr)
            mesh_vis.export(out_glb)

            mesh_obj = mesh.copy()
            mesh_obj.visual.vertex_colors = np.tile(rgba_u8, (len(mesh_obj.vertices), 1)).astype(np.uint8)
            mesh_obj.export(out_obj)
            textured = False

        out_sdf = os.path.join(part_dir, "model.sdf")
        write_model_sdf(part_id, spec["rgba"], extents, out_sdf)

        out_thumb = os.path.join(THUMBNAILS_DIR, f"{part_id}.png")
        render_thumbnail(mesh, spec["rgba"], out_thumb, textured=False)

        print(f"Prepared {part_id}: active={spec['active_initial']}, extents={[round(e, 4) for e in extents]}, grid=({spec['row']},{spec['col']}) @ ({spec['x']}, {spec['y']})")

        manifest.append({
            "id": part_id,
            "display_name": spec["display_name"],
            "active_initial": spec["active_initial"],
            "is_renee": bool(spec.get("is_renee", False)),
            "textured": textured,
            "row": spec["row"],
            "col": spec["col"],
            "x": spec["x"],
            "y": spec["y"],
            "z": 0.800,
            "extents": extents,
            "rgba": spec["rgba"],
            "hsv_ranges": spec["hsv_ranges"],
            "mesh_glb": f"models/{part_id}/meshes/{part_id}.glb",
            "mesh_stl": f"models/{part_id}/meshes/{part_id}.stl",
            "mesh_obj": f"models/{part_id}/meshes/{part_id}.obj",
            "thumbnail": f"models/part_thumbnails/{part_id}.png",
        })

    write_occluder_sdf(os.path.join(MODELS_DIR, "occluder_box"))
    manifest_path = os.path.join(MODELS_DIR, "parts_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
