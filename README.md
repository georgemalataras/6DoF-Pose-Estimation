# 6DoF Pose Estimation — UR10e Perception Workcell

Self-contained ROS 2 (Jazzy / Lyrical) 6D object pose estimation, zero-shot segmentation, and vision-language manipulation workcell for the **UR10e + Robotiq 2F-85** eye-in-hand robot in **Gazebo Harmonic**, **MoveIt 2**, and **RViz2**.

The repository progresses from classical CAD-based 3D ICP through multi-object CAD FoundationPose & MegaPose benchmarking, all the way to **completely CAD-less 6D pose estimation (SAM 2.1 + Open3D + FoundationPose Model-Free)** and **natural-language VLM-guided object grounding (`Qwen2.5-VL-3B-Instruct`)**.

---

## Pipeline Evolution & Branches

| Branch | Stage / Milestone | Summary |
| :--- | :--- | :--- |
| `feature/1-icp-pose-estimation-lift` | **ICP Stage 1 (`v1.0.0`)** | Full unfiltered PointCloud2 brute-force coarse search + Point-to-Plane ICP (`red_cube.stl`) + MoveIt 2 pick-and-place. |
| `feature/2-instance-segmentation-icp-lift` | **ICP Stage 2 (`v2.0.0`)** | 2D instance segmentation → 3D pointcloud masking → direct Symmetric Point-to-Plane ICP + MoveIt 2 pick-and-place. |
| `feature/4-foundationpose-multiobject-cad` | **Multi-Object CAD (`v3.1.0`)** | NVIDIA FoundationPose across 6 physical CAD parts in a 2×3 layout with interactive UI & shape-agnostic 3D cross-section grasping. |
| `feature/6-megapose-benchmark` | **Benchmark Suite** | Strictly paired 10-run benchmark comparing **NVIDIA FoundationPose** vs. **MegaPose** across 10 industrial parts (Ideal, Noisy RGB-D, Occlusion, Post-Shuffle Recovery & Blind Re-ID), including full technical reports (`docs/`). |
| `feature/7-cadless-sam2-pose` | **CAD-less Stage 1 (SAM 2.1)** | **Zero-CAD** 6D pose estimation: live FP16 **SAM 2.1** segmentation & tracking + multi-view eye-in-hand RGB-D **Open3D Poisson** 3D reconstruction + **FoundationPose Model-Free** across 3 progressive 8-part test sets, with full-screen desktop UI & RViz2 3D OBB/TF display. |
| `feature/8-vlm-qwen25-cadless-pose` | **CAD-less Stage 2 (Qwen2.5-VL)** | Integrates **`Qwen2.5-VL-3B-Instruct` (4-bit NF4, offline)** on top of Stage 1 for free-form natural-language object selection, semantic scene labeling, dynamic self-healing of split masks, scene pose memory, and an initial human-in-the-loop disambiguation banner for ambiguous prompts. |

---

## CAD-less 6D Pose & VLM Architecture (Stages 1 & 2)

### Stage 1 — CAD-less 6D Pose Estimation (`feature/7-cadless-sam2-pose`)
- **3 Progressive 8-Part Test Sets** (24 parts total, zero CAD models given to perception):
  1. **Test 1:** 8 real industrial parts (RENEE & Masterly).
  2. **Test 2:** 8 unusual non-COCO mechanical geometries with distinct colors & asymmetric profiles.
  3. **Test 3:** 8 purely abstract monochrome procedural shapes.
- **Multi-View Scan & Model-Free 6D Pose:** The UR10e sweeps an overhead hemispherical arc capturing **9 RGB-D views** (`OBSERVE_8` + 7 `SWEEP_ARC` viewpoints + return to `OBSERVE_8`). **SAM 2.1 Tiny (FP16)** streams live 2D masks (~13–18 FPS), **Open3D** fuses the masked multi-view RGB-D pointclouds via Poisson surface reconstruction into an on-the-fly 3D mesh, and **FoundationPose** registers the 6D pose against the reconstructed mesh.
- **Desktop App & RViz2:** Full-screen Tk UI with visual Test Set selector, live SAM 2.1 mask feed, real-time Translation / ADD-S / Graspability metrics, and compact RViz2 `Displays` layout showing green oriented 3D wireframe bounding boxes, TFs, and wrist RGB-D PointCloud2.

### Stage 2 — Vision-Language Integration (`feature/8-vlm-qwen25-cadless-pose`)
- **Semantic Scene Inventory:** Initial SAM 2.1 discovery followed by zoomed-in 4×2 raw RGB contact-sheet reasoning with **`Qwen2.5-VL-3B-Instruct`** (4-bit quantized, ~2.35 GB VRAM, offloaded automatically between calls to fit comfortably on an 8 GB GPU).
- **Natural-Language Grounding:** Accepts free-form user prompts (e.g., *"Pick the green rectangular circuit board"* or *"Pick the three-armed starfish shaped object"*), grounds the target in raw RGB, refines the mask with SAM 2.1, and runs on-demand 9-view reconstruction + FoundationPose registration.
- **Human-in-the-Loop Disambiguation & Scene Memory:** Prompts the operator with `[A]..[F]` candidate buttons when a query matches multiple similar parts (initial prototype, undergoing refinement), self-heals split inventory rows dynamically, and caches registered 6D poses in scene memory so repeat commands execute without re-scanning.

---

## Build & Run

### 1. Build ROS 2 Workspace
```bash
cd /home/lms/ur10e_perception_workcell
source /opt/ros/lyrical/setup.bash   # or /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select ur10e_perception_workcell
source install/setup.bash
```

### 2. Launch CAD-less Stage 1 (SAM 2.1 + FoundationPose Model-Free)
```bash
git checkout feature/7-cadless-sam2-pose
./run_cadless_experiment.sh
```

### 3. Launch CAD-less Stage 2 (Qwen2.5-VL + SAM 2.1 + FoundationPose Model-Free)
```bash
git checkout feature/8-vlm-qwen25-cadless-pose
./run_vlm_cadless.sh
```

### 4. Launch Legacy ICP Workcell (Stages 1–2)
```bash
./run_vision_pick_and_place.sh
```

---

## Key Repository Contents
- [`ur10e_perception_workcell/scripts/cadless_experiment.py`](ur10e_perception_workcell/scripts/cadless_experiment.py) — Stage 1 CAD-less Desktop UI & ROS 2 session node
- [`ur10e_perception_workcell/scripts/vlm_cadless_pick_and_place.py`](ur10e_perception_workcell/scripts/vlm_cadless_pick_and_place.py) — Stage 2 Qwen2.5-VL + SAM 2.1 + CAD-less 6D Pose Desktop UI & ROS 2 node
- [`ur10e_perception_workcell/scripts/cadless_sam2_fp_server.py`](ur10e_perception_workcell/scripts/cadless_sam2_fp_server.py) — Persistent FP16 SAM 2.1 + Open3D Poisson + FoundationPose GPU server
- [`ur10e_perception_workcell/scripts/qwen_vl_server.py`](ur10e_perception_workcell/scripts/qwen_vl_server.py) — Persistent offline 4-bit `Qwen2.5-VL-3B-Instruct` GPU server with dynamic VRAM unloading
- [`ur10e_perception_workcell/config/workcell.rviz`](ur10e_perception_workcell/config/workcell.rviz) — Preconfigured compact RViz2 visualization layout
- [`run_cadless_experiment.sh`](run_cadless_experiment.sh) / [`run_vlm_cadless.sh`](run_vlm_cadless.sh) — One-command launchers
