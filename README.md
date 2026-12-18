# 6DoF Pose Estimation — UR10e Perception Workcell

Self-contained ROS 2 (Jazzy / Lyrical) 6D object pose estimation, zero-shot segmentation, and vision-language manipulation workcell for the **UR10e + Robotiq 2F-85** eye-in-hand robot in **Gazebo Harmonic**, **MoveIt 2**, and **RViz2**.

The repository progresses from classical CAD-based 3D ICP through multi-object CAD FoundationPose & MegaPose benchmarking, to **completely CAD-less 6D pose estimation (SAM 2.1 + Open3D + FoundationPose Model-Free)**, **natural-language VLM-guided object grounding (`Qwen2.5-VL-3B-Instruct`)**, and **end-to-end CAD-less 6-DoF Grasping Pose Estimation & Physical Pick-and-Lift (`Meta SAM 3` + 3 Grasping Models × 5 Open-Source End-Effectors)**.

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
| `feature/9-sam3-grasp-pose` | **Stage 3 — SAM 3 + 6-DoF Grasping** | Upgrades segmentation to **Meta SAM 3 (FP16)** paired with **Qwen2.5-VL** on every command, adds **one-time all-object FoundationPose registration + instant `track_one()` memory**, benchmarks **3 CAD-less 6-DoF grasping models** (`NVIDIA GraspGen`, `Contact-GraspNet`, `Geometric Multi-Embodiment`) across **5 swappable open-source end-effectors** (`robotiq_2f85`, `robotiq_3f`, `leap_5f`, `suction_1cup`, `suction_2cup`) on a deterministic seeded 9-part scene (`6 isolated + 2 stacked + 1 occluded`), and executes real Gazebo DART physics Pick → Lift 16 cm → Hold 2.0 s → Place Back. |
| `feature/10-authentic-open-source-end-effectors` | **Authentic Open-Source Industrial CAD Hardware** | Replaces all prototype primitive end-effectors with **authentic official upstream CAD meshes & articulated URDFs** (`Robotiq 2F-85`, `Robotiq 3-Finger`, `SCHUNK SVH 5-Finger`, `Robotiq EPick 1-Cup`, `OnRobot VGC10 2-Cup`), adopts the **real-lab flange-mounted eye-in-hand camera bracket** (`camera_bracket.stl` at `z=+32 mm`, giving 120–166 mm clearance behind every end-effector tip), enforces **strict sub-limit 4-bar pin-lock synchronization** on Robotiq 2F-85, and hardens Gazebo scene spawning (`verify_and_heal_spawned_parts`). |
| `feature/14-off-the-shelf-grasp-benchmark` | **Off-the-Shelf 4-Model Grasping Benchmark (Zero FoundationPose)** | Strips all custom grasp overrides down to **Layer-1 Deployment Glue ONLY**, integrates **D(R, O) Grasp** (`DRO-Grasp`, 4th model), removes FoundationPose in favor of **One-Time 9-View UR10e FK 360° Cloud Fusion + Set-of-Mark Qwen2.5-VL + SAM 3**, adds live GPU/VRAM telemetry, exact concave `*_col.stl` meshes, unwrapped elbow-up 6-DoF IK safety, and an auto-switching **Wrist → Per-Object Close-Up** UI viewport. |
| `feature/15-3f-2cup-native-benchmark` | **Complete 5-EE × 4-Model 99-Trial Native Benchmark** | Extends the strictly native off-the-shelf benchmark (zero proxies) across **all 5 authentic open-source industrial end-effectors** (`robotiq_2f85`, `suction_1cup`, `robotiq_3f`, `suction_2cup`, `leap_5f` = **99 real-physics trials**, **99/99 = 100% grounding**), fixes `DRO-Grasp` curled pinch-midpoint TCP alignment, disables asymmetric `JointSaturationLimiter` finger jitter, upgrades suction to **8-sector hole-free vacuum sealing**, and adds a **live `/tf` 3D URDF collision-box opposing-finger verifier** for 3F/5F hands. Full report in [`docs/OFF_THE_SHELF_GRASP_BENCHMARK.md`](docs/OFF_THE_SHELF_GRASP_BENCHMARK.md). |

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

### Stage 3 — SAM 3 + 6-DoF Grasping Pose Benchmark & 5 Open-Source End-Effectors (`feature/9-sam3-grasp-pose`)
- **Dual VLM + SAM 3 Grounding on Every Command:** `Qwen2.5-VL-3B-Instruct` grounds the target bounding box semantically, snaps to depth-verified foreground proposals, and `Meta SAM 3` (`facebook/sam3`, FP16 offline) refines the pixel-accurate mask with 3D above-table depth clipping. Dynamic Quick Prompts (`Pick up the <qwen_title>`) populate automatically after scene discovery.
- **One-Time All-Object FoundationPose Registration + Persistent Tracking Memory:** The 1st command runs a single 9-view sweep registering all detected objects into `cadless_sam2_fp_server.py` memory (with an `occluder_box` Voronoi barrier); every subsequent command runs instant `FoundationPose.track_one()` (~60–150 ms, zero re-scanning!).
- **3 CAD-less 6-DoF Grasping Models (`grasp_pose_server.py`, Port 5558):**
  1. **`graspgen`** — NVIDIA GraspGen Diffusion Transformer (`robotiq_2f_140` & `single_suction_cup_30mm` checkpoints)
  2. **`contact_graspnet`** — Contact-GraspNet PyTorch (PointNet++ scene baseline)
  3. **`geometric_multi`** — Open3D/SciPy Geometric Multi-Embodiment synthesizer supporting all 5 grippers natively
  - Deterministic RNG seeding, CoM centroid-proximity ranking, exact wrist camera-bracket collision checking with 180° Z-flip symmetry (`0.0 mm` `occluder_box` shift), and 4-quadrant airtight suction seal validation.
- **5 Swappable Authentic Open-Source Industrial End-Effectors (`gripper_type` launch arg):**
  - `robotiq_2f85` — **Official Robotiq 2F-85** ([`PickNikRobotics/ros2_robotiq_gripper`](https://github.com/PickNikRobotics/ros2_robotiq_gripper), BSD-3-Clause): 6-joint actuated 4-bar parallel linkage with velocity-capped (`<= 0.24 rad/s`) closed-loop micro-stepping & settled pin-lock polish.
  - `robotiq_3f` — **Official Robotiq 3-Finger Adaptive** ([`ros-industrial/robotiq`](https://github.com/ros-industrial/robotiq), BSD-3-Clause): 9-DOF articulated CAD gripper (`3 fingers × 3 phalanges`, `tcp_z=0.210 m`), rotated `+90°` clear of the wrist camera.
  - `leap_5f` — **Official SCHUNK SVH 5-Finger Hand** ([`SCHUNK-SE-Co-KG/schunk_svh_ros_driver`](https://github.com/SCHUNK-SE-Co-KG/schunk_svh_ros_driver), GPL-3.0): 20-DOF articulated anthropomorphic CAD hand (`meshes/end_effectors/schunk_svh/`).
  - `suction_1cup` — **Official Robotiq EPick Vacuum Gripper** ([`PickNikRobotics/ros2_epick_gripper`](https://github.com/PickNikRobotics/ros2_epick_gripper), BSD-3-Clause): `epick_body.stl` + extension stem + 24 mm bellows cup (`tcp_z=0.166 m`) with true-surface Gazebo seal verification.
  - `suction_2cup` — **Official OnRobot VGC10 Dual-Cup Vacuum Gripper** ([`takuya-ki/onrobot`](https://github.com/takuya-ki/onrobot), MIT): `base_link_4cups.stl` + dual `suction_cup_1cup.stl` (`22 mm` cups @ `55 mm` spacing, `tcp_z=0.166 m`) with coplanar dual-cup seal verification.
- **Real-Lab Flange-Mounted Eye-in-Hand Camera Bracket (`meshes/camera_bracket.stl`):** Mounts flush at `tool0` (`wrist_camera_link` at `xyz="0.092 0 0.032"`), keeping the RGB-D sensor **120–166 mm behind every end-effector tip** for collision-free picking across short & tall grippers alike.
- **Live 54-Trial Benchmark Summary (`seed=42`, 6 isolated + 2 stacked + 1 occluded, `results/benchmark_2ee_3models_seed42.json`):**

| Gripper | Grasp Model | Total Pick | Isolated (6) | Stacked (2) | Occluded (1) | Pose↔Pick Agree | Avg Grasp | Max Occluder Shift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `robotiq_2f85` | **`graspgen`** | **7/9 (78%)** | 5/6 | **2/2** | 0/1 | 6/9 (67%) | 330 ms | **0.0 mm** |
| `robotiq_2f85` | **`geometric_multi`** | **6/9 (67%)** | 5/6 | 1/2 | 0/1 | 7/9 (78%) | **28 ms** | **0.0 mm** |
| `robotiq_2f85` | `contact_graspnet` | 2/9 (22%) | 2/6 | 0/2 | 0/1 | 7/9 (78%) | 1059 ms | **0.0 mm** |
| `suction_1cup` | **`geometric_multi`** | **7/9 (78%)** | 5/6 | 1/2 | 1/1 | 6/9 (67%) | **118 ms** | **0.0 mm** |
| `suction_1cup` | **`graspgen`** | **6/9 (67%)** | 4/6 | 1/2 | 1/1 | 5/9 (56%) | 293 ms | **0.0 mm** |
| `suction_1cup` | `contact_graspnet` | 1/9 (11%) | 1/6 | 0/2 | 0/1 | 6/9 (67%) | 971 ms | **0.0 mm** |

> **Pose-Predicted Graspability (`TransErr < 10 mm & ADD-S < 6 mm`) vs. Actual Pick:** Across top models (`GraspGen` + `Geometric`, $N=36$), the criterion achieves **93.8% precision** when predicting `GRASPABLE` (`15/16`), while overall agreement is **66.7%** due to local point-cloud grasp robustness on stacked/occluded parts where global 6D pose error exceeds `10 mm`.

### Stage 4 — Pure Off-the-Shelf 4-Model × 5-EE Grasping Benchmark (`feature/14` & `feature/15`)
- **Pure Layer-1 Deployment Glue ONLY** (zero top-down leveling, zero XYZ/Z overrides, zero suction snapping, zero CoM re-ranking, zero cross-embodiment proxies), **Zero FoundationPose** (One-Time 9-View UR10e FK 360° Cloud Fusion + Set-of-Mark `Qwen2.5-VL` + `SAM 3` achieving **99/99 = 100.0% grounding**), **4 Models** (`NVIDIA GraspGen`, `Contact-GraspNet`, `D(R, O) Grasp`, `Geometric Multi-Embodiment`), strict 3D physics verifiers (8-sector hole-free vacuum seal + live `/tf` 3D URDF collision-box opposing-finger checks), and live `nvidia-smi` + PyTorch VRAM telemetry.
- **Complete 99-Trial Clean Isolated Benchmark across All 5 End-Effectors (`seed=42`, 3×T1 + 3×T2 + 3×T3, `results/benchmark_off_the_shelf_seed42.json` — full report in [`docs/OFF_THE_SHELF_GRASP_BENCHMARK.md`](docs/OFF_THE_SHELF_GRASP_BENCHMARK.md)):**

| End-Effector | Off-the-Shelf Model | Pick % (T1 / T2 / T3) | Valid & IK Cov | Warm Infer | Peak VRAM (Alloc / Res) | Peak GPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `robotiq_2f85` | **`geometric_multi`** | **7/9 (77.8%)** (`3/3 · 3/3 · 1/3`) | 9/9 | **32 ms** | **0 / 0 MB** | **0%** |
| `robotiq_2f85` | **`graspgen`** | **3/9 (33.3%)** (`1/3 · 2/3 · 0/3`) | 9/9 | **130 ms** | **198 / 228 MB** | 66% |
| `robotiq_2f85` | **`contact_graspnet`** | **1/9 (11.1%)** (`0/3 · 1/3 · 0/3`) | 5/9 | 999 ms | 2694 / 3518 MB | 66% |
| `robotiq_2f85` | **`dro_grasp`** | **0/9 (0.0%)** (`0/3 · 0/3 · 0/3`) | 8/9 | 2103 ms | 927 / 1462 MB | 100% |
| `suction_1cup` | **`geometric_multi`** | **7/9 (77.8%)** (`3/3 · 3/3 · 1/3`) | 8/9 | **132 ms** | **0 / 0 MB** | **0%** |
| `suction_1cup` | **`graspgen`** | **4/9 (44.4%)** (`2/3 · 1/3 · 1/3`) | 9/9 | **203 ms** | **496 / 510 MB** | 66% |
| `robotiq_3f` | **`geometric_multi`** | **6/9 (66.7%)** (`3/3 · 2/3 · 1/3`) | 9/9 | **29 ms** | **0 / 0 MB** | **0%** |
| `robotiq_3f` | **`dro_grasp`** | **1/9 (11.1%)** (`0/3 · 0/3 · 1/3`) | 8/9 | 2375 ms | 926 / 1462 MB | 100% |
| `suction_2cup` (VGC10 4-Cup) | **`geometric_multi`** | **5/9 (55.6%)** (`3/3 · 2/3 · 0/3`) | 6/9 | **632 ms** | **0 / 0 MB** | **0%** |
| `leap_5f` | **`geometric_multi`** | **4/9 (44.4%)** (`1/3 · 2/3 · 1/3`) | 9/9 | **26 ms** | **0 / 0 MB** | **0%** |
| `leap_5f` | **`dro_grasp`** | **0/9 (0.0%)** (`0/3 · 0/3 · 0/3`) | 9/9 | 3006 ms | 926 / 1462 MB | 100% |

---

## Build & Run

### 1. Build ROS 2 Workspace
```bash
cd /home/lms/ur10e_perception_workcell
source /opt/ros/lyrical/setup.bash   # or /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select ur10e_perception_workcell
source install/setup.bash
```

### 2. Launch Stage 3 — SAM 3 + Qwen2.5-VL + 6-DoF Grasping Benchmark (5 End-Effectors)
```bash
git checkout feature/9-sam3-grasp-pose
./run_sam3_grasp.sh
```

### 3. Launch CAD-less Stage 1 (SAM 2.1 + FoundationPose Model-Free)
```bash
git checkout feature/7-cadless-sam2-pose
./run_cadless_experiment.sh
```

### 4. Launch CAD-less Stage 2 (Qwen2.5-VL + SAM 2.1 + FoundationPose Model-Free)
```bash
git checkout feature/8-vlm-qwen25-cadless-pose
./run_vlm_cadless.sh
```

### 5. Launch Legacy ICP Workcell (Stages 1–2)
```bash
./run_vision_pick_and_place.sh
```

---

## Key Repository Contents
- [`ur10e_perception_workcell/scripts/sam3_grasp_workcell.py`](ur10e_perception_workcell/scripts/sam3_grasp_workcell.py) — Stage 3 SAM 3 + Qwen2.5-VL + 6-DoF Grasping & 5-Effector Desktop UI & ROS 2 session node
- [`ur10e_perception_workcell/scripts/sam3_server.py`](ur10e_perception_workcell/scripts/sam3_server.py) — Persistent offline FP16 Meta SAM 3 GPU server (Port 5559)
- [`ur10e_perception_workcell/scripts/grasp_pose_server.py`](ur10e_perception_workcell/scripts/grasp_pose_server.py) — Unified 6-DoF Grasp Pose server (GraspGen, Contact-GraspNet, Geometric Multi-Embodiment, Port 5558)
- [`ur10e_perception_workcell/scripts/grasp_geometric_multi.py`](ur10e_perception_workcell/scripts/grasp_geometric_multi.py) — Geometric Multi-Embodiment synthesizer, suction seal & camera-bracket collision validator
- [`ur10e_perception_workcell/scripts/grasp_benchmark_scene.py`](ur10e_perception_workcell/scripts/grasp_benchmark_scene.py) — Deterministic seeded 9-part benchmark generator & exact concave Gazebo spawner
- [`ur10e_perception_workcell/urdf/end_effectors.xacro`](ur10e_perception_workcell/urdf/end_effectors.xacro) — 5 modular open-source end-effector macros (`robotiq_2f85`, `robotiq_3f`, `leap_5f`, `suction_1cup`, `suction_2cup`)
- [`results/benchmark_2ee_3models_seed42.json`](results/benchmark_2ee_3models_seed42.json) — Complete 54-trial live benchmark telemetry (`seed=42`)
- [`ur10e_perception_workcell/scripts/cadless_experiment.py`](ur10e_perception_workcell/scripts/cadless_experiment.py) — Stage 1 CAD-less Desktop UI & ROS 2 session node
- [`ur10e_perception_workcell/scripts/vlm_cadless_pick_and_place.py`](ur10e_perception_workcell/scripts/vlm_cadless_pick_and_place.py) — Stage 2 Qwen2.5-VL + SAM 2.1 + CAD-less 6D Pose Desktop UI & ROS 2 node
- [`ur10e_perception_workcell/scripts/cadless_sam2_fp_server.py`](ur10e_perception_workcell/scripts/cadless_sam2_fp_server.py) — Persistent FP16 SAM 2.1 + Open3D Poisson + FoundationPose GPU server (with object tracking memory)
- [`ur10e_perception_workcell/scripts/qwen_vl_server.py`](ur10e_perception_workcell/scripts/qwen_vl_server.py) — Persistent offline 4-bit `Qwen2.5-VL-3B-Instruct` GPU server with dynamic VRAM unloading
- [`ur10e_perception_workcell/config/workcell.rviz`](ur10e_perception_workcell/config/workcell.rviz) — Preconfigured compact RViz2 visualization layout
- [`run_sam3_grasp.sh`](run_sam3_grasp.sh) / [`run_cadless_experiment.sh`](run_cadless_experiment.sh) / [`run_vlm_cadless.sh`](run_vlm_cadless.sh) — One-command launchers
