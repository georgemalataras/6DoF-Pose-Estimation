# Off-the-Shelf CAD-less 6-DoF Grasping Pose Estimation Benchmark

> **54 real-physics UR10e manipulation trials** (Gazebo Harmonic DART + ROS 2 + RViz2) comparing **4 CAD-less 6-DoF grasping models** evaluated **strictly off-the-shelf (Layer-1 Deployment Glue ONLY)** across **2 industrial end-effectors** (`Robotiq 2F-85` parallel jaw & `Robotiq EPick` single-cup vacuum suction) and **9 isolated tabletop parts** (`seed=42`: 3× Tier 1 Industrial, 3× Tier 2 Mechanical, 3× Tier 3 Abstract).

- **Raw Telemetry Dataset:** [`results/benchmark_off_the_shelf_seed42.json`](../results/benchmark_off_the_shelf_seed42.json)
- **Hardware Platform:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM), UR10e + Eye-in-Hand RGB-D (`640×480`), Gazebo Harmonic v10.5 (1 kHz DART physics).
- **Zero-CAD Perception Stack:** `Qwen2.5-VL-3B-Instruct` (4-bit NF4, Set-of-Mark inventory + grounding) + `Meta SAM 3` (`facebook/sam3`, FP16) + One-Time 9-View UR10e FK 360° RGB-D Point Cloud Fusion (**zero FoundationPose** — freeing 533 MB VRAM and eliminating 6D pose hallucinations!).
- **Perception Grounding Accuracy:** **54 / 54 (100.0%)** — zero mis-groundings across all 54 trials.

---

## 1. Experimental Protocol (100% Honest Off-the-Shelf Evaluation)

To guarantee an apples-to-apples comparison of what each model natively produces out of the box, **all custom post-processing overrides were removed**:
- **Layer-1 Deployment Glue ONLY (`_deployment_glue_filter`)**:
  - Official per-model TCP frame alignment (`GraspGen robotiq_2f_140` = `+0.195 m` TCP, `single_suction_cup_30mm` = `0.0 m`; `Contact-GraspNet` Franka Panda = `+0.1034 m` TCP; `D(R, O) Grasp` standalone URDF `tcp_link`).
  - Minimal physical tabletop feasibility filter: overhead hemisphere approach (`T[2,2] < -0.50`), above-table height (`z >= table_z - 5 mm`), on-object proximity (`<= 45 mm`).
  - **ZERO** top-down vertical leveling, **ZERO** XYZ / Z-midpoint overrides, **ZERO** suction patch snapping, **ZERO** Center-of-Mass re-ranking.
- **Native Embodiment Gating**: Models are only evaluated on end-effectors they natively support (`contact_graspnet` and `dro_grasp` are automatically skipped on `suction_1cup`).
- **Strict Real-Physics Pick Verification**:
  - **Robotiq 2F-85**: Closed-loop 6-joint 4-bar synchronized closing (`mu=3.0, minDepth=0.5 mm`) + strict 3D URDF bilateral side-enclosure verifier (`>= 5 mm` vertical immersion above fingertip pad bottom and `<= 3.5 mm` contact against BOTH left & right inner rubber pad faces) against exact concave `*_col.stl` meshes (`<= 2200` triangles).
  - **Robotiq EPick (`suction_1cup`)**: Honest 6-DoF live mesh vacuum seal verifier checking cup-to-surface distance (`< 10 mm`), local flatness (`<= 6 mm`), footprint coverage (`>= 1.2 × r_cup`), and cup-axis-to-surface-normal alignment (`<= 28°`).
  - **Pass Criterion**: Lift `> 8 cm` (`16 cm` commanded) AND hold for `2.0 s` without dropping.

### 9-Part Benchmark Set (`seed=42`, all `<= 84.9 mm` graspable by `Robotiq 2F-85`)
| Tier | Part ID | Category | Approx. Dimensions (mm) |
| :--- | :--- | :--- | :--- |
| **T1 — Industrial** | `part_sirius` | Siemens SIRIUS contactor | `69.5 × 73.1 × 45.0` |
| **T1 — Industrial** | `part_hinge` | Elongated black industrial hinge | `110 × 35 × 18` |
| **T1 — Industrial** | `part_ik60n` | Schneider iK60N circuit breaker | `74.1 × 45 × 68` |
| **T2 — Mechanical** | `t2_u_clamp` | Teal U-shaped stepped clamp | `95 × 50 × 45` |
| **T2 — Mechanical** | `t2_y_manifold` | Purple 3-way Y-pipe manifold | `100 × 95 × 26` |
| **T2 — Mechanical** | `t2_z_crank` | Pink coral Z-shaped stepped block | `105 × 68 × 40` |
| **T3 — Abstract** | `t3_tri_starfish` | Monochrome 3-armed curved starfish | `110 × 105 × 24` |
| **T3 — Abstract** | `t3_twisted_ring` | Monochrome hollow twisted torus ring | `95 × 95 × 22` |
| **T3 — Abstract** | `t3_spiked_spire` | Monochrome slanted pyramid spire | `70 × 70 × 75` |

---

## 2. Master Comparative Scorecard (All 7 Agreed Metrics)

| End-Effector | Model (Off-the-Shelf) | Pick Success % | T1 / T2 / T3 | Valid & IK Cov | Avg Raw→Valid | Warm Infer (Cold) | Peak VRAM (Alloc / Res) | Peak GPU Util | Mean Grasp Tilt | Contact Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`robotiq_2f85`** | **`geometric_multi`** | **7/9 (77.8%)** | **3/3 · 3/3 · 1/3** | 9/9 (100%) | 6.3 → 6.3 | **30 ms** (23 ms) | **0 / 0 MB** | **0%** | `0.0°` | SideEncl `7/9`, Shift `8.7 mm` |
| **`robotiq_2f85`** | **`graspgen`** | **3/9 (33.3%)** | 2/3 · 1/3 · 0/3 | 9/9 (100%) | 200 → 45.1 | **115 ms** (1611 ms) | **198 / 228 MB** | 66% | `29.1°` | SideEncl `2/9`, Shift `10.3 mm` |
| **`robotiq_2f85`** | **`contact_graspnet`** | **3/9 (33.3%)** | 0/3 · 2/3 · 1/3 | 8/9 (88.9%) | 52.4 → 45.9 | 886 ms (951 ms) | 2694 / 3518 MB | 60% | `41.6°` | SideEncl `2/9`, Shift `15.1 mm` |
| **`robotiq_2f85`** | **`dro_grasp`** | **0/9 (0.0%)** | 0/3 · 0/3 · 0/3 | 8/9 (88.9%) | 16 → 6.7 | 2081 ms (3148 ms) | 926 / 1462 MB | 100% | `33.6°` | SideEncl `0/9`, Shift `22.7 mm` |
| **`suction_1cup`** | **`graspgen`** | **6/9 (66.7%)** | **3/3 · 1/3 · 2/3** | 9/9 (100%) | 200 → 57.4 | **195 ms** (1917 ms) | **496 / 510 MB** | 64% | `10.9°` | TrueSeal `6/9`, `d_surf=4.7 mm`, `cup_tilt=14.4°` |
| **`suction_1cup`** | **`geometric_multi`** | **5/9 (55.6%)** | **3/3 · 1/3 · 1/3** | 8/9 (88.9%) | 8.6 → 8.6 | **134 ms** (144 ms) | **0 / 0 MB** | **0%** | `3.5°` | TrueSeal `6/9`, `d_surf=2.3 mm`, `cup_tilt=2.6°` |

> **Notes on Resource Measurements:** `Peak VRAM (Alloc / Res)` reports `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` per model call; `Peak GPU Util` is the peak reading from a 40 ms `nvidia-smi` telemetry sampler during inference. `geometric_multi` runs 100% on CPU (Open3D + SciPy).

---

## 3. Per-Part Results Matrix (`seed=42`, 54/54 Grounded)

| Part ID | Tier | `2F: GraspGen` | `2F: Contact-GraspNet` | `2F: D(R,O) Grasp` | `2F: Geometric` | `Suction: GraspGen` | `Suction: Geometric` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `part_sirius` | T1 | **PICK** (15.9 cm) | FAIL | FAIL | **PICK** (16.0 cm) | **PICK** (16.0 cm) | **PICK** (16.0 cm) |
| `part_hinge` | T1 | **PICK** (16.6 cm) | FAIL | NO_GRASP | **PICK** (16.9 cm) | **PICK** (17.2 cm) | **PICK** (17.1 cm) |
| `part_ik60n` | T1 | FAIL | NO_GRASP | FAIL | **PICK** (16.9 cm) | **PICK** (16.0 cm) | **PICK** (16.2 cm) |
| `t2_u_clamp` | T2 | FAIL | **PICK** (16.7 cm) | FAIL | **PICK** (16.9 cm) | **PICK** (16.0 cm) | **PICK** (16.1 cm) |
| `t2_y_manifold` | T2 | **PICK** (16.0 cm) | FAIL | FAIL | **PICK** (16.5 cm) | FAIL | FAIL |
| `t2_z_crank` | T2 | FAIL | **PICK** (16.8 cm) | FAIL | **PICK** (16.9 cm) | FAIL | FAIL |
| `t3_tri_starfish` | T3 | FAIL | FAIL | FAIL | FAIL | **PICK** (15.8 cm) | **PICK** (16.0 cm) |
| `t3_twisted_ring` | T3 | FAIL | FAIL | FAIL | **PICK** (16.3 cm) | FAIL | FAIL |
| `t3_spiked_spire` | T3 | FAIL | **PICK** (15.9 cm) | FAIL | FAIL | **PICK** (16.0 cm) | NO_GRASP |
| **Total Picked** | — | **3 / 9 (33.3%)** | **3 / 9 (33.3%)** | **0 / 9 (0.0%)** | **7 / 9 (77.8%)** | **6 / 9 (66.7%)** | **5 / 9 (55.6%)** |

---

## 4. Cross-Embodiment Support & Installation / Integration Complexity

| Model | Supported End-Effectors | Input Cloud | Width Prediction | Installation Difficulty | Integration Difficulty | Key Engineering Notes |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **NVIDIA GraspGen** (`graspgen`) | `robotiq_2f85`, `suction_1cup`, `suction_2cup` (via official `robotiq_2f_140` & `single_suction_cup_30mm` checkpoints) | 9-view fused 3D object cloud | No (uses closed-loop stall close) | **Medium** — requires `pointnet2_ops` CUDA compile + HuggingFace checkpoints | **Low–Medium** — clean Python API; requires exact official TCP offset (`+0.195 m` for `2f_140`, Y/Z flip for `suction_30mm`) | Very fast warm inference (`115–195 ms`) & tiny VRAM (`198–510 MB`). Best off-the-shelf neural model overall, and **#1 on `suction_1cup` (66.7%)**. |
| **Contact-GraspNet** (`contact_graspnet`) | `robotiq_2f85` **ONLY** (Franka Panda parallel jaw, 80 mm max width) | Native single-view RGB-D scene cloud | Yes (`width_m`) | **Medium–High** — legacy PointNet++ CUDA ops + PyTorch/NumPy version pinning (`numpy==1.26.4`) | **Medium** — requires `+0.1034 m` Franka gripper-depth TCP transform; shadows `utils` package if inner folder added to `sys.path` | Highest VRAM footprint (`2.69 GB alloc / 3.52 GB res`), slower (`~890 ms`), sensitive to single-view occlusion on dark industrial T1 parts (`0/3` on T1, `3/6` on T2+T3). |
| **D(R, O) Grasp** (`dro_grasp`) | Articulated fingered hands (`robotiq_2f85`, `robotiq_3f`, `leap_5f`) — **no suction** | 9-view fused 3D object cloud (FPS 512 pts) | Yes (from solved hand FK) | **High** — requires `pytorch-kinematics==0.7.4`, `cvxpy==1.5.4`, `cvxpylayers==0.1.6` + custom standalone floating-base URDFs & 512-pt FPS `links_pc` assets | **High** — `B=24` OOM-spikes at 6.6 GB on 8 GB GPU (needs `mb=4` mini-batching → `926/1462 MB`); trained on floating-base dexterous hands (Shadow/Allegro/Barrett) without tabletop collision constraint | Slowest (`~2.1 s`, 100% GPU). Zero-shot transfer from floating-base dexterous hands to a tabletop industrial 2F-85 parallel jaw yielded **0/9** due to low-palm/tilted curled poses colliding with or sitting above tabletop constraints. |
| **Geometric Multi-Embodiment** (`geometric_multi`) | **All 5 EEs** (`2F-85`, `3F`, `5F`, `1-Cup`, `2-Cup`) | 9-view fused 3D object cloud | Yes (exact cross-section width) | **Trivial** — pure `open3d` + `scipy` (no CUDA compile, no weights) | **Low** — analytical PCA / antipodal cross-section & flat-patch normal synthesis directly in world frame | **#1 on `robotiq_2f85` (77.8%)**, **0 MB VRAM**, **0% GPU**, `29–134 ms`. Limited mainly on slanted/curved non-flat T3 geometries (`t3_spiked_spire` suction = `NO_GRASP`). |

---

## 5. Key Scientific & Engineering Takeaways

1. **True 6-DoF Diffusion Shines on Non-Flat Suction (`suction_1cup`)**:
   - **NVIDIA GraspGen** (`single_suction_cup_30mm`) achieved **6/9 (66.7%)**, outperforming `geometric_multi` (**5/9 = 55.6%**) by cleanly solving **`t3_spiked_spire`**: whereas the analytical top-down baseline returned `NO_GRASP` on the sharp pyramid peak, GraspGen natively predicted a **`59.7°` tilted side-face approach** with **`1.9°` normal alignment** (`d_surf = 2.5 mm`) and lifted the spire `16.0 cm`!
2. **Analytical Antipodal Geometry Dominates Tabletop Parallel-Jaw Manipulation (`robotiq_2f85`)**:
   - Off-the-shelf neural models (`GraspGen` 33.3%, `Contact-GraspNet` 33.3%) frequently predict steep `29°–42°` tilted approaches trained on floating-object datasets (ACRONYM / ShapeNet), which cause one jaw tip to contact the tabletop or clip the top surface before bilateral side enclosure occurs.
   - `geometric_multi` exploits the known table plane (`tilt = 0.0°`, exact cross-section width) to reach **7/9 (77.8%)** (`3/3 T1`, `3/3 T2`, `1/3 T3`) in **29 ms** using **0 MB VRAM**.
3. **Zero-Shot Cross-Embodiment Gap of `D(R, O) Grasp` on Industrial Tabletops**:
   - While `D(R, O) Grasp` (`model_3robots_partial.pth`) is an impressive unified distance-matrix representation for floating-base multi-finger dexterous hands, deploying it off-the-shelf onto a **tabletop industrial parallel-jaw gripper** exposes three gaps: (a) no tabletop collision conditioning during `D(R, O)` distance prediction, (b) `cvxpylayers` IK solves low-palm curled poses (`2.1 s`, `100%` GPU), and (c) severe embodiment shift from 3/4/5-finger hands to a 1-DOF 4-bar parallel gripper (`0/9`).
4. **Eliminating FoundationPose Improved Speed, VRAM, and Stability**:
   - Removing FoundationPose freed **533 MB VRAM** and eliminated 6D pose hallucinations completely. Pairing **Set-of-Mark Qwen2.5-VL + SAM 3** with a **one-time 9-view UR10e FK 360° point cloud scan** delivered **54/54 (100.0%) grounding accuracy** and dense multi-view clouds for every grasp model.
5. **Hardware & Control Lessons Learned During Live Physics Evaluation**:
   - Concave quadric-decimated collision meshes (`<= 2200` tris) + realistic rubber pad friction (`mu=3.0, minDepth=0.5 mm`) + unwrapped elbow-up 6-DoF IK with full-arm table-clearance checks eliminated air-gap stops, finger-snag releases, and `±π` wrist-spin collisions across all 54 trials.
