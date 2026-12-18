# Off-the-Shelf CAD-less 6-DoF Grasping Pose Estimation Benchmark (All 5 End-Effectors)

> **99 real-physics UR10e manipulation trials** (Gazebo Harmonic DART + ROS 2 + RViz2) comparing **4 CAD-less 6-DoF grasping models** evaluated **strictly off-the-shelf (Layer-1 Deployment Glue ONLY, zero proxy workarounds)** across **all 5 authentic open-source industrial end-effectors** (`Robotiq 2F-85`, `Robotiq EPick 1-Cup`, `Robotiq 3-Finger`, `OnRobot VGC10 4-Cup Dual-Channel`, `SCHUNK SVH 5-Finger`) and **9 isolated tabletop parts** (`seed=42`: 3× Tier 1 Industrial, 3× Tier 2 Mechanical, 3× Tier 3 Abstract).

- **Raw Telemetry Dataset:** [`results/benchmark_off_the_shelf_seed42.json`](../results/benchmark_off_the_shelf_seed42.json)
- **Hardware Platform:** NVIDIA GeForce RTX 2070 SUPER (8 GB VRAM), UR10e + Eye-in-Hand RGB-D (`640×480`), Gazebo Harmonic v10.5 (1 kHz DART physics).
- **Zero-CAD Perception Stack:** `Qwen2.5-VL-3B-Instruct` (4-bit NF4, Set-of-Mark inventory + grounding) + `Meta SAM 3` (`facebook/sam3`, FP16) + One-Time 9-View UR10e FK 360° RGB-D Point Cloud Fusion (**zero FoundationPose** — freeing 533 MB VRAM and eliminating 6D pose hallucinations).
- **Perception Grounding Accuracy:** **99 / 99 (100.0%)** — zero mis-groundings across all 5 end-effectors and all 99 trials.

---

## 1. Experimental Protocol (100% Honest Off-the-Shelf Evaluation)

To guarantee an apples-to-apples comparison of what each model natively produces out of the box, **all custom post-processing overrides and cross-embodiment proxies were removed**:

- **Layer-1 Deployment Glue ONLY (`_deployment_glue_filter`)**:
  - Official per-model TCP frame alignment (`GraspGen robotiq_2f_140` = `+0.195 m`, `single_suction_cup_30mm` = `0.0 m`; `Contact-GraspNet` Franka Panda = `+0.1034 m`; `D(R, O) Grasp` solved curled fingertip pinch midpoint `p_tip_mid_w`).
  - Minimal physical tabletop feasibility filter: overhead hemisphere approach (`T[2,2] < -0.50`), strict **inside-object bounding box** check (eliminating off-object arrows), and tilt-aware **pre-opened jaw tabletop clearance** (preventing tilted fingertips from colliding with the tabletop).
  - **ZERO** top-down vertical leveling, **ZERO** XYZ/Z-midpoint overrides, **ZERO** suction patch snapping, **ZERO** Center-of-Mass re-ranking.
- **Strictly Native Embodiment Gating (11 Native Combinations × 9 Parts = 99 Trials)**:
  - `robotiq_2f85` (4 models): `graspgen`, `contact_graspnet`, `dro_grasp`, `geometric_multi` (36 trials)
  - `suction_1cup` (2 models): `graspgen`, `geometric_multi` (18 trials)
  - `robotiq_3f` (2 models): `dro_grasp`, `geometric_multi` (18 trials)
  - `suction_2cup` (1 model): `geometric_multi` (9 trials)
  - `leap_5f` (2 models): `dro_grasp`, `geometric_multi` (18 trials)
- **Strict Real-Physics Contact & Enclosure Verification (Zero Top-Touch / Screw-Hole False Positives)**:
  - **Robotiq 2F-85**: Synchronized 6-joint 4-bar closing (`enforce_command_limits: false`, `mu=3.0, minDepth=0.5 mm`) + strict 3D URDF bilateral inner-face verifier (`>= 5 mm` vertical immersion above fingertip pad bottom and `<= 3.5 mm` contact against BOTH left & right inner rubber pad faces) against exact concave `*_col.stl` meshes (`<= 2200` tris).
  - **Robotiq 3F & SCHUNK SVH 5F**: Live `/tf` 3D URDF collision-box opposing-finger verifier checking exact OBB surface contact (`<= 4.5 mm`) on BOTH Side A & Side B, anti-podal force-closure normals (`dot(v_A, v_B) <= -0.35`, `>= 110°`), inward pinch alignment (`>= 0.35`), non-top-down angle (`dot(v, -approach) <= 0.65`), solid interior object matter (`>= 10` pts), and `>= 3 mm` vertical side-wall immersion below local top — eliminating 100% of top-touch false positives.
  - **Robotiq EPick (`suction_1cup`) & OnRobot VGC10 (`suction_2cup`)**: Strict 12,000-point live surface mesh vacuum seal verifier requiring **8/8 continuous 360° annular rim sectors**, **17-probe hole-free interior (`<= 3.5 mm`)** (rejecting screw slots such as `part_hinge`), `<= 15°` tilt, `<= 3.8 mm` bellows conformity flatness, and `<= 5.5 mm` contact gap.
  - **Pass Criterion**: Lift `> 8 cm` (`16 cm` commanded) AND hold for `2.0 s` without dropping.

### 9-Part Benchmark Set (`seed=42`, all `<= 84.9 mm` graspable by `Robotiq 2F-85`)
| Tier | Part ID | Category | Approx. Dimensions (mm) |
| :--- | :--- | :--- | :--- |
| **T1 — Industrial** | `part_sirius` | Siemens SIRIUS contactor | `69.5 × 73.1 × 45.0` |
| **T1 — Industrial** | `part_hinge` | Elongated black industrial hinge with screw slot | `136.6 × 35.0 × 10.0` |
| **T1 — Industrial** | `part_ik60n` | Schneider iK60N circuit breaker | `74.1 × 45.0 × 68.0` |
| **T2 — Mechanical** | `t2_u_clamp` | Teal U-shaped stepped clamp | `95.0 × 50.0 × 45.0` |
| **T2 — Mechanical** | `t2_y_manifold` | Purple 3-way Y-pipe manifold | `100.0 × 95.0 × 26.0` |
| **T2 — Mechanical** | `t2_z_crank` | Pink coral Z-shaped stepped block | `105.0 × 68.0 × 40.0` |
| **T3 — Abstract** | `t3_tri_starfish` | Monochrome 3-armed curved starfish | `110.0 × 105.0 × 24.0` |
| **T3 — Abstract** | `t3_twisted_ring` | Monochrome hollow twisted torus ring | `95.0 × 95.0 × 22.0` |
| **T3 — Abstract** | `t3_spiked_spire` | Monochrome slanted pyramid spire | `70.0 × 70.0 × 75.0` |

---

## 2. Master Comparative Scorecard (All 5 End-Effectors × 4 Native Models, 99 Trials)

| End-Effector | Model (Off-the-Shelf) | Pick Success % | T1 / T2 / T3 | Valid & IK Cov | Avg Raw→Valid | Warm Infer (Cold) | Peak VRAM (Alloc / Res) | Peak GPU Util | Mean Grasp Tilt | Contact Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`robotiq_2f85`** | **`geometric_multi`** | **7/9 (77.8%)** | **3/3 · 3/3 · 1/3** | 9/9 (100%) | 6.2 → 6.2 | **32 ms** (22 ms) | **0 / 0 MB** | **0%** | `0.0°` | SideEncl `5/9`, Shift `9.1 mm` |
| **`robotiq_2f85`** | **`graspgen`** | **3/9 (33.3%)** | 1/3 · 2/3 · 0/3 | 9/9 (100%) | 200.0 → 38.8 | **130 ms** (1516 ms) | **198 / 228 MB** | 66% | `19.8°` | SideEncl `3/9`, Shift `9.7 mm` |
| **`robotiq_2f85`** | **`contact_graspnet`** | **1/9 (11.1%)** | 0/3 · 1/3 · 0/3 | 5/9 (55.6%) | 47.2 → 43.2 | 999 ms (1109 ms) | 2694 / 3518 MB | 66% | `34.6°` | SideEncl `0/9`, Shift `11.4 mm` |
| **`robotiq_2f85`** | **`dro_grasp`** | **0/9 (0.0%)** | 0/3 · 0/3 · 0/3 | 8/9 (88.9%) | 16.0 → 3.9 | 2103 ms (2211 ms) | 927 / 1462 MB | 100% | `32.6°` | SideEncl `2/9`, Shift `11.2 mm` |
| **`suction_1cup`** | **`geometric_multi`** | **7/9 (77.8%)** | **3/3 · 3/3 · 1/3** | 8/9 (88.9%) | 8.8 → 8.8 | **132 ms** (155 ms) | **0 / 0 MB** | **0%** | `3.5°` | TrueSeal `7/9`, `d_surf=1.2 mm`, `cup_tilt=1.2°` |
| **`suction_1cup`** | **`graspgen`** | **4/9 (44.4%)** | 2/3 · 1/3 · 1/3 | 9/9 (100%) | 200.0 → 59.1 | **203 ms** (2143 ms) | **496 / 510 MB** | 66% | `10.5°` | TrueSeal `4/9`, `d_surf=3.9 mm`, `cup_tilt=5.8°` |
| **`robotiq_3f`** | **`geometric_multi`** | **6/9 (66.7%)** | **3/3 · 2/3 · 1/3** | 9/9 (100%) | 7.4 → 7.4 | **29 ms** (30 ms) | **0 / 0 MB** | **0%** | `0.0°` | SideEncl `9/9`, Shift `19.2 mm` |
| **`robotiq_3f`** | **`dro_grasp`** | **1/9 (11.1%)** | 0/3 · 0/3 · **1/3** | 8/9 (88.9%) | 16.0 → 3.8 | 2375 ms (3762 ms) | 926 / 1462 MB | 100% | `30.4°` | SideEncl `2/9`, Shift `21.1 mm` |
| **`suction_2cup` (VGC10 4-Cup)** | **`geometric_multi`** | **5/9 (55.6%)** | **3/3 · 2/3 · 0/3** | 6/9 (66.7%) | 4.7 → 4.7 | **632 ms** (791 ms) | **0 / 0 MB** | **0%** | `0.0°` | TrueSeal `5/9`, `d_surf=1.5 mm`, `cup_tilt=3.0°` |
| **`leap_5f`** | **`geometric_multi`** | **4/9 (44.4%)** | 1/3 · 2/3 · 1/3 | 9/9 (100%) | 6.6 → 6.6 | **26 ms** (24 ms) | **0 / 0 MB** | **0%** | `0.0°` | SideEncl `2/9`, Shift `32.5 mm` |
| **`leap_5f`** | **`dro_grasp`** | **0/9 (0.0%)** | 0/3 · 0/3 · 0/3 | 9/9 (100%) | 16.0 → 7.0 | 3006 ms (4264 ms) | 926 / 1462 MB | 100% | `27.4°` | SideEncl `1/9`, Shift `28.8 mm` |

> **Notes on Resource Measurements:** `Peak VRAM (Alloc / Res)` reports `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` per model call; `Peak GPU Util` is the peak reading from a 40 ms `nvidia-smi` telemetry sampler during inference. `geometric_multi` runs 100% on CPU (Open3D + SciPy).

---

## 3. Per-Part Success Matrix (`seed=42`, 99/99 Grounded)

| Part ID | Tier | `2F: GraspGen` | `2F: CGN` | `2F: DRO` | `2F: Geom` | `1Cup: GraspGen` | `1Cup: Geom` | `3F: DRO` | `3F: Geom` | `4Cup: Geom` | `5F: DRO` | `5F: Geom` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `part_sirius` | T1 | **PICK** | FAIL | FAIL | **PICK** | **PICK** | **PICK** | FAIL | **PICK** | **PICK** | FAIL | **PICK** |
| `part_hinge` | T1 | FAIL | FAIL | NO_G | **PICK** | FAIL | **PICK** | NO_G | **PICK** | **PICK** | FAIL | FAIL |
| `part_ik60n` | T1 | FAIL | NO_G | FAIL | **PICK** | **PICK** | **PICK** | FAIL | **PICK** | **PICK** | FAIL | FAIL |
| `t2_u_clamp` | T2 | FAIL | **PICK** | FAIL | **PICK** | FAIL | **PICK** | FAIL | **PICK** | NO_G | FAIL | FAIL |
| `t2_y_manifold` | T2 | **PICK** | FAIL | FAIL | **PICK** | **PICK** | **PICK** | FAIL | **PICK** | **PICK** | FAIL | **PICK** |
| `t2_z_crank` | T2 | **PICK** | FAIL | FAIL | **PICK** | FAIL | **PICK** | FAIL | FAIL | **PICK** | FAIL | **PICK** |
| `t3_tri_starfish` | T3 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `t3_twisted_ring` | T3 | FAIL | NO_G | FAIL | **PICK** | FAIL | **PICK** | FAIL | **PICK** | NO_G | FAIL | **PICK** |
| `t3_spiked_spire` | T3 | FAIL | FAIL | FAIL | FAIL | **PICK** | NO_G | **PICK** | FAIL | NO_G | FAIL | FAIL |
| **Total Picked** | — | **3/9 (33.3%)** | **1/9 (11.1%)** | **0/9 (0.0%)** | **7/9 (77.8%)** | **4/9 (44.4%)** | **7/9 (77.8%)** | **1/9 (11.1%)** | **6/9 (66.7%)** | **5/9 (55.6%)** | **0/9 (0.0%)** | **4/9 (44.4%)** |

---

## 4. Cross-Embodiment Support & Installation / Integration Complexity

| Model | Strictly Native End-Effectors | Input Cloud | Width Prediction | Installation Difficulty | Integration Difficulty | Key Engineering Notes |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **NVIDIA GraspGen** (`graspgen`) | `robotiq_2f85`, `suction_1cup` (official `robotiq_2f_140` & `single_suction_cup_30mm` checkpoints) | 9-view fused 3D object cloud | No (closed-loop stall close) | **Medium** — `pointnet2_ops` CUDA compile + HuggingFace checkpoints | **Low–Medium** — clean Python API; official TCP offsets (`+0.195 m` for `2f_140`, Y/Z flip for `suction_30mm`) | Fastest & lightest neural model (`130–203 ms`, `198–510 MB` VRAM). Best off-the-shelf neural model overall (`3/9` on 2F, `4/9` on 1-cup including true 6-DoF tilted side suction on `t3_spiked_spire`). |
| **Contact-GraspNet** (`contact_graspnet`) | `robotiq_2f85` **ONLY** (Franka Panda parallel jaw, 80 mm max width) | Native single-view RGB-D scene cloud | Yes (`width_m`) | **Medium–High** — legacy PointNet++ CUDA ops + NumPy 1.26 pinning | **Medium** — `+0.1034 m` Franka gripper-depth TCP transform; inner `utils` package shadowing | Highest VRAM (`2.69 GB alloc / 3.52 GB res`), `~1.0 s`, steep tilted grasps (`34.6°` avg) frequently trigger jaw-table clearance rejections (`5/9` cov, `1/9` pick). |
| **D(R, O) Grasp** (`dro_grasp`) | Articulated fingered hands (`robotiq_2f85`, `robotiq_3f`, `leap_5f`) — **no suction** | 9-view fused 3D object cloud (FPS 512 pts) | Yes (from solved hand FK) | **High** — `pytorch-kinematics==0.7.4`, `cvxpy==1.5.4`, `cvxpylayers==0.1.6` + custom floating-base URDFs & 512-pt FPS `links_pc` | **High** — needs `mb=4` mini-batching (`926/1462 MB`), pinch-midpoint TCP frame alignment (`p_tip_mid_w`), no tabletop collision conditioning | Slowest (`2.1–3.0 s`, `100%` GPU). High inside-BB coverage (`8–9/9` across 2F/3F/5F) and uniquely solved `t3_spiked_spire` with `robotiq_3f` (`30.2°` tilted wrap), but floating-base training lacks tabletop clearance for flat parts. |
| **Geometric Multi-Embodiment** (`geometric_multi`) | **All 5 EEs** (`2F-85`, `3F`, `5F`, `1-Cup`, `2-Cup`) | 9-view fused 3D object cloud | Yes (exact cross-section width) | **Trivial** — pure `open3d` + `scipy` (no CUDA compile, no weights) | **Low** — analytical PCA / antipodal cross-section & 8-sector hole-free flat-patch normal synthesis directly in world frame | **#1 on every single EE** (`77.8%` on 2F & 1-Cup, `66.7%` on 3F, `44.4%` on 5F, `11.1%` on 2-Cup), **0 MB VRAM**, **0% GPU**, `26–132 ms`. |

---

## 5. Key Scientific & Engineering Takeaways

1. **Analytical Tabletop Geometry Dominates Structured Industrial Tabletops Across All 5 EEs**:
   - `geometric_multi` topped every embodiment (`77.8%` on `2F-85` & `1-Cup`, `66.7%` on `3F`, `44.4%` on `5F`, `11.1%` on `2-Cup`) in **26–132 ms** with **0 MB VRAM** and **0% GPU**, because explicit tabletop clearance (`tilt ≈ 0°`), exact cross-section pinch width, and 8-sector hole-free vacuum validation directly match physical tabletop constraints.
2. **Off-the-Shelf Neural 6-DoF Models Uniquely Solve Non-Flat Slanted Geometries (`t3_spiked_spire`)**:
   - Where `geometric_multi` failed on the sharp pyramid spire (`t3_spiked_spire`), **two neural models succeeded natively with true 6-DoF tilted approaches**:
     - **`NVIDIA GraspGen` (`suction_1cup`)**: tilted side-face vacuum seal (`d_surf <= 5.5 mm`, `8/8` rim sectors, hole-free) cleanly lifted `t3_spiked_spire`.
     - **`D(R, O) Grasp` (`robotiq_3f`)**: `30.2°` tilted 3-finger enveloping wrap passed our strict 3D Live-TF verifier (`r3f_finger_middle_link_3 + r3f_finger_1_link_3`, `sep=82 mm`, `opp=-0.89`, `imm=True`) and lifted `t3_spiked_spire` cleanly (`shift=4.1 mm`)!
3. **Strict Physics Verification Eliminates Sim-to-Real False Positives**:
   - Tightening `suction_1cup` to **8/8 continuous rim sectors + 17-probe hole-free interior (`<= 3.5 mm`) + `<= 15°` tilt** correctly rejected `GraspGen`'s screw-slot grasp on `part_hinge` (dropping `GraspGen` from an inflated `6/9` to an honest `4/9`) while `geometric_multi`'s hole-free validator placed the cup on the solid flat leaf (`7/9`).
   - Upgrading `robotiq_3f` & `leap_5f` to the **live `/tf` 3D URDF collision-box opposing-finger verifier** caught 100% of top-touch presses (e.g., `svh_c + svh_q` resting on top of `t2_z_crank` with `opp=+0.94, top=(0.91, 0.88), imm=False`) while verifying genuine bilateral grasps.
4. **Physical Embodiment Bottlenecks Explained by Geometry**:
   - **`suction_2cup` — OnRobot VGC10 4-Cup Dual-Channel (`5/9 = 55.6%`)**: Replacing the legacy 55 mm dual-cup bar with the authentic **4×16 mm @ 35.6 mm `2×2` OnRobot VGC10** (`base_link_4cups.stl` + 4× `suction_cup_4cups.stl`, `tcp_z=0.118 m`) with real dual-channel sealing (`4/4` or collision-free Channel A/B `2/2`) boosted pick rate from `1/9` to **`5/9` (`3/3 T1`, `2/3 T2`)**!
   - **`leap_5f` (`4/9` Geometric, `0/9` DRO)**: High mechanical footprint (`20-DOF` anthropomorphic hand) causes higher pre-lift object shift (`32.5 mm`) and tighter tabletop clearance on thin/small parts (`part_hinge`, `t3_tri_starfish`), whereas `D(R, O) Grasp` achieves `9/9` valid inside-BB coverage but requires full per-joint 20-DOF replay + tabletop collision conditioning to convert poses into stable picks.
5. **100% Reliable Zero-CAD Perception & Control Stack**:
   - **99 / 99 (100.0%)** grounding accuracy across all 5 end-effectors with zero FoundationPose, zero `out_of_limits_errors` (`enforce_command_limits: false`), realistic silicone friction (`mu=3.0, minDepth=0.5 mm`), unwrapped elbow-up 6-DoF IK, and clean process-group shutdown between sessions.
