# Technical Benchmark Report: NVIDIA FoundationPose vs. MegaPose on an Eye-in-Hand UR10e Workcell

> [!NOTE]
> **Executive Summary**  
> We evaluated **NVIDIA FoundationPose (CVPR 2024)** against **MegaPose (RGB-multi-hypothesis-ICP, CoRL 2022)** on a simulated UR10e eye-in-hand robotic workcell handling **10 real-world industrial CAD parts** across **10 strictly paired runs**. Under both clean and noisy RGB-D depth (4 mm Gaussian + 15% dropout), continuous arm sweeps, >25% partial occlusion, and blind workspace rearrangements, **FoundationPose** delivered **98.0% registration success (2.08 mm trans / 1.79 mm ADD-S)**, **97.9% tracking at 33.0 Hz/part**, and **94.0% clean / 92.0% noisy 6D recovery**. **MegaPose** reached **90.0% success (1.29 mm median error)** on bulky textured switchgear, but dropped to **56.4%** on thin, flat, low-texture parts due to RGB-only depth initialization failures—resulting in **76.9% overall registration** and **72.4% tracking at 11.9 Hz/part**.

---

## What We Built & Why

In flexible industrial robotics, parts constantly change, arrive in arbitrary orientations, and get partially blocked by fixtures or other components. Instead of retraining a vision model for every new part, modern **zero-shot 6D pose estimators** take only a 3D CAD mesh at runtime and estimate each part's 3D position and 3D orientation (6-DoF) live from camera images.

To see how well these models actually hold up in a realistic robotic cell—not just on static benchmark photos—we built a closed-loop **ROS 2 Lyrical + Gazebo Sim 10 + RViz2** workcell featuring a **UR10e** 6-DoF arm, a Robotiq 2F-85 gripper, and a wrist-mounted **RGB-D camera** (640 × 480, 1.2 rad HFOV) looking obliquely down onto a matte workbench. All inference runs on a single **NVIDIA RTX 2070 SUPER (8 GB VRAM)** via a persistent TCP-RPC server so both estimators are tested inside the exact same robot pipeline.

---

## The 10 Industrial Parts

We deliberately populated the workbench with **10 real industrial CAD components** split into two very different geometric families, so we could stress-test both easy and notoriously hard industrial shapes:

![Annotated overview of all 10 industrial CAD parts on the workbench — numbered 1–10 and color-coded by geometric family](media/the_parts_labeled.png)

1. **Thin, Flat, Low-Texture Parts (1–4, Amber):** Uniformly colored mechanical and electronic enclosure parts (8.4–16.4 mm thin). Sitting almost flush with the table and lacking surface texture, they are tough for both depth segmentation and RGB viewpoint estimation.
2. **Bulky, Textured Electrical Switchgear Parts (5–10, Green):** Industrial DIN-rail modules (relays, circuit breakers, contactors, motor starters) up to 45 mm tall with printed labels, terminals, and richer 3D geometry.

| # | Part Name | Family | Size L × W × H (mm) | Key Visual / Geometric Trait |
| :-: | :--- | :--- | :---: | :--- |
| 1 | **Hinge** | Thin / Low-Texture | 136.6 × 35.0 × 10.0 | Narrow, flat dark-matte mechanical hinge |
| 2 | **Hinge Cover** | Thin / Low-Texture | 150.5 × 38.0 × 16.4 | Elongated dark-matte protective cover |
| 3 | **PCB** | Thin / Low-Texture | 127.5 × 115.6 × 12.3 | Flat green circuit board (near-planar) |
| 4 | **PCB Cover** | Thin / Low-Texture | 126.1 × 180.0 × 8.4 | Very thin (8.4 mm) wide yellow cover plate |
| 5 | **9505** | Textured Switchgear | 82.8 × 60.9 × 15.8 | Compact blue textured relay socket |
| 6 | **DPA51** | Textured Switchgear | 83.0 × 67.1 × 17.9 | Light-grey monitoring relay with front markings |
| 7 | **IK60N** | Textured Switchgear | 93.9 × 74.1 × 17.7 | White/grey circuit breaker with toggle & labels |
| 8 | **ITL** | Textured Switchgear | 87.3 × 71.4 × 17.8 | White/grey impulse relay with printed diagram |
| 9 | **LC1D25** | Textured Switchgear | 84.8 × 92.9 × 44.9 | Tall (45 mm) dark-grey industrial contactor |
| 10 | **SIRIUS** | Textured Switchgear | 69.5 × 73.1 × 45.0 | Tall (45 mm) dark motor starter module |

---

## How the Two Models Differ

Neither FoundationPose nor MegaPose has built-in object detection—both rely on an upstream 2D frontend (here, tabletop foreground plane removal producing per-part 2D masks for FoundationPose and tight 2D bounding boxes for MegaPose). Their core architectural differences explain almost everything we observed in the results:

```mermaid
flowchart LR
    subgraph FP["NVIDIA FoundationPose (CVPR 2024)"]
        direction LR
        F1["RGB-D Image + 2D Mask<br/>+ CAD (or ~16 views)"] --> F2["3D Centroid from Depth<br/>+ 252 SO(3) Views"]
        F2 --> F3["Pose Refinement<br/>(5 iters × 252 views,<br/>RGB-D nvdiffrast)"]
        F3 --> F4["Contrastive Scorer<br/>(Ranks all 252 refined<br/>poses jointly)"]
        F4 --> F5["Native RGB-D Tracker<br/>(2 iters/frame, ~33 Hz)"]
    end

    subgraph MP["MegaPose RGB-MH-ICP (CoRL 2022)"]
        direction LR
        M1["RGB Image + 2D BBox<br/>+ CAD Model"] --> M2["RGB CNN Coarse<br/>(5 Pose Hypotheses,<br/>No Depth/Mask)"]
        M2 --> M3["RGB-Only CNN Refiner<br/>(5 iters × 5 hypotheses,<br/>Panda3D Renderer)"]
        M3 --> M4["Coarse Scorer +<br/>Post-hoc ICP Depth<br/>(Registration Only)"]
        M4 --> M5["RGB-Only Refiner Track<br/>(2 iters/frame, ~12 Hz)"]
    end
```

- **NVIDIA FoundationPose (CVPR 2024):**
  1. Uses the **RGB-D depth map inside the 2D mask** to compute the object's initial **3D centroid** directly in camera coordinates.
  2. Places the CAD model at that 3D centroid across **252 uniformly distributed SO(3) viewpoints**.
  3. Runs **5 iterations of RGB-D neural pose refinement** on **every single one of the 252 viewpoints** (rendered on GPU via nvdiffrast).
  4. Feeds all **252 refined hypotheses** into a **Contrastive Transformer Scorer** that compares them jointly and selects the best 6D pose.
  5. For continuous tracking, runs its **native RGB-D tracker** (2 refinement iterations per frame at ~33 Hz/part). It also supports **model-free** operation (~16 reference photos instead of a CAD file).
- **MegaPose (RGB-multi-hypothesis-ICP, CoRL 2022):**
  1. Takes only the **RGB crop inside a 2D bounding box** (no segmentation mask, no depth at initialization) and uses an **RGB CNN coarse model** to propose **5 initial pose hypotheses**.
  2. Runs **5 iterations of RGB-only CNN refinement** (rendered via Panda3D) on each of the 5 hypotheses, scores them, and finishes registration with **post-hoc ICP depth alignment**.
  3. Has **no native RGB-D tracker**—continuous tracking reuses the **RGB-only refiner** (2 iterations/frame at ~12 Hz/part) seeded by robot forward kinematics, and always **requires a 3D CAD model**.

---

## Visual Walkthrough of the 4-Phase Experiment

Both models ran the **exact same 10 paired trials** using identical deterministic random seeds across both pipelines to guarantee strict experimental compatibility—meaning every initial layout, depth noise map, occlusion placement, shuffle, rotation, and centroid offset was identical between FoundationPose and MegaPose. A **round-robin occluder box** blocked **>25% of the camera view** of one part during registration and a different part during recovery—meaning every part was occluded **exactly once in Init and once in Phase 4** across the 10 runs.

```mermaid
flowchart LR
    P1a["Phase 1a: Ideal Reg.<br/>(Clean RGB-D)"] --> P2a["Phase 2a: Ideal Sweep<br/>(Live Tracking)"]
    P2a --> P1b["Phase 1b: Noisy Reg.<br/>(4mm + 15% Dropout)"]
    P1b --> P2b["Phase 2b: Noisy Sweep<br/>(Noisy Tracking)"]
    P2b --> P3["Phase 3: Blind HOME<br/>Shuffle + Rot + White + Occ"]
    P3 --> P4a["Phase 4a: Ideal Re-ID<br/>(Fast 6D Recovery)"]
    P4a --> P4b["Phase 4b: Noisy Re-ID<br/>(Noisy 6D Recovery)"]
```

### Phases 1 & 2: Randomized Registration & Ideal vs. Noisy Sweep Tracking
At the start of each run, all 10 parts are placed at non-overlapping randomized poses with a physical grey occluder box partially blocking one target part (>25%). After clean registration (Phase 1a) and a symmetric midline tracking sweep (Phase 2a), all prior poses are wiped and the system re-registers and tracks from scratch under **4 mm Gaussian depth noise + 15% random depth dropout** (Phases 1b & 2b).

![Gazebo Initial Layout (Phase 1) — Randomized tabletop poses with the grey occluder box blocking >25% of Hinge](media/the_parts_at_reg.png)

![Phase 2a (Ideal Clean Sweep) — FoundationPose tracking all 10/10 parts at 0.6–2.5 mm accuracy on the clean RGB-D PointCloud2](media/ideal_tracked.png)

![Phase 2b (Noisy Depth Sweep) — Live 4mm + 15% dropout PointCloud2 in RViz2; FoundationPose maintains 10/10 NOISY TRACKED (3.3–6.4 mm)](media/noisy_tracked.png)

### Phases 3 & 4: Blind Workspace Shuffle & Fast 6D Pose Recovery
While the arm transits blindly to HOME (tracking paused), the initial occluder is removed, **all 10 parts are shuffled and rotated by ±15–30°**, **1 part is recolored matte white** (testing color invariance), and a new >25% occluder is placed in front of the next round-robin part. Returning to the observation viewpoint, each model's refiner (5 iterations) is seeded from its **last Phase 2 orientation** placed at the segmented **3D blob centroid + a random 1–2 cm XY offset**, testing joint translation alignment and rotation recovery under both clean (Phase 4a) and noisy depth (Phase 4b).

![Gazebo Phase 3 After Shuffle — All 10 parts moved & rotated ±15–30°, PCB Cover recolored matte white, and occluder box moved to 9505](media/parts_afetr_shuffling.png)

![Phase 4a (Ideal Fast 6D Recovery) — FoundationPose recovers 9/10 parts at 0.4–2.4 mm (including white PCB Cover at 1.7 mm and 31%-occluded 9505 at 0.7 mm)](media/ideal_reid.png)

![Phase 4b (Noisy Fast 6D Recovery) — Under 4mm + 15% noisy depth, FoundationPose still recovers 9/10 parts at 0.2–2.7 mm](media/noisy_reid.png)

### Secondary Stress Test: Blind Re-ID (Without CAD-to-Blob Matching)
We also conducted a separate 10-run **Blind Re-ID** experiment where object identities were completely withheld in Phase 4 after 2 swap pairs (4 swapped parts), 2 shifts, a +55° rotation, 1 white recolor, and >25% occlusion. **Both models failed to reach industrial reliability in blind ID matching**, for a fundamental architectural reason: neither FoundationPose nor MegaPose is an object detector or instance classifier—both are pure 6D pose estimators whose local refiners only converge within roughly ±30° rotation and a few centimeters of translation. Under 55° rotations and cross-table swaps without an upstream 2D/3D identifier:
- **FoundationPose's local refiner** could not bridge cross-table swaps or 55° rotations blindly (1.0% blind success), whereas **MegaPose's exhaustive O(N²) coarse scoring** (testing all 10 × 10 blob-to-CAD pairs at ~14 s/scene) achieved 76.7% coarse assignment but still suffered severe pose errors (22–31 mm translation, 53° rotation error, only 57% graspable).
- **Crucial takeaway:** Once an upstream 2D detector/segmenter (such as SAM 2 + CNOS/DINOv2) supplies the CAD-to-blob identity—as in our main Phase 4 protocol—**FoundationPose outperforms MegaPose across every single pose accuracy, rotation, speed, and graspability metric**, proving that identity matching should always be handled by a dedicated 2D/3D frontend rather than brute-force 6D pose search.

**How we score each frame:**  
We measure 3D center error (trans_err), symmetric 3D surface error (ADD-S), and rotation error (rot_err). A pose counts as **Success** if trans_err < 15 mm & ADD-S < 10 mm (otherwise flagged DIVERGED), and **Graspable** (safe for a Robotiq 2F-85 gripper) if trans_err < 10 mm & ADD-S < 6 mm.

---

## Results & Key Findings

### 1. Overall 10-Run Paired Performance

![10-Run Paired Benchmark Accuracy & Geometry Sensitivity](media/fig_benchmark_accuracy.png)

| Phase | Metric | **NVIDIA FoundationPose** | **MegaPose (RGB-MH-ICP)** | Gap |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 1a: Ideal Reg.** | Trans / ADD-S / Rot | **2.08 ± 2.16 mm / 1.79 mm / 12.7°** | 200.16 ± 143.65 mm / 194.21 mm / 54.1° | **FP** ~100× lower err |
| | Success / Graspable | **98.0% / 97.0%** | 76.9% / 67.8% | **FP** +21.1% / +29.2% |
| | Latency (per part) | **3076 ms** | 4697 ms | **FP** 1.53× faster |
| **Phase 1b: Noisy Reg.** | Trans / ADD-S / Rot | **3.40 ± 2.31 mm / 2.54 mm / 11.0°** | 209.22 ± 152.84 mm / 204.24 mm / 51.6° | **FP** only +0.75 mm ADD-S |
| | Success / Graspable | **98.0% / 95.0%** | 82.0% / 74.0% | **FP** +16.0% / +21.0% |
| **Phase 2a: Ideal Track** | Trans / ADD-S / Rot | **3.38 ± 2.12 mm / 2.53 mm / 12.7°** | 173.19 ± 123.59 mm / 166.21 mm / 53.5° | **FP** native RGB-D tracker |
| | Success / Graspable | **97.9% / 96.9%** | 72.4% / 48.5% | **FP** +25.5% / +48.4% |
| | Latency (FPS / part) | **30.3 ms (33.0 Hz)** | 83.8 ms (11.9 Hz) | **FP** 2.76× faster |
| **Phase 2b: Noisy Track** | Trans / ADD-S / Rot | **3.36 ± 2.06 mm / 2.52 mm / 10.8°** | 101.26 ± 65.85 mm / 94.96 mm / 49.8° | **FP** zero noise drift |
| | Success / Graspable | **97.8% / 96.8%** | 73.4% / 49.9% | **FP** +24.4% / +46.9% |
| **Phase 4a: Ideal Re-ID** | Trans / ADD-S / Rot | **5.95 ± 4.07 mm / 3.38 mm / 13.6°** | 10.42 ± 3.53 mm / 7.85 mm / 49.2° | **FP** 3.6× better rot |
| | Success / Graspable / Div. | **94.0% / 94.0% / 6/100** | 82.0% / 60.6% / 18/100 | **FP** 3× fewer diverged |
| | Latency (per part) | **73.1 ms** | 205.4 ms | **FP** 2.81× faster |
| **Phase 4b: Noisy Re-ID** | Trans / ADD-S / Rot | **6.05 ± 3.89 mm / 3.35 mm / 12.6°** | 8.87 ± 3.10 mm / 6.15 mm / 47.0° | **FP** +29.4% graspable |
| | Success / Graspable / Div. | **92.0% / 92.0% / 8/100** | 85.9% / 62.6% / 14/100 | **FP** consistent under noise |

### 2. Why MegaPose's Mean Error Looked So High: Thin vs. Bulky Parts

Splitting Phase 1a by object family makes the failure mode unmistakable—and is directly visible in the live MegaPose capture below:

![MegaPose Live RViz2 & Dashboard — Bulky textured switchgear parts (DPA51, LC1D25, ITL, SIRIUS, IK60N, 9505) track accurately at 3.2–8.4 mm, while thin PCB diverges (>3.2 m), occluded Hinge Cover diverges (121.9 mm), and flat PCB Cover tilts off-plane (30.9 mm ADD-S)](media/shot_megapose_live.png)

| Part Family | **FoundationPose** (mean / median trans · ADD-S · rot · succ) | **MegaPose** (mean / median trans · ADD-S · rot · succ) |
| :--- | :---: | :---: |
| **Textured Switchgear (6 parts, n=60)** | **0.99 / 0.79 mm · 1.07 mm · 9.9° · 100.0%** | 6.04 / 1.29 mm · 3.78 mm · 21.9° · 90.0% |
| **Thin / Low-Texture (4 parts, n=39)** | **3.77 / 1.23 mm · 2.90 mm · 16.8° · 94.9%** | 503.74 / 10.98 mm · 492.04 mm · 104.3° · 56.4% |

- **On bulky textured switchgear**, MegaPose is genuinely capable (1.29 mm median error, 90% success), while FoundationPose hits a perfect **100% success at 0.99 mm mean error**.
- **On thin, flat, low-texture parts**, MegaPose's RGB-only coarse stage frequently misjudges depth Z by **1–3+ meters** (which ICP cannot recover) or tilts flat plates off-plane (as seen on PCB and PCB Cover above), dragging its overall mean error to 200 mm.
- **Proof from Phase 4:** The moment MegaPose is handed a 3D blob centroid seed in Phase 4, its translation error plunges from 200 mm down to 8.9–10.4 mm (82–86% success)—confirming that **RGB-only coarse Z-estimation** is its main bottleneck. Still, its RGB-only refiner struggles to fix ±15–30° yaw rotations (47–49° rot error vs. 12.6–13.6° for FoundationPose).

### 3. Speed, Scalability & Resource Footprint (RTX 2070 SUPER, 8 GB)

![Scalability: Tracking FPS & Initial Registration Time](media/fig_scalability_speed.png)

| Metric | **FoundationPose** | **MegaPose (RGB-MH-ICP)** |
| :--- | :---: | :---: |
| **Cold Startup (10 CADs)** | 19.53 s | **4.27 s** (4.6× faster) |
| **Base / PyTorch Peak / System Peak VRAM** | 243 MB / **2759 MB** / 7710 MB | 262 MB / 3354 MB (+21.5%) / 7774 MB |
| **Registration Scaling O(N) (1 / 4 / 10 parts)** | **3.1 s / 12.3 s / 30.8 s** | 4.7 s / 18.8 s / 47.0 s |
| **Tracking Scaling O(N) (1 / 4 / 10 parts)** | **33.0 Hz / 8.2 Hz / 3.3 Hz** | 11.9 Hz / 3.0 Hz / 1.2 Hz |
| **Phase 4 Recovery Scaling O(N) (1 / 4 / 10 parts)** | **73 ms / 293 ms / 731 ms** | 205 ms / 822 ms / 2054 ms |
| **Blind Re-ID (O(N²), 4 swaps + 55° rot)** | Local refiner fails without prior (1.0%) | Coarse scorer + Hungarian reaches 76.7% Ideal / 79.9% Noisy (~14 s, 22–31 mm, 53° rot — non-graspable) |

> [!TIP]
> **Key Trade-Off:** Both frameworks scale linearly O(N) per object—so while FoundationPose tracks 1 part at 33 Hz, tracking 10 parts at once drops to 3.3 Hz (1.2 Hz for MegaPose). And in the **Blind Re-ID** test (no CAD-to-blob matching), neither model reaches industrial grasping reliability without an upstream 2D/3D identifier.

---

## Practical Conclusions & System Requirements

- **For industrial RGB-D grasping (like our UR10e workcell), NVIDIA FoundationPose is the clear choice:** 95–98% graspability even with 4 mm + 15% depth noise and >25% occlusion, sub-3 mm ADD-S accuracy, 2.8× faster real-time tracking, 21.5% lower PyTorch VRAM, and model-free capability.
- **MegaPose only makes sense** when the 2D detector provides **bounding boxes only** (no masks), objects are **bulky and textured**, and **fast cold startup** (4.3 s) matters more than thin-part robustness or tracking FPS.
- **Clear Necessity of a Dedicated Segmentation Frontend:** Taken together, our main benchmark and Blind Re-ID results make one architectural requirement unmistakable—for **NVIDIA FoundationPose** to operate reliably in unconstrained environment clutter and recover from arbitrary rearrangements, it **must be paired with a robust zero-shot 2D segmentation and identification tool (such as SAM 2 combined with CNOS/DINOv2)** to supply accurate per-part masks and CAD-to-blob identities. Complementing that frontend with pose confidence checking, Active Next-Best-View wrist motion around occluders, and zero-shot stereo depth (FoundationStereo) directly addresses the remaining 2–6% occlusion and thin-part edge cases.
