#!/usr/bin/env python3
"""
Build the 10-Slide Widescreen PowerPoint Presentation:
  Off-the-Shelf CAD-less 6-DoF Grasping Benchmark (UR10e, 5 End-Effectors x 4 Models, 99 Trials)
Generates 3 high-DPI matplotlib charts from results/benchmark_off_the_shelf_seed42.json
and assembles docs/presentation/UR10e_OffTheShelf_Grasp_Benchmark.pptx.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

REPO = "/home/lms/ur10e_perception_workcell"
RESULTS_JSON = os.path.join(REPO, "results/benchmark_off_the_shelf_seed42.json")
PRES_DIR = os.path.join(REPO, "docs/presentation")
ASSETS = os.path.join(PRES_DIR, "assets")
CHARTS = os.path.join(ASSETS, "charts")
OUT_PPTX = os.path.join(PRES_DIR, "UR10e_OffTheShelf_Grasp_Benchmark.pptx")

os.makedirs(CHARTS, exist_ok=True)

# Modern Robotics Executive Color Palette
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)       # Deep Slate Navy
C_NAVY2 = RGBColor(0x1E, 0x29, 0x3B)      # Elevated Slate
C_BG = RGBColor(0xF8, 0xFA, 0xFC)         # Crisp Off-White
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TEXT = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_CYAN = RGBColor(0x02, 0x84, 0xC7)       # Primary Robotics Blue
C_CYAN_LT = RGBColor(0x38, 0xBD, 0xF8)    # Highlight Cyan (on dark)
C_EMERALD = RGBColor(0x05, 0x96, 0x69)    # Success Emerald
C_AMBER = RGBColor(0xD9, 0x77, 0x06)      # Amber Accent
C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)     # Purple Accent
C_ICE = RGBColor(0xEF, 0xF6, 0xFF)        # Soft Blue Tint
C_MINT = RGBColor(0xEC, 0xFD, 0xF5)       # Soft Mint Tint
C_SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB) # Soft Amber Tint

FONT = "DejaVu Sans"

MODEL_COLORS_HEX = {
    "geometric_multi": "#059669",  # Emerald
    "graspgen":        "#0284C7",  # Robotics Blue
    "contact_graspnet":"#D97706",  # Amber
    "dro_grasp":       "#7C3AED",  # Violet
}
MODEL_LABELS = {
    "geometric_multi":  "Geometric Multi",
    "graspgen":         "NVIDIA GraspGen",
    "contact_graspnet": "Contact-GraspNet",
    "dro_grasp":        "D(R, O) Grasp",
}
EE_ORDER = ["robotiq_2f85", "suction_1cup", "robotiq_3f", "suction_2cup", "leap_5f"]
EE_LABELS = {
    "robotiq_2f85": "Robotiq\n2F-85",
    "suction_1cup": "Robotiq\nEPick 1-Cup",
    "robotiq_3f":   "Robotiq\n3-Finger",
    "suction_2cup": "OnRobot\nVGC10 4-Cup",
    "leap_5f":      "SCHUNK\nSVH 5F",
}
PARTS = [
    ("part_sirius",     "T1: SIRIUS Contactor"),
    ("part_hinge",      "T1: Industrial Hinge"),
    ("part_ik60n",      "T1: iK60N Breaker"),
    ("t2_u_clamp",      "T2: U-Clamp"),
    ("t2_y_manifold",   "T2: Y-Manifold"),
    ("t2_z_crank",      "T2: Z-Crank"),
    ("t3_tri_starfish", "T3: Tri-Starfish"),
    ("t3_twisted_ring", "T3: Twisted Ring"),
    ("t3_spiked_spire", "T3: Spiked Spire"),
]


def generate_charts(records):
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9

    # ------------------------------------------------------------------
    # CHART 1: Grouped Bar Chart — Pick Success % by End-Effector x Model
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    models_order = ["geometric_multi", "graspgen", "contact_graspnet", "dro_grasp"]
    x_centers = np.arange(len(EE_ORDER))
    bar_w = 0.19

    for ee_i, ee in enumerate(EE_ORDER):
        active_m = [m for m in models_order if any(r["gripper"] == ee and r["model"] == m for r in records)]
        n_m = len(active_m)
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (bar_w + 0.02)
        for m, off in zip(active_m, offsets):
            sub = [r for r in records if r["gripper"] == ee and r["model"] == m]
            pk = sum(1 for r in sub if r["actual_pick_ok"])
            pct = 100.0 * pk / len(sub)
            rect = ax.bar(
                ee_i + off, pct, width=bar_w, color=MODEL_COLORS_HEX[m],
                edgecolor="#FFFFFF", linewidth=1.0, zorder=3,
            )
            lbl = f"{pk}/9" if pk > 0 else "0/9"
            ax.text(
                ee_i + off, pct + 2.2, lbl, ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#0F172A",
            )

    ax.set_xticks(x_centers)
    ax.set_xticklabels([EE_LABELS[e] for e in EE_ORDER], fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Physical Pick & Hold Success (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Native Off-the-Shelf Pick Success Rate (99 Real-Physics Trials)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)

    handles = [mpatches.Patch(color=MODEL_COLORS_HEX[m], label=MODEL_LABELS[m]) for m in models_order]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, ncol=2)
    plt.tight_layout()
    p1 = os.path.join(CHARTS, "chart_pick_bars.png")
    plt.savefig(p1, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # ------------------------------------------------------------------
    # CHART 2: Per-Part 9 x 11 Outcome Heatmap
    # ------------------------------------------------------------------
    combos = []
    for ee in EE_ORDER:
        for m in ["geometric_multi", "graspgen", "contact_graspnet", "dro_grasp"]:
            if any(r["gripper"] == ee and r["model"] == m for r in records):
                combos.append((ee, m))

    short_ee = {"robotiq_2f85": "2F", "suction_1cup": "1Cup", "robotiq_3f": "3F", "suction_2cup": "4Cup", "leap_5f": "5F"}
    short_m = {"geometric_multi": "Geom", "graspgen": "GraspG", "contact_graspnet": "CGN", "dro_grasp": "DRO"}

    mat = np.zeros((len(PARTS), len(combos)), dtype=int)
    for i, (pid, _) in enumerate(PARTS):
        for j, (ee, m) in enumerate(combos):
            r = [x for x in records if x["gripper"] == ee and x["model"] == m and x["part_id"] == pid][0]
            if r["actual_pick_ok"]:
                mat[i, j] = 2  # PICK
            elif r["valid_grasps_count"] == 0:
                mat[i, j] = 0  # NO_GRASP
            else:
                mat[i, j] = 1  # FAIL

    fig, ax = plt.subplots(figsize=(6.4, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    color_map = {2: "#10B981", 1: "#FCA5A5", 0: "#E2E8F0"}
    text_map = {2: "✓", 1: "✗", 0: "—"}
    txt_col = {2: "#FFFFFF", 1: "#991B1B", 0: "#64748B"}

    for i in range(len(PARTS)):
        for j in range(len(combos)):
            v = mat[i, j]
            rect = plt.Rectangle((j, len(PARTS) - 1 - i), 0.92, 0.86, facecolor=color_map[v], edgecolor="#FFFFFF", linewidth=1.2)
            ax.add_patch(rect)
            ax.text(j + 0.46, len(PARTS) - 1 - i + 0.43, text_map[v], ha="center", va="center", fontsize=10, fontweight="bold", color=txt_col[v])

    ax.set_xlim(-0.05, len(combos) + 0.05)
    ax.set_ylim(-0.08, len(PARTS) + 0.05)
    ax.set_xticks(np.arange(len(combos)) + 0.46)
    ax.set_xticklabels([f"{short_ee[e]}\n{short_m[m]}" for e, m in combos], fontsize=7.6, fontweight="bold", color="#0F172A")
    ax.set_yticks(np.arange(len(PARTS)) + 0.43)
    ax.set_yticklabels([lbl for _, lbl in reversed(PARTS)], fontsize=8.3, fontweight="bold", color="#0F172A")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Per-Part Matrix (✓ Pick | ✗ Fail | — No Grasp)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    plt.tight_layout()
    p2 = os.path.join(CHARTS, "chart_part_heatmap.png")
    plt.savefig(p2, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # ------------------------------------------------------------------
    # CHART 3: Compute Efficiency — Warm Latency (log ms) vs Pick Success % (size = Peak VRAM)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ee_short = {"robotiq_2f85": "2F-85", "suction_1cup": "1-Cup", "robotiq_3f": "3F", "suction_2cup": "4-Cup", "leap_5f": "5F"}
    label_offsets = {
        ("robotiq_2f85", "geometric_multi"):  (10, 8),
        ("suction_1cup", "geometric_multi"):  (10, 6),
        ("robotiq_3f",   "geometric_multi"):  (10, -10),
        ("leap_5f",      "geometric_multi"):  (10, 4),
        ("suction_2cup", "geometric_multi"):  (12, 8),
        ("robotiq_2f85", "graspgen"):         (12, 8),
        ("suction_1cup", "graspgen"):         (12, 8),
        ("robotiq_2f85", "contact_graspnet"): (-70, 28),
        ("robotiq_2f85", "dro_grasp"):        (-46, -26),
        ("robotiq_3f",   "dro_grasp"):        (-44, 24),
        ("leap_5f",      "dro_grasp"):        (16, 16),
    }

    for ee, m in combos:
        sub = [r for r in records if r["gripper"] == ee and r["model"] == m]
        pk = sum(1 for r in sub if r["actual_pick_ok"])
        pct = 100.0 * pk / len(sub)
        ms_list = [r["inference_ms"] for r in sub if r["inference_ms"] > 0]
        warm_ms = float(np.mean(ms_list[1:])) if len(ms_list) > 1 else (ms_list[0] if ms_list else 30.0)
        vram_res = max(r["peak_vram_res_mb"] for r in sub)
        size = 110 + (vram_res / 3518.0) * 850.0
        ax.scatter(
            warm_ms, pct, s=size, color=MODEL_COLORS_HEX[m], alpha=0.82,
            edgecolors="#0F172A", linewidths=1.1, zorder=4,
        )
        dx, dy = label_offsets.get((ee, m), (10, 6))
        vtxt = "0 MB" if vram_res < 1 else f"{vram_res/1024:.2f} GB" if vram_res >= 1000 else f"{vram_res:.0f} MB"
        ax.annotate(
            f"{ee_short[ee]} ({vtxt})",
            xy=(warm_ms, pct), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.8, fontweight="bold", color="#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7) if abs(dx) > 25 or abs(dy) > 12 else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(18, 6800)
    ax.set_ylim(-14, 92)
    ax.set_xticks([25, 50, 100, 200, 500, 1000, 2000, 4000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Warm Inference Latency (ms, log scale)  —  Faster ←", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Pick Success Rate (%)  —  Better ↑", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.grid(True, which="major", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Speed vs. Accuracy vs. Peak VRAM (Bubble Size = Reserved VRAM)", fontsize=11.0, fontweight="bold", color="#0F172A", pad=12)

    handles = [mpatches.Patch(color=MODEL_COLORS_HEX[m], label=MODEL_LABELS[m]) for m in ["geometric_multi", "graspgen", "contact_graspnet", "dro_grasp"]]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2)
    plt.tight_layout()
    p3 = os.path.join(CHARTS, "chart_efficiency.png")
    plt.savefig(p3, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    return p1, p2, p3


# ======================================================================
# PowerPoint Helper Functions (Zero Distortion, Clean Card Layout)
# ======================================================================
def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color=None, line_color=None, line_pt=1.0, rounded=False):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.04
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def add_text(slide, x, y, w, h, text, size=14, bold=False, color=C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=12.5, color=C_TEXT, space_after=6):
    """items = list of (bold_prefix, regular_text) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (btxt, rtxt) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        r0 = p.add_run()
        r0.text = "▸ "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = C_CYAN
        if btxt:
            r1 = p.add_run()
            r1.text = btxt
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = color
        if rtxt:
            r2 = p.add_run()
            r2.text = rtxt
            r2.font.name = FONT
            r2.font.size = Pt(size)
            r2.font.bold = False
            r2.font.color.rgb = C_MUTED if btxt else color
    return tb


def fit_picture(slide, img_path, x, y, max_w, max_h, border_color=None):
    """Insert image preserving exact aspect ratio, centered inside (x, y, max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ar = iw / float(ih)
    box_ar = max_w / float(max_h)
    if ar >= box_ar:
        w = max_w
        h = max_w / ar
    else:
        h = max_h
        w = max_h * ar
    px = x + (max_w - w) * 0.5
    py = y + (max_h - h) * 0.5
    if border_color is not None:
        add_rect(slide, px - 0.03, py - 0.03, w + 0.06, h + 0.06, fill_color=C_WHITE, line_color=border_color, line_pt=1.0)
    return slide.shapes.add_picture(img_path, Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def add_header(slide, title, subtitle, slide_num, total=10):
    # Top slim accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, fill_color=C_CYAN)
    add_text(slide, 0.55, 0.22, 11.2, 0.45, title, size=22, bold=True, color=C_NAVY)
    add_text(slide, 0.55, 0.67, 11.6, 0.30, subtitle, size=11.5, bold=False, color=C_MUTED)
    add_rect(slide, 0.55, 1.02, 12.23, 0.015, fill_color=C_BORDER)
    # Footer
    add_text(slide, 0.55, 7.12, 9.5, 0.28, "UR10e CAD-less 6-DoF Grasping Benchmark  •  SAM 3 + Qwen2.5-VL + 4 Off-the-Shelf Models × 5 End-Effectors", size=8.5, color=C_MUTED)
    add_text(slide, 11.5, 7.12, 1.28, 0.28, f"{slide_num} / {total}", size=9.0, bold=True, color=C_CYAN, align=PP_ALIGN.RIGHT)


def build_deck():
    records = json.load(open(RESULTS_JSON))
    p_bars, p_heat, p_eff = generate_charts(records)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # SLIDE 1 — TITLE HERO (DARK NAVY)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 13.333, 0.10, fill_color=C_CYAN_LT)
    add_rect(s1, 0.65, 1.10, 0.95, 0.07, fill_color=C_CYAN_LT)

    add_text(s1, 0.65, 1.32, 7.2, 0.35, "UR10e PERCEPTION & MANIPULATION WORKCELL", size=12, bold=True, color=C_CYAN_LT)
    add_text(s1, 0.65, 1.72, 7.4, 1.55, "Off-the-Shelf CAD-less\n6-DoF Grasping Benchmark", size=36, bold=True, color=C_WHITE)
    add_text(
        s1, 0.65, 3.38, 7.1, 1.05,
        "A strictly native, real-physics evaluation of 4 CAD-less 6-DoF grasping models across 5 authentic open-source industrial end-effectors in ROS 2 + Gazebo Harmonic.",
        size=14, color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    # Hero right card: Tilted 6-DoF Spire Suction Screenshot
    add_rect(s1, 8.15, 1.05, 4.65, 4.15, fill_color=C_NAVY2, line_color=C_CYAN_LT, line_pt=1.5, rounded=True)
    fit_picture(s1, os.path.join(ASSETS, "user/spire_tilted_suction.png"), 8.32, 1.22, 4.31, 3.30)
    add_text(
        s1, 8.32, 4.60, 4.31, 0.50,
        "True 6-DoF tilted side-face suction (GraspGen + Robotiq EPick)\non monochrome slanted pyramid (t3_spiked_spire)",
        size=9.5, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER,
    )

    # Bottom 4 KPI Cards
    kpis = [
        ("99 Trials", "Real 1 kHz DART Physics"),
        ("5 End-Effectors", "2F · 3F · 5F · 1-Cup · 4-Cup"),
        ("4 Grasp Models", "100% Off-the-Shelf Native"),
        ("99 / 99 (100%)", "Zero-CAD Grounding Accuracy"),
    ]
    for idx, (val, sub) in enumerate(kpis):
        kx = 0.65 + idx * 3.07
        add_rect(s1, kx, 5.65, 2.86, 1.18, fill_color=C_NAVY2, line_color=RGBColor(0x33, 0x41, 0x55), line_pt=1.0, rounded=True)
        add_text(s1, kx + 0.15, 5.80, 2.56, 0.48, val, size=20, bold=True, color=C_CYAN_LT)
        add_text(s1, kx + 0.15, 6.32, 2.56, 0.36, sub, size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1))

    # ==================================================================
    # SLIDE 2 — END-TO-END PIPELINE & 9-VIEW SCANNING
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2, C_BG)
    add_header(s2, "Zero-CAD Perception & 9-View 3D Scanning Pipeline", "Eliminating CAD models and FoundationPose via Set-of-Mark VLM + SAM 3 + multi-view FK point cloud fusion", 2)

    # 5-step pipeline flow bar
    steps = [
        ("1. VLM Grounding", "Qwen2.5-VL-3B (4-bit)\nSet-of-Mark naming"),
        ("2. Segmentation", "Meta SAM 3 (FP16)\nPixel mask + depth clip"),
        ("3. 9-View FK Scan", "One-time UR10e arc\n360° 3D point cloud"),
        ("4. Grasp Model", "4 Off-the-Shelf Models\nLayer-1 glue only"),
        ("5. Real Execution", "Unwrapped 6-DoF IK\nPick → Lift 16 cm → Hold"),
    ]
    for i, (st_t, st_s) in enumerate(steps):
        sx = 0.55 + i * 2.48
        add_rect(s2, sx, 1.18, 2.26, 0.88, fill_color=C_WHITE, line_color=C_CYAN if i == 2 else C_BORDER, line_pt=1.8 if i == 2 else 1.0, rounded=True)
        add_text(s2, sx + 0.10, 1.24, 2.06, 0.28, st_t, size=10.5, bold=True, color=C_CYAN if i == 2 else C_NAVY, align=PP_ALIGN.CENTER)
        add_text(s2, sx + 0.08, 1.52, 2.10, 0.48, st_s, size=8.8, color=C_MUTED, align=PP_ALIGN.CENTER)
        if i < 4:
            add_text(s2, sx + 2.24, 1.42, 0.26, 0.38, "→", size=16, bold=True, color=C_CYAN, align=PP_ALIGN.CENTER)

    # Left technical summary card
    add_rect(s2, 0.55, 2.28, 4.75, 4.62, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    add_text(s2, 0.78, 2.45, 4.3, 0.35, "Key Architectural Choices", size=14, bold=True, color=C_NAVY)
    add_bullets(s2, 0.78, 2.90, 4.30, 3.85, [
        ("Zero FoundationPose: ", "Removed 6D mesh-pose estimation, freeing 533 MB VRAM and eliminating 6D pose hallucinations."),
        ("One-Time 9-View Scan: ", "On the 1st command, UR10e sweeps an overhead hemispherical arc fusing 9 calibrated RGB-D frames into dense 360° clouds for every object."),
        ("Dynamic Re-Use: ", "Subsequent commands reuse the cached multi-view point clouds — zero redundant scanning."),
        ("Fair Layer-1 Glue Only: ", "No custom top-down leveling, CoM overrides, or cross-embodiment proxies — only official TCP alignment and tabletop feasibility checks."),
        ("Strict Verification: ", "8-sector hole-free vacuum sealing + live /tf 3D URDF collision-box opposing-finger verification."),
    ], size=11.0, space_after=8)

    # Right screenshot: 9-View Scan
    add_rect(s2, 5.52, 2.28, 7.26, 4.62, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    fit_picture(s2, os.path.join(ASSETS, "user/ui_9view_scan.png"), 5.66, 2.42, 6.98, 3.98)
    add_text(s2, 5.66, 6.48, 6.98, 0.32, "Live Desktop UI during One-Time 9-View 3D Cloud Scan (View 2/9 on obj_5 U-Clamp)", size=9.8, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # ==================================================================
    # SLIDE 3 — TARGET DETECTION, MASK & 6-DOF GRASP POSE
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3, C_BG)
    add_header(s3, "Scene Grounding, SAM 3 Masking & 6-DoF Pose Estimation", "Natural-language prompt → pixel-accurate mask + bounding box → 6-DoF approach vector & contact point", 3)

    # Left card: Inventory SAM 3 + Qwen
    add_rect(s3, 0.55, 1.22, 6.02, 4.78, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    fit_picture(s3, os.path.join(ASSETS, "user/ui_inventory_sam3.png"), 0.68, 1.36, 5.76, 3.72)
    add_text(s3, 0.72, 5.16, 5.68, 0.30, "1. Initial Scene Discovery (SAM 3 + Qwen2.5-VL)", size=12, bold=True, color=C_NAVY)
    add_text(s3, 0.72, 5.46, 5.68, 0.48, "Tabletop foreground proposals segmented by SAM 3 (FP16) and named via Qwen2.5-VL-3B into Quick Prompts — 99/99 (100%) grounding accuracy.", size=10.2, color=C_MUTED)

    # Right card: Mask + Arrow
    add_rect(s3, 6.76, 1.22, 6.02, 4.78, fill_color=C_WHITE, line_color=C_CYAN, line_pt=1.4, rounded=True)
    fit_picture(s3, os.path.join(ASSETS, "user/ui_mask_arrow.png"), 6.89, 1.36, 5.76, 3.72)
    add_text(s3, 6.93, 5.16, 5.68, 0.30, "2. Predicted 6-DoF Grasp Pose & Contact Overlay", size=12, bold=True, color=C_CYAN)
    add_text(s3, 6.93, 5.46, 5.68, 0.48, "Live SAM 3 target mask + red BBox + cyan 6-DoF approach arrow & green pinch point (GraspGen: 49/200 valid, score=0.91, tilt=1°, collision-free).", size=10.2, color=C_MUTED)

    # Bottom highlight strip
    add_rect(s3, 0.55, 6.18, 12.23, 0.78, fill_color=C_ICE, line_color=C_CYAN, line_pt=1.0, rounded=True)
    add_text(
        s3, 0.78, 6.32, 11.78, 0.50,
        "Deployment Glue Filter: Every candidate pose must satisfy (1) overhead hemisphere approach, (2) contact point strictly inside the 3D object bounding box, (3) tilt-aware pre-opened jaw tabletop clearance, and (4) unwrapped elbow-up UR10e 6-DoF IK safety.",
        size=10.5, bold=True, color=C_NAVY,
    )

    # ==================================================================
    # SLIDE 4 — LIVE UI DEMO & AUTO-SWITCHING CAMERA POV (VIDEO)
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4, C_BG)
    add_header(s4, "Live Execution & Auto-Switching Camera POV (UI Demo)", "Dynamic viewport transition from Eye-in-Hand Wrist Camera to Side-Diagonal Close-Up upon valid grasp detection", 4)

    # Video frame (16:9 native embedded MP4)
    add_rect(s4, 0.55, 1.25, 8.58, 5.15, fill_color=C_NAVY, line_color=C_CYAN, line_pt=1.5, rounded=True)
    vid_path = os.path.join(ASSETS, "user/ui_pov_demo.mp4")
    poster_path = os.path.join(ASSETS, "video_poster.png")
    s4.shapes.add_movie(
        vid_path, Inches(0.70), Inches(1.40), width=Inches(8.28), height=Inches(4.66),
        poster_frame_image=poster_path, mime_type="video/mp4",
    )
    add_text(s4, 0.70, 6.08, 8.28, 0.28, "▶ Click video to play live recording (29 s, 1080p) — GraspGen + Robotiq EPick on part_ik60n", size=9.5, bold=True, color=C_CYAN_LT, align=PP_ALIGN.CENTER)

    # Right POV state machine explanation
    add_rect(s4, 9.35, 1.25, 3.43, 5.15, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    add_text(s4, 9.55, 1.42, 3.05, 0.35, "Dynamic POV Workflow", size=13.5, bold=True, color=C_NAVY)

    pov_steps = [
        ("Phase 1 · Wrist Camera (15 Hz)", "Live eye-in-hand feed monitors the workspace until SAM 3 mask, red BBox, and cyan 6-DoF grasp arrow are displayed.", C_ICE, C_CYAN),
        ("Phase 2 · Per-Object Close-Up", "Once a valid IK pose is selected, Gazebo's kinematic overview rig auto-aims at ~24° side-diagonal so jaw/cup contact and 16 cm lift stay unobstructed.", C_MINT, C_EMERALD),
        ("Phase 3 · Auto-Return", "After 2.0 s hold & gravity release, the arm returns to OBSERVE_8 and the viewport switches seamlessly back to Wrist Camera.", C_SOFT_AMBER, C_AMBER),
    ]
    for i, (pt, pd, bgc, acc) in enumerate(pov_steps):
        py = 1.90 + i * 1.46
        add_rect(s4, 9.53, py, 3.08, 1.32, fill_color=bgc, line_color=acc, line_pt=1.0, rounded=True)
        add_text(s4, 9.65, py + 0.08, 2.85, 0.28, pt, size=10.2, bold=True, color=acc)
        add_text(s4, 9.65, py + 0.36, 2.85, 0.90, pd, size=9.2, color=C_TEXT)

    # Bottom caption
    add_text(s4, 0.55, 6.56, 12.23, 0.36, "Also records live telemetry per trial: Inference latency, PyTorch allocated/reserved VRAM, nvidia-smi GPU %, pre-lift object shift, and lift height (dz > 8 cm for 2.0 s).", size=10.2, color=C_MUTED)

    # ==================================================================
    # SLIDE 5 — BENCHMARK DATASET: 9 ISOLATED PARTS
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5, C_BG)
    add_header(s5, "Benchmark Object Set: 9 Isolated Parts (seed=42)", "Three progressive geometric tiers — all <= 84.9 mm graspable width with exact concave Gazebo collision meshes", 5)

    # Left: 9-part topdown screenshot
    add_rect(s5, 0.55, 1.25, 6.70, 5.55, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    fit_picture(s5, os.path.join(ASSETS, "user/parts_9_topdown.png"), 0.72, 1.42, 6.36, 4.92)
    add_text(s5, 0.72, 6.42, 6.36, 0.30, "Deterministic 3×3 isolated tabletop scene (seed=42) — zero occlusion or overlap", size=10.0, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Right: 3 Tier Cards
    tiers = [
        ("Tier 1 — Real Industrial Parts", C_CYAN, C_ICE, [
            ("part_sirius: ", "Siemens SIRIUS contactor (69.5 × 73.1 × 45.0 mm) — dark compact housing"),
            ("part_hinge: ", "Industrial black hinge (136.6 × 35.0 × 10.0 mm) — thin leaf + recessed screw slot"),
            ("part_ik60n: ", "Schneider iK60N breaker (74.1 × 45.0 × 68.0 mm) — flat solid top & tall sides"),
        ]),
        ("Tier 2 — Mechanical Non-COCO Parts", C_EMERALD, C_MINT, [
            ("t2_u_clamp: ", "Turquoise U-shaped stepped clamp (95 × 50 × 45 mm) — concave inner valley"),
            ("t2_y_manifold: ", "Purple 3-way cylindrical Y-manifold (100 × 95 × 26 mm) — curved arms"),
            ("t2_z_crank: ", "Coral stepped Z-crank block (105 × 68 × 40 mm) — multi-height ledges"),
        ]),
        ("Tier 3 — Abstract Monochrome Shapes", C_PURPLE, RGBColor(0xF5, 0xF3, 0xFF), [
            ("t3_tri_starfish: ", "3-armed tapered starfish (110 × 105 × 24 mm) — rounded slippery lobes"),
            ("t3_twisted_ring: ", "Hollow twisted torus ring (95 × 95 × 22 mm) — thin rim + central hole"),
            ("t3_spiked_spire: ", "Slanted pyramid spire (70 × 70 × 75 mm) — zero flat top, requires tilted 6-DoF"),
        ]),
    ]
    for i, (tt, acc, bgc, bullets) in enumerate(tiers):
        ty = 1.25 + i * 1.90
        add_rect(s5, 7.48, ty, 5.30, 1.75, fill_color=C_WHITE, line_color=acc, line_pt=1.3, rounded=True)
        add_rect(s5, 7.48, ty, 5.30, 0.36, fill_color=bgc, line_color=None)
        add_text(s5, 7.62, ty + 0.05, 5.05, 0.28, tt, size=11.5, bold=True, color=acc)
        add_bullets(s5, 7.60, ty + 0.42, 5.06, 1.28, bullets, size=9.6, space_after=3)

    # ==================================================================
    # SLIDE 6 — 5 AUTHENTIC END-EFFECTORS + NATIVE SUPPORT MATRIX
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6, C_BG)
    add_header(s6, "5 Authentic Open-Source Industrial End-Effectors", "Official upstream CAD meshes & articulated URDFs — evaluated strictly on native off-the-shelf model support (no proxies)", 6)

    ee_cards = [
        ("Robotiq 2F-85", "Parallel 2-Finger\n6-Joint 4-Bar · 85 mm", "ee/robotiq_2f85.png", C_CYAN),
        ("Robotiq EPick", "1-Cup Vacuum\n24 mm Bellows Cup", "ee/suction_1cup.jpg", C_EMERALD),
        ("Robotiq 3-Finger", "3F Adaptive Gripper\n9-DOF Articulated", "ee/robotiq_3f.png", C_AMBER),
        ("OnRobot VGC10", "4-Cup Dual-Channel\n4 × 16 mm @ 35.6 mm", "ee/suction_2cup.jpg", C_CYAN),
        ("SCHUNK SVH 5F", "5-Finger Dexterous\n20-DOF Anthropomorphic", "ee/leap_5f.png", C_PURPLE),
    ]
    for i, (name, spec, img_rel, acc) in enumerate(ee_cards):
        cx = 0.55 + i * 2.49
        add_rect(s6, cx, 1.22, 2.31, 3.00, fill_color=C_WHITE, line_color=C_BORDER, line_pt=1.1, rounded=True)
        add_rect(s6, cx, 1.22, 2.31, 0.07, fill_color=acc)
        fit_picture(s6, os.path.join(ASSETS, img_rel), cx + 0.14, 1.38, 2.03, 1.92)
        add_text(s6, cx + 0.08, 3.38, 2.15, 0.30, name, size=11.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
        add_text(s6, cx + 0.08, 3.68, 2.15, 0.46, spec, size=9.2, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Compact Native Support Matrix Table
    add_text(s6, 0.55, 4.40, 12.2, 0.30, "Strictly Native Off-the-Shelf Support Matrix  (11 Native Combinations × 9 Parts = 99 Trials)", size=12, bold=True, color=C_NAVY)

    tbl_shape = s6.shapes.add_table(6, 6, Inches(0.55), Inches(4.76), Inches(12.23), Inches(2.15))
    tbl = tbl_shape.table
    col_ws = [2.63, 2.0, 2.1, 2.0, 2.1, 1.4]
    for ci, cw in enumerate(col_ws):
        tbl.columns[ci].width = Inches(cw)

    headers = ["End-Effector", "NVIDIA GraspGen", "Contact-GraspNet", "D(R, O) Grasp", "Geometric Multi", "Trials"]
    rows_data = [
        ["Robotiq 2F-85 (Parallel)", "✅ Native", "✅ Native", "✅ Native", "✅ Native", "36"],
        ["Robotiq EPick (1-Cup)",    "✅ Native", "—",         "—",         "✅ Native", "18"],
        ["Robotiq 3-Finger (9-DOF)", "—",         "—",         "✅ Native", "✅ Native", "18"],
        ["OnRobot VGC10 (4-Cup)",    "—",         "—",         "—",         "✅ Native", "9"],
        ["SCHUNK SVH 5F (20-DOF)",   "—",         "—",         "✅ Native", "✅ Native", "18"],
    ]
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(10.0)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, rvals in enumerate(rows_data, start=1):
        bg_c = C_WHITE if ri % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9)
        for ci, val in enumerate(rvals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(9.8)
            r.font.bold = (ci == 0 or ci == 5 or "✅" in val)
            r.font.color.rgb = C_EMERALD if "✅" in val else (C_NAVY if ci in (0, 5) else C_MUTED)

    # ==================================================================
    # SLIDE 7 — THE 4 GRASPING MODELS (UNDER THE HOOD)
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7, C_BG)
    add_header(s7, "The 4 CAD-less 6-DoF Grasping Models (Under the Hood)", "Comparing diffusion, PointNet++, cross-embodiment distance matrices, and analytical tabletop geometry", 7)

    model_cards = [
        ("NVIDIA GraspGen", "SE(3) Diffusion Transformer (SOTA)", C_CYAN, C_ICE, [
            ("Input: ", "9-view fused 3D target object point cloud."),
            ("Architecture: ", "PointNet++ encoder + SE(3) denoising diffusion model + learned grasp confidence discriminator."),
            ("Output: ", "200 full 6-DoF gripper poses + confidence scores (official 2F-140 & 30 mm suction checkpoints)."),
            ("Footprint & Integration: ", "130–203 ms warm · 198–510 MB VRAM · Medium install (pointnet2_ops CUDA)."),
        ]),
        ("Contact-GraspNet", "PointNet++ Scene-Level Contact Baseline", C_AMBER, C_SOFT_AMBER, [
            ("Input: ", "Native single-view RGB-D camera point cloud + SAM 3 target mask."),
            ("Architecture: ", "PointNet++ multi-scale encoder-decoder predicting grasp parameters directly on visible contact points."),
            ("Output: ", "6-DoF parallel-jaw poses, contact scores & exact jaw widths (Franka Panda 2F only)."),
            ("Footprint & Integration: ", "~1000 ms warm · 2.69 / 3.52 GB VRAM · Medium-High install (legacy CUDA ops)."),
        ]),
        ("D(R, O) Grasp", "Cross-Embodiment Interaction Matrix (ICRA/CoRL)", C_PURPLE, RGBColor(0xF5, 0xF3, 0xFF), [
            ("Input: ", "512-pt FPS object cloud + articulated robot hand point cloud from standalone URDF."),
            ("Architecture: ", "Dual-branch encoder + CVAE predicts Robot-Object pairwise distance matrix D(R, O), solved via cvxpylayers IK."),
            ("Output: ", "Curled multi-finger 6-DoF poses + joint configs across 2F, 3F, and 5F hands (no suction)."),
            ("Footprint & Integration: ", "2.1–3.0 s warm · 0.93 / 1.46 GB VRAM (100% GPU) · High install/integration complexity."),
        ]),
        ("Geometric Multi-Embodiment", "Analytical Open3D / SciPy Baseline (CPU)", C_EMERALD, C_MINT, [
            ("Input: ", "9-view fused 3D object cloud + scene cloud + known table plane (z = 0.80 m)."),
            ("Architecture: ", "PCA cross-section slicing for antipodal 2F/3F/5F pinch pairs; 8-sector hole-free flat-patch normal search for 1-Cup & 4-Cup VGC10."),
            ("Output: ", "Collision-free 6-DoF poses, exact pinch width / seal verification across all 5 EEs."),
            ("Footprint & Integration: ", "26–632 ms · 0 MB VRAM · 0% GPU · Trivial install (pure CPU Open3D + SciPy)."),
        ]),
    ]
    positions = [(0.55, 1.25), (6.80, 1.25), (0.55, 4.18), (6.80, 4.18)]
    for (title, sub, acc, bgc, bullets), (mx, my) in zip(model_cards, positions):
        add_rect(s7, mx, my, 5.98, 2.72, fill_color=C_WHITE, line_color=acc, line_pt=1.3, rounded=True)
        add_rect(s7, mx, my, 5.98, 0.52, fill_color=bgc)
        add_text(s7, mx + 0.16, my + 0.05, 3.6, 0.28, title, size=13, bold=True, color=acc)
        add_text(s7, mx + 0.16, my + 0.29, 5.6, 0.22, sub, size=9.2, bold=True, color=C_MUTED)
        add_bullets(s7, mx + 0.16, my + 0.60, 5.66, 2.05, bullets, size=10.2, space_after=5)

    # ==================================================================
    # SLIDE 8 — QUANTITATIVE RESULTS: BAR CHART + PER-PART HEATMAP
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8, C_BG)
    add_header(s8, "Quantitative Results: Pick Success & Per-Part Breakdown", "99 real-physics trials (seed=42) · 99/99 (100%) perception grounding · strict 3D contact & vacuum verification", 8)

    add_rect(s8, 0.55, 1.22, 6.45, 4.90, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    fit_picture(s8, p_bars, 0.65, 1.32, 6.25, 4.70)

    add_rect(s8, 7.18, 1.22, 5.60, 4.90, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    fit_picture(s8, p_heat, 7.28, 1.32, 5.40, 4.70)

    # Bottom takeaway ribbon
    add_rect(s8, 0.55, 6.25, 12.23, 0.72, fill_color=C_MINT, line_color=C_EMERALD, line_pt=1.0, rounded=True)
    add_text(
        s8, 0.76, 6.36, 11.80, 0.50,
        "Highlights:  Geometric Multi ranks #1 on every EE (77.8% 2F-85 & 1-Cup, 66.7% 3F, 55.6% 4-Cup, 44.4% 5F)  •  NVIDIA GraspGen is the top neural model (44.4% 1-Cup, 33.3% 2F-85)  •  Only GraspGen (1-Cup) & D(R, O) Grasp (3F) solved t3_spiked_spire!",
        size=10.2, bold=True, color=C_NAVY,
    )

    # ==================================================================
    # SLIDE 9 — COMPUTE EFFICIENCY & TRUE 6-DOF CASE STUDY
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9, C_BG)
    add_header(s9, "Efficiency Trade-Off (Latency vs. VRAM) & 6-DoF Case Study", "Evaluating speed-memory Pareto efficiency alongside non-flat 6-DoF geometry where neural models excel", 9)

    # Left: Efficiency bubble chart
    add_rect(s9, 0.55, 1.22, 7.45, 5.65, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    fit_picture(s9, p_eff, 0.68, 1.34, 7.19, 4.88)
    add_text(
        s9, 0.72, 6.28, 7.10, 0.48,
        "Pareto Front: Geometric Multi runs at 26–132 ms with 0 MB VRAM (CPU); GraspGen delivers the best neural trade-off (130–203 ms, 0.23–0.51 GB) vs. Contact-GraspNet (3.52 GB) & D(R, O) (2.1–3.0 s, 100% GPU).",
        size=9.5, color=C_MUTED,
    )

    # Right: True 6-DoF Spire Case Study
    add_rect(s9, 8.22, 1.22, 4.56, 5.65, fill_color=C_WHITE, line_color=C_CYAN, line_pt=1.4, rounded=True)
    add_rect(s9, 8.22, 1.22, 4.56, 0.46, fill_color=C_ICE)
    add_text(s9, 8.38, 1.30, 4.24, 0.32, "Where Neural 6-DoF Wins: Spiked Spire", size=12, bold=True, color=C_CYAN)

    fit_picture(s9, os.path.join(ASSETS, "user/spire_tilted_suction.png"), 8.40, 1.80, 4.20, 2.55, border_color=C_BORDER)
    add_bullets(s9, 8.38, 4.50, 4.24, 2.25, [
        ("Why Analytical Failed: ", "t3_spiked_spire has a sharp peak with zero horizontal top face — top-down Geometric returned NO_GRASP on suction & failed on 2F/3F/5F."),
        ("GraspGen (1-Cup): ", "Natively predicted a ~60° tilted side-face approach with airtight 8/8 rim seal, lifting 16.0 cm cleanly."),
        ("D(R, O) Grasp (3F): ", "Solved a 30.2° tilted 3-finger wrap (opp=-0.89, shift=4.1 mm) — proving real value of learned 6-DoF priors on slanted geometries."),
    ], size=9.8, space_after=6)

    # ==================================================================
    # SLIDE 10 — KEY TAKEAWAYS & NEXT STEPS
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10, C_BG)
    add_header(s10, "Key Takeaways & Engineering Roadmap", "Actionable conclusions from 99 native off-the-shelf trials across 5 industrial end-effectors", 10)

    # Left column: 4 Key Takeaways
    add_rect(s10, 0.55, 1.25, 7.65, 5.60, fill_color=C_WHITE, line_color=C_BORDER, rounded=True)
    add_text(s10, 0.80, 1.42, 7.15, 0.35, "Key Findings from the 99-Trial Benchmark", size=14.5, bold=True, color=C_NAVY)

    takeaways = [
        ("1. Analytical Tabletop Geometry Leads Structured Picking",
         "Geometric Multi achieved 77.8% on both Robotiq 2F-85 & EPick 1-Cup, 66.7% on Robotiq 3F, 55.6% on OnRobot VGC10 4-Cup, and 44.4% on SCHUNK SVH 5F using 0 MB VRAM — exploiting explicit tabletop clearance and hole-free patch geometry.",
         C_EMERALD),
        ("2. NVIDIA GraspGen is the Strongest Off-the-Shelf Neural Model",
         "Fast (130–203 ms), lightweight (< 510 MB VRAM), supports both 2F & 1-Cup natively, and uniquely solves slanted 6-DoF faces like t3_spiked_spire where top-down heuristics return NO_GRASP.",
         C_CYAN),
        ("3. Floating-Base Training Hurts Tabletop Neural Transfer",
         "Contact-GraspNet (11.1%, 3.5 GB) and D(R, O) Grasp (0–11.1%, 2.1–3.0 s) predict steep tilted or low-palm poses trained on floating objects without tabletop collision conditioning.",
         C_AMBER),
        ("4. End-Effector Hardware Design Drives Real-World Reach",
         "Authentic OnRobot VGC10 4-Cup dual-channel (4×16 mm @ 35.6 mm) reached 55.6% (3/3 T1, 2/3 T2), while SCHUNK SVH 5F (44.4% Geom, 0% DRO) needs full 20-DOF per-joint replay for dexterous neural models.",
         C_PURPLE),
    ]
    for i, (tk_t, tk_b, acc) in enumerate(takeaways):
        ty = 1.92 + i * 1.20
        add_rect(s10, 0.80, ty + 0.04, 0.08, 0.96, fill_color=acc)
        add_text(s10, 1.00, ty, 6.95, 0.28, tk_t, size=11.2, bold=True, color=C_NAVY)
        add_text(s10, 1.00, ty + 0.29, 6.95, 0.78, tk_b, size=9.6, color=C_MUTED)

    # Right column: Next Steps
    add_rect(s10, 8.45, 1.25, 4.33, 5.60, fill_color=C_NAVY, line_color=C_CYAN_LT, line_pt=1.3, rounded=True)
    add_text(s10, 8.70, 1.45, 3.85, 0.36, "Recommended Next Steps", size=14.5, bold=True, color=C_CYAN_LT)

    next_steps = [
        ("Hybrid Geometric + GraspGen Router",
         "Combine 30 ms CPU tabletop geometry as primary solver with GraspGen 6-DoF diffusion fallback for slanted/non-flat objects (expected >= 89% combined pick rate!)."),
        ("Cluttered & Stacked Bin-Picking",
         "Re-introduce controlled overlap & occlusion to measure how neural 6-DoF priors compare against analytical methods in tight clutter."),
        ("Full 20-DOF Dexterous Replay",
         "Execute D(R, O) Grasp's native per-joint finger trajectories directly on SCHUNK SVH 5F & Robotiq 3F with tabletop-conditioned filtering."),
        ("Sim-to-Real UR10e Deployment",
         "Port the zero-CAD SAM 3 + Qwen2.5-VL + flange-mounted camera workcell onto the physical UR10e lab cell."),
    ]
    for i, (nt, nb) in enumerate(next_steps):
        ny = 1.98 + i * 1.18
        add_text(s10, 8.70, ny, 3.85, 0.28, f"▸ {nt}", size=10.8, bold=True, color=C_WHITE)
        add_text(s10, 8.86, ny + 0.29, 3.68, 0.78, nb, size=9.3, color=RGBColor(0xCB, 0xD5, 0xE1))

    prs.save(OUT_PPTX)
    print(f"SAVED PRESENTATION: {OUT_PPTX}")


if __name__ == "__main__":
    build_deck()
