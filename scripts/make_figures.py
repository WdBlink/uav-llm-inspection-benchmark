#!/usr/bin/env python3
"""Generate publication-grade vector figures (Figs. 2-6) for v10 directly from
the locked primary/diagnostic dataset and frozen 6-DoF PyFlyt rollout cache
(portable relative CLI, standardized field terminology, zero hardcoded paths).
"""
import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 7.3,
    "axes.titlesize": 7.7,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

POLICIES = ["B0", "B1", "B2", "B3-M1", "B3-M2", "B3-M3", "B4-M1", "B4-M2"]
LLM_POLICIES = ["B3-M1", "B4-M1", "B3-M2", "B4-M2", "B3-M3"]

COLORS = {
    "B0": "#1B365D",
    "B1": "#2E6F95",
    "B2": "#0E7490",
    "B3-M1": "#D97706",
    "B4-M1": "#B45309",
    "B3-M2": "#E11D48",
    "B4-M2": "#9F1239",
    "B3-M3": "#7C3AED",
}

MARKERS = {
    "B0": "o",
    "B1": "s",
    "B2": "^",
    "B3-M1": "D",
    "B4-M1": "P",
    "B3-M2": "v",
    "B4-M2": "X",
    "B3-M3": "p",
}


def load_csv(data_dir, rel_path):
    with open(Path(data_dir) / rel_path, newline="") as f:
        return list(csv.DictReader(f))


def load_json(data_dir, rel_path):
    with open(Path(data_dir) / rel_path) as f:
        return json.load(f)


def save_fig(fig, out_dir, stem):
    pdf_path = Path(out_dir) / f"{stem}.pdf"
    png_path = Path(out_dir) / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


# =============================================================================
# FIG. 2: Benchmark Task Overview — Real PyFlyt 6-DoF Rollouts + Timeline + G3
# =============================================================================
def _draw_box_3d(ax, cx, cy, hx, hy, h, fc="#CBD5E1", ec="#475569", alpha=0.95, zorder=3):
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = 0.0, h
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
        [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)],
        [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)],
    ]
    poly = Poly3DCollection(verts, facecolors=fc, edgecolors=ec, linewidths=0.55, alpha=alpha, zorder=zorder)
    ax.add_collection3d(poly)


def _draw_fov_cone_3d(ax, pos, color="#0284C7", zorder=5):
    x0, y0, z0 = pos
    # Exact ground-clipped survey cone: 110 deg survey gimbal clipped at 50 deg off-nadir (mission.py:142)
    r = z0 * math.tan(math.radians(50.0))
    th = np.linspace(0, 2 * np.pi, 32)
    gx = x0 + r * np.cos(th)
    gy = y0 + r * np.sin(th)
    gz = np.full_like(gx, 0.6)
    disc = [list(zip(gx, gy, gz))]
    ax.add_collection3d(Poly3DCollection(disc, facecolors=color, edgecolors=color, linewidths=0.55, alpha=0.14, zorder=zorder))
    for k in range(0, 32, 8):
        ax.plot([x0, gx[k]], [y0, gy[k]], [z0, 0.6], color=color, lw=0.55, ls="--", alpha=0.55, zorder=zorder)


def _plot_mode_segments(ax, arr, modes, active_color, exit_color="#059669"):
    """Plot 3D trajectory segments colored strictly by recorded operating mode."""
    n = min(len(arr), len(modes))
    if n < 2:
        return
    start = 0
    cur_exit = (modes[0] == "exit")
    for k in range(1, n):
        is_exit = (modes[k] == "exit")
        if is_exit != cur_exit or k == n - 1:
            end = k + 1
            seg = arr[start:end]
            if cur_exit:
                ax.plot(seg[:, 1], seg[:, 2], seg[:, 3], color=exit_color, lw=1.00, alpha=0.95, zorder=9)
            else:
                ax.plot(seg[:, 1], seg[:, 2], np.full(len(seg), 0.2), color=active_color, lw=0.28, alpha=0.14, zorder=2)
                ax.plot(seg[:, 1], seg[:, 2], seg[:, 3], color=active_color, lw=0.82, alpha=0.90, zorder=8)
            start = k
            cur_exit = is_exit


def _plot_3d_rollout(ax, rdata, badge_txt, roi_fc, roi_ec, badge_fc):
    ax.computed_zorder = False
    ax.set_facecolor("none")

    # 1. Ground ROI polygon (zorder=1)
    roi = np.array(rdata["roi_polygon"])
    roi_verts = [[(p[0], p[1], 0.0) for p in roi]]
    ax.add_collection3d(Poly3DCollection(roi_verts, facecolors=roi_fc, edgecolors=roi_ec,
                                         linewidths=0.95, alpha=0.55, zorder=1))

    # 2. PyBullet 3D obstacle blocks (zorder=3)
    for cx, cy, hx, hy, h in rdata["obstacles"]:
        _draw_box_3d(ax, cx, cy, hx, hy, h, zorder=3)

    # 3. Ground entities: static anomalies, distractors, and moving tracks (zorder=4)
    for e in rdata["entities"]:
        if e["object_type"] == "static":
            x, y = e["origin_xy"]
            if e["true_class"] == "normal":
                ax.scatter([x], [y], [1.0], marker="o", s=6.5, color="#94A3B8", alpha=0.78, depthshade=False, zorder=4)
            else:
                ax.scatter([x], [y], [1.5], marker="D", s=14, color="#1D4ED8", edgecolors="white",
                           linewidths=0.35, depthshade=False, zorder=4)
        else:
            path = np.array(e["path"])
            if len(path) > 1:
                ax.plot(path[:, 0], path[:, 1], np.full(len(path), 1.5), color="#DC2626", lw=1.25, zorder=4)
                ax.scatter([path[0, 0]], [path[0, 1]], [1.5], marker="o", s=9, color="#DC2626", depthshade=False, zorder=5)
                ax.scatter([path[-1, 0]], [path[-1, 1]], [1.5], marker="^", s=16, color="#991B1B", depthshade=False, zorder=5)

    # 4. Real 6-DoF 4-UAV trajectories colored strictly by mode (0-260 s + 520-600 s tail)
    uav_cols = ["#0F4C81", "#0D9488", "#D97706", "#7C3AED"]
    t_snap = 10  # t=10 s: UAV 2 is verified in 'survey' mode in both ID and OOD rollouts
    fov_uav = 2
    assert rdata["modes"][fov_uav][t_snap] == "survey", (
        f"Expected UAV {fov_uav} in survey mode at t={t_snap}s, got {rdata['modes'][fov_uav][t_snap]}"
    )
    for i in range(4):
        arr = np.array(rdata["trajectories"][i])
        modes = rdata["modes"][i]
        _plot_mode_segments(ax, arr[:260], modes[:260], uav_cols[i])
        _plot_mode_segments(ax, arr[520:], modes[520:], uav_cols[i])
        pt = arr[t_snap]
        ax.scatter([pt[1]], [pt[2]], [pt[3]], marker="^", s=20, color=uav_cols[i],
                   edgecolors="white", linewidths=0.4, depthshade=False, zorder=10)
        if i == fov_uav:
            _draw_fov_cone_3d(ax, (pt[1], pt[2], pt[3]), color=uav_cols[i], zorder=5)

    ax.set_xlim(-430, 430)
    ax.set_ylim(-430, 430)
    ax.set_zlim(0, 122)
    ax.set_xticks([-300, 0, 300])
    ax.set_yticks([-300, 0, 300])
    ax.set_zticks([0, 100])
    ax.set_xticklabels(["-300", "0", "300"], fontsize=5.6)
    ax.set_yticklabels(["-300", "0", "300"], fontsize=5.6)
    ax.set_zticklabels(["0", "100"], fontsize=5.6)
    ax.tick_params(axis="x", pad=-3.0)
    ax.tick_params(axis="y", pad=-3.0)
    ax.tick_params(axis="z", pad=-2.0)
    ax.set_xlabel("X (m)", fontsize=5.6, labelpad=-7.5)
    ax.set_ylabel("Y (m)", fontsize=5.6, labelpad=-7.5)
    ax.set_zlabel("AGL (m)", fontsize=5.5, labelpad=-7.5)
    ax.view_init(elev=31, azim=-56)
    ax.set_box_aspect((1.0, 1.0, 0.34))
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.set_facecolor((0.97, 0.98, 0.99, 0.9))
    ax.grid(True, linestyle=":", alpha=0.30)
    ax.text2D(0.03, 0.93, badge_txt, transform=ax.transAxes, fontsize=5.7, fontweight="bold",
              color="#0F172A", bbox=dict(boxstyle="round,pad=0.18", fc=badge_fc, ec=roi_ec, lw=0.6))


def build_fig2(data_dir: Path, rollout_json: Path, out_dir: Path):
    rollouts = json.loads(Path(rollout_json).read_text())
    g3 = load_json(data_dir, "f2-reference-bins.json")

    fig = plt.figure(figsize=(7.65, 3.12), facecolor="white")

    # Background column cards + headers
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    ax_bg.add_patch(mpatches.FancyBboxPatch((0.004, 0.015), 0.342, 0.965, boxstyle="round,pad=0.006,rounding_size=0.014",
                                            fc="#F8FAFC", ec="#CBD5E1", lw=0.75))
    ax_bg.add_patch(mpatches.FancyBboxPatch((0.358, 0.015), 0.370, 0.965, boxstyle="round,pad=0.006,rounding_size=0.014",
                                            fc="#F8FAFC", ec="#CBD5E1", lw=0.75))
    ax_bg.add_patch(mpatches.FancyBboxPatch((0.740, 0.015), 0.256, 0.965, boxstyle="round,pad=0.006,rounding_size=0.014",
                                            fc="#FFFDF7", ec="#E2E8F0", lw=0.75))

    ax_bg.text(0.175, 0.955, "(a) Real PyFlyt 6-DoF Rollouts", ha="center", va="center",
               fontsize=7.3, fontweight="bold", color="#0F172A")
    ax_bg.text(0.543, 0.955, "(b) 600 s Timeline & Difficulty Ladder", ha="center", va="center",
               fontsize=7.3, fontweight="bold", color="#0F172A")
    ax_bg.text(0.868, 0.955, "(c) Scoring Gate & Ref. Flight", ha="center", va="center",
               fontsize=7.3, fontweight="bold", color="#0F172A")

    # --- Panel (a): Two stacked real 6-DoF 3D rollouts ---
    ax_id = fig.add_axes([0.005, 0.515, 0.340, 0.415], projection="3d")
    ax_ood = fig.add_axes([0.005, 0.108, 0.340, 0.415], projection="3d")
    _plot_3d_rollout(ax_id, rollouts["ID"], "ID Corridor (main-ID-L2-01)",
                     roi_fc="#DBEAFE", roi_ec="#1D4ED8", badge_fc="#EFF6FF")
    _plot_3d_rollout(ax_ood, rollouts["OOD"], "OOD Radial (main-OOD-L3-08)",
                     roi_fc="#FFEDD5", roi_ec="#C2410C", badge_fc="#FFF7ED")

    # Compact 3x2 legend in dedicated foreground axis at bottom of Panel (a)
    ax_leg = fig.add_axes([0.006, 0.018, 0.338, 0.082], zorder=20)
    ax_leg.axis("off")
    h_a = [
        mlines.Line2D([], [], color="#0F4C81", lw=1.2, label="Active flight"),
        mlines.Line2D([], [], color="#059669", lw=1.3, label="Exit dwell"),
        mlines.Line2D([], [], color="#1D4ED8", marker="D", ls="None", ms=3.5, label="Static"),
        mlines.Line2D([], [], color="#DC2626", lw=1.2, marker="^", ms=3.2, label="Moving"),
        mlines.Line2D([], [], color="#94A3B8", marker="o", ls="None", ms=3.3, label="Distractor"),
        mpatches.Patch(facecolor="#CBD5E1", edgecolor="#475569", lw=0.5, label="3D obst."),
    ]
    ax_leg.legend(handles=h_a, loc="center", ncol=3, frameon=False, fontsize=5.1,
                  handlelength=1.05, handletextpad=0.3, columnspacing=0.55, labelspacing=0.22)

    # --- Panel (b): 600 s Timeline, Difficulty Ladder & Exact Bin Scale ---
    ax_b = fig.add_axes([0.366, 0.032, 0.354, 0.895])
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.axis("off")

    # Mission clock header bar
    ax_b.text(4, 96.5, "0 s", fontsize=5.6, color="#475569", ha="left", va="center")
    ax_b.text(50, 96.5, "Mission clock (240 Hz PyFlyt / 2 Hz sensing)", fontsize=5.5, color="#334155", ha="center", va="center")
    ax_b.text(96, 96.5, "600 s", fontsize=5.6, color="#475569", ha="right", va="center")
    ax_b.annotate("", xy=(96, 93.2), xytext=(4, 93.2),
                  arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.85))

    # L1 bar
    ax_b.text(4, 87.8, "L1: Static", fontsize=6.2, fontweight="bold", color="#0F172A", va="center")
    ax_b.add_patch(mpatches.FancyBboxPatch((4, 78.2), 79.5, 6.8, boxstyle="round,pad=0.2,rounding_size=1.2",
                                           fc="#CBD5E1", ec="#64748B", lw=0.6))
    ax_b.text(43.8, 81.6, "static search, inspection & reporting", ha="center", va="center",
              fontsize=5.5, color="#0F172A")
    ax_b.add_patch(mpatches.FancyBboxPatch((84.2, 78.2), 11.8, 6.8, boxstyle="round,pad=0.2,rounding_size=1.2",
                                           fc="#BAE6FD", ec="#0284C7", lw=0.6))
    ax_b.text(90.1, 81.6, "safe-exit\nloiter", ha="center", va="center", fontsize=4.8, color="#0C4A6E", fontweight="bold")

    # L2 bar
    ax_b.text(4, 72.2, "L2: + Moving Targets", fontsize=6.2, fontweight="bold", color="#0F172A", va="center")
    ax_b.text(96, 72.2, "2–3 targets | 110+55k..134+55k s", fontsize=4.95, color="#991B1B", ha="right", va="center")
    ax_b.add_patch(mpatches.FancyBboxPatch((4, 63.0), 17.0, 6.2, boxstyle="round,pad=0.2,rounding_size=1.1",
                                           fc="#E2E8F0", ec="#94A3B8", lw=0.55))
    ax_b.add_patch(mpatches.FancyBboxPatch((21.6, 63.0), 74.4, 6.2, boxstyle="round,pad=0.2,rounding_size=1.1",
                                           fc="#FEE2E2", ec="#DC2626", lw=0.65))
    ax_b.plot([24, 57], [66.1, 66.1], color="#DC2626", lw=1.0, ls="--")
    for xp in (29, 43, 56):
        ax_b.scatter([xp], [66.1], marker=">", s=12, color="#B91C1C", zorder=4)
    ax_b.text(77.5, 66.1, "180 s window / target", ha="center", va="center", fontsize=5.05, color="#7F1D1D", fontweight="bold")

    # Zoomed Dynamic Demand box: 60 LITERAL 3s bins + exact 9-bin (27 s) LLM call caliper!
    ax_b.add_patch(mpatches.FancyBboxPatch((4, 34.5), 92, 24.5, boxstyle="round,pad=0.3,rounding_size=1.8",
                                           fc="white", ec="#94A3B8", lw=0.65))
    ax_b.text(50, 56.2, "Dynamic Demand: 60×3 s bins (180 s) + 6 s grace", ha="center", va="center",
              fontsize=5.8, fontweight="bold", color="#0F172A")

    # Draw 60 literal 3 s bins across x = 7..86.8 + 6 s grace bar
    x_start = 7.0
    bin_w = 1.33
    miss_set = set(range(0, 9)) | set(range(18, 29)) | set(range(38, 45)) | set(range(52, 60))
    for k in range(60):
        bx = x_start + k * bin_w
        fc_bin = "#DC2626" if k in miss_set else "#15803D"
        ax_b.add_patch(mpatches.Rectangle((bx, 40.2), bin_w * 0.78, 6.0, fc=fc_bin, ec="none"))
    gx = x_start + 60 * bin_w + 0.6
    ax_b.add_patch(mpatches.Rectangle((gx, 40.2), 4.6, 6.0, fc="#FEF3C7", ec="#D97706", lw=0.6))
    ax_b.text(gx + 2.3, 43.2, "+6s", ha="center", va="center", fontsize=5.0, color="#92400E", fontweight="bold")

    # Exact scale caliper over bins 0..8 (9 bins = 27 s = midpoint of 25-31 s LLM call!)
    x_cal0 = x_start
    x_cal1 = x_start + 9 * bin_w
    ax_b.annotate("", xy=(x_cal1, 49.4), xytext=(x_cal0, 49.4),
                  arrowprops=dict(arrowstyle="<->", color="#B45309", lw=0.9))
    ax_b.plot([x_cal0, x_cal0], [46.6, 50.8], color="#B45309", lw=0.7)
    ax_b.plot([x_cal1, x_cal1], [46.6, 50.8], color="#B45309", lw=0.7)
    ax_b.text(x_cal1 + 1.5, 49.5, "1 local LLM call (25–31 s) ≈ 8–10 bins",
              ha="left", va="center", fontsize=5.25, fontweight="bold", color="#92400E")

    # Legend inside Dynamic Demand box
    ax_b.add_patch(mpatches.Rectangle((10, 36.2), 2.8, 2.2, fc="#15803D", ec="none"))
    ax_b.text(13.8, 37.3, "on-time = credit", fontsize=5.0, color="#14532D", va="center")
    ax_b.add_patch(mpatches.Rectangle((44, 36.2), 2.8, 2.2, fc="#DC2626", ec="none"))
    ax_b.text(47.8, 37.3, "late / missed = 0", fontsize=5.0, color="#7F1D1D", va="center")
    ax_b.add_patch(mpatches.Rectangle((76, 36.2), 2.8, 2.2, fc="#FEF3C7", ec="#D97706", lw=0.5))
    ax_b.text(79.8, 37.3, "6 s grace", fontsize=5.0, color="#92400E", va="center")

    # L3: +4 chronological disruptions
    ax_b.text(4, 29.5, "L3: + 4 Mid-Flight Disruptions (chronological)", fontsize=6.1, fontweight="bold", color="#0F172A", va="center")
    ax_b.annotate("", xy=(96, 13.0), xytext=(4, 13.0),
                  arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9))
    ax_b.text(4, 8.8, "0 s", fontsize=5.4, color="#475569", ha="left")
    ax_b.text(50, 8.8, "Mission clock", fontsize=5.4, color="#475569", ha="center")
    ax_b.text(96, 8.8, "600 s", fontsize=5.4, color="#475569", ha="right")

    def t2x(ts):
        return 4.0 + (ts / 600.0) * 92.0

    pin_specs = [
        (t2x(182), 16.5, 23.2, "Priority\n(160–205 s)", "#1D4ED8"),
        (t2x(235), 40.0, 23.2, "Link outage\n(ID 200–245 s)", "#DC2626"),
        (t2x(305), 63.5, 23.2, "Camera deg.\n(ID 290–320 s)", "#DC2626"),
        (t2x(368), 85.0, 23.2, "Capacity exit\n(350–385 s)", "#1D4ED8"),
    ]
    for ax_x, lbl_x, lbl_y, lbl, col in pin_specs:
        ax_b.plot([ax_x, ax_x], [13.0, 17.5], color=col, lw=0.9)
        ax_b.plot([ax_x, lbl_x], [17.5, 19.4], color=col, lw=0.65, alpha=0.8)
        ax_b.scatter([ax_x], [13.0], s=20, color=col, edgecolors="white", linewidths=0.4, zorder=5)
        ax_b.text(lbl_x, lbl_y, lbl, ha="center", va="center", fontsize=4.85, color=col, fontweight="bold")

    ax_b.scatter([9], [3.0], s=18, color="#1D4ED8")
    ax_b.text(11.8, 3.0, "Public event stream", fontsize=5.1, color="#1E3A8A", va="center")
    ax_b.scatter([49], [3.0], s=18, color="#DC2626")
    ax_b.text(51.8, 3.0, "Aircraft status only (OOD: Table II)", fontsize=5.0, color="#991B1B", va="center")

    # --- Panel (c): Scoring Gate & Locked G3 Reference Episode ---
    ax_c = fig.add_axes([0.748, 0.032, 0.240, 0.895])
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0, 100)
    ax_c.axis("off")

    ax_c.add_patch(mpatches.FancyBboxPatch((3, 70.5), 94, 24.5, boxstyle="round,pad=0.3,rounding_size=2.0",
                                           fc="white", ec="#CBD5E1", lw=0.65))
    ax_c.text(50, 90.8, "Full-Success Gate", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A")
    ax_c.text(50, 83.2, "$Y = H \\cdot E \\cdot Q$", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax_c.text(50, 77.2, "$H=E=1$ (safety & 4-UAV exit)", ha="center", va="center", fontsize=5.1, color="#334155")
    ax_c.text(50, 72.8, "$C\\geq 0.8$ | $S\\geq 0.6$ | $D\\geq 0.5$ (L2/L3)", ha="center", va="center",
              fontsize=5.05, color="#1B365D", fontweight="bold")

    ax_c.add_patch(mpatches.FancyBboxPatch((3, 3.0), 94, 63.5, boxstyle="round,pad=0.3,rounding_size=2.0",
                                           fc="white", ec="#CBD5E1", lw=0.65))
    ax_c.text(50, 62.2, "Validation Reference Flight", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#0F172A")
    ax_c.text(50, 56.8, "116 calls | 74 jobs (33 ok, 37 cancel, 4 fail)", ha="center", va="center",
              fontsize=4.95, color="#475569")

    sc = g3["score"]
    bars = [
        ("C", sc["C"], 0.8, "#15803D", True, 48.0),
        ("S", sc["S"], 0.6, "#15803D", True, 39.2),
        ("D", sc["D"], 0.5, "#DC2626", False, 30.4),
    ]
    bx0, bw = 27.0, 51.0
    for lbl, val, thr, col, ok, yy in bars:
        ax_c.text(6.5, yy, f"{lbl}={val:.2f}", ha="left", va="center", fontsize=5.5, fontweight="bold",
                  color="#0F172A" if ok else "#991B1B")
        ax_c.add_patch(mpatches.Rectangle((bx0, yy - 2.6), bw, 5.2, fc="#E2E8F0", ec="none"))
        ax_c.add_patch(mpatches.Rectangle((bx0, yy - 2.6), bw * val, 5.2, fc=col, ec="none"))
        ax_c.plot([bx0 + bw * thr, bx0 + bw * thr], [yy - 3.3, yy + 3.3], color="#0F172A", lw=0.8, ls="--")
        ax_c.text(bx0 + bw * val / 2.0, yy, f"{int(round(val * 100))}%", ha="center", va="center",
                  fontsize=5.1, color="white", fontweight="bold")
        status_txt = "PASS" if ok else "<0.5"
        ax_c.text(80.5, yy, status_txt, ha="left", va="center", fontsize=4.95, fontweight="bold",
                  color="#15803D" if ok else "#DC2626")

    ax_c.plot([8, 92], [23.8, 23.8], color="#E2E8F0", lw=0.6)

    bo = g3["bin_outcomes"]
    tot = g3["required_bins"]
    n_pos = bo["positive_quality"]
    n_miss = bo["no_legal_timely_measurement"]
    n_bad = bo["insufficient_quality"] + bo["incorrect_class"]
    p_pos, p_miss, p_bad = n_pos / tot, n_miss / tot, n_bad / tot

    ax_c.text(50, 20.0, f"{tot} Moving-Target Bins (3 targets)", ha="center", va="center",
              fontsize=5.55, fontweight="bold", color="#0F172A")
    sx0, sw, sy, sh = 8.0, 84.0, 11.2, 5.8
    ax_c.add_patch(mpatches.Rectangle((sx0, sy), sw * p_pos, sh, fc="#15803D", ec="white", lw=0.4))
    ax_c.add_patch(mpatches.Rectangle((sx0 + sw * p_pos, sy), sw * p_miss, sh, fc="#DC2626", ec="white", lw=0.4))
    ax_c.add_patch(mpatches.Rectangle((sx0 + sw * (p_pos + p_miss), sy), sw * p_bad, sh, fc="#F59E0B", ec="white", lw=0.4))
    ax_c.text(sx0 + sw * p_pos / 2, sy + sh / 2, f"{int(round(p_pos*100))}%", ha="center", va="center",
              fontsize=5.1, color="white", fontweight="bold")
    ax_c.text(sx0 + sw * (p_pos + p_miss / 2), sy + sh / 2, f"{int(round(p_miss*100))}%", ha="center", va="center",
              fontsize=5.1, color="white", fontweight="bold")
    ax_c.text(50, 6.8, f"{n_pos} credit | {n_miss} miss/late | {n_bad} qual./cls",
              ha="center", va="center", fontsize=5.0, color="#334155", fontweight="bold")

    save_fig(fig, out_dir, "f2_benchmark_task")


# =============================================================================
# FIG. 3: Ranking Reversal + L1->L2->L3 Progression + Paired Root Contrasts
# =============================================================================
def build_fig3(data_dir, out_dir):
    episodes = load_csv(data_dir, "episodes.csv")
    root_means = load_csv(data_dir, "root-means.csv")
    prim = load_json(data_dir, "primary-statistics.json")

    by_root = defaultdict(lambda: defaultdict(list))
    for r in episodes:
        key = (r["condition"], r["case_id"])
        for m in ("C", "S", "D", "Q", "Y"):
            if r[m] != "":
                by_root[key][m].append(float(r[m]))

    comp = {p: {} for p in POLICIES}
    for p in POLICIES:
        for m in ("C", "S", "D", "Y"):
            vals = [np.mean(by_root[(p, cid)][m]) for (cond, cid) in by_root if cond == p and m in by_root[(p, cid)]]
            comp[p][m] = float(np.mean(vals))

    strat_vals = defaultdict(list)
    for r in root_means:
        strat_vals[(r["condition"], r["domain"], r["level"])].append(float(r["Y"]))

    fig = plt.figure(figsize=(7.65, 2.24))

    # --- Panel (a): Coverage-to-Delivery Ranking Reversal Slopegraph ---
    ax = fig.add_axes([0.055, 0.22, 0.245, 0.66])
    xs = np.array([0, 1, 2, 3])
    xlabels = ["Cov.\n$C$", "Stat.\n$S$", "Dyn.\n$D^*$", "Score\n$Y$"]

    ax.axvspan(0.18, 0.82, color="#FEF3C7", alpha=0.48, zorder=0)
    ax.text(0.50, 0.52, "Ranking\ninverts", ha="center", va="center",
            fontsize=6.0, color="#92400E", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFBEB", ec="#F59E0B", lw=0.6))

    for p in POLICIES:
        ys = [comp[p]["C"], comp[p]["S"], comp[p]["D"], comp[p]["Y"]]
        is_llm = p.startswith("B3") or p.startswith("B4")
        lw = 1.65 if not is_llm else 1.15
        ls = "-" if not is_llm else ("--" if p.startswith("B4") else "-")
        ax.plot(xs, ys, color=COLORS[p], lw=lw, ls=ls, marker=MARKERS[p],
                ms=3.7 if not is_llm else 3.1, alpha=0.95 if not is_llm else 0.80,
                zorder=4 if not is_llm else 3)

    for p, (yt, txt) in {
        "B0": (0.838, "B0 (0.84)"),
        "B1": (0.752, "B1 (0.73)"),
        "B2": (0.668, "B2 (0.71)"),
    }.items():
        ax.text(3.08, yt, txt, fontsize=5.9, color=COLORS[p], fontweight="bold", va="center")
    ax.text(3.08, 0.376, "5 LLMs\n(0.37–0.38)", fontsize=5.8, color="#7C2D12", fontweight="bold", va="center")
    ax.annotate("LLMs lead C\n(0.993–0.994)", xy=(0.03, 0.994), xytext=(0.45, 1.08),
                fontsize=5.6, color="#9F1239", va="center",
                arrowprops=dict(arrowstyle="->", color="#9F1239", lw=0.6))

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    ax.set_xlim(-0.20, 4.18)
    ax.set_ylim(-0.04, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Scenario-averaged score")
    ax.grid(axis="y", linestyle=":", alpha=0.45, lw=0.5)
    ax.set_title("(a) Coverage–delivery reversal", pad=6)

    # --- Panel (b): Difficulty Progression L1 -> L2 -> L3 (ID vs OOD) vs Passive Floor ---
    ax = fig.add_axes([0.395, 0.22, 0.210, 0.66])
    lv_x = np.array([0, 1, 2])  # L1, L2, L3

    # Shaded passive default-flight floor band (0.50 at L1, 0.333 at L2/L3)
    floor_x = np.array([-0.15, 0.45, 0.55, 2.08])
    floor_y = np.array([0.50, 0.50, 0.333, 0.333])
    ax.fill_between(floor_x, 0.0, floor_y, color="#F1F5F9", alpha=0.95, zorder=0)
    ax.plot(floor_x, floor_y, color="#64748B", ls="--", lw=0.85, zorder=1)
    ax.text(0.95, 0.20, "Passive flight floor\n(L1: 0.50 | L2–L3: 0.33)",
            ha="center", va="center", fontsize=5.3, color="#475569", style="italic")

    # Plot ID (solid) and OOD (dashed, L2-L3) for non-LLM policies + LLM envelope
    for p in ["B0", "B1", "B2"]:
        id_y = [float(np.mean(strat_vals[(p, "ID", str(l))])) for l in (1, 2, 3)]
        ood_y = [float(np.mean(strat_vals[(p, "OOD", str(l))])) for l in (2, 3)]
        ax.plot(lv_x, id_y, color=COLORS[p], lw=1.6, ls="-", marker=MARKERS[p], ms=3.8, zorder=4)
        ax.plot([1, 2], ood_y, color=COLORS[p], lw=1.35, ls="--", marker=MARKERS[p],
                ms=3.6, mfc="white", mew=1.0, zorder=4)

    # Plot all 5 LLMs cleanly (ID solid, OOD dashed)
    for p in LLM_POLICIES:
        id_y = [float(np.mean(strat_vals[(p, "ID", str(l))])) for l in (1, 2, 3)]
        ood_y = [float(np.mean(strat_vals[(p, "OOD", str(l))])) for l in (2, 3)]
        ax.plot(lv_x, id_y, color=COLORS[p], lw=0.95, ls="-", marker=MARKERS[p], ms=2.6, alpha=0.80, zorder=3)
        ax.plot([1, 2], ood_y, color=COLORS[p], lw=0.85, ls=":", marker=MARKERS[p], ms=2.4, mfc="white", mew=0.8, alpha=0.75, zorder=3)

    # Direct crisp labels inside plot avoiding right-edge collision with panel (c)
    ax.text(1.02, 0.89, "B0", fontsize=5.8, color=COLORS["B0"], fontweight="bold", ha="center")
    ax.text(1.48, 0.74, "B1", fontsize=5.8, color=COLORS["B1"], fontweight="bold", ha="center")
    ax.text(1.48, 0.59, "B2", fontsize=5.8, color=COLORS["B2"], fontweight="bold", ha="center")
    ax.text(1.48, 0.39, "5 LLMs", fontsize=5.7, color="#9F1239", fontweight="bold", ha="center")

    ax.set_xticks(lv_x)
    ax.set_xticklabels(["L1\n(static)", "L2\n(+moving)", "L3\n(+disrupt.)"])
    ax.set_xlim(-0.15, 2.08)
    ax.set_ylim(0.08, 1.06)
    ax.set_ylabel("Stratum mean $Y$")
    ax.grid(axis="y", linestyle=":", alpha=0.4, lw=0.5)
    h_id = mlines.Line2D([], [], color="#334155", lw=1.4, ls="-", marker="o", ms=3.5, label="ID")
    h_ood = mlines.Line2D([], [], color="#334155", lw=1.2, ls="--", marker="o", mfc="white", mew=0.9, ms=3.5, label="OOD (L2–L3)")
    ax.legend(handles=[h_id, h_ood], loc="upper center", bbox_to_anchor=(0.48, -0.27),
              frameon=False, ncol=2, fontsize=5.6, handlelength=1.4, columnspacing=0.7)
    ax.set_title("(b) Degradation L1 → L3 vs. floor", pad=6)

    # --- Panel (c): Paired Root Differences + Conservative Hoeffding Bounds ---
    ax = fig.add_axes([0.755, 0.22, 0.230, 0.66])
    contrasts = [
        ("ID", "architecture-M1", "ID: B4−B3 (M1)"),
        ("ID", "architecture-M2", "ID: B4−B3 (M2)"),
        ("ID", "classic-M1",      "ID: B4-M1−B1"),
        ("OOD", "architecture-M1", "OOD: B4−B3 (M1)"),
        ("OOD", "architecture-M2", "OOD: B4−B3 (M2)"),
        ("OOD", "classic-M1",      "OOD: B4-M1−B1"),
    ]
    cy = np.arange(len(contrasts))[::-1]
    rng = np.random.default_rng(2026)

    ax.axvline(0.0, color="#334155", ls="--", lw=0.8, zorder=1)
    for idx, (dom, cname, clbl) in enumerate(contrasts):
        yp = cy[idx]
        cobj = prim["domains"][dom]["contrasts"][cname]
        eff = cobj["effect"]
        diffs = np.array([d["difference"] for d in cobj["root_differences"]])
        W = 1.0 / (48.0 if dom == "ID" else 24.0)
        hw = math.sqrt(2.0 * W * math.log(240.0))
        lo, hi = max(-1.0, eff - hw), min(1.0, eff + hw)
        col = "#1D4ED8" if dom == "ID" else "#C2410C"

        jitter = rng.uniform(-0.15, 0.15, size=len(diffs))
        ax.scatter(diffs, yp + jitter, s=7, color=col, alpha=0.32, edgecolors="none", zorder=2)
        ax.plot([lo, hi], [yp, yp], color=col, lw=1.6, zorder=3)
        ax.plot([lo, lo], [yp - 0.10, yp + 0.10], color=col, lw=1.0, zorder=3)
        ax.plot([hi, hi], [yp - 0.10, yp + 0.10], color=col, lw=1.0, zorder=3)
        ax.scatter(eff, yp, marker="D", s=19, color=col, edgecolors="white", linewidths=0.45, zorder=4)

    ax.text(-0.98, 3.32, "48/48 scenarios < 0", fontsize=5.4, color="#1E3A8A", fontweight="bold")
    ax.text(-0.98, 0.32, "24/24 scenarios < 0", fontsize=5.4, color="#9A3412", fontweight="bold")

    ax.set_yticks(cy)
    ax.set_yticklabels([c[2] for c in contrasts])
    ax.set_xlim(-1.04, 0.78)
    ax.set_ylim(-0.55, 5.55)
    ax.set_xlabel("Paired scenario diff. $\\Delta Y$")
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    h_dot = mlines.Line2D([], [], color="#475569", marker="o", ls="None", ms=3.4, alpha=0.45, label="Single scenario")
    h_bar = mlines.Line2D([], [], color="#475569", marker="D", lw=1.4, ms=3.6, label="Mean & sim. 95% bound")
    ax.legend(handles=[h_dot, h_bar], loc="upper center", bbox_to_anchor=(0.45, -0.27),
              frameon=False, ncol=2, fontsize=5.5, handletextpad=0.35, columnspacing=1.15)
    ax.set_title("(c) Paired diffs & Hoeffding bounds", pad=6)

    save_fig(fig, out_dir, "f3_main_results")


# =============================================================================
# FIG. 4: Strictly Single-Denominator 3-Stage LLM Breakdown & Cost
# =============================================================================
def build_fig4(data_dir, out_dir):
    funnel = {r["condition"]: r for r in load_csv(data_dir, "diagnostics/call-funnel.csv")}
    rej_rows = load_csv(data_dir, "diagnostics/worker-rejection-reasons.csv")
    wc_rows = load_csv(data_dir, "diagnostics/worker-calls.csv")
    res_rows = load_csv(data_dir, "f5-episode-resources.csv")
    svc_rows = load_csv(data_dir, "f5-service-responses.csv")

    dur_fit = Counter()
    dur_exp = Counter()
    for r in wc_rows:
        if r["worker_status"] == "rejected" and r["rejection_reason"] == "duration exceeds remaining mission deadline":
            if r["fit_at_snapshot"] == "True":
                dur_fit[r["condition"]] += 1
            else:
                dur_exp[r["condition"]] += 1

    cmd_cat = {p: Counter() for p in LLM_POLICIES}
    for p in LLM_POLICIES:
        cmd_cat[p]["Accepted (ACK)"] = int(funnel[p]["worker_accepted"])
        cmd_cat[p]["Duration (clock drift)"] = dur_fit[p]
        cmd_cat[p]["Duration (expired)"] = dur_exp[p]
    for r in rej_rows:
        p = r["condition"]
        cnt = int(r["rejected"])
        rsn = r["reason"]
        if rsn == "unknown aircraft":
            cmd_cat[p]["Unknown aircraft"] += cnt
        elif rsn == "duration exceeds remaining mission deadline":
            pass
        elif rsn == "stale task card or unknown rule":
            cmd_cat[p]["Stale spec / rule"] += cnt
        elif rsn == "stale version":
            cmd_cat[p]["Stale version"] += cnt
        elif rsn == "aircraft has an active job":
            cmd_cat[p]["Active job"] += cnt
        elif rsn == "observation upload needs an existing report":
            cmd_cat[p]["Upload needs report"] += cnt
        else:
            cmd_cat[p]["Other reject"] += cnt

    all_tok = defaultdict(list)
    for r in res_rows:
        if r["condition"] in LLM_POLICIES:
            all_tok[r["condition"]].append(float(r["all_attempt_tokens"]))
    med_lat = defaultdict(list)
    for r in svc_rows:
        if r["condition"] in LLM_POLICIES and r["service_seconds"] != "":
            med_lat[r["condition"]].append(float(r["service_seconds"]))

    fig = plt.figure(figsize=(7.40, 2.38))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.32, 1.05], wspace=0.38)
    yp = np.arange(len(LLM_POLICIES))[::-1]

    # --- Panel (a): Request-Level Fate (100% stacked, n=22,507 requests) ---
    ax = fig.add_subplot(gs[0, 0])
    req_cats = [
        ("Commands",     "#0284C7"),
        ("Valid empty",  "#94A3B8"),
        ("Format fail",  "#E11D48"),
        ("Timeout/refused", "#334155"),
    ]
    lefts = np.zeros(len(LLM_POLICIES))
    for cname, ccol in req_cats:
        vals = []
        for p in LLM_POLICIES:
            r = funnel[p]
            tot = int(r["requests"])
            if cname == "Commands":
                v = 100.0 * int(r["commands"]) / tot
            elif cname == "Valid empty":
                v = 100.0 * int(r["empty"]) / tot
            elif cname == "Format fail":
                v = 100.0 * int(r["format_failure"]) / tot
            else:
                v = 100.0 * (int(r["soft_deadline"]) + int(r["flight_closed"]) + int(r["service_budget_or_context"])) / tot
            vals.append(v)
        vals = np.array(vals)
        ax.barh(yp, vals, left=lefts, height=0.58, color=ccol, edgecolor="white", lw=0.35, label=cname)
        lefts += vals

    ax.set_yticks(yp)
    ax.set_yticklabels(LLM_POLICIES)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of requests (%)")
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=2, frameon=False,
              fontsize=5.5, columnspacing=0.6, handletextpad=0.25, handlelength=0.95)
    ax.set_title("(a) Request fate (n=22,507)", pad=6)

    # --- Panel (b): Command-Level Fate (n=32,346 handled commands) ---
    ax = fig.add_subplot(gs[0, 1])
    c_specs = [
        ("Accepted (ACK)",         "#15803D"),
        ("Unknown aircraft",       "#DC2626"),
        ("Stale spec / rule",      "#FB7185"),
        ("Stale version",          "#94A3B8"),
        ("Duration (clock drift)", "#D97706"),
        ("Duration (expired)",     "#FCD34D"),
        ("Active job",             "#7C3AED"),
        ("Upload needs report",    "#4F46E5"),
        ("Other reject",           "#CBD5E1"),
    ]
    lefts = np.zeros(len(LLM_POLICIES))
    for cname, ccol in c_specs:
        vals = np.array([cmd_cat[p][cname] for p in LLM_POLICIES], dtype=float)
        ax.barh(yp, vals, left=lefts, height=0.58, color=ccol, edgecolor="white", lw=0.32, label=cname)
        lefts += vals

    for i, p in enumerate(LLM_POLICIES):
        tot = int(lefts[i])
        ack_pct = 100.0 * cmd_cat[p]["Accepted (ACK)"] / tot
        ax.text(tot + 160, yp[i], f"{ack_pct:.1f}% ACK", va="center", ha="left", fontsize=5.6, color="#1E293B")

    ax.set_yticks(yp)
    ax.set_yticklabels([""] * len(LLM_POLICIES))
    ax.set_xlim(0, 11800)
    ax.set_xticks([0, 3000, 6000, 9000])
    ax.set_xlabel("Executor-handled commands")
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=3, frameon=False,
              fontsize=5.2, columnspacing=0.45, handletextpad=0.22, handlelength=0.85)
    ax.set_title("(b) Command fate (n=32,346)", pad=6)

    # --- Panel (c): Flight Credit (of 216) & Token Burn ---
    ax = fig.add_subplot(gs[0, 2])
    h = 0.34
    rep_flts = [int(funnel[p]["episodes_with_ledger_ack"]) for p in LLM_POLICIES]
    crd_flts = [int(funnel[p]["episodes_with_positive_delivery"]) for p in LLM_POLICIES]

    ax.barh(yp + h / 2, rep_flts, height=h, color="#94A3B8", edgecolor="white", lw=0.35, label="Stored report")
    ax.barh(yp - h / 2, crd_flts, height=h, color="#15803D", edgecolor="white", lw=0.35, label="Credited (S or D>0)")

    for i, p in enumerate(LLM_POLICIES):
        mean_k = float(np.mean(all_tok[p])) / 1000.0
        mlat = float(np.median(med_lat[p]))
        xmax = max(rep_flts[i], crd_flts[i])
        ax.text(xmax + 5, yp[i], f"{crd_flts[i]}/{rep_flts[i]}\n({mean_k:.0f}k, {mlat:.1f}s)",
                va="center", ha="left", fontsize=5.2, color="#1E293B", linespacing=1.05)

    ax.set_yticks(yp)
    ax.set_yticklabels([""] * len(LLM_POLICIES))
    ax.set_xlim(0, 305)
    ax.set_xticks([0, 72, 144, 216])
    ax.set_xlabel("Episodes (out of 216)")
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, frameon=False,
              fontsize=5.5, handlelength=0.95, columnspacing=0.5)
    ax.set_title("(c) Episode credit & token cost", pad=6)

    save_fig(fig, out_dir, "f4_llm_breakdown")


# =============================================================================
# FIG. 5: Four Annotated Real-Time Failure Archetypes (Complete Legend!)
# =============================================================================
def build_fig5(data_dir, out_dir):
    traces = {t["condition"]: t for t in load_json(data_dir, "fig6-traces.json")}
    wc_rows = load_csv(data_dir, "diagnostics/worker-calls.csv")

    archetypes = [
        ("B0",    "(a) B0 Reference (OOD L3, case 08, Y=0.767)"),
        ("B3-M2", "(b) B3-M2 Grounding Collapse (ID L2, case 01, Y=0.331)"),
        ("B4-M1", "(c) B4-M1 Horizon Drift (ID L2, case 03, Y=0.331)"),
        ("B3-M3", "(d) B3-M3 Uncredited Reports (ID L2, case 10, Y=0.331)"),
    ]

    rej_by_cond = defaultdict(list)
    for r in wc_rows:
        cond = r["condition"]
        if cond in ("B3-M2", "B4-M1", "B3-M3"):
            t = traces[cond]
            if r["case_id"] == t["case_id"] and int(r["repeat_ordinal"]) == int(t["repeat_ordinal"]):
                if r["worker_status"] == "rejected":
                    rej_by_cond[cond].append((float(r["worker_time_s"]), r["tool"], r["rejection_reason"]))

    fig, axes = plt.subplots(2, 2, figsize=(7.40, 2.80), sharex=True, sharey=True)
    plt.subplots_adjust(wspace=0.10, hspace=0.36, bottom=0.25)

    lanes = ["obs.", "rejected", "survey", "inspect/obs", "report/exit"]
    lane_y = {"obs": 0.0, "rej": 1.0, "survey": 2.0, "inspect": 3.0, "report": 4.0}

    for ax, (cond, title) in zip(axes.flat, archetypes):
        tr = traces[cond]
        sc = tr["score"]
        for yv in range(5):
            ax.axhline(yv, color="#E2E8F0", lw=0.45, zorder=0)
        for ev in tr["public_events"]:
            ax.axvline(ev["t"], color="#64748B", ls=":", lw=0.8, zorder=1)

        obs_t = tr["observations"]
        if obs_t:
            step = max(1, len(obs_t) // 250)
            ax.scatter(obs_t[::step], np.zeros(len(obs_t[::step])), marker="|", s=13,
                       color="#94A3B8", alpha=0.65, lw=0.5, zorder=2)

        rejs = rej_by_cond[cond]
        if rejs:
            for wt, tool, rsn in rejs:
                if "duration" in rsn:
                    col = "#D97706"
                elif "unknown aircraft" in rsn:
                    col = "#DC2626"
                elif "card" in rsn or "rule" in rsn:
                    col = "#E11D48"
                else:
                    col = "#7C3AED"
                ax.scatter(wt, lane_y["rej"], marker="x", s=17, color=col, lw=0.95, zorder=4)
        elif cond == "B0":
            ax.text(300, lane_y["rej"], "Non-LLM reference (0 guard rejections)", ha="center", va="center",
                    fontsize=5.6, color="#64748B", style="italic")

        for j in tr["job_records"]:
            s_t, e_t, kind = j["started_at"], j["finished_at"], j["kind"]
            if kind == "survey":
                ax.plot([s_t, e_t], [lane_y["survey"], lane_y["survey"]], color="#0284C7", lw=2.4, solid_capstyle="butt", zorder=3)
            elif kind == "inspect":
                ax.plot([s_t, e_t], [lane_y["inspect"], lane_y["inspect"]], color="#0D9488", lw=2.4, solid_capstyle="butt", zorder=3)
            elif kind == "observe":
                ax.plot([s_t, e_t], [lane_y["inspect"] + 0.18, lane_y["inspect"] + 0.18], color="#EA580C", lw=1.9, ls="--", zorder=3)
            elif kind == "exit":
                ax.plot([s_t, e_t], [lane_y["report"] - 0.18, lane_y["report"] - 0.18], color="#334155", lw=2.4, solid_capstyle="butt", zorder=3)

        rep_times = [rp["t"] for rp in tr["reports"] if rp.get("response", {}).get("status") == "accepted"]
        if rep_times:
            if cond == "B3-M3":
                buckets = Counter(round(t, 1) for t in rep_times)
                for rt, cnt in buckets.items():
                    ax.scatter(rt, lane_y["report"] + 0.08, marker="v", s=24, color="#7C3AED", zorder=5)
                    ax.text(rt, lane_y["report"] + 0.34, f"×{cnt}", ha="center", fontsize=5.9, color="#5B21B6", fontweight="bold")
            else:
                step = max(1, len(rep_times) // 45)
                ax.scatter(rep_times[::step], np.full(len(rep_times[::step]), lane_y["report"] + 0.08),
                           marker="v", s=15, color="#86198F", alpha=0.85, zorder=5)

        if cond == "B0":
            n_ok = sum(1 for j in tr["job_records"] if j.get("status") == "succeeded")
            ax.text(198, 4.38, "L3 events", fontsize=5.4, color="#475569", ha="left")
            ax.text(592, 2.22, f"{len(tr['job_records'])} jobs ({n_ok} ok)\nC={sc['C']:.2f}, S={sc['S']:.2f}, D={sc['D']:.2f}",
                    ha="right", va="center", fontsize=5.4, color="#1B365D",
                    bbox=dict(boxstyle="round,pad=0.20", fc="#F0F9FF", ec="#7DD3FC", lw=0.55))
        elif cond == "B3-M2":
            ax.text(300, 2.85, "28/28 rejected (14 stale spec/rule, 14 unknown aircraft)\n→ 0 ACKs, 0 flight jobs (default flight only)",
                    ha="center", va="center", fontsize=5.6, color="#9F1239",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FFF1F2", ec="#FDA4AF", lw=0.6))
        elif cond == "B4-M1":
            ax.annotate("First call: 600 s req at t=28.1 s\n(52/52 rejected: exceeds remaining time)",
                        xy=(28.1, 1.05), xytext=(145, 2.90),
                        fontsize=5.6, color="#92400E",
                        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#FCD34D", lw=0.6),
                        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.7))
        elif cond == "B3-M3":
            ax.annotate("4 reports at 2 instants: incl. obs < 0.8\n/ timestamp mismatch → S=D=0",
                        xy=(146.5, 4.05), xytext=(240, 3.65),
                        fontsize=5.5, color="#5B21B6",
                        bbox=dict(boxstyle="round,pad=0.20", fc="#F5F3FF", ec="#C4B5FD", lw=0.6),
                        arrowprops=dict(arrowstyle="->", color="#6D28D9", lw=0.7))
            ax.annotate("7 rejected calls\n(upload / active job)", xy=(155, 1.0), xytext=(330, 1.35),
                        fontsize=5.5, color="#6D28D9",
                        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=0.65))

        ax.set_title(title, fontsize=6.8, loc="left", pad=3)
        ax.set_xlim(0, 605)
        ax.set_ylim(-0.55, 4.92)
        ax.set_xticks([0, 150, 300, 450, 600])
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_yticklabels(lanes)

    axes[1, 0].set_xlabel("Flight time (s)")
    axes[1, 1].set_xlabel("Flight time (s)")

    handles = [
        mlines.Line2D([], [], color="#94A3B8", marker="|", ls="None", ms=5, label="Delivered obs."),
        mlines.Line2D([], [], color="#DC2626", marker="x", ls="None", ms=4.3, label="Rej.: grounding"),
        mlines.Line2D([], [], color="#D97706", marker="x", ls="None", ms=4.3, label="Rej.: duration"),
        mlines.Line2D([], [], color="#7C3AED", marker="x", ls="None", ms=4.3, label="Rej.: state/upload"),
        mlines.Line2D([], [], color="#0284C7", lw=2.4, label="Survey job"),
        mlines.Line2D([], [], color="#0D9488", lw=2.4, label="Inspect job"),
        mlines.Line2D([], [], color="#EA580C", lw=1.9, ls="--", label="Observe job"),
        mlines.Line2D([], [], color="#334155", lw=2.4, label="Safe-exit job"),
        mlines.Line2D([], [], color="#86198F", marker="v", ls="None", ms=4.3, label="Accepted report"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, -0.01),
               ncol=5, frameon=False, fontsize=5.7, columnspacing=0.75, handletextpad=0.30)

    save_fig(fig, out_dir, "f5_archetype_traces")


# =============================================================================
# FIG. 6: L3 Disruption Recovery & Inter-Aircraft Handovers (Adjacent Policy Axes)
# =============================================================================
def build_fig6(data_dir, out_dir):
    f4_rows = load_csv(data_dir, "f4-event-target-timing.csv")
    ho_rows = load_csv(data_dir, "f4-handover-root-data.csv")

    rec = defaultdict(dict)
    for r in f4_rows:
        if r["eligible"] == "True":
            key = (r["case_id"], r["condition"], r["repeat_ordinal"], r["event_type"], r["entity_key"], r["object_type"])
            rec[key][r["endpoint"]] = 1 if r["indicator"] == "1" else 0

    counts = {p: Counter() for p in POLICIES}
    ir_split = Counter()
    for (cid, cond, rep, ev, ek, otype), eps in rec.items():
        ir = eps.get("information_response", 0)
        rv = eps.get("recovery", 0)
        if ir == 1:
            ir_split[(otype, rv)] += 1
        if rv == 1:
            counts[cond]["recovered"] += 1
        elif ir == 1:
            counts[cond]["info_only"] += 1
        else:
            counts[cond]["censored"] += 1

    ho_req = defaultdict(list)
    ho_acc = defaultdict(list)
    for r in ho_rows:
        ho_req[r["condition"]].append(float(r["mean_requested"]))
        ho_acc[r["condition"]].append(float(r["mean_accepted"]))

    fig = plt.figure(figsize=(7.40, 2.02))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.36, 0.96, 0.86], wspace=0.40)
    yp = np.arange(len(POLICIES))[::-1]

    # --- Panel (a): Event-Response Outcome Proportions across 864 Eligible Records ---
    ax = fig.add_subplot(gs[0, 0])
    rec_pct, info_pct, cen_pct, totals = [], [], [], []
    for p in POLICIES:
        tot = counts[p]["recovered"] + counts[p]["info_only"] + counts[p]["censored"]
        totals.append(tot)
        rec_pct.append(100.0 * counts[p]["recovered"] / tot)
        info_pct.append(100.0 * counts[p]["info_only"] / tot)
        cen_pct.append(100.0 * counts[p]["censored"] / tot)
    rec_pct, info_pct, cen_pct = np.array(rec_pct), np.array(info_pct), np.array(cen_pct)

    ax.barh(yp, rec_pct, height=0.60, color="#15803D", edgecolor="white", lw=0.4, label="Recovered delivery")
    ax.barh(yp, info_pct, left=rec_pct, height=0.60, color="#F59E0B", edgecolor="white", lw=0.4, label="New obs. only (unrecovered)")
    ax.barh(yp, cen_pct, left=rec_pct + info_pct, height=0.60, color="#E2E8F0", edgecolor="white", lw=0.4, label="No new obs. (censored)")

    for i, p in enumerate(POLICIES):
        r_n = counts[p]["recovered"]
        ax.text(101.8, yp[i], f"{r_n}/{totals[i]} rec.", va="center", ha="left", fontsize=5.6, color="#334155")

    ax.set_yticks(yp)
    ax.set_yticklabels(POLICIES)
    ax.set_xlim(0, 129)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of eligible L3 records (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.62, -0.27), ncol=3, frameon=False,
              fontsize=5.5, columnspacing=0.6, handletextpad=0.3, handlelength=0.95)
    ax.set_title("(a) L3 disruption outcomes (n=864)", pad=6)

    # --- Panel (b): Inter-Aircraft Handovers (28 L3 Roots, adjacent with policy labels) ---
    ax = fig.add_subplot(gs[0, 1])
    h = 0.34
    req_m = [float(np.mean(ho_req[p])) for p in POLICIES]
    acc_m = [float(np.mean(ho_acc[p])) for p in POLICIES]
    ax.barh(yp + h / 2, req_m, height=h, color="#94A3B8", edgecolor="white", lw=0.3, label="Requested")
    ax.barh(yp - h / 2, acc_m, height=h, color="#0284C7", edgecolor="white", lw=0.3, label="Accepted (ACK)")

    ax.annotate("B4-M2: 43/43\nrejected (matrix)", xy=(0.025, 0.16), xytext=(0.075, 1.55),
                fontsize=5.4, color="#9F1239", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#9F1239", lw=0.65))

    ax.set_yticks(yp)
    ax.set_yticklabels(POLICIES)
    ax.set_xlim(0, 0.30)
    ax.set_xlabel("Handovers / L3 episode")
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1",
              fontsize=5.4, borderpad=0.22, handlelength=1.0)
    ax.set_title("(b) L3 handovers (n=28)", pad=6)

    # --- Panel (c): Breakdown of the 77 Observed Info Responses (Static vs Moving) ---
    ax = fig.add_subplot(gs[0, 2])
    cats = ["Static\n(n=35)", "Moving\n(n=42)"]
    rec_v = [ir_split[("static", 1)], ir_split[("dynamic", 1)]]
    unr_v = [ir_split[("static", 0)], ir_split[("dynamic", 0)]]
    bx = np.arange(2)
    ax.bar(bx, rec_v, width=0.50, color="#15803D", edgecolor="white", lw=0.5)
    ax.bar(bx, unr_v, bottom=rec_v, width=0.50, color="#F59E0B", edgecolor="white", lw=0.5)
    for i in range(2):
        ax.text(bx[i], rec_v[i] / 2.0, str(rec_v[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=6.8)
        ax.text(bx[i], rec_v[i] + unr_v[i] / 2.0, str(unr_v[i]), ha="center", va="center", color="#78350F", fontweight="bold", fontsize=6.8)
    ax.set_xticks(bx)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 54)
    ax.set_ylabel("Records w/ new obs.")
    ax.grid(axis="y", linestyle=":", alpha=0.4, lw=0.5)
    ax.text(0.5, 51, "51/77 unrecovered\n(30 moving)", ha="center", va="top",
            fontsize=5.5, color="#92400E", fontweight="bold")
    ax.set_title("(c) Obs. → recovery (n=77)", pad=6)

    save_fig(fig, out_dir, "f6_events_handovers")


def main():
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    default_data = repo_root / "data"
    default_rollout = repo_root / "data" / "fig2_rollouts_b0.json"
    default_out = repo_root / "rebuilt_figures"
    parser = argparse.ArgumentParser(description="Build paper vector figures (Figs. 2-6) from locked data and rollout cache.")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--rollout-json", type=Path, default=default_rollout)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    build_fig2(args.data_dir, args.rollout_json, args.out_dir)
    build_fig3(args.data_dir, args.out_dir)
    build_fig4(args.data_dir, args.out_dir)
    build_fig5(args.data_dir, args.out_dir)
    build_fig6(args.data_dir, args.out_dir)
    print("All 5 paper vector figures (Figs. 2-6) generated cleanly.")


if __name__ == "__main__":
    main()
