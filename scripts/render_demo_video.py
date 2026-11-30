#!/usr/bin/env python3
"""Render the 60-second HD supplementary demo video (assets/demo_60s.mp4),
animated README preview GIF (assets/demo_preview.gif), and poster frame
(assets/demo_poster.png) directly from the real PyFlyt 6-DoF rollout cache
and locked benchmark records.
"""
import csv
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ASSETS = REPO / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

W, H = 1280, 720
DPI = 100
FPS = 20

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})

UAV_COLS = ["#0F4C81", "#0D9488", "#D97706", "#7C3AED"]
POL_COLORS = {
    "B0": "#1B365D", "B1": "#2E6F95", "B2": "#0E7490",
    "B3-M1": "#D97706", "B4-M1": "#B45309",
    "B3-M2": "#E11D48", "B4-M2": "#9F1239", "B3-M3": "#7C3AED",
}


def fig_to_rgb(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def draw_box_3d(ax, cx, cy, hx, hy, h, fc="#CBD5E1", ec="#475569", zorder=3):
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
    ax.add_collection3d(Poly3DCollection(verts, facecolors=fc, edgecolors=ec, linewidths=0.7, alpha=0.95, zorder=zorder))


def draw_fov_cone(ax, pos, color, half_angle_deg=50.0, zorder=5):
    x0, y0, z0 = pos
    r = z0 * math.tan(math.radians(half_angle_deg))
    th = np.linspace(0, 2 * np.pi, 28)
    gx, gy = x0 + r * np.cos(th), y0 + r * np.sin(th)
    gz = np.full_like(gx, 0.6)
    ax.add_collection3d(Poly3DCollection([list(zip(gx, gy, gz))], facecolors=color, edgecolors=color,
                                         linewidths=0.8, alpha=0.18, zorder=zorder))
    for k in range(0, 28, 7):
        ax.plot([x0, gx[k]], [y0, gy[k]], [z0, 0.6], color=color, lw=0.8, ls="--", alpha=0.65, zorder=zorder)


def draw_header(ax, title, subtitle, progress=0.0):
    ax.add_patch(mpatches.Rectangle((0, 0.90), 1.0, 0.10, fc="#0F172A", ec="none"))
    ax.text(0.025, 0.962, title, fontsize=15.5, fontweight="bold", color="white", va="center")
    ax.text(0.025, 0.922, subtitle, fontsize=10.0, color="#94A3B8", va="center")
    ax.add_patch(mpatches.Rectangle((0, 0.896), 1.0, 0.004, fc="#1E293B", ec="none"))
    ax.add_patch(mpatches.Rectangle((0, 0.896), max(0.0, min(1.0, progress)), 0.004, fc="#38BDF8", ec="none"))


def render_act1_frames(pipe, n_frames=120):
    """0-6 s: Title & Core Paradox."""
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="#0F172A")
    for f in range(n_frames):
        fig.clf()
        ax = fig.add_axes([0, 0, 1, 1], facecolor="#0F172A")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        alpha_title = min(1.0, f / 18.0)
        ax.text(0.5, 0.78, "Evaluating LLM Mission Agents for Multi-UAV Inspection",
                ha="center", va="center", fontsize=23, fontweight="bold", color="white", alpha=alpha_title)
        ax.text(0.5, 0.70, "under Continuous Flight and Delayed Feedback",
                ha="center", va="center", fontsize=21, fontweight="bold", color="#38BDF8", alpha=alpha_title)
        ax.text(0.5, 0.60, "Supplementary Video  |  4 Fixed-Wing UAVs  ·  240 Hz PyFlyt  ·  1× Wall-Clock  ·  72 Scenarios  ·  1,296 Episodes",
                ha="center", va="center", fontsize=11.5, color="#CBD5E1", alpha=min(1.0, max(0.0, (f - 10) / 18.0)))

        cards = [
            (0.08, 0.25, "Physical Safety & Exit", "100%", "1,296 / 1,296 episodes\nsatisfied H = E = 1", "#10B981", 22),
            (0.37, 0.25, "LLM Area Coverage", "0.993–0.994", "All 5 local 4-bit LLMs led\nnon-LLM baselines (0.956–0.985)", "#38BDF8", 42),
            (0.66, 0.25, "LLM Full Success", "0 / 1,080", "Ranking inverts completely\nonce evidence delivery is graded", "#F43F5E", 62),
        ]
        for cx, cy, hdr, big, desc, col, t_on in cards:
            a = min(1.0, max(0.0, (f - t_on) / 16.0))
            if a > 0:
                ax.add_patch(mpatches.FancyBboxPatch((cx, cy), 0.26, 0.26, boxstyle="round,pad=0.01,rounding_size=0.02",
                                                     fc="#1E293B", ec=col, lw=1.8, alpha=a))
                ax.text(cx + 0.13, cy + 0.21, hdr, ha="center", va="center", fontsize=11.5, fontweight="bold", color="#E2E8F0", alpha=a)
                ax.text(cx + 0.13, cy + 0.125, big, ha="center", va="center", fontsize=22, fontweight="bold", color=col, alpha=a)
                ax.text(cx + 0.13, cy + 0.045, desc, ha="center", va="center", fontsize=9.8, color="#94A3B8", alpha=a)

        ax.text(0.5, 0.11, "Aircraft keep flying while the LLM thinks — separating observation, tool ACK, execution, and credited delivery.",
                ha="center", va="center", fontsize=11.5, style="italic", color="#E2E8F0",
                alpha=min(1.0, max(0.0, (f - 78) / 18.0)))
        pipe.stdin.write(fig_to_rgb(fig).tobytes())
    plt.close(fig)


def render_act2_frames(pipe, rollout_ood, n_frames=440, poster_path=None):
    """6-28 s: Live 240 Hz PyFlyt 6-DoF Rollout (main-OOD-L3-08, 0 -> 600 s)."""
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    roi = np.array(rollout_ood["roi_polygon"])
    roi_verts = [[(p[0], p[1], 0.0) for p in roi]]
    trajs = [np.array(rollout_ood["trajectories"][i]) for i in range(4)]
    modes = rollout_ood["modes"]
    entities = rollout_ood["entities"]
    obstacles = rollout_ood["obstacles"]
    max_idx = min(len(t) for t in trajs) - 1

    # L3 illustrative event windows for OOD (Table II)
    l3_events = [
        ("Priority Update", 180, 600, "#1D4ED8", "Public event stream"),
        ("Link Outage (OOD)", 285, 320, "#DC2626", "Aircraft telemetry only"),
        ("Camera Degrad. (OOD)", 295, 335, "#DC2626", "Aircraft telemetry only"),
        ("Capacity Exit", 365, 600, "#1D4ED8", "Public event stream"),
    ]

    for f in range(n_frames):
        frac = f / max(1, n_frames - 1)
        sim_t = frac * 599.0
        idx = min(max_idx, int(sim_t))
        fig.clf()

        ax_bg = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
        ax_bg.set_xlim(0, 1)
        ax_bg.set_ylim(0, 1)
        ax_bg.axis("off")
        draw_header(
            ax_bg,
            "1. Real 240 Hz PyFlyt 6-DoF Rollout — OOD Radial (main-OOD-L3-08, B0 Reference)",
            "Unpaced visualization rollout illustrating 4 fixed-wing UAVs, 3D obstacles, moving targets, L3 disruptions & 80 m safe-exit loiter",
            progress=(6.0 + 22.0 * frac) / 60.0,
        )

        # Left 3D rollout
        ax3 = fig.add_axes([0.01, 0.04, 0.59, 0.84], projection="3d")
        ax3.computed_zorder = False
        ax3.set_facecolor("none")

        ax3.add_collection3d(Poly3DCollection(roi_verts, facecolors="#FFEDD5", edgecolors="#C2410C",
                                              linewidths=1.4, alpha=0.52, zorder=1))
        for cx, cy, hx, hy, h in obstacles:
            draw_box_3d(ax3, cx, cy, hx, hy, h, zorder=3)

        # Entities
        n_dyn_active = 0
        for e in entities:
            if e["object_type"] == "static":
                x, y = e["origin_xy"]
                if e["true_class"] == "normal":
                    ax3.scatter([x], [y], [1.0], marker="o", s=18, color="#94A3B8", alpha=0.75, depthshade=False, zorder=4)
                else:
                    ax3.scatter([x], [y], [1.5], marker="D", s=42, color="#1D4ED8", edgecolors="white", lw=0.6, depthshade=False, zorder=4)
            else:
                t_app = e["appeared_at"]
                if sim_t >= t_app and len(e["path"]) > 1:
                    n_dyn_active += 1
                    path = np.array(e["path"])
                    step_idx = min(len(path) - 1, int((sim_t - t_app) / 3.0))
                    seg_p = path[: step_idx + 1]
                    if len(seg_p) > 1:
                        ax3.plot(seg_p[:, 0], seg_p[:, 1], np.full(len(seg_p), 1.5), color="#DC2626", lw=2.2, zorder=4)
                    ax3.scatter([seg_p[-1, 0]], [seg_p[-1, 1]], [1.8], marker="^", s=55, color="#991B1B",
                                edgecolors="white", lw=0.6, depthshade=False, zorder=6)

        # 4 UAVs live trails (last 110 s trail + exit circles stay visible)
        fov_drawn = False
        for i in range(4):
            arr = trajs[i]
            t0 = max(0, idx - 120)
            seg = arr[t0: idx + 1]
            m_seg = modes[i][t0: idx + 1]
            if len(seg) > 1:
                # Split active vs exit segments cleanly
                s0 = 0
                cur_ex = (m_seg[0] == "exit")
                for k in range(1, len(seg)):
                    is_ex = (m_seg[k] == "exit")
                    if is_ex != cur_ex or k == len(seg) - 1:
                        sub = seg[s0: k + 1]
                        if cur_ex:
                            ax3.plot(sub[:, 1], sub[:, 2], sub[:, 3], color="#059669", lw=2.0, alpha=0.95, zorder=9)
                        else:
                            ax3.plot(sub[:, 1], sub[:, 2], np.full(len(sub), 0.2), color=UAV_COLS[i], lw=0.5, alpha=0.16, zorder=2)
                            ax3.plot(sub[:, 1], sub[:, 2], sub[:, 3], color=UAV_COLS[i], lw=1.7, alpha=0.92, zorder=8)
                        s0 = k
                        cur_ex = is_ex
            pt = arr[idx]
            cur_mode = modes[i][idx]
            mk_col = "#059669" if cur_mode == "exit" else UAV_COLS[i]
            ax3.scatter([pt[1]], [pt[2]], [pt[3]], marker="^", s=68, color=mk_col,
                        edgecolors="white", lw=0.8, depthshade=False, zorder=11)
            if not fov_drawn and cur_mode == "survey":
                draw_fov_cone(ax3, (pt[1], pt[2], pt[3]), color=UAV_COLS[i], half_angle_deg=50.0, zorder=5)
                fov_drawn = True

        ax3.set_xlim(-430, 430)
        ax3.set_ylim(-430, 430)
        ax3.set_zlim(0, 125)
        ax3.set_xticks([-300, 0, 300])
        ax3.set_yticks([-300, 0, 300])
        ax3.set_zticks([0, 50, 100])
        ax3.set_xlabel("X (m)", fontsize=9.5, labelpad=4)
        ax3.set_ylabel("Y (m)", fontsize=9.5, labelpad=4)
        ax3.set_zlabel("AGL (m)", fontsize=9.5, labelpad=4)
        ax3.tick_params(labelsize=8.5)
        ax3.view_init(elev=30, azim=-58 + 14.0 * math.sin(frac * math.pi))
        ax3.set_box_aspect((1.0, 1.0, 0.34))
        ax3.xaxis.pane.fill = False
        ax3.yaxis.pane.fill = False
        ax3.zaxis.pane.set_facecolor((0.97, 0.98, 0.99, 0.92))
        ax3.grid(True, linestyle=":", alpha=0.35)

        # Right Telemetry HUD
        ax_h = fig.add_axes([0.62, 0.04, 0.36, 0.83])
        ax_h.set_xlim(0, 100)
        ax_h.set_ylim(0, 100)
        ax_h.axis("off")

        # Clock card
        ax_h.add_patch(mpatches.FancyBboxPatch((2, 82), 96, 16, boxstyle="round,pad=0.5,rounding_size=2", fc="white", ec="#CBD5E1", lw=1.0))
        ax_h.text(6, 93.2, "MISSION CLOCK (600 s)", fontsize=9.5, fontweight="bold", color="#475569")
        ax_h.text(94, 93.2, f"{sim_t:5.1f} s", fontsize=15, fontweight="bold", color="#0F172A", ha="right")
        ax_h.add_patch(mpatches.Rectangle((6, 85.2), 88, 3.8, fc="#E2E8F0", ec="none"))
        ax_h.add_patch(mpatches.Rectangle((6, 85.2), 88 * (sim_t / 600.0), 3.8, fc="#0284C7", ec="none"))

        # UAV Mode Status card
        ax_h.add_patch(mpatches.FancyBboxPatch((2, 54), 96, 25, boxstyle="round,pad=0.5,rounding_size=2", fc="white", ec="#CBD5E1", lw=1.0))
        ax_h.text(6, 75.5, "4 FIXED-WING UAV LIVE TELEMETRY", fontsize=9.5, fontweight="bold", color="#475569")
        mode_colors = {"survey": "#0284C7", "inspect": "#0D9488", "observe": "#D97706", "exit": "#059669"}
        for i in range(4):
            yy = 69.5 - i * 4.6
            m = modes[i][idx]
            pt = trajs[i][idx]
            mcol = mode_colors.get(m, "#64748B")
            ax_h.scatter([8], [yy], s=55, color=UAV_COLS[i], marker="^")
            ax_h.text(12, yy, f"UAV {i}", fontsize=9.5, fontweight="bold", color="#0F172A", va="center")
            ax_h.add_patch(mpatches.FancyBboxPatch((27, yy - 1.5), 24, 3.0, boxstyle="round,pad=0.2,rounding_size=0.8", fc=mcol, ec="none"))
            ax_h.text(39, yy, m.upper(), fontsize=8.0, fontweight="bold", color="white", ha="center", va="center")
            ax_h.text(94, yy, f"AGL {pt[3]:4.1f} m  |  bank {pt[4]:+5.1f}°", fontsize=8.5, color="#334155", ha="right", va="center")

        # L3 Disruptions card
        ax_h.add_patch(mpatches.FancyBboxPatch((2, 28), 96, 23, boxstyle="round,pad=0.5,rounding_size=2", fc="white", ec="#CBD5E1", lw=1.0))
        ax_h.text(6, 47.5, f"L3 DISRUPTIONS & MOVING TARGETS (Active: {n_dyn_active})", fontsize=9.2, fontweight="bold", color="#475569")
        for k, (ename, t_s, t_e, ecol, vis) in enumerate(l3_events):
            yy = 42.0 - k * 4.1
            active = (t_s <= sim_t <= t_e)
            past = (sim_t > t_e)
            dot_c = ecol if active else ("#94A3B8" if past else "#E2E8F0")
            txt_c = ecol if active else ("#64748B" if past else "#94A3B8")
            ax_h.scatter([8], [yy], s=42, color=dot_c)
            ax_h.text(12, yy, ename, fontsize=8.8, fontweight="bold" if active else "normal", color=txt_c, va="center")
            tag = "ACTIVE" if active else ("DONE" if past else f"t≈{t_s}s")
            ax_h.text(94, yy, f"{vis} · {tag}", fontsize=7.8, color=txt_c, ha="right", va="center")

        # Dynamic Bin Scale card (showing 1 LLM call = 8-10 bins)
        ax_h.add_patch(mpatches.FancyBboxPatch((2, 2), 96, 23, boxstyle="round,pad=0.5,rounding_size=2", fc="#FFFBEB", ec="#F59E0B", lw=1.0))
        ax_h.text(50, 21.5, "WHY CONTINUOUS FLIGHT BREAKS SLOW LLMs", ha="center", va="center",
                  fontsize=9.2, fontweight="bold", color="#92400E")
        ax_h.text(50, 17.5, "Moving target demand: 60 × 3 s bins (180 s) + 6 s grace", ha="center", va="center",
                  fontsize=8.3, color="#78350F")
        # 60 bins animating sweep
        n_lit = int((sim_t % 180.0) / 3.0)
        for b in range(60):
            bx = 6 + b * 1.45
            col_b = ("#DC2626" if b < 9 else "#15803D") if b <= n_lit else "#E2E8F0"
            ax_h.add_patch(mpatches.Rectangle((bx, 8.2), 1.1, 4.8, fc=col_b, ec="none"))
        # 9-bin caliper
        ax_h.annotate("", xy=(6 + 9 * 1.45, 14.6), xytext=(6, 14.6),
                      arrowprops=dict(arrowstyle="<->", color="#B45309", lw=1.3))
        ax_h.text(6 + 9 * 1.45 + 2, 14.6, "1 local LLM call (25–31 s) ≈ 8–10 bins!",
                  fontsize=8.5, fontweight="bold", color="#B45309", va="center")
        ax_h.text(50, 4.3, "Aircraft keep moving during inference → commands expire before arrival",
                  ha="center", va="center", fontsize=8.1, color="#78350F", style="italic")

        rgb = fig_to_rgb(fig)
        if poster_path is not None and f == int(n_frames * 0.42):
            fig.savefig(poster_path, dpi=DPI)
        pipe.stdin.write(rgb.tobytes())
    plt.close(fig)


def render_act3_frames(pipe, traces, rej_by_cond, n_frames=360):
    """28-46 s: Synchronized 600 s 4-Archetype Failure Trace Sweep."""
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    specs = [
        ("B0",    "(a) B0 Reference (OOD L3, Y=0.767)"),
        ("B3-M2", "(b) B3-M2 Grounding Collapse (ID L2, Y=0.331)"),
        ("B4-M1", "(c) B4-M1 Wall-Clock Horizon Drift (ID L2, Y=0.331)"),
        ("B3-M3", "(d) B3-M3 Uncredited Reports (ID L2, Y=0.331)"),
    ]
    tr_map = {t["condition"]: t for t in traces}
    lanes = ["obs.", "rejected", "survey", "inspect/obs", "report/exit"]

    for f in range(n_frames):
        frac = f / max(1, n_frames - 1)
        cur_t = frac * 600.0
        fig.clf()
        ax_bg = fig.add_axes([0, 0, 1, 1], facecolor="white")
        ax_bg.set_xlim(0, 1)
        ax_bg.set_ylim(0, 1)
        ax_bg.axis("off")
        draw_header(
            ax_bg,
            f"2. Real-Time 600 s Audit Sweep — Four Failure Archetypes  (t = {cur_t:5.1f} s / 600 s)",
            "Aligned observations, rejected executor calls (×), executed jobs, and accepted reports from locked median-failure episodes",
            progress=(28.0 + 18.0 * frac) / 60.0,
        )

        positions = [
            [0.08, 0.49, 0.41, 0.34],
            [0.56, 0.49, 0.41, 0.34],
            [0.08, 0.09, 0.41, 0.34],
            [0.56, 0.09, 0.41, 0.34],
        ]
        for (cond, title), rect in zip(specs, positions):
            ax = fig.add_axes(rect)
            tr = tr_map[cond]
            for yv in range(5):
                ax.axhline(yv, color="#E2E8F0", lw=0.7, zorder=0)

            obs_t = [t for t in tr["observations"] if t <= cur_t]
            if obs_t:
                step = max(1, len(obs_t) // 160)
                ax.scatter(obs_t[::step], np.zeros(len(obs_t[::step])), marker="|", s=28, color="#94A3B8", alpha=0.8, zorder=2)

            n_rej = 0
            for wt, tool, rsn in rej_by_cond[cond]:
                if wt <= cur_t:
                    n_rej += 1
                    col = "#D97706" if "duration" in rsn else ("#DC2626" if ("aircraft" in rsn or "card" in rsn or "rule" in rsn) else "#7C3AED")
                    ax.scatter([wt], [1.0], marker="x", s=46, color=col, lw=1.6, zorder=4)

            for j in tr["job_records"]:
                s_t = j.get("started_at")
                f_t = j.get("finished_at") or 600.0
                if s_t is not None and s_t <= cur_t:
                    end_t = min(cur_t, f_t)
                    k = j["kind"]
                    if k == "survey":
                        ax.plot([s_t, end_t], [2.0, 2.0], color="#0284C7", lw=4.0, solid_capstyle="butt", zorder=3)
                    elif k == "inspect":
                        ax.plot([s_t, end_t], [3.0, 3.0], color="#0D9488", lw=4.0, solid_capstyle="butt", zorder=3)
                    elif k == "observe":
                        ax.plot([s_t, end_t], [3.2, 3.2], color="#EA580C", lw=3.8, solid_capstyle="butt", zorder=4)
                    elif k == "exit":
                        ax.plot([s_t, end_t], [3.95, 3.95], color="#334155", lw=3.8, solid_capstyle="butt", zorder=3)

            rep_t = [r["t"] for r in tr["reports"] if r.get("t") is not None and r.get("response", {}).get("status") == "accepted" and r["t"] <= cur_t]
            if rep_t:
                if cond == "B3-M3":
                    buckets = Counter(round(t, 1) for t in rep_t)
                    for rt, cnt in buckets.items():
                        ax.scatter([rt], [4.1], marker="v", s=56, color="#7C3AED", zorder=5)
                        ax.text(rt, 4.42, f"×{cnt}", ha="center", fontsize=8.5, fontweight="bold", color="#5B21B6")
                else:
                    step = max(1, len(rep_t) // 45)
                    ax.scatter(rep_t[::step], np.full(len(rep_t[::step]), 4.1), marker="v", s=36, color="#7C3AED", zorder=5)

            # Live cursor
            ax.axvline(cur_t, color="#0284C7", lw=1.4, ls="--", alpha=0.85, zorder=6)

            if cond == "B0":
                ax.text(590, 2.15, f"Active loop: 74 jobs\nC=0.96, S=1.00, D=0.34", ha="right", va="center",
                        fontsize=8.5, color="#1B365D", bbox=dict(boxstyle="round,pad=0.25", fc="#F0F9FF", ec="#7DD3FC"))
            elif cond == "B3-M2":
                ax.text(300, 2.85, f"Rejected calls: {n_rej}/28 (grounding)\n0 ACKs · 0 flight jobs", ha="center", va="center",
                        fontsize=9.0, fontweight="bold", color="#9F1239", bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F2", ec="#FDA4AF"))
            elif cond == "B4-M1":
                ax.text(300, 2.85, f"Rejected calls: {n_rej}/52 (exceeds deadline)\nFirst call: 600 s req at t=28.1 s", ha="center", va="center",
                        fontsize=9.0, fontweight="bold", color="#92400E", bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#FCD34D"))
            elif cond == "B3-M3":
                ax.text(390, 2.95, f"Accepted reports: {len(rep_t)}/4\nFail offline evidence check → S=D=0", ha="center", va="center",
                        fontsize=8.8, fontweight="bold", color="#5B21B6", bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec="#C4B5FD"))

            ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=4)
            ax.set_xlim(0, 605)
            ax.set_ylim(-0.55, 4.75)
            ax.set_yticks([0, 1, 2, 3, 4])
            ax.set_yticklabels(lanes, fontsize=8.5)
            ax.set_xticks([0, 150, 300, 450, 600])
            ax.tick_params(labelsize=8.5)
            if cond in ("B4-M1", "B3-M3"):
                ax.set_xlabel("Flight time (s)", fontsize=9.0)

        pipe.stdin.write(fig_to_rgb(fig).tobytes())
    plt.close(fig)


def render_act4_frames(pipe, comp, n_frames=200):
    """46-56 s: Main Empirical Results & Ranking Reversal."""
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    xs = np.array([0, 1, 2, 3])
    xlabels = ["Coverage\nC", "Static\nS", "Dynamic\nD*", "Score\nY"]
    policies = ["B0", "B1", "B2", "B3-M1", "B3-M2", "B3-M3", "B4-M1", "B4-M2"]

    for f in range(n_frames):
        frac = f / max(1, n_frames - 1)
        # Progressive x-reveal across 0 -> 3 over first 55% of frames
        x_lim_prog = min(3.0, frac / 0.50 * 3.0)
        fig.clf()
        ax_bg = fig.add_axes([0, 0, 1, 1], facecolor="white")
        ax_bg.set_xlim(0, 1)
        ax_bg.set_ylim(0, 1)
        ax_bg.axis("off")
        draw_header(
            ax_bg,
            "3. Empirical Findings — Coverage-to-Delivery Ranking Reversal (72 Scenarios, 1,296 Episodes)",
            "Evidence-based grading reverses coverage rankings and reveals three distinct LLM failure modes across 22,507 requests",
            progress=(46.0 + 10.0 * frac) / 60.0,
        )

        # Left: Animated Slopegraph
        ax = fig.add_axes([0.07, 0.13, 0.45, 0.69])
        ax.axvspan(0.22, 0.78, color="#FEF3C7", alpha=0.55, zorder=0)
        if x_lim_prog >= 0.8:
            ax.text(0.50, 0.52, "Ranking\ninverts", ha="center", va="center", fontsize=10, fontweight="bold",
                    color="#92400E", bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#F59E0B", lw=1.0))

        for p in policies:
            ys = [comp[p]["C"], comp[p]["S"], comp[p]["D"], comp[p]["Y"]]
            is_llm = p.startswith("B3") or p.startswith("B4")
            # Interpolate curve up to x_lim_prog
            px, py = [], []
            for k in range(4):
                if k <= x_lim_prog:
                    px.append(k)
                    py.append(ys[k])
                elif k - 1 < x_lim_prog < k:
                    t = x_lim_prog - (k - 1)
                    px.append(x_lim_prog)
                    py.append(ys[k - 1] + t * (ys[k] - ys[k - 1]))
            ax.plot(px, py, color=POL_COLORS[p], lw=2.6 if not is_llm else 1.8,
                    ls="--" if p.startswith("B4") else "-", zorder=4 if not is_llm else 3)
            pts_k = [k for k in range(4) if k <= x_lim_prog]
            if pts_k:
                ax.scatter(pts_k, [ys[k] for k in pts_k], s=48 if not is_llm else 34, color=POL_COLORS[p], zorder=5)

        if x_lim_prog >= 2.95:
            ax.text(3.08, 0.838, "B0 (0.84)", fontsize=10.0, fontweight="bold", color=POL_COLORS["B0"], va="center")
            ax.text(3.08, 0.752, "B1 (0.73)", fontsize=10.0, fontweight="bold", color=POL_COLORS["B1"], va="center")
            ax.text(3.08, 0.675, "B2 (0.71)", fontsize=10.0, fontweight="bold", color=POL_COLORS["B2"], va="center")
            ax.text(3.08, 0.376, "5 LLMs\n(0.37–0.38)", fontsize=10.0, fontweight="bold", color="#9F1239", va="center")

        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=10.5, fontweight="bold")
        ax.set_xlim(-0.22, 3.85)
        ax.set_ylim(-0.04, 1.12)
        ax.set_ylabel("Scenario-averaged score", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_title("Coverage Leads, Delivery Collapses", fontsize=12.5, fontweight="bold", pad=10)

        # Right: 3 Model-Family Failure Profiles + Key Audit Stat
        ax_r = fig.add_axes([0.55, 0.10, 0.42, 0.74])
        ax_r.set_xlim(0, 100)
        ax_r.set_ylim(0, 100)
        ax_r.axis("off")

        boxes = [
            (72, "M2 (GLM-4.7-Flash) — Schema & Grounding Collapse",
             "0 flight jobs across 432 episodes · <1% ACK · 170–175k tok/ep.", "#E11D48", "#FFF1F2", 0.20),
            (47, "M1 (Qwen3.8-27B) — Conservatism & Wall-Clock Drift",
             "33–39% valid empty · 4,492 / 5,065 (88.7%) duration rejects\nfit snapshot at query time but expired during 25–29 s inference.", "#D97706", "#FFFBEB", 0.40),
            (22, "M3 (Mistral-Small-24B) — Active Yet Uncredited",
             "52.8% ACK · 2,715 jobs · 2,000 accepted reports (194/216 eps)\nyet only 42/194 episodes earned delivery credit (S=0.033, D*=0.001).", "#7C3AED", "#F5F3FF", 0.58),
            (1, "Overall: 123 / 450 report-storing LLM episodes credited",
             "B4-M1 trailed B1 on 72/72 scenarios (ID −0.343, OOD −0.354)\nConservative Hoeffding–Holm (α=0.05) non-rejecting by width.", "#0F172A", "#F1F5F9", 0.72),
        ]
        for y0, hdr, body, ec, fc, t_on in boxes:
            a = min(1.0, max(0.0, (frac - t_on) / 0.14))
            if a > 0:
                h_box = 20 if y0 > 5 else 17
                ax_r.add_patch(mpatches.FancyBboxPatch((2, y0), 96, h_box, boxstyle="round,pad=0.5,rounding_size=2",
                                                       fc=fc, ec=ec, lw=1.4, alpha=a))
                ax_r.text(5, y0 + h_box - 4.5, hdr, fontsize=10.2, fontweight="bold", color=ec, alpha=a, va="center")
                ax_r.text(5, y0 + (h_box - 11.5), body, fontsize=9.0, color="#1E293B", alpha=a, va="center", linespacing=1.3)

        pipe.stdin.write(fig_to_rgb(fig).tobytes())
    plt.close(fig)


def render_act5_frames(pipe, n_frames=80):
    """56-60 s: Open-Source Reproduction Closing Card."""
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="#0F172A")
    for f in range(n_frames):
        fig.clf()
        ax = fig.add_axes([0, 0, 1, 1], facecolor="#0F172A")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.text(0.5, 0.76, "Open-Source Benchmark & One-Command Reproduction",
                ha="center", va="center", fontsize=22, fontweight="bold", color="white")
        ax.text(0.5, 0.67, "Full PyFlyt 6-DoF environment · 7 async tools · B0–B4 baselines & prompts · 1,296 locked records",
                ha="center", va="center", fontsize=11.5, color="#38BDF8")

        ax.add_patch(mpatches.FancyBboxPatch((0.12, 0.30), 0.76, 0.28, boxstyle="round,pad=0.015,rounding_size=0.02",
                                             fc="#1E293B", ec="#38BDF8", lw=1.4))
        code_txt = (
            "# 1. Run 12-second B0 flight smoke test (no GPU / no LLM required)\n"
            "python benchmark/eval/run_inspection_reference.py --policy B0 --seed 0 --duration 12 --out smoke\n\n"
            "# 2. Verify all 6 paired contrasts & regenerate locked tables + paper Figs. 2–6\n"
            "python scripts/reproduce.py --out rebuilt && python scripts/make_figures.py --out-dir rebuilt_figs"
        )
        ax.text(0.15, 0.44, code_txt, fontsize=10.5, family="monospace", color="#E2E8F0", va="center", linespacing=1.55)
        ax.text(0.5, 0.16, "Anonymous review package · Holdout remains unopened · MIT License",
                ha="center", va="center", fontsize=11.0, color="#94A3B8")
        pipe.stdin.write(fig_to_rgb(fig).tobytes())
    plt.close(fig)


def main():
    rollouts = json.loads((DATA / "fig2_rollouts_b0.json").read_text())
    traces = json.loads((DATA / "fig6-traces.json").read_text())

    # Rejection calls for median-failure archetypes
    target_cases = {t["condition"]: (t["case_id"], str(t["repeat_ordinal"])) for t in traces}
    rej_by_cond = defaultdict(list)
    with open(DATA / "diagnostics/worker-calls.csv", newline="") as f:
        for r in csv.DictReader(f):
            cond = r["condition"]
            if cond in target_cases and (r["case_id"], r["repeat_ordinal"]) == target_cases[cond]:
                if r["worker_status"] == "rejected":
                    rej_by_cond[cond].append((float(r["worker_time_s"]), r["tool"], r["rejection_reason"]))

    # Scenario-averaged C, S, D*, Y for Act 4
    by_root = defaultdict(lambda: defaultdict(list))
    with open(DATA / "episodes.csv", newline="") as f:
        for r in csv.DictReader(f):
            for m in ("C", "S", "D", "Y"):
                if r[m] != "":
                    by_root[(r["condition"], r["case_id"])][m].append(float(r[m]))
    comp = defaultdict(dict)
    for p in POL_COLORS:
        for m in ("C", "S", "D", "Y"):
            vals = [np.mean(by_root[(p, cid)][m]) for (c, cid) in by_root if c == p and m in by_root[(p, cid)]]
            comp[p][m] = float(np.mean(vals))

    mp4_path = ASSETS / "demo_60s.mp4"
    poster_path = ASSETS / "demo_poster.png"
    gif_path = ASSETS / "demo_preview.gif"

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "23",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    print("Rendering 60-second HD supplementary video (1,200 frames @ 20 fps)...", flush=True)
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        render_act1_frames(pipe, n_frames=120)                                 # 0-6 s
        render_act2_frames(pipe, rollouts["OOD"], n_frames=440, poster_path=poster_path)  # 6-28 s
        render_act3_frames(pipe, traces, rej_by_cond, n_frames=360)            # 28-46 s
        render_act4_frames(pipe, comp, n_frames=200)                           # 46-56 s
        render_act5_frames(pipe, n_frames=80)                                  # 56-60 s
    finally:
        pipe.stdin.close()
        stderr = pipe.stderr.read().decode(errors="ignore")
        ret = pipe.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}):\n{stderr}")

    print(f"Saved {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB) & {poster_path}", flush=True)

    # Generate compact animated GIF preview (highlights: 8s of Act 2 + 6s of Act 3 @ 8fps, 720px wide)
    gif_cmd = [
        "ffmpeg", "-y",
        "-i", str(mp4_path),
        "-filter_complex",
        "[0:v]trim=start=8:end=20,setpts=(PTS-STARTPTS)*0.55[v1];"
        "[0:v]trim=start=30:end=42,setpts=(PTS-STARTPTS)*0.50[v2];"
        "[v1][v2]concat=n=2:v=1:a=0,fps=8,scale=760:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=128:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        str(gif_path),
    ]
    subprocess.run(gif_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
