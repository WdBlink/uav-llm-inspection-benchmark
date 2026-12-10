#!/usr/bin/env python3
"""Aggregate EAAI Study 1 (locked) + Study 2/3 (campaign_v1) results into tables & vector figures.

Outputs under <out_dir>:
  - tables/table_cross_model.csv & .tex
  - tables/table_ablation.csv & .tex
  - tables/table_guard_interventions.csv & .tex
  - figures/figE1_cross_model_uplift.{pdf,png}
  - figures/figE2_ablation_waterfall.{pdf,png}
  - figures/figE3_guard_interventions_and_latency.{pdf,png}
  - figures/figE4_graphical_abstract.{pdf,png}
  - EAAI_EXPERIMENT_SUMMARY.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCKED_EPISODES_CSV = ROOT / "paper/revisions/inspection-ral-review-v4/reviewer-materials/data/episodes.csv"
CAMPAIGN_ROOT = ROOT / "experiments/eaai/campaign_v1"

STRATIFIED_15 = [
    "main-ID-L1-00", "main-ID-L1-01", "main-ID-L1-02",
    "main-ID-L2-00", "main-ID-L2-01", "main-ID-L2-02",
    "main-ID-L3-00", "main-ID-L3-01", "main-ID-L3-02",
    "main-OOD-L2-00", "main-OOD-L2-01", "main-OOD-L2-02",
    "main-OOD-L3-00", "main-OOD-L3-01", "main-OOD-L3-02",
]

STRATIFIED_25 = sorted(STRATIFIED_15 + [
    "main-ID-L1-03", "main-ID-L1-04",
    "main-ID-L2-03", "main-ID-L2-04",
    "main-ID-L3-03", "main-ID-L3-04",
    "main-OOD-L2-03", "main-OOD-L2-04",
    "main-OOD-L3-03", "main-OOD-L3-04",
])


def _flt(v):
    if v is None or v == "" or str(v).lower() == "none":
        return None
    return float(v)


def _mean_ci(vals: list[float], n_boot: int = 4000, seed: int = 2026) -> tuple[float, float, float]:
    if not vals:
        return (float("nan"), float("nan"), float("nan"))
    mu = float(np.mean(vals))
    if len(vals) == 1:
        return (mu, mu, mu)
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (mu, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)])


def _paired_sign_flip_p(diffs: list[float], n_perm: int = 20000, seed: int = 2026) -> float:
    if not diffs:
        return 1.0
    obs = abs(sum(diffs) / len(diffs))
    if obs == 0.0:
        return 1.0
    n = len(diffs)
    if n <= 16:
        # Exact two-sided paired permutation test (2^n)
        ge = 0
        total = 1 << n
        for mask in range(total):
            s = sum(d if (mask & (1 << i)) else -d for i, d in enumerate(diffs))
            if abs(s / n) >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s / n) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def load_locked_subset(cases: set[str]) -> dict[str, dict[str, dict]]:
    """Return {condition: {case_id: mean_metrics}} from Study 1 locked episodes.csv + worker-calls.csv."""
    raw = defaultdict(lambda: defaultdict(list))
    with LOCKED_EPISODES_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["case_id"] in cases:
                raw[r["condition"]][r["case_id"]].append(r)

    # Also load exact locked worker ACKs/rejects for LLM conditions on the same subset
    wc_path = LOCKED_EPISODES_CSV.parent / "diagnostics/worker-calls.csv"
    wc_counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    if wc_path.is_file():
        with wc_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("case_id") in cases:
                    st = r.get("worker_status") or r.get("status") or ""
                    if st == "accepted":
                        wc_counts[r["condition"]][r["case_id"]][0] += 1
                    elif st == "rejected":
                        wc_counts[r["condition"]][r["case_id"]][1] += 1

    out = {}
    for cond, by_case in raw.items():
        out[cond] = {}
        for cid, rows in by_case.items():
            d_vals = [_flt(r["D"]) for r in rows if _flt(r["D"]) is not None]
            ack_tot, rej_tot = wc_counts[cond][cid]
            has_wc = (ack_tot + rej_tot) > 0
            out[cond][cid] = {
                "case_id": cid,
                "domain": rows[0]["domain"],
                "level": int(rows[0]["level"]),
                "C": mean(_flt(r["C"]) for r in rows),
                "S": mean(_flt(r["S"]) for r in rows),
                "D": mean(d_vals) if d_vals else None,
                "Q": mean(_flt(r["Q"]) for r in rows),
                "H": mean(_flt(r["H"]) for r in rows),
                "E": mean(_flt(r["E"]) for r in rows),
                "Y": mean(_flt(r["Y"]) for r in rows),
                "SR": mean(_flt(r["SR"]) for r in rows),
                "tool_acks": ack_tot if has_wc else None,
                "tool_rejects": rej_tot if has_wc else None,
                "mean_latency_s": None,
                "guard_stats": {},
            }
    return out


def load_suite(suite_dir: Path, valid_cases: set[str]) -> dict[str, dict[str, dict]]:
    """Load valid completed episodes directly from <suite_dir>/*/summary.json."""
    out = defaultdict(dict)
    if not suite_dir.is_dir():
        return {}
    for sp in sorted(suite_dir.glob("*/summary.json")):
        s = json.loads(sp.read_text(encoding="utf-8"))
        cid = s.get("case_id")
        if cid not in valid_cases:
            continue
        if s.get("status") != "completed" or float(s.get("simulated_seconds") or 0.0) < 599.0:
            continue
        if int(s.get("responses_completed") or 0) == 0 and int(s.get("runtime_failures") or 0) > 0:
            continue
        sc = s.get("score") or {}
        out[s["condition"]][cid] = {
            "case_id": cid,
            "domain": s["domain"],
            "level": int(s["level"]),
            "model": s["model"],
            "C": _flt(sc.get("C")),
            "S": _flt(sc.get("S")),
            "D": _flt(sc.get("D")),
            "Q": _flt(sc.get("Q")),
            "H": _flt(sc.get("H")),
            "E": _flt(sc.get("E")),
            "Y": _flt(sc.get("Y")),
            "SR": _flt(sc.get("SR")),
            "max_clock_lag_s": _flt(s.get("max_clock_lag_seconds")),
            "requests_sent": int(s.get("requests_sent") or 0),
            "responses_completed": int(s.get("responses_completed") or 0),
            "format_failures": int(s.get("format_failures") or 0),
            "runtime_failures": int(s.get("runtime_failures") or 0),
            "mean_latency_s": _flt(s.get("mean_latency_s")),
            "total_tokens": int(s.get("total_tokens") or 0),
            "tool_acks": int(s.get("tool_acks") or 0),
            "tool_rejects": int(s.get("tool_rejects") or 0),
            "guard_stats": s.get("guard_stats") or {},
        }
    return dict(out)


def summarize_records(by_case: dict[str, dict]) -> dict:
    recs = list(by_case.values())
    n = len(recs)
    if n == 0:
        return {"n": 0}
    c_vals = [r["C"] for r in recs if r["C"] is not None]
    s_vals = [r["S"] for r in recs if r["S"] is not None]
    d_vals = [r["D"] for r in recs if r["D"] is not None]
    y_vals = [r["Y"] for r in recs if r["Y"] is not None]
    sr_vals = [r["SR"] for r in recs if r["SR"] is not None]
    lat_vals = [r["mean_latency_s"] for r in recs if r["mean_latency_s"] is not None]
    acks = sum(r["tool_acks"] for r in recs if r["tool_acks"] is not None)
    rejs = sum(r["tool_rejects"] for r in recs if r["tool_rejects"] is not None)
    has_tools = any(r["tool_acks"] is not None for r in recs)
    rej_rate = (rejs / (acks + rejs)) if (has_tools and (acks + rejs) > 0) else None
    fmt_fail = sum(r.get("format_failures", 0) for r in recs)
    resp_ok = sum(r.get("responses_completed", 0) for r in recs)
    gstats = defaultdict(int)
    for r in recs:
        for k, v in (r.get("guard_stats") or {}).items():
            gstats[k] += int(v)
    return {
        "n": n,
        "n_dyn": len(d_vals),
        "C": mean(c_vals),
        "S": mean(s_vals),
        "S_ci": _mean_ci(s_vals),
        "D_star": mean(d_vals) if d_vals else None,
        "D_ci": _mean_ci(d_vals) if d_vals else None,
        "Y": mean(y_vals),
        "Y_ci": _mean_ci(y_vals),
        "SR_rate": mean(sr_vals),
        "H_rate": mean(r["H"] for r in recs),
        "E_rate": mean(r["E"] for r in recs),
        "mean_latency_s": mean(lat_vals) if lat_vals else None,
        "tool_acks": acks if has_tools else None,
        "tool_rejects": rejs if has_tools else None,
        "rej_rate": rej_rate,
        "format_failures": fmt_fail if has_tools else None,
        "responses_completed": resp_ok if has_tools else None,
        "guard_stats": dict(gstats),
    }


def _fmt(v, digits=3):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def _pct(v, digits=1):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100.0 * v:.{digits}f}%"


def set_pub_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def make_fig_e1(cross_rows: list[dict], out_dir: Path):
    """Fig. E1: Cross-model B4 vs B5 uplift on S, D*, Y, and Tool Rejection Rate."""
    set_pub_style()
    llm_groups = []
    for label, b4_key, b5_key in [
        ("GLM-4.7-Flash\nLocal 4-bit (M2)", "M2-B4 (locked)", "M2-B5"),
        ("Qwen3.8-27B\nLocal 4-bit (M1)", "M1-B4 (locked)", "M1-B5"),
        ("Qwen4-35B\nLocal Q4 MoE", "Qwen4-B4 (15)", "Qwen4-B5 (15)"),
        ("MiniMax-M4\nCloud Frontier", "MiniMax-B4", "MiniMax-B5"),
    ]:
        r4 = next((r for r in cross_rows if r["id"] == b4_key and r["n"] > 0), None)
        r5 = next((r for r in cross_rows if r["id"] == b5_key and r["n"] > 0), None)
        if r4 and r5:
            llm_groups.append((f"{label}\n(n={r5['n']})", r4, r5))

    if not llm_groups:
        return

    b0 = next((r for r in cross_rows if r["id"] == "B0 (locked)"), None)
    b1 = next((r for r in cross_rows if r["id"] == "B1 (locked)"), None)
    b2 = next((r for r in cross_rows if r["id"] == "B2 (locked)"), None)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    x = np.arange(len(llm_groups))
    w = 0.34
    c_b4, c_b5 = "#94A3B8", "#0F766E"
    c_b5_y = "#1D4ED8"

    # Panel (a): Static Delivery S
    ax = axes[0]
    s4 = [g[1]["S"] for g in llm_groups]
    s5 = [g[2]["S"] for g in llm_groups]
    b4_bars = ax.bar(x - w / 2, s4, w, color=c_b4, label="Raw B4", edgecolor="#475569", linewidth=0.7)
    b5_bars = ax.bar(x + w / 2, s5, w, color=c_b5, label="Guarded B5 (G1+G2+G3)", edgecolor="#115E59", linewidth=0.7)
    if b0:
        ax.axhline(b0["S"], color="#0F172A", ls="--", lw=1.1, label=f"B0 Ref ({b0['S']:.2f})")
    if b2:
        ax.axhline(b2["S"], color="#D97706", ls=":", lw=1.2, label=f"B2 Priority ({b2['S']:.2f})")
    for bars in (b4_bars, b5_bars):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in llm_groups], fontsize=7.8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Static target delivery (S)")
    ax.set_title("(a) Verified Static Delivery (S)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Overall Score Y
    ax = axes[1]
    y4 = [g[1]["Y"] for g in llm_groups]
    y5 = [g[2]["Y"] for g in llm_groups]
    ax.bar(x - w / 2, y4, w, color=c_b4, label="Raw B4", edgecolor="#475569", linewidth=0.7)
    ax.bar(x + w / 2, y5, w, color=c_b5_y, label="Guarded B5", edgecolor="#1E3A8A", linewidth=0.7)
    if b0:
        ax.axhline(b0["Y"], color="#0F172A", ls="--", lw=1.1, label=f"B0 Ref ({b0['Y']:.2f})")
    if b1:
        ax.axhline(b1["Y"], color="#7C3AED", ls="-.", lw=1.1, label=f"B1 Auction ({b1['Y']:.2f})")
    if b2:
        ax.axhline(b2["Y"], color="#D97706", ls=":", lw=1.2, label=f"B2 Priority ({b2['Y']:.2f})")
    for idx_g, (h4, h5) in enumerate(zip(y4, y5)):
        ax.text(x[idx_g] - w / 2, h4 + 0.015, f"{h4:.2f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(x[idx_g] + w / 2, h5 + 0.015, f"{h5:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E3A8A")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in llm_groups], fontsize=7.8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Overall mission score (Y = HEQ)")
    ax.set_title("(b) Overall Mission Score (Y)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Executor Rejection Rate
    ax = axes[2]
    rej4 = [(g[1]["rej_rate"] * 100) if g[1]["rej_rate"] is not None else np.nan for g in llm_groups]
    rej5 = [(g[2]["rej_rate"] * 100) if g[2]["rej_rate"] is not None else np.nan for g in llm_groups]
    ax.bar(x - w / 2, [0 if np.isnan(v) else v for v in rej4], w, color="#DC2626", alpha=0.82, label="Raw B4 reject %")
    ax.bar(x + w / 2, [0 if np.isnan(v) else v for v in rej5], w, color="#16A34A", alpha=0.90, label="Guarded B5 reject %")
    for idx_g, (v4, v5) in enumerate(zip(rej4, rej5)):
        lbl4 = "Study 1†" if np.isnan(v4) else f"{v4:.1f}%"
        lbl5 = "n/a" if np.isnan(v5) else f"{v5:.1f}%"
        ax.text(x[idx_g] - w / 2, (0 if np.isnan(v4) else v4) + 1.5, lbl4, ha="center", va="bottom", fontsize=7.3, color="#991B1B")
        ax.text(x[idx_g] + w / 2, (0 if np.isnan(v5) else v5) + 1.5, lbl5, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#166534")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in llm_groups], fontsize=7.8)
    ax.set_ylim(0, max(116, np.nanmax(rej4 + [50]) * 1.18))
    ax.set_ylabel("Executor rejection rate (%)")
    ax.set_title("(c) Executor Tool Rejection Rate")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_dir / "figE1_cross_model_uplift.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "figE1_cross_model_uplift.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_e2(ablation_data: dict[str, dict[str, dict]], expanded_data: dict[str, dict[str, dict]], out_dir: Path):
    """Fig. E2: Incremental causal ablation (n=15) & expanded stratum gain (n=25)."""
    set_pub_style()
    order = ["B4", "B4+G1", "B4+G1+G2", "B5"]
    avail = [c for c in order if c in ablation_data and len(ablation_data[c]) > 0]
    if len(avail) < 2:
        return

    sums = {c: summarize_records(ablation_data[c]) for c in avail}
    labels = {
        "B4": "Raw B4\n(No guard)",
        "B4+G1": "B4+G1\n(Ground/Sync)",
        "B4+G1+G2": "B4+G1+G2\n(+Horizon)",
        "B5": "B5 (Full)\n(+Evid. Gate)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), constrained_layout=True)
    x = np.arange(len(avail))

    # (a) Metric progression: C, S, D*, Y
    ax = axes[0]
    for metric, col, mk, lbl in [
        ("C", "#64748B", "s", "Coverage (C)"),
        ("S", "#0F766E", "o", "Static (S)"),
        ("D_star", "#EA580C", "^", "Dynamic (D*)"),
        ("Y", "#1D4ED8", "D", "Overall (Y)"),
    ]:
        ys = [sums[c][metric] if sums[c][metric] is not None else 0.0 for c in avail]
        ax.plot(x, ys, marker=mk, lw=2.1, ms=6.5, color=col, label=lbl)
        if metric in ("S", "Y"):
            for xi, yi in zip(x, ys):
                offset = 0.042 if metric == "Y" else -0.075
                ax.text(xi, yi + offset, f"{yi:.2f}", ha="center", fontsize=8.0, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in avail], fontsize=8.0)
    ax.set_ylim(-0.04, 1.12)
    ax.set_ylabel("Mean score (15 stratified scenarios)")
    ax.set_title("(a) Causal Progression Across Modules")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.87), ncol=2, frameon=True, framealpha=0.94, fontsize=7.6)
    ax.grid(alpha=0.25)

    # (b) Rejection rate & total ACKs
    ax = axes[1]
    rejs = [(sums[c]["rej_rate"] or 0.0) * 100 for c in avail]
    acks_per_ep = [(sums[c]["tool_acks"] or 0) / sums[c]["n"] for c in avail]
    bars = ax.bar(x, rejs, width=0.50, color=["#DC2626", "#F59E0B", "#0EA5E9", "#16A34A"][:len(avail)], alpha=0.88)
    for bar, v in zip(bars, rejs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in avail], fontsize=8.0)
    ax.set_ylim(0, max(62, max(rejs) * 1.25))
    ax.set_ylabel("Executor rejection rate (%)")
    ax.set_title("(b) Tool Rejection Rate vs. Mean ACKs")
    ax.grid(axis="y", alpha=0.25)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, acks_per_ep, color="#0F172A", marker="o", lw=1.8, ls="--", label="Mean ACKs / ep")
    ax2.set_ylabel("Mean accepted calls / episode")
    ax2.set_ylim(0, max(acks_per_ep + [10]) * 1.28)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)

    # (c) Stratum breakdown of Y (B4 vs B5 on expanded n=25 cohort, 5/stratum)
    ax = axes[2]
    strata = [("ID", 1), ("ID", 2), ("ID", 3), ("OOD", 2), ("OOD", 3)]
    sx = np.arange(len(strata))
    w = 0.35
    b4_s = [mean([r["Y"] for r in expanded_data["B4"].values() if r["domain"] == d and r["level"] == lv] or [0]) for d, lv in strata]
    b5_s = [mean([r["Y"] for r in expanded_data["B5"].values() if r["domain"] == d and r["level"] == lv] or [0]) for d, lv in strata]
    ax.bar(sx - w / 2, b4_s, w, color="#94A3B8", label="Raw B4")
    ax.bar(sx + w / 2, b5_s, w, color="#1D4ED8", label="Guarded B5")
    for i, (v4, v5) in enumerate(zip(b4_s, b5_s)):
        diff = v5 - v4
        col = "#1E3A8A" if diff >= 0 else "#B91C1C"
        ax.text(sx[i] + w / 2, max(v4, v5) + 0.018, f"{diff:+.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
    ax.set_xticks(sx)
    ax.set_xticklabels([f"{d}\nL{lv}" for d, lv in strata], fontsize=8.2)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean overall score (Y)")
    ax.set_title("(c) Expanded Stratum Gain (n=25, 5/stratum)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_dir / "figE2_ablation_waterfall.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "figE2_ablation_waterfall.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_e3(all_b5_suites: dict[str, dict[str, dict]], out_dir: Path):
    """Fig. E3: Guardrail intervention profile & episode latency vs S/D scatter (including Study 4 <1 s edge breakthrough)."""
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), constrained_layout=True)

    g1_keys = {"json_repaired", "aircraft_id_normalized", "region_id_normalized", "version_synced",
               "task_card_synced", "rule_repaired", "preempt_cancel_prepended", "dropped_active_job_conflict",
               "dropped_unknown_candidate", "dropped_retired_or_offline", "dropped_terminal_cancel",
               "dropped_invalid_aircraft", "dropped_invalid_region", "dropped_invalid_handoff_source"}
    g2_keys = {"duration_clamped", "duration_blocked_insufficient"}
    g3_keys = {"report_blocked_normal_class", "report_blocked_unconfirmed", "report_evidence_aligned",
               "report_slot_reused", "report_hijack_prevented", "report_blocked_budget_full",
               "observe_report_bound", "observe_report_prepended", "observe_blocked_unconfirmed"}

    models, g1_v, g2_v, g3_v = [], [], [], []
    for label, by_case in all_b5_suites.items():
        if not by_case:
            continue
        n = len(by_case)
        s = summarize_records(by_case)["guard_stats"]
        short_lbl = label.replace("Qwen3.5-2B-", "Q3.5-2B\n").replace("Qwen4-35B-A3B", "Qwen4-35B").replace("Qwen3.8-27B", "Q3.8-27B").replace("GLM-4.7-Flash", "GLM-4.7")
        models.append(f"{short_lbl}\n(n={n})")
        g1_v.append(sum(v for k, v in s.items() if k in g1_keys) / n)
        g2_v.append(sum(v for k, v in s.items() if k in g2_keys) / n)
        g3_v.append(sum(v for k, v in s.items() if k in g3_keys) / n)

    ax = axes[0]
    if models:
        x = np.arange(len(models))
        ax.bar(x, g1_v, width=0.54, color="#2563EB", label="G1: Grounding / Sync / Preempt")
        ax.bar(x, g2_v, width=0.54, bottom=g1_v, color="#F59E0B", label="G2: Horizon Clamping")
        b2 = [a + b for a, b in zip(g1_v, g2_v)]
        ax.bar(x, g3_v, width=0.54, bottom=b2, color="#0F766E", label="G3: Evidence Gate / Slot Guard")
        max_tot = 0.0
        for i, tot in enumerate(a + b + c for a, b, c in zip(g1_v, g2_v, g3_v)):
            max_tot = max(max_tot, tot)
            ax.text(x[i], tot + 1.4, f"{tot:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=7.3)
        ax.set_ylim(0, max(72, max_tot * 1.32))
        ax.set_ylabel("Mean guardrail interventions / episode")
        ax.set_title("(a) Runtime Guardrail Activity Across Models (B5 & B5-Edge)")
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)
        ax.grid(axis="y", alpha=0.25)

    # (b) Episode latency vs Dynamic Delivery D (showing the 9 s physical barrier BROKEN by <1 s Edge-2B!)
    ax = axes[1]
    style_map = {
        "GLM-4.7-Flash":         ("#94A3B8", "v", 38, "GLM-4.7-Flash + B5"),
        "Qwen3.8-27B":           ("#64748B", "s", 38, "Qwen3.8-27B + B5"),
        "Qwen4-35B-A3B":         ("#0F766E", "D", 40, "Qwen4-35B + B5"),
        "MiniMax-M4":            ("#2563EB", "o", 46, "MiniMax-M4 + B5 (Cloud)"),
        "Qwen3.5-2B-Base (B5)":  ("#D97706", "^", 44, "Qwen3.5-2B-Base + B5"),
        "Qwen3.5-2B-Edge (B5)":  ("#E11D48", "*", 95, "Qwen3.5-2B-Edge + B5 (Ours, 32)"),
        "Qwen3.5-2B-Edge (B5-Edge)": ("#7C3AED", "P", 70, "Qwen3.5-2B-Edge + B5-Edge (Ours, 64)"),
    }
    ax.axvspan(0.0, 9.0, color="#ECFDF5", alpha=0.55, zorder=0)
    ax.axvspan(9.0, 48.0, color="#FEF2F2", alpha=0.40, zorder=0)
    for label, by_case in all_b5_suites.items():
        col, mk, sz, disp = style_map.get(label, ("#334155", "o", 40, label))
        lats_d, vals_d = [], []
        for r in by_case.values():
            if r.get("mean_latency_s") is not None and r["D"] is not None:
                lats_d.append(r["mean_latency_s"])
                vals_d.append(r["D"])
        if lats_d:
            ax.scatter(lats_d, vals_d, color=col, alpha=0.88, s=sz, marker=mk,
                       edgecolors="white", linewidths=0.45, label=disp, zorder=4 if "Ours" in disp else 3)
    ax.axvline(9.0, color="#DC2626", ls="--", lw=1.6, zorder=5)
    ax.text(9.6, 0.72, "9 s dynamic\nbin+grace barrier", color="#B91C1C", fontsize=7.8, fontweight="bold", va="top")
    ax.annotate(
        "Sub-second 2B Edge (Ours)\nbreaks 9 s barrier\n(mean D*=0.371, peak 0.711)",
        xy=(1.05, 0.50), xytext=(15.5, 0.44),
        fontsize=7.6, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec="#7C3AED", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.3),
        zorder=6,
    )
    ax.set_xlabel("Mean end-to-end inference latency per episode (s)")
    ax.set_ylabel("Episode dynamic delivery score (D, L2–L3)")
    ax.set_xlim(-0.8, 46.0)
    ax.set_ylim(-0.04, 0.80)
    ax.set_title("(b) Breaking the 9 s Real-Time Dynamic-Delivery Barrier")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.1, ncol=1)
    ax.grid(alpha=0.25)

    fig.savefig(out_dir / "figE3_guard_interventions_and_latency.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "figE3_guard_interventions_and_latency.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_e4_graphical_abstract(cross_rows: list[dict], out_dir: Path):
    """Fig. E4: Clean EAAI Graphical Abstract (1360x560 equivalent vector PDF/PNG)."""
    set_pub_style()
    fig, ax = plt.subplots(figsize=(13.6, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    # Header banner
    ax.add_patch(mpatches.FancyBboxPatch((1, 36.2), 98, 4.8, boxstyle="round,pad=0.3", fc="#0F172A", ec="none"))
    ax.text(50, 39.2, "Continuous-Flight Multi-UAV LLM Inspection: Diagnostic Audit & Public-Boundary Runtime Guardrails",
            color="white", ha="center", va="center", fontsize=12.4, fontweight="bold")
    ax.text(50, 37.2, "240 Hz PyFlyt 1× Wall Clock  •  4 Fixed-Wing UAVs  •  72 Locked Scenarios (1,296 Episodes)  •  140 Balanced B4 → B5 Episodes",
            color="#94A3B8", ha="center", va="center", fontsize=8.8)

    # Box 1: Study 1 Audit
    ax.add_patch(mpatches.FancyBboxPatch((1.5, 11.5), 29.5, 22.8, boxstyle="round,pad=0.4", fc="#FEF2F2", ec="#DC2626", lw=1.4))
    ax.text(16.25, 32.5, "1. Continuous-Flight Audit (Study 1)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#991B1B")
    ax.text(16.25, 29.3, "Coverage Paradox (1,296 Episodes)", ha="center", va="center", fontsize=8.7, fontweight="bold", color="#1E293B")
    ax.text(16.25, 25.5, "Raw LLMs lead coverage (C = 0.994)\nyet score 0/1,080 successes (Y = 0.37–0.38)", ha="center", va="center", fontsize=8.2, color="#334155")
    for yy, title, desc in [
        (20.6, "F1 · Schema / Grounding Collapse", "50.6% JSON fail (M2); 6,644 bad aircraft IDs"),
        (16.8, "F2 · Wall-Clock Horizon Drift", "4,492 / 5,065 duration rejects fit at t₀"),
        (13.0, "F3 · Unconfirmed Report Slots", "Survey noise & ID hijacks burn finite slots"),
    ]:
        ax.add_patch(mpatches.FancyBboxPatch((2.6, yy - 1.3), 27.3, 3.0, boxstyle="round,pad=0.2", fc="white", ec="#FCA5A5", lw=0.9))
        ax.text(3.3, yy + 0.55, title, ha="left", va="center", fontsize=7.9, fontweight="bold", color="#991B1B")
        ax.text(3.3, yy - 0.55, desc, ha="left", va="center", fontsize=7.2, color="#475569")

    # Arrow 1 -> 2
    ax.annotate("", xy=(34.4, 22.8), xytext=(31.3, 22.8), arrowprops=dict(arrowstyle="->", lw=2.2, color="#334155"))

    # Box 2: B5 Public-Boundary Guardrail
    ax.add_patch(mpatches.FancyBboxPatch((34.7, 11.5), 31.4, 22.8, boxstyle="round,pad=0.4", fc="#F0FDFA", ec="#0F766E", lw=1.6))
    ax.text(50.4, 32.5, "2. B5 Runtime Guardrail (Public-Only)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#115E59")
    ax.text(50.4, 29.3, "Zero Hidden Truth  •  LLM Retains All Strategy", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1E293B")
    for yy, badge, title, desc in [
        (24.5, "G1", "Grounding & Version Synchronizer", "JSON fix, ID map, t₁ version sync, survey preempt"),
        (19.0, "G2", "Latency-Aware Horizon Calibrator", "EWMA latency slack + t₁ duration clamping"),
        (13.5, "G3", "Progressive Evidence & Slot Gate", "2-view inspect (≥20 m) + anti-hijack slot guard"),
    ]:
        ax.add_patch(mpatches.FancyBboxPatch((35.8, yy - 1.7), 29.2, 4.1, boxstyle="round,pad=0.2", fc="white", ec="#5EEAD4", lw=1.0))
        ax.add_patch(mpatches.FancyBboxPatch((36.4, yy - 0.8), 3.3, 2.3, boxstyle="round,pad=0.15", fc="#0F766E", ec="none"))
        ax.text(38.05, yy + 0.35, badge, ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")
        ax.text(40.5, yy + 0.85, title, ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")
        ax.text(40.5, yy - 0.65, desc, ha="left", va="center", fontsize=6.9, color="#475569")

    # Arrow 2 -> 3
    ax.annotate("", xy=(69.3, 22.8), xytext=(66.4, 22.8), arrowprops=dict(arrowstyle="->", lw=2.2, color="#334155"))

    # Box 3: Quantitative Causal Gains
    ax.add_patch(mpatches.FancyBboxPatch((69.6, 11.5), 28.9, 22.8, boxstyle="round,pad=0.4", fc="#EFF6FF", ec="#1D4ED8", lw=1.4))
    ax.text(84.05, 32.5, "3. Causal Uplift & Residual Barrier", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1E3A8A")
    by_id = {r["id"]: r for r in cross_rows}
    lines = []
    for name, k4, k5 in [
        ("MiniMax-M4", "MiniMax-B4", "MiniMax-B5"),
        ("Qwen4-35B-A3B", "Qwen4-B4 (25)", "Qwen4-B5 (25)"),
        ("Qwen3.8-27B (M1)", "M1-B4 (locked)", "M1-B5"),
        ("GLM-4.7-Flash (M2)", "M2-B4 (locked)", "M2-B5"),
    ]:
        if k4 in by_id and k5 in by_id and by_id[k4]["n"] > 0 and by_id[k5]["n"] > 0:
            r4, r5 = by_id[k4], by_id[k5]
            lines.append((f"{name} (n={r5['n']})", f"S: {r4['S']:.2f} → {r5['S']:.2f}", f"Y: {r4['Y']:.2f} → {r5['Y']:.2f}", f"Rej: {_pct(r5['rej_rate'], 1)}"))
    y_cur = 28.0
    for name, s_txt, y_txt, rej_txt in lines:
        ax.add_patch(mpatches.FancyBboxPatch((70.8, y_cur - 1.5), 26.5, 3.4, boxstyle="round,pad=0.2", fc="white", ec="#93C5FD", lw=0.9))
        ax.text(71.5, y_cur + 0.65, name, ha="left", va="center", fontsize=7.9, fontweight="bold", color="#1E3A8A")
        ax.text(96.6, y_cur + 0.65, rej_txt, ha="right", va="center", fontsize=7.5, fontweight="bold", color="#166534")
        ax.text(71.5, y_cur - 0.65, f"{s_txt}   |   {y_txt}", ha="left", va="center", fontsize=7.7, color="#0F172A")
        y_cur -= 4.3

    # Bottom takeaway strip
    ax.add_patch(mpatches.FancyBboxPatch((1.5, 1.5), 97.0, 7.8, boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=1.1))
    ax.text(50, 7.0, "Key Engineering Takeaway: Causal Decoupling of Continuous-Flight Failure Modes",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A")
    ax.text(50, 3.8,
            "• Public-boundary guardrails (B5) cut tool rejections to 0.0–0.3% across all 4 models, lifting MiniMax-M4 to S=0.89, Y=0.71 (15/15 wins, p<1e-4).\n"
            "• M2 negative control (S=0.00) proves B5 preserves LLM agency; residual moving-target gap (D*) isolates a 9 s real-time inference barrier.",
            ha="center", va="center", fontsize=7.6, color="#334155")

    fig.savefig(out_dir / "figE4_graphical_abstract.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "figE4_graphical_abstract.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_e5_radar(
    locked_15: dict[str, dict[str, dict]],
    m2_b5: dict[str, dict],
    m1_b5: dict[str, dict],
    q4_15: dict[str, dict[str, dict]],
    mm_15: dict[str, dict[str, dict]],
    edge_base: dict[str, dict[str, dict]],
    edge_ft: dict[str, dict[str, dict]],
    out_dir: Path,
):
    """Fig. E5: Dual-panel 6-axis capability radar profiles on identical 15-scenario cohort (including Study 4 2B Edge)."""
    set_pub_style()

    axes_labels = [
        "Area Coverage\n(C)",
        "Static Delivery\n(S)",
        "ID Mission Score\n(Y_ID)",
        "Dynamic Delivery\n(D*)",
        "OOD Mission Score\n(Y_OOD)",
        "Protocol Reliability\n(1 − Rej%)",
    ]
    n_axes = len(axes_labels)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    def extract(by_case: dict[str, dict]) -> list[float]:
        s = summarize_records(by_case)
        y_id = mean(r["Y"] for r in by_case.values() if r["domain"] == "ID")
        y_ood = mean(r["Y"] for r in by_case.values() if r["domain"] == "OOD")
        rel = 1.0 if s["rej_rate"] is None else (1.0 - s["rej_rate"])
        vals = [s["C"], s["S"], y_id, s["D_star"] or 0.0, y_ood, rel]
        return vals + [vals[0]]

    def style_radar(ax, title: str):
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_ylim(0.0, 1.04)
        for r in [0.2, 0.4, 0.6, 0.8, 1.0]:
            lw = 1.05 if r == 1.0 else 0.65
            col = "#94A3B8" if r == 1.0 else "#CBD5E1"
            ax.plot(angles_closed, [r] * (n_axes + 1), color=col, lw=lw, ls="-", zorder=1)
        for ang in angles:
            ax.plot([ang, ang], [0.0, 1.0], color="#CBD5E1", lw=0.65, zorder=1)
        ax.spines["polar"].set_visible(False)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        tick_ang = angles[0] + np.pi / 6
        apothem = np.cos(np.pi / 6)
        for r in [0.2, 0.4, 0.6, 0.8, 1.0]:
            ax.text(tick_ang, r * apothem, f"{r:.1f}", ha="center", va="center",
                    fontsize=7.4, color="#475569",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=5)
        label_cfg = [
            (1.10, "center", "bottom"),
            (1.12, "left",   "center"),
            (1.12, "left",   "center"),
            (1.10, "center", "top"),
            (1.12, "right",  "center"),
            (1.12, "right",  "center"),
        ]
        pretty_labels = [
            "Area Coverage\n($C$)",
            "Static Delivery\n($S$)",
            "ID Score\n($Y_{\\mathrm{ID}}$)",
            "Dynamic Delivery\n($D^*$)",
            "OOD Score\n($Y_{\\mathrm{OOD}}$)",
            "Protocol Reliability\n($1 - \\mathrm{Rej}$)",
        ]
        for ang, lbl, (rad, ha, va) in zip(angles, pretty_labels, label_cfg):
            ax.text(ang, rad, lbl, ha=ha, va=va, fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.set_title(title, pad=46, fontsize=10.4, fontweight="bold", color="#0F172A")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.4), subplot_kw=dict(polar=True))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.82, bottom=0.20, wspace=0.66)

    # Panel (a): Guardrail + Domain Post-Training Expansion across LLM tiers
    style_radar(ax1, "(a) Guardrail & 2B Edge Post-Training Expansion (n=15)")
    series_a = [
        ("Qwen3.5-2B-Base B4",                  edge_base["B4"],    "#94A3B8", "--", 1.3, 0.03, "v", 4.0, False),
        ("Qwen3.5-2B-Base + B5",                edge_base["B5"],    "#D97706", ":",  1.8, 0.05, "^", 4.4, False),
        ("Qwen4-35B-A3B + B5 (22.7 s)",         q4_15["B5"],        "#0F766E", "-.", 1.9, 0.08, "s", 4.4, False),
        ("MiniMax-M4 + B5 (Cloud, 9.9 s)",      mm_15["B5"],        "#2563EB", "-",  2.2, 0.12, "o", 4.8, False),
        ("Qwen3.5-2B-Edge + B5 (Ours, 32)",     edge_ft["B5"],      "#E11D48", "-",  2.5, 0.15, "D", 5.4, True),
        ("Qwen3.5-2B-Edge + B5-Edge (Ours, 64)",edge_ft["B5-Edge"], "#7C3AED", "-",  3.0, 0.22, "*", 8.6, True),
    ]
    for lbl, by_case, col, ls, lw, alpha, mk, ms, is_ours in series_a:
        vals = extract(by_case)
        ax1.plot(angles_closed, vals, color=col, ls=ls, lw=lw, marker=mk, ms=ms,
                 markeredgecolor="white" if mk == "*" else col, markeredgewidth=0.5,
                 label=lbl, zorder=6 if is_ours else 3)
        ax1.fill(angles_closed, vals, color=col, alpha=alpha, zorder=2)

    ax1.annotate(
        "2B Edge (Ours)\nD*: 0.00→0.371",
        xy=(angles[3], 0.371),
        xytext=(angles[3] + 0.56, 0.80),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#7C3AED", lw=0.95, alpha=0.98),
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.3, shrinkA=2, shrinkB=5),
        zorder=7,
    )
    leg1 = ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=True,
                      framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.6, columnspacing=0.9)
    for txt in leg1.get_texts():
        if "(Ours" in txt.get_text():
            txt.set_fontweight("bold")

    # Panel (b): Proposed 2B Edge Agent vs Cloud Frontier & Classical Planners
    style_radar(ax2, "(b) Proposed 2B Edge Agent vs. Cloud & Classical Planners (n=15)")
    series_b = [
        ("B0 Non-LLM Reference",                locked_15["B0"],    "#0F172A", "--", 1.8, 0.03, None, 0,   False),
        ("B1 Utility Auction",                  locked_15["B1"],    "#0284C7", "-.", 1.6, 0.03, None, 0,   False),
        ("B2 Priority Sched.",                  locked_15["B2"],    "#D97706", ":",  1.9, 0.05, None, 0,   False),
        ("MiniMax-M4 + B5 (Cloud, 9.9 s)",      mm_15["B5"],        "#2563EB", "-",  2.0, 0.09, "o",  4.6, False),
        ("Qwen3.5-2B-Edge + B5 (Ours, 1.0 s)",  edge_ft["B5"],      "#E11D48", "-",  2.5, 0.14, "D",  5.2, True),
        ("Qwen3.5-2B-Edge + B5-Edge (Ours, 0.96 s)", edge_ft["B5-Edge"], "#7C3AED", "-", 3.0, 0.22, "*", 8.6, True),
    ]
    for lbl, by_case, col, ls, lw, alpha, mk, ms, is_ours in series_b:
        vals = extract(by_case)
        ax2.plot(angles_closed, vals, color=col, ls=ls, lw=lw, marker=mk, ms=ms,
                 markeredgecolor="white" if mk == "*" else col, markeredgewidth=0.5,
                 label=lbl, zorder=6 if is_ours else 3)
        ax2.fill(angles_closed, vals, color=col, alpha=alpha, zorder=2)

    ax2.annotate(
        "Matches B0 on D*\n(0.371 vs 0.394)\n& beats MiniMax-M4",
        xy=(angles[3], 0.371),
        xytext=(angles[3] - 0.56, 0.80),
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#7C3AED", lw=0.95, alpha=0.98),
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.3, shrinkA=2, shrinkB=5),
        zorder=7,
    )
    leg2 = ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=True,
                      framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.5, columnspacing=0.8)
    for txt in leg2.get_texts():
        if "(Ours" in txt.get_text():
            txt.set_fontweight("bold")

    fig.savefig(out_dir / "figE5_radar_profiles.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "figE5_radar_profiles.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_e6_edge_synergy(
    locked_15: dict[str, dict[str, dict]],
    m2_b5: dict[str, dict],
    m1_b5: dict[str, dict],
    q4_15: dict[str, dict[str, dict]],
    mm_15: dict[str, dict[str, dict]],
    edge_base: dict[str, dict[str, dict]],
    edge_ft: dict[str, dict[str, dict]],
    out_dir: Path,
):
    """Fig. E6: Study 4 2x2 Super-Additive Synergy (ID vs Zero-Shot OOD) & Compute-Score Pareto Frontier."""
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), constrained_layout=True)

    # Panel (a): 2x2 Super-Additive Synergy + Edge Cadence
    ax = axes[0]
    configs = [
        ("Base-2B\n+ B4",          edge_base["B4"]),
        ("Base-2B\n+ B5",          edge_base["B5"]),
        ("Edge-2B\n+ B4",          edge_ft["B4"]),
        ("Edge-2B\n+ B5 (32)",     edge_ft["B5"]),
        ("Edge-2B\n+ B5-Edge (64)",edge_ft["B5-Edge"]),
    ]
    x = np.arange(len(configs))
    w = 0.25
    y_id = [mean(r["Y"] for r in d.values() if r["domain"] == "ID") for _, d in configs]
    y_ood = [mean(r["Y"] for r in d.values() if r["domain"] == "OOD") for _, d in configs]
    d_st = [summarize_records(d)["D_star"] or 0.0 for _, d in configs]

    b1 = ax.bar(x - w, y_id,  w, color="#2563EB", label="ID Score ($Y_{\\mathrm{ID}}$, trained domain)")
    b2 = ax.bar(x,     y_ood, w, color="#0F766E", label="Zero-Shot OOD Score ($Y_{\\mathrm{OOD}}$)")
    b3 = ax.bar(x + w, d_st,  w, color="#7C3AED", label="Dynamic Delivery ($D^*$)")

    for bars, col in [(b1, "#1E3A8A"), (b2, "#115E59"), (b3, "#5B21B6")]:
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax.annotate(
        "Super-Additive 2×2 Synergy\n$\\Delta Y_{\\mathrm{int}} = +0.274$ ($p=6.1\\times 10^{-5}$)\n$\\Delta S_{\\mathrm{int}} = +0.577$, $\\Delta D^*_{\\mathrm{int}} = +0.203$",
        xy=(2.74, 0.81), xytext=(0.08, 0.83),
        fontsize=7.4, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F2", ec="#E11D48", lw=0.95),
        arrowprops=dict(arrowstyle="->", color="#E11D48", lw=1.25),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in configs], fontsize=7.8)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Mean score (15 stratified scenarios)")
    ax.set_title("(a) 2×2 Post-Training × Guardrail Synergy & Zero-Shot OOD")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.72), frameon=True, framealpha=0.95, fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Total Onboard Inference Time vs Mission Score Pareto Frontier
    ax = axes[1]
    def total_inf_s(by_case: dict[str, dict]) -> float:
        vals = []
        for r in by_case.values():
            lat = r.get("mean_latency_s") or 0.0
            # load responses_completed from summary or approximate via requests_sent
            vals.append(lat * (r.get("responses_completed") or r.get("requests_sent") or 0))
        return mean(vals) if vals else 0.0

    # Classical reference lines
    for cname, col, ls in [("B0", "#0F172A", "--"), ("B1", "#0284C7", "-."), ("B2", "#D97706", ":")]:
        yv = summarize_records(locked_15[cname])["Y"]
        ax.axhline(yv, color=col, ls=ls, lw=1.2, alpha=0.85, zorder=1)
        ax.text(608, yv + 0.008, f"{cname} ({yv:.3f})", ha="right", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    points = [
        ("GLM-4.7-Flash + B5",         m2_b5,              "#94A3B8", "v", 70,  (-108, 12)),
        ("Qwen3.8-27B + B5",           m1_b5,              "#64748B", "s", 75,  (-104, 14)),
        ("Qwen4-35B + B5",             q4_15["B5"],        "#0F766E", "D", 85,  (-102, 16)),
        ("MiniMax-M4 + B5 (Cloud)",    mm_15["B5"],        "#2563EB", "o", 95,  (-56, -28)),
        ("Base-2B + B5",               edge_base["B5"],    "#D97706", "^", 80,  (14, -4)),
        ("Edge-2B + B5 (Ours, 32)",    edge_ft["B5"],      "#E11D48", "D", 105, (14, -22)),
        ("Edge-2B + B5-Edge (Ours, 64)", edge_ft["B5-Edge"], "#7C3AED", "*", 200, (16, 2)),
    ]
    for lbl, d, col, mk, sz, (dx, dy) in points:
        tx = total_inf_s(d)
        yv = summarize_records(d)["Y"]
        ax.scatter([tx], [yv], color=col, marker=mk, s=sz, edgecolors="white", linewidths=0.7,
                   zorder=6 if "Ours" in lbl else 4)
        ax.annotate(
            f"{lbl}\n({tx:.0f} s, Y={yv:.3f})",
            xy=(tx, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.1, fontweight="bold" if "Ours" in lbl else "normal",
            color=col if "Ours" in lbl else "#1E293B",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.75),
            zorder=7,
        )

    # Shaded Pareto-optimal edge region
    ax.axvspan(0, 100, color="#F5F3FF", alpha=0.45, zorder=0)
    ax.text(50, 0.34, "Low-Compute\nEdge Zone\n(<100 s / 600 s)", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color="#6D28D9")
    ax.set_xlim(-10, 625)
    ax.set_ylim(0.32, 0.91)
    ax.set_xlabel("Mean cumulative LLM inference time per 600 s mission (s)")
    ax.set_ylabel("Mean overall mission score (Y, n=15)")
    ax.set_title("(b) Onboard Compute vs. Mission Score Pareto Frontier")
    ax.grid(alpha=0.25)

    fig.savefig(out_dir / "figE6_edge_synergy.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "figE6_edge_synergy.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, default=CAMPAIGN_ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "experiments/eaai/report")
    args = parser.parse_args()

    valid_15 = set(STRATIFIED_15)
    valid_25 = set(STRATIFIED_25)
    locked_15 = load_locked_subset(valid_15)
    locked_25 = load_locked_subset(valid_25)
    mm = load_suite(args.campaign_root / "minimax_compare", valid_15)
    q4_15 = load_suite(args.campaign_root / "qwen4_local", valid_15)
    q4_25 = load_suite(args.campaign_root / "qwen4_local", valid_25)
    m1 = load_suite(args.campaign_root / "m1_b5", valid_15)
    m2 = load_suite(args.campaign_root / "m2_b5", valid_15)
    edge_root = ROOT / "experiments/eaai/campaign_v2_edge"
    edge_base = load_suite(edge_root / "qwen35_2b_base", valid_15)
    edge_ft = load_suite(edge_root / "qwen35_2b_edge", valid_15)

    tab_dir = args.out_dir / "tables"
    fig_dir = args.out_dir / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cross-model summary table (100% balanced 15-scenario matrix + expanded 25-scenario Qwen4)
    entries = [
        ("B0 (locked)", "Classical", "Non-LLM Reference", "B0", locked_15.get("B0", {})),
        ("B1 (locked)", "Classical", "Utility Auction", "B1", locked_15.get("B1", {})),
        ("B2 (locked)", "Classical", "Priority Scheduler", "B2", locked_15.get("B2", {})),
        ("M2-B4 (locked)", "Local 4-bit", "GLM-4.7-Flash (M2)", "B4", locked_15.get("B4-M2", {})),
        ("M2-B5", "Local 4-bit", "GLM-4.7-Flash (M2)", "B5", m2.get("B5", {})),
        ("M1-B4 (locked)", "Local 4-bit", "Qwen3.8-27B (M1)", "B4", locked_15.get("B4-M1", {})),
        ("M1-B5", "Local 4-bit", "Qwen3.8-27B (M1)", "B5", m1.get("B5", {})),
        ("Qwen4-B4 (15)", "Local Q4 MoE", "Qwen4-35B-A3B", "B4", q4_15.get("B4", {})),
        ("Qwen4-B5 (15)", "Local Q4 MoE", "Qwen4-35B-A3B", "B5", q4_15.get("B5", {})),
        ("MiniMax-B4", "Cloud Frontier", "MiniMax-M4", "B4", mm.get("B4", {})),
        ("MiniMax-B5", "Cloud Frontier", "MiniMax-M4", "B5", mm.get("B5", {})),
        ("B0 (25-case)", "Classical (25)", "Non-LLM Reference", "B0", locked_25.get("B0", {})),
        ("B1 (25-case)", "Classical (25)", "Utility Auction", "B1", locked_25.get("B1", {})),
        ("B2 (25-case)", "Classical (25)", "Priority Scheduler", "B2", locked_25.get("B2", {})),
        ("Qwen4-B4 (25)", "Local Q4 MoE (25)", "Qwen4-35B-A3B", "B4", q4_25.get("B4", {})),
        ("Qwen4-B5 (25)", "Local Q4 MoE (25)", "Qwen4-35B-A3B", "B5", q4_25.get("B5", {})),
    ]
    cross_rows = []
    for eid, tier, model, cond, by_case in entries:
        s = summarize_records(by_case)
        cross_rows.append({"id": eid, "tier": tier, "model": model, "condition": cond, **s})

    with (tab_dir / "table_cross_model.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["id", "tier", "model", "condition", "n", "C", "S", "D_star", "Y", "SR_rate", "rej_rate", "mean_latency_s"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in cross_rows:
            if r["n"] > 0:
                w.writerow({k: r.get(k) for k in fields})

    # Write LaTeX Table A
    tex_a = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-model comparison of raw \texttt{B4} versus public-boundary guarded \texttt{B5} across the 15-scenario stratified subset (ID/OOD $\times$ L1--L3).}",
        r"\label{tab:eaai_cross_model}",
        r"\begin{tabular}{lllcrrrrrrr}",
        r"\toprule",
        r"Tier & Model & Policy & $n$ & $C$ & $S$ & $D^*$ & $Y$ & SR & Reject\% & Lat. (s) \\",
        r"\midrule",
    ]
    for r in cross_rows:
        if r["n"] == 0:
            continue
        tex_a.append(
            f"{r['tier']} & {r['model']} & {r['condition']} & {r['n']} & "
            f"{_fmt(r['C'])} & {_fmt(r['S'])} & {_fmt(r['D_star'])} & {_fmt(r['Y'])} & "
            f"{_pct(r['SR_rate'], 1)} & {_pct(r['rej_rate'], 1)} & {_fmt(r['mean_latency_s'], 1)} \\\\"
        )
    tex_a += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (tab_dir / "table_cross_model.tex").write_text("\n".join(tex_a) + "\n", encoding="utf-8")

    # 2. Paired statistical tests (B5 - B4) per model
    paired_tests = []
    for name, d4, d5 in [
        ("GLM-4.7-Flash (M2, n=15)", locked_15.get("B4-M2", {}), m2.get("B5", {})),
        ("Qwen3.8-27B (M1, n=15)", locked_15.get("B4-M1", {}), m1.get("B5", {})),
        ("Qwen4-35B-A3B (n=15)", q4_15.get("B4", {}), q4_15.get("B5", {})),
        ("Qwen4-35B-A3B (n=25)", q4_25.get("B4", {}), q4_25.get("B5", {})),
        ("MiniMax-M4 (n=15)", mm.get("B4", {}), mm.get("B5", {})),
    ]:
        common = sorted(set(d4) & set(d5))
        if not common:
            continue
        diff_y = [d5[c]["Y"] - d4[c]["Y"] for c in common]
        diff_s = [d5[c]["S"] - d4[c]["S"] for c in common]
        paired_tests.append({
            "model": name,
            "n_paired": len(common),
            "delta_S": mean(diff_s),
            "p_S": _paired_sign_flip_p(diff_s),
            "delta_Y": mean(diff_y),
            "delta_Y_ci": _mean_ci(diff_y),
            "p_Y": _paired_sign_flip_p(diff_y),
            "wins_Y": sum(v > 1e-9 for v in diff_y),
            "ties_Y": sum(abs(v) <= 1e-9 for v in diff_y),
            "losses_Y": sum(v < -1e-9 for v in diff_y),
        })

    # 3. Ablation table (complete 60-episode Qwen4-35B-A3B 4-way ablation on STRATIFIED_15)
    abl_source = q4_15
    abl_model_name = "Qwen4-35B-A3B"
    abl_rows = []
    for cond in ("B4", "B4+G1", "B4+G1+G2", "B5"):
        if cond in abl_source and abl_source[cond]:
            s = summarize_records(abl_source[cond])
            abl_rows.append({"condition": cond, **s})
    with (tab_dir / "table_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["condition", "n", "C", "S", "D_star", "Y", "SR_rate", "tool_acks", "tool_rejects", "rej_rate", "mean_latency_s"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in abl_rows:
            w.writerow({k: r.get(k) for k in fields})

    tex_b = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Incremental causal ablation on {abl_model_name} across the 15-scenario stratified subset.}}",
        r"\label{tab:eaai_ablation}",
        r"\begin{tabular}{lcrrrrrr}",
        r"\toprule",
        r"Condition & $n$ & $C$ & $S$ & $D^*$ & $Y$ & ACKs & Reject\% \\",
        r"\midrule",
    ]
    for r in abl_rows:
        tex_b.append(
            f"{r['condition']} & {r['n']} & {_fmt(r['C'])} & {_fmt(r['S'])} & {_fmt(r['D_star'])} & "
            f"{_fmt(r['Y'])} & {r['tool_acks']} & {_pct(r['rej_rate'], 1)} \\\\"
        )
    tex_b += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (tab_dir / "table_ablation.tex").write_text("\n".join(tex_b) + "\n", encoding="utf-8")

    # 4. Guard intervention table (including Study 4 2B Edge!)
    b5_map = {
        "GLM-4.7-Flash": m2.get("B5", {}),
        "Qwen3.8-27B": m1.get("B5", {}),
        "Qwen4-35B-A3B": q4_25.get("B5", {}),
        "MiniMax-M4": mm.get("B5", {}),
        "Qwen3.5-2B-Base (B5)": edge_base.get("B5", {}),
        "Qwen3.5-2B-Edge (B5)": edge_ft.get("B5", {}),
        "Qwen3.5-2B-Edge (B5-Edge)": edge_ft.get("B5-Edge", {}),
    }
    b5_map = {k: v for k, v in b5_map.items() if v}
    all_gkeys = sorted({k for v in b5_map.values() for k in summarize_records(v)["guard_stats"]})
    with (tab_dir / "table_guard_interventions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["intervention", *b5_map.keys()])
        for gk in all_gkeys:
            w.writerow([gk, *[summarize_records(v)["guard_stats"].get(gk, 0) for v in b5_map.values()]])

    # 5. Generate publication-grade vector figures
    make_fig_e1(cross_rows, fig_dir)
    make_fig_e2(abl_source, q4_25, fig_dir)
    make_fig_e3(b5_map, fig_dir)
    make_fig_e4_graphical_abstract(cross_rows, fig_dir)
    make_fig_e5_radar(locked_15, m2.get("B5", {}), m1.get("B5", {}), q4_15, mm, edge_base, edge_ft, fig_dir)
    make_fig_e6_edge_synergy(locked_15, m2.get("B5", {}), m1.get("B5", {}), q4_15, mm, edge_base, edge_ft, fig_dir)

    # 6. Markdown summary report
    md = [
        "# EAAI Study 2 & Study 3 Experiment Summary",
        "",
        "## 1. Cross-Model Comparison (15-Scenario Stratified Subset: ID.L1/L2/L3 + OOD.L2/L3)",
        "",
        "| Tier | Model | Policy | $n$ | $C$ | $S$ | $D^*$ | $Y$ | SR | Reject% | Mean Lat. (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in cross_rows:
        if r["n"] == 0:
            continue
        md.append(
            f"| {r['tier']} | {r['model']} | `{r['condition']}` | {r['n']} | "
            f"{_fmt(r['C'])} | **{_fmt(r['S'])}** | {_fmt(r['D_star'])} | **{_fmt(r['Y'])}** | "
            f"{_pct(r['SR_rate'], 1)} | {_pct(r['rej_rate'], 1)} | {_fmt(r['mean_latency_s'], 1)} |"
        )
    md += ["", "## 2. Paired Permutation Tests (`B5` vs. `B4` on Identical Scenarios)", "",
           "| Model | Paired $n$ | $\\Delta S$ | $p_S$ | $\\Delta Y$ (95% CI) | $p_Y$ | Wins / Ties / Losses ($Y$) |",
           "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for pt in paired_tests:
        lo, hi = pt["delta_Y_ci"][1], pt["delta_Y_ci"][2]
        md.append(
            f"| {pt['model']} | {pt['n_paired']} | {pt['delta_S']:+.3f} | {pt['p_S']:.4g} | "
            f"**{pt['delta_Y']:+.3f}** [{lo:+.3f}, {hi:+.3f}] | {pt['p_Y']:.4g} | "
            f"{pt['wins_Y']} / {pt['ties_Y']} / {pt['losses_Y']} |"
        )
    md += ["", f"## 3. Incremental Causal Ablation (`{abl_model_name}`)", "",
           "| Condition | $n$ | $C$ | $S$ | $D^*$ | $Y$ | Total ACKs | Total Rejects | Reject% |",
           "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for r in abl_rows:
        md.append(
            f"| `{r['condition']}` | {r['n']} | {_fmt(r['C'])} | **{_fmt(r['S'])}** | {_fmt(r['D_star'])} | "
            f"**{_fmt(r['Y'])}** | {r['tool_acks']} | {r['tool_rejects']} | {_pct(r['rej_rate'], 1)} |"
        )
    (args.out_dir / "EAAI_EXPERIMENT_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote tables, figures, and summary to {args.out_dir}")


if __name__ == "__main__":
    main()
