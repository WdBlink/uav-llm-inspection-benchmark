#!/usr/bin/env python3
"""Capture unpaced 6-DoF PyFlyt visualization rollouts (B0 reference policy) for Fig. 2(a).

Read-only visualization utility: uses two frozen public root seeds (main-ID-L2-01 and
main-OOD-L3-08) to record 1 Hz 3D trajectories, operating modes, ROI polygons,
PyBullet obstacle boxes, and ground-truth static/moving tracks for Fig. 2(a).
Because start_planner=True runs an asynchronous local planner while the loop runs
unpaced (faster than 1x wall clock), these visualization rollouts are distinct from
the locked 1x wall-clock evaluation flights in episodes.csv and do NOT alter any
locked evaluation statistics or open holdout.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_root_row(seeds_csv: Path, case_id: str) -> dict:
    with open(seeds_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise KeyError(f"case_id not found: {case_id}")


def run_case(seeds_csv: Path, case_id: str, duration_s: float = 600.0) -> dict:
    from eval.inspection_population import _generate_population_case
    from eval.inspection_scenarios import ScenarioMission
    from envs.inspection.reference import ReferencePolicy

    row = load_root_row(seeds_csv, case_id)
    case, _ = _generate_population_case(
        case_id, "main", row["domain"], f"L{row['level']}", int(row["root_generation_seed"])
    )
    t0 = time.perf_counter()
    mission = ScenarioMission(case, start_planner=True, formal_phase="main")
    try:
        policy = ReferencePolicy()
        traj = [[] for _ in range(4)]
        modes_log = [[] for _ in range(4)]
        n_steps = int(round(duration_s * 120))
        for step_idx in range(n_steps):
            if step_idx % 60 == 0:  # 2 Hz B0 cadence
                state = mission.public_state()
                for name, args in policy.decide(state):
                    resp = mission.tool(name, args)
                    policy.result(name, args, resp)
            mission.step()

            if step_idx % 120 == 0:  # 1 Hz logging
                w = mission.flight.world
                for i in range(4):
                    pos, orn = w.getBasePositionAndOrientation(w.drones[i].Id)
                    eul = w.getEulerFromQuaternion(orn)
                    traj[i].append([
                        round(mission.t, 2),
                        round(float(pos[0]), 2),
                        round(float(pos[1]), 2),
                        round(float(pos[2]), 2),
                        round(math.degrees(float(eul[0])), 1),
                    ])
                    modes_log[i].append(mission.modes[i])

        score = mission.grade()
        job_counts = {}
        for j in mission.jobs.public():
            k = j["kind"]
            job_counts[k] = job_counts.get(k, 0) + 1
        out = {
            "case_id": case_id,
            "domain": row["domain"],
            "level": f"L{row['level']}",
            "policy": "B0 (ReferencePolicy, start_planner=True)",
            "duration_s": duration_s,
            "elapsed_wall_s": round(time.perf_counter() - t0, 2),
            "roi_polygon": [list(pt) for pt in case.roi_polygon],
            "obstacles": [[-60, 20, 20, 18, 18], [210, -170, 25, 15, 22]],
            "entities": [
                {
                    "key": e.key,
                    "object_type": e.object_type,
                    "true_class": e.true_class,
                    "origin_xy": [round(float(e.origin_xy[0]), 2), round(float(e.origin_xy[1]), 2)],
                    "appeared_at": e.appeared_at,
                    "path": [
                        [round(float(p[0]), 2), round(float(p[1]), 2)]
                        for ts in range(int(math.ceil(e.appeared_at)), min(601, int(e.appeared_at) + 181), 3)
                        if (p := e.position(ts)) is not None
                    ] if e.object_type == "dynamic" else [],
                }
                for e in case.entities
            ],
            "trajectories": traj,
            "modes": modes_log,
            "job_counts": job_counts,
            "score": {k: round(float(score[k]), 4) if isinstance(score[k], float) else score[k]
                      for k in ("C", "S", "D", "Q", "H", "E", "Y", "SR")},
        }
        print(f"[{case_id}] {duration_s:.0f}s in {out['elapsed_wall_s']}s | jobs={job_counts} | score={out['score']}", flush=True)
        return out
    finally:
        mission.close()


def main():
    repo = default_repo_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds-csv",
        type=Path,
        default=repo / "config/root-seeds.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo / "data/fig2_rollouts_b0.json",
    )
    args = parser.parse_args()

    bench = repo / "benchmark"
    sys.path.insert(0, str(bench))

    d_id = run_case(args.seeds_csv, "main-ID-L2-01")
    d_ood = run_case(args.seeds_csv, "main-OOD-L3-08")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "visualization_only": True,
        "unpaced_fast_clock": True,
        "note": "Unpaced fast-clock visualization rollouts (distinct from locked 1x wall-clock episodes.csv).",
        "ID": d_id,
        "OOD": d_ood,
    }, separators=(",", ":")))
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
