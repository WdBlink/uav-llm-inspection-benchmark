"""Resume-safe Study 4 campaign runner for 240 Hz 1x wall-clock STRATIFIED_15 evaluation.

Runs exact 240 Hz PyFlyt 1x wall-clock episodes (zero clock waivers, H=E=1) via
eval/run_inspection_eaai.py over the identical locked 15-scenario stratified cohort
(3 per stratum across ID.L1/L2/L3 and OOD.L2/L3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.run_inspection_eaai import STRATIFIED_15_CASES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--conditions", nargs="+", required=True, help="e.g. B4 B5 or B5-Edge")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-output-tokens", type=int, default=768)
    parser.add_argument("--cases", nargs="*", default=None)
    args = parser.parse_args()

    cases = args.cases or STRATIFIED_15_CASES
    args.out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for cond_spec in args.conditions:
        if cond_spec.endswith("-Edge"):
            base_cond = cond_spec[:-5]
            edge_cadence = True
            max_calls = 64
            max_total_tokens = 600000
        else:
            base_cond = cond_spec
            edge_cadence = False
            max_calls = 32
            max_total_tokens = 320000
        for cid in cases:
            jobs.append((cid, cond_spec, base_cond, edge_cadence, max_calls, max_total_tokens))

    print(f"[study4] model={args.model_label} | total_jobs={len(jobs)} | out={args.out_dir}", flush=True)

    done_count = 0
    for idx, (cid, cond_spec, base_cond, edge_cadence, max_calls, max_total_tokens) in enumerate(jobs, 1):
        ep_dir = args.out_dir / f"{cid}__{cond_spec}"
        summary_path = ep_dir / "summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            if s.get("status") == "completed" and (s.get("max_clock_lag_seconds") or 0) <= 0.1:
                done_count += 1
                sc = s["score"]
                print(f"  [{idx:2d}/{len(jobs)}] SKIP {cid} __{cond_spec} | Y={sc['Y']:.3f} S={sc['S']:.3f} D={sc['D']} lag={s['max_clock_lag_seconds']:.4f}s", flush=True)
                continue
        if ep_dir.exists():
            # Clean partial failed attempt before retry
            import shutil
            shutil.rmtree(ep_dir)

        cmd = [
            sys.executable, "-u", str(ROOT / "eval/run_inspection_eaai.py"),
            "--case-id", cid,
            "--condition", base_cond,
            "--backend", "mlx",
            "--model-path", str(args.model_path.resolve()),
            "--model-label", args.model_label,
            "--max-calls", str(max_calls),
            "--max-total-tokens", str(max_total_tokens),
            "--max-output-tokens", str(args.max_output_tokens),
            "--out", str(ep_dir),
        ]
        if edge_cadence:
            cmd.append("--edge-cadence")

        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0 or not summary_path.exists():
            print(f"  [{idx:2d}/{len(jobs)}] ERROR {cid} __{cond_spec} rc={proc.returncode}\n{proc.stderr[-600:]}", flush=True)
            sys.exit(1)

        s = json.loads(summary_path.read_text(encoding="utf-8"))
        sc = s["score"]
        dstr = f"{sc['D']:.3f}" if sc["D"] is not None else " None"
        lag = s.get("max_clock_lag_seconds") or 0.0
        done_count += 1
        print(
            f"  [{idx:2d}/{len(jobs)}] DONE {cid:15s} {cond_spec:7s} | wall={time.monotonic()-t0:5.1f}s lag={lag:.4f}s | "
            f"calls={s['requests_sent']:2d} lat={s['mean_latency_s']}s fmt={s['format_failures']} ack/rej={s['tool_acks']:2d}/{s['tool_rejects']:2d} | "
            f"C={sc['C']:.3f} S={sc['S']:.3f} D={dstr} Y={sc['Y']:.3f} SR={sc['SR']}",
            flush=True,
        )

    print(f"[study4] COMPLETE: {done_count}/{len(jobs)} episodes in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
