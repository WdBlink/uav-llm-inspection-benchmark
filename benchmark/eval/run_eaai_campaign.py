"""Resumable multi-worker orchestrator for EAAI Study 2 & Study 3 campaigns.

Supports:
  - deepseek_ablation : DeepSeek-V3 x {B4, B4+G1, B4+G1+G2, B5} x 18 scenarios (parallel API)
  - minimax_compare   : MiniMax-M4 x {B4, B5} x 18 scenarios (parallel API)
  - qwen4_local       : Ollama qwen4:35b-a3b x {B4, B5} x 18 scenarios (serial local GPU)
  - m1_b5             : Local MLX M1 (Qwen3.8-27B-4bit) x {B5} x 18 scenarios (serial local GPU)

Every completed episode writes <out_root>/<tag>/<case_id>__<cond>/summary.json.
Re-running the same command safely resumes and skips already-completed episodes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.run_inspection_eaai import STRATIFIED_18_CASES


SUITES = {
    "deepseek_ablation": {
        "backend": "openai",
        "model_name": "deepseek-ai/DeepSeek-V3",
        "base_url": "https://api.siliconflow.cn/v1",
        "api_key_env": "SILICONFLOW_API_KEY",
        "disable_thinking": True,
        "conditions": ["B4", "B4+G1", "B4+G1+G2", "B5"],
        "default_workers": 6,
    },
    "minimax_compare": {
        "backend": "openai",
        "model_name": "MiniMax-M4",
        "base_url": os.environ.get("MINIMAX_BASE_URL", "https://api.minimaxi.com/v1/chat/completions"),
        "api_key_env": "MINIMAX_API_KEY",
        "disable_thinking": False,
        "reasoning_effort": "minimal",
        "max_output_tokens": 2048,
        "conditions": ["B4", "B5"],
        "default_workers": 6,
    },
    "qwen4_local": {
        "backend": "openai",
        "model_name": "Qwen4-35B-A3B-Q4_K_M",
        "base_url": "http://127.0.0.1:11435/v1",
        "api_key_env": "LLAMA_LOCAL_KEY",
        "disable_thinking": False,
        "max_output_tokens": 1024,
        "conditions": ["B4", "B5"],
        "default_workers": 1,
    },
    "m1_b5": {
        "backend": "mlx",
        "model": "M1",
        "conditions": ["B5"],
        "default_workers": 1,
    },
    "m2_b5": {
        "backend": "mlx",
        "model": "M2",
        "conditions": ["B5"],
        "default_workers": 1,
    },
    "m3_b5": {
        "backend": "mlx",
        "model": "M3",
        "conditions": ["B5"],
        "default_workers": 1,
    },
}


def is_completed(ep_dir: Path, min_sim_s: float = 599.0) -> bool:
    sp = ep_dir / "summary.json"
    if not sp.is_file():
        return False
    try:
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("status") != "completed" or float(s.get("simulated_seconds") or 0.0) < min_sim_s:
            return False
        # Never treat total API quota/rate-limit failure (0 completed responses) as valid!
        if int(s.get("responses_completed") or 0) == 0 and int(s.get("runtime_failures") or 0) > 0:
            return False
        return True
    except Exception:
        return False


def run_one(suite_cfg: dict, suite_name: str, case_id: str, condition: str, out_root: Path, duration: float, seed: int) -> dict:
    ep_dir = out_root / suite_name / f"{case_id}__{condition}"
    if is_completed(ep_dir, min_sim_s=max(1.0, duration - 1.0)):
        return json.loads((ep_dir / "summary.json").read_text(encoding="utf-8"))
    if ep_dir.exists():
        shutil.rmtree(ep_dir)

    cmd = [
        sys.executable, str(ROOT / "eval/run_inspection_eaai.py"),
        "--case-id", case_id,
        "--condition", condition,
        "--backend", suite_cfg["backend"],
        "--duration", str(duration),
        "--sampler-seed", str(seed),
        "--out", str(ep_dir),
    ]
    if suite_cfg["backend"] == "mlx":
        cmd += ["--model", suite_cfg["model"]]
    elif suite_cfg["backend"] == "ollama":
        cmd += ["--model-name", suite_cfg["model_name"], "--base-url", suite_cfg["base_url"]]
    else:
        cmd += [
            "--model-name", suite_cfg["model_name"],
            "--base-url", suite_cfg["base_url"],
            "--api-key-env", suite_cfg["api_key_env"],
        ]
        if suite_cfg.get("disable_thinking"):
            cmd.append("--disable-thinking")
        if suite_cfg.get("reasoning_effort"):
            cmd += ["--reasoning-effort", suite_cfg["reasoning_effort"]]
        if suite_cfg.get("max_output_tokens"):
            cmd += ["--max-output-tokens", str(suite_cfg["max_output_tokens"])]

    env = os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"

    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not is_completed(ep_dir, min_sim_s=max(1.0, duration - 1.0)):
        err_log = ep_dir / "runner_error.log"
        ep_dir.mkdir(parents=True, exist_ok=True)
        err_log.write_text(proc.stdout[-8000:], encoding="utf-8")
        return {
            "case_id": case_id,
            "condition": condition,
            "status": "runner_failed",
            "returncode": proc.returncode,
            "wall_s": round(time.monotonic() - t0, 1),
        }
    return json.loads((ep_dir / "summary.json").read_text(encoding="utf-8"))


def write_summary_csv(out_root: Path, suite_name: str):
    suite_dir = out_root / suite_name
    rows = []
    for sp in sorted(suite_dir.glob("*/summary.json")):
        s = json.loads(sp.read_text(encoding="utf-8"))
        sc = s.get("score") or {}
        rows.append({
            "case_id": s["case_id"],
            "domain": s["domain"],
            "level": s["level"],
            "condition": s["condition"],
            "model": s["model"],
            "status": s["status"],
            "C": sc.get("C"),
            "S": sc.get("S"),
            "D": sc.get("D"),
            "Q": sc.get("Q"),
            "H": sc.get("H"),
            "E": sc.get("E"),
            "Y": sc.get("Y"),
            "SR": sc.get("SR"),
            "max_clock_lag_s": s.get("max_clock_lag_seconds"),
            "requests_sent": s.get("requests_sent"),
            "responses_completed": s.get("responses_completed"),
            "format_failures": s.get("format_failures"),
            "runtime_failures": s.get("runtime_failures"),
            "mean_latency_s": s.get("mean_latency_s"),
            "total_tokens": s.get("total_tokens"),
            "tool_acks": s.get("tool_acks"),
            "tool_rejects": s.get("tool_rejects"),
            "guard_stats": json.dumps(s.get("guard_stats") or {}, sort_keys=True),
        })
    if not rows:
        return
    csv_path = suite_dir / "campaign_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES.keys()), required=True)
    parser.add_argument("--out-root", type=Path, default=ROOT / "experiments/eaai/campaign_v1")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--cases", nargs="+", default=STRATIFIED_18_CASES)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = dict(SUITES[args.suite])
    conditions = args.conditions or cfg["conditions"]
    workers = args.workers or cfg["default_workers"]
    tasks = [(cid, cond) for cond in conditions for cid in args.cases]
    (args.out_root / args.suite).mkdir(parents=True, exist_ok=True)
    print(f"[campaign] suite={args.suite} total_slots={len(tasks)} workers={workers} duration={args.duration}s", flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(run_one, cfg, args.suite, cid, cond, args.out_root, args.duration, args.seed): (cid, cond)
            for cid, cond in tasks
        }
        for fut in as_completed(futs):
            cid, cond = futs[fut]
            res = fut.result()
            done += 1
            sc = res.get("score") or {}
            print(
                f"[{done}/{len(tasks)}] {cid} {cond}: status={res.get('status')} "
                f"C={sc.get('C')} S={sc.get('S')} D={sc.get('D')} Y={sc.get('Y')} "
                f"ack/rej={res.get('tool_acks')}/{res.get('tool_rejects')} lat={res.get('mean_latency_s')}s",
                flush=True,
            )
            write_summary_csv(args.out_root, args.suite)

    print(f"[campaign] finished {args.suite}; CSV written to {args.out_root / args.suite / 'campaign_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
