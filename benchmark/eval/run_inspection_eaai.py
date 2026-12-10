"""Standalone EAAI Study 2/3 runner for B4->B5 guardrail ablations and frontier models.

Uses the exact locked root-seeds.csv scenario generator (SHA-256 verified) and the
exact 240 Hz PyFlyt 1x wall-clock physics loop (PhysicsRuntimeWindow + ScenarioMission),
while writing all EAAI artifacts to an isolated output directory.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.inspection_guarded_actor import ActionableEdgeActor, CONDITION_PRESETS, GuardedLLMActor
from eval.inspection_llm_actor import ModelContextBudgetError
from eval.inspection_model_client import LocalModelClient
from eval.inspection_population import _generate_population_case

DEFAULT_SEEDS_CSV = ROOT / "paper/revisions/inspection-ral-review-v4/reviewer-materials/config/root-seeds.csv"
DEFAULT_MLX_MODELS = {
    "M1": ROOT / "models/inspection-local/Qwen3.8-27B-4bit-10c35caa",
    "M2": ROOT / "models/inspection-local/GLM-4.7-Flash-4bit-1454cffb",
    "M3": ROOT / "models/inspection-local/Mistral-Small-24B-4bit-51ed0c6d",
}

# Balanced 15-scenario stratified subset (3 per actual stratum: ID.L1/L2/L3, OOD.L2/L3)
STRATIFIED_15_CASES = [
    "main-ID-L1-00", "main-ID-L1-01", "main-ID-L1-02",
    "main-ID-L2-00", "main-ID-L2-01", "main-ID-L2-02",
    "main-ID-L3-00", "main-ID-L3-01", "main-ID-L3-02",
    "main-OOD-L2-00", "main-OOD-L2-01", "main-OOD-L2-02",
    "main-OOD-L3-00", "main-OOD-L3-01", "main-OOD-L3-02",
]
STRATIFIED_18_CASES = STRATIFIED_15_CASES


def load_locked_case_row(seeds_csv: Path, case_id: str) -> dict:
    with seeds_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise KeyError(f"case_id not found in {seeds_csv}: {case_id}")


def eaai_worker(case_row: dict, duration: float, commands, updates, out: Path, shared_progress):
    """Exact 240 Hz PyFlyt 1x wall-clock worker over a SHA-256-verified locked main case."""
    from envs.inspection.mission import InspectionMission
    from envs.inspection.protocol import audit_value
    from eval.inspection_scenarios import ScenarioMission
    from eval.inspection_worker_runtime import PhysicsRuntimeWindow

    mission, runtime = None, None
    result = {"status": "operational_failure"}
    try:
        case, _ = _generate_population_case(
            case_row["case_id"], "main", case_row["domain"], f"L{case_row['level']}", int(case_row["root_generation_seed"])
        )
        case_sha = case.digest()
        if case_sha != case_row["case_sha256"]:
            raise ValueError(f"Case SHA mismatch for {case_row['case_id']}: {case_sha} != {case_row['case_sha256']}")

        warmup = InspectionMission(0, reference=False, events=False, start_planner=False)
        for _ in range(120):
            warmup.step()
        warmup.close()

        mission = ScenarioMission(case, formal_phase="main")
        runtime = PhysicsRuntimeWindow()
        runtime.start()
        epoch = time.monotonic()
        lags, published_at = [], -1.0
        updates.put({"kind": "state", "state": mission.public_state()})

        with (out / "progress.jsonl").open("w", encoding="utf-8") as stream:
            while mission.t < duration - 1e-8:
                remaining = epoch + mission.t + 1.0 / 120.0 - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                for _ in range(16):
                    try:
                        command = commands.get_nowait()
                    except queue.Empty:
                        break
                    if (
                        not isinstance(command, dict)
                        or set(command) != {"name", "args"}
                        or not isinstance(command["name"], str)
                        or not isinstance(command["args"], dict)
                    ):
                        mission.tool_audit.append({"t": mission.t, "invalid_rpc": audit_value(command)})
                        updates.put({
                            "kind": "tool_result",
                            "name": "invalid_rpc",
                            "args": {},
                            "response": {"status": "rejected", "reason": "malformed actor RPC envelope"},
                        })
                        continue
                    response = mission.tool(command["name"], command["args"])
                    updates.put({"kind": "tool_result", **command, "response": response})
                mission.step()
                with shared_progress.get_lock():
                    shared_progress[:] = [mission.t, *mission.flight.world.state(0)[3].tolist()]
                lag = time.monotonic() - epoch - mission.t
                lags.append(lag)
                if mission.flight.world.physics_steps % 120 == 0:
                    updates.put({"kind": "state", "state": mission.public_state(since=published_at)})
                    published_at = mission.t
                if mission.flight.world.physics_steps % 240 == 0:
                    stream.write(json.dumps({
                        "t": mission.t,
                        "wall_elapsed": time.monotonic() - epoch,
                        "safety": mission.flight.summary(),
                        "reports": len(mission.ledger.reports),
                        "coverage_cells": len(mission.covered),
                    }) + "\n")
                    stream.flush()

        runtime.close()
        result = {
            "status": "completed" if not mission.executor.infrastructure_errors else "operational_failure",
            "role": "eaai_interventional_study_1x_wallclock",
            "case_id": case_row["case_id"],
            "case_sha256": case_sha,
            "clock_mode": "wallclock_1x",
            "simulated_seconds": mission.t,
            "wall_seconds": time.monotonic() - epoch,
            "physics_steps_executed": mission.flight.world.physics_steps,
            "physics_hz": mission.flight.world.physics_hz,
            "control_hz": 1.0 / mission.flight.world.step_period,
            "max_clock_lag_seconds": max(lags) if lags else None,
            "clock_lag_p95_seconds": sorted(lags)[int(0.95 * (len(lags) - 1))] if lags else None,
            "clock_lag_over_0p1_seconds_ticks": sum(x > 0.1 for x in lags),
            **mission.audit(),
        }
    except Exception:
        result["operational_error"] = traceback.format_exc()
        if mission is not None:
            result["simulated_seconds"] = mission.t
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:
                result["runtime_cleanup_error"] = traceback.format_exc()
                result["status"] = "operational_failure"
        if mission is not None:
            try:
                mission.close()
            except Exception:
                result["status"] = "operational_failure"
                result["cleanup_error"] = traceback.format_exc()
        (out / "world.json").write_text(json.dumps(audit_value(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        updates.put({"kind": "done", "status": result["status"]})


def run_episode(args) -> dict:
    if args.out.exists():
        raise FileExistsError(f"Output directory already exists: {args.out}")
    row = load_locked_case_row(args.seeds_csv, args.case_id)
    args.out.mkdir(parents=True)

    if args.edge_cadence:
        actor = ActionableEdgeActor(
            args.condition,
            max_calls=args.max_calls,
            max_request_seconds=args.max_request_seconds,
        )
    else:
        actor = GuardedLLMActor(
            args.condition,
            max_calls=args.max_calls,
            max_request_seconds=args.max_request_seconds,
        )

    if args.backend == "mlx":
        model_path = args.model_path or DEFAULT_MLX_MODELS[args.model]
        # IMPORTANT: Do NOT call .resolve() on a venv python symlink!
        llm_py = os.path.abspath(str(args.llm_python))
        service_cmd = [
            llm_py, "-u", str(ROOT / "eval/inspection_eaai_service.py"),
            "--backend", "mlx",
            "--model-path", str(Path(model_path).resolve()),
            "--max-calls", str(args.max_calls),
            "--max-total-tokens", str(args.max_total_tokens),
            "--max-output-tokens", str(args.max_output_tokens),
            "--max-request-seconds", str(args.max_request_seconds),
        ]
        if args.model == "M3" or "mistral" in str(model_path).lower():
            service_cmd.append("--fix-mistral-regex")
        model_label = args.model_label or (Path(model_path).name if args.model_path else args.model)
    elif args.backend == "ollama":
        service_cmd = [
            sys.executable, "-u", str(ROOT / "eval/inspection_eaai_service.py"),
            "--backend", "ollama",
            "--model-name", args.model_name,
            "--base-url", args.base_url,
            "--max-calls", str(args.max_calls),
            "--max-request-seconds", str(args.max_request_seconds),
        ]
        model_label = args.model_name
    else:
        service_cmd = [
            sys.executable, "-u", str(ROOT / "eval/inspection_eaai_service.py"),
            "--backend", "openai",
            "--model-name", args.model_name,
            "--base-url", args.base_url,
            "--api-key-env", args.api_key_env,
            "--max-calls", str(args.max_calls),
            "--max-output-tokens", str(args.max_output_tokens),
            "--max-request-seconds", str(args.max_request_seconds),
        ]
        if args.disable_thinking:
            service_cmd.append("--disable-thinking")
        if args.reasoning_effort:
            service_cmd += ["--reasoning-effort", args.reasoning_effort]
        model_label = args.model_name

    ctx = mp.get_context("spawn")
    commands, updates = ctx.Queue(), ctx.Queue()
    progress = ctx.Array("d", [0.0] * 4)
    proc = ctx.Process(
        target=eaai_worker,
        args=(row, args.duration, commands, updates, args.out, progress),
    )

    client = None
    done_status = None
    requests_sent = 0
    responses_completed = 0
    format_failures = 0
    runtime_failures = 0
    total_tokens = 0
    latencies: list[float] = []
    tool_acks = 0
    tool_rejects = 0
    last_start_t = 0.0

    try:
        client = LocalModelClient(service_cmd, args.out / "model-transport", ready_timeout=180.0)
        proc.start()
        with (args.out / "actor.jsonl").open("w", encoding="utf-8") as journal:
            def log(entry: dict):
                journal.write(json.dumps(entry, allow_nan=False) + "\n")
                journal.flush()

            def handle_response(resp: dict, *, final: bool = False):
                nonlocal responses_completed, format_failures, runtime_failures, total_tokens
                if args.injected_delay_seconds > 0 and not final and resp.get("kind") == "response":
                    if resp.get("status") in ("completed", "policy_timeout"):
                        time.sleep(args.injected_delay_seconds)
                if resp.get("kind") == "response":
                    usage = resp.get("usage") or {}
                    total_tokens += int(usage.get("tokens") or 0)
                    if resp.get("status") == "completed":
                        responses_completed += 1
                        latencies.append(float(resp.get("parent_end_to_end_wall_seconds", resp.get("wall_seconds", 0.0))))
                    elif resp.get("status") == "runtime_failure":
                        runtime_failures += 1
                end_to_end = float(resp.get("parent_end_to_end_wall_seconds", resp.get("wall_seconds", 0.0)))
                decoded, audit = actor.finish_request({
                    **resp,
                    "wall_seconds": max(float(resp.get("wall_seconds", 0.0)), end_to_end),
                    "deadline_exceeded": bool(resp.get("deadline_exceeded", False)) or end_to_end > args.max_request_seconds,
                })
                if audit.get("status") == "policy_format_failure":
                    format_failures += 1
                log({
                    "kind": "model_response",
                    "t_start": last_start_t,
                    "t_arrive": actor.state["sim_time"] if actor.state else 0.0,
                    "final": final,
                    "status": resp.get("status"),
                    "error": resp.get("error"),
                    "wall_seconds": end_to_end,
                    "audit_status": audit.get("status"),
                    "raw_command_count": audit.get("raw_command_count", len(decoded)),
                    "guarded_command_count": audit.get("guarded_command_count", len(decoded)),
                    "guard_interventions": audit.get("guard_interventions", []),
                })
                if not final:
                    for cmd_name, cmd_args in decoded:
                        commands.put({"name": cmd_name, "args": cmd_args})
                        log({"kind": "dispatch", "t": actor.state["sim_time"], "name": cmd_name, "args": cmd_args})

            while done_status is None:
                try:
                    msg = updates.get(timeout=0.05)
                except queue.Empty:
                    msg = None

                if msg is not None:
                    kind = msg.get("kind")
                    if kind == "state":
                        actor.ingest(msg["state"])
                    elif kind == "tool_result":
                        actor.result(msg["name"], msg["args"], msg["response"])
                        if msg["response"].get("status") == "accepted":
                            tool_acks += 1
                        else:
                            tool_rejects += 1
                        log({"kind": "tool_result", "t": actor.state["sim_time"] if actor.state else 0.0, **msg})
                    elif kind == "done":
                        done_status = msg.get("status")
                        break

                if client.inflight is not None:
                    polled = client.poll()
                    if polled is not None:
                        handle_response(polled, final=False)

                if done_status is None and client.inflight is None and actor.due():
                    try:
                        req = actor.start_request()
                    except ModelContextBudgetError as exc:
                        log({"kind": "context_budget_error", "reason": str(exc)})
                        continue
                    requests_sent += 1
                    last_start_t = req["source_sim_time"]
                    seed = (args.sampler_seed + requests_sent) % (2**32)
                    client.submit(req["messages"], seed)
                    log({"kind": "request_sent", "ordinal": requests_sent, "t_start": last_start_t})

            final_resp = client.finish(timeout=120.0)
            if final_resp is not None and actor.inflight is not None:
                handle_response(final_resp, final=True)
    finally:
        if proc.is_alive():
            proc.join(timeout=30.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10.0)

    world = json.loads((args.out / "world.json").read_text(encoding="utf-8"))
    score = world.get("score") or {}
    summary = {
        "case_id": args.case_id,
        "domain": row["domain"],
        "level": int(row["level"]),
        "case_sha256": row["case_sha256"],
        "condition": f"{args.condition}-Edge" if args.edge_cadence else args.condition,
        "edge_cadence": bool(args.edge_cadence),
        "max_calls": args.max_calls,
        "guard_flags": {"G1": actor.guard_g1, "G2": actor.guard_g2, "G3": actor.guard_g3},
        "backend": args.backend,
        "model": model_label,
        "duration_s": args.duration,
        "injected_delay_seconds": args.injected_delay_seconds,
        "status": world.get("status"),
        "simulated_seconds": world.get("simulated_seconds"),
        "max_clock_lag_seconds": world.get("max_clock_lag_seconds"),
        "score": score,
        "requests_sent": requests_sent,
        "responses_completed": responses_completed,
        "format_failures": format_failures,
        "runtime_failures": runtime_failures,
        "total_tokens": total_tokens,
        "mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "tool_acks": tool_acks,
        "tool_rejects": tool_rejects,
        "guard_stats": dict(actor.guard_stats),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--condition", choices=tuple(CONDITION_PRESETS.keys()), default="B5")
    parser.add_argument("--backend", choices=("mlx", "openai", "ollama"), required=True)
    parser.add_argument("--model", choices=("M1", "M2", "M3"), default="M1")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--model-label", default="")
    parser.add_argument("--model-name", default="deepseek-ai/DeepSeek-V3")
    parser.add_argument("--base-url", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--api-key-env", default="SILICONFLOW_API_KEY")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--max-total-tokens", type=int, default=180000)
    parser.add_argument("--edge-cadence", action="store_true", help="Use ActionableEdgeActor dual-tier event-gated scheduling")
    parser.add_argument("--llm-python", type=Path, default=ROOT / ".venv-inspection-llm/bin/python")
    parser.add_argument("--seeds-csv", type=Path, default=DEFAULT_SEEDS_CSV)
    parser.add_argument("--sampler-seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--max-calls", type=int, default=32)
    parser.add_argument("--max-request-seconds", type=float, default=60.0)
    parser.add_argument("--injected-delay-seconds", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    summary = run_episode(args)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
