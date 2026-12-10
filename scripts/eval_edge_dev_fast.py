"""Fast-sim realistic-latency evaluator & online DAgger collector for Study 4 edge MLX models.

Runs a real local 4-bit MLX model via LocalModelClient (Apple M5 Max Metal GPU) and
advances the 240 Hz PyFlyt physics clock by each turn's ACTUAL measured wall-clock
inference latency `wall_s` before delivering the model's reply.

Evaluates on the 6 strictly disjoint dev-val scenarios (3 ID + 3 OOD, zero overlap with
train-ID or locked STRATIFIED_15), or collects online DAgger relabeled turns on fresh
disjoint train-ID scenarios.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / 'benchmark').is_dir():
    sys.path.insert(0, str(ROOT / 'benchmark'))

from eval.inspection_guarded_actor import ActionableEdgeActor, GuardedLLMActor
from eval.inspection_model_client import LocalModelClient
from eval.inspection_population import generate_development_population_case
from eval.inspection_scenarios import ScenarioMission
from scripts.collect_edge_sft_data import async_public_teacher_reply, load_locked_shas

DEV_CASES = [
    ("devext-val-ID-L1-00", "ID", "L1", 2026129900),
    ("devext-val-ID-L2-00", "ID", "L2", 2026129901),
    ("devext-val-ID-L3-00", "ID", "L3", 2026129902),
    ("devext-val-OOD-L2-00", "OOD", "L2", 2026129903),
    ("devext-val-OOD-L2-01", "OOD", "L2", 2026129904),
    ("devext-val-OOD-L3-00", "OOD", "L3", 2026129905),
]


def run_one_fast_mlx(
    model_path: Path,
    llm_python: Path,
    case_spec: tuple[str, str, str, int],
    *,
    condition: str = "B5",
    edge_cadence: bool = False,
    max_calls: int = 32,
    collect_dagger: bool = False,
    sampler_seed: int = 42,
) -> dict:
    cid, dom, lv, seed = case_spec
    case, _ = generate_development_population_case(cid, dom, lv, seed)
    case_sha = case.digest()

    if edge_cadence:
        actor = ActionableEdgeActor(condition, max_calls=max_calls, max_request_seconds=60.0)
    else:
        actor = GuardedLLMActor(condition, max_calls=max_calls, max_request_seconds=60.0)

    tmp_transport = ROOT / "experiments/eaai/_tmp_dev_transport" / f"{cid}_{condition}_{int(time.time()*1000)}"
    tmp_transport.parent.mkdir(parents=True, exist_ok=True)
    service_cmd = [
        os.path.abspath(str(llm_python)), "-u", str(ROOT / "eval/inspection_eaai_service.py"),
        "--backend", "mlx",
        "--model-path", str(model_path.resolve()),
        "--max-calls", str(max_calls),
        "--max-total-tokens", str(max(300000, max_calls * 9000)),
        "--max-output-tokens", "768",
        "--max-request-seconds", "60.0",
        "--temperature", "0.0",
    ]
    client = LocalModelClient(service_cmd, tmp_transport, ready_timeout=180.0)

    m = ScenarioMission(case, start_planner=True)
    pub = -1.0
    inflight = None  # (arrive_t, resp, req, teacher_reply_at_t0)
    calls = fmt_fail = acks = rejs = 0
    latencies: list[float] = []
    dagger_samples: list[dict] = []

    t_wall0 = time.monotonic()
    try:
        while m.t < 600.0 - 1e-8:
            m.step()
            if m.flight.world.physics_steps % 120 == 0:
                st = m.public_state(since=pub)
                pub = m.t
                actor.ingest(st)

                if inflight is not None and m.t >= inflight[0]:
                    _, resp, req, teacher_obj = inflight
                    inflight = None
                    wall_s = float(resp.get("wall_seconds", 1.0))
                    latencies.append(wall_s)
                    decoded, audit = actor.finish_request({
                        **resp,
                        "wall_seconds": wall_s,
                        "deadline_exceeded": bool(resp.get("deadline_exceeded", False)),
                    })
                    if audit.get("status") == "policy_format_failure":
                        fmt_fail += 1
                    turn_rejs = 0
                    for name, a in decoded:
                        r = m.tool(name, a)
                        actor.result(name, a, r)
                        if r.get("status") == "accepted":
                            acks += 1
                        else:
                            rejs += 1
                            turn_rejs += 1
                    if collect_dagger and teacher_obj is not None:
                        teacher_raw = json.dumps(teacher_obj, separators=(",", ":"), ensure_ascii=False)
                        student_names = [n for n, _ in decoded]
                        teacher_names = [c["name"] for c in teacher_obj["commands"]]
                        is_diff = (audit.get("status") == "policy_format_failure") or (turn_rejs > 0) or (student_names != teacher_names)
                        has_dyn_obs = any(c["name"] == "observe_track" for c in teacher_obj["commands"])
                        if is_diff or has_dyn_obs:
                            dagger_samples.append({
                                "case_id": cid,
                                "domain": dom,
                                "level": lv,
                                "prompt_cond": condition,
                                "is_correction": is_diff,
                                "n_commands": len(teacher_obj["commands"]),
                                "messages": req["messages"] + [{"role": "assistant", "content": teacher_raw}],
                            })

                if inflight is None and actor.due():
                    req = actor.start_request()
                    teacher_obj = async_public_teacher_reply(actor) if collect_dagger else None
                    calls += 1
                    client.submit(req["messages"], (sampler_seed + calls) % (2**32))
                    # Block until real MLX Metal inference completes, then inject its exact wall_s into sim time
                    resp = None
                    while resp is None:
                        resp = client.poll()
                        if resp is None:
                            time.sleep(0.01)
                    wall_s = float(resp.get("wall_seconds", 1.0))
                    inflight = (m.t + wall_s, resp, req, teacher_obj)
    finally:
        client.finish(timeout=30.0)
        sc = m.grade()
        m.close()

    return {
        "case_id": cid,
        "case_sha256": case_sha,
        "domain": dom,
        "level": lv,
        "condition": f"{condition}-Edge" if edge_cadence else condition,
        "calls": calls,
        "mean_lat_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "fmt_fail": fmt_fail,
        "acks": acks,
        "rejs": rejs,
        "wall_s": round(time.monotonic() - t_wall0, 1),
        "score": {k: sc[k] for k in ("C", "S", "D", "Q", "H", "E", "Y", "SR")},
        "dagger_samples": dagger_samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--llm-python", type=Path, default=ROOT / ".venv-inspection-llm/bin/python")
    parser.add_argument("--condition", default="B5")
    parser.add_argument("--edge-cadence", action="store_true")
    parser.add_argument("--max-calls", type=int, default=32)
    parser.add_argument("--mode", choices=("dev", "dagger"), default="dev")
    parser.add_argument("--dagger-n-per-level", type=int, default=6)
    parser.add_argument("--dagger-seed-base", type=int, default=2026130000)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--dagger-out-jsonl", type=Path)
    args = parser.parse_args()

    locked_shas = load_locked_shas()
    if args.mode == "dev":
        cases = DEV_CASES
    else:
        cases = []
        idx = 0
        for lv in ("L1", "L2", "L3"):
            for k in range(args.dagger_n_per_level):
                cases.append((f"devext-dagger-ID-{lv}-{k:02d}", "ID", lv, args.dagger_seed_base + idx))
                idx += 1

    results = []
    all_dagger = []
    for k, spec in enumerate(cases):
        cond = args.condition
        if args.mode == "dagger":
            # Mix 2/3 B5 and 1/3 B4 during DAgger rollouts (strictly train-ID, zero OOD)
            cond = "B4" if (k % 3 == 2) else "B5"
        res = run_one_fast_mlx(
            args.model_path,
            args.llm_python,
            spec,
            condition=cond,
            edge_cadence=args.edge_cadence,
            max_calls=args.max_calls,
            collect_dagger=(args.mode == "dagger"),
        )
        assert res["case_sha256"] not in locked_shas, f"LEAK: {res['case_id']}"
        if args.mode == "dagger":
            assert res["domain"] == "ID", f"OOD LEAK IN DAGGER: {res['case_id']}"
            all_dagger.extend(res.pop("dagger_samples"))
        else:
            res.pop("dagger_samples", None)
        results.append(res)
        sc = res["score"]
        dstr = f"{sc['D']:.3f}" if sc["D"] is not None else " None"
        print(
            f"  [{len(results):2d}/{len(cases)}] {res['case_id']:24s} ({res['condition']:7s}) | "
            f"calls={res['calls']:2d} lat={res['mean_lat_s']}s fmt={res['fmt_fail']} ack/rej={res['acks']:2d}/{res['rejs']:2d} | "
            f"C={sc['C']:.3f} S={sc['S']:.3f} D={dstr} Y={sc['Y']:.3f} SR={sc['SR']}",
            flush=True,
        )

    mean_C = sum(r["score"]["C"] for r in results) / len(results)
    mean_S = sum(r["score"]["S"] for r in results) / len(results)
    ds = [r["score"]["D"] for r in results if r["score"]["D"] is not None]
    mean_D = sum(ds) / len(ds) if ds else 0.0
    mean_Y = sum(r["score"]["Y"] for r in results) / len(results)
    sr = sum(r["score"]["SR"] for r in results) / len(results)
    tot_ack = sum(r["acks"] for r in results)
    tot_rej = sum(r["rejs"] for r in results)
    rej_rate = tot_rej / max(1, tot_ack + tot_rej) * 100.0
    lats = [r["mean_lat_s"] for r in results if r["mean_lat_s"] is not None]
    avg_lat = sum(lats) / len(lats) if lats else 0.0
    print(
        f"\n[SUMMARY {args.mode}] n={len(results)} | lat={avg_lat:.2f}s | rej={tot_rej}/{tot_ack+tot_rej} ({rej_rate:.1f}%) | "
        f"C={mean_C:.3f} S={mean_S:.3f} D*={mean_D:.3f} Y={mean_Y:.3f} SR={sr*100:.1f}%",
        flush=True,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.dagger_out_jsonl and all_dagger:
        args.dagger_out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.dagger_out_jsonl.open("w", encoding="utf-8") as f:
            for row in all_dagger:
                f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
        corr = sum(1 for r in all_dagger if r["is_correction"])
        print(f"[DAGGER] saved {len(all_dagger)} turns ({corr} corrections) -> {args.dagger_out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
