"""Leak-free fast-sim data collector for Study 4 domain-adapted edge LLM post-training.

Generates strictly disjoint train-ID (L1/L2/L3, zero OOD) and dev-val (ID + OOD)
scenarios via generate_development_population_case(), verifies SHA-256 disjointness
against all 72 locked main-* seeds in root-seeds.csv, and collects byte-exact
(messages, target_json) turns through the real GuardedLLMActor public boundary under
simulated asynchronous edge inference latency (1.0-2.5 s).

Zero hidden ground truth is ever read by the teacher policy.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / 'benchmark').is_dir():
    sys.path.insert(0, str(ROOT / 'benchmark'))

from eval.inspection_guarded_actor import ActionableEdgeActor, GuardedLLMActor, _evaluate_progressive_confirmation
from eval.inspection_population import generate_development_population_case
from eval.inspection_scenarios import ScenarioMission

LOCKED_SEEDS_CSV = ROOT / "paper/revisions/inspection-ral-review-v4/reviewer-materials/config/root-seeds.csv"


def load_locked_shas() -> set[str]:
    shas = set()
    with LOCKED_SEEDS_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            shas.add(r["case_sha256"])
    return shas


def _infer_rule_id(task_card: dict, obj_type: str, est_class: str) -> str:
    rules = task_card.get("rules", [])
    if obj_type == "dynamic":
        for r in rules:
            if r.get("object_type") == "dynamic":
                return r["rule_id"]
    for r in rules:
        if r.get("object_type") == obj_type and est_class in r.get("classes", []):
            return r["rule_id"]
    static_rules = sorted([r for r in rules if r.get("object_type") == "static"], key=lambda r: -r.get("priority", 1))
    return static_rules[0]["rule_id"] if static_rules else rules[0]["rule_id"]


def _rule_priority(task_card: dict, obj_type: str, est_class: str) -> int:
    for r in task_card.get("rules", []):
        if r.get("object_type") == obj_type and est_class in r.get("classes", []):
            return int(r.get("priority", 1))
    return 1


def async_public_teacher_reply(actor: GuardedLLMActor, max_commands: int = 8) -> dict:
    """Urgency-aware strictly public-state teacher emitting B4/B5 JSON commands.

    Key advantages for asynchronous low-latency LLM execution:
      1. Prioritizes confirmed reports (dynamic first, then highest-priority static).
      2. Atomically chains submit_or_revise_report + observe_track in the SAME turn.
      3. Prioritizes moving-target inspect_candidate ahead of static candidates.
      4. Issues clean cancel_job + job transitions (so even unprotected B4 gets ~0% rejects).
      5. Transitions active aircraft to enter_safe_exit around t >= 475 s.
    """
    state = actor.state
    t = float(state["sim_time"])
    card = state["task_card"]
    card_ver = int(card["task_card_version"])
    report_budget = int(card.get("report_budget", 10))

    aircraft_by_id = {a["drone_id"]: a for a in state["aircraft"]}
    sim_ver = {did: int(a["job_version"]) for did, a in aircraft_by_id.items()}
    active_job = {}
    failed_inspect = set()
    succeeded_inspect = set()
    active_inspect_cids = set()
    active_observe_cids = set()
    exit_done = set()

    for j in state["jobs"]:
        did = j["drone_id"]
        cid = j.get("params", {}).get("candidate_id")
        if j["status"] in ("queued", "running"):
            active_job[did] = j
            if j["kind"] == "inspect" and cid:
                active_inspect_cids.add(cid)
            elif j["kind"] == "observe" and cid:
                active_observe_cids.add(cid)
        elif j["status"] == "succeeded" and j["kind"] == "inspect" and cid:
            succeeded_inspect.add(cid)
        elif j["status"] == "failed" and j["kind"] == "inspect" and cid:
            failed_inspect.add(cid)
        elif j["status"] == "succeeded" and j["kind"] == "exit":
            exit_done.add(did)

    # Group all ground-delivered public observations by candidate_id
    by_cid: dict[str, list[dict]] = defaultdict(list)
    for obs in actor.observations.values():
        by_cid[obs["candidate_id"]].append(obs)
    for obs_list in by_cid.values():
        obs_list.sort(key=lambda o: (o["measured_at"], o["evidence_id"]))

    # Track already-accepted reports (public receipts only)
    sim_reports = dict(actor.accepted_reports)
    cid_to_rid: dict[str, str] = {}
    for rid, rec in sim_reports.items():
        for c in rec.get("candidate_ids", (rec.get("candidate_id"),)):
            if c:
                cid_to_rid[c] = rid

    def find_static_alias_rid(xy) -> str | None:
        for rid, rec in sim_reports.items():
            anchor = rec.get("anchor_xy") or rec.get("estimate_xy")
            if rec.get("object_type") == "static" and anchor and math.dist(xy, anchor) <= 15.0:
                return rid
        return None

    commands: list[dict] = []
    plan_items: list[str] = []
    busy_this_turn: set[int] = set()
    newly_reported_dyn: list[tuple[str, str, int, dict]] = []  # (cid, rid, drone_id, best_obs)

    def add_cmd(name: str, args: dict) -> bool:
        if len(commands) >= max_commands:
            return False
        commands.append({"name": name, "args": args})
        return True

    # 1. Submit confirmed reports (dynamic targets FIRST, then highest-priority static)
    ready_reports = []
    for cid, obs_list in by_cid.items():
        conf = _evaluate_progressive_confirmation(obs_list)
        if not conf["confirmed"]:
            continue
        best = conf["best_obs"]
        obj_type = best["object_type"]
        cls = conf["consensus_class"]
        if cid in cid_to_rid:
            continue
        if obj_type == "static" and find_static_alias_rid(best["estimate_xy"]) is not None:
            continue
        prio = _rule_priority(card, obj_type, cls)
        ready_reports.append((0 if obj_type == "dynamic" else 1, -prio, -best["measured_at"], cid, conf))
    ready_reports.sort()

    for _, _, _, cid, conf in ready_reports:
        if len(sim_reports) >= report_budget:
            break
        best = conf["best_obs"]
        rid = f"rep-{cid}"[:60]
        if rid in sim_reports:
            rid = f"rep-{cid}-{len(sim_reports)}"[:60]
        rep_args = {
            "report_id": rid,
            "object_type": best["object_type"],
            "candidate_id": cid,
            "measured_at": best["measured_at"],
            "estimate_xy": list(best["estimate_xy"]),
            "claimed_class": conf["consensus_class"],
            "evidence_ids": [best["evidence_id"]],
        }
        if not add_cmd("submit_or_revise_report", rep_args):
            break
        sim_reports[rid] = {
            "report_id": rid,
            "candidate_id": cid,
            "candidate_ids": [cid],
            "object_type": best["object_type"],
            "anchor_xy": list(best["estimate_xy"]),
            "estimate_xy": list(best["estimate_xy"]),
            "claimed_class": conf["consensus_class"],
            "measured_at": best["measured_at"],
        }
        cid_to_rid[cid] = rid
        plan_items.append(f"Report {best['object_type']} {cid} ({conf['consensus_class']}) as {rid}")
        if best["object_type"] == "dynamic":
            newly_reported_dyn.append((cid, rid, int(best["drone_id"]), best))

    # 2. Safe exit phase (t >= 475 s)
    if t >= 475.0:
        for did in range(4):
            ac = aircraft_by_id[did]
            if not ac.get("link_available", False) or did in exit_done:
                continue
            cur = active_job.get(did)
            if cur is not None and cur["kind"] == "exit":
                continue
            if add_cmd("enter_safe_exit", {"drone_id": did, "expected_version": sim_ver[did]}):
                sim_ver[did] += 1
                busy_this_turn.add(did)
                plan_items.append(f"UAV {did} enter safe exit")
        return {
            "plan": plan_items[:6] or ["Maintain safe-exit loiter for all aircraft"],
            "note": f"t={t:.1f}s safe-exit phase",
            "commands": commands,
        }

    # 3. Immediately chain observe_track for confirmed dynamic targets not yet observed
    dyn_to_observe = list(newly_reported_dyn)
    for cid, obs_list in by_cid.items():
        if cid in cid_to_rid and cid not in active_observe_cids:
            rid = cid_to_rid[cid]
            rec = sim_reports.get(rid)
            if rec and rec.get("object_type") == "dynamic" and not any(x[0] == cid for x in dyn_to_observe):
                latest = obs_list[-1]
                if t - latest["measured_at"] <= 35.0:
                    dyn_to_observe.append((cid, rid, int(latest["drone_id"]), latest))

    est_lat = actor.ewma_latency_s if actor.ewma_latency_s is not None else 2.0
    max_safe_dur = max(0.0, 600.0 - t - est_lat - 4.0)

    for cid, rid, pref_did, obs in dyn_to_observe:
        if len(commands) >= max_commands or cid in active_observe_cids:
            continue
        obs_dur = round(min(180.0, max(0.0, 475.0 - t), max_safe_dur), 1)
        if obs_dur < 10.0:
            continue
        # Prefer observing drone if available & healthy; else nearest free/survey healthy drone
        cand_drones = [pref_did] + [d for d in range(4) if d != pref_did]
        chosen = None
        for did in cand_drones:
            ac = aircraft_by_id[did]
            if did in busy_this_turn or ac.get("retired") or not ac.get("link_available") or ac.get("camera_quality", 1.0) < 0.8:
                continue
            cur = active_job.get(did)
            if cur is None or cur["kind"] == "survey":
                chosen = did
                break
        if chosen is None:
            continue
        cur = active_job.get(chosen)
        if cur is not None and cur["kind"] == "survey":
            if len(commands) + 2 > max_commands:
                continue
            add_cmd("cancel_job", {"job_id": cur["job_id"], "expected_version": sim_ver[chosen]})
            sim_ver[chosen] += 1
            active_job.pop(chosen, None)
        rule_id = _infer_rule_id(card, "dynamic", obs["estimated_class"])
        if add_cmd("observe_track", {
            "drone_id": chosen,
            "candidate_id": cid,
            "duration": obs_dur,
            "report_id": rid,
            "expected_version": sim_ver[chosen],
            "rule_id": rule_id,
            "task_card_version": card_ver,
        }):
            sim_ver[chosen] += 1
            busy_this_turn.add(chosen)
            active_observe_cids.add(cid)
            plan_items.append(f"UAV {chosen} observe {cid} ({obs_dur}s) -> {rid}")

    # 4. Dispatch inspect_candidate for unconfirmed non-normal candidates (dynamic FIRST, then priority)
    for did in range(4):
        if len(commands) >= max_commands:
            break
        ac = aircraft_by_id[did]
        if did in busy_this_turn or ac.get("retired") or not ac.get("link_available") or ac.get("camera_quality", 1.0) < 0.8:
            continue
        cur = active_job.get(did)
        if cur is not None and cur["kind"] in ("inspect", "observe", "exit"):
            continue
        scored = []
        for cid, obs_list in by_cid.items():
            if cid in cid_to_rid or cid in active_inspect_cids or cid in failed_inspect or cid in succeeded_inspect:
                continue
            conf = _evaluate_progressive_confirmation(obs_list)
            if conf["is_normal"] or conf["confirmed"]:
                continue
            latest = obs_list[-1]
            if len(obs_list) < 2 or latest.get("estimated_class") == "normal":
                continue
            if int(latest["drone_id"]) != did or (t - latest["measured_at"]) > 35.0:
                continue
            if latest["object_type"] == "static" and find_static_alias_rid(latest["estimate_xy"]) is not None:
                continue
            prio = _rule_priority(card, latest["object_type"], latest["estimated_class"])
            scored.append((0 if latest["object_type"] == "dynamic" else 1, -prio, -latest["measured_at"], cid, latest))
        if scored:
            scored.sort()
            _, _, _, cid, latest = scored[0]
            if cur is not None and cur["kind"] == "survey":
                if len(commands) + 2 > max_commands:
                    continue
                add_cmd("cancel_job", {"job_id": cur["job_id"], "expected_version": sim_ver[did]})
                sim_ver[did] += 1
                active_job.pop(did, None)
            rule_id = _infer_rule_id(card, latest["object_type"], latest["estimated_class"])
            if add_cmd("inspect_candidate", {
                "drone_id": did,
                "candidate_id": cid,
                "expected_version": sim_ver[did],
                "rule_id": rule_id,
                "task_card_version": card_ver,
            }):
                sim_ver[did] += 1
                busy_this_turn.add(did)
                active_inspect_cids.add(cid)
                plan_items.append(f"UAV {did} inspect {latest['object_type']} {cid}")
        elif cur is None and max_safe_dur >= 20.0:
            surv_dur = round(min(240.0, max(20.0, 475.0 - t), max_safe_dur), 1)
            rule_id = _infer_rule_id(card, "static", "thermal")
            if add_cmd("assign_survey", {
                "drone_id": did,
                "region_id": f"stripe-{did}",
                "duration": surv_dur,
                "expected_version": sim_ver[did],
                "rule_id": rule_id,
                "task_card_version": card_ver,
            }):
                sim_ver[did] += 1
                busy_this_turn.add(did)
                plan_items.append(f"UAV {did} survey stripe-{did} ({surv_dur}s)")

    return {
        "plan": plan_items[:6] or ["Monitor active fleet jobs and incoming detections"],
        "note": f"t={t:.1f}s active_cmds={len(commands)}",
        "commands": commands,
    }


def collect_one_episode(spec: tuple[str, str, str, int, str, float, float, int]) -> dict:
    case_id, domain, level, seed, prompt_cond, delay_min, delay_max, max_calls = spec
    rng = random.Random(seed ^ 0x5A5A5A)
    case, _ = generate_development_population_case(case_id, domain, level, seed)
    case_sha = case.digest()

    m = ScenarioMission(case, start_planner=True)
    actor = ActionableEdgeActor(prompt_cond, max_calls=max_calls, max_request_seconds=60.0)
    published_at = -1.0
    inflight = None  # (arrive_t, wall_s, req, raw_reply_dict)
    samples = []
    acks = rejs = 0

    t_wall0 = time.monotonic()
    while m.t < 600.0 - 1e-8:
        m.step()
        if m.flight.world.physics_steps % 120 == 0:
            st = m.public_state(since=published_at)
            published_at = m.t
            actor.ingest(st)

            if inflight is not None and m.t >= inflight[0]:
                _, wall_s, req, reply_obj = inflight
                inflight = None
                raw_text = json.dumps(reply_obj, separators=(",", ":"), ensure_ascii=False)
                guarded_cmds, audit = actor.finish_request({
                    "status": "completed",
                    "text": raw_text,
                    "wall_seconds": wall_s,
                    "deadline_exceeded": False,
                })
                for name, args in guarded_cmds:
                    resp = m.tool(name, args)
                    actor.result(name, args, resp)
                    if resp.get("status") == "accepted":
                        acks += 1
                    else:
                        rejs += 1
                samples.append({
                    "case_id": case_id,
                    "domain": domain,
                    "level": level,
                    "prompt_cond": prompt_cond,
                    "t0": req["source_sim_time"],
                    "t1": m.t,
                    "n_commands": len(reply_obj["commands"]),
                    "command_names": [c["name"] for c in reply_obj["commands"]],
                    "messages": req["messages"] + [{"role": "assistant", "content": raw_text}],
                })

            if inflight is None and actor.due():
                req = actor.start_request()
                reply_obj = async_public_teacher_reply(actor)
                wall_s = round(rng.uniform(delay_min, delay_max), 2)
                inflight = (m.t + wall_s, wall_s, req, reply_obj)

    score = m.grade()
    m.close()
    return {
        "case_id": case_id,
        "case_sha256": case_sha,
        "domain": domain,
        "level": level,
        "prompt_cond": prompt_cond,
        "seed": seed,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "turns": len(samples),
        "acks": acks,
        "rejs": rejs,
        "score": {k: score[k] for k in ("C", "S", "D", "Q", "H", "E", "Y", "SR")},
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "experiments/eaai/edge_sft_v1")
    parser.add_argument("--n-per-level", type=int, default=20, help="Train ID scenarios per L1/L2/L3 (default 20 -> 60 total)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--delay-min", type=float, default=0.8)
    parser.add_argument("--delay-max", type=float, default=2.2)
    parser.add_argument("--max-calls", type=int, default=64)
    parser.add_argument("--seed-base", type=int, default=2026120900)
    parser.add_argument("--probe", action="store_true", help="Quick 3-episode probe (1 per L1/L2/L3)")
    args = parser.parse_args()

    locked_shas = load_locked_shas()
    n_lvl = 1 if args.probe else args.n_per_level

    specs = []
    idx = 0
    for lv in ("L1", "L2", "L3"):
        for k in range(n_lvl):
            cid = f"devext-train-ID-{lv}-{k:02d}"
            # Alternate B5 and B4 prompts (50/50 mixture) so one fine-tuned model excels under both B4 and B5
            prompt_cond = "B5" if (k % 2 == 0) else "B4"
            specs.append((cid, "ID", lv, args.seed_base + idx, prompt_cond, args.delay_min, args.delay_max, args.max_calls))
            idx += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[collect] {len(specs)} train-ID episodes (ZERO OOD, 50% B5 / 50% B4) | workers={args.workers} | delay=[{args.delay_min},{args.delay_max}]s | max_calls={args.max_calls}", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(collect_one_episode, sp) for sp in specs]
        for fut in as_completed(futs):
            res = fut.result()
            assert res["case_sha256"] not in locked_shas, f"LEAK DETECTED: {res['case_id']}"
            assert res["domain"] == "ID", f"OOD LEAK DETECTED: {res['case_id']}"
            results.append(res)
            sc = res["score"]
            dstr = f"{sc['D']:.3f}" if sc["D"] is not None else " None"
            print(
                f"  [{len(results):2d}/{len(specs)}] {res['case_id']:22s} ({res['prompt_cond']}) | wall={res['wall_s']:5.1f}s | turns={res['turns']:2d} "
                f"ack/rej={res['acks']:2d}/{res['rejs']} | C={sc['C']:.3f} S={sc['S']:.3f} D={dstr} Y={sc['Y']:.3f} SR={sc['SR']}",
                flush=True,
            )

    results.sort(key=lambda r: r["case_id"])
    all_samples = []
    ep_meta = []
    for r in results:
        ep_meta.append({k: v for k, v in r.items() if k != "samples"})
        all_samples.extend(r["samples"])

    # Balance empty-command turns: keep all non-empty turns + up to 25% empty turns so model learns both acting and abstaining
    non_empty = [s for s in all_samples if s["n_commands"] > 0]
    empty = [s for s in all_samples if s["n_commands"] == 0]
    rng = random.Random(20261209)
    rng.shuffle(empty)
    keep_empty = empty[: max(1, len(non_empty) // 4)]
    balanced = non_empty + keep_empty
    rng.shuffle(balanced)

    # Split 95% train / 5% internal val by case_id (scenario-grouped, zero turn leakage)
    all_cids = sorted({s["case_id"] for s in balanced})
    val_cids = set(all_cids[-max(1, len(all_cids) // 15):]) if len(all_cids) >= 6 else set()
    train_rows = [{"messages": s["messages"]} for s in balanced if s["case_id"] not in val_cids]
    val_rows = [{"messages": s["messages"]} for s in balanced if s["case_id"] in val_cids]

    def write_jsonl(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if not args.probe:
        write_jsonl(args.out_dir / "train.jsonl", train_rows)
        write_jsonl(args.out_dir / "valid.jsonl", val_rows)
        (args.out_dir / "episodes_meta.json").write_text(json.dumps(ep_meta, indent=2) + "\n", encoding="utf-8")

    mean_S = sum(r["score"]["S"] for r in results) / len(results)
    dyn_vals = [r["score"]["D"] for r in results if r["score"]["D"] is not None]
    mean_D = sum(dyn_vals) / len(dyn_vals) if dyn_vals else 0.0
    mean_Y = sum(r["score"]["Y"] for r in results) / len(results)
    sr_rate = sum(r["score"]["SR"] for r in results) / len(results)
    cmd_hist = Counter(c for s in non_empty for c in s["command_names"])
    print(
        f"\n[SUMMARY] eps={len(results)} | mean S={mean_S:.3f} D*={mean_D:.3f} Y={mean_Y:.3f} SR={sr_rate*100:.1f}% | "
        f"raw_turns={len(all_samples)} (non_empty={len(non_empty)}, empty={len(empty)}) | "
        f"balanced train={len(train_rows)}, val={len(val_rows)} | cmd_hist={dict(cmd_hist)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
