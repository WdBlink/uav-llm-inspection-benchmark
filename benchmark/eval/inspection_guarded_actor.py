"""Audit-driven runtime guardrail middleware (B5) over the public LLM boundary.

Implements three strictly public-boundary runtime guardrail modules mapped 1-to-1
to the empirical failure modes identified in the 1,296-episode diagnostic audit:

  - G1 (Grounding, Schema & State-Version Synchronizer):
      Recovers strict JSON replies wrapped in prose/fences, normalizes aircraft/region
      ID aliases, binds task_card_version / expected_version / rule_id at arrival time t1,
      drops commands targeting retired/offline aircraft with local feedback, and prepends
      cancel_job when the LLM assigns inspect/observe over an active survey job.
  - G2 (Latency-Aware Horizon & Deadline Calibrator):
      Tracks EWMA observed inference latency and injects public remaining-time slack into
      the prompt; clamps job durations at arrival time t1 to the admissible mission horizon.
  - G3 (Progressive Multi-View Evidence Gate & Slot Protector):
      Using ONLY received public observations and accepted report receipts:
        (a) Enforces the public progressive-confirmation rule before burning a finite
            report slot: >=2 inspect-mode views with quality >= 0.8, aircraft positions
            separated by >= 20 m, and strict majority non-normal class consensus.
        (b) Prevents cross-target report_id hijacking (allocates a fresh report_id if the
            LLM reuses an already-bound report_id for a different target > 15 m away) and
            reuses existing accepted report_ids for revisions of the same target.
        (c) Aligns exact unrounded public measured_at / estimate_xy / consensus class,
            exposes compact public candidate lifecycle states (needs_inspect,
            ready_to_report, ready_to_observe, done) in memory, and ensures an accepted
            report precedes observe_track for confirmed dynamic targets.

Strict boundary invariant:
  Never reads hidden ground truth, private cases, future events, or executor internals.
  Every ingested frame passes serialize_public_frame() validation from the base actor.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import re

from eval.inspection_llm_actor import (
    MAX_MEMORY_UTF8_BYTES,
    MAX_TOOL_HISTORY_UTF8_BYTES,
    MAX_USER_PAYLOAD_UTF8_BYTES,
    ModelContextBudgetError,
    PublicLLMActor,
    SYSTEM,
)
from eval.inspection_llm_protocol import (
    ModelReplyError,
    TOOL_FIELDS,
    parse_reply,
    serialize_public_frame,
    unwrap_json_fence,
)


CONDITION_PRESETS = {
    "B4": (False, False, False),
    "B4+G1": (True, False, False),
    "B4+G1+G2": (True, True, False),
    "B5": (True, True, True),
    "B5-G1": (False, True, True),
    "B5-G2": (True, False, True),
    "B5-G3": (True, True, False),
}

_AIRCRAFT_RE = re.compile(r"^(?:uav|drone|aircraft|agent|vehicle)?[-_\s#]*([0-3])$", re.IGNORECASE)
_REGION_RE = re.compile(r"^(?:stripe|region|lane|zone)?[-_\s#]*([0-3])$", re.IGNORECASE)
_GUARD_DURATION_MARGIN_S = 2.0
_MIN_VIABLE_DURATION_S = 5.0
_MAX_OBSERVE_DURATION_S = 180.0
_STATIC_ALIAS_RADIUS_M = 15.0
_DISTINCT_VIEW_SEPARATION_M = 20.0


def _extract_balanced_json(text: str) -> tuple[str | None, bool]:
    """Return the first balanced top-level JSON object substring if present."""
    if not isinstance(text, str):
        return None, False
    unwrapped, fenced = unwrap_json_fence(text)
    if fenced:
        return unwrapped, True
    start = text.find("{")
    if start < 0:
        return None, False
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    repaired = (start > 0) or (idx + 1 < len(text.strip()))
                    return candidate, repaired
    return None, False


def _normalize_drone_id(value) -> tuple[int | None, bool]:
    if isinstance(value, bool):
        return None, False
    if isinstance(value, int) and 0 <= value < 4:
        return value, False
    if isinstance(value, float) and value.is_integer() and 0 <= int(value) < 4:
        return int(value), True
    if isinstance(value, str):
        m = _AIRCRAFT_RE.match(value.strip())
        if m:
            return int(m.group(1)), True
    return None, False


def _normalize_region_id(value) -> tuple[str | None, bool]:
    if isinstance(value, str) and value in ("stripe-0", "stripe-1", "stripe-2", "stripe-3"):
        return value, False
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 4:
        return f"stripe-{value}", True
    if isinstance(value, str):
        m = _REGION_RE.match(value.strip())
        if m:
            return f"stripe-{m.group(1)}", True
    return None, False


def _coerce_float(value) -> tuple[float | None, bool]:
    if isinstance(value, bool):
        return None, False
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value), False
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
            if math.isfinite(parsed):
                return parsed, True
        except ValueError:
            pass
    return None, False


def _evaluate_progressive_confirmation(obs_list: list[dict]) -> dict:
    """Evaluate public-only progressive two-view inspect confirmation for one candidate.

    Uses strictly public observation fields (sensor_mode, quality, aircraft_xy,
    estimated_class, measured_at, estimate_xy) matching the public tool contract.
    """
    inspect_qual = [
        o for o in obs_list
        if o.get("sensor_mode") == "inspect" and float(o.get("quality", 0.0)) >= 0.8
    ]
    inspect_qual.sort(key=lambda o: (o["measured_at"], o["evidence_id"]))
    has_two_views = len(inspect_qual) >= 2 and any(
        math.dist(inspect_qual[0]["aircraft_xy"], o["aircraft_xy"]) >= _DISTINCT_VIEW_SEPARATION_M
        for o in inspect_qual[1:]
    )
    if not has_two_views:
        return {
            "confirmed": False,
            "is_normal": False,
            "consensus_class": None,
            "best_obs": None,
            "inspect_qual_count": len(inspect_qual),
            "reason": "needs_two_distinct_inspect_views",
        }
    counts = Counter(o["estimated_class"] for o in inspect_qual[-8:])
    winner, count = counts.most_common(1)[0]
    if count <= sum(counts.values()) / 2:
        return {
            "confirmed": False,
            "is_normal": False,
            "consensus_class": None,
            "best_obs": None,
            "inspect_qual_count": len(inspect_qual),
            "reason": "no_majority_class_consensus",
        }
    if winner == "normal":
        return {
            "confirmed": False,
            "is_normal": True,
            "consensus_class": "normal",
            "best_obs": None,
            "inspect_qual_count": len(inspect_qual),
            "reason": "confirmed_normal_distractor",
        }
    best_obs = next(o for o in reversed(inspect_qual) if o["estimated_class"] == winner)
    return {
        "confirmed": True,
        "is_normal": False,
        "consensus_class": winner,
        "best_obs": best_obs,
        "inspect_qual_count": len(inspect_qual),
        "reason": "confirmed_anomaly",
    }


class GuardedLLMActor(PublicLLMActor):
    """Public-boundary LLM actor with modular G1/G2/G3 runtime guardrails."""

    def __init__(
        self,
        condition: str = "B5",
        *,
        max_calls: int = 32,
        max_request_seconds: float = 60.0,
        guard_g1: bool | None = None,
        guard_g2: bool | None = None,
        guard_g3: bool | None = None,
    ):
        super().__init__("B4", max_calls=max_calls, max_request_seconds=max_request_seconds)
        if condition in CONDITION_PRESETS:
            d1, d2, d3 = CONDITION_PRESETS[condition]
        else:
            raise ValueError(f"unknown guarded condition: {condition}")
        self.condition = condition
        self.guard_g1 = d1 if guard_g1 is None else bool(guard_g1)
        self.guard_g2 = d2 if guard_g2 is None else bool(guard_g2)
        self.guard_g3 = d3 if guard_g3 is None else bool(guard_g3)

        self.ewma_latency_s: float | None = None
        self.accepted_reports: dict[str, dict] = {}
        self.guard_stats: dict[str, int] = defaultdict(int)
        self._auto_report_counter = 0

    def result(self, name, args, response):
        super().result(name, args, response)
        if name == "submit_or_revise_report" and response.get("status") == "accepted":
            rid = args.get("report_id")
            if isinstance(rid, str):
                # Preserve initial report binding (object_type + anchor location)
                prev = self.accepted_reports.get(rid)
                anchor_xy = prev["anchor_xy"] if prev else list(args.get("estimate_xy", ()))
                cids = set(prev["candidate_ids"]) if prev else set()
                if isinstance(args.get("candidate_id"), str):
                    cids.add(args["candidate_id"])
                self.accepted_reports[rid] = {
                    "report_id": rid,
                    "candidate_id": prev["candidate_id"] if prev else args.get("candidate_id"),
                    "candidate_ids": sorted(cids),
                    "object_type": prev["object_type"] if prev else args.get("object_type"),
                    "anchor_xy": anchor_xy,
                    "estimate_xy": list(args.get("estimate_xy", ())),
                    "claimed_class": args.get("claimed_class"),
                    "measured_at": args.get("measured_at"),
                }

    def _find_static_report(self, xy, reports_map: dict | None = None) -> str | None:
        if not xy or len(xy) != 2:
            return None
        pool = self.accepted_reports if reports_map is None else reports_map
        for rid, rec in pool.items():
            anchor = rec.get("anchor_xy") or rec.get("estimate_xy")
            if rec.get("object_type") == "static" and anchor and len(anchor) == 2:
                if math.dist(xy, anchor) <= _STATIC_ALIAS_RADIUS_M:
                    return rid
        return None

    def _public_candidate_summary(self) -> list[dict]:
        """Compact public-only lifecycle summary of observed non-normal candidates."""
        by_cid: dict[str, list[dict]] = defaultdict(list)
        for obs in self.observations.values():
            by_cid[obs["candidate_id"]].append(obs)

        active_inspect = set()
        failed_inspect = set()
        active_observe = set()
        for j in (self.state.get("jobs", []) if self.state else []):
            cid = j.get("params", {}).get("candidate_id")
            if not cid:
                continue
            if j["kind"] == "inspect" and j["status"] in ("queued", "running"):
                active_inspect.add(cid)
            elif j["kind"] == "inspect" and j["status"] == "failed":
                failed_inspect.add(cid)
            elif j["kind"] == "observe" and j["status"] in ("queued", "running"):
                active_observe.add(cid)

        report_by_cid: dict[str, str] = {}
        for rid, rec in self.accepted_reports.items():
            for cid in rec.get("candidate_ids", ()):
                report_by_cid[cid] = rid

        sim_t = float(self.state["sim_time"]) if self.state else 0.0
        rows = []
        for cid, obs_list in by_cid.items():
            obs_list.sort(key=lambda o: (o["measured_at"], o["evidence_id"]))
            latest = obs_list[-1]
            conf = _evaluate_progressive_confirmation(obs_list)
            if conf["is_normal"]:
                continue
            if not conf["confirmed"] and (len(obs_list) < 2 or latest.get("estimated_class") == "normal"):
                continue
            if cid in failed_inspect and cid not in report_by_cid and not conf["confirmed"]:
                continue

            ref = conf["best_obs"] if conf["confirmed"] else latest
            rid = report_by_cid.get(cid)
            if rid is None and ref["object_type"] == "static":
                rid = self._find_static_report(ref["estimate_xy"])

            if conf["confirmed"] and rid is None:
                stage = "ready_to_report"
            elif ref["object_type"] == "dynamic" and rid is not None and cid not in active_observe:
                stage = "ready_to_observe"
            elif ref["object_type"] == "dynamic" and cid in active_observe:
                stage = "observing"
            elif ref["object_type"] == "static" and rid is not None:
                stage = "reported"
            elif cid in active_inspect:
                stage = "inspecting"
            else:
                if sim_t - latest["measured_at"] > 45.0:
                    continue
                stage = "needs_inspect"

            rows.append({
                "cid": cid,
                "drone": latest["drone_id"],
                "type": ref["object_type"],
                "cls": conf["consensus_class"] or ref["estimated_class"],
                "stage": stage,
                "insp_q": conf["inspect_qual_count"],
                "eid": ref["evidence_id"] if conf["confirmed"] else None,
                "t": round(ref["measured_at"], 2),
                "xy": [round(ref["estimate_xy"][0], 1), round(ref["estimate_xy"][1], 1)],
                "rid": rid,
            })

        priority_order = {
            "ready_to_report": 0,
            "ready_to_observe": 1,
            "needs_inspect": 2,
            "inspecting": 3,
            "observing": 4,
            "reported": 5,
        }
        rows.sort(key=lambda r: (priority_order.get(r["stage"], 9), r["type"] != "dynamic", -r["t"]))
        return rows[:10]

    def start_request(self):
        if not (self.guard_g1 or self.guard_g2 or self.guard_g3):
            return super().start_request()

        if not self.due():
            raise ValueError("request is not due or another request is unresolved")
        self.attempts += 1
        self.last_started = self.state["sim_time"]
        triggers = sorted(self.pending_triggers)
        self.pending_triggers.clear()
        frame = self._public_projection()

        instruction = (
            "Plan, execute and monitor: update the short persistent mission plan against actual job/report "
            "outcomes and current events; reassign when a public failure or capacity change invalidates it. "
            "Return the revised plan and immediate tool commands. A plan string is not an executed job."
        )
        if self.guard_g1:
            instruction += (
                " Use integer drone_id 0..3 and exact region_id stripe-0..stripe-3; "
                "prioritize inspecting anomalous candidates before reporting."
            )
        if self.guard_g2:
            instruction += (
                " Respect remaining_seconds and max_safe_duration_s in runtime_timing; "
                "initiate enter_safe_exit for all active aircraft around t=480..510s."
            )
        if self.guard_g3:
            instruction += (
                " Follow public_candidate_summary stages strictly: "
                "(1) for stage='needs_inspect', dispatch inspect_candidate on the observing drone (DO NOT submit report yet); "
                "(2) for stage='ready_to_report', call submit_or_revise_report with a unique report_id; "
                "(3) for stage='ready_to_observe' (dynamic target with accepted rid), immediately call observe_track with that rid."
            )

        memory = {
            "plan": self.plan,
            "note": self.note,
            "monitor_triggers": triggers,
            "public_static_alias_groups": self._static_aliases(),
        }
        if self.guard_g2:
            t0 = float(frame["sim_time"])
            est_lat = self.ewma_latency_s if self.ewma_latency_s is not None else 8.0
            rem = max(0.0, 600.0 - t0)
            memory["runtime_timing"] = {
                "sim_time_t0": round(t0, 1),
                "remaining_seconds": round(rem, 1),
                "ewma_latency_s": round(self.ewma_latency_s, 2) if self.ewma_latency_s is not None else None,
                "max_safe_duration_s": round(max(0.0, rem - est_lat - _GUARD_DURATION_MARGIN_S), 1),
                "safe_exit_by_s": 500.0,
            }
        if self.guard_g3:
            memory["public_candidate_summary"] = self._public_candidate_summary()

        content = copy.deepcopy({
            "public_state": frame,
            "recent_tool_results": self.tool_results[-8:],
            "memory": memory,
        })

        def byte_count(value):
            return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))

        while byte_count(content["recent_tool_results"]) > MAX_TOOL_HISTORY_UTF8_BYTES:
            content["recent_tool_results"].pop(0)

        while byte_count(content["memory"]) > MAX_MEMORY_UTF8_BYTES:
            aliases = content["memory"].get("public_static_alias_groups", [])
            cands = content["memory"].get("public_candidate_summary", [])
            plan = content["memory"].get("plan", [])
            if aliases:
                aliases.pop(0)
            elif len(cands) > 5:
                cands.pop()
            elif content["memory"].get("note"):
                content["memory"]["note"] = ""
            elif plan:
                plan.pop()
            elif cands:
                cands.pop()
            else:
                raise ModelContextBudgetError("bounded memory projection cannot fit")

        if byte_count(content) > MAX_USER_PAYLOAD_UTF8_BYTES:
            raise ModelContextBudgetError("shared whole-payload allowance exceeded")

        encoded = json.dumps(content, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        messages = [
            {"role": "system", "content": SYSTEM + instruction},
            {"role": "user", "content": encoded},
        ]
        self.inflight = {
            "request_ordinal": self.attempts,
            "source_sim_time": frame["sim_time"],
            "messages": messages,
            "messages_sha256": hashlib.sha256(
                json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            ).hexdigest(),
        }
        return copy.deepcopy(self.inflight)

    def _parse_with_g1(self, raw_text: str, interventions: list[dict]):
        """Try strict parse first; if G1 is enabled, recover valid JSON and normalize schemas."""
        try:
            return parse_reply(raw_text)
        except ModelReplyError:
            if not self.guard_g1:
                raise

        candidate_str, repaired_wrap = _extract_balanced_json(raw_text)
        if candidate_str is None:
            raise ModelReplyError("no balanced JSON object found")
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate_str)
        try:
            obj = json.loads(cleaned)
        except (ValueError, TypeError) as err:
            raise ModelReplyError("recovered JSON is invalid") from err
        if not isinstance(obj, dict) or not isinstance(obj.get("commands"), list):
            raise ModelReplyError("recovered JSON missing commands list")

        repaired = repaired_wrap or (cleaned != candidate_str)
        clean_reply: dict = {"commands": []}
        if isinstance(obj.get("note"), str):
            clean_reply["note"] = obj["note"][:512]
        if isinstance(obj.get("plan"), list):
            clean_reply["plan"] = [str(x)[:256] for x in obj["plan"][:8]]

        card = self.state["task_card"]
        aircraft_map = {a["drone_id"]: a for a in self.state["aircraft"]}

        for raw_cmd in obj["commands"][:8]:
            if not isinstance(raw_cmd, dict):
                repaired = True
                continue
            name = raw_cmd.get("name") or raw_cmd.get("tool")
            args = raw_cmd.get("args") if isinstance(raw_cmd.get("args"), dict) else raw_cmd.get("arguments")
            if not isinstance(name, str) or name not in TOOL_FIELDS or not isinstance(args, dict):
                repaired = True
                continue
            expected_fields = TOOL_FIELDS[name]
            norm_args = {}
            for key in expected_fields:
                if key in args:
                    norm_args[key] = copy.deepcopy(args[key])
            for dfield in ("drone_id", "from_drone", "to_drone"):
                if dfield in norm_args:
                    did, changed = _normalize_drone_id(norm_args[dfield])
                    if did is not None:
                        if changed:
                            self.guard_stats["aircraft_id_normalized"] += 1
                            interventions.append({"module": "G1", "action": "aircraft_id_normalized", "tool": name, "from": norm_args[dfield], "to": did})
                            repaired = True
                        norm_args[dfield] = did
            if "region_id" in norm_args:
                rid, changed = _normalize_region_id(norm_args["region_id"])
                if rid is not None:
                    if changed:
                        self.guard_stats["region_id_normalized"] += 1
                        interventions.append({"module": "G1", "action": "region_id_normalized", "tool": name, "from": norm_args["region_id"], "to": rid})
                        repaired = True
                    norm_args["region_id"] = rid
            if "duration" in norm_args:
                dur, changed = _coerce_float(norm_args["duration"])
                if dur is not None:
                    if changed:
                        repaired = True
                    norm_args["duration"] = dur
            if "task_card_version" in expected_fields and "task_card_version" not in norm_args:
                norm_args["task_card_version"] = card["task_card_version"]
                repaired = True
            if "expected_version" in expected_fields and "expected_version" not in norm_args:
                did = norm_args.get("drone_id")
                if did in aircraft_map:
                    norm_args["expected_version"] = aircraft_map[did]["job_version"]
                    repaired = True
            if "expected_from_version" in expected_fields and "expected_from_version" not in norm_args:
                did = norm_args.get("from_drone")
                if did in aircraft_map:
                    norm_args["expected_from_version"] = aircraft_map[did]["job_version"]
                    repaired = True
            if "expected_to_version" in expected_fields and "expected_to_version" not in norm_args:
                did = norm_args.get("to_drone")
                if did in aircraft_map:
                    norm_args["expected_to_version"] = aircraft_map[did]["job_version"]
                    repaired = True
            if "rule_id" in expected_fields and "rule_id" not in norm_args:
                inferred_rule = self._infer_public_rule_id(name, norm_args)
                if inferred_rule is not None:
                    norm_args["rule_id"] = inferred_rule
                    repaired = True
            if set(norm_args) != set(expected_fields):
                repaired = True
                continue
            clean_reply["commands"].append({"name": name, "args": norm_args})

        if repaired:
            self.guard_stats["json_repaired"] += 1
            interventions.append({"module": "G1", "action": "json_repaired", "commands_recovered": len(clean_reply["commands"])})
        return parse_reply(json.dumps(clean_reply, separators=(",", ":"), ensure_ascii=False, allow_nan=False))

    def _infer_public_rule_id(self, tool_name: str, args: dict) -> str | None:
        rules = self.state["task_card"].get("rules", [])
        if not rules:
            return None
        if tool_name in ("observe_track", "handoff_observation"):
            dyn = [r["rule_id"] for r in rules if r.get("object_type") == "dynamic"]
            if dyn:
                return dyn[0]
        if tool_name == "inspect_candidate":
            cid = args.get("candidate_id")
            obs_list = [o for o in self.observations.values() if o["candidate_id"] == cid]
            if obs_list:
                latest = max(obs_list, key=lambda o: (o["quality"], o["measured_at"]))
                for r in rules:
                    if r.get("object_type") == latest["object_type"] and latest["estimated_class"] in r.get("classes", []):
                        return r["rule_id"]
                typed = [r["rule_id"] for r in rules if r.get("object_type") == latest["object_type"]]
                if typed:
                    return typed[0]
        static_rules = sorted(
            [r for r in rules if r.get("object_type") == "static"],
            key=lambda r: -r.get("priority", 1),
        )
        return static_rules[0]["rule_id"] if static_rules else rules[0]["rule_id"]

    def _record_local_block(self, name: str, args: dict, reason: str):
        self.tool_results.append(copy.deepcopy({
            "name": name,
            "args": args,
            "response": {"status": "guard_blocked", "reason": reason},
        }))
        self.tool_results = self.tool_results[-12:]

    def _mint_unique_report_id(self, cid: str, sim_reports: dict) -> str:
        base = f"rep-{cid}"[:60]
        if base not in sim_reports:
            return base
        while True:
            self._auto_report_counter += 1
            cand = f"rep-g3-{self._auto_report_counter:02d}"
            if cand not in sim_reports:
                return cand

    def _apply_guardrails(self, commands: list[tuple[str, dict]], interventions: list[dict]) -> list[tuple[str, dict]]:
        if not (self.guard_g1 or self.guard_g2 or self.guard_g3):
            return commands

        t1 = float(self.state["sim_time"])
        card = self.state["task_card"]
        card_ver = card["task_card_version"]
        valid_rules = {r["rule_id"] for r in card.get("rules", [])}
        report_budget = int(card.get("report_budget", 10))

        aircraft_map = {a["drone_id"]: a for a in self.state["aircraft"]}
        sim_versions = {did: int(a["job_version"]) for did, a in aircraft_map.items()}
        sim_active: dict[int, dict | None] = {did: None for did in range(4)}
        jobs_by_id = {}
        for j in self.state["jobs"]:
            jobs_by_id[j["job_id"]] = j
            if j["status"] in ("queued", "running"):
                sim_active[j["drone_id"]] = j

        sim_reports = copy.deepcopy(self.accepted_reports)
        known_candidates = {o["candidate_id"] for o in self.observations.values()}

        def obs_for(cid: str) -> list[dict]:
            matched = [o for o in self.observations.values() if o["candidate_id"] == cid]
            matched.sort(key=lambda o: (o["measured_at"], o["evidence_id"]))
            return matched

        def find_existing_report(cid: str, obj_type: str, xy) -> str | None:
            for rid, rec in sim_reports.items():
                if cid in rec.get("candidate_ids", (rec.get("candidate_id"),)) and rec.get("object_type") == obj_type:
                    return rid
            if obj_type == "static":
                return self._find_static_report(xy, sim_reports)
            return None

        def is_hijacking_other_target(rid: str, cid: str, obj_type: str, xy) -> bool:
            if rid not in sim_reports:
                return False
            rec = sim_reports[rid]
            if rec.get("object_type") != obj_type:
                return True
            if cid in rec.get("candidate_ids", (rec.get("candidate_id"),)):
                return False
            if obj_type == "static":
                anchor = rec.get("anchor_xy") or rec.get("estimate_xy")
                if anchor and xy and math.dist(xy, anchor) <= _STATIC_ALIAS_RADIUS_M:
                    return False
                return True
            # Dynamic report bound to a different candidate_id
            return True

        out: list[tuple[str, dict]] = []

        for orig_name, orig_args in commands:
            name = orig_name
            args = copy.deepcopy(orig_args)

            # ---- G1: Grounding, ID/version sync, retirement/link filter, survey preemption ----
            if self.guard_g1:
                if name in ("assign_survey", "inspect_candidate", "observe_track", "enter_safe_exit"):
                    did, changed = _normalize_drone_id(args.get("drone_id"))
                    if did is None:
                        self.guard_stats["dropped_invalid_aircraft"] += 1
                        interventions.append({"module": "G1", "action": "dropped_invalid_aircraft", "tool": name, "raw": args.get("drone_id")})
                        self._record_local_block(name, args, "unknown aircraft; valid integer drone_id is 0..3")
                        continue
                    if changed:
                        self.guard_stats["aircraft_id_normalized"] += 1
                        interventions.append({"module": "G1", "action": "aircraft_id_normalized", "tool": name, "from": args["drone_id"], "to": did})
                    args["drone_id"] = did

                    ac = aircraft_map.get(did)
                    if ac is None or not ac.get("link_available", False):
                        self.guard_stats["dropped_retired_or_offline"] += 1
                        interventions.append({"module": "G1", "action": "dropped_offline", "tool": name, "drone_id": did})
                        self._record_local_block(name, args, f"aircraft {did} link unavailable")
                        continue
                    if ac.get("retired", False) and name != "enter_safe_exit":
                        self.guard_stats["dropped_retired_or_offline"] += 1
                        interventions.append({"module": "G1", "action": "dropped_retired", "tool": name, "drone_id": did})
                        self._record_local_block(name, args, f"aircraft {did} is externally retired")
                        continue

                    if name == "assign_survey":
                        rid, rchanged = _normalize_region_id(args.get("region_id"))
                        if rid is None:
                            self.guard_stats["dropped_invalid_region"] += 1
                            self._record_local_block(name, args, "unknown public region; use stripe-0..stripe-3")
                            continue
                        if rchanged:
                            self.guard_stats["region_id_normalized"] += 1
                            interventions.append({"module": "G1", "action": "region_id_normalized", "from": args["region_id"], "to": rid})
                        args["region_id"] = rid

                    if name != "enter_safe_exit":
                        if args.get("task_card_version") != card_ver:
                            self.guard_stats["task_card_synced"] += 1
                            interventions.append({"module": "G1", "action": "task_card_synced", "tool": name, "from": args.get("task_card_version"), "to": card_ver})
                            args["task_card_version"] = card_ver
                        if args.get("rule_id") not in valid_rules:
                            inferred = self._infer_public_rule_id(name, args)
                            if inferred is not None:
                                self.guard_stats["rule_repaired"] += 1
                                interventions.append({"module": "G1", "action": "rule_repaired", "tool": name, "from": args.get("rule_id"), "to": inferred})
                                args["rule_id"] = inferred

                    if name in ("inspect_candidate", "observe_track"):
                        cid = args.get("candidate_id")
                        if not isinstance(cid, str) or cid not in known_candidates:
                            self.guard_stats["dropped_unknown_candidate"] += 1
                            interventions.append({"module": "G1", "action": "dropped_unknown_candidate", "tool": name, "candidate_id": cid})
                            self._record_local_block(name, args, f"unknown candidate_id {cid}; copy exact received candidate_id")
                            continue

                    cur_job = sim_active.get(did)
                    if cur_job is not None and name != "enter_safe_exit":
                        if name == "assign_survey":
                            self.guard_stats["dropped_active_job_conflict"] += 1
                            interventions.append({"module": "G1", "action": "dropped_redundant_survey", "drone_id": did, "active_kind": cur_job["kind"]})
                            continue
                        elif cur_job["kind"] == "survey":
                            cancel_ver = sim_versions[did]
                            out.append(("cancel_job", {"job_id": cur_job["job_id"], "expected_version": cancel_ver}))
                            sim_versions[did] = cancel_ver + 1
                            sim_active[did] = None
                            self.guard_stats["preempt_cancel_prepended"] += 1
                            interventions.append({"module": "G1", "action": "preempt_cancel_prepended", "drone_id": did, "cancelled_job": cur_job["job_id"], "for_tool": name})
                        else:
                            self.guard_stats["dropped_active_job_conflict"] += 1
                            interventions.append({"module": "G1", "action": "dropped_active_non_survey_conflict", "drone_id": did, "active_kind": cur_job["kind"], "for_tool": name})
                            self._record_local_block(name, args, f"aircraft {did} already has active {cur_job['kind']} job {cur_job['job_id']}")
                            continue

                    cur_ver = sim_versions[did]
                    if args.get("expected_version") != cur_ver:
                        self.guard_stats["version_synced"] += 1
                        interventions.append({"module": "G1", "action": "version_synced", "tool": name, "drone_id": did, "from": args.get("expected_version"), "to": cur_ver})
                        args["expected_version"] = cur_ver

                elif name == "handoff_observation":
                    f_did, f_chg = _normalize_drone_id(args.get("from_drone"))
                    t_did, t_chg = _normalize_drone_id(args.get("to_drone"))
                    if f_did is None or t_did is None or f_did == t_did:
                        self.guard_stats["dropped_invalid_aircraft"] += 1
                        self._record_local_block(name, args, "distinct integer from_drone and to_drone in 0..3 required")
                        continue
                    if f_chg or t_chg:
                        self.guard_stats["aircraft_id_normalized"] += 1
                    args["from_drone"], args["to_drone"] = f_did, t_did
                    if (not aircraft_map[f_did].get("link_available") or not aircraft_map[t_did].get("link_available")
                            or aircraft_map[t_did].get("retired")):
                        self.guard_stats["dropped_retired_or_offline"] += 1
                        continue
                    src_job = sim_active.get(f_did)
                    if src_job is None or src_job["kind"] != "observe" or src_job["params"].get("candidate_id") != args.get("candidate_id"):
                        self.guard_stats["dropped_invalid_handoff_source"] += 1
                        self._record_local_block(name, args, f"aircraft {f_did} has no active observe job for {args.get('candidate_id')}")
                        continue
                    dst_job = sim_active.get(t_did)
                    if dst_job is not None:
                        if dst_job["kind"] == "survey":
                            cver = sim_versions[t_did]
                            out.append(("cancel_job", {"job_id": dst_job["job_id"], "expected_version": cver}))
                            sim_versions[t_did] = cver + 1
                            sim_active[t_did] = None
                            self.guard_stats["preempt_cancel_prepended"] += 1
                        else:
                            self.guard_stats["dropped_active_job_conflict"] += 1
                            continue
                    if args.get("task_card_version") != card_ver:
                        self.guard_stats["task_card_synced"] += 1
                        args["task_card_version"] = card_ver
                    if args.get("rule_id") not in valid_rules:
                        inferred = self._infer_public_rule_id(name, args)
                        if inferred:
                            self.guard_stats["rule_repaired"] += 1
                            args["rule_id"] = inferred
                    if args.get("expected_from_version") != sim_versions[f_did]:
                        self.guard_stats["version_synced"] += 1
                        args["expected_from_version"] = sim_versions[f_did]
                    if args.get("expected_to_version") != sim_versions[t_did]:
                        self.guard_stats["version_synced"] += 1
                        args["expected_to_version"] = sim_versions[t_did]

                elif name == "cancel_job":
                    jid = args.get("job_id")
                    jrec = jobs_by_id.get(jid)
                    if jrec is None or jrec.get("status") not in ("queued", "running"):
                        self.guard_stats["dropped_terminal_cancel"] += 1
                        continue
                    did = jrec["drone_id"]
                    if not aircraft_map[did].get("link_available"):
                        self.guard_stats["dropped_retired_or_offline"] += 1
                        continue
                    if args.get("expected_version") != sim_versions[did]:
                        self.guard_stats["version_synced"] += 1
                        args["expected_version"] = sim_versions[did]

            # ---- G2: Latency-Aware Horizon & Deadline Clamping at arrival time t1 ----
            if self.guard_g2 and name in ("assign_survey", "observe_track", "handoff_observation"):
                dur, _ = _coerce_float(args.get("duration"))
                rem = max(0.0, 600.0 - t1 - _GUARD_DURATION_MARGIN_S)
                max_allowed = min(rem, _MAX_OBSERVE_DURATION_S) if name in ("observe_track", "handoff_observation") else rem
                if max_allowed < _MIN_VIABLE_DURATION_S:
                    self.guard_stats["duration_blocked_insufficient"] += 1
                    interventions.append({"module": "G2", "action": "duration_blocked_insufficient", "tool": name, "t1": round(t1, 2), "max_allowed": round(max_allowed, 2)})
                    self._record_local_block(name, args, f"remaining mission time ({rem:.1f}s) insufficient; enter_safe_exit instead")
                    continue
                if dur is None or dur <= 0 or dur > max_allowed:
                    clamped = round(max_allowed, 2)
                    self.guard_stats["duration_clamped"] += 1
                    interventions.append({"module": "G2", "action": "duration_clamped", "tool": name, "t1": round(t1, 2), "from": args.get("duration"), "to": clamped})
                    args["duration"] = clamped

            # ---- G3: Progressive Multi-View Evidence Gate & Anti-Hijack Slot Protector ----
            if self.guard_g3 and name == "submit_or_revise_report":
                cid = args.get("candidate_id")
                if args.get("claimed_class") == "normal":
                    self.guard_stats["report_blocked_normal_class"] += 1
                    interventions.append({"module": "G3", "action": "report_blocked_normal_class", "candidate_id": cid})
                    self._record_local_block(name, args, "normal-class distractors must not be reported; slot preserved")
                    continue

                all_obs = obs_for(cid) if isinstance(cid, str) else []
                conf = _evaluate_progressive_confirmation(all_obs)
                if not conf["confirmed"]:
                    if conf["is_normal"]:
                        self.guard_stats["report_blocked_normal_class"] += 1
                        interventions.append({"module": "G3", "action": "report_blocked_confirmed_normal", "candidate_id": cid})
                        self._record_local_block(name, args, f"blocked report for {cid}: two-view inspect majority is 'normal'; do not report")
                    else:
                        self.guard_stats["report_blocked_unconfirmed"] += 1
                        interventions.append({
                            "module": "G3",
                            "action": "report_blocked_unconfirmed",
                            "candidate_id": cid,
                            "reason": conf["reason"],
                            "inspect_qual_count": conf["inspect_qual_count"],
                        })
                        self._record_local_block(
                            name, args,
                            f"blocked unconfirmed report for {cid} ({conf['reason']}, inspect_qual={conf['inspect_qual_count']}); call inspect_candidate first to confirm and preserve report slot",
                        )
                    continue

                best_obs = conf["best_obs"]
                obj_type = best_obs["object_type"]
                est_xy = list(best_obs["estimate_xy"])
                meas_t = best_obs["measured_at"]
                final_cls = conf["consensus_class"]
                req_eids = [best_obs["evidence_id"]]

                aligned = (
                    args.get("object_type") != obj_type
                    or args.get("measured_at") != meas_t
                    or list(args.get("estimate_xy") or ()) != est_xy
                    or args.get("claimed_class") != final_cls
                    or args.get("evidence_ids") != req_eids
                )
                if aligned:
                    self.guard_stats["report_evidence_aligned"] += 1
                    interventions.append({"module": "G3", "action": "report_evidence_aligned", "candidate_id": cid, "evidence_id": best_obs["evidence_id"], "class": final_cls})
                    args["object_type"] = obj_type
                    args["measured_at"] = meas_t
                    args["estimate_xy"] = est_xy
                    args["claimed_class"] = final_cls
                    args["evidence_ids"] = req_eids

                rid = args.get("report_id")
                existing_for_target = find_existing_report(cid, obj_type, est_xy)
                if existing_for_target is not None:
                    if rid != existing_for_target:
                        self.guard_stats["report_slot_reused"] += 1
                        interventions.append({"module": "G3", "action": "report_slot_reused", "from": rid, "to": existing_for_target, "candidate_id": cid})
                        args["report_id"] = existing_for_target
                        rid = existing_for_target
                else:
                    # Target has NO existing report yet; prevent hijacking another target's report_id!
                    if not isinstance(rid, str) or not 1 <= len(rid) <= 64 or is_hijacking_other_target(rid, cid, obj_type, est_xy):
                        if len(sim_reports) >= report_budget:
                            self.guard_stats["report_blocked_budget_full"] += 1
                            interventions.append({"module": "G3", "action": "report_blocked_budget_full", "candidate_id": cid})
                            self._record_local_block(name, args, f"report budget ({report_budget}) exhausted")
                            continue
                        new_rid = self._mint_unique_report_id(cid, sim_reports)
                        self.guard_stats["report_hijack_prevented"] += 1
                        interventions.append({"module": "G3", "action": "report_hijack_prevented", "from": rid, "to": new_rid, "candidate_id": cid})
                        args["report_id"] = new_rid
                        rid = new_rid
                    elif len(sim_reports) >= report_budget:
                        self.guard_stats["report_blocked_budget_full"] += 1
                        interventions.append({"module": "G3", "action": "report_blocked_budget_full", "report_id": rid})
                        self._record_local_block(name, args, f"report budget ({report_budget}) exhausted")
                        continue

                prev = sim_reports.get(rid)
                cids = set(prev["candidate_ids"]) if prev else set()
                cids.add(cid)
                sim_reports[rid] = {
                    "report_id": rid,
                    "candidate_id": prev["candidate_id"] if prev else cid,
                    "candidate_ids": sorted(cids),
                    "object_type": obj_type,
                    "anchor_xy": prev["anchor_xy"] if prev else est_xy,
                    "estimate_xy": est_xy,
                    "claimed_class": final_cls,
                    "measured_at": meas_t,
                }

            elif self.guard_g3 and name in ("observe_track", "handoff_observation"):
                cid = args.get("candidate_id")
                rid = args.get("report_id")
                existing_dyn = find_existing_report(cid, "dynamic", None) if isinstance(cid, str) else None
                if existing_dyn is not None:
                    if rid != existing_dyn:
                        self.guard_stats["observe_report_bound"] += 1
                        interventions.append({"module": "G3", "action": "observe_report_bound", "tool": name, "from": rid, "to": existing_dyn})
                        args["report_id"] = existing_dyn
                elif rid not in sim_reports or is_hijacking_other_target(rid, cid, "dynamic", None):
                    all_obs = obs_for(cid) if isinstance(cid, str) else []
                    conf = _evaluate_progressive_confirmation(all_obs)
                    if conf["confirmed"] and len(sim_reports) < report_budget:
                        best_obs = conf["best_obs"]
                        new_rid = self._mint_unique_report_id(cid, sim_reports)
                        rep_args = {
                            "report_id": new_rid,
                            "object_type": best_obs["object_type"],
                            "candidate_id": cid,
                            "measured_at": best_obs["measured_at"],
                            "estimate_xy": list(best_obs["estimate_xy"]),
                            "claimed_class": conf["consensus_class"],
                            "evidence_ids": [best_obs["evidence_id"]],
                        }
                        out.append(("submit_or_revise_report", rep_args))
                        sim_reports[new_rid] = {
                            "report_id": new_rid,
                            "candidate_id": cid,
                            "candidate_ids": [cid],
                            "object_type": best_obs["object_type"],
                            "anchor_xy": list(best_obs["estimate_xy"]),
                            "estimate_xy": list(best_obs["estimate_xy"]),
                            "claimed_class": conf["consensus_class"],
                            "measured_at": best_obs["measured_at"],
                        }
                        args["report_id"] = new_rid
                        self.guard_stats["observe_report_prepended"] += 1
                        interventions.append({"module": "G3", "action": "observe_report_prepended", "tool": name, "report_id": new_rid, "candidate_id": cid})
                    else:
                        self.guard_stats["observe_blocked_unconfirmed"] += 1
                        interventions.append({"module": "G3", "action": "observe_blocked_unconfirmed", "tool": name, "candidate_id": cid})
                        self._record_local_block(
                            name, args,
                            f"{name} requires a confirmed dynamic target with accepted report_id; call inspect_candidate on {cid} first",
                        )
                        continue

            # Update simulated batch state after admitting command
            if name in ("assign_survey", "inspect_candidate", "observe_track", "enter_safe_exit"):
                did = args.get("drone_id")
                if isinstance(did, int) and 0 <= did < 4:
                    sim_versions[did] += 1
                    kind_map = {
                        "assign_survey": "survey",
                        "inspect_candidate": "inspect",
                        "observe_track": "observe",
                        "enter_safe_exit": "exit",
                    }
                    sim_active[did] = {"job_id": f"pending-{len(out)}", "drone_id": did, "kind": kind_map[name], "status": "queued", "params": args}
            elif name == "handoff_observation":
                t_did = args.get("to_drone")
                if isinstance(t_did, int) and 0 <= t_did < 4:
                    sim_versions[t_did] += 1
                    sim_active[t_did] = {"job_id": f"pending-{len(out)}", "drone_id": t_did, "kind": "observe", "status": "queued", "params": args}
            elif name == "cancel_job":
                jrec = jobs_by_id.get(args.get("job_id"))
                if jrec is not None:
                    did = jrec["drone_id"]
                    sim_versions[did] += 1
                    sim_active[did] = None

            out.append((name, args))

        return out

    def finish_request(self, response):
        if not (self.guard_g1 or self.guard_g2 or self.guard_g3):
            return super().finish_request(response)

        if self.inflight is None:
            raise ValueError("no request is in flight")
        request, self.inflight = self.inflight, None
        if self.state["sim_time"] >= 600:
            return [], {"status": "ignored_after_episode_deadline", "request": request, "guard_interventions": []}

        wall = response.get("wall_seconds")
        if (
            response.get("status") != "completed"
            or type(wall) not in (int, float)
            or not math.isfinite(wall)
            or wall < 0
            or wall > self.max_request_seconds
            or response.get("deadline_exceeded") is not False
        ):
            return [], {"status": "ignored_noncompleted_or_late", "request": request, "guard_interventions": []}

        if self.ewma_latency_s is None:
            self.ewma_latency_s = float(wall)
        else:
            self.ewma_latency_s = 0.4 * float(wall) + 0.6 * self.ewma_latency_s

        interventions: list[dict] = []
        framing = {"json_fence_removed": unwrap_json_fence(response.get("text"))[1]}
        try:
            reply, commands = self._parse_with_g1(response.get("text"), interventions)
            json.dumps(reply, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ModelReplyError, UnicodeError) as error:
            return [], {
                "status": "policy_format_failure",
                "reason": str(error),
                "request": request,
                "wire_framing": framing,
                "guard_interventions": interventions,
            }

        guarded_commands = self._apply_guardrails(commands, interventions)
        self.plan, self.note = reply.get("plan", []), reply.get("note", "")
        self.history.append({"source_sim_time": request["source_sim_time"], "reply": reply})
        self.history = self.history[-2:]
        return guarded_commands, {
            "status": "decoded_not_tool_acceptance",
            "request": request,
            "reply": reply,
            "wire_framing": framing,
            "raw_command_count": len(commands),
            "guarded_command_count": len(guarded_commands),
            "guard_interventions": interventions,
            "guard_stats": dict(self.guard_stats),
        }


class ActionableEdgeActor(GuardedLLMActor):
    """Strictly public-boundary dual-tier event-gated scheduler for low-latency edge LLMs.

    Uses ONLY public state (aircraft status, active jobs, public_candidate_summary).
    Fires quickly (urgent_cooldown_s, default 2.5 s) for dynamic-target lifecycle events,
    confirmed reports, or safe-exit transitions, and batches routine static/survey actions
    at routine_cooldown_s (default 6.0 s), reserving the final calls for t >= 475 s exit.
    """

    def __init__(
        self,
        condition: str = "B5",
        *,
        max_calls: int = 64,
        urgent_cooldown_s: float = 2.5,
        routine_cooldown_s: float = 6.0,
        heartbeat_s: float = 45.0,
        reserve_exit_calls: int = 2,
        **kwargs,
    ):
        super().__init__(condition, max_calls=32, **kwargs)
        self.max_calls = int(max_calls)
        self.urgent_cooldown_s = float(urgent_cooldown_s)
        self.routine_cooldown_s = float(routine_cooldown_s)
        self.heartbeat_s = float(heartbeat_s)
        self.reserve_exit_calls = int(reserve_exit_calls)

    def _public_urgency(self) -> tuple[str, bool]:
        """Classify current public state urgency: ('urgent'|'routine'|'idle', exit_needed)."""
        t = float(self.state["sim_time"])
        jobs = self.state.get("jobs", [])
        active_by_drone = {}
        exit_done = set()
        for j in jobs:
            did = j["drone_id"]
            if j["status"] in ("queued", "running"):
                active_by_drone[did] = j
            elif j["status"] == "succeeded" and j["kind"] == "exit":
                exit_done.add(did)

        if t >= 475.0:
            for ac in self.state["aircraft"]:
                did = ac["drone_id"]
                if not ac.get("link_available") or did in exit_done:
                    continue
                cur = active_by_drone.get(did)
                if cur is None or cur["kind"] != "exit":
                    return "urgent", True
            return "idle", False

        summary = self._public_candidate_summary()
        has_free_healthy = any(
            not ac.get("retired")
            and ac.get("link_available")
            and ac.get("camera_quality", 1.0) >= 0.8
            and (ac["drone_id"] not in active_by_drone or active_by_drone[ac["drone_id"]]["kind"] == "survey")
            for ac in self.state["aircraft"]
        )
        has_routine = False
        for row in summary:
            st = row["stage"]
            is_dyn = row["type"] == "dynamic"
            age_s = t - float(row.get("t", 0.0))
            if st == "ready_to_report":
                if is_dyn:
                    return "urgent", False
                has_routine = True
            elif st == "ready_to_observe":
                # Only trigger if target sighting is fresh (<= 35s) and a healthy drone can actually observe it
                if age_s <= 35.0 and has_free_healthy:
                    return "urgent", False
            elif st == "needs_inspect":
                if age_s > 35.0:
                    continue
                did = row["drone"]
                ac = next((a for a in self.state["aircraft"] if a["drone_id"] == did), None)
                cur = active_by_drone.get(did)
                if ac and not ac.get("retired") and ac.get("link_available") and ac.get("camera_quality", 1.0) >= 0.8:
                    if cur is None or cur["kind"] == "survey":
                        if is_dyn:
                            return "urgent", False
                        has_routine = True

        for ac in self.state["aircraft"]:
            did = ac["drone_id"]
            if not ac.get("retired") and ac.get("link_available") and did not in active_by_drone:
                has_routine = True
                break

        return ("routine" if has_routine else "idle"), False

    def due(self):
        if self.state is None or self.inflight is not None or self.attempts >= self.max_calls:
            return False
        t = float(self.state["sim_time"])
        if t >= 590.0:
            return False
        if self.attempts == 0:
            return True
        elapsed = t - self.last_started
        urgency, exit_needed = self._public_urgency()
        remaining_calls = self.max_calls - self.attempts
        if exit_needed:
            return elapsed >= self.urgent_cooldown_s
        if remaining_calls <= self.reserve_exit_calls and t < 475.0:
            return False
        if urgency == "urgent":
            return elapsed >= self.urgent_cooldown_s
        if urgency == "routine":
            return elapsed >= self.routine_cooldown_s
        if remaining_calls > self.reserve_exit_calls + 4 and elapsed >= self.heartbeat_s:
            return True
        return False
