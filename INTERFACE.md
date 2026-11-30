# Public inspection interface

The worker publishes a frame with eight keys. Each model receives one system message and one user message. The user message is a compact UTF-8 JSON object with `public_state`, `recent_tool_results` and `memory`. The complete system contents are in [B3.system.txt](config/B3.system.txt) and [B4.system.txt](config/B4.system.txt). `benchmark/eval/inspection_llm_actor.py` constructs the user message from the current public state.

| Public field | Meaning and projection |
| --- | --- |
| `sim_time` | Snapshot time on the physical clock, in seconds. |
| `task_card` | Current task-card version, rules, classes, priorities and budgets. |
| `aircraft` | Public aircraft status, including telemetry, versions, retired state, link and camera quality. |
| `jobs` | All active jobs plus the latest eight terminal jobs before byte trimming, with job IDs, state and public parameters. |
| `events` | Public event history. |
| `coverage` | Qualified and required cell counts. |
| `observations` | Delivered evidence with candidate ID, measurement and arrival time, class estimate and quality. The actor keeps 256 by insertion order and projects the most recent 32 by measurement time and evidence ID before byte trimming. |
| `report_slots_used` | Number of distinct allocated report IDs. |

The public frame has a 10000 UTF-8 byte cap. When it is oversized, first drop oldest terminal jobs beyond four. Then drop oldest projected observations, followed by the remaining terminal jobs as needed. The actor refuses to dispatch if the essential frame exceeds budget. The recent-tool-results list keeps up to eight entries from a buffer of 12 and drops oldest entries to fit 1500 bytes. Memory has a 2000-byte cap. The actor prunes the oldest exchange or alias group, then the note and then trailing plan items as applicable. The full user payload has a 14000-byte cap, excluding the system message. The service separately checks the 8192-token input cap and available generation budget after chat templating.

| Actor | Instruction and memory |
| --- | --- |
| B3 | Make one ReAct-style decision from the frame. `memory` holds `recent_exchanges` (up to two previous parsed replies and their snapshot times). |
| B4 | Update the plan against job/report outcomes and return immediate actions. `memory` holds `plan`, `note`, `monitor_triggers` and `public_static_alias_groups`. Static aliases group public estimates within 15 m, with up to 16 groups and up to four evidence IDs per group before byte trimming. |

There is one outstanding request. The periodic cadence is 20 s. B4 can also trigger on a new candidate, a public event/job change, a tool rejection or a report ACK after a 10 s minimum interval. Both stop launching requests at 590 s. The actor discards late responses under the soft 60 s service/client limit or if flight has closed.

## Seven tools

The decoder permits a strict JSON reply with a required `commands` list (up to eight entries) and optional `note` (at most 512 characters) and `plan` (up to eight strings of at most 256 characters each). It accepts one whole-output JSON fence, rejects duplicate keys and non-finite values, and requires exact tool and field names. Each command has `name` and `args`. The [wire schema](config/reply-wire-schema.json) describes the structural checks. The worker applies argument semantics at its own clock.

| Tool | Exact required keys in `args` | Worker checks and result |
| --- | --- | --- |
| `assign_survey` | `drone_id`, `region_id`, `duration`, `expected_version`, `rule_id`, `task_card_version` | Public region `stripe-0`–`stripe-3`. A positive finite duration must fit the remaining flight time when handled. |
| `inspect_candidate` | `drone_id`, `candidate_id`, `expected_version`, `rule_id`, `task_card_version` | Candidate must be visible in delivered observations. Physical success requires qualified measurements from two views separated by at least 20 m. |
| `observe_track` | `drone_id`, `candidate_id`, `duration`, `report_id`, `expected_version`, `rule_id`, `task_card_version` | Positive remaining-time-bounded duration, a known candidate, and an existing report ID. Qualified observations reaching ground can append automatically to that report. |
| `handoff_observation` | `from_drone`, `to_drone`, `candidate_id`, `duration`, `report_id`, `expected_from_version`, `expected_to_version`, `rule_id`, `task_card_version` | Distinct valid IDs, connected source, matching active source observation and source version. The destination also has to pass the observer checks. |
| `cancel_job` | `job_id`, `expected_version` | Known active job, connected aircraft and current aircraft version. An ACK returns the updated `version`. |
| `submit_or_revise_report` | `report_id`, `object_type`, `candidate_id`, `measured_at`, `estimate_xy`, `claimed_class`, `evidence_ids` | Report ID is a 1–64 character string. Type is `static` or `dynamic`. Candidate handle and evidence IDs are strings. Estimate contains two finite coordinates in meters and a finite measurement time in seconds. Claims use task-card classes. |
| `enter_safe_exit` | `drone_id`, `expected_version` | Connected aircraft and current version. An accepted exit job can pre-empt its active job. |

Drone IDs are integers 0–3. Job creation uses current integer versions and, where applicable, an active rule and current integer task-card version. Accepted job creation returns `{"status":"accepted","job_id":"job-0001","version":1}` in the illustrated shape. Rejections have `status:"rejected"` and `reason`, with a current version in some cases. Physical job status appears separately in a later public frame.

Report storage returns accepted status, report ID and slot counts, with a separate idempotent response for a repeated sealed dynamic measurement. Each new ID consumes a slot. Revision retains the original object type and association. Crediting measurements requires nonempty, already-arrived evidence for the same candidate, a cited measurement at the stated timestamp, evidence quality of at least 0.8, a matching class and sufficient localization accuracy. Dynamic delivery additionally requires timely arrival in the original target's time bins. An ACK reports storage. The hidden grader assigns credit offline.
