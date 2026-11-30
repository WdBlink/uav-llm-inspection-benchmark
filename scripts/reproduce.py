"""Recount the locked root statistics and rebuild paper displays from summary records."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import mean, median
import sys

from review_io import key, read_csv, read_json, write_csv, write_json

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
SCORE_FIELDS = ("C", "S", "D", "Q", "H", "E", "Y", "SR")


def verify_inputs():
    for name, sha in read_json(PACKAGE / "manifest.json")["files"].items():
        path = (PACKAGE / name).resolve()
        if not path.is_relative_to(PACKAGE) or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Review input differs: {name}")


def collect_episodes():
    episodes = []
    for r in read_csv(DATA / "episodes.csv"):
        score = {f: (int(r[f]) if f in ("H", "E", "SR") else float(r[f]) if r[f] else None)
                 for f in SCORE_FIELDS}
        assert (score["D"] is None) == (r["level"] == "1")
        episodes.append({
            "case_id": r["case_id"], "condition": r["condition"], "repeat_ordinal": int(r["repeat_ordinal"]),
            "domain": r["domain"], "level": int(r["level"]), "status": r["status"], "SR": score["SR"], "score": score,
        })
    assert len({key(row) for row in episodes}) == len(episodes) == 1296
    return episodes


def recount(episodes):
    sys.path.insert(0, str(PACKAGE / "statistics"))
    from eval.inspection_recording import CONDITION_REPEATS
    from eval.inspection_secondary_statistics import sr_cluster_intervals, sr_root_table
    from eval.inspection_statistics import RootTable, analyze_roots

    metadata, groups = {}, defaultdict(list)
    for r in episodes:
        case, condition, repeat = key(r)
        meta = dict(case_id=case, domain=r["domain"], level=r["level"], lineage_group=case)
        assert metadata.setdefault(case, meta) == meta
        groups[case, condition].append((repeat, r["score"]))
    assert len(metadata) == 72 and len(groups) == 576
    by_root, strata = {}, defaultdict(list)
    for case, meta in metadata.items():
        strata[f"{meta['domain']}.L{meta['level']}"].append(case)
        by_root[case] = {}
        for c, n in CONDITION_REPEATS.items():
            records = sorted(groups[case, c])
            assert [i for i, _ in records] == list(range(n))
            by_root[case][c] = {f: mean(s[f] for _, s in records) for f in SCORE_FIELDS
                               if f != "D" or meta["level"] != 1}
    component = {
        "root_means": by_root,
        "stratum_means": {
            name: {c: {f: mean(by_root[r][c][f] for r in cases) for f in by_root[cases[0]][c]}
                   for c in CONDITION_REPEATS} for name, cases in strata.items()
        },
    }
    expected = read_json(DATA / "component-summary.json")
    assert all(expected[k] == v for k, v in component.items())
    table = RootTable.parse(list(metadata.values()), {r: {c: d["Y"] for c, d in v.items()} for r, v in by_root.items()})
    primary = analyze_roots(table, "B1")
    sr = sr_cluster_intervals(sr_root_table(list(metadata.values()), episodes))
    expected_primary = read_json(DATA / "primary-statistics.json")
    assert {**primary, "spec": {**primary["spec"], "numpy": expected_primary["spec"]["numpy"]}} == expected_primary
    expected_sr = read_json(DATA / "sr-statistics.json")
    if isinstance(sr.get("spec"), dict) and "numpy" in sr["spec"] and isinstance(expected_sr.get("spec"), dict):
        assert {**sr, "spec": {**sr["spec"], "numpy": expected_sr["spec"].get("numpy")}} == expected_sr
    else:
        assert sr == expected_sr
    return component, primary, sr


def response_records(episodes):
    groups = defaultdict(list)
    for r in read_csv(DATA / "f5-service-responses.csv"):
        groups[key(r)].append({
            "decision_attempt": int(r["decision_attempt"]), "kind": r["kind"],
            "service_generation_and_journaling_wall_seconds": float(r["service_seconds"]) if r["service_seconds"] else None,
            "final_after_flight": r["final_after_flight"] == "True",
        })
    resources = {key(r): r for r in read_csv(DATA / "f5-episode-resources.csv")}
    assert resources.keys() == groups.keys() and len(resources) == 1080
    records = []
    for r in episodes:
        case, c, repeat = key(r)
        info = resources.get((case, c, repeat), {})
        records.append({
            "case_id": case, "condition": c, "repeat_ordinal": repeat,
            "valid_flight_responses": groups.get((case, c, repeat), []),
            "valid_flight_usage": {"calls": int(info.get("measured_responses", 0))},
            "context_rejections": int(info.get("context_rejections", 0)),
            "non_generation_responses": int(info.get("non_generation_responses", 0)),
            "all_known_attempt_usage": {k: int(info.get("all_attempt_" + k, 0)) for k in ("calls", "tokens")},
        })
    return records


def verify_trace_selection(episodes):
    rows = read_json(DATA / "fig6-traces.json")
    assert len(rows) == 8
    for row in rows:
        failures = [r for r in episodes if r["condition"] == row["condition"] and r["SR"] == 0]
        mid = median(r["score"]["Y"] for r in failures)
        selected = min(failures, key=lambda r: (abs(r["score"]["Y"] - mid), r["case_id"], r["repeat_ordinal"]))
        assert key(selected) == key(row) and selected["score"] == row["score"]


def main(out):
    verify_inputs()
    import plots
    from diagnostic_assets import render

    episodes = collect_episodes()
    comp, primary, sr = recount(episodes)
    verify_trace_selection(episodes)
    traces = read_json(DATA / "fig4-plot-records.json")
    assert len(traces["event_episodes"]) == 216
    assert sum(len(e["events"]["rows"]) for e in traces["event_episodes"]) == 864
    out.mkdir(parents=True, exist_ok=False)
    (out / "tab").mkdir()
    (out / "fig").mkdir()
    plots.OUT, plots.episodes, plots.comp, plots.primary, plots.traces = out, episodes, comp, primary, traces
    plots.figure3()
    plots.figure4()
    plots.figure5(response_records(episodes))
    plots.tables()
    render(plots, DATA, out, episodes)
    write_csv(out / "six-primary-contrasts.csv", [
        {"domain": d, "contrast": name, **{f: row[f] for f in ("effect", "p_raw", "p_holm_global6", "reject_primary_alpha05")},
         "simultaneous_lo": row["ci95_bounded_simultaneous_global6_bonferroni"][0],
         "simultaneous_hi": row["ci95_bounded_simultaneous_global6_bonferroni"][1]}
        for d, v in primary["domains"].items() for name, row in v["contrasts"].items()
    ])
    write_json(out / "primary-statistics.json", primary)
    write_json(out / "sr-statistics.json", sr)
    print("Verified 1,296 episodes, 576 root means, six locked contrasts and 22,507 requests.")
    print(f"Generated Figures 3–6, Tables III–V and CSVs in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    main(args.out)
