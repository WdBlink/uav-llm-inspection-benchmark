"""Count the retained LLM decision dispositions and render the new Table V/Fig. 6."""

from collections import Counter
from itertools import groupby

from review_io import key, read_csv, read_json, write_csv

LLM = ("B3-M1", "B3-M2", "B3-M3", "B4-M1", "B4-M2")
STOP = ("soft_deadline", "flight_closed", "service_budget_or_context", "closed_before_enqueue")
OUTCOMES = (*STOP, "format_failure", "empty", "commands")


def compute_funnel(data, episodes):
    requests = read_csv(data / "diagnostics/requests.csv")
    calls = read_csv(data / "diagnostics/worker-calls.csv")
    figures = read_csv(data / "f5-service-responses.csv")
    physical = {key(row): row for row in read_csv(data / "diagnostics/llm-episodes.csv")}
    grades = {key(row): row["score"] for row in episodes if row["condition"] in LLM}
    assert physical.keys() == grades.keys() and len(physical) == 1080
    rk = lambda r: (*key(r), int(r["decision"]))
    request_keys = {rk(r): r for r in requests}
    assert len(request_keys) == len(requests) == 22507
    assert request_keys.keys() == {(*key(r), int(r["decision_attempt"])) for r in figures}
    for row in figures:
        request = request_keys[(*key(row), int(row["decision_attempt"]))]
        assert ("response" if request["input_tokens"] else "not_started") == row["kind"]
    numbered = {(*rk(w), int(w["command"])) for w in calls}
    assert len(numbered) == len(calls)
    assert numbered == {(*k, n) for k, r in request_keys.items() for n in range(1, int(r["command_count"]) + 1)}
    assert all(r["outcome"] in OUTCOMES for r in requests)
    summary, reasons = [], []
    for condition in LLM:
        rr = [r for r in requests if r["condition"] == condition]
        ww = [r for r in calls if r["condition"] == condition]
        ee = [k for k in physical if k[1] == condition]
        outcomes = Counter(r["outcome"] for r in rr)
        dispositions = Counter(w["worker_status"] for w in ww)
        handled = dispositions["accepted"] + dispositions["rejected"]
        report = [w for w in ww if w["tool"] == "submit_or_revise_report" and w["worker_status"] != "unconsumed"]
        report_ack = sum(w["worker_status"] == "accepted" for w in report)
        grades_positive = {k for k in ee if grades[k]["S"] > 0 or (grades[k]["D"] or 0) > 0}
        ack_episodes = {k for k in ee if int(physical[k]["ledger_acks"]) > 0}
        assert len(ee) == 216 and grades_positive <= ack_episodes
        assert grades_positive == {k for k in ee if int(physical[k]["positive_delivery"])}
        assert report_ack == sum(int(physical[k]["ledger_acks"]) - int(physical[k]["automatic_upload_acks"]) for k in ee)
        assert len(report) == sum(int(physical[k]["ledger_entries"]) - int(physical[k]["automatic_upload_entries"]) for k in ee)
        summary.append({
            "condition": condition, "episodes": len(ee), "requests": len(rr), **{s: outcomes[s] for s in OUTCOMES},
            "backend_over_60s": sum(r["backend_over_60s"] == "True" for r in rr),
            "input_tokens": sum(int(r["input_tokens"] or 0) for r in rr),
            "output_tokens": sum(int(r["output_tokens"] or 0) for r in rr),
            "actor_enqueued": len(ww), "worker_handled": handled, "worker_accepted": dispositions["accepted"],
            "worker_rejected": dispositions["rejected"], "unconsumed": dispositions["unconsumed"],
            "policy_jobs_created": sum(int(physical[k]["policy_jobs_created"]) for k in ee),
            "policy_jobs_started": sum(int(physical[k]["policy_jobs_started"]) for k in ee),
            "policy_jobs_succeeded": sum(int(physical[k]["policy_jobs_succeeded"]) for k in ee),
            "direct_report_calls": len(report), "direct_report_acks": report_ack,
            "episodes_with_ledger_ack": len(ack_episodes), "episodes_with_positive_delivery": len(grades_positive),
        })
        rejects = Counter((w["tool"], w["rejection_reason"]) for w in ww if w["worker_status"] == "rejected")
        reasons.extend({"condition": condition, "tool": t, "reason": reason, "rejected": n}
                       for (t, reason), n in sorted(rejects.items()))
    return summary, reasons


def table5(out, summary):
    counts = []
    for r in summary:
        pct = lambda n: f"{100 * n / r['requests']:.1f}"
        counts.append(" & ".join([
            r["condition"], str(r["requests"]), pct(sum(r[s] for s in STOP)),
            pct(r["format_failure"]), pct(r["commands"]), f"{r['worker_accepted']}/{r['worker_handled']}",
            f"{r['direct_report_acks']}/{r['direct_report_calls']}",
            f"{r['episodes_with_positive_delivery']}/{r['episodes_with_ledger_ack']}",
        ]) + r" \\")
    text = r"""\begin{table}[t]
\caption{Post hoc call audit of retained LLM flights (216 per policy). Stop includes deadline discards and service refusals. Fmt and Cmd are format failures and replies queuing commands. All three percentages use Req. as denominator. Tool and File give ACKs per handled call and direct filing. Credit gives episodes with $S>0$ or $D>0$ per episode with a stored report.}
\label{tab:funnel}\centering\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lrrrrrrr}\toprule
Policy & Req. & Stop\% & Fmt\% & Cmd\% & Tool & File & Credit\\\midrule
"""
    (out / "tab/tab5_call_audit.tex").write_text(text + "\n".join(counts) + "\n" + r"\bottomrule\end{tabular}\end{table}" + "\n")


def panel_notes(data):
    notes = {}
    for d in read_json(data / "diagnostics/fig6-llm-excerpts.json"):
        c = d["condition"]
        calls = d["worker_calls"]
        accepted = [w for w in calls if w["worker_status"] == "accepted"]
        if c == "B3-M1":
            n = sum(w["tool"] == "inspect_candidate" and w["job_status"] == "queued" for w in accepted)
            notes[c] = f"{n} inspections stayed queued"
        elif c == "B3-M3":
            n = sum(x["status"] == "accepted" for x in d["report_entries"])
            notes[c] = f"{n} report ACKs, no credit"
        elif c == "B4-M1":
            n = sum(w["rejection_reason"] == "duration exceeds remaining mission deadline" for w in calls)
            notes[c] = f"{n} survey calls over deadline"
        else:
            notes[c] = f"{len(calls)} tool calls, {len(accepted)} ACKs"
    return notes


def figure6(plots, data):
    fig, axes = plots.plt.subplots(2, 4, figsize=(7.16, 2.98), sharex=True, sharey=True)
    trace = {r["condition"]: r for r in read_json(data / "fig6-traces.json")}
    notes = panel_notes(data)
    lanes = {"survey": 1, "inspect": 2, "observe": 2, "exit": 3}
    palette = {"survey": "#0072B2", "inspect": "#009E73", "observe": "#D55E00", "exit": "#555555"}
    for c, pane in zip(plots.COND, axes.flat):
        r = trace[c]
        obs = r["observations"]
        pane.scatter(obs, [0] * len(obs), s=1.1, color="#777777", alpha=.3, linewidths=0)
        for j in r["job_records"]:
            if j["started_at"] is None:
                continue
            finish = j["finished_at"] if j["finished_at"] is not None else 600
            pane.plot([j["started_at"], finish], [lanes[j["kind"]]] * 2, color=palette[j["kind"]],
                      lw=2.4, alpha=.65, ls="--" if j["kind"] == "observe" else "-")
        times = sorted(x["t"] for x in r["reports"] if x["response"]["status"] == "accepted")
        for i, (t, group) in enumerate(groupby(times)):
            n = sum(1 for _ in group)
            pane.plot(t, 4, marker="v", ms=3, color="#9a467e")
            if n > 1 and c == "B3-M3":
                offset, align = (-1, "right") if i == 0 else (1, "left")
                pane.annotate(f"×{n}", (t, 4), xytext=(offset, 4.5), textcoords="offset points",
                              ha=align, fontsize=6.3, color="#603151")
        for event in r["public_events"]:
            pane.axvline(event["t"], ls=":", lw=.6, color=".4")
        title = (f"{c}, $Y$={r['score']['Y']:.3f}\n{r['domain']} L{r['level']}, "
                 f"case {r['case_id'].rsplit('-', 1)[1]}, r{r['repeat_ordinal']}\n{notes.get(c, ' ')}")
        pane.set_title(title, fontsize=6.6, pad=3.5, linespacing=1.2)
        pane.set(xlim=(0, 600), ylim=(-.5, 5), yticks=range(5),
                 yticklabels=("obs.", "survey", "inspect/obs", "exit", "report"), xticks=(0, 300, 600))
        pane.grid(axis="x", alpha=.2)
    for pane in axes[1]:
        pane.set_xlabel("Flight time (s)")
    fig.subplots_adjust(left=.103, right=.97, bottom=.14, top=.831, hspace=.70, wspace=.25)
    plots.save(fig, "f6_failure_traces")


def render(plots, data, out, episodes):
    summary, reasons = compute_funnel(data, episodes)
    write_csv(out / "call-funnel.csv", summary)
    write_csv(out / "worker-rejection-reasons.csv", reasons)
    table5(out, summary)
    figure6(plots, data)
