# Evaluating LLM Mission Agents for Multi-UAV Inspection under Continuous Flight and Delayed Feedback

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB.svg)](requirements-reproduce.txt)
[![Physics: PyFlyt 240 Hz](https://img.shields.io/badge/Physics-PyFlyt%20240%20Hz%206--DoF-0F4C81.svg)](requirements-smoke.txt)
[![Episodes: 1,296](https://img.shields.io/badge/Evaluation-72%20Scenarios%20%7C%201%2C296%20Episodes-15803D.svg)](#main-results-summary)

Official benchmark code, locked evaluation records, and one-command reproduction package for **"Evaluating LLM Mission Agents for Multi-UAV Inspection under Continuous Flight and Delayed Feedback."**

> **Double-Anonymous Review Note:** This repository is maintained in anonymous form (no author identities, institutional metadata, or unopened holdout data) to support double-anonymous peer review and anonymous mirroring.

---

## 60-Second Supplementary Demo Video

[![60-Second Supplementary Demo Video Preview](assets/demo_preview.gif)](assets/demo_60s.mp4)

**▶ [Watch / Download Full 60-Second 720p HD Video (`assets/demo_60s.mp4`, 2.2 MB)](assets/demo_60s.mp4)**

| Segment | Content |
| :--- | :--- |
| `0:00 – 0:06` | **Core Paradox:** 100% safety & exit ($H{=}E{=}1$) and leading LLM coverage ($C{=}0.993$–$0.994$) coexist with $0/1{,}080$ full mission successes. |
| `0:06 – 0:28` | **Real 240 Hz PyFlyt 6-DoF Rollout (`main-OOD-L3-08`):** Live 4-UAV trajectories, `survey`/`inspect`/`observe`/`exit` telemetry, 3D PyBullet obstacles, curved moving targets, L3 disruptions, and the $60{\times}3\,$s bin scale showing one $25$–$31\,$s local LLM call spans $8$–$10$ dynamic bins. |
| `0:28 – 0:46` | **Real-Time 600 s Audit Sweep:** Synchronized playback of four median unsuccessful ($\text{SR}{=}0$) episodes (`B0`, `B3-M2` grounding collapse, `B4-M1` wall-clock horizon drift, `B3-M3` uncredited reports). |
| `0:46 – 0:56` | **Main Empirical Findings:** Coverage-to-delivery ranking inversion and three model-family failure profiles across 22,507 LLM requests and 32,346 executor-handled commands. |
| `0:56 – 1:00` | **One-Command Reproduction:** 12-second non-LLM smoke flight and full statistical/figure verification commands. |

---

## Benchmark Overview

When large language model (LLM) agents direct fixed-wing UAVs, the aircraft cannot hover while the model thinks. This benchmark enforces **$1\times$ wall-clock continuous flight (240 Hz PyFlyt physics)** with **2 Hz structured synthetic sensing**, **seven asynchronous tools with immediate precondition validation**, and **offline deadline-graded evidence scoring** across five components: area coverage ($C$), static-target report delivery ($S$), moving-target timely delivery ($D$, averaged as $D^*$ over the 56 L2/L3 scenarios), safety ($H$), and safe exit ($E$).

<p align="center">
  <img src="assets/fig1_architecture.png" alt="Benchmark architecture and four-stage audit chain" width="90%">
</p>

<p align="center">
  <img src="assets/fig2_benchmark_task.png" alt="Real PyFlyt 6-DoF rollouts, 600 s difficulty ladder, and G3 validation reference episode" width="96%">
</p>

---

## Main Results Summary

Across **72 independent scenarios** (48 ID + 24 OOD), **8 policies**, and **1,296 evaluation episodes**, every flight satisfied $H{=}E{=}1$, yet grading verified evidence completely reversed policy rankings relative to coverage alone:

<p align="center">
  <img src="assets/fig3_main_results.png" alt="Main results: coverage-to-delivery ranking reversal, L1-L3 degradation, and paired scenario differences" width="96%">
</p>

| Policy | Family | $Y_{\rm ID}$ | $Y_{\rm OOD}$ | Coverage $C$ | Static $S$ | Dynamic $D^*$ | Full Success (SR) | Primary Unmet Criterion |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** (Reference) | Non-LLM | **0.866** | **0.784** | 0.985 | **0.976** | **0.430** | **35 / 72** | 1 $S$, 36 $D$ |
| **B1** (Auction) | Non-LLM (comparator) | 0.743 | 0.707 | 0.956 | 0.889 | 0.185 | 16 / 72 | 6 $S$, 50 $D$ |
| **B2** (Priority) | Non-LLM | 0.734 | 0.648 | 0.957 | 0.859 | 0.124 | 14 / 72 | 5 $S$, 53 $D$ |
| **B3-M1** (Qwen3.8-27B) | ReAct-style LLM | 0.395 | 0.345 | **0.994** | 0.027 | 0.000 | 0 / 216 | 216 $S$, 0 $D$ |
| **B3-M2** (GLM-4.7-Flash) | ReAct-style LLM | 0.387 | 0.331 | **0.994** | 0.000 | 0.000 | 0 / 216 | 216 $S$, 0 $D$ |
| **B3-M3** (Mistral-24B) | ReAct-style LLM | 0.397 | 0.346 | 0.993 | 0.033 | 0.001 | 0 / 216 | 214 $S$, 2 $D$ |
| **B4-M1** (Qwen3.8-27B) | Plan–Exec–Mon LLM | 0.400 | 0.353 | **0.994** | 0.044 | 0.000 | 0 / 216 | 216 $S$, 0 $D$ |
| **B4-M2** (GLM-4.7-Flash) | Plan–Exec–Mon LLM | 0.387 | 0.331 | **0.994** | 0.000 | 0.000 | 0 / 216 | 216 $S$, 0 $D$ |

**Key Diagnostic Findings (22,507 LLM Requests & 32,346 Executor-Handled Commands):**
- **M2 (GLM-4.7-Flash) — Schema & grounding collapse:** 0 flight jobs started across 432 episodes (`<1%` executor ACK), burning 170–175k tokens/episode.
- **M1 (Qwen3.8-27B) — Conservatism & wall-clock horizon drift:** 33–39% valid empty replies; across all policies, **4,492 / 5,065 (88.7%)** duration rejections fit the remaining time at query time but expired during wall-clock inference (median 24.5–28.6 s).
- **M3 (Mistral-Small-24B) — Active execution without credited evidence:** 52.8% ACK, 2,715 flight jobs, and 2,000 accepted reports across 194/216 episodes, yet only 42/194 episodes earned delivery credit ($S{=}0.033, D^*{=}0.001$).
- **Paired contrasts:** `B4-M1` trailed `B1` on **72 / 72 paired scenarios** ($\Delta Y = -0.343$ ID, $-0.354$ OOD), while conservative Hoeffding–Holm tests at $\alpha{=}0.05$ did not reject due to finite-sample width ($|\delta| \ge 0.478$ ID, $0.676$ OOD).

---

## Quickstart

### 1. Verify Statistics & Reproduce All Paper Figures (No GPU / No Simulator Required)

Use Python 3.10–3.12 in a clean virtual environment:

```bash
python -m pip install -r requirements-reproduce.txt

# Verify SHA-256 input manifest, recompute all 6 paired Hoeffding-Holm contrasts,
# scenario means, failure counts, call-funnel CSVs, and base LaTeX tables:
python scripts/reproduce.py --out rebuilt

# Regenerate publication-grade vector PDFs & PNGs for Figs. 2-6:
python scripts/make_figures.py --out-dir rebuilt_figures
```

To regenerate the 60-second supplementary demo video and preview GIF (requires `ffmpeg` on `PATH`):

```bash
python scripts/render_demo_video.py
```

### 2. Run a 12-Second Non-LLM Reference Flight Smoke Test (PyFlyt + PyBullet)

Use Python 3.11 and install the simulation dependencies:

```bash
python -m pip install -r requirements-smoke.txt

# Run a 12-second B0 flight exercising PyFlyt 240 Hz physics, the flight executor,
# the public-state interface, and offline scoring (no LLM required):
python benchmark/eval/run_inspection_reference.py \
  --policy B0 --seed 0 --no-events --duration 12 --out smoke-flight
```

Outputs `world.json`, `progress.jsonl`, and `run.json` in `smoke-flight/`.

---

## Interface, Prompts & Protocol Provenance

| Artifact | Description |
| :--- | :--- |
| [`INTERFACE.md`](INTERFACE.md) | Complete public-state schema, seven asynchronous tools, argument types, response codes, and UTF-8 byte-trimming order. |
| [`config/B3.system.txt`](config/B3.system.txt), [`config/B4.system.txt`](config/B4.system.txt) | Exact system prompts used for B3 (ReAct-style) and B4 (Plan–Execute–Monitor) LLM agents. |
| [`config/reply-wire-schema.json`](config/reply-wire-schema.json) | Machine-readable JSON reply schema for LLM tool calls. |
| [`config/main-design.json`](config/main-design.json), [`config/models.json`](config/models.json), [`config/public-state.json`](config/public-state.json) | Frozen evaluation matrix, exact 4-bit model revisions/decoding caps, and payload limits. |
| [`config/root-seeds.csv`](config/root-seeds.csv), [`config/episode-order.json`](config/episode-order.json), [`config/sampler-seeds.json`](config/sampler-seeds.json) | All 72 scenario/sensor 128-bit seeds (import as strings), dispatch order, and per-episode sampler seeds. |
| [`config/protocol-deviations.json`](config/protocol-deviations.json) | Full episode-level provenance for all nine documented protocol exceptions (two 100 ms lag waivers, six retry-cap extensions, one retry-eligibility exception). |
| [`data/episodes.csv`](data/episodes.csv), [`data/root-means.csv`](data/root-means.csv), [`data/diagnostics/`](data/diagnostics/) | Locked episode scores (1,296 rows), scenario–policy means (576 rows), request/command audit logs, L3 event recovery records, and median-failure traces. |
| [`data/fig2_rollouts_b0.json`](data/fig2_rollouts_b0.json) | Unpaced 240 Hz PyFlyt 6-DoF visualization rollouts (`main-ID-L2-01` and `main-OOD-L3-08`, regenerated via `scripts/capture_fig2_rollouts.py`), explicitly separate from the locked $1\times$ wall-clock evaluation in `data/episodes.csv`. |

---

## Scope & Holdout Notice

- The **holdout split remains unopened** and is not included in this repository.
- Following observation of the LLM delivery floor in the main campaign, planned disruption-free counterfactual controls, prompt/memory/scheduling ablations, and injected-latency runs were omitted; diagnostic call, latency, handover, and disruption audits are observational analyses of the 1,296 recorded episodes.

---

## Repository Structure

```text
.
├── assets/                    # Demo video (demo_60s.mp4), preview GIF, architecture & result figures
├── benchmark/                 # PyFlyt 6-DoF fixed-wing inspection environment, executor, B0-B4 & tools
├── config/                    # Frozen protocol config, 72 scenario seeds, prompts, schemas, 9 exceptions
├── data/                      # Locked 1,296-episode dataset, diagnostics, and Fig. 2 rollout cache
├── scripts/                   # reproduce.py, make_figures.py, capture_fig2_rollouts.py, render_demo_video.py
├── statistics/                # Exact Hoeffding-Holm, simultaneous bounds, and bootstrap implementations
├── INTERFACE.md               # Public state & asynchronous tool specification
├── manifest.json              # SHA-256 integrity manifest verified by scripts/reproduce.py
├── requirements-reproduce.txt # Pinned analysis & plotting dependencies
├── requirements-smoke.txt     # Pinned PyFlyt / PyBullet simulation dependencies
└── LICENSE                    # MIT License
```

---

## License

Released under the [MIT License](LICENSE).
