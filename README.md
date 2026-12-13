# Evaluating, Guarding, and Post-Training LLM Mission Agents for Continuous-Flight Multi-UAV Inspection under Delayed Feedback

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB.svg)](requirements-reproduce.txt)
[![Physics: PyFlyt 240 Hz](https://img.shields.io/badge/Physics-PyFlyt%20240%20Hz%206--DoF-0F4C81.svg)](requirements-smoke.txt)
[![Episodes: 1,511](https://img.shields.io/badge/Evaluation-72%20Scenarios%20%7C%201%2C511%20Flights-15803D.svg)](#main-results-summary)

Official benchmark code, strictly public-boundary runtime guardrail (`B5`), leak-free edge post-training pipeline (`Qwen3.5-2B-Edge`), locked evaluation records (**1,511 real-time 600 s flights**, 251.8 simulated flight hours), and reproduction scripts for **"Evaluating, Guarding, and Post-Training LLM Mission Agents for Continuous-Flight Multi-UAV Inspection under Delayed Feedback."**

> **Double-Anonymous Review Note:** This repository is maintained in anonymous form (no author identities, institutional metadata, or unopened holdout data) to support double-anonymous peer review and anonymous mirroring.

<p align="center">
  <img src="assets/graphical_abstract.png" alt="Graphical Abstract: Continuous-Flight Multi-UAV Inspection Benchmark, B5 Guardrail, and 1.0 GB Qwen3.5-2B-Edge" width="98%">
</p>

---

## 60-Second Supplementary Demo Video

[![60-Second Supplementary Demo Video Preview](assets/demo_preview.gif)](assets/demo_60s.mp4)

**▶ [Watch / Download Full 60-Second 720p HD Video (`assets/demo_60s.mp4`, 2.2 MB)](assets/demo_60s.mp4)**

| Segment | Content |
| :--- | :--- |
| `0:00 – 0:06` | **Core Paradox:** 100% safety & exit ($H{=}E{=}1$) and leading LLM coverage ($C{=}0.993$–$0.994$) coexist with $0/1{,}080$ full mission successes in Study 1. |
| `0:06 – 0:28` | **Real 240 Hz PyFlyt 6-DoF Rollout (`main-OOD-L3-08`):** Live 4-UAV trajectories, `survey`/`inspect`/`observe`/`exit` telemetry, 3D PyBullet obstacles, curved moving targets, L3 disruptions, and the $60{\times}3\,$s bin scale showing one $25$–$31\,$s local LLM call spans $8$–$10$ dynamic bins. |
| `0:28 – 0:46` | **Real-Time 600 s Audit Sweep:** Synchronized playback of four median unsuccessful ($\text{SR}{=}0$) episodes (`B0`, `B3-M2` grounding collapse, `B4-M1` wall-clock horizon drift, `B3-M3` uncredited reports). |
| `0:46 – 0:56` | **Main Empirical Findings:** Coverage-to-delivery ranking inversion and three model-family failure profiles across 22,507 LLM requests and 32,346 executor-handled commands. |
| `0:56 – 1:00` | **One-Command Reproduction:** 12-second non-LLM smoke flight and full statistical/figure verification commands. |

---

## Benchmark & Pipeline Overview

When large language model (LLM) agents direct fixed-wing UAVs, the aircraft cannot hover while the model thinks. This repository delivers a complete four-study benchmark-to-method pipeline under **$1\times$ wall-clock continuous flight (240 Hz PyFlyt 6-DoF physics)**, **2 Hz structured synthetic sensing**, **seven asynchronous tools with immediate precondition validation**, and **offline deadline-graded evidence scoring** across five components: area coverage ($C$), static-target report delivery ($S$), moving-target timely delivery ($D^*$), safety ($H$), and safe exit ($E$):

1. **Study 1 — Locked Diagnostic Benchmark (1,296 episodes, 72 ID/OOD scenarios):** Audits 22,507 LLM requests and 32,346 commands, exposing coverage-to-delivery ranking inversion and three dominant failure modes: (F1) schema/grounding collapse, (F2) wall-clock horizon drift (88.7% of duration rejections valid at $t_0$ but expired by $t_1$), and (F3) unconfirmed or cross-target hijacked reports.
2. **Studies 2–3 — Strictly Public-Boundary Runtime Guardrail `B5 = G1+G2+G3` (140 balanced episodes):** Adds $<1\,$ms per-turn CPU overhead with zero access to hidden ground truth or executor internals. Eliminates 99%+ of tool rejections across local and cloud LLMs, preserves LLM agency (`GLM-4.7-Flash` negative control stays at $S{=}0.000$), lifts `MiniMax-M4` to $S{=}0.890, Y{=}0.710$ ($15/15$ wins, $p{=}6.1{\times}10^{-5}$), and isolates a physical $\approx 9\,$s inference-latency barrier capping moving-target delivery ($D^*\le 0.099$).
3. **Study 4 — Leak-Free Domain Post-Training for Sub-Second Edge Deployment (`1.0 GB Qwen3.5-2B-Edge`, 75 formal episodes):** Adapts `Qwen3.5-2B` via assistant-only LoRA SFT strictly on disjoint `ID`-only fast-simulation trajectories (`0` OOD scenarios, `0` locked `main-*` SHA-256 overlap, `0` hidden ground-truth fields) and deploys in 4-bit MLX at **0.96–1.01 s** onboard latency. Exhibits strong super-additive $2{\times}2$ synergy with `B5` ($\Delta Y_{\rm int}{=}+0.274, p{=}6.1{\times}10^{-5}$), generalizes zero-shot to `OOD.L2/L3` ($S_{\rm OOD}{=}0.931$–$0.944$), and under dual-tier event-gated scheduling (`B5-Edge`, 58.5 s total GPU compute—$5.0{\times}$ less than `MiniMax-M4`) breaks the 9 s barrier to reach **$D^*{=}0.371$, $Y{=}0.785$, and 40.0% full success**.

<p align="center">
  <img src="assets/fig1_architecture.png" alt="Benchmark architecture and four-stage audit chain" width="90%">
</p>

<p align="center">
  <img src="assets/fig2_benchmark_task.png" alt="Real PyFlyt 6-DoF rollouts, 600 s difficulty ladder, and G3 validation reference episode" width="96%">
</p>

### Method Architecture: `B5` Guardrail & `Qwen3.5-2B-Edge` + `B5-Edge`

<p align="center">
  <img src="assets/fig_b5_architecture.png" alt="Architecture of the B5 public-boundary runtime guardrail (G1, G2, G3) over continuous 1x wall-clock flight" width="96%">
</p>

<p align="center">
  <img src="assets/fig_edge_sft_pipeline.png" alt="Leak-free ID-only edge post-training pipeline (Qwen3.5-2B-Edge) and dual-tier event-gated scheduler (B5-Edge)" width="96%">
</p>

---

## Main Results Summary

### Multi-Dimensional Mission Capability Profiles & $2{\times}2$ Edge Synergy

<p align="center">
  <img src="assets/figE5_radar_profiles.png" alt="Six-axis radar profiles comparing classical baselines, cloud/local LLMs, and proposed B5 / Qwen3.5-2B-Edge agents" width="96%">
</p>

<p align="center">
  <img src="assets/figE6_edge_synergy.png" alt="Study 4 2x2 post-training x B5 guardrail synergy and compute-performance Pareto frontier" width="96%">
</p>

### Studies 2–4: Guarded Frontier/Local LLMs & 1.0 GB `Qwen3.5-2B-Edge` (Locked 15-Scenario Stratified Cohort)

All 215 new EAAI flights (`120` Study 2 + `20` Study 3 + `75` Study 4) completed at $1\times$ wall clock with **$H{=}E{=}1$** and **zero clock-lag waivers** (`max_lag <= 66.5 ms` in Studies 2–3; `<= 13.1 ms` in Study 4):

| Tier | Model | Policy | $n$ | Lat. (s) | GPU Inf. (s) | Reject% | Coverage $C$ | Static $S$ | Dynamic $D^*$ | Score $Y$ | Full Success (SR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical | Non-LLM Reference | `B0` | 15 | -- | -- | -- | 0.988 | **0.989** | **0.394** | **0.831** | **40.0%** (6/15) |
| Classical | Utility Auction | `B1` | 15 | -- | -- | -- | 0.960 | 0.956 | 0.237 | 0.766 | 20.0% (3/15) |
| Classical | Priority Scheduler | `B2` | 15 | -- | -- | -- | 0.943 | 0.733 | 0.120 | 0.645 | 13.3% (2/15) |
| Local 4-bit (Neg. Ctrl) | GLM-4.7-Flash (M2) | `B4` / `B5` | 15 / 15 | 28.6 | -- | 99.4% → 0.0% | 0.994 / 0.990 | 0.000 / 0.000 | 0.000 / 0.000 | 0.364 / 0.363 | 0.0% / 0.0% |
| Local 4-bit | Qwen3.8-27B (M1) | `B4` / `B5` | 15 / 15 | 38.5 | -- | 39.1% → 0.0% | 0.994 / 0.990 | 0.052 → 0.223 | 0.000 / 0.000 | 0.383 → 0.451 | 0.0% / 0.0% |
| Local Q4 MoE | Qwen4-35B-A3B | `B4` / `B5` | 15 / 15 | 23.8 / 22.7 | -- | 42.2% → 0.0% | 0.994 / 0.980 | 0.273 → 0.442 | 0.000 → 0.003 | 0.460 → 0.529 | 0.0% → 13.3% |
| Cloud Frontier | MiniMax-M4 | `B4` | 15 | 12.2 | 350.0 | 30.9% | 0.993 | 0.427 | 0.048 | 0.536 | 13.3% (2/15) |
| Cloud Frontier | MiniMax-M4 | `B5` (Ours) | 15 | 9.9 | 293.5 | 0.3% | 0.973 | 0.890 | 0.099 | 0.710 | 20.0% (3/15) |
| Local 1.0 GB Base | Qwen3.5-2B-Base | `B4` | 15 | 2.01 | 64.2 | 99.1% | 0.994 | 0.000 | 0.000 | 0.364 | 0.0% (0/15) |
| Local 1.0 GB Base | Qwen3.5-2B-Base | `B5` | 15 | 2.32 | 74.4 | 0.0% | 0.946 | 0.252 | 0.000 | 0.440 | 0.0% (0/15) |
| Local 1.0 GB SFT | Qwen3.5-2B-Edge | `B4` | 15 | 0.93 | 29.7 | 31.8% | 0.945 | 0.097 | 0.004 | 0.388 | 0.0% (0/15) |
| **Local 1.0 GB SFT** | **Qwen3.5-2B-Edge** | **`B5` (Ours, 32 calls)** | **15** | **1.01** | **32.2** | **0.0%** | **0.942** | **0.925** | **0.207** | **0.738** | **20.0% (3/15)** |
| **Local 1.0 GB SFT** | **Qwen3.5-2B-Edge** | **`B5-Edge` (Ours, 64 calls)** | **15** | **0.96** | **58.5** | **0.0%** | **0.952** | **0.919** | **0.371** | **0.785** | **40.0% (6/15)** |

- **25-scenario extension (Study 3):** `Qwen4-35B-A3B + B5` vs. `B4` achieved $\Delta S{=}+0.211$ ($p{=}0.0139$) and $\Delta Y{=}+0.084$ ($p{=}0.0107$, 19/25 wins).
- **Study 4 paired tests:** `Qwen3.5-2B-Edge + B5-Edge` statistically beats `MiniMax-M4 + B5` ($p_Y{=}0.0358, p_{D^*}{=}0.0029$, 11/15 wins), `Qwen4-35B-A3B + B5` ($p_Y{=}1.8{\times}10^{-4}$, 14/15 wins), and classical `B2` ($p_Y{=}0.0007$, 13/15 wins), outscores `B1` ($0.785$ vs. $0.766$, $40\%$ vs. $20\%$ SR), and matches `B0` on SR ($40\%$) and $D^*$ ($0.371$ vs. $0.394, p{=}0.774$) at $5.0{\times}$ lower GPU inference time than `MiniMax-M4`.

### Study 1: Locked 72-Scenario Main Campaign (1,296 Episodes)

<p align="center">
  <img src="assets/fig3_main_results.png" alt="Study 1 main results: coverage-to-delivery ranking reversal, L1-L3 degradation, and paired scenario differences" width="96%">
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

---

## Quickstart

### 1. Verify Study 1 Statistics & Reproduce Paper Figures (No GPU / No Simulator Required)

```bash
python -m pip install -r requirements-reproduce.txt

# Verify SHA-256 input manifest, recompute all 6 paired Hoeffding-Holm contrasts,
# scenario means, failure counts, call-funnel CSVs, and base LaTeX tables:
python scripts/reproduce.py --out rebuilt

# Regenerate publication-grade vector PDFs & PNGs for Study 1 Figs. 2-6:
python scripts/make_figures.py --out-dir rebuilt_figures
```

To regenerate the 60-second supplementary demo video and preview GIF (requires `ffmpeg` on `PATH`):

```bash
python scripts/render_demo_video.py
```

### 2. Run a 12-Second Non-LLM Reference Flight Smoke Test (PyFlyt + PyBullet)

```bash
python -m pip install -r requirements-smoke.txt

python benchmark/eval/run_inspection_reference.py \
  --policy B0 --seed 0 --no-events --duration 12 --out smoke-flight
```

### 3. Reproduce Studies 2–4 (`B5` Guardrail, Leak-Free SFT Data Collection, LoRA Training & 240 Hz Edge Eval)

```bash
# (a) Run a single 240 Hz 1x wall-clock flight with B5 guardrail on a local MLX / Ollama / OpenAI-compatible model:
python benchmark/eval/run_inspection_eaai.py \
  --case-id main-ID-L2-00 --condition B5 --backend mlx \
  --model-path models/Qwen3.5-2B-SFT-v1-4bit --out runs/single_b5

# (b) Collect strictly leak-free ID-only training trajectories (60 disjoint ID scenarios, 0 OOD, 0 test SHA overlap):
python scripts/collect_edge_sft_data.py \
  --seeds-csv config/root-seeds.csv --out-dir experiments/edge_sft_v1 --n-per-level 20 --workers 8

# (c) Train Qwen3.5-2B bf16 LoRA SFT (assistant-only loss, enable_thinking=False) on a 48 GB GPU:
python scripts/train_edge_sft_a6000.py \
  --model-path Qwen/Qwen3.5-2B \
  --train-jsonl experiments/edge_sft_v1/train_balanced.jsonl \
  --valid-jsonl experiments/edge_sft_v1/valid.jsonl \
  --out-dir runs/qwen35_2b_sft_v1

# (d) Run the 75-flight Study 4 formal 240 Hz 1x wall-clock evaluation over locked STRATIFIED_15:
python benchmark/eval/run_eaai_study4.py \
  --model-path models/Qwen3.5-2B-SFT-v1-4bit --model-label Qwen3.5-2B-Edge-4bit \
  --conditions B4 B5 B5-Edge --out-dir runs/study4_edge
```

---

## Interface, Prompts & Protocol Provenance

| Artifact | Description |
| :--- | :--- |
| [`INTERFACE.md`](INTERFACE.md) | Complete public-state schema, seven asynchronous tools, argument types, response codes, and UTF-8 byte-trimming order. |
| [`benchmark/eval/inspection_guarded_actor.py`](benchmark/eval/inspection_guarded_actor.py) | Strictly public-boundary `B5` (`G1+G2+G3`) runtime guardrail (`GuardedLLMActor`) and dual-tier event-gated scheduler (`ActionableEdgeActor` for `B5-Edge`). |
| [`config/B3.system.txt`](config/B3.system.txt), [`config/B4.system.txt`](config/B4.system.txt) | Exact system prompts used for B3 (ReAct-style) and B4 (Plan–Execute–Monitor) LLM agents. |
| [`config/reply-wire-schema.json`](config/reply-wire-schema.json) | Machine-readable JSON reply schema for LLM tool calls. |
| [`config/root-seeds.csv`](config/root-seeds.csv), [`config/episode-order.json`](config/episode-order.json), [`config/sampler-seeds.json`](config/sampler-seeds.json) | All 72 scenario/sensor 128-bit seeds (import as strings), dispatch order, and per-episode sampler seeds. |
| [`config/protocol-deviations.json`](config/protocol-deviations.json) | Full episode-level provenance for all nine Study 1 protocol exceptions (Studies 2–4 had zero exceptions). |
| [`data/episodes.csv`](data/episodes.csv), [`data/root-means.csv`](data/root-means.csv), [`data/diagnostics/`](data/diagnostics/) | Locked Study 1 dataset (1,296 rows), scenario–policy means (576 rows), request/command audit logs, L3 event recovery records, and median-failure traces. |
| [`data/eaai/study23_episodes.csv`](data/eaai/study23_episodes.csv), [`data/eaai/study4_edge_episodes.csv`](data/eaai/study4_edge_episodes.csv) | Complete episode-level audit logs for all 140 Study 2/3 guardrail flights and all 75 Study 4 `Qwen3.5-2B` base/edge flights, plus summary tables (`table_cross_model.csv`, `table_ablation.csv`, `table_guard_interventions.csv`). |

---

## Scope & Holdout Notice

- The **holdout split remains unopened** and is not included in this repository.
- Large model checkpoints (1.0 GB 4-bit MLX / LoRA weights) and multi-gigabyte raw 240 Hz `world.json` flight dumps are omitted from Git to keep the repository lightweight; all summary metrics, SHA-256 hashes, data-collection scripts, and training/evaluation pipelines are included for end-to-end reproducibility.

---

## Repository Structure

```text
.
├── assets/                    # Demo video, preview GIF, Graphical Abstract, Study 1 & EAAI Figs. E1-E6
├── benchmark/                 # PyFlyt 6-DoF env, executor, B0-B4, B5/B5-Edge guardrail & Study 2-4 runners
├── config/                    # Frozen protocol config, 72 scenario seeds, prompts, schemas, 9 exceptions
├── data/                      # Locked 1,296-ep Study 1 dataset + data/eaai/ (140 Study 2/3 + 75 Study 4 CSVs)
├── scripts/                   # reproduce.py, make_figures.py, collect_edge_sft_data.py, train_edge_sft_a6000.py, ...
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
