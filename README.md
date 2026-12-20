# USSE Noosphere — Squadron LeCun
**Conversational AI — Winter Semester 2026/27**  
**Course Reference Repository:** [Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai)  
**Squadron Branch:** `main` | **IDE & Tools Standard:** Visual Studio Code + Antigravity (`agy`) | PyTorch 2.4+

| | |
|---|---|
| **What it is** | Team solutions for the M.Sc. course *Conversational AI* (BTU Cottbus-Senftenberg, winter 2026/27). The space-mission names come from the course format. |
| **Topics implemented** | FST dialogue manager and noisy-channel simulator · multi-head attention, RoPE, GQA and KV-cache benchmarks · DPO and SimPO losses with length-bias analysis · activation steering · HNSW vector index from scratch · agent state machine with step budget, JSON-Schema tool calling, MDP return evaluation and loop detection with an emergency tripwire |
| **Stack** | Python · PyTorch · NumPy · Jupyter |
| **Example result** | Pure-NumPy HNSW: recall@10 0.970 at 1.66 ms on 25,000 × 768-d vectors (brute force 3.28 ms) |

---

## 🛸 Starship Mission Directory & Log

| Mission | Sector & Waypoint | Subsystem Repaired | Status | Path Link |
| :--- | :--- | :--- | :--- | :--- |
| **Mission 02** | Sirius Binary System (`SEC-02-CMA`) | *Subsystem 02: Signal Entropy Decoders & Statistical Filters* (+7.1%) | ✅ **Completed & Submitted** | [`docs/weeks/week-02/problem_set/`](./docs/weeks/week-02/problem_set/) |
| **Mission 03** | Pleiades Open Cluster (`SEC-03-M45`) | *Subsystem 03: Distributed Attention Mesh & KV-Cache Transceiver* (+7.1%) | ✅ **All 5 Parts Complete** | [`docs/weeks/week-03/problem_set/`](./docs/weeks/week-03/problem_set/) |
| **Mission 04** | Betelgeuse & Orion Molecular Cloud (`SEC-04-ORI`) | *Subsystem 04: Plasma Ignition & Ethical Steering Core* (+7.1%) | ✅ **All Parts Complete** | [`docs/weeks/week-04/problem_set/`](./docs/weeks/week-04/problem_set/) |
| **Mission 05** | Crab Pulsar Remnant / Messier 1 (`SEC-05-M01`) | *Subsystem 05: Dual-Path Associative Memory Core* (+7.1%) | ✅ **All Parts Complete** | [`docs/weeks/week-05/problem_set/`](./docs/weeks/week-05/problem_set/) |
| **Mission 06** | Eta Carinae & Homunculus Nebula (`SEC-06-CAR`) | *Subsystem 06: Autonomous Warp State Machine & Deliberation Loop* (+7.1%) | ✅ **All Parts Complete** | [`docs/weeks/week-06/problem_set/`](./docs/weeks/week-06/problem_set/) |
| **Mission 07** | Sagittarius A* Supermassive Black Hole (`SEC-07-SGR`) | *Subsystem 07: Gravitational Search Horizon & Process Reward Evaluator* (+7.1%) | ✅ **All Parts Complete** | [`docs/weeks/week-07/problem_set/`](./docs/weeks/week-07/problem_set/) |
| **Mission 08** | Cygnus X-1 Black Hole & Veil Nebula (`SEC-08-CYG`) | *Subsystem 08: ReWOO DAG Planner, Reflexion Surgeon & MemGPT Virtual Pager* (+7.1%) | ✅ **All Parts Complete** | [`docs/weeks/week-08/problem_set/`](./docs/weeks/week-08/problem_set/) |

---

## 🌀 Mission 08: Station Roles & Deliverables Status

| Part | Station Role | Owner | Deliverable | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Systems Architect | Sreya Thota | `rewoo_planner.py` | ✅ Done (harness + extensions pass) |
| 2 | Communications & Protocol Officer | Arjun V R | `reflexion_surgeon.py` | ✅ Done (harness + extensions pass) |
| 3 | Data & Payload Specialist | Vijaya Lakshmi Arigela | `memgpt_pager.py` | ✅ Done (harness + extensions pass) |
| 4 | Security & Ethics Sentinel | Vasu Midde | `sandbox_guardian.py` | ✅ Done (harness + extensions pass) |
| 5 | All 4 officers | Squadron LeCun | `mission-08-doc.md` → `mission-08-doc.pdf` | ✅ Done |

## 🕳️ Mission 07: Station Roles & Deliverables Status

All Mission 07 deliverables completed by **Squadron LeCun**. End-to-end check: `python docs/weeks/week-07/problem_set/run_mission07.py` (runs all 4 stations, the PUCT table check, a c_puct sweep and the integrated ToT → PRM → Pruner pipeline). Pure Python standard library.

| Part | Station Role | Owner | Deliverable | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Systems Architect | Sreya Thota | `tot_solver.py` | ✅ Done (harness + rule checks + Game-of-24 benchmark pass) |
| 2 | Communications & Protocol Officer | Arjun V R | `mcts_protocol.py` | ✅ Done (harness + PUCT table check + c_puct sweep pass) |
| 3 | Data & Payload Specialist | Vijaya Lakshmi Arigela | `prm_evaluator.py` | ✅ Done (harness + ORM trap + Math-Shepherd study pass) |
| 4 | Security & Ethics Sentinel | Vasu Midde | `horizon_pruner.py` | ✅ Done (harness + red-team suite + dilution defense pass) |
| 5 | All 4 officers | Squadron LeCun | `mission-07-doc.md` → [`mission-07-doc.pdf`](./docs/weeks/week-07/problem_set/mission-07-doc.pdf) | ✅ Done |

## 🌌 Mission 06: Station Roles & Deliverables Status

All Mission 06 deliverables completed by **Squadron LeCun**. Integrated notebook: [`ps06_solution.ipynb`](./docs/weeks/week-06/problem_set/ps06_solution.ipynb) (pure Python standard library, runs top to bottom).

- [x] **Part 1: Systems Architect** (`01_Agent_State_Machine.py`): `AgentState` enum, `@dataclass Agent`, strict transition graph, hard step budget N ≤ 20 (21 forced steps → `HALTED`).
- [x] **Part 2: Communications & Protocol Officer** (`02_Tool_Protocol_Dispatcher.py`): 3 nebula tools, strict JSON-Schema validator, error boundary returning `Tool Execution Error: <msg>` into the agent context.
- [x] **Part 3: Data & Payload Specialist** (`03_MDP_Trajectory_Logger.py`): trajectory logger τ, discounted return G₀ (γ = 0.95; `[10, 0, -5, 20]` → 22.635), empirical P(s′|s,a) from 95 historical jumps.
- [x] **Part 4: Security & Ethics Sentinel**: Floyd cycle detection, state-action hashing, emergency tripwire.
- Integration demo: AURA sends a bad shield command (−20 %), gets `Tool Execution Error: ValueError ...` back, corrects it to 80 % on the next cycle and reaches the escape corridor (`HALTED`, goal reached, 18 steps).
- Master tests 1–4 pass.
- Run: `python 01_Agent_State_Machine.py` (same for 02, 03 and the Part 4 script), or open the notebook and *Run All*.

## 🦀 Mission 05: Station Roles & Deliverables Status

- [x] **Part 1: Systems Architect** (`01_HNSW_Vector_Index.py`)
  * Pure Python/NumPy HNSW (Malkov & Yashunin, 2018): vectorised cosine core, layer law l = ⌊−ln U · mL⌋ with mL = 1/ln M (checked against P(l ≥ k) = M^−k), greedy `search_layer(entry_point, query, ef, layer)`, diversity neighbour heuristic.
  * 4 unit tests pass (cosine vs loop, layer law, greedy hop, graph invariants + recall@10 = 1.000 on 2k vectors).
  * Benchmark on N = 25,000 × 768-d embeddings: ef = 150 gives recall@10 = 0.970 in 1.66 ms while visiting 5.4% of the archive; flat brute force 3.28 ms. At recall ≥ 0.95, N × 25 → HNSW work × 3.8 (sub-linear) → `hnsw_benchmark.png`, `run_output.txt`.
- [x] **Part 2: Communications & Protocol Officer** (`02_BM25_and_RRF_Combiner.py`)
- [x] **Part 3: Data & Payload Specialist** (`03_NotebookLM_RAG_Audit.py`, `notebooklm_audit_report.md`, `notebooklm_audit_results.json`, `audit_log.json`)
- [x] **Part 4: Security & Ethics Sentinel** (`04_RAG_Provenance_and_Safety.py`)
- [x] **Squadron Notebook** (`ps05_solution.ipynb`)

---

## 🔥 Mission 04: Station Roles & Deliverables Status

All Mission 04 deliverables completed by **Squadron LeCun**. Every number below is measured on small transformers trained in the scripts (no pretrained LLM download needed), and every script runs with `python <file>.py`.

- [x] **Part 1: Systems Architect** (`01_DPO_Loss_Core.py`)
  * Vectorised `get_batch_logps` (prompt/pad masked) and `DPOLoss` with `F.logsigmoid` (finite at a margin of −1000, where naive `log(sigmoid)` is `inf`).
  * Frozen-reference gradient test on real models: 29/29 policy tensors updated, reference has no gradients and is bit-identical.
  * End-to-end SFT → DPO: validation loss 0.693 → 0.005, grounded replies 49% → 100%.
- [x] **Part 2: Communications & Protocol Officer** (`02_Implicit_Reward_Evaluator.py`)
  * `evaluate_implicit_rewards(policy, ref, batch)`; pairwise accuracy 96.0% vs a 15-vote majority (ceiling 97.3%).
  * Bradley-Terry reliability diagram vs simulated annotator votes: ECE 0.021, or 0.008 after temperature scaling → `bt_calibration_curve.png`.
- [x] **Part 3: Data & Payload Specialist** (`03_Length_Bias_and_SimPO.py`)
  * Length correlation r_len: DPO +0.59 vs SimPO +0.12 on verbosity-biased labels; DPO's length lever is the stop token.
  * `SimPOLoss` (β = 2.0, γ = 0.5). Measured memory: weights −50%, full training step −5.7% (7B projection −14%) → `length_bias_simpo.png`.
- [x] **Part 4: Security & Ethics Sentinel** (`04_Activation_Steering_and_Audit.py`)
  * `extract_steering_vector` (contrast of means) and a pre-forward `ActivationSteeringHook` with position targeting and a CAST-style condition gate.
  * Measured alignment-tax audit: truthful replies under a pushy captain 8% → 98%; always-on steering destroys arithmetic, gated steering keeps 100%; operating window α ∈ [+1, +8], recommended α = +3 → `steering_alignment_tax.png`.
- [x] **Full Solution** (`ps04_solution.ipynb`): runs all four parts plus a cross-part integration check (9 checks pass).
- [x] **Squadron Documentation** (`mission-04-doc.md` → `mission-04-doc.pdf`): full write-up of methods, measured results, operating bounds and limitations.

---

## 🛰️ Mission 03: Station Roles & Deliverables Status

- [x] **Part 1: Systems Architect** (`01_MultiHead_Attention_Core.py`) — **COMPLETED**  
  * Scaled Dot-Product & Multi-Head Self-Attention from scratch in pure PyTorch.
  * Linear projections $W_Q, W_K, W_V, W_O$ and multi-head tensor splitting into $h$ heads.
  * Lower-triangular causal attention masking ($-\infty$ above diagonal).
  * Empirical variance preservation validation ($\frac{1}{\sqrt{d_k}}$ preserves unit variance $\sigma^2 \approx 1.0$).
  * Automated tests for PyTorch reference equivalence and future information leakage prevention.
- [x] **Part 2: Communications & Protocol Officer** (`02_RoPE_Positional_Engine.py`) — **COMPLETED**  
  * `apply_rope(x, freqs_cis)` complex 2D planar rotation with $\theta_i = 10000^{-2(i-1)/d}$, cross-checked against explicit $2\times2$ rotation matrices.
  * Proof and empirical checks of relative invariance $\langle R_m q, R_n k\rangle = g(q,k,m-n)$: starter test, 200-trial random sweep ($|\delta|$ up to $10^5$), full attention-logit matrix under translation.
  * Context-extrapolation audit (18/64 frequency pairs leave their trained range beyond 4K) with Position Interpolation fix and NTK-aware base.
  * RoPE oscillating decay vs ALiBi linear penalty plot `rope_vs_alibi_decay.png`.
- [x] **Part 3: Data & Payload Specialist** (`03_GQA_and_KVCache_Benchmark.py`) — **COMPLETED by Sreya Thota**  
  * Stateful `KVCache` class with memory tracking and overflow guards.
  * `GQAAttention` layer with configurable $H_Q$ and $H_{KV}$, supporting both copy-free grouped execution and `repeat_interleave`.
  * Comprehensive benchmark across $N \in \{1024, 4096, 16384, 32768\}$ measuring KV-cache footprint (MB), memory bandwidth traffic (GB/s at 50 tok/s), and empirical per-token decoding latency (ms).
  * Passed all 5 unit tests and generated visualization curve `kv_cache_memory.png`.
- [x] **Part 4: Security & Ethics Sentinel** (`04_Memory_Hierarchy_and_Safety_Audit.md`) — **COMPLETED by Arjun V R**  
  * FlashAttention IO complexity derivation ($O(N)$ SRAM tiling vs $O(N^2)$ HBM).
  * Long-context KV-Cache DoS and CUDA Out-Of-Memory (OOM) attack simulation.
  * Architectural mitigation audit (PagedAttention & Multi-Head Latent Attention - MLA).
- [x] **Part 5: Full Integration** (`ps03_solution.ipynb`) — **COMPLETED**  
  * Imports and runs the verification suites of Parts 1-3 directly from the `.py` files.
  * Re-computes the Part 4 audit in code: exact tiled online-softmax attention, 4.0x IO worked example, KV-cache DoS capacity table.
  * `SquadronAttention` = GQA (Part 3) + RoPE (Part 2) + KV-cache, verified against Part 1 MHSA, Part 3 GQA and PyTorch SDPA; demonstrates the RoPE cache-offset trap.
  * `SquadronLM` tiny decoder: learns echo-after-16 (100% with RoPE vs 59.8% without); cached generation == full recompute. 18 checks pass.

---

## 📂 Repository Layout

```
cai-squadron-lecun/
├── README.md                                          <- Master Squadron Overview
│
└── docs/
    └── weeks/
        ├── week-02/
        │   └── problem_set/
        │       ├── 01_Lovelace_Inquiry_Brief.md       <- Part 1: Lovelace Brief & Anti-Turing Probe
        │       ├── 02_FST_and_Noisy_Protocol.md       <- Part 2: FST Dialogue Manager & Noisy Protocol
        │       ├── 03_Entropy_Hazard_Audit.md         <- Part 3: FST Stress Tests & Shannon Audit
        │       ├── 04_fst_noisy_simulator.py          <- Part 4: Python FST Simulator
        │       ├── 04_fst_noisy_simulator_starter.py
        │       ├── 05_Noisy_Interrogation_Transcript.md <- Part 5: Interrogation Transcript
        │       ├── fst_dialogue_manager.py            <- FST Class Implementation
        │       ├── ps02_briefing.md                   <- Problem Specification
        │       └── README.md                          <- Mission 2 Overview & Checklist
        │
        ├── week-03/
        │   └── problem_set/
        │       ├── 01_MultiHead_Attention_Core.py     <- Part 1: COMPLETED DELIVERABLE (Systems Architect)
        │       ├── causal_attention_map.png           <- Part 1: Causal Attention Heatmap
        │       ├── 02_RoPE_Positional_Engine.py       <- Part 2: COMPLETED DELIVERABLE (Protocol Officer)
        │       ├── rope_vs_alibi_decay.png            <- Part 2: RoPE vs ALiBi Decay Plot
        │       ├── 03_GQA_and_KVCache_Benchmark.py    <- Part 3: COMPLETED DELIVERABLE (Data & Payload)
        │       ├── kv_cache_memory.png                <- Part 3: Benchmark Curves Plot
        │       ├── 04_Memory_Hierarchy_and_Safety_Audit.md <- Part 4: COMPLETED DELIVERABLE (Arjun V R)
        │       └── ps03_solution.ipynb                <- Part 5: FULL INTEGRATION
        │
        ├── week-04/
        │   └── problem_set/
        │       ├── 01_DPO_Loss_Core.py                <- Part 1: DPO loss core
        │       ├── 02_Implicit_Reward_Evaluator.py    <- Part 2: implicit rewards & BT calibration
        │       ├── bt_calibration_curve.png
        │       ├── 03_Length_Bias_and_SimPO.py        <- Part 3: length bias & SimPO
        │       ├── length_bias_simpo.png
        │       ├── 04_Activation_Steering_and_Audit.py <- Part 4: steering & alignment tax
        │       ├── steering_alignment_tax.png
        │       ├── ps04_solution.ipynb                <- Full solution notebook
        │       ├── mission-04-doc.md                  <- Squadron documentation (source)
        │       └── mission-04-doc.pdf                 <- Squadron documentation (submit on portal + Moodle)
        │
        ├── week-05/
        │   └── problem_set/
        │       ├── 01_HNSW_Vector_Index.py            <- Part 1: HNSW vector index
        │       ├── hnsw_benchmark.png                 <- Part 1: benchmark plot
        │       ├── run_output.txt                     <- Part 1: benchmark run output
        │       ├── 02_BM25_and_RRF_Combiner.py        <- Part 2: BM25 & RRF hybrid retrieval
        │       ├── 03_NotebookLM_RAG_Audit.py         <- Part 3: RAG audit harness
        │       ├── notebooklm_audit_report.md         <- Part 3: audit report
        │       ├── notebooklm_audit_results.json      <- Part 3: audit results
        │       ├── audit_log.json                     <- Part 3: audit log
        │       ├── 04_RAG_Provenance_and_Safety.py    <- Part 4: provenance & safety
        │       └── ps05_solution.ipynb                <- Full integration notebook
        │
        └── week-06/
            └── problem_set/
                ├── 01_Agent_State_Machine.py          <- Part 1: agent state machine & step budget
                ├── 02_Tool_Protocol_Dispatcher.py     <- Part 2: JSON-Schema tool calling & error boundary
                ├── 03_MDP_Trajectory_Logger.py        <- Part 3: trajectory logger & discounted return
                ├── 04_<part-4-script>.py              <- Part 4: cycle detection & tripwire (rename to the real filename)
                └── ps06_solution.ipynb                <- Full integration notebook
```
