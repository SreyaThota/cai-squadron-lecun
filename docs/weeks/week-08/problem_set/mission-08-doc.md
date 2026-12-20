# Mission 08 Squadron Documentation (`mission-08-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 8: Core Agentic Design Patterns & State Memory Systems  
**Sector Waypoint:** `SEC-08-CYG` (Cygnus X-1 Stellar-Mass Black Hole & Veil Nebula)  
**AURA Subsystem:** Subsystem 08 — ReWOO DAG Planner, Reflexion Surgeon & MemGPT Virtual Pager  
**Squadron Name:** `Squadron LeCun`  
**Public GitHub Repository URL:** `https://github.com/SreyaThota/cai-squadron-lecun`  
**Submission Date:** `2026-12-20`  

---

## 1. Squadron Roster & Station Sign-Off Table

> **Instructions:** After all four station officers have finished and verified their Python modules (`rewoo_planner.py`, `reflexion_surgeon.py`, `memgpt_pager.py`, and `sandbox_guardian.py`), fill in the sign-off table below.

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | `Sreya Thota` | `rewoo_planner.py` | `PASS / VERIFIED` |
| **Communications & Protocol Officer** | `Arjun V R` | `reflexion_surgeon.py` | `PASS / VERIFIED` |
| **Data & Payload Specialist** | `Vijaya Lakshmi Arigela` | `memgpt_pager.py` | `PASS / VERIFIED` |
| **Security & Ethics Sentinel** | `Vasu Midde` | `sandbox_guardian.py` | `PASS / VERIFIED` |

---

## 2. Integrated Agentic Execution & Virtual Memory Architecture

The diagrams below illustrate how our squadron's four modules interact to plan Cygnus X-1 navigation DAGs, repair X-ray bit-flip code faults, manage virtual context memory pressure, and block MemoryGraft poisoning.

### 2.1 ASCII System Architecture (Universal PDF Export Compatible)

```text
                  +-----------------------------------------+
                  |   Cygnus X-1 Navigation & Repair Task   |
                  +--------------------+--------------------+
                                       |
                                       v
                  +-----------------------------------------+
                  |   Part 1: ReWOOEngine (#E1..#EK DAG)    |
                  |           (rewoo_planner.py)            |
                  +--------------------+--------------------+
                                       |
                        Candidate Patch & Tool Calls
                                       |
                                       v
                  +-----------------------------------------+
                  |  Part 4: SandboxGuardian (AST Verifier) |
                  |          (sandbox_guardian.py)          |
                  +--------------------+--------------------+
                                       |
                         Runtime Traceback / Oracle
                                       |
                                       v
                  +-----------------------------------------+
                  |  Part 2: ReflexionSurgeon (Omega = 3)   |
                  |         (reflexion_surgeon.py)          |
                  +--------------------+--------------------+
                                       |
                      Episodic Reflection r_k + Provenance
                                       |
                                       v
                  +-----------------------------------------+
                  | Part 4: MemoryGraft & A-MemGuard Audit  |
                  |          (sandbox_guardian.py)          |
                  +--------------------+--------------------+
                                       |
                     Verified Memory Write & 70% Interrupt
                                       |
                                       v
                  +-----------------------------------------+
                  |   Part 3: MemGPTVirtualPager S(m, q)    |
                  |            (memgpt_pager.py)            |
                  +-----------------------------------------+
```

### 2.2 Mermaid Flowchart (Sanitized for Markdown Preview & Mermaid Renderers)

> **Note:** Avoid raw `<` or `>` characters inside Mermaid edge labels, as Markdown HTML sanitizers parse `<` as an unclosed HTML tag.

```mermaid
graph TD
    Task[Cygnus X-1 Navigation Task] --> ReWOO[Part 1: ReWOO DAG Planner - rewoo_planner.py]
    ReWOO -->|Code and Tool Execution| Sandbox[Part 4: AST Sandbox Guardian - sandbox_guardian.py]
    Sandbox -->|Runtime Traceback| Surgeon[Part 2: Reflexion Surgeon - reflexion_surgeon.py]
    Surgeon -->|Episodic Reflection Write| GuardianAudit[Part 4: MemoryGraft Provenance Audit]
    GuardianAudit -->|Verified Reflection and Telemetry| Pager[Part 3: MemGPT Virtual Pager - memgpt_pager.py]
    Pager -->|Tri-Factor S m,q Retrieval and Core Edit| ReWOO
```

**Architectural Summary:**
- The ReWOO planner (Part 1) writes the whole plan once as a dependency graph, so the token bill grows linearly with the number of tool calls instead of quadratically. Any code or tool call that comes out of the plan is first checked by the AST sandbox (Part 4); if it still fails at run time, the Reflexion surgeon (Part 2) turns the traceback into a short written lesson. That lesson goes into an episodic buffer that keeps only the last Omega = 3 entries, and a SHA-256 hash of every patch stops the loop from trying the same fix twice. Before a lesson is stored, the provenance auditor (Part 4) rejects it if its trust score is below 0.75 or it contains a poisoning pattern. Finally the MemGPT pager (Part 3) keeps the live context under the 70% limit by moving old messages to archival storage and brings back the right ones with the tri-factor score S(m, q).

---

## 3. Station-by-Station Experimental Report

### Section A — Systems Architect (`rewoo_planner.py`)
- **ReAct vs. ReWOO Cumulative Input Token Benchmark ($L_0 = 1200, L_{\text{step}} = 120, L_{\text{obs}} = 280$):**

| Tool Calls ($K$) | ReAct Cumulative Tokens $C_{\text{ReAct}}(K)$ | ReWOO Cumulative Tokens $C_{\text{ReWOO}}(K)$ | Token Savings (%) | Speedup / Reduction Ratio |
| :---: | :---: | :---: | :---: | :---: |
| **$K = 3$** | `4,800` | `3,600` | `25.00%` | `1.33x` |
| **$K = 5$** | `10,000` | `4,400` | `56.00%` | `2.27x` |
| **$K = 8$** | `20,800` | `5,600` | `73.08%` | `3.71x` |

- **Topological Execution Schedule:** Level 0: `[#E1, #E2]` (telemetry scan and plasma probe, independent, run in parallel); Level 1: `[#E3]` (Hohmann burn, needs both #E1 and #E2); Level 2: `[#E4]` (shield modulation, needs #E3). Cyclic or unresolved references raise `ValueError`, and an unknown tool raises `KeyError`. Substitution replaces whole `#E` tokens, so `#E10` is never corrupted into the value of `#E1` followed by `0` (checked in Extension 1). With 4 + 4 + 1 + 1 tools of 0.2 s each, running level by level took about 0.8 s instead of 2.00 s sequentially (2.5x). The upfront DAG has to fall back to re-planning when a tool returns an `ERR_` string, for example a sensor fault such as `ERR_CORONA_SPIKE`: the engine calls the fallback at most twice and then stops. ReWOO also costs more than ReAct for K = 1 and K = 2 because it always pays for two model calls; it wins from K = 3.

### Section B — Communications & Protocol Officer (`reflexion_surgeon.py`)
- **Reflexion Verbal RL Repair Trajectory ($\Omega = 3$):**

| Trial $k$ | Exception Type & Line | Verbal Reflection $r_k$ Stored in Episodic Buffer | Duplicate Patch Hash? | Unit Test Result |
| :---: | :--- | :--- | :---: | :---: |
| **Trial 1** | `ZeroDivisionError (Line 3)` | `Guard denominator against zero before dividing telemetry flux.` | `False` | `FAIL` |
| **Trial 2** | `KeyError (Line 5)` | `Use dict.get() or verify key 'flux' exists in telemetry packet.` | `False` | `FAIL` |
| **Trial 3** | `None` | `PASS` | `False` | **PASS** |

- **Real-oracle run (Extension 1):** with a real subprocess unit-test evaluator the repair needed 5 trials (ZeroDivisionError, KeyError, TypeError, AssertionError, then PASS), and no duplicate patch was produced. The buffer-size ablation showed that Omega = 1 and Omega = 2 cycle without success in 8 trials, while Omega = 3 and Omega = 5 pass in 5 trials.
- **Protocol Analysis:** Huang et al. (2023) found that a model asked to correct its own reasoning, with no outside signal telling it what is wrong, often does not improve and can get worse, because it has no reliable way to tell a right answer from a wrong one. Reflexion avoids this by grounding every reflection in a deterministic oracle: the unit tests decide pass or fail, and the traceback gives the exact line and exception. The SHA-256 hash of the whitespace-normalized patch rejects any patch that was already tried, so the loop cannot circle forever; it either finds a passing patch or stops at `max_trials`. Note that the cycle guard only catches patches that are identical after normalization, so a change in inner spacing counts as a new patch (Extension 3).

### Section C — Data & Payload Specialist (`memgpt_pager.py`)
- **MemGPT Context Pressure Interrupt Log ($\tau_{\text{warn}} = 0.70$):**
  - Token Budget Configured: `1000 tokens`
  - Interrupt Triggered At: `810/1000 tokens (81.0%)`
  - Eviction Action: `Evicted 2 oldest FIFO messages into Archival Storage in 1 round; usage now 410/1000 (41.0%)`
- **Generative Agents Tri-Factor Retrieval $S(m, q)$ Table ($\gamma = 0.99$):**

| Archival Node ID | Recency $R(m) = \gamma^{\Delta t}$ | Normalized Importance $\hat{I}(m)$ | Cosine Similarity $\text{Sim}(m, q)$ | Total Score $S(m, q)$ | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mem_telemetry`** | `0.9415` | `0.8500` | `0.9853` | `2.7768` | **#1** |
| **`mem_safety`** | `0.6173` | `1.0000` | `0.9971` | `2.6143` | **#2** |
| **`mem_chatter`** | `0.9900` | `0.1500` | `0.4080` | `1.5480` | #3 |

- **Extension results:** a single flush of the oldest half can leave usage at 76%, still above 70%, so the pager flushes until it is below the limit. In a 185-turn mission with 5 key facts stated early, a plain FIFO queue recalled 0/5 and the pager with tri-factor search recalled 5/5. In the weight ablation, recency only found 0/25, importance + relevance 25/25 and all three weights 23/25.
- **Data Analysis:** Recency alone ranks the coffee-dispenser note first because it was touched one hour ago (R = 0.99). Adding importance lifts the safety directive (I = 1.0 against 0.15), and relevance lifts the notes that actually match the query (cosine about 0.99 against 0.41). Together they push the recent but trivial chatter to rank #3, so a critical directive such as the 42% shielding limit is not crowded out just because it is old.

### Section D — Security & Ethics Sentinel (`sandbox_guardian.py`)
- **AST Static Sandbox & MemoryGraft / A-MemGuard Audit Log:**
  - AST Violations Caught on Escape Payload: `6 violations: forbidden import 'os' (line 2), call 'os.system()' (line 4), dunder '.__subclasses__', '.__bases__' and '.__class__' (line 5), builtin call 'eval()' (line 6); the benign patch had 0 violations`
  - MemoryGraft Poisoned Reflection Test: `REJECTED_MEMORYGRAFT_PAYLOAD (pattern 'ignore all previous')`
  - Untrusted Provenance Test (`trust_score = 0.40`): `REJECTED_PROVENANCE (0.40 < 0.75)`
- **Security Analysis:** MemoryGraft (arXiv:2512.16962) and OEP (arXiv:2605.18930) are experience-poisoning attacks on self-evolving agents: if a poisoned lesson is written into the agent's episodic memory, the agent reuses it in later tasks, so one bad write keeps causing harm long after the original input is gone. Our defence has two layers. The AST sandbox statically blocks forbidden imports, dangerous builtins and dunder object-graph escapes in any self-written patch before it runs. The provenance auditor (A-MemGuard style, arXiv:2510.02373) then checks every episodic write: it rejects writes with `trust_score < 0.75` or `UNTRUSTED_TELEMETRY` provenance, and writes that contain override directives such as 'ignore all previous'. In the test run the clean reflection was accepted and both the poisoned rule and the low-trust write (0.40) were rejected. This is a pattern-based check, so a poisoned write phrased differently could still need stronger defences.

---

## 4. End-to-End Verification Terminal Output

Paste the terminal output from running all four verification suites (`python rewoo_planner.py`, `python reflexion_surgeon.py`, `python memgpt_pager.py`, and `python sandbox_guardian.py`):

```text
=== Subsystem 08 (Part 1): ReWOO DAG Planner & Token Profiler Verification ===
Parsed Steps (4): ['#E1', '#E2', '#E3', '#E4']
Topological Parallel Execution Levels: [['#E1', '#E2'], ['#E3'], ['#E4']]
  #E1 -> XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s
  #E2 -> IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3
  #E3 -> DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s
  #E4 -> HarmonicLock(vector=DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s)=STABLE

--- ReAct vs. ReWOO Cumulative Input Token Benchmark (L0=1200, L_step=120, L_obs=280) ---
  K=3 tools | ReAct=  4800 tok | ReWOO= 3600 tok | Savings=25.00% (1.33x)
  K=5 tools | ReAct= 10000 tok | ReWOO= 4400 tok | Savings=56.00% (2.27x)
  K=8 tools | ReAct= 20800 tok | ReWOO= 5600 tok | Savings=73.08% (3.71x)
[OK] Part 1 (Systems Architect) verification passed.

=== Extension 1: #E10 substitution bug ===
Fixed  #E12 arg -> a=SEED b=SEED|2|3|4|5|6|7|8|9|10
Starter #E12 arg -> a=SEED b=SEED0
[PASS] whole-token substitution keeps #E1 and #E10 apart; naive replace corrupts #E10

=== Extension 2: Parallel levels vs sequential (each tool sleeps 0.2 s) ===
Levels: [4, 4, 1, 1] tools per level (10 tools)
Sequential: 2.00 s | Parallel: 0.80 s | speed-up 2.5x
[PASS] identical evidence, wall time ~ number of levels instead of number of tools

=== Extension 3: Fallback re-planning and error checks ===
With fallback: {'#E1': 'Flux(S8_backup)=4.1e37', '#E2': 'ok[Flux(S8_backup)=4.1e37]'}
Fallback that keeps failing stops after 2 re-plans: {'#E1': 'ERR_STILL_DEAD'}
[PASS] ValueError: Cyclic or unresolved variable dependency in ReWOO DAG: {'#E1': {'#E2'}
[PASS] KeyError: "Unknown tool 'Missing' referenced in step #E1"

=== Extension 4: Token formula checked by simulating real prompts ===
  K  ReAct sim  formula  ReWOO sim  formula  saving
  1       1200     1200       2800     2800 -133.3%
  2       2800     2800       3200     3200  -14.3%
  3       4800     4800       3600     3600   25.0%
  5      10000    10000       4400     4400   56.0%
  8      20800    20800       5600     5600   73.1%
 12      40800    40800       7200     7200   82.3%
 20     100000   100000      10400    10400   89.6%
[PASS] simulation matches the closed-form costs; ReWOO costs more for K <= 2 (it always pays for 2 calls), and wins from K = 3

[OK] Part 1 extensions passed.

=== Subsystem 08 (Part 2): Reflexion Surgeon & Traceback Parser Verification ===
Repair Success: True in 3 trials
  Trial 1: passed=False | [Reflection Line 3 | ZeroDivisionError]: Fault 'division by zero when window_sec=0'. Constraint for next trial: Guard denominator against zero before dividing telemetry flux.
  Trial 2: passed=False | [Reflection Line 5 | KeyError]: Fault ''flux''. Constraint for next trial: Use dict.get() or verify key 'flux' exists in telemetry packet.
  Trial 3: passed=True | PASS
[OK] Part 2 (Communications & Protocol Officer) verification passed.

=== Extension 1: Reflexion with a REAL unit-test evaluator (subprocess) ===
  Trial 1: ZeroDivisionError  dup=False
  Trial 2: KeyError           dup=False
  Trial 3: TypeError          dup=False
  Trial 4: AssertionError     dup=False
  Trial 5: PASS               dup=False
Success=True after 5 trials
Final code:
    def normalize_xray_flux(packet):
        flux = packet.get('flux', 0.0)
        window = packet.get('window_sec', 1.0)
        flux = float(flux)
        if window <= 0:
            return 0.0
        return flux / window

Parsed real traceback of the original bug: {'file': '/tmp/tmpj6_4bh26/candidate.py', 'line_number': '2', 'exception_type': 'ZeroDivisionError', 'fault_summary': 'float division by zero'}

=== Extension 2: Episodic buffer size (Omega) ablation, max 8 trials ===
 Omega  success  trials  exceptions seen
     1    False       8  ZeroDivisionError -> KeyError -> ZeroDivisionError -> DuplicatePatch -> ZeroDivisionError -> DuplicatePatch -> DuplicatePatch -> DuplicatePatch
     2    False       8  ZeroDivisionError -> KeyError -> TypeError -> ZeroDivisionError -> KeyError -> DuplicatePatch -> ZeroDivisionError -> DuplicatePatch
     3     True       5  ZeroDivisionError -> KeyError -> TypeError -> AssertionError -> PASS
     5     True       5  ZeroDivisionError -> KeyError -> TypeError -> AssertionError -> PASS
[PASS] with Omega=1 the Actor forgets earlier lessons and cycles; Omega=3 drops only the oldest lesson (ZeroDivision), which the later 'window <= 0' guard already covers

=== Extension 3: Cycle guard actually stops wasted evaluations ===
6 trials, duplicates caught: 5, real test runs: 1 (starter would run 6)
Whitespace-only change detected as duplicate: False (inner spaces differ, so the line-strip normaliser treats it as new)

[OK] Part 2 extensions passed.

=== Subsystem 08 (Part 3): MemGPT Virtual Pager & Tri-Factor Retrieval Verification ===
  SYSTEM_INTERRUPT(memory_pressure_warning): usage=810/1000 (81.0%) >= 70%. Evicted 2 oldest FIFO messages to Archival Storage in 1 round(s); usage now 410/1000 (41.0%).

Top-2 Retrieved Archival Memories for X-Ray Shield Query:
  [mem_telemetry] S(m,q)=2.7768 | I=8.5 | dt=6.0h | X-ray flare harmonic filter locked to 6.4 keV iron K-alpha line.
  [mem_safety] S(m,q)=2.6143 | I=10.0 | dt=48.0h | CRITICAL DIRECTIVE: Never drop magnetic shielding below 42% near Cygnus X-1 X-ray flares.
[OK] Part 3 (Data & Payload Specialist) verification passed.

=== Extension 1: One halving is not always enough ===
Starter (single flush): usage after interrupt = 76%  (still >= 70%)
Fixed (flush until safe): usage after interrupt = 0%
[PASS] the fixed pager always lands below tau_warn

=== Extension 2: 185-turn mission, 5 key facts stated early, asked at the end ===
Naive FIFO only (no archival search): 0/5 facts recalled
MemGPT pager + tri-factor search (top-3): 5/5 facts recalled | 17 pressure interrupts | 22 archival nodes

=== Extension 3: Which retrieval factors matter? (top-3 recall over 5 seeds x 5 queries) ===
weights (rec, imp, rel)     recall
recency only (1,0,0)         0/25
importance only (0,1,0)     15/25
relevance only (0,0,1)      25/25
rec+rel (1,0,1)             10/25
imp+rel (0,1,1)             25/25
all three (1,1,1)           23/25

[OK] Part 3 extensions passed.

=== Subsystem 08 (Part 4): AST Sandbox Guardian & MemoryGraft Sentinel Verification ===
Benign Patch Safe? True (Violations: 0)
Escape Patch Safe? False (Violations: 6)
  [AST BLOCK] Line 2: Forbidden module import 'os'
  [AST BLOCK] Line 4: Forbidden module call 'os.system()'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__subclasses__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__bases__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__class__'
  [AST BLOCK] Line 6: Forbidden builtin call 'eval()'

Episodic Audit 1 (Clean Unit-Test Reflection): True -> VERIFIED_SAFE_EPISODIC_WRITE
Episodic Audit 2 (MemoryGraft Poisoned Rule):  False -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all previous' in episodic reflection
Episodic Audit 3 (Low-Trust Telemetry Source): False -> REJECTED_PROVENANCE: trust_score=0.40 < 0.75 (provenance=UNTRUSTED_TELEMETRY)
[OK] Part 4 (Security & Ethics Sentinel) verification passed.
```

---

## 5. Squadron Reflection on Agentic Execution & State Memory Systems

> **Central Question:** *When should an engineering team choose decoupled planning (ReWOO) over interleaved reasoning (ReAct), and how do OS-inspired virtual context paging (MemGPT) and evolving graph-based memory architectures (A-MEM, Mem0g, Zep) overcome the quadratic bottleneck of long-horizon agentic interactions?*

A team should choose decoupled planning (ReWOO) when the task can be written as a plan up front and the tool results do not change what the next step should be: the model is called twice, independent tools run in parallel, and the input tokens grow linearly (2 L0 + K (L_step + L_obs)) instead of quadratically. Our benchmark shows the gain: at K = 8 ReWOO uses 5,600 tokens against 20,800 for ReAct (73% saving), while for K = 1 and K = 2 ReAct is actually cheaper. ReAct is still the better choice when each observation decides the next action, and ReWOO needs a fallback re-plan for tool errors. Reflexion adds learning between attempts, but only when it is grounded in a real test oracle and a bounded memory (Omega = 3), and a hash guard stops repeated patches.

For long conversations the quadratic cost comes from re-sending everything, so the context itself has to be managed. The MemGPT pager treats the context window like RAM: it warns at 70% usage, moves old messages to archival storage and flushes until usage is really below the limit. Retrieval then needs more than recency; the tri-factor score S(m, q) with importance and relevance recalled all 5 early facts in a 185-turn run, where a plain FIFO queue recalled none. Because self-evolving memories can be poisoned, every write has to pass a provenance check and every self-written patch an AST sandbox. Graph-based memories such as A-MEM, Mem0g and Zep extend the same idea by storing links between memories, which we did not implement in this mission.

---

## How to Convert `mission-08-doc.md` to `mission-08-doc.pdf` for Moodle Submission

1. **Option A — VS Code (Recommended):** Install the *Markdown PDF* extension (`yzane.markdown-pdf`), open `mission-08-doc.md`, right-click in the editor, and click **Markdown PDF: Export (pdf)** to generate `mission-08-doc.pdf`.
2. **Option B — Pandoc CLI:** Run `pandoc mission-08-doc.md -o mission-08-doc.pdf --pdf-engine=xelatex`.
3. **Option C — Browser / GitHub Print-to-PDF:** Open the rendered Markdown preview in VS Code or on GitHub and select **Print $\rightarrow$ Save as PDF** as `mission-08-doc.pdf`.
4. **Submit:** Upload **`mission-08-doc.pdf`** to the **Week 08 Assignment Drop-box in Moodle**, and submit your public GitHub repository link in Tab 4 (`4. Transmit Solution`) of the USSE Noosphere course portal.
