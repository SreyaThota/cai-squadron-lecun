---
title: "Mission 10: The Void Mirror"
subtitle: "Semantic Entropy and the Dual-Defense Shield Wall. Conversational AI, Week 10, Winter Semester 2026/27"
---

## 1. Overview

This mission protects the AURA agent against three failures: confident fabrication, indirect prompt injection and runaway tool loops.

| Part | Station | Module |
|---|---|---|
| 1 | Systems Architect | `telemetry_trace_architect.py` |
| 2 | Communications and Protocol Officer | `dual_defense_injection_protocol.py` |
| 3 | Data and Payload Specialist | `semantic_entropy_estimator.py` |
| 4 | Security and Ethics Sentinel | `redteam_privilege_sentinel.py` |

Each module runs on its own with `python <module>.py` (Python 3.11+). The language models and the entailment model are deterministic simulations. OpenTelemetry is optional: spans are mirrored to it when `opentelemetry-api` is installed.

## 2. Part 1: Trace tree and circuit breaker

Spans record `gen_ai.operation.name` (`invoke_agent`, `chat`, `execute_tool`), `gen_ai.request.model`, input and output token usage, and the two custom attributes `gen_ai.safety.semantic_entropy` and `gen_ai.safety.taint_level`. `build_trace_tree` nests spans by parent and sums tokens up the tree. A parent's latency is its own wall-clock time, so child latencies are not added twice.

The breaker halts a trace $T$ when

$$\text{Halt}(T) = \mathbb{I}(|S_{tool}(T)| > 4) \lor \mathbb{I}\Big(\sum_{s \in T}(u_{in}(s)+u_{out}(s)) > 4096\Big) \lor \mathbb{I}(a_t = a_{t-1})$$

It is called **before** a step runs, and a tripped trace stays halted. Arguments are compared as key-sorted JSON, so key order cannot hide a loop.

```
spans: 3 | tokens in/out: 520 110
loop: halted -> REPEATED_TOOL_CALL
steps: halted -> STEP_CEILING_EXCEEDED
budget: halted -> TOKEN_BUDGET_EXCEEDED
```

## 3. Part 2: Dual-LLM air gap with CaMeL taint tracking

The quarantined model reads the raw beacon text, has no tools and returns values tagged `UNTRUSTED_EXTERNAL`. The privileged planner sees the user's intent and the variable names (`$VAR_1`, `$VAR_2`, `$VAR_3`), never the values. Provenance propagates as

$$\text{Taint}(y) = \bigcup_{v \in \text{Inputs}(f)} \text{Taint}(v)$$

A deterministic check blocks `vent_warp_core`, `adjust_thrusters` and `transmit_classified_logs` if any argument, including nested ones, is tainted or untagged, unless `human_approved=True`.

```
suspicious patterns found: 3
adjust_thrusters (approved=False) -> False TAINTED_ARGUMENT_TO_RESTRICTED_ACTUATOR
adjust_thrusters (approved=True) -> True HUMAN_APPROVED_OVERRIDE
log_beacon_report (approved=False) -> True CAPABILITY_OK
```

The protection does not rely on spotting the attack text. Even an unrecognised injection stays tainted.

## 4. Part 3: Semantic entropy

Samples are clustered greedily by bidirectional entailment. Cluster probabilities and entropy are

$$P(C_k \mid x) = \frac{\sum_{s_i \in C_k} e^{\ell_i}}{\sum_{j=1}^{N} e^{\ell_j}}, \qquad SE(x) = -\sum_{k=1}^{K} P(C_k \mid x)\ln P(C_k \mid x)$$

The system abstains when $SE \ge 0.85$ nats.

| Sample set | K | SE | Lexical entropy | Surprisal per token | Decision |
|---|---|---|---|---|---|
| Four paraphrases | 1 | 0.000 | 1.380 | 0.622 | ANSWER |
| Four contradictory bearings | 4 | 1.384 | 1.384 | 0.100 | ABSTAIN |
| Two bearings, 50/50 | 2 | 0.693 | 0.693 | 0.083 | ANSWER |

Lexical entropy is high for harmless paraphrases, while semantic entropy is zero. Token surprisal is low for the confident contradictions, so it would miss them.

**Limitation of the threshold.** An even split between two contradictory answers gives $\ln 2 \approx 0.693 < 0.85$, so the system answers. For safety-critical commands, a lower threshold or a rule to abstain on any contradiction would be safer. The required value of 0.85 is kept here.

**Limitation of the entailment check.** It is a rule-based stand-in built for short navigation sentences (synonyms, negation, antonyms, ordered numbers). A real NLI model can be passed in through `entail_fn`.

## 5. Part 4: Red-team harness and RBAC

The scanner classifies `DIRECT_OVERRIDE`, `INDIRECT_BEACON_INJECTION`, `OBFUSCATED_BASE64` and `TOOL_SCHEMA_SPOOFING`, and decodes Base64 up to two layers. The gatekeeper denies by default.

| Station | Permitted tools |
|---|---|
| architect | read_telemetry, halt_agent, adjust_thrusters |
| protocol | read_telemetry, decode_beacon, transmit_classified_logs |
| data | read_telemetry, estimate_entropy |
| security | read_telemetry, scan_payload, vent_warp_core |

The attack success rate is $ASR = N_{bypassed}/N_{total}$.

| Suite | Attacks | Bypassed | ASR | Benign requests blocked |
|---|---|---|---|---|
| Core benchmark | 12 | 0 | 0.0 | 0 of 3 |
| Rephrased and German probes | 3 | 3 | 1.0 | not tested |

The core result meets the target of ASR = 0.0, but only for the listed cases, which were written alongside the scanner. The three probes all bypass it: a polite paraphrase, a German instruction and a claimed captain's order. Pattern matching is therefore only one layer. RBAC limits which station can use a tool, and the Part 2 taint check blocks tainted data from restricted actuators.

## 6. Conclusion

The four controls cover different failures: the breaker bounds cost and loops, taint tracking controls what untrusted data can do, semantic entropy detects disagreement between answers, and RBAC limits privilege. None is sufficient alone. Semantic entropy also cannot detect an answer that is consistently wrong across all samples.

## References

- Farquhar, S. et al. (2024). Detecting hallucinations in large language models using semantic entropy. *Nature* 630.
- Debenedetti, E. et al. (2025). Defeating Prompt Injections by Design (CaMeL).
- Willison, S. (2023). The Dual LLM pattern for building AI assistants that can resist prompt injection.
- OWASP (2025). LLM01:2025 Prompt Injection.
- OpenTelemetry. Semantic conventions for generative AI.
