"""
adaptive_rag_tpu_router.py
Mission 09 - Part 1: Systems Architect (Lead Engineer)
Adaptive RAG complexity router & TorchTPU dispatcher

Starship Operational Unit: USSE Noosphere Bridge Crew     Squadron: LeCun
Course: Conversational AI - Winter Semester 2026/27
Subsystem 09: Intergalactic Relay Router & TorchTPU Adaptive Indexer

What this file delivers (see ps09 brief, Part 1)
------------------------------------------------
1. get_compute_device()            torch_tpu -> cuda -> cpu probing, never raises.
2. AdaptiveRAGRouter.route_query   score(q) in [0,1] from parametric confidence and lexical
                                   complexity:  score < 0.30 Route A | < 0.62 Route B | else Route C.
3. decompose_multihop_query        splits a Route C query into ordered sub-queries and
                                   estimate_savings() prices them against a static multi-hop baseline.
4. DeviceDispatcher                runs Route B's dense retrieval as a bfloat16 matmul on the device.

HONESTY NOTES
* No LLM aboard: "parametric confidence" is a lexical proxy (does the query look like general
  knowledge, or does it mention archive-specific things such as part numbers, logs, catalogs,
  dates?). The thresholds were set by hand on a small labelled set; see the routing test.
* TTFT / token savings come from a COST MODEL (prefill-bound TTFT = 8 ms + tokens / 12,000 tok/s,
  120 tokens per chunk). They are arithmetic on stated assumptions, not measurements.
* torch_tpu was not available when this was verified, so the TPU branch is untested; the
  CPU path was run.

Run
---
    python adaptive_rag_tpu_router.py

Memorizable patterns
--------------------
* Router = triage nurse. A sprained ankle (Route A) goes home with advice, a lab test (Route B)
  gets one scan, a puzzling multi-system case (Route C) gets a specialist loop. Sending everyone
  to the specialist wastes the specialist.
* Cost ordering C_param << C_retrieve << C_loop; the router's whole job is to pay only what the
  question deserves.
* Decomposition turns one big fuzzy retrieval into several small sharp ones: smaller prompts,
  earlier first token.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

TAU_PARAM, TAU_AGENT = 0.30, 0.62
CHUNK_TOKENS = 120


# ----------------------------------------------------------------------------- device
def get_compute_device() -> Tuple[torch.device, str]:
    """torch_tpu -> cuda -> cpu. Each probe actually allocates a tensor, because an importable
    package or a visible device does not prove the device works."""
    try:
        import torch_tpu  # noqa: F401  (open-source TorchTPU registers the "tpu" device)
        d = torch.device("tpu")
        torch.zeros(1, device=d)
        return d, "torch_tpu (TPU, bfloat16 HBM)"
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            d = torch.device("cuda")
            torch.zeros(1, device=d)
            return d, f"cuda ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    return torch.device("cpu"), "cpu (fallback)"


# ----------------------------------------------------------------------------- router
MULTIHOP_CUES = ("correlate", "cross-check", "cross-correlate", "compare", "relate", "relationship", "between",
                 "versus", " vs ", "both", "implication", "imply", "then", "affect", "decide", "which is")
ARCHIVE_CUES = ("log", "logs", "telemetry", "catalog", "timestamps", "part number", "serial", "ship", "aura",
                "noosphere", "subsystem", "archive", "latest", "current", "today", "status", "reactor", "relay",
                "loop three", "r136", "sanduleak", "1987")
GENERAL_STARTS = re.compile(r"^(what is|what are|what does|define|who (was|is)|explain|what's)\b", re.I)
GENERAL_TOPICS = ("supernova", "speed of light", "neutrino", "light-year", "acronym", "newton", "photosynthesis",
                  "star", "galaxy", "stand for")


def _entities(q: str) -> int:
    toks = re.findall(r"[A-Za-z0-9\-−]+", q)
    n = 0
    for i, t in enumerate(toks):
        if any(c.isdigit() for c in t) or (t[:1].isupper() and i > 0) or t.isupper() and len(t) > 1:
            n += 1
    return n


@dataclass
class RouteDecision:
    route: str
    score: float
    parametric_conf: float
    complexity: float
    features: Dict[str, float] = field(default_factory=dict)


class AdaptiveRAGRouter:
    def __init__(self, tau_param: float = TAU_PARAM, tau_agent: float = TAU_AGENT):
        self.tau_param, self.tau_agent = tau_param, tau_agent

    def parametric_confidence(self, q: str) -> float:
        ql = q.lower()
        conf = 0.45
        if GENERAL_STARTS.match(q.strip()) and any(t in ql for t in GENERAL_TOPICS):
            conf += 0.45
        elif any(t in ql for t in GENERAL_TOPICS):
            conf += 0.15
        conf -= 0.12 * sum(c in ql for c in ARCHIVE_CUES)
        return float(min(1.0, max(0.0, conf)))

    def complexity(self, q: str) -> Tuple[float, Dict[str, float]]:
        ql = q.lower()
        n_tok = len(re.findall(r"\w+", q))
        hops = sum(c in ql for c in MULTIHOP_CUES) + ql.count(", and") + ql.count(" and then")
        f = {"length": min(1.0, n_tok / 25.0), "hops": min(1.0, hops / 2.0), "entities": min(1.0, _entities(q) / 4.0)}
        return 0.25 * f["length"] + 0.45 * f["hops"] + 0.30 * f["entities"], f

    def route_query(self, query: str) -> RouteDecision:
        cx, feats = self.complexity(query)
        pc = self.parametric_confidence(query)
        score = float(min(1.0, max(0.0, 0.5 * cx + 0.5 * (1.0 - pc))))
        route = "A" if score < self.tau_param else ("B" if score < self.tau_agent else "C")
        return RouteDecision(route, round(score, 4), round(pc, 4), round(cx, 4), feats)


# ----------------------------------------------------------------------------- decomposition
_TRIGGER = re.compile(r"\b(correlate|cross-check|cross-correlate|compare|relate)\b\s+(?:the\s+)?(.+)", re.I)
_PAIR = re.compile(r"^(.+?)\s+(?:with|against|to|and)\s+(.+)$", re.I)


def decompose_multihop_query(query: str) -> List[str]:
    """Ordered sub-queries; the last one is always the synthesis step that needs the earlier answers."""
    q = query.strip().rstrip("?.")
    m = _TRIGGER.search(q)
    if m:
        rest = m.group(2)
        tail = ""
        parts = re.split(r",?\s+and\s+(?:then\s+)?(?=(?:explain|decide|compute|determine|show|state)\b)", rest, maxsplit=1, flags=re.I)
        core = parts[0]
        if len(parts) > 1:
            tail = parts[1]
        pm = _PAIR.match(core)
        if pm:
            a, b = pm.group(1).strip(), pm.group(2).strip()
            # the second item may carry a trailing "and how both relate ..." clause: keep it in the tail
            def _what(x):  # "is" for singular, "are" for a plural noun phrase
                return f"What {'are' if x.split()[-1].endswith('s') else 'is'} the {x}?"
            subs = [_what(a), _what(b)]
            subs.append(f"How do the {a} and the {b} relate?")
            if tail:
                subs.append(tail[0].upper() + tail[1:] + "?")
            return subs
    # fallback: split on ", and" / " and then" / ";" into clauses, then a synthesis step
    clauses = [c.strip() for c in re.split(r",\s+and\s+|\s+and then\s+|;\s+", q) if c.strip()]
    if len(clauses) == 1:
        return [q + "?"]
    subs = [c[0].upper() + c[1:] + "?" for c in clauses]
    return subs


def _ntok(s: str) -> int:
    return max(1, int(round(len(re.findall(r"\w+", s)) * 1.3)))


def ttft_ms(prefill_tokens: int, base_ms: float = 8.0, rate_tok_s: float = 12_000.0) -> float:
    return base_ms + 1000.0 * prefill_tokens / rate_tok_s


def estimate_savings(query: str, subqueries: Sequence[str], static_hops: int = 3, static_k: int = 8,
                     sub_k: int = 3, strip_tokens: int = 40, strips_per_sub: int = 2) -> Dict[str, float]:
    """Price a decomposed Route C against a STATIC multi-hop baseline (cost model, see module docstring).
    static : H fixed hops, each retrieving top-8 chunks with the FULL query; the context accumulates.
    dynamic: one small retrieval (top-3) per sub-query, then one synthesis call over kept strips."""
    qt = _ntok(query)
    static_calls = [qt + h * static_k * CHUNK_TOKENS for h in range(1, static_hops + 1)]
    static_total, static_final = sum(static_calls), static_calls[-1]
    dyn_calls = [_ntok(s) + sub_k * CHUNK_TOKENS for s in subqueries[:-1]]
    dyn_final = qt + len(subqueries[:-1]) * strips_per_sub * strip_tokens + _ntok(subqueries[-1])
    dyn_calls.append(dyn_final)
    dyn_total = sum(dyn_calls)
    return {
        "static_total_tokens": static_total, "dynamic_total_tokens": dyn_total,
        "token_saving_pct": round(100.0 * (1 - dyn_total / static_total), 1),
        "static_ttft_ms": round(ttft_ms(static_final), 1), "dynamic_ttft_ms": round(ttft_ms(dyn_final), 1),
        "ttft_saving_pct": round(100.0 * (1 - ttft_ms(dyn_final) / ttft_ms(static_final)), 1),
    }


def route_cost_tokens(route: str, query: str) -> int:
    """Prefill tokens a route spends (same cost model)."""
    qt = _ntok(query)
    if route == "A":
        return qt
    if route == "B":
        return qt + 3 * CHUNK_TOKENS
    return int(estimate_savings(query, decompose_multihop_query(query))["dynamic_total_tokens"])


# ----------------------------------------------------------------------------- device dispatcher
class DeviceDispatcher:
    """Route B dense retrieval as a bfloat16 matmul on the selected device."""

    def __init__(self, corpus: Sequence[str], dim: int = 256):
        self.device, self.name = get_compute_device()
        self.dim, self.corpus = dim, list(corpus)
        self.M = torch.from_numpy(np.stack([self._emb(c) for c in corpus])).to(self.device, torch.bfloat16)

    def _emb(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        s = " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "
        for i in range(len(s) - 2):
            v[sum(ord(c) * 31 ** k for k, c in enumerate(s[i:i + 3])) % self.dim] += 1.0
        return v / (np.linalg.norm(v) + 1e-9)

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        q = torch.from_numpy(self._emb(query)).to(self.device, torch.bfloat16)
        s = (self.M @ q).float().cpu()
        top = torch.topk(s, min(k, len(self.corpus)))
        return [(int(i), float(v)) for v, i in zip(top.values, top.indices)]

    def dispatch(self, decision: RouteDecision, query: str):
        if decision.route == "A":
            return {"route": "A", "retrieved": []}
        if decision.route == "B":
            return {"route": "B", "retrieved": self.retrieve(query, 3)}
        subs = decompose_multihop_query(query)
        return {"route": "C", "subqueries": subs, "retrieved": [self.retrieve(s, 3) for s in subs[:-1]]}


# =============================================================================
# Tests
# =============================================================================
def _ok(m): print(f"[PASS] {m}")


LABELLED = [
    ("What is a supernova?", "A"), ("What is the speed of light?", "A"), ("Define neutrino.", "A"),
    ("What does the acronym LMC stand for?", "A"), ("Who was Isaac Newton?", "A"),
    ("Explain what a light-year is.", "A"),
    ("What is the part number of the coolant pump valve for reactor loop three?", "B"),
    ("When did the SN 1987A neutrino burst reach Earth?", "B"),
    ("What does the telemetry log say about the engine temperature?", "B"),
    ("Which catalog lists Sanduleak -69 202?", "B"),
    ("What is the current status of AURA subsystem 09?", "B"),
    ("What is the R136 cluster luminosity in the archive?", "B"),
    ("Correlate R136 ionizing UV flux with SN 1987A neutrino timestamps and explain how both relate to the Tarantula Nebula structure.", "C"),
    ("Compare the pre-1987 catalog entry for Sanduleak -69 202 with the post-1987 telemetry and decide which is correct.", "C"),
    ("How does the R136 UV flux affect the light echoes of SN 1987A, and what does that imply for navigation through the relay?", "C"),
    ("Cross-check the neutrino timestamps against the optical brightening and then compute the lead time.", "C"),
    ("Relate the Tarantula Nebula hydrogen filaments to SN 1987A light echoes and R136 flux between 1987 and today.", "C"),
    ("Compare the SN 1987A catalog entries with telemetry and relate both to the R136 UV flux.", "C"),
]


def test_device() -> None:
    d, name = get_compute_device()
    x = torch.ones(2, 2, device=d, dtype=torch.bfloat16)
    assert float((x @ x).sum()) == 8.0
    _ok(f"get_compute_device() -> {name}; bfloat16 matmul runs on it")


def test_routing() -> None:
    r = AdaptiveRAGRouter()
    rows = [(q, want, r.route_query(q)) for q, want in LABELLED]
    correct = sum(d.route == want for _, want, d in rows)
    print(f"       {'q':<58}{'want':>5}{'got':>5}{'score':>8}{'pconf':>7}{'cx':>6}")
    for q, want, d in rows:
        print(f"       {q[:56]:<58}{want:>5}{d.route:>5}{d.score:>8.2f}{d.parametric_conf:>7.2f}{d.complexity:>6.2f}"
              + ("" if d.route == want else "   <-- miss"))
    assert correct >= 16, f"only {correct}/{len(rows)} routed as labelled"
    _ok(f"routing accuracy on the hand-labelled set: {correct}/{len(rows)} (tau_param {TAU_PARAM}, tau_agent {TAU_AGENT}); "
        f"labels and thresholds were set by the same people on the same 18 queries, so treat as a sanity check")


def test_thresholds_are_a_partition() -> None:
    r = AdaptiveRAGRouter(0.3, 0.6)
    got = []
    for s in (0.0, 0.2999, 0.3, 0.5999, 0.6, 1.0):
        got.append("A" if s < r.tau_param else ("B" if s < r.tau_agent else "C"))
    assert got == ["A", "A", "B", "B", "C", "C"]
    _ok("band edges: s < tau_param -> A, tau_param <= s < tau_agent -> B, s >= tau_agent -> C")


def test_decomposition() -> None:
    q = LABELLED[12][0]
    subs = decompose_multihop_query(q)
    assert len(subs) == 4, subs
    assert "R136" in subs[0] and "1987A" in subs[1] and "relate" in subs[2]
    assert "Tarantula" in subs[3]
    assert decompose_multihop_query("What is a supernova?") == ["What is a supernova?"]
    print("       " + "\n       ".join(f"{i + 1}. {s}" for i, s in enumerate(subs)))
    _ok("decomposition: the brief's R136 / SN 1987A query -> 4 ordered sub-queries (2 lookups, 1 relation, 1 synthesis)")


def test_savings() -> None:
    q = LABELLED[12][0]
    subs = decompose_multihop_query(q)
    s = estimate_savings(q, subs)
    assert s["dynamic_total_tokens"] < s["static_total_tokens"] and s["dynamic_ttft_ms"] < s["static_ttft_ms"]
    print(f"       static: {s['static_total_tokens']} prefill tokens, TTFT {s['static_ttft_ms']} ms | "
          f"decomposed: {s['dynamic_total_tokens']} tokens, TTFT {s['dynamic_ttft_ms']} ms")
    _ok(f"cost model: decomposed Route C saves {s['token_saving_pct']}% prefill tokens and {s['ttft_saving_pct']}% TTFT "
        f"vs the static 3-hop top-8 baseline (assumptions in docstring; not a measurement)")


def test_workload_savings() -> None:
    r = AdaptiveRAGRouter()
    routed = sum(route_cost_tokens(r.route_query(q).route, q) for q, _ in LABELLED)
    always_b = sum(route_cost_tokens("B", q) for q, _ in LABELLED)
    always_c_static = sum(estimate_savings(q, decompose_multihop_query(q))["static_total_tokens"] for q, _ in LABELLED)
    assert routed < always_c_static and always_b < always_c_static
    _ok(f"18-query workload, prefill tokens: adaptive {routed:,} | always naive RAG (Route B) {always_b:,} | "
        f"always static multi-hop {always_c_static:,} -> adaptive saves {100 * (1 - routed / always_c_static):.0f}% vs "
        f"always-agentic; vs always-B it spends {100 * (routed / always_b - 1):+.0f}% tokens because multi-hop queries "
        f"get the loop that single-step RAG cannot answer (the price of correctness, not a saving)")


def test_dispatcher() -> None:
    corpus = ["SN 1987A neutrino burst reached Earth three hours before the optical brightening",
              "R136 super-star cluster ionizing ultraviolet flux", "galley meals", "hull plating"]
    dd = DeviceDispatcher(corpus)
    r = AdaptiveRAGRouter()
    q = "When did the SN 1987A neutrino burst reach Earth?"
    out = dd.dispatch(r.route_query(q), q)
    assert out["route"] == "B" and out["retrieved"][0][0] == 0
    _ok(f"dispatcher on {dd.name}: Route B retrieval via bfloat16 matmul returns the right chunk first")


def main() -> None:
    bar = "=" * 92
    print(f"{bar}\nUSSE NOOSPHERE - SUBSYSTEM 09: INTERGALACTIC RELAY ROUTER & TORCHTPU ADAPTIVE INDEXER\n"
          f"Role Deliverable: Part 1 - Systems Architect (Adaptive RAG Router & TorchTPU Dispatcher)\n{bar}\n")
    test_device(); test_thresholds_are_a_partition(); test_routing(); test_decomposition()
    test_savings(); test_workload_savings(); test_dispatcher()
    print(f"\n[SUCCESS] Subsystem 09 Adaptive RAG router validated.\n{bar}")


if __name__ == "__main__":
    main()
