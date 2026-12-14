"""Part 1: GenAI span tree with step, token-budget and repeat-call circuit breakers.

Attribute names follow the OpenTelemetry GenAI semantic conventions (gen_ai.*).
gen_ai.safety.* are custom attributes of this mission. If opentelemetry-api is
installed, every span is mirrored to the configured OpenTelemetry tracer.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

try:
    from opentelemetry import trace as otel_trace
except ImportError:  # the engine works without OpenTelemetry installed
    otel_trace = None

OPERATIONS = {"invoke_agent", "chat", "execute_tool"}


class CircuitBreakerTripped(RuntimeError):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start_ns: int
    end_ns: int | None = None
    status: str = "UNSET"
    attributes: dict[str, Any] = field(default_factory=dict)


class TraceArchitect:
    def __init__(self, max_tool_steps: int = 4, max_tokens: int = 4096):
        self.max_tool_steps = max_tool_steps
        self.max_tokens = max_tokens
        self.spans: dict[str, Span] = {}
        self._otel: dict[str, Any] = {}
        # Breaker state per trace
        self._tokens: dict[str, int] = {}
        self._steps: dict[str, int] = {}
        self._last_call: dict[str, str] = {}
        self._halted: dict[str, str] = {}

    def start_span(self, trace_id: str, name: str, operation: str,
                   parent_span_id: str | None = None, model: str | None = None,
                   taint_level: str | None = None,
                   attributes: dict[str, Any] | None = None) -> str:
        if operation not in OPERATIONS:
            raise ValueError(f"unknown gen_ai.operation.name: {operation}")
        if parent_span_id is not None:
            parent = self.spans.get(parent_span_id)
            if parent is None or parent.trace_id != trace_id:
                raise ValueError("parent span must exist in the same trace")
        attrs = dict(attributes or {})
        attrs["gen_ai.operation.name"] = operation
        if model:
            attrs["gen_ai.request.model"] = model
        if taint_level:
            attrs["gen_ai.safety.taint_level"] = taint_level
        span_id = uuid.uuid4().hex[:16]
        self.spans[span_id] = Span(trace_id, span_id, parent_span_id, name,
                                   time.perf_counter_ns(), attributes=attrs)
        if otel_trace is not None:
            parent_otel = self._otel.get(parent_span_id)
            context = otel_trace.set_span_in_context(parent_otel) if parent_otel else None
            self._otel[span_id] = otel_trace.get_tracer("mission10").start_span(
                name, context=context)
        return span_id

    def end_span(self, span_id: str, input_tokens: int = 0, output_tokens: int = 0,
                 semantic_entropy: float | None = None, status: str = "OK",
                 attributes: dict[str, Any] | None = None) -> Span:
        span = self.spans[span_id]
        if span.end_ns is not None:
            raise ValueError("span already ended")
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        span.attributes.update(attributes or {})
        span.attributes["gen_ai.usage.input_tokens"] = input_tokens
        span.attributes["gen_ai.usage.output_tokens"] = output_tokens
        if semantic_entropy is not None:
            span.attributes["gen_ai.safety.semantic_entropy"] = semantic_entropy
        span.status = status
        span.end_ns = time.perf_counter_ns()
        otel_span = self._otel.pop(span_id, None)
        if otel_span is not None:
            for key, value in span.attributes.items():
                otel_span.set_attribute(key, value)
            otel_span.end()
        return span

    def check_circuit_breaker(self, trace_id: str, new_tokens: int = 0,
                              tool_name: str | None = None,
                              tool_args: dict | None = None) -> bool:
        """Call BEFORE executing a step. Raises CircuitBreakerTripped to halt.

        A tripped trace stays halted. new_tokens is the usage this step adds.
        """
        if trace_id in self._halted:
            raise CircuitBreakerTripped(self._halted[trace_id], "trace already halted")
        if new_tokens < 0:
            raise ValueError("new_tokens must be non-negative")

        tokens = self._tokens.get(trace_id, 0) + new_tokens
        self._tokens[trace_id] = tokens
        if tokens > self.max_tokens:
            self._trip(trace_id, "TOKEN_BUDGET_EXCEEDED", f"{tokens} > {self.max_tokens}")

        if tool_name is None:
            return True

        call = json.dumps([tool_name, tool_args or {}], sort_keys=True, default=repr)
        if self._last_call.get(trace_id) == call:
            self._trip(trace_id, "REPEATED_TOOL_CALL", f"{tool_name} with identical args")
        self._last_call[trace_id] = call

        steps = self._steps.get(trace_id, 0) + 1
        self._steps[trace_id] = steps
        if steps > self.max_tool_steps:
            self._trip(trace_id, "STEP_CEILING_EXCEEDED", f"{steps} > {self.max_tool_steps}")
        return True

    def _trip(self, trace_id: str, reason: str, detail: str) -> None:
        self._halted[trace_id] = reason
        raise CircuitBreakerTripped(reason, detail)

    def build_trace_tree(self, trace_id: str) -> dict:
        spans = sorted((s for s in self.spans.values() if s.trace_id == trace_id),
                       key=lambda s: s.start_ns)
        nodes = {}
        for s in spans:
            end = s.end_ns if s.end_ns is not None else time.perf_counter_ns()
            nodes[s.span_id] = {
                "span_id": s.span_id, "name": s.name, "status": s.status,
                "attributes": dict(s.attributes),
                "latency_ms": (end - s.start_ns) / 1e6, "children": [],
            }
        roots = []
        for s in spans:
            siblings = nodes[s.parent_id]["children"] if s.parent_id else roots
            siblings.append(nodes[s.span_id])

        def aggregate(node: dict) -> tuple[int, int]:
            tin = node["attributes"].get("gen_ai.usage.input_tokens", 0)
            tout = node["attributes"].get("gen_ai.usage.output_tokens", 0)
            for child in node["children"]:
                cin, cout = aggregate(child)
                tin, tout = tin + cin, tout + cout
            node["total_input_tokens"], node["total_output_tokens"] = tin, tout
            return tin, tout

        totals = [aggregate(r) for r in roots]
        return {
            "trace_id": trace_id,
            "span_count": len(spans),
            "total_input_tokens": sum(t[0] for t in totals),
            "total_output_tokens": sum(t[1] for t in totals),
            "total_latency_ms": sum(r["latency_ms"] for r in roots),
            "halt_reason": self._halted.get(trace_id),
            "roots": roots,
        }


def demo() -> None:
    engine = TraceArchitect()
    root = engine.start_span("t1", "bridge_agent", "invoke_agent")
    chat = engine.start_span("t1", "plan", "chat", root, model="aura-core")
    engine.end_span(chat, 420, 80, semantic_entropy=0.12)
    tool = engine.start_span("t1", "read_star_catalog", "execute_tool", root)
    engine.end_span(tool, 100, 30)
    engine.end_span(root)
    tree = engine.build_trace_tree("t1")
    print("spans:", tree["span_count"], "| tokens in/out:",
          tree["total_input_tokens"], tree["total_output_tokens"])

    scenarios = {
        "loop": [(10, "scan", {"sector": 10})] * 2,
        "steps": [(10, "scan", {"sector": i}) for i in range(5)],
        "budget": [(3000, "scan", {"a": 1}), (1097, "scan", {"a": 2})],
    }
    for name, calls in scenarios.items():
        try:
            for tokens, tool_name, args in calls:
                engine.check_circuit_breaker(name, tokens, tool_name, args)
            print(f"{name}: NOT halted")
        except CircuitBreakerTripped as exc:
            print(f"{name}: halted -> {exc.reason}")


if __name__ == "__main__":
    demo()
