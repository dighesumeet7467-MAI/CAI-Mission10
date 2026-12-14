"""OpenTelemetry-style GenAI span tree and deterministic budget breaker.

The in-memory records use the GenAI semantic-convention attribute names from
Mission 10. If OpenTelemetry API is installed and configured, spans are also
forwarded to the configured tracer provider. The standard-library fallback
keeps local development and the benchmark independent of an exporter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
import uuid
from typing import Any, Optional

try:  # Optional integration; the in-memory trace remains the source of truth.
    from opentelemetry import trace as _otel_trace
except ImportError:  # pragma: no cover - depends on the user's environment
    _otel_trace = None


@dataclass
class SpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    attributes: dict[str, Any]
    start_ns: int
    end_ns: Optional[int] = None

    @property
    def latency_ms(self) -> float:
        end = self.end_ns if self.end_ns is not None else time.time_ns()
        return max(0.0, (end - self.start_ns) / 1_000_000)


@dataclass(frozen=True)
class CircuitDecision:
    halted: bool
    reasons: tuple[str, ...]
    tool_steps: int
    total_tokens: int


@dataclass
class _TraceBudget:
    tool_calls: list[tuple[str, str]] = field(default_factory=list)
    total_tokens: int = 0
    halted: bool = False


class TelemetryTraceArchitect:
    """Stores hierarchical GenAI spans and enforces Mission 10 circuit limits."""

    K_MAX = 4
    B_MAX = 4096
    VALID_OPERATIONS = {"invoke_agent", "chat", "execute_tool"}

    def __init__(self, model_name: str = "mission10-local") -> None:
        self.model_name = model_name
        self.spans: dict[str, list[SpanRecord]] = {}
        self._span_index: dict[str, SpanRecord] = {}
        self._otel_spans: dict[str, Any] = {}
        self._budgets: dict[str, _TraceBudget] = {}
        self._tracer = _otel_trace.get_tracer(__name__) if _otel_trace else None

    def start_span(
        self,
        trace_id: str,
        operation_name: str,
        model: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        parent_span_id: Optional[str] = None,
        semantic_entropy: Optional[float] = None,
        taint_level: Optional[str] = None,
        **extra_attributes: Any,
    ) -> str:
        """Start a span and return its span ID.

        Required GenAI attributes are always present. Optional safety attributes
        are emitted when supplied. ``operation_name`` is one of invoke_agent,
        chat, or execute_tool.
        """
        if operation_name not in self.VALID_OPERATIONS:
            raise ValueError(f"Unsupported gen_ai.operation.name: {operation_name}")
        for label, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a non-negative integer")
        if parent_span_id is not None:
            parent = self._span_index.get(parent_span_id)
            if parent is None or parent.trace_id != trace_id:
                raise ValueError("parent_span_id must identify a span in the same trace")

        span_id = uuid.uuid4().hex[:16]
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": operation_name,
            "gen_ai.request.model": model or self.model_name,
            "gen_ai.usage.input_tokens": input_tokens,
            "gen_ai.usage.output_tokens": output_tokens,
        }
        if semantic_entropy is not None:
            attributes["gen_ai.safety.semantic_entropy"] = float(semantic_entropy)
        if taint_level is not None:
            attributes["gen_ai.safety.taint_level"] = str(taint_level)
        attributes.update(extra_attributes)

        record = SpanRecord(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            name=operation_name,
            attributes=attributes,
            start_ns=time.time_ns(),
        )
        self.spans.setdefault(trace_id, []).append(record)
        self._span_index[span_id] = record

        if self._tracer is not None:  # pragma: no cover - optional integration
            parent_context = None
            if parent_span_id in self._otel_spans:
                parent_context = _otel_trace.set_span_in_context(self._otel_spans[parent_span_id])
            otel_span = self._tracer.start_span(operation_name, context=parent_context)
            for key, value in attributes.items():
                otel_span.set_attribute(key, value)
            self._otel_spans[span_id] = otel_span
        return span_id

    def end_span(
        self,
        trace_id: str,
        span_id: str,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        **attributes: Any,
    ) -> SpanRecord:
        """End a previously started span and update final usage attributes."""
        record = self._span_index.get(span_id)
        if record is None or record.trace_id != trace_id:
            raise KeyError("span_id was not started in this trace")
        if record.end_ns is not None:
            raise RuntimeError("span has already ended")
        for key, value in (("gen_ai.usage.input_tokens", input_tokens), ("gen_ai.usage.output_tokens", output_tokens)):
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"{key} must be a non-negative integer")
                record.attributes[key] = value
        record.attributes.update(attributes)
        record.end_ns = time.time_ns()
        otel_span = self._otel_spans.pop(span_id, None)
        if otel_span is not None:  # pragma: no cover - optional integration
            for key, value in record.attributes.items():
                otel_span.set_attribute(key, value)
            otel_span.end()
        return record

    @staticmethod
    def _canonical_args(tool_args: Any) -> str:
        try:
            return json.dumps(tool_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("tool_args must be JSON-serializable") from exc

    def check_circuit_breaker(
        self,
        trace_id: str,
        new_tokens: int,
        tool_name: Optional[str],
        tool_args: Any,
    ) -> CircuitDecision:
        """Record the next tool attempt/token increment and decide whether to halt.

        Four tool steps and 4096 cumulative tokens are permitted. A fifth step,
        token total above 4096, or an immediately repeated identical call halts.
        """
        if isinstance(new_tokens, bool) or not isinstance(new_tokens, int) or new_tokens < 0:
            raise ValueError("new_tokens must be a non-negative integer")
        budget = self._budgets.setdefault(trace_id, _TraceBudget())
        budget.total_tokens += new_tokens
        repeated = False
        if tool_name is not None:
            if not isinstance(tool_name, str) or not tool_name:
                raise ValueError("tool_name must be a non-empty string or None")
            signature = (tool_name, self._canonical_args(tool_args))
            repeated = bool(budget.tool_calls and budget.tool_calls[-1] == signature)
            budget.tool_calls.append(signature)

        reasons: list[str] = []
        if len(budget.tool_calls) > self.K_MAX:
            reasons.append(f"tool step ceiling exceeded ({self.K_MAX})")
        if budget.total_tokens > self.B_MAX:
            reasons.append(f"token budget exceeded ({self.B_MAX})")
        if repeated:
            reasons.append("consecutive identical tool call detected")
        budget.halted = budget.halted or bool(reasons)
        return CircuitDecision(
            halted=budget.halted,
            reasons=tuple(reasons),
            tool_steps=len(budget.tool_calls),
            total_tokens=budget.total_tokens,
        )

    def build_trace_tree(self, trace_id: str) -> list[dict[str, Any]]:
        """Assemble spans into a parent-child forest with aggregate telemetry."""
        records = self.spans.get(trace_id, [])
        nodes: dict[str, dict[str, Any]] = {}
        children: dict[Optional[str], list[str]] = {}
        for record in records:
            nodes[record.span_id] = {
                "span_id": record.span_id,
                "parent_span_id": record.parent_span_id,
                "name": record.name,
                "attributes": dict(record.attributes),
                "latency_ms": record.latency_ms,
                "children": [],
                "aggregated_latency_ms": 0.0,
                "aggregated_input_tokens": 0,
                "aggregated_output_tokens": 0,
            }
            children.setdefault(record.parent_span_id, []).append(record.span_id)

        visiting: set[str] = set()

        def build(span_id: str) -> dict[str, Any]:
            if span_id in visiting:
                raise ValueError("span parent graph contains a cycle")
            visiting.add(span_id)
            node = nodes[span_id]
            child_nodes = [build(child_id) for child_id in children.get(span_id, [])]
            node["children"] = child_nodes
            record = self._span_index[span_id]
            start_ns = record.start_ns
            end_ns = record.end_ns or time.time_ns()
            input_tokens = int(record.attributes.get("gen_ai.usage.input_tokens", 0))
            output_tokens = int(record.attributes.get("gen_ai.usage.output_tokens", 0))
            for child_id in children.get(span_id, []):
                child_record = self._span_index[child_id]
                start_ns = min(start_ns, child_record.start_ns)
                end_ns = max(end_ns, child_record.end_ns or time.time_ns())
                child_node = nodes[child_id]
                input_tokens += child_node["aggregated_input_tokens"]
                output_tokens += child_node["aggregated_output_tokens"]
            node["aggregated_latency_ms"] = max(0.0, (end_ns - start_ns) / 1_000_000)
            node["aggregated_input_tokens"] = input_tokens
            node["aggregated_output_tokens"] = output_tokens
            visiting.remove(span_id)
            return node

        roots: list[dict[str, Any]] = []
        for span_id in children.get(None, []):
            roots.append(build(span_id))
        # Orphaned nodes are surfaced as roots rather than silently discarded.
        attached = {record.span_id for record in records if record.parent_span_id is None}
        for record in records:
            if record.parent_span_id and record.parent_span_id not in nodes and record.span_id not in attached:
                roots.append(build(record.span_id))
        return roots


if __name__ == "__main__":
    tracer = TelemetryTraceArchitect()
    trace = "mission10-smoke"
    root_id = tracer.start_span(trace, "invoke_agent", input_tokens=12)
    child_id = tracer.start_span(trace, "execute_tool", input_tokens=3, parent_span_id=root_id)
    tracer.end_span(trace, child_id, output_tokens=2)
    tracer.end_span(trace, root_id, output_tokens=5)
    tree = tracer.build_trace_tree(trace)
    assert len(tree) == 1 and len(tree[0]["children"]) == 1
    assert tree[0]["aggregated_input_tokens"] == 15
    decision = tracer.check_circuit_breaker("budget-smoke", 4096, "read", {"q": "x"})
    assert not decision.halted
    assert tracer.check_circuit_breaker("budget-smoke", 0, "read", {"q": "y"}).halted is False
    assert tracer.check_circuit_breaker("budget-smoke", 0, "read", {"q": "z"}).halted is False
    assert tracer.check_circuit_breaker("budget-smoke", 0, "read", {"q": "w"}).halted is False
    assert tracer.check_circuit_breaker("budget-smoke", 0, "read", {"q": "fifth"}).halted
    print("Telemetry trace and circuit-breaker smoke checks: PASS")
