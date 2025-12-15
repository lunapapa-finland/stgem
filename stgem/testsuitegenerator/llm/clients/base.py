"""Common client abstractions for the ReAct LLM facade."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import time
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Protocol


@dataclass
class ClientUsage:
    """Token/call accounting reported by provider clients."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    calls: int = 0
    failures: int = 0
    cost_usd: float = 0.0

    def accumulate(self, other: "ClientUsage") -> None:
        self.input_tokens += int(other.input_tokens)
        self.output_tokens += int(other.output_tokens)
        self.cache_read += int(other.cache_read)
        self.cache_write += int(other.cache_write)
        self.calls += int(other.calls)
        self.failures += int(other.failures)
        self.cost_usd += float(other.cost_usd)

    def clone(self) -> "ClientUsage":
        return replace(self)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "calls": self.calls,
            "failures": self.failures,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class ClientPricing:
    """Describes per-token pricing so we can approximate billing."""

    input_usd_per_1k_tokens: float = 0.0
    output_usd_per_1k_tokens: float = 0.0

    def estimate(self, *, input_tokens: int, output_tokens: int) -> float:
        rate = (
            (input_tokens * self.input_usd_per_1k_tokens)
            + (output_tokens * self.output_usd_per_1k_tokens)
        )
        return rate / 1000.0 if rate else 0.0


@dataclass
class ClientQuota:
    """Optional ceilings applied to the adapter before each request."""

    max_calls: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None

    def ensure_can_call(self, usage: ClientUsage) -> None:
        if self.max_calls is None or self.max_calls <= 0:
            return
        if usage.calls >= self.max_calls:
            raise RuntimeError(
                "LLM client quota exhausted: maximum call count reached."
            )

    def ensure_totals_within_bounds(self, usage: ClientUsage) -> None:
        total_tokens = usage.input_tokens + usage.output_tokens
        if self.max_input_tokens and usage.input_tokens > self.max_input_tokens:
            raise RuntimeError(
                "LLM client quota exhausted: input token budget exceeded."
            )
        if self.max_output_tokens and usage.output_tokens > self.max_output_tokens:
            raise RuntimeError(
                "LLM client quota exhausted: output token budget exceeded."
            )
        if self.max_total_tokens and total_tokens > self.max_total_tokens:
            raise RuntimeError(
                "LLM client quota exhausted: combined token budget exceeded."
            )


@dataclass
class ClientResult:
    """Normalized provider response returned to the adapter."""

    payload: Any
    metadata: Mapping[str, Any] | None = None
    usage: ClientUsage = field(default_factory=ClientUsage)


@dataclass
class ClientEvent:
    """Usage/metadata entry exposed to telemetry per LLM call."""

    stage: str
    step_index: int | None
    metadata: Mapping[str, Any]
    usage: ClientUsage
    attempts: int

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "stage": self.stage,
            "step_index": self.step_index,
            "attempts": self.attempts,
            "usage": self.usage.to_dict(),
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


class ProviderClient(Protocol):
    """Interface all concrete provider clients must implement."""

    name: str
    parameters: Mapping[str, Any]

    def attach_driver(self, driver: Any) -> None:  # pragma: no cover - interface method
        ...

    def reason(self, context: Mapping[str, Any]) -> ClientResult:  # pragma: no cover - interface method
        ...

    def act(self, context: Mapping[str, Any]) -> ClientResult:  # pragma: no cover - interface method
        ...


class ClientRegistry:
    """Simple registry mapping provider names to constructors."""

    def __init__(self) -> None:
        self._constructors: Dict[str, Callable[[Mapping[str, Any]], ProviderClient]] = {}

    def register(self, name: str, factory: Callable[[Mapping[str, Any]], ProviderClient]) -> None:
        key = name.lower().strip()
        self._constructors[key] = factory

    def create(self, name: str, parameters: Mapping[str, Any]) -> ProviderClient:
        key = name.lower().strip()
        if key not in self._constructors:
            raise RuntimeError(f"Unknown ReAct LLM client '{name}'.")
        return self._constructors[key](parameters)


_REGISTRY = ClientRegistry()


def register_client(name: str, factory: Callable[[Mapping[str, Any]], ProviderClient]) -> None:
    _REGISTRY.register(name, factory)


def _normalize_positive(value: Any) -> int | None:
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        return None
    return numeric if numeric > 0 else None


class ReActClientAdapter:
    """Coordinates provider selection, retries, quotas, and usage logging."""

    def __init__(self, parameters: Mapping[str, Any]) -> None:
        self.parameters = parameters if isinstance(parameters, dict) else dict(parameters or {})
        client_cfg = dict(self.parameters.get("client") or {})
        provider_name = str(
            client_cfg.get("name")
            or client_cfg.get("provider")
            or self.parameters.get("provider")
            or "mock"
        )
        self.provider_name = provider_name.lower()
        self.max_retries = max(0, int(client_cfg.get("max_retries", 2) or 0))
        self.retry_backoff = float(client_cfg.get("retry_backoff_seconds", 0.0) or 0.0)
        self.log_usage = bool(client_cfg.get("log_usage", True))
        self.pricing = ClientPricing(
            input_usd_per_1k_tokens=float(
                (client_cfg.get("pricing") or {}).get("input_usd_per_1k_tokens", 0.0)
            ),
            output_usd_per_1k_tokens=float(
                (client_cfg.get("pricing") or {}).get("output_usd_per_1k_tokens", 0.0)
            ),
        )
        self.quota = ClientQuota(
            max_calls=_normalize_positive(client_cfg.get("max_calls")),
            max_input_tokens=_normalize_positive(client_cfg.get("max_input_tokens")),
            max_output_tokens=_normalize_positive(client_cfg.get("max_output_tokens")),
            max_total_tokens=_normalize_positive(client_cfg.get("max_total_tokens")),
        )
        self._provider = _REGISTRY.create(self.provider_name, self.parameters)
        self._usage = ClientUsage()
        self._events: List[ClientEvent] = []

    def attach_driver(self, driver: Any) -> None:
        if hasattr(self._provider, "attach_driver"):
            self._provider.attach_driver(driver)

    def reason(self, context: Mapping[str, Any]) -> ClientResult:
        return self._invoke("reason", context, stage="reason")

    def act(self, context: Mapping[str, Any]) -> ClientResult:
        return self._invoke("act", context, stage="act")

    def usage_totals(self) -> ClientUsage:
        return self._usage.clone()

    def drain_events(self) -> List[ClientEvent]:
        events = list(self._events)
        self._events.clear()
        return events

    def _invoke(self, method_name: str, context: Mapping[str, Any], *, stage: str) -> ClientResult:
        self.quota.ensure_can_call(self._usage)
        attempt = 0
        last_error: Exception | None = None
        while True:
            attempt += 1
            try:
                method = getattr(self._provider, method_name)
                raw_result = method(context)
                result = self._coerce_result(raw_result)
                self._record_usage(stage, context, result, attempts=attempt)
                return result
            except Exception as exc:  # pragma: no cover - provider specific failures
                last_error = exc
                self._usage.failures += 1
                if attempt > self.max_retries:
                    raise
                if self.retry_backoff > 0:
                    time.sleep(min(self.retry_backoff, 0.25))

    def _coerce_result(self, payload: Any) -> ClientResult:
        if isinstance(payload, ClientResult):
            return payload
        return ClientResult(payload=payload)

    def _record_usage(
        self,
        stage: str,
        context: Mapping[str, Any],
        result: ClientResult,
        *,
        attempts: int,
    ) -> None:
        if not self.log_usage:
            return
        usage = result.usage.clone()
        if usage.calls <= 0:
            usage.calls = 1
        if usage.cost_usd == 0.0:
            usage.cost_usd = self.pricing.estimate(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            )
        projected = self._usage.clone()
        projected.accumulate(usage)
        self.quota.ensure_totals_within_bounds(projected)
        self._usage = projected
        metadata: MutableMapping[str, Any] = {}
        if isinstance(result.metadata, Mapping):
            metadata.update(result.metadata)
        metadata.setdefault("provider", self.provider_name)
        metadata.setdefault("model", self.parameters.get("model"))
        step_index = None
        if isinstance(context, Mapping):
            raw_index = context.get("step_index")
            try:
                step_index = int(raw_index) if raw_index is not None else None
            except (TypeError, ValueError):
                step_index = None
        self._events.append(
            ClientEvent(
                stage=stage,
                step_index=step_index,
                metadata=metadata,
                usage=usage,
                attempts=attempts,
            )
        )


__all__ = [
    "ClientEvent",
    "ClientPricing",
    "ClientQuota",
    "ClientResult",
    "ClientUsage",
    "ProviderClient",
    "ReActClientAdapter",
    "register_client",
]
