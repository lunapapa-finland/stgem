"""
LLM Client: OpenAI + Mock with JSON tracing.

Primary API:
    generate_json(system_prompt, user_payload=dict, ...) -> LLMClientResult

Compat wrapper:
    generate(system_prompt, user_prompt=str, ...) -> str
"""

from __future__ import annotations
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests

from stgem import logging


@dataclass
class LLMClientResult:
    ok: bool
    parsed: Optional[Dict[str, Any]]
    raw_text: str
    usage: Dict[str, Any]
    latency_ms: int
    provider_meta: Dict[str, Any]


class BaseLLMClient:
    def __init__(self, model_name: str, api_key: Optional[str] = None, **kwargs):
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = int(kwargs.get("timeout", 30))
        self.max_retries = int(kwargs.get("max_retries", 2))

        # Tracing controls
        self.trace_enabled = bool(kwargs.get("trace_enabled", False))
        self.trace_dir = kwargs.get("trace_dir", None)
        self.trace_max_chars = int(kwargs.get("trace_max_chars", 200_000))  # cap to avoid huge files
        if self.trace_enabled and self.trace_dir:
            os.makedirs(self.trace_dir, exist_ok=True)
            self._trace_path = os.path.join(self.trace_dir, "calls.jsonl")
        else:
            self._trace_path = None

    # ---- primary JSON API ---------------------------------------------------

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_payload: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        schema_hint: Optional[Dict[str, str]] = None,
        operation_context: Optional[str] = None,  # Added for better tracing
    ) -> Optional[LLMClientResult]:
        raise NotImplementedError

    # ---- tiny compat wrapper ------------------------------------------------

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        try:
            payload = json.loads(user_prompt)
            if not isinstance(payload, dict):
                payload = {"_text": user_prompt}
        except Exception:
            payload = {"_text": user_prompt}

        res = self.generate_json(
            system_prompt=system_prompt,
            user_payload=payload,
            max_tokens=max_tokens,
            temperature=temperature,
            schema_hint=None,
            operation_context="compat_wrapper",
        )
        return res.raw_text if res else ""

    # ---- trace utility ------------------------------------------------------

    def _trace(self, record: Dict[str, Any]) -> None:
        if not self._trace_path:
            return
        try:
            # Best-effort size cap
            def _truncate(x):
                if isinstance(x, str) and len(x) > self.trace_max_chars:
                    return x[: self.trace_max_chars] + "…[truncated]"
                if isinstance(x, dict):
                    return {k: _truncate(v) for k, v in x.items()}
                if isinstance(x, list):
                    return [_truncate(v) for v in x]
                return x

            record = _truncate(record)
            with open(self._trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001
            logging.debug("Trace write skipped: %s", e)


class OpenAIClient(BaseLLMClient):
    def __init__(self, model_name: str = "gpt-4", api_key: Optional[str] = None, **kwargs):
        super().__init__(model_name, api_key, **kwargs)
        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logging.warning("OpenAIClient: API key is missing.")
        self.url = "https://api.openai.com/v1/chat/completions"

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_payload: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        schema_hint: Optional[Dict[str, str]] = None,
        operation_context: Optional[str] = None,
    ) -> Optional[LLMClientResult]:
        headers = {
            "Content-Type": "application/json",
            # DO NOT trace this header
            "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]

        tries = max(1, self.max_retries)
        last_exc: Optional[Exception] = None
        start_all = time.perf_counter()

        for attempt in range(1, tries + 1):
            start = time.perf_counter()
            status = None
            raw_text = ""
            parsed = None
            usage = {}
            error_msg = None

            try:
                resp = requests.post(
                    self.url,
                    headers=headers,
                    json={
                        "model": self.model_name,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                    timeout=self.timeout,
                )
                latency_ms = int((time.perf_counter() - start) * 1e3)
                status = resp.status_code
                if resp.status_code != 200:
                    error_msg = f"HTTP {resp.status_code}: {resp.text[:2000]}"
                    self._trace({
                        "ts": time.time(),
                        "provider": "openai",
                        "model": self.model_name,
                        "attempt": attempt,
                        "status": status,
                        "operation": operation_context,
                        "system_prompt": system_prompt,
                        "user_payload": user_payload,
                        "schema_hint": schema_hint,
                        "error": error_msg,
                        "latency_ms": latency_ms,
                    })
                    continue

                data = resp.json()
                raw_text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                parsed = _coerce_json(raw_text)

                # Trace success or partial success
                self._trace({
                    "ts": time.time(),
                    "provider": "openai",
                    "model": self.model_name,
                    "attempt": attempt,
                    "status": status,
                    "operation": operation_context,
                    "system_prompt": system_prompt,
                    "user_payload": user_payload,
                    "schema_hint": schema_hint,
                    "raw_text": raw_text,
                    "parsed": parsed,
                    "usage": usage,
                    "latency_ms": latency_ms,
                })

                if parsed is None and attempt < tries:
                    # Nudge for JSON-only and retry
                    messages[-1]["content"] = json.dumps({
                        **user_payload,
                        "_contract_reminder": "Reply strictly as valid JSON only."
                    }, ensure_ascii=False)
                    continue

                total_latency_ms = int((time.perf_counter() - start_all) * 1e3)
                return LLMClientResult(
                    ok=(parsed is not None),
                    parsed=parsed,
                    raw_text=raw_text,
                    usage=usage,
                    latency_ms=total_latency_ms,
                    provider_meta={"provider": "openai", "model": data.get("model", self.model_name), "id": data.get("id", "")},
                )

            except Exception as e:  # noqa: BLE001
                last_exc = e
                latency_ms = int((time.perf_counter() - start) * 1e3)
                self._trace({
                    "ts": time.time(),
                    "provider": "openai",
                    "model": self.model_name,
                    "attempt": attempt,
                    "status": status,
                    "operation": operation_context,
                    "system_prompt": system_prompt,
                    "user_payload": user_payload,
                    "schema_hint": schema_hint,
                    "error": repr(e),
                    "latency_ms": latency_ms,
                })

        if last_exc:
            logging.error("OpenAIClient failed after %d attempts: %s", tries, last_exc)
        return None


class MockLLMClient(BaseLLMClient):
    """Mock client; also traces requests/responses like OpenAI."""

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_payload: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        schema_hint: Optional[Dict[str, str]] = None,
        operation_context: Optional[str] = None,
    ) -> Optional[LLMClientResult]:
        start = time.perf_counter()
        contract = user_payload.get("contract", {})
        task = user_payload.get("task", "")

        if task == "propose_next_candidate":
            sut = user_payload.get("sut", {})
            inputs = sut.get("inputs", [])
            guidance_policy = user_payload.get("guidance_policy", {})
            policy_revision = guidance_policy.get("revision", 0) if guidance_policy else 0
            
            cand = {}
            for it in inputs:
                name = it["name"]
                dom = it.get("domain", {})
                if "min" in dom and "max" in dom:
                    cand[name] = (float(dom["min"]) + float(dom["max"])) / 2.0
                else:
                    cand[name] = 0.0
            
            # Add mock variation based on policy revision to show policy influence
            rationale = f"mock candidate using policy revision {policy_revision}"
            if guidance_policy and policy_revision > 0:
                rationale += f" (strategy: {guidance_policy.get('strategy', 'default')})"
                
            parsed = {
                "$schema": (contract.get("schema") if contract else "stgem.candidate"),
                "version": (contract.get("version") if contract else "1.0.0"),
                "candidate_inputs": cand,
                "estimated_robustness": 0.5,
                "rationale": rationale,
                # Add debugging metadata
                "_debug": {
                    "policy_revision_used": policy_revision,
                    "has_guidance_policy": bool(guidance_policy),
                    "mode": "llm_as_a_generator"
                }
            }
        elif task == "analyze_history_and_update_strategy":
            current_policy = user_payload.get("current_policy", {}) or {}
            compat = current_policy.get("compat", {})
            new_revision = current_policy.get("revision", 0) + 1
            
            # Detect mode from current policy structure
            has_operators = bool(current_policy.get("operators"))
            mode_detected = "llm_as_a_hyperheuristic_policy_updater" if has_operators else "llm_as_a_generator"
            
            # Create mode-specific summary and notes
            if mode_detected == "llm_as_a_generator":
                summary = f"mock update #{new_revision}: free-form policy evolution"
                notes = f"mock policy #{new_revision} updated (Mode 1: free-form)"
                # In Mode 1, mock might create new strategy fields
                mock_strategy = {
                    "strategy": f"mock_strategy_rev_{new_revision}",
                    "focus_areas": [f"area_{new_revision}_a", f"area_{new_revision}_b"],
                    "priority": f"mock_priority_{new_revision}"
                }
            else:
                summary = f"mock update #{new_revision}: parameter adjustment"  
                notes = f"mock policy #{new_revision} updated (Mode 2: constrained)"
                mock_strategy = {}
                
            parsed = {
                "$schema": (contract.get("schema") if contract else "stgem.policy_update"),
                "version": (contract.get("version") if contract else "1.0.0"),
                "summary": summary,
                "updated_policy": {
                    "$schema": "stgem.policy",
                    "version": "1.0.0",
                    "policy_id": current_policy.get("policy_id", "mock"),
                    "revision": new_revision,
                    "parent_revision": current_policy.get("revision", 0),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "compat": compat,
                    "discipline": current_policy.get("discipline", {}),
                    "operators": current_policy.get("operators", []),
                    "notes": notes,
                    **mock_strategy  # Add mode-specific fields
                },
                "discipline_updates": {},
                # Add debugging metadata
                "_debug": {
                    "mode_detected": mode_detected,
                    "revision": new_revision,
                    "has_operators": has_operators
                }
            }
        else:
            parsed = {"ok": True, "echo": True}

        raw_text = json.dumps(parsed, ensure_ascii=False)
        latency_ms = int((time.perf_counter() - start) * 1e3)

        # Trace
        self._trace({
            "ts": time.time(),
            "provider": "mock",
            "model": self.model_name,
            "attempt": 1,
            "status": 200,
            "operation": operation_context,
            "system_prompt": system_prompt,
            "user_payload": user_payload,
            "schema_hint": schema_hint,
            "raw_text": raw_text,
            "parsed": parsed,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": latency_ms,
        })

        return LLMClientResult(
            ok=True,
            parsed=parsed,
            raw_text=raw_text,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            latency_ms=latency_ms,
            provider_meta={"provider": "mock", "model": self.model_name},
        )


def build_llm_client(*, provider: str, model_name: str, api_key: Optional[str] = None, **kwargs) -> BaseLLMClient:
    prov = (provider or "mock").lower()
    if prov in ("openai", "azure_openai"):
        return OpenAIClient(model_name=model_name, api_key=api_key, **kwargs)
    elif prov in ("mock", "dummy"):
        return MockLLMClient(model_name=model_name, api_key=api_key, **kwargs)
    else:
        logging.warning("Unknown provider '%s', falling back to mock client.", provider)
        return MockLLMClient(model_name=model_name, api_key=api_key, **kwargs)


def _coerce_json(text: str) -> Optional[Dict[str, Any]]:
    """
    Robust best-effort JSON parsing: strip fence, pick first {...} block if needed.
    """
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
    try:
        first = t.index("{")
        last = t.rindex("}")
        obj = t[first:last + 1]
        return json.loads(obj)
    except Exception:
        try:
            return json.loads(t)
        except Exception:
            return None
