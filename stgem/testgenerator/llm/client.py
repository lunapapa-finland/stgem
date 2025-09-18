"""
LLM Client: OpenAI + Mock.

Primary API:
    generate_json(system_prompt, user_payload=dict, ...) -> LLMClientResult

Compat wrapper (optional, used by some models):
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

    # ---- primary JSON API ---------------------------------------------------

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_payload: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        schema_hint: Optional[Dict[str, str]] = None,
    ) -> Optional[LLMClientResult]:
        raise NotImplementedError

    # ---- tiny compat wrapper ------------------------------------------------
    # Some older models call `generate(system_prompt, user_prompt=str, ...)`.
    # We keep a thin wrapper that forwards to generate_json.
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
        )
        return res.raw_text if res else ""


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
    ) -> Optional[LLMClientResult]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]

        tries = max(1, self.max_retries)
        last_exc: Optional[Exception] = None
        start = time.perf_counter()

        for attempt in range(tries):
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
                if resp.status_code != 200:
                    logging.warning("OpenAIClient HTTP %s: %s", resp.status_code, resp.text)
                    continue

                data = resp.json()
                raw_text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                parsed = _coerce_json(raw_text)

                if parsed is None:
                    # nudge and retry if allowed
                    messages[-1]["content"] = json.dumps({
                        **user_payload,
                        "_contract_reminder": "Reply strictly as valid JSON only."
                    }, ensure_ascii=False)
                    continue

                return LLMClientResult(
                    ok=True,
                    parsed=parsed,
                    raw_text=raw_text,
                    usage=usage,
                    latency_ms=latency_ms,
                    provider_meta={"id": data.get("id", ""), "model": data.get("model", self.model_name)},
                )
            except Exception as e:  # noqa: BLE001
                last_exc = e
                logging.warning("OpenAIClient error on attempt %d: %s", attempt + 1, e)

        if last_exc:
            logging.error("OpenAIClient failed after %d attempts: %s", tries, last_exc)
        return None


class MockLLMClient(BaseLLMClient):
    """
    Mock client that returns midpoints within provided bounds, or echoes back a policy update.
    Useful for tests with provider='mock'.
    """

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_payload: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        schema_hint: Optional[Dict[str, str]] = None,
    ) -> Optional[LLMClientResult]:
        contract = user_payload.get("contract", {})
        task = user_payload.get("task", "")

        if task == "propose_next_candidate":
            sut = user_payload.get("sut", {})
            inputs = sut.get("inputs", [])
            cand = {}
            for it in inputs:
                name = it["name"]
                dom = it.get("domain", {})
                if "min" in dom and "max" in dom:
                    cand[name] = (float(dom["min"]) + float(dom["max"])) / 2.0
                else:
                    cand[name] = 0.0
            parsed = {
                "$schema": (contract.get("schema") if contract else "stgem.candidate"),
                "version": (contract.get("version") if contract else "1.0.0"),
                "candidate_inputs": cand,
                "estimated_robustness": 0.5,
                "rationale": "mock midpoint",
            }
        elif task == "analyze_history_and_update_strategy":
            current_policy = user_payload.get("current_policy", {}) or {}
            compat = current_policy.get("compat", {})
            parsed = {
                "$schema": (contract.get("schema") if contract else "stgem.policy_update"),
                "version": (contract.get("version") if contract else "1.0.0"),
                "summary": "mock update: shift mass to boundaries",
                "updated_policy": {
                    "$schema": "stgem.policy",
                    "version": "1.0.0",
                    "policy_id": current_policy.get("policy_id", "mock"),
                    "revision": current_policy.get("revision", 0) + 1,
                    "parent_revision": current_policy.get("revision", 0),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "compat": compat,
                    "discipline": current_policy.get("discipline", {}),
                    "operators": current_policy.get("operators", []),
                    "notes": "mock policy updated",
                },
                "discipline_updates": {},
            }
        else:
            parsed = {"ok": True, "echo": True}

        result = LLMClientResult(
            ok=True,
            parsed=parsed,
            raw_text=json.dumps(parsed),
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            latency_ms=1,
            provider_meta={"provider": "mock", "model": self.model_name},
        )
        return result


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
