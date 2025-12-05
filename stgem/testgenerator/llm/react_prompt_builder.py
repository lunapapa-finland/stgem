"""Generate ReAct-specific prompts for the LLM facade."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple, TYPE_CHECKING

import yaml

from stgem.features import Feature, FeatureVector

if TYPE_CHECKING:  # pragma: no cover
    from stgem.testsuitegenerator.llm.tsg_react import LLM_TestSuiteGenerator_React


@dataclass
class PromptBundle:
    """Light-weight structure grouping prompt text and instructions."""

    prompt: str
    instructions: str
    metadata: Dict[str, Any]


class ReactPromptBuilder:
    """Create Reason+Act and Act-only prompts for ReAct flows."""

    DEFAULT_REASON_INSTRUCTIONS = (
        "Return JSON with key 'Reasoning'. Populate Reasoning.explore (boolean), Reasoning.rationale "
        "(string), Reasoning.parent_node_id (string or null), and Reasoning.parent_node_reason (string)."
    )

    DEFAULT_ACT_INSTRUCTIONS = (
        "Return JSON with key 'Acting'. Acting.candidates must be a list of objects that include "
        "parent_id, input_parameters, and optional comment fields. parent_id should be '{root_parent_id}' "
        "for brand new roots or one of the node ids shown in the history block. All proposals must "
        "stay within bounds and reason fields should describe the tweak."
    )

    def __init__(self, parameters: Dict[str, Any] | None = None) -> None:
        self.parameters = parameters or {}
        self.include_tree_context = bool(self.parameters.get("include_tree_context", False))
        self.include_stl_hints = bool(self.parameters.get("include_stl_hints", False))
        self.reasoner_type = str(self.parameters.get("reasoner", "LLMR")).upper()
        no_of_candidates = int(self.parameters.get("no_of_candidates", 1))
        self.no_of_candidates = no_of_candidates
        self.max_candidates = int(self.parameters.get("max_candidates", no_of_candidates))
        config_dir = Path(__file__).resolve().parent / "config"
        reason_path = Path(
            self.parameters.get("reason_yaml_path")
            or self.parameters.get("yaml_path")
            or config_dir / "react_prompt_reasoning.yaml"
        )
        acting_path = Path(
            self.parameters.get("acting_yaml_path")
            or self.parameters.get("yaml_path")
            or config_dir / "react_prompt_acting.yaml"
        )
        self.reason_templates = self._load_templates(reason_path)
        self.act_templates = self._load_templates(acting_path)
        self.driver: "LLM_TestSuiteGenerator_React" | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def attach_driver(self, driver: "LLM_TestSuiteGenerator_React") -> None:
        self.driver = driver

    def build_reason_prompt(self, context: Dict[str, Any]) -> PromptBundle:
        if self.reasoner_type != "LLMR":
            raise RuntimeError("Reasoning prompt requested for non-LLMR configuration.")

        data = self._template_values(context)
        prompt = self._render_sections(["header", "body", "closing"], data, self.reason_templates)
        feedback_block = self._feedback_block(context)
        if feedback_block:
            prompt = f"{prompt}\n{feedback_block}"
        metadata = {
            "mode": "reason+act",
            "tree_size": context.get("tree_size"),
            "lineage_step": data.get("lineage_step"),
            "anchor_node": data.get("anchor_node_id"),
            "method_id": data.get("method_id"),
        }
        instructions = self.parameters.get("reason_instructions", self.DEFAULT_REASON_INSTRUCTIONS)
        return PromptBundle(prompt=prompt, instructions=instructions, metadata=metadata)

    def build_act_prompt(self, node_context: Dict[str, Any]) -> PromptBundle:
        data = self._act_template_values(node_context)
        prompt = self._render_sections(["header", "body", "closing"], data, self.act_templates)
        feedback_block = self._feedback_block(node_context)
        if feedback_block:
            prompt = f"{prompt}\n{feedback_block}"
        metadata = {
            "mode": "act-only",
            "tree_size": data.get("tree_size"),
            "root_parent_id": data.get("root_parent_id"),
        }
        instructions_template = self.parameters.get("act_instructions", self.DEFAULT_ACT_INSTRUCTIONS)
        instructions = instructions_template.format(root_parent_id=data.get("root_parent_id", "0"))
        return PromptBundle(prompt=prompt, instructions=instructions, metadata=metadata)

    # ------------------------------------------------------------------
    # Template plumbing
    # ------------------------------------------------------------------
    def _load_templates(self, path_value: Path) -> Dict[str, str]:
        try:
            with path_value.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        except FileNotFoundError as exc:  # pragma: no cover - developer error
            raise FileNotFoundError(f"Prompt template '{path_value}' not found.") from exc
        except Exception as exc:  # pragma: no cover - malformed YAML
            raise RuntimeError(f"Failed to parse prompt template '{path_value}'.") from exc
        if not isinstance(data, dict):
            raise ValueError("Prompt template must be a YAML mapping.")
        return data

    def _render_sections(
        self,
        keys: Iterable[str],
        data: Dict[str, Any],
        templates: Dict[str, str],
    ) -> str:
        blocks: list[str] = []
        for key in keys:
            template = templates.get(key) or self._default_section(key)
            if not template:
                continue
            blocks.append(template.format(**data).strip())
        return "\n\n".join(block for block in blocks if block) + "\n"

    def _default_section(self, key: str) -> str | None:
        defaults = {
            "header": (
                "==== ReAct Mission Brief ====\n"
                "Objective: {goal}\n"
                "Robustness target: <= {robustness_threshold}\n"
                "Executions remaining: {remaining_executions}\n"
                "Tree size: {tree_size}\n"
                "Best robustness: {best_robustness}\n\n"
                "Input schema:\n{inputs}\n\n"
                "Output channels:\n{outputs}"
            ),
            "history": "==== Search History ====\n{history_block}",
            "reasoning": (
                "==== Decide Next Action ====\n{lineage_summary}\n\n"
                "{reason_schema}\n\n{enrichment_notes}"
            ),
            "acting": "==== Acting Contract ====\n{acting_schema}",
            "closing": "Return only the JSON response described above.",
            "generator": (
                "==== Exploit Node {node_id} ====\n"
                "Parent: {parent_id}\nLineage step: {lineage_step}\n"
                "Known robustness: {robustness}\n\n"
                "Recorded input:\n{input_snapshot}\n\n"
                "==== Acting Contract ====\n{acting_schema}"
            ),
        }
        return defaults.get(key)

    @staticmethod
    def _feedback_block(context: Dict[str, Any]) -> str:
        feedback = context.get("validation_feedback")
        if not isinstance(feedback, (list, tuple)) or not feedback:
            return ""
        lines: list[str] = []
        for idx, item in enumerate(feedback, start=1):
            message = str(item).strip()
            if message:
                lines.append(f"{idx}. {message}")
        if not lines:
            return ""
        block = "==== Validation Feedback ====\n" + "\n".join(lines)
        fallback_prompt = context.get("fallback_prompt")
        if isinstance(fallback_prompt, str) and fallback_prompt.strip():
            block = f"{block}\n{fallback_prompt.strip()}"
        return block + "\n"

    # ------------------------------------------------------------------
    # Data extraction helpers
    # ------------------------------------------------------------------
    def _template_values(self, context: Dict[str, Any]) -> Dict[str, Any]:
        total_budget, remaining_budget = self._execution_budget(context)
        inputs_desc, input_keys = self._describe_inputs()
        outputs_desc, output_keys = self._describe_outputs()
        history_block = self._history_block(context)
        anchor = self._anchor_node(context)
        method_id = self._method_identifier()
        anchor_node_id = anchor["node_id"] or "none"
        base: Dict[str, Any] = {
            "goal": self._goal_description(),
            "stl_equation": self._stl_equation(),
            "robustness_threshold": self._robustness_threshold(),
            "tree_size": int(context.get("tree_size", 0) or 0),
            "best_robustness": self._format_float(self._best_robustness(context)),
            "inputs": inputs_desc,
            "outputs": outputs_desc,
            "input_keys_string": ", ".join(input_keys) or "inputs",
            "output_keys_string": ", ".join(output_keys) or "outputs",
            "total_executions": total_budget,
            "remaining_executions": remaining_budget,
            "history_block": history_block,
            "lineage_summary": anchor["summary"],
            "lineage_step": anchor["lineage_step"],
            "anchor_node_id": anchor_node_id,
            "enrichment_notes": self._enrichment_notes(),
            "reason_schema": self._reason_schema_description(),
            "acting_schema": self._acting_schema_description(),
            "max_candidates": self.max_candidates,
            "no_of_candidates": self.no_of_candidates,
            "anchor_lineage_step": anchor["lineage_step"],
            "anchor_lineage_chain": anchor.get("lineage_chain", "none"),
            "anchor_robustness": anchor.get("robustness", "unknown"),
            "method_id": method_id,
            "lineage_chain": anchor.get("lineage_chain", "none"),
        }
        focus = self._parent_focus_values(context)
        base.update(focus)
        base["task_description"] = self._format_task(method_id, base)
        return base

    def _act_template_values(self, node_context: Dict[str, Any]) -> Dict[str, Any]:
        base = self._template_values(node_context)
        base["acting_schema"] = self._acting_schema_description(generator_only=True)
        base["root_parent_id"] = node_context.get("root_parent_id", "0")
        method_id = base.get("method_id", "LLMR_EN")
        base["acting_guidance"] = self._format_act_guidance(method_id, base)
        base["task_description"] = self._format_act_task(method_id, base)
        return base

    def _execution_budget(self, context: Dict[str, Any]) -> Tuple[int, int]:
        executed = int(context.get("tree_size", 0) or 0)
        budget = self._max_budget(executed)
        remaining = max(budget - executed, 0)
        return budget, remaining

    def _max_budget(self, executed: int) -> int:
        driver = self.driver
        limit = getattr(driver, "limit", None) if driver else None
        for attr in ("max_executions", "executions", "budget"):
            value = getattr(limit, attr, None) if limit else None
            if isinstance(value, (int, float)):
                return int(value)
        fallback = self.parameters.get("execution_budget")
        if fallback not in (None, ""):
            return max(int(fallback), executed)
        return max(executed, 0)

    def _describe_inputs(self) -> Tuple[str, list[str]]:
        driver = self.driver
        vector = getattr(driver.search_space, "input_vector", None) if driver and driver.search_space else None
        if vector is None:
            return ("Input schema unavailable.", [])
        payload = self._feature_vector_to_payload(vector)
        return (json.dumps(payload, indent=2), list(vector.names))

    def _describe_outputs(self) -> Tuple[str, list[str]]:
        driver = self.driver
        sut = getattr(driver, "sut", None) if driver else None
        vector: FeatureVector | None = None
        if sut is not None:
            try:
                vector = sut.new_ofv()
            except Exception:  # pylint: disable=broad-except
                vector = None
        if isinstance(vector, FeatureVector):
            payload = self._output_vector_payload(vector)
            return (json.dumps(payload, indent=2, ensure_ascii=False), list(vector.names))
        goal = getattr(driver, "goal", None) if driver else None
        if goal is not None:
            return (f"Signals enforced by STL goal:\n{goal}", [])
        return ("Output schema unavailable.", [])

    def _output_vector_payload(self, feature_vector: FeatureVector) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for feature in feature_vector.features:
            name = getattr(feature, "name", getattr(feature, "_name", "output"))
            entry: Dict[str, Any] = {"type": feature.__class__.__name__}
            min_value = getattr(feature, "_min_value", None)
            max_value = getattr(feature, "_max_value", None)
            if min_value is not None:
                entry["min"] = min_value
            if max_value is not None:
                entry["max"] = max_value
            payload[name] = entry
        return payload

    def _goal_description(self) -> str:
        driver = self.driver
        if driver is None or getattr(driver, "goal", None) is None:
            return "Minimize STL robustness to achieve falsification."
        return str(driver.goal)

    def _stl_equation(self) -> str:
        goal = getattr(self.driver, "goal", None)
        if goal is None:
            return "N/A"
        for attr in ("specification", "formula", "stl"):
            value = getattr(goal, attr, None)
            if isinstance(value, str) and value.strip():
                return value
        return str(goal)

    def _robustness_threshold(self) -> str:
        driver = self.driver
        value = getattr(driver, "robustness_threshold", None) if driver else None
        if value is None:
            value = self.parameters.get("robustness_threshold", 0.0)
        return self._format_float(value)

    def _best_robustness(self, context: Dict[str, Any]) -> Any:
        for key in ("lowest_robustness", "best_robustness"):
            if key in context and context[key] is not None:
                return context[key]
        driver = self.driver
        return getattr(driver, "best_robustness", None) if driver else None

    def _history_block(self, context: Dict[str, Any]) -> str:
        nodes_index = context.get("nodes_index") or {}
        if not nodes_index:
            return "No executions yet."
        lines: list[str] = []
        for node_id, payload in sorted(nodes_index.items(), key=lambda item: self._history_sort_key(item[1])):
            parent_id = payload.get("parent_id")
            result = payload.get("result") or {}
            lineage_step = result.get("lineage_step") or payload.get("lineage_step")
            robustness = self._format_float(result.get("robustness"))
            head = f"Node {node_id}"
            if parent_id:
                head += f" <- {parent_id}"
            head += f" | ρ={robustness}"
            if self.include_tree_context and lineage_step is not None:
                head += f", lineage_step={lineage_step}"
            if self.include_stl_hints:
                hint = self._summarize_hint(result.get("stl_hint"))
                if hint:
                    head += f", hint={hint}"
            lines.append(head)
            sample = self._summarize_input(payload.get("input"))
            if sample:
                lines.append(f"    inputs: {sample}")
        return "\n".join(lines)

    def _history_sort_key(self, payload: Dict[str, Any]) -> Tuple[int, str]:
        result = payload.get("result") or {}
        step = result.get("step")
        try:
            return (int(step), str(payload.get("node_id", "")))
        except (TypeError, ValueError):
            return (0, str(payload.get("node_id", "")))

    def _summarize_input(self, raw: Any) -> str:
        if raw is None:
            return ""
        try:
            return json.dumps(raw, ensure_ascii=False)
        except TypeError:
            return str(raw)

    def _summarize_hint(self, hint: Any) -> str | None:
        if not hint:
            return None
        if isinstance(hint, dict):
            source = hint.get("llm_exposing") if isinstance(hint.get("llm_exposing"), dict) else hint
            if not isinstance(source, dict):
                return str(source)
            return self._hint_dict_to_string(source)
        return str(hint)

    def _hint_dict_to_string(self, data: Dict[str, Any]) -> str:
        if not data:
            return ""
        sanitized = {key: self._hint_value(value) for key, value in data.items()}
        try:
            return json.dumps(sanitized)
        except TypeError:
            return ", ".join(f"{key}={sanitized[key]}" for key in sanitized)

    @staticmethod
    def _hint_value(value: Any) -> Any:
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        try:
            return float(value)
        except (TypeError, ValueError):
            return str(value)

    def _anchor_node(self, context: Dict[str, Any]) -> Dict[str, Any]:
        nodes_index = context.get("nodes_index") or {}
        node_id = context.get("promising_node_id")
        if node_id is None or node_id not in nodes_index:
            return {
                "node_id": None,
                "lineage_step": 0,
                "summary": "No exploitation anchor yet; Reasoning may explore to create one.",
                "lineage_chain": "none",
                "robustness": "unknown",
            }
        payload = nodes_index[node_id] or {}
        result = payload.get("result") or {}
        lineage_step = result.get("lineage_step") or payload.get("lineage_step") or 0
        robustness = self._format_float(result.get("robustness"))
        lineage_chain = self._build_lineage_chain(node_id, nodes_index)
        summary = f"Candidate node {node_id} (lineage_step={lineage_step}, ρ={robustness})."
        if self.include_stl_hints:
            hint = self._summarize_hint(result.get("stl_hint"))
            if hint:
                summary += f" STL hint: {hint}."
        return {
            "node_id": node_id,
            "lineage_step": lineage_step,
            "summary": summary,
            "lineage_chain": lineage_chain,
            "robustness": robustness,
        }

    def _build_lineage_chain(self, node_id: str, nodes_index: Dict[str, Any]) -> str:
        chain: list[str] = []
        current_id: str | None = node_id
        while current_id:
            chain.append(current_id)
            payload = nodes_index.get(current_id) or {}
            current_id = payload.get("parent_id")
        if not chain:
            return "none"
        return " -> ".join(reversed(chain))

    def _parent_focus_values(self, context: Mapping[str, Any]) -> Dict[str, Any]:
        root_parent = str(context.get("root_parent_id", "0"))
        suggestions = self._normalize_parent_suggestions(context.get("parent_node_suggestions"))
        if not suggestions:
            fallback = f"No parent guidance provided; use parent_id '{root_parent}' to start a new lineage."
            return {
                "parent_focus_block": fallback,
                "parent_focus_summary": fallback,
                "primary_parent_id": root_parent,
                "primary_parent_reason": "No parent guidance provided.",
            }
        selected = self._select_parent_focus(suggestions)
        lines: list[str] = []
        for idx, entry in enumerate(selected, start=1):
            lines.append(self._format_parent_focus_entry(entry, idx, root_parent))
        primary = selected[0]
        primary_id = primary.get("node_id")
        if primary_id in (None, "", 0):
            primary_id = root_parent
        else:
            primary_id = str(primary_id)
        reason = primary.get("reason") or "Reasoner recommended this node."
        return {
            "parent_focus_block": "\n".join(lines),
            "parent_focus_summary": lines[0],
            "primary_parent_id": primary_id,
            "primary_parent_reason": reason,
        }

    def _normalize_parent_suggestions(self, payload: Any) -> List[Dict[str, Any]]:
        if isinstance(payload, Mapping):
            return [{key: value for key, value in payload.items()}]
        if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            normalized: List[Dict[str, Any]] = []
            for entry in payload:
                if isinstance(entry, Mapping):
                    normalized.append({key: value for key, value in entry.items()})
            return normalized
        return []

    def _select_parent_focus(self, suggestions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not suggestions:
            return []
        limit = 2 if self.include_stl_hints else 1
        return suggestions[:limit]

    def _format_parent_focus_entry(self, entry: Mapping[str, Any], index: int, root_parent_id: str) -> str:
        node_id = entry.get("node_id")
        if node_id in (None, "", 0):
            node_id = root_parent_id
        node_token = str(node_id)
        label = entry.get("label") or f"node_{node_token}"
        reason = str(entry.get("reason") or "Reasoner recommended this node.").strip()
        if reason and not reason.endswith("."):
            reason = f"{reason}."
        metrics: list[str] = []
        robustness = entry.get("robustness")
        if robustness is not None:
            metrics.append(f"ρ={self._format_float(robustness)}")
        lineage_step = entry.get("lineage_step")
        if isinstance(lineage_step, (int, float)):
            metrics.append(f"lineage_step={int(lineage_step)}")
        lineage_chain = entry.get("lineage_chain")
        if isinstance(lineage_chain, str) and lineage_chain.strip():
            metrics.append(f"path={lineage_chain.strip()}")
        if self.include_stl_hints:
            coverage = entry.get("near_critical_fraction_of_horizon")
            coverage_value = self._coerce_fraction(coverage)
            if coverage_value is not None:
                metrics.append(f"near-critical≈{coverage_value * 100:.1f}%")
            hint_summary = entry.get("stl_hint_summary") or entry.get("hint")
            hint_text = self._summarize_hint(hint_summary)
            if hint_text:
                metrics.append(f"hint={hint_text}")
        metric_block = f" [{' | '.join(metrics)}]" if metrics else ""
        return f"{index}. Focus node {node_token} ({label}){metric_block} — {reason}"

    @staticmethod
    def _coerce_fraction(value: Any) -> float | None:
        if value in (None, ""):
            return None
        try:
            fraction = float(value)
        except (TypeError, ValueError):
            return None
        if fraction < 0:
            return 0.0
        if fraction > 1:
            return 1.0
        return fraction

    def _enrichment_notes(self) -> str:
        if self.include_tree_context or self.include_stl_hints:
            return "Add-on mode: history includes lineage depth and STL hints."
        return "Base mode: history lists only node id, parent id, inputs, and robustness."

    def _reason_schema_description(self) -> str:
        return (
            "Reasoning schema → explore:boolean, rationale:string, parent_node_id:string|null, "
            "parent_node_reason:string|null. Set parent_node_id to null when exploring; when "
            "exploiting, copy the target node id and explain why it should be refined."
        )

    def _acting_schema_description(self, generator_only: bool = False) -> str:
        prefix = "Generator schema" if generator_only else "Acting schema"
        return (
            f"{prefix} → up to {self.max_candidates} entries with fields parent_id, "
            "input_parameters, comment. parent_id must match the refined node and values must "
            "stay within bounds."
        )

    def _format_float(self, value: Any) -> str:
        if value is None:
            return "unknown"
        try:
            return f"{float(value):.6g}"
        except (TypeError, ValueError):
            return str(value)

    def _feature_vector_to_payload(self, feature_vector: FeatureVector) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for feature in feature_vector.features:
            name = getattr(feature, "name", getattr(feature, "_name", "feature"))
            payload[name] = self._feature_payload(feature)
        return payload

    def _feature_payload(self, feature: Feature) -> Dict[str, Any]:
        info: Dict[str, Any] = {"type": feature.__class__.__name__}
        try:
            dimension = feature.dimension  # type: ignore[attr-defined]
        except Exception:  # pylint: disable=broad-except
            dimension = None
        if isinstance(dimension, (int, float)):
            info["dimension"] = int(dimension)
        rng = getattr(feature, "range", None)
        if callable(rng):
            try:
                rng = rng()
            except Exception:  # pylint: disable=broad-except
                rng = None
        if rng not in (None, ""):
            info["range"] = rng
        for attr, label in (
            ("_min_value", "min"),
            ("_max_value", "max"),
            ("_N_control_points", "control_points"),
            ("_piece_durations", "piece_durations"),
            ("_sampling_period", "sampling_period"),
            # ("_clip", "clip"),
            # ("_round_duration", "round_duration"),
        ):
            value = getattr(feature, attr, None)
            if value not in (None, []):
                info[label] = value
        value = getattr(feature, "_value", None)
        if value is not None:
            info["default"] = value
        if isinstance(feature, FeatureVector):
            info["children"] = self._feature_vector_to_payload(feature)
        return info

    def _method_identifier(self) -> str:
        if self.driver is not None:
            params = getattr(self.driver, "react_parameters", {})
            method_id = params.get("method_id")
            if method_id:
                return str(method_id)
        override = self.parameters.get("method_id")
        if override:
            return str(override)
        return "LLMR_EN"

    def _format_task(self, method_id: str, data: Dict[str, Any]) -> str:
        key = self._task_key(method_id)
        template = self.reason_templates.get(key)
        if not template:
            raise ValueError(f"Missing task template '{key}' for method {method_id}.")
        return template.format(**data)

    def _format_act_guidance(self, method_id: str, data: Dict[str, Any]) -> str:
        key = self._act_guidance_key(method_id)
        template = self.act_templates.get(key)
        if not template:
            raise ValueError(f"Missing acting guidance template '{key}' for method {method_id}.")
        return template.format(**data)

    def _format_act_task(self, method_id: str, data: Dict[str, Any]) -> str:
        key = self._act_task_key(method_id)
        template = self.act_templates.get(key)
        if not template:
            raise ValueError(f"Missing acting task template '{key}' for method {method_id}.")
        return template.format(**data)

    def _task_key(self, method_id: str) -> str:
        mapping = {
            "RAND": "task_rand",
            "LLMR_BASE": "task_llmr_base",
            "LLMR_EN": "task_llmr_en",
        }
        return mapping.get(method_id.upper(), "task_llmr_base")

    def _act_guidance_key(self, method_id: str) -> str:
        mapping = {
            "LLMR_BASE": "guidance_llmr_base",
            "LLMR_EN": "guidance_llmr_en",
            "CTRLR_BASE": "guidance_ctrlr_base",
            "CTRLR_EN": "guidance_ctrlr_en",
        }
        return mapping.get(method_id.upper(), "guidance_llmr_base")

    def _act_task_key(self, method_id: str) -> str:
        mapping = {
            "LLMR_BASE": "task_llmr_base",
            "LLMR_EN": "task_llmr_en",
            "CTRLR_BASE": "task_ctrlr_base",
            "CTRLR_EN": "task_ctrlr_en",
        }
        return mapping.get(method_id.upper(), "task_llmr_base")
