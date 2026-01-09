"""Generate ReAct-specific prompts for the LLM facade."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple, TYPE_CHECKING

import yaml

from stgem.features import Feature, FeatureVector
from stgem.testsuitegenerator.llm.react_types import format_react_step_label, parse_react_step_id
from .react_prompt_schemas import acting_schema_json, reasoning_schema_json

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

    NODE_ID_PATTERN = re.compile(r"(?:react_)?step_(\d+)(?:_(\d+))?", re.IGNORECASE)

    DEFAULT_REASON_INSTRUCTIONS = (
        "Return JSON followed by the requested schema; Always be aware of stagnation when you act as a reasoner; Capture the entire evaluated history to make your decision."
    )

    DEFAULT_ACT_INSTRUCTIONS = (
        "Return JSON followed by the requested schema; Always think the pattern before you exploit the lineage chain and propose candidate inputs based on the pattern; "
    )

    def __init__(self, parameters: Dict[str, Any] | None = None) -> None:
        self.parameters = parameters or {}
        self.include_tree_context = bool(self.parameters.get("include_tree_context", False))
        self.include_stl_hints = bool(self.parameters.get("include_stl_hints", False))
        self.reasoner_type = str(self.parameters.get("reasoner", "LLMR")).upper()
        no_of_candidates = int(self.parameters.get("no_of_candidates", 1))
        self.no_of_candidates = max(no_of_candidates, 1)
        self.max_candidates = int(self.parameters.get("max_candidates", self.no_of_candidates))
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
        self._last_input_schema: Dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def attach_driver(self, driver: "LLM_TestSuiteGenerator_React") -> None:
        self.driver = driver

    def build_reason_prompt(self, context: Dict[str, Any]) -> PromptBundle:
        if self.reasoner_type != "LLMR":
            raise RuntimeError("Reasoning prompt requested for non-LLMR configuration.")

        data = self._reason_template_values(context)
        prompt = self._render_sections(["header", "body", "closing"], data, self.reason_templates)
        feedback_block = self._feedback_block(context)
        if feedback_block:
            prompt = f"{prompt}\n{feedback_block}"
        metadata = {
            "mode": "reason+act",
            "tree_size": data.get("tree_size"),
            "lineage_chain_path": data.get("lineage_chain_path"),
            "best_robustness": data.get("best_robustness"),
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
            "lineage_chain_path": data.get("lineage_chain_path"),
        }
        instructions = self.parameters.get("act_instructions", self.DEFAULT_ACT_INSTRUCTIONS)
        return PromptBundle(prompt=prompt, instructions=instructions, metadata=metadata)

    def last_input_schema(self) -> Dict[str, Any] | None:
        """Return the most recent input schema snapshot used in prompts."""

        if self._last_input_schema is None:
            return None
        return copy.deepcopy(self._last_input_schema)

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
            template = templates.get(key)
            if not template:
                continue
            blocks.append(template.format(**data).strip())
        return "\n\n".join(block for block in blocks if block) + "\n"

    @staticmethod
    def _feedback_block(context: Dict[str, Any]) -> str:
        # feedback = context.get("validation_feedback")
        # if not isinstance(feedback, (list, tuple)) or not feedback:
        #     return ""
        # lines: list[str] = []
        # for idx, item in enumerate(feedback, start=1):
        #     message = str(item).strip()
        #     if message:
        #         lines.append(f"{idx}. {message}")
        # if not lines:
        #     return ""
        # block = "==== Validation Feedback ====\n" + "\n".join(lines)
        # fallback_prompt = context.get("fallback_prompt")
        # if isinstance(fallback_prompt, str) and fallback_prompt.strip():
        #     block = f"{block}\n{fallback_prompt.strip()}"
        # return block + "\n"
        return "\n"

    # ------------------------------------------------------------------
    # Data extraction helpers
    # ------------------------------------------------------------------
    def _reason_template_values(self, context: Dict[str, Any]) -> Dict[str, Any]:
        total_budget, remaining_budget = self._execution_budget(context)
        inputs_desc, _, input_schema = self._describe_inputs()
        outputs_desc, _ = self._describe_outputs()
        history_block = self._history_block(context)
        history_summary = self._history_summary_block(context)
        lineage_chain_path = self._lineage_chain_path(context)
        data: Dict[str, Any] = {
            "goal": self._goal_description(),
            "threshold": self._robustness_threshold(),
            "inputs": inputs_desc,
            "outputs": outputs_desc,
            "history_block": history_block,
            "sum_of_history": history_summary,
            "tree_size": int(context.get("tree_size", 0) or 0),
            "best_robustness": self._format_float(self._best_robustness(context)),
            "total_executions": total_budget,
            "remaining_executions": remaining_budget,
            "variable_explanation": self._variable_explanation_text(self.reason_templates),
            "reasoning_response_schema": self._reason_schema_description(),
            "lineage_chain_path": lineage_chain_path,
        }
        return data

    def _act_template_values(self, context: Dict[str, Any]) -> Dict[str, Any]:
        base = self._reason_template_values(context)
        input_schema = self._last_input_schema
        lineage_options = self._lineage_options(context)
        reward_path = lineage_options.get("reward", {}).get("path", self._lineage_chain_path(context))
        depth_weight = self._format_float(self._surrogate_weight(context, "depth_weight"))
        time_weight = self._format_float(self._surrogate_weight(context, "time_weight"))
        explanation_data = {"depth_weight": depth_weight, "time_weight": time_weight}
        base.update(
            {
                "lineage_chain_block": self._lineage_chain_block(context),
                "lineage_chain_reasoning_block": self._lineage_chain_reasoning_block(context),
                "steps_detailed_info_block_for_lineage_chain": self._steps_detailed_info_block_for_lineage_chain(context),
                "all_evaluated_candidates_pool_block": self._all_evaluated_candidates_pool_block(context),
                "lineage_chain_path": reward_path,
                "reward_lineage_chain_path": reward_path,
                "min_robustness_lineage_chain_path": lineage_options.get("min_robustness", {}).get("path", "<root>"),
                "max_coverage_lineage_chain_path": lineage_options.get("max_coverage", {}).get("path", "<root>"),
                "variable_explanation": self._variable_explanation_text(self.act_templates, explanation_data),
                "acting_response_schema": self._acting_schema_description(
                    generator_only=False,
                    input_schema=input_schema,
                ),
                "no_of_candidates": self.no_of_candidates,
                "root_parent_id": context.get("root_parent_id"),
                "depth_weight": depth_weight,
                "time_weight": time_weight,
            }
        )
        return base

    def _all_evaluated_candidates_pool_block(self, context: Mapping[str, Any]) -> str:
        nodes_index = context.get("nodes_index") or {}
        if not nodes_index:
            return "No evaluated candidates yet."
        seen_signatures: set[str] = set()
        entries: list[str] = []
        for node_id in self._sorted_node_ids(nodes_index):
            payload = nodes_index.get(node_id)
            if not isinstance(payload, Mapping):
                continue
            signature = self._candidate_signature(payload.get("input"))
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            entry = self._format_candidate_pool_entry(node_id, payload)
            if entry:
                entries.append(entry)
        if not entries:
            return "No evaluated candidates yet."
        return "\n\n".join(entries)

    def _variable_explanation_text(self, templates: Mapping[str, Any], data: Mapping[str, Any] | None = None) -> str:
        key = "variable_explanation_en" if self.include_stl_hints else "variable_explanation_base"
        template = templates.get(key)
        if not isinstance(template, str):
            return ""
        if data:
            return template.strip().format(**data)
        return template.strip()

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

    def _describe_inputs(self) -> Tuple[str, list[str], Dict[str, Any] | None]:
        driver = self.driver
        vector = getattr(driver.search_space, "input_vector", None) if driver and driver.search_space else None
        if vector is None:
            return ("Input schema unavailable.", [], None)
        payload = self._feature_vector_to_payload(vector)
        self._last_input_schema = payload
        return (json.dumps(payload, indent=2), list(vector.names), payload)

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
        entries: list[str] = []
        for node_id in self._sorted_node_ids(nodes_index):
            payload = nodes_index.get(node_id)
            if isinstance(payload, Mapping):
                entries.append(self._format_history_entry(node_id, payload, self.include_stl_hints))
        return "\n\n".join(entries) if entries else "No executions yet."

    def _history_summary_block(self, context: Mapping[str, Any]) -> str:
        summary = context.get("history_summary")
        if not isinstance(summary, Mapping):
            return "No condensed summary available yet."
        lines: list[str] = []
        lowest = summary.get("lowest_robustness_step")
        surrogate = summary.get("best_surrogate_score_step")
        if isinstance(lowest, Mapping):
            lines.append(self._format_history_summary_entry(lowest, "Lowest robustness so far"))
        else:
            lines.append("No robustness-focused summary is available yet.")
        if isinstance(surrogate, Mapping):
            lines.append(self._format_history_summary_entry(surrogate, "Lowest surrogate score so far"))
        else:
            lines.append("No surrogate-score statistics are available yet.")
        return "\n".join(lines)

    def _lineage_chain_block(self, context: Mapping[str, Any]) -> str:
        nodes_index = context.get("nodes_index") or {}
        path = self._resolve_lineage_path(context)
        if not path or not nodes_index:
            return "Lineage chain unavailable; default to root ReAct Loop Step."
        entries: list[str] = []
        for node_id in path:
            payload = nodes_index.get(node_id)
            if isinstance(payload, Mapping):
                entries.append(self._format_history_entry(node_id, payload, self.include_stl_hints))
        return "\n\n".join(entries) if entries else "Lineage chain unavailable; default to root ReAct Loop Step."

    def _lineage_chain_reasoning_block(self, context: Mapping[str, Any]) -> str:
        decision = context.get("reasoner_decision")
        lines: list[str] = []
        rationale: str | None = None
        if isinstance(decision, Mapping):
            explore = decision.get("explore")
            generator = decision.get("generator_type") or decision.get("arm_label")
            mode = "exploration" if explore else "exploitation"
            descriptor = generator or "<unknown arm>"
            lines.append(f"Decision: {mode} via {descriptor}.")
            rationale = decision.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            rationale = context.get("reasoner_rationale")
        # if isinstance(rationale, str) and rationale.strip():
            # lines.append(f"Rationale: {rationale.strip()}")
            lines.append("")
        options = self._lineage_options(context)
        variant = str(context.get("controller_variant") or "").upper()
        slot_order = ("surrogate",) if variant == "CTRLR_EN" else ("reward", "min_robustness", "max_coverage")
        slot_lines: list[str] = []
        for slot in slot_order:
            option = options.get(slot)
            if not option:
                continue
            reason_text = option.get("reason") or "No rationale supplied."
            slot_lines.append(
                f"- {option.get('title', slot.title())}: {option.get('path', '<root>')} - {reason_text}"
            )
        if slot_lines:
            lines.append("Exploitation options prepared for the generator:")
            lines.extend(slot_lines)
        return "\n".join(lines) + "\n" if lines else "Reasoner decision unavailable.\n"

    def _lineage_chain_path(self, context: Mapping[str, Any]) -> str:
        path = self._resolve_lineage_path(context)
        if not path:
            return "<root>"
        labels = [format_react_step_label(parse_react_step_id(token)) for token in path]
        return " -> ".join(labels)

    def _lineage_options(self, context: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
        nodes_index = context.get("nodes_index") or {}
        suggestions = context.get("step_suggestions") if isinstance(context.get("step_suggestions"), Sequence) else []
        summary = context.get("history_summary") if isinstance(context.get("history_summary"), Mapping) else None
        titles = self._slot_titles()
        options: Dict[str, Dict[str, Any]] = {}
        variant = str(context.get("controller_variant") or "").upper()
        if variant == "CTRLR_EN":
            slot_order = ("surrogate",)
        else:
            slot_order = ("reward", "min_robustness", "max_coverage")
        for slot in slot_order:
            entry = self._find_slot_entry(slot, suggestions)
            if entry is None:
                entry = self._summary_slot_entry(slot, summary)
            options[slot] = self._option_from_entry(slot, entry, nodes_index, titles)
        return options

    @staticmethod
    def _slot_titles() -> Dict[str, str]:
        return {
            "reward": "Dynamic reward lineage",
            "min_robustness": "Lowest robustness lineage",
            "max_coverage": "Widest near-critical coverage lineage",
            "surrogate": "Lowest surrogate score lineage",
        }

    def _find_slot_entry(self, slot: str, suggestions: Sequence[Mapping[str, Any]] | None) -> Mapping[str, Any] | None:
        if not isinstance(suggestions, Sequence):
            return None
        for entry in suggestions:
            if not isinstance(entry, Mapping):
                continue
            selection_slot = entry.get("selection_slot")
            if isinstance(selection_slot, str) and selection_slot == slot:
                return entry
        return None

    def _summary_slot_entry(self, slot: str, summary: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
        if not isinstance(summary, Mapping):
            return None
        if slot == "min_robustness":
            entry = summary.get("lowest_robustness_step")
        elif slot == "surrogate":
            entry = summary.get("best_surrogate_score_step")
        elif slot == "max_coverage":
            entry = summary.get("widest_near_critical_fraction_step")
        else:
            entry = summary.get("lowest_robustness_step") or summary.get("best_surrogate_score_step")
        return entry if isinstance(entry, Mapping) else None

    def _option_from_entry(
        self,
        slot: str,
        entry: Mapping[str, Any] | None,
        nodes_index: Mapping[str, Any],
        titles: Mapping[str, str],
    ) -> Dict[str, Any]:
        if isinstance(entry, Mapping):
            labels = self._lineage_labels_for_entry(entry, nodes_index)
            step_id = parse_react_step_id(entry.get("step_id") or entry.get("parent_step_id"))
            reason = (entry.get("reason") or "").strip()
        else:
            labels = []
            step_id = None
            reason = ""
        if not labels and step_id is not None:
            labels = [format_react_step_label(step_id)]
        path = " -> ".join(labels) if labels else "<root>"
        default_reasons = {
            "reward": "Dynamic reward focus(Balance Robustness and Coverage)",
            "min_robustness": "Historical minimum robustness",
            "max_coverage": "Historical widest near-critical coverage",
            "surrogate": "Historical minimum surrogate score",
        }
        if not reason:
            reason = default_reasons.get(slot, "No rationale available")
        return {
            "title": titles.get(slot, slot.title()),
            "path": path,
            "reason": reason,
            "step_id": step_id,
            "selection_slot": slot,
        }

    def _format_lineage_path_from_entry(
        self,
        entry: Mapping[str, Any],
        nodes_index: Mapping[str, Any] | None,
    ) -> str:
        labels = self._lineage_labels_for_entry(entry, nodes_index)
        if labels:
            return " -> ".join(labels)
        step_id = parse_react_step_id(entry.get("step_id") or entry.get("parent_step_id"))
        return format_react_step_label(step_id)

    def _lineage_labels_for_entry(
        self,
        entry: Mapping[str, Any],
        nodes_index: Mapping[str, Any] | None,
    ) -> list[str]:
        tokens: list[str] = []
        path = entry.get("lineage_path")
        if isinstance(path, Sequence) and path:
            tokens = [str(token) for token in path if token not in (None, "")]
        elif isinstance(nodes_index, Mapping):
            tail_id = parse_react_step_id(entry.get("step_id") or entry.get("parent_step_id"))
            reconstructed = self._lineage_path_from_nodes(nodes_index, tail_id)
            tokens = reconstructed if reconstructed else tokens
        if not tokens:
            chain = entry.get("lineage_chain")
            if isinstance(chain, str) and chain.strip():
                tokens = [token.strip() for token in chain.split("->") if token.strip()]
        labels: list[str] = []
        for token in tokens:
            step_id = parse_react_step_id(token)
            if step_id is None:
                continue
            labels.append(format_react_step_label(step_id))
        return labels

    def _lineage_path_from_nodes(
        self,
        nodes_index: Mapping[str, Any],
        target_step_id: int | None,
    ) -> list[str]:
        if target_step_id is None or not isinstance(nodes_index, Mapping):
            return []
        path: list[str] = []
        current = str(target_step_id)
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            path.append(current)
            payload = nodes_index.get(current)
            if not isinstance(payload, Mapping):
                break
            parent_id = payload.get("parent_step_id")
            if parent_id in (None, "", 0, "0"):
                break
            current = str(parent_id)
        return list(reversed(path))

    def _resolve_lineage_path(self, context: Mapping[str, Any]) -> list[str]:
        provided = context.get("target_lineage_path")
        if isinstance(provided, Sequence) and provided:
            return [str(entry) for entry in provided if entry not in (None, "")]
        chain = context.get("lineage_chain")
        if isinstance(chain, str) and chain.strip():
            tokens = [token.strip() for token in chain.split("->") if token.strip()]
            if tokens:
                return tokens
        target = (
            context.get("target_step_id")
            or context.get("target_parent_id")
            or context.get("step_id")
            or context.get("parent_step_id")
        )
        if target in (None, "", "0"):
            return []
        nodes_index = context.get("nodes_index") or {}
        path: list[str] = []
        current = str(target)
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            payload = nodes_index.get(current)
            if not isinstance(payload, Mapping):
                break
            path.append(current)
            parent_id = payload.get("parent_step_id")
            if parent_id in (None, "", "0"):
                break
            current = str(parent_id)
        return list(reversed(path))

    @staticmethod
    def _sorted_node_ids(nodes_index: Mapping[str, Any]) -> list[str]:
        pattern = ReactPromptBuilder.NODE_ID_PATTERN

        def key_fn(node_id: Any) -> Tuple[int, int, str]:
            token = str(node_id)
            match = pattern.search(token)
            if match:
                step = int(match.group(1))
                variant = int(match.group(2) or 1)
                return (step, variant, token)
            digits = re.findall(r"\d+", token)
            if digits:
                return (int(digits[0]), 0, token)
            return (1_000_000, 0, token)

        return sorted(nodes_index.keys(), key=key_fn)

    def _format_history_entry(
        self,
        node_id: str,
        payload: Mapping[str, Any],
        include_hints: bool,
    ) -> str:
        display_step = format_react_step_label(parse_react_step_id(node_id))
        parent_id = payload.get("parent_step_id")
        parent_step = format_react_step_label(parse_react_step_id(parent_id))
        result = payload.get("result") or {}
        lines = [
            f"\n ReAct Loop Step: {display_step} (parent step: {parent_step})",
            f" Inputs: {self._format_inputs_preview(payload.get('input'))}",
            f" ρ = {self._format_float(result.get('robustness'))}",
        ]
        proposal_comment = payload.get("proposal_comment") or payload.get("comment")
        if not proposal_comment and isinstance(result, Mapping):
            comment_value = result.get("comment")
            proposal_comment = comment_value if isinstance(comment_value, str) else None
        if proposal_comment:
            lines.append(f" Comment: {proposal_comment}")
        if include_hints:
            hint_lines = self._format_hint_lines(result.get("stl_hint"))
            if hint_lines:
                lines.extend(hint_lines)
        return "\n".join(lines)

    def _format_inputs_preview(self, inputs: Any) -> str:
        if inputs in (None, ""):
            return "<none>"
        normalized = self._json_safe(inputs)
        try:
            return json.dumps(normalized, ensure_ascii=False)
        except TypeError:
            return str(normalized)

    def _format_hint_lines(self, hint: Any) -> list[str]:
        if not isinstance(hint, Mapping):
            return []
        exposing = hint.get("llm_exposing")
        if not isinstance(exposing, Mapping):
            exposing = hint
        if not isinstance(exposing, Mapping):
            return []
        value_map = {
            # "robustness": exposing.get("robustness"),
            "surrogate_score": exposing.get("surrogate_score"),
            "depth_score": exposing.get("depth_score"),
            "time_score": exposing.get("time_score"),
            "min_robustness_score": exposing.get("min_robustness_score"),
            "peak_time_score": exposing.get("peak_time_score"),
        }
        lines = ["  Extra STL evaluation metrics"]
        for key, value in value_map.items():
            if value in (None, ""):
                continue
            if isinstance(value, (int, float)):
                display = self._format_float(value)
            else:
                display = str(value)
            lines.append(f"    - {key}: {display}")
        return lines if len(lines) > 1 else []

    def _steps_detailed_info_block_for_lineage_chain(self, context: Mapping[str, Any]) -> str:
        nodes_index = context.get("nodes_index") or {}
        path = self._resolve_lineage_path(context)
        if not path or not nodes_index:
            return "Lineage chain unavailable; default to root ReAct Loop Step."
        entries: list[str] = []
        entries.append('\n')
        for node_id in path:
            payload = nodes_index.get(node_id)
            if not isinstance(payload, Mapping):
                continue
            detail = self._format_lineage_step_detail(node_id, payload)
            if detail:
                entries.append(detail)
        if not entries:
            return "Lineage chain unavailable; default to root ReAct Loop Step."
        return "\n\n".join(entries)

    def _format_lineage_step_detail(self, node_id: str, payload: Mapping[str, Any]) -> str:
        result = payload.get("result") if isinstance(payload.get("result"), Mapping) else {}
        display_step = format_react_step_label(parse_react_step_id(node_id))
        parent_id = payload.get("parent_step_id")
        parent_step = format_react_step_label(parse_react_step_id(parent_id))
        lines = [
            f"ReAct Loop Step {display_step} (parent: {parent_step})",
            f"  Inputs: {self._format_inputs_preview(payload.get('input'))}",
            f"  ρ = {self._format_float(self._coalesce(result.get('robustness'), payload.get('robustness')))}",
        ]
        # hint_summary = self._hint_metrics(result)
        # surrogate_score = hint_summary.get("surrogate_score")
        # if surrogate_score is not None:
        #     lines.append(f"  surrogate_score = {self._format_float(surrogate_score)}")
        # depth_score = hint_summary.get("depth_score")
        # if depth_score is not None:
        #     lines.append(f"  depth_score = {self._format_float(depth_score)}")
        # time_score = hint_summary.get("time_score")
        # if time_score is not None:
        #     lines.append(f"  time_score = {self._format_float(time_score)}")
        comment = payload.get("proposal_comment") or payload.get("comment")
        if not comment and isinstance(result, Mapping):
            raw_comment = result.get("comment")
            comment = raw_comment if isinstance(raw_comment, str) else None
        # if comment:
        #     lines.append(f"  Comment: {comment}")
        hint_lines = self._format_hint_lines(result.get("stl_hint")) if isinstance(result, Mapping) else []
        if hint_lines:
            # Align hint indentation with the surrounding block.
            adjusted = [hint_lines[0]]
            adjusted.extend(f"  {line}" for line in hint_lines[1:])
            lines.extend(adjusted)
        return "\n".join(lines)

    def _hint_metrics(self, result: Mapping[str, Any] | None) -> Dict[str, Any]:
        if not isinstance(result, Mapping):
            return {}
        hint = result.get("stl_hint")
        if not isinstance(hint, Mapping):
            return {}
        exposing = hint.get("llm_exposing")
        if not isinstance(exposing, Mapping):
            return {}
        metrics = {
            "surrogate_score": exposing.get("surrogate_score"),
            "depth_score": exposing.get("depth_score"),
            "time_score": exposing.get("time_score"),
        }
        return {key: value for key, value in metrics.items() if value is not None}

    def _format_candidate_pool_entry(self, node_id: str, payload: Mapping[str, Any]) -> str:
        result = payload.get("result") if isinstance(payload.get("result"), Mapping) else {}
        robustness = self._format_float(self._coalesce(result.get("robustness"), payload.get("robustness")))
        preview = self._format_inputs_preview(payload.get("input"))
        comment = payload.get("proposal_comment") or payload.get("comment")
        if not comment and isinstance(result, Mapping):
            raw_comment = result.get("comment")
            comment = raw_comment if isinstance(raw_comment, str) else None
        lines = [
            f"Inputs: {preview}",
            f"ρ = {robustness}",
        ]
        # if comment:
        #     lines.append(f"Comment: {comment}")
        return "\n".join(lines)

    def _candidate_signature(self, input_payload: Any) -> str:
        normalized = self._json_safe(input_payload)
        try:
            return json.dumps(normalized, sort_keys=True, ensure_ascii=False)
        except TypeError:
            return repr(normalized)

    def _coalesce(self, primary: Any, fallback: Any) -> Any:
        return primary if primary not in (None, "") else fallback

    def _surrogate_weight(self, context: Mapping[str, Any], key: str) -> Any:
        value = context.get(key)
        if value is None:
            driver = self.driver
            params = getattr(driver, "react_parameters", {}) if driver else {}
            if isinstance(params, Mapping):
                surrogate_cfg = params.get("surrogate_stl") if isinstance(params.get("surrogate_stl"), Mapping) else None
                if isinstance(surrogate_cfg, Mapping):
                    value = surrogate_cfg.get(key)
        if value is None and isinstance(self.parameters, Mapping):
            if key in self.parameters:
                value = self.parameters.get(key)
            else:
                surrogate_cfg = self.parameters.get("surrogate_stl")
                if isinstance(surrogate_cfg, Mapping):
                    value = surrogate_cfg.get(key)
        return value

    def _format_history_summary_entry(self, entry: Mapping[str, Any], fallback_title: str) -> str:
        title = str(entry.get("title") or fallback_title)
        display_step = entry.get("display_step")
        if not display_step:
            display_step = format_react_step_label(parse_react_step_id(entry.get("step_id")))
        line = f"- {title}: ReAct Loop Step {display_step}"
        details: list[str] = []
        robustness = entry.get("robustness")
        if robustness is not None:
            details.append(f"ρ = {self._format_float(robustness)}")
        surrogate = entry.get("surrogate_score")
        if surrogate is not None:
            details.append(f"surrogate score = {self._format_float(surrogate)}")
        parent = entry.get("parent_step_id")
        if parent not in (None, "", 0):
            parent_label = format_react_step_label(parse_react_step_id(parent))
            details.append(f"parent step {parent_label}")
        arm_label = entry.get("arm_label")
        if arm_label:
            details.append(f"arm '{arm_label}'")
        source = entry.get("source")
        if source:
            details.append(f"source={source}")
        horizon = entry.get("horizon")
        if horizon is not None:
            details.append(f"horizon = {self._format_float(horizon)}")
        if details:
            line = f"{line} ({'; '.join(details)})"
        reason = entry.get("reason")
        if reason:
            line = f"{line} — {reason}"
        return line

    def _reason_schema_description(self) -> str:
        return reasoning_schema_json(indent=2)

    def _acting_schema_description(
        self,
        *,
        generator_only: bool = False,
        input_schema: Mapping[str, Any] | None = None,
    ) -> str:
        max_items = self.max_candidates if generator_only else None
        return acting_schema_json(max_candidates=max_items, indent=2, input_schema=input_schema)

    def _json_safe(self, payload: Any) -> Any:
        if payload is None:
            return None
        if isinstance(payload, FeatureVector):
            return self._json_safe(payload.to_dict())
        if isinstance(payload, dict):
            return {key: self._json_safe(value) for key, value in payload.items()}
        if isinstance(payload, (list, tuple)):
            return [self._json_safe(value) for value in payload]
        if hasattr(payload, "tolist") and callable(getattr(payload, "tolist")):
            try:
                return payload.tolist()
            except Exception:  # pragma: no cover - best effort
                return payload
        if hasattr(payload, "to_dict") and callable(getattr(payload, "to_dict")):
            try:
                return payload.to_dict()
            except Exception:  # pragma: no cover
                return payload
        return payload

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

    def _format_float(self, value: Any) -> str:
        if value is None:
            return "unknown"
        if isinstance(value, (int, float)):
            return repr(float(value))
        if isinstance(value, str) and value.strip():
            return value
        try:
            return repr(float(value))
        except (TypeError, ValueError):
            return str(value)
