"""Actor tier implementations for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, TYPE_CHECKING

from stgem.features import FeatureVector

from .generator_gate import GeneratorGate
from .react_loop_components import ActionResult, ActorTier, ReasoningDecision, ToolSuite
from .react_types import ReActCandidate, ReActSearchTree, parse_react_step_id

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .tsg_react import LLM_TestSuiteGenerator_React



@dataclass
class _CandidateState:
    candidate: ReActCandidate
    input_fv: FeatureVector
    output_fv: FeatureVector
    output_meta: Dict[str, Any] | None


@dataclass
class BaseActorTier(ActorTier):
    """Shared plan executor used by all actors."""

    driver: "LLM_TestSuiteGenerator_React"
    generator_gate: GeneratorGate
    supported_generators: tuple[str, ...]

    def run(
        self,
        *,
        step_index: int,
        decision: ReasoningDecision,
        tool_suite: ToolSuite,
        tree: ReActSearchTree,  # noqa: ARG002 - tree reserved for future use
    ) -> ActionResult:
        plan_names = [invocation.name.upper() for invocation in decision.tool_plan]
        self._validate_plan(plan_names)
        candidates: Sequence[ReActCandidate] | None = None
        sut_states: List[_CandidateState] | None = None
        observations: List[Dict[str, Any]] | None = None
        for tool_name in plan_names:
            if tool_name == "UNIFORM":
                candidates = self._uniform_candidates(tool_suite, step_index)
            elif tool_name == "LLM":
                candidates = self._llm_candidates(tool_suite, decision, step_index)
            elif tool_name == "SUT":
                sut_states = self._sut_stage(tool_suite, candidates)
            elif tool_name == "MONITOR":
                observations = self._monitor_stage(tool_suite, sut_states)
            else:
                raise ValueError(f"Unknown tool step '{tool_name}' in plan {plan_names}.")
        if candidates is None or observations is None:
            raise RuntimeError("Incomplete tool plan execution; generator or monitor stage missing.")
        return self.driver.execute_action(
            decision,
            candidates,
            step_index,
            observations=observations,
        )

    def _validate_plan(self, plan_names: List[str]) -> None:
        if len(plan_names) != 3 or plan_names[1:] != ["SUT", "MONITOR"]:
            raise ValueError(
                f"Invalid tool plan order {plan_names}; expected <GENERATOR>-SUT-MONITOR pipeline."
            )
        generator = plan_names[0]
        if generator not in self.supported_generators:
            raise ValueError(
                f"Unsupported generator '{generator}' for actor {self.__class__.__name__}."
            )

    def _uniform_candidates(self, tool_suite: ToolSuite, step_index: int) -> Sequence[ReActCandidate]:
        if tool_suite.uniform is None:
            raise RuntimeError("Uniform generator not configured for actor tier.")
        comment = "Uniform exploration sample"

        def invoke(feedback: Mapping[str, Any] | None) -> List[Mapping[str, Any]]:  # noqa: ARG001
            fv = tool_suite.uniform.generate()
            return [
                {
                    "parent_id": None,
                    "input_candidates": fv,
                    "comment": comment,
                }
            ]

        return self.generator_gate.obtain_candidates(
            generator_name="UNIFORM",
            invoke=invoke,
            driver=self.driver,
            tree=self.driver.tree,
            step_index=step_index,
        )

    def _llm_candidates(
        self,
        tool_suite: ToolSuite,
        decision: ReasoningDecision,
        step_index: int,
    ) -> Sequence[ReActCandidate]:
        if tool_suite.llm is None:
            raise RuntimeError("LLM generator not configured for actor tier.")
        generator_context = self.driver.build_generator_context()
        generator_context["step_index"] = step_index
        generator_context["mode"] = "explore" if decision.explore else "exploit"
        generator_context.setdefault("root_parent_id", None)
        generator_context["reasoner_rationale"] = decision.rationale
        generator_context["reasoner_decision"] = self.driver.serialize_decision(decision)
        parent_suggestions = self._step_suggestions(decision)
        self._inject_parent_guidance(generator_context, parent_suggestions)
        allowed_parent_steps = self._allowed_parent_steps(parent_suggestions)
        def invoke(feedback: Mapping[str, Any] | None) -> Any:
            node_context = dict(generator_context)
            node_context["step_index"] = step_index
            if feedback:
                errors = feedback.get("validation_errors")
                if isinstance(errors, Sequence) and errors:
                    node_context["validation_feedback"] = list(errors)
                message = feedback.get("last_error")
                if isinstance(message, str) and message.strip():
                    node_context["fallback_prompt"] = self._format_feedback_prompt(message)
            return tool_suite.llm.act(node_context)

        return self.generator_gate.obtain_candidates(
            generator_name="LLM",
            invoke=invoke,
            driver=self.driver,
            tree=self.driver.tree,
            step_index=step_index,
            allowed_parent_steps=allowed_parent_steps or None,
        )

    def _step_suggestions(self, decision: ReasoningDecision) -> List[Dict[str, Any]]:
        if not decision.tool_plan:
            return []
        first_invocation = decision.tool_plan[0]
        parameters = first_invocation.parameters
        payload = parameters.get("step_id") if isinstance(parameters, Mapping) else None
        suggestions: List[Dict[str, Any]] = []
        if isinstance(payload, Mapping):
            suggestions.append({key: value for key, value in payload.items()})
        elif isinstance(payload, Sequence):
            for entry in payload:
                if isinstance(entry, Mapping):
                    suggestions.append({key: value for key, value in entry.items()})
        return suggestions

    def _allowed_parent_steps(self, parent_suggestions: Sequence[Mapping[str, Any]]) -> List[int]:
        allowed: List[int] = []
        for entry in parent_suggestions:
            if not isinstance(entry, Mapping):
                continue
            tail = self._lineage_tail_step(entry)
            if tail is None:
                direct = parse_react_step_id(entry.get("step_id") or entry.get("parent_step_id"))
                tail = direct
            if tail is None:
                continue
            if tail not in allowed:
                allowed.append(tail)
        return allowed

    @staticmethod
    def _lineage_tail_step(entry: Mapping[str, Any]) -> int | None:
        path = entry.get("lineage_path")
        if isinstance(path, Sequence):
            for token in reversed(path):
                step = parse_react_step_id(token)
                if step is not None:
                    return step
        chain = entry.get("lineage_chain")
        if isinstance(chain, str) and chain.strip():
            tokens = [token.strip() for token in chain.split("->") if token.strip()]
            for token in reversed(tokens):
                step = parse_react_step_id(token)
                if step is not None:
                    return step
        return None

    def _inject_parent_guidance(
        self,
        generator_context: Dict[str, Any],
        parent_suggestions: Sequence[Mapping[str, Any]],
    ) -> None:
        normalized: List[Dict[str, Any]] = []
        for entry in parent_suggestions:
            if isinstance(entry, Mapping):
                normalized.append({key: value for key, value in entry.items()})
        if not normalized:
            generator_context.pop("step_suggestions", None)
            generator_context.pop("target_step_id", None)
            generator_context["parent_guidance_mode"] = "BASE" if not self._add_on_enabled() else "EN"
            return
        generator_context["step_suggestions"] = normalized
        generator_context["parent_guidance_mode"] = "EN" if self._add_on_enabled() else "BASE"
        primary = normalized[0]
        suggested_step = primary.get("step_id")
        step_id = parse_react_step_id(suggested_step)
        if step_id is None:
            step_id = parse_react_step_id(primary.get("parent_step_id"))
        generator_context["target_step_id"] = step_id
        reason = primary.get("reason")
        if isinstance(reason, str) and reason.strip():
            generator_context["step_id_reason"] = reason.strip()
        lineage_depth = self._coerce_int(primary.get("lineage_depth"))
        if lineage_depth is None:
            chain_length = self._coerce_int(primary.get("lineage_chain_length"))
            if chain_length is not None:
                lineage_depth = max(chain_length - 1, 0)
        if lineage_depth is not None:
            generator_context["target_lineage_step"] = lineage_depth
        chain_length = self._coerce_int(primary.get("lineage_chain_length"))
        if chain_length is not None:
            generator_context["target_lineage_chain_length"] = chain_length
        lineage_chain = primary.get("lineage_chain")
        if isinstance(lineage_chain, str) and lineage_chain.strip():
            generator_context["target_lineage_chain"] = lineage_chain.strip()
        lineage_path = primary.get("lineage_path")
        if isinstance(lineage_path, Sequence):
            generator_context["target_lineage_path"] = [str(entry) for entry in lineage_path]

    def _add_on_enabled(self) -> bool:
        params = getattr(self.driver, "react_parameters", {}) or {}
        return bool(params.get("add_on"))

    @staticmethod
    def _coerce_int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _format_feedback_prompt(message: str) -> str:
        return (
            f"\nAlert: the previous acting response was invalid because {message}. "
            "Please fix the JSON payload and stay within bounds."
        )

    def _sut_stage(
        self,
        tool_suite: ToolSuite,
        candidates: Sequence[ReActCandidate] | None,
    ) -> List[_CandidateState]:
        if not candidates:
            raise RuntimeError("SUT stage requires generated candidates.")
        executor = tool_suite.sut_executor
        if executor is None:
            raise RuntimeError("SUT executor not configured in tool suite.")
        states: List[_CandidateState] = []
        for candidate in candidates:
            input_fv = self.driver.prepare_candidate_vector(candidate)
            output_fv, output_meta = executor(input_fv)
            if self.driver.run_stats is not None:
                self.driver.run_stats.note_sut_call()
            states.append(
                _CandidateState(
                    candidate=candidate,
                    input_fv=input_fv,
                    output_fv=output_fv,
                    output_meta=output_meta,
                )
            )
        return states

    def _monitor_stage(
        self,
        tool_suite: ToolSuite,
        states: Sequence[_CandidateState] | None,
    ) -> List[Dict[str, Any]]:
        if not states:
            raise RuntimeError("Monitor stage requires SUT outputs.")
        evaluator = tool_suite.monitor
        if evaluator is None:
            raise RuntimeError("Monitor evaluator not configured in tool suite.")
        observations: List[Dict[str, Any]] = []
        for state in states:
            robustness, stl_hint = evaluator(state.input_fv, state.output_fv)
            if self.driver.run_stats is not None:
                self.driver.run_stats.note_monitor_call()
            observations.append(
                {
                    "inputs": state.input_fv.to_dict(),
                    "outputs": state.output_fv.to_dict(),
                    "robustness": robustness,
                    "stl_hint": stl_hint,
                    "meta": state.output_meta,
                }
            )
        return observations


@dataclass
class RandActorTier(BaseActorTier):
    supported_generators: tuple[str, ...] = ("UNIFORM",)


@dataclass
class LLMActorTier(BaseActorTier):
    supported_generators: tuple[str, ...] = ("UNIFORM", "LLM")


@dataclass
class CtrlActorTier(BaseActorTier):
    supported_generators: tuple[str, ...] = ("UNIFORM", "LLM")
