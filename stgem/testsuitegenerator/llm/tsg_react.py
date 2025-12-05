"""ReAct-specific test suite generator covering Phases 2–5 of the refactor.

The module now wires the tool facades, unified Reason→Act→Observe loop,
mock LLM reasoners, and EXP3 arm selection required by all ablations.
"""

from __future__ import annotations

from pathlib import Path
import re
import uuid
from typing import Any, Dict, List, Mapping, Sequence

from stgem.features import FeatureVector
from stgem.testsuitegenerator import TestSuiteGenerator
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.sut import SystemUnderTest

from stgem.testgenerator.llm.uniform_react import UniformG_React
from stgem.testgenerator.llm.llmg_react import LLMG_React
from .react_loop_components import (
    ActionResult,
    ObservationFrame,
    ReasonerTier,
    ActorTier,
    ObserverTier,
    ReasoningDecision,
    ToolInvocation,
    ToolSuite,
)
from .react_reasoners import CtrlReasonerTier, LLMReasonerTier, RandReasonerTier
from .react_actors import CtrlActorTier, LLMActorTier, RandActorTier
from .react_observer import DefaultObserverTier
from .react_types import ReActCandidate, ReActSearchTree
from .reasoners_react import ReasonerContextBuilder
from .exp3_react import Exp3SelectorReact
from .logging_react import ReActTelemetry
from .reasoner_gate import ReasonerDecisionGate
from .generator_gate import GeneratorGate



class ReActLoop:
    """Unified Reason→Act→Observe loop shared by all ablations."""

    def __init__(
        self,
        *,
        driver: "LLM_TestSuiteGenerator_React",
        tree: ReActSearchTree,
        reasoner: ReasonerTier,
        actor: ActorTier,
        observer: ObserverTier,
        tool_suite: ToolSuite,
        reasoner_gate: ReasonerDecisionGate,
    ) -> None:
        self.driver = driver
        self.tree = tree
        self.reasoner = reasoner
        self.actor = actor
        self.observer = observer
        self.tool_suite = tool_suite
        self.reasoner_gate = reasoner_gate
        self._last_observation: ObservationFrame | None = None

    def step(self, *, step_index: int) -> Dict[str, Any]:
        """Execute one ReAct iteration and return observation metadata."""

        self.driver.current_step_index = step_index
        loop_context: Dict[str, Any] = {
            "step_index": step_index,
            "tree_size_before": self.tree.size(),
            "best_robustness_before": getattr(self.driver, "best_robustness", None),
        }
        if self._last_observation is not None:
            previous_snapshot = self._last_observation.aggregates.get("reasoner_snapshot")
            if isinstance(previous_snapshot, Mapping):
                loop_context["previous_observation"] = dict(previous_snapshot)
        decision = self.reasoner_gate.obtain_decision(
            reasoner=self.reasoner,
            tree=self.tree,
            observation=self._last_observation,
        )
        action_result = self.actor.run(
            step_index=step_index,
            decision=decision,
            tool_suite=self.tool_suite,
            tree=self.tree,
        )
        observation_frame = self.observer.record(
            step_index=step_index,
            decision=decision,
            action_result=action_result,
            loop_context=loop_context,
        )
        self.reasoner.update(observation=observation_frame, decision=decision)
        self._last_observation = observation_frame
        self.driver.current_step_index = None
        decision_payload = self.driver.serialize_decision(decision)
        return {
            "decision": decision_payload,
            "observations": list(action_result.extra.get("raw_observations", action_result.evaluations)),
            "reward": action_result.reward,
            "best_robustness": action_result.best_robustness,
            "tree_size": action_result.tree_size,
            "step_index": step_index,
            "robustness": action_result.extra.get("step_robustness"),
            "observation_frame": observation_frame,
        }


class LLM_TestSuiteGenerator_React(TestSuiteGenerator):
    """ReAct Test Suite Generator entry point for the refactor."""

    def __init__(
        self,
        *,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        parameters: dict | None = None,
        robustness_threshold: float = 0.0,
    ) -> None:
        super().__init__(sut=sut, goal=goal, limit=limit, parameters=parameters)
        self.robustness_threshold = robustness_threshold
        self.react_parameters = parameters or {}
        self.uniform_tool: UniformG_React | None = None
        self.llm_tool: LLMG_React | None = None
        self.llm_generator: LLMG_React | None = None  # Backwards-compatible alias used by tests.
        self.reasoner_tier: ReasonerTier | None = None
        self.actor_tier: ActorTier | None = None
        self.observer_tier: ObserverTier | None = None
        self.context_builder: ReasonerContextBuilder | None = None
        self.exp3_selector: Exp3SelectorReact | None = None
        self.tree = ReActSearchTree()
        self.loop: ReActLoop | None = None
        self.best_robustness: float | None = None
        self.best_hint_fraction: float | None = None
        self.telemetry: ReActTelemetry | None = None
        self.execution_budget: int | None = None
        self._step_index: int = 0
        self.current_step_index: int | None = None
        self.tool_suite: ToolSuite | None = None
        self.reasoner_gate: ReasonerDecisionGate | None = None
        self.generator_gate: GeneratorGate | None = None
        self._logging_context_cache: Dict[str, Any] | None = None
        self.reward_weights: Dict[str, float] = {"robustness_weight": 1.0, "hint_weight": 0.0}

    def setup(
        self,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        seed: int | None = None,
        rng: Any | None = None,
    ) -> None:
        """Initialize tool facades and baseline controller state (Phase 2)."""

        super().setup(sut=sut, goal=goal, limit=limit, seed=seed, rng=rng)
        self.tree = ReActSearchTree()
        self.best_robustness = None
        self.best_hint_fraction = None
        self.loop = None
        self.exp3_selector = None
        self.telemetry = None
        self.reasoner_gate = None
        self.generator_gate = None
        self._step_index = 0
        self.current_step_index = None
        if self.search_space is None:
            raise RuntimeError("ReAct TSG requires a configured search space before setup().")

        limit_cfg = self.react_parameters.get("limit", {})
        self.execution_budget = int(limit_cfg.get("max_executions", 0))

        uniform_cfg = dict(self.react_parameters.get("uniform", {}))
        uniform_seed = int(uniform_cfg.get("seed", self._default_seed()))
        uniform_cfg.setdefault("seed", uniform_seed)
        self.react_parameters["uniform"] = uniform_cfg
        self.uniform_tool = UniformG_React(search_space=self.search_space, seed=uniform_seed)

        llm_cfg = dict(self.react_parameters.get("llm", {}))
        llm_seed = int(llm_cfg.get("seed", self._default_seed() + 10))
        llm_cfg.setdefault("seed", llm_seed)
        self.react_parameters["llm"] = llm_cfg
        logging_cfg = self._refresh_logging_paths(dict(self.react_parameters.get("logging", {})))
        prompt_cfg = dict(self.react_parameters.get("prompt", {}))
        run_dir = logging_cfg.get("run_dir")
        if run_dir:
            prompt_cfg.setdefault("log_base_dir", run_dir)
        prompt_cfg.setdefault("use_uuid_subdir", False)
        prompt_cfg.setdefault("interaction_log_filename", "llm_interactions.jsonl")
        self.llm_tool = LLMG_React(
            client_parameters=llm_cfg,
            prompt_parameters=prompt_cfg,
        )
        self.llm_tool.attach_driver(self)
        self.llm_generator = self.llm_tool
        self.context_builder = ReasonerContextBuilder(
            driver=self,
            include_tree_context=bool(prompt_cfg.get("include_tree_context", False)),
            include_stl_hints=bool(prompt_cfg.get("include_stl_hints", False)),
            recent_limit=int(prompt_cfg.get("recent_history_limit", 5)),
        )

        self.telemetry = ReActTelemetry(logging_cfg)
        self.tool_suite = ToolSuite(
            uniform=self.uniform_tool,
            llm=self.llm_tool,
            sut_executor=self._sut_execute if self.sut is not None else None,
            monitor=self._monitor_evaluate if self.goal is not None else None,
        )
        reward_cfg = self.react_parameters.get("reward") if isinstance(self.react_parameters, Mapping) else None
        if isinstance(reward_cfg, Mapping):
            self.reward_weights = {
                "robustness_weight": float(reward_cfg.get("robustness_weight", 1.0)),
                "hint_weight": float(reward_cfg.get("hint_weight", 0.0)),
            }
        else:
            self.reward_weights = {"robustness_weight": 1.0, "hint_weight": 0.0}
        self._configure_tiers()

    def _refresh_logging_paths(self, logging_cfg: Dict[str, Any]) -> Dict[str, Any]:
        if self._logging_context_cache is not None:
            return dict(self._logging_context_cache)
        experiment_cfg = self.react_parameters.get("experiment", {})
        targets = experiment_cfg.get("targets") or []
        seeds = experiment_cfg.get("seeds") or [0]
        method_value = self.react_parameters.get("method_id") or "METHOD"
        results_root = Path(logging_cfg.get("results_root") or "./Experiments")
        method_root = Path(logging_cfg.get("method_root") or results_root / f"{method_value}_Results")
        method_root.mkdir(parents=True, exist_ok=True)
        if targets:
            run_id = self._compose_run_name(method_value, targets, seeds)
        else:
            run_id = logging_cfg.get("run_id") or uuid.uuid4().hex[:12]
        run_dir = method_root / run_id
        logging_cfg.update(
            {
                "results_root": str(results_root),
                "method_root": str(method_root),
                "run_id": run_id,
                "run_dir": str(run_dir),
                "step_sections_log_path": str(run_dir / "steps.jsonl"),
                "validation_log_path": str(run_dir / "validation.jsonl"),
                "summary_path": str(run_dir / "summary.json"),
            }
        )
        self._logging_context_cache = dict(logging_cfg)
        self.react_parameters["logging"] = dict(logging_cfg)
        return dict(logging_cfg)

    @staticmethod
    def _compose_run_name(method_value: str, targets: List[Dict[str, Any]], seeds: List[int]) -> str:
        benchmark = "benchmark"
        requirement_token = "requirements"
        if targets:
            benchmark = targets[0].get("benchmark") or benchmark
            requirements = targets[0].get("requirements") or []
            if requirements:
                requirement_token = "+".join(str(req) for req in requirements)
        seed_value = seeds[0] if seeds else 0
        raw_name = f"{benchmark}_{requirement_token}_{method_value}_{seed_value}"
        safe_name = re.sub(r"[^A-Za-z0-9_.+-]", "_", raw_name)
        unique_suffix = uuid.uuid4().hex[:12]
        return f"{safe_name}_{unique_suffix}"

    def _build_exp3_selector(self) -> Exp3SelectorReact:
        exp3_cfg = self.react_parameters.get("exp3", {})
        arms = exp3_cfg.get("arms") or ["UNIFORM"]
        gamma = float(exp3_cfg.get("gamma", 0.0))
        learning_rate = float(exp3_cfg.get("learning_rate", 0.1))
        reward_clip = exp3_cfg.get("reward_clip") or [0.0, 1.0]
        seed = int(exp3_cfg.get("seed", self._default_seed()))
        enabled = bool(exp3_cfg.get("enabled", True))
        return Exp3SelectorReact(
            arms=arms,
            gamma=gamma if enabled else 0.0,
            learning_rate=learning_rate if enabled else 0.0,
            reward_clip=reward_clip,
            seed=seed,
        )

    def _configure_tiers(self) -> None:
        reasoner_type = self._resolve_reasoner_type()
        self.reasoner_tier = self._build_reasoner_tier(reasoner_type)
        self.reasoner_gate = self._build_reasoner_gate()
        self.generator_gate = self._build_generator_gate()
        self.actor_tier = self._build_actor_tier(reasoner_type)
        self.observer_tier = DefaultObserverTier(driver=self)

    def _resolve_reasoner_type(self) -> str:
        reasoner_cfg = self.react_parameters.get("reasoner", {})
        return str(reasoner_cfg.get("type", "RAND")).upper()

    def _build_reasoner_tier(self, reasoner_type: str) -> ReasonerTier:
        if reasoner_type == "RAND":
            return RandReasonerTier()
        if reasoner_type == "LLMR":
            if not (self.llm_tool and self.context_builder):
                raise RuntimeError("LLMR reasoner requires LLM tool and context builder.")
            return LLMReasonerTier(llm_tool=self.llm_tool, context_builder=self.context_builder)
        if reasoner_type == "CTRLR":
            if self.context_builder is None:
                raise RuntimeError("Controller reasoner requires context builder.")
            selector = self._build_exp3_selector()
            self.exp3_selector = selector
            return CtrlReasonerTier(selector=selector, context_builder=self.context_builder)
        raise ValueError(f"Unsupported ReAct reasoner type '{reasoner_type}'.")

    def _build_reasoner_gate(self) -> ReasonerDecisionGate:
        reasoner_cfg = self.react_parameters.get("reasoner", {})
        validator_cfg: Mapping[str, Any] | None = None
        if isinstance(reasoner_cfg, Mapping):
            raw_validator = reasoner_cfg.get("validator")
            if isinstance(raw_validator, Mapping):
                validator_cfg = raw_validator
        max_retries = 3
        if validator_cfg:
            try:
                max_retries = int(validator_cfg.get("max_retries", validator_cfg.get("retries", 3)))
            except (TypeError, ValueError):
                max_retries = 3
        return ReasonerDecisionGate(max_retries=max(1, max_retries))

    def _build_generator_gate(self) -> GeneratorGate:
        generator_cfg = self.react_parameters.get("generator", {})
        validator_cfg: Mapping[str, Any] | None = None
        if isinstance(generator_cfg, Mapping):
            raw_validator = generator_cfg.get("validator")
            if isinstance(raw_validator, Mapping):
                validator_cfg = raw_validator
        max_retries = 3
        if validator_cfg:
            try:
                max_retries = int(validator_cfg.get("max_retries", validator_cfg.get("retries", 3)))
            except (TypeError, ValueError):
                max_retries = 3
        return GeneratorGate(
            max_retries=max(1, max_retries),
            validation_callback=self._handle_validation_event,
        )

    def _build_actor_tier(self, reasoner_type: str) -> ActorTier:
        if self.generator_gate is None:
            raise RuntimeError("Generator gate not configured. Call setup().")
        gate = self.generator_gate
        if reasoner_type == "RAND":
            return RandActorTier(driver=self, generator_gate=gate)
        if reasoner_type == "LLMR":
            return LLMActorTier(driver=self, generator_gate=gate)
        if reasoner_type == "CTRLR":
            return CtrlActorTier(driver=self, generator_gate=gate)
        raise ValueError(f"Unsupported ReAct actor type '{reasoner_type}'.")

    def _default_seed(self) -> int:
        experiment_cfg = self.react_parameters.get("experiment", {})
        seeds = experiment_cfg.get("seeds") or [0]
        try:
            return int(seeds[0])
        except (TypeError, ValueError, IndexError):
            return 0

    def _handle_validation_event(self, event: Mapping[str, Any]) -> None:
        if self.telemetry is None:
            return
        payload = dict(event)
        if "step_index" not in payload and isinstance(self.current_step_index, int):
            payload["step_index"] = self.current_step_index
        self.telemetry.log_validation_event(payload)

    def initialize(self) -> None:
        """Wire the Reason→Act→Observe loop (Phase 3)."""

        super().initialize()
        if not (self.tool_suite and self.reasoner_tier and self.actor_tier and self.observer_tier):
            raise RuntimeError("ReAct tiers not configured. Call setup() first.")
        if self.reasoner_gate is None:
            raise RuntimeError("Reasoner gate not configured. Call setup().")
        if self.generator_gate is None:
            raise RuntimeError("Generator gate not configured. Call setup().")
        self.loop = ReActLoop(
            driver=self,
            tree=self.tree,
            reasoner=self.reasoner_tier,
            actor=self.actor_tier,
            observer=self.observer_tier,
            tool_suite=self.tool_suite,
            reasoner_gate=self.reasoner_gate,
        )

    def step(self):
        """Execute a single ReAct iteration (Phase 3 skeleton)."""

        if self.loop is None:
            raise RuntimeError("ReAct loop not initialized. Call initialize().")
        step_index = self._step_index
        report = self.loop.step(step_index=step_index)
        self._step_index = step_index + 1
        return report

    # ------------------------------------------------------------------
    # Helper hooks used by ReActLoop (placeholders until later phases)
    # ------------------------------------------------------------------

    def snapshot_candidates(self, candidates: Sequence[ReActCandidate]) -> List[Dict[str, Any]]:
        return [self._serialize_candidate(candidate) for candidate in candidates]

    def _serialize_candidate(self, candidate: ReActCandidate) -> Dict[str, Any]:
        return {
            "parent_id": candidate.parent_id,
            "input_parameters": self._serialize_candidate_input(candidate.input_parameters),
            "comment": candidate.comment,
        }

    def prepare_candidate_vector(self, candidate: ReActCandidate) -> FeatureVector:
        return self._candidate_to_feature_vector(candidate.input_parameters)

    def serialize_decision(self, decision: ReasoningDecision) -> Dict[str, Any]:
        return {
            "generator_type": decision.generator_type,
            "arm_label": decision.arm_label,
            "explore": decision.explore,
            "rationale": decision.rationale,
            "tool_plan": [
                {
                    "name": invocation.name,
                    "parameters": dict(invocation.parameters),
                }
                for invocation in decision.tool_plan
            ],
        }

    def execute_action(
        self,
        decision: ReasoningDecision,
        candidates: Sequence[ReActCandidate],
        step_index: int,
        *,
        observations: Sequence[Mapping[str, Any]],
    ) -> ActionResult:
        previous_best = getattr(self, "best_robustness", None)
        raw_observations: List[Dict[str, Any]] = []
        observation_logs: List[Dict[str, Any]] = []
        tree_records: List[Dict[str, Any]] = []
        stl_hint_records: List[Dict[str, Any]] = []
        if len(observations) != len(candidates):
            raise ValueError("Observation count must match candidate count.")
        previous_best = getattr(self, "best_robustness", None)
        previous_hint = getattr(self, "best_hint_fraction", None)
        step_hint_values: List[float] = []
        evaluation_payloads = [dict(obs) for obs in observations]
        for candidate, observation in zip(candidates, evaluation_payloads):
            parent_id = self._normalize_parent_id(candidate.parent_id)
            node_payload = {
                "input": observation.get("inputs", candidate.input_parameters),
                "result": observation,
                "source": "explore" if decision.explore else "exploit",
            }
            node_id = self.tree.add_node(parent_id=parent_id, payload=node_payload)
            observation["node_id"] = node_id
            raw_observations.append(observation)
            stl_hint_summary = self._extract_stl_hint_summary(observation.get("stl_hint"))
            observation_logs.append(
                {
                    "node_id": node_id,
                    "parent_id": parent_id,
                    "arm_label": decision.arm_label,
                    "source": node_payload["source"],
                    "robustness": observation.get("robustness"),
                    "stl_hint": self._json_safe(observation.get("stl_hint")),
                    "stl_hint_summary": stl_hint_summary,
                    "inputs": self._json_safe(observation.get("inputs")),
                    "outputs": self._json_safe(observation.get("outputs")),
                    "meta": self._json_safe(observation.get("meta")),
                }
            )
            tree_records.append(
                {
                    "node_id": node_id,
                    "parent_id": parent_id,
                    "payload": self._json_safe(node_payload),
                }
            )
            stl_hint_records.append(
                {
                    "node_id": node_id,
                    "parent_id": parent_id,
                    "arm_label": decision.arm_label,
                    "source": node_payload["source"],
                    "summary": stl_hint_summary,
                }
            )
            self._update_best(observation)
            hint_fraction = self._extract_hint_fraction(stl_hint_summary)
            if hint_fraction is not None:
                step_hint_values.append(hint_fraction)
                self._update_best_hint_fraction(hint_fraction)

        step_hint_fraction = max(step_hint_values) if step_hint_values else None
        robustness_values = [obs.get("robustness") for obs in raw_observations if obs.get("robustness") is not None]
        step_robustness = min(robustness_values) if robustness_values else None
        reward = self._compute_reward(step_robustness, step_hint_fraction)
        candidate_snapshots = self.snapshot_candidates(candidates)
        extra: Dict[str, Any] = {
            "step_index": step_index,
            "step_robustness": step_robustness,
            "raw_observations": raw_observations,
        }
        if step_hint_fraction is not None:
            extra["step_hint_fraction"] = step_hint_fraction
        if self.exp3_selector is not None:
            extra["selector_snapshot"] = self.exp3_selector.snapshot()
        return ActionResult(
            candidate_snapshots=candidate_snapshots,
            evaluations=observation_logs,
            tree_records=tree_records,
            stl_hints=stl_hint_records,
            reward=reward,
            best_robustness=self.best_robustness,
            tree_size=self.tree.size(),
            extra=extra,
        )

    def _serialize_candidate_input(self, payload: Any) -> Any:
        return self._json_safe(payload)

    def _extract_stl_hint_summary(self, stl_hint: Any) -> Dict[str, Any]:
        if not isinstance(stl_hint, dict):
            return {}
        exposing = stl_hint.get("llm_exposing") or {}
        debug = stl_hint.get("llm_non_exposing") or {}
        summary = {
            "horizon": exposing.get("horizon"),
            "effective_sampling_period": exposing.get("effective_sampling_period"),
            "critical_time": exposing.get("critical_time"),
            "near_critical_start_time": exposing.get("near_critical_start_time"),
            "near_critical_end_time": exposing.get("near_critical_end_time"),
            "near_critical_fraction_of_horizon": exposing.get("near_critical_fraction_of_horizon"),
            # "num_robustness_samples": debug.get("num_robustness_samples"),
            # "min_robustness": debug.get("min_robustness"),
            # "raw_robustness": debug.get("raw_robustness"),
            # "critical_phase": debug.get("critical_phase"),
        }
        return {key: value for key, value in summary.items() if value is not None}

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
            except Exception:  # pragma: no cover - best effort serialization
                return payload
        if hasattr(payload, "to_dict") and callable(getattr(payload, "to_dict")):
            try:
                return payload.to_dict()
            except Exception:  # pragma: no cover - best effort serialization
                return payload
        return payload

    def build_generator_context(self) -> Dict[str, Any]:
        if self.context_builder is None:
            raise RuntimeError("Generator context requires a configured context builder.")
        context = self.context_builder.build(self.tree)
        context["tree_size"] = self.tree.size()
        context["best_robustness"] = getattr(self, "best_robustness", None)
        context.setdefault("root_parent_id", "0")
        return context

    def _sut_execute(self, input_fv: FeatureVector):
        if self.sut is None:
            raise RuntimeError("System under test not configured.")
        output_fv, output_meta = self.sut.execute_test_fv(input_fv)
        if self.limit is not None:
            self.limit.add("executed_tests")
            if output_meta and "execution_time" in output_meta:
                self.limit.add("execution_time", output_meta["execution_time"])
        return output_fv, output_meta

    def _monitor_evaluate(self, input_fv: FeatureVector, output_fv: FeatureVector):
        if self.goal is None:
            raise RuntimeError("Monitor not configured.")
        combined_fv = input_fv | output_fv
        robustness, stl_hint = self.goal(combined_fv)
        if self.search_space is not None:
            self.search_space.record(input_fv, robustness)
        if self.limit is not None and robustness <= self.robustness_threshold:
            self.limit.add("critical_test_count")
        return robustness, stl_hint

    def _update_best(self, observation: Dict[str, Any]) -> None:
        robustness = observation.get("robustness")
        if robustness is None:
            return
        current_best = getattr(self, "best_robustness", None)
        if current_best is None or robustness < current_best:
            self.best_robustness = robustness

    def _update_best_hint_fraction(self, value: float | None) -> None:
        if value is None:
            return
        current_best = getattr(self, "best_hint_fraction", None)
        if current_best is None or value > current_best:
            self.best_hint_fraction = value

    def _extract_hint_fraction(self, summary: Mapping[str, Any] | None) -> float | None:
        if not isinstance(summary, Mapping):
            return None
        fraction = summary.get("near_critical_fraction_of_horizon")
        if fraction is None:
            return None
        try:
            value = float(fraction)
        except (TypeError, ValueError):
            return None
        return max(0.0, min(1.0, value))

    def _reward_uses_hint(self) -> bool:
        if not bool(self.react_parameters.get("add_on")):
            return False
        hint_weight = self.reward_weights.get("hint_weight", 0.0)
        return hint_weight > 0.0

    def _compute_reward(
        self,
        step_robustness: float | None,
        step_hint_fraction: float | None,
    ) -> float:
        alpha = float(self.reward_weights.get("robustness_weight", 1.0))
        beta = float(self.reward_weights.get("hint_weight", 0.0)) if self._reward_uses_hint() else 0.0
        reward = 0.0

        if step_robustness is not None:
            # Lower robustness (closer to falsification) should yield higher reward.
            clamped = max(0.0, min(1.0, float(step_robustness)))
            reward += alpha * (1.0 - clamped)

        if beta > 0.0 and step_hint_fraction is not None:
            # Larger near-critical coverage is rewarded directly.
            clamped = max(0.0, min(1.0, float(step_hint_fraction)))
            reward += beta * clamped

        return reward

    def _candidate_to_feature_vector(self, input_payload: Any):
        """Map candidate input payloads to a FeatureVector."""

        if isinstance(input_payload, FeatureVector):
            return input_payload

        if self.search_space is None:
            raise RuntimeError("Search space is not available; cannot build FeatureVector.")

        ifv = self.search_space.new_ifv()
        if isinstance(input_payload, dict):
            self._assign_feature_values(ifv, input_payload)
        else:
            raise ValueError("Candidate input parameters must be a FeatureVector or dict.")
        return ifv

    @staticmethod
    def _normalize_parent_id(parent_id: Any) -> str | None:
        if parent_id in (None, "", 0, "0"):
            return None
        return str(parent_id)

    def _assign_feature_values(self, fv: FeatureVector, values: Dict[str, Any]) -> None:
        for key, value in values.items():
            if isinstance(value, dict):
                nested = fv[key]
                if isinstance(nested, FeatureVector):
                    self._assign_feature_values(nested, value)
                else:
                    fv[key] = value
            else:
                fv[key] = value
