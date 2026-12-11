"""Draft-compliant REASON–ACT–OBSERVE loop for LLM falsification."""

from __future__ import annotations

import json
import math
import platform
import random
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable
from datetime import datetime, timezone

from stgem.testsuitegenerator.gllmpro.utils import Ledger, restore_redacted
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.testgenerator.gllmpro.core.gating import (
    GATE_PASS,
    build_history_index,
    compute_batch_size,
    gate_candidate,
)
from stgem.testgenerator.gllmpro.core.generator import LLMGenerator
from stgem.testgenerator.gllmpro.parsing.response_parser import CandidateResponseParser
from stgem.testsuitegenerator.gllmpro.scheduler import Scheduler

_LLM_CONSTANTS = get_LLM_parameters(include_constants=True)
STATUS_RUNNING = _LLM_CONSTANTS["STATUS_RUNNING"]
STATUS_FALSIFIED = _LLM_CONSTANTS["STATUS_FALSIFIED"]
STATUS_GOAL_REACHED = _LLM_CONSTANTS["STATUS_GOAL_REACHED"]
STATUS_BUDGET_EXHAUSTED = _LLM_CONSTANTS["STATUS_BUDGET_EXHAUSTED"]
STATUS_INTERACTION_FAILURE = _LLM_CONSTANTS["STATUS_INTERACTION_FAILURE"]


class LLMLoop:
    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        ledger_path: str | None = None,
    ) -> None:
        llm_constants = get_LLM_parameters(include_constants=True)
        defaults = llm_constants["params"]
        merged = dict(defaults)
        if parameters:
            merged.update(parameters)

        self.parameters = merged
        self._restored_from_ledger = False
        self._restored_prompt_id = 0
        provided_label = self.parameters.get("run_id")
        self.run_label = str(provided_label) if provided_label else None
        provided_uuid = self.parameters.get("run_uuid")
        resume_enabled = bool(self.parameters.get("resume", True))

        base_dir = Path(
            self.parameters.get("log_base_dir")
            or self.parameters.get("client_parameters", {}).get("log_base_dir")
            or "runs"
        )
        # Tentative UUID before possible restoration
        self.run_uuid = str(provided_uuid or uuid.uuid4())
        self.parameters["run_uuid"] = self.run_uuid
        self.parameters["run_label"] = self.run_label
        # Preserve any human-friendly run_id; default to the UUID when none is provided.
        if provided_label is None:
            self.parameters["run_id"] = self.run_uuid

        self.run_dir = base_dir / self.run_uuid
        ledger_path = ledger_path or self.run_dir / "llm_ledger.jsonl"
        self.ledger = Ledger(ledger_path)

        if resume_enabled and self.ledger.path.exists():
            self._restore_from_ledger()
            # Align run_dir with the ledger location to keep artifacts co-located.
            self.run_dir = self.ledger.path.parent
            self.parameters["run_uuid"] = self.run_uuid
            self.parameters["run_label"] = self.run_label

        # Ensure run_dir exists after possible realignment.
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Force client logging to stay inside the run directory with the same UUID.
        client_params = dict(self.parameters.get("client_parameters", {}))
        client_params.setdefault("interaction_log_filename", "llm_interactions.jsonl")
        if "seed" in self.parameters and "seed" not in client_params:
            client_params["seed"] = self.parameters["seed"]
        client_params.update(
            {
                "run_id": self.run_uuid,
                "log_base_dir": str(self.run_dir),
                "use_uuid_subdir": False,
            }
        )
        self.parameters["client_parameters"] = client_params

        self.generator = LLMGenerator(
            generator_parameters=self.parameters,
            client_parameters=self.parameters.get("client_parameters"),
            prompt_parameters=self.parameters.get("prompt_parameters"),
            ledger=self.ledger,
        )

        self.history: list[dict[str, Any]] = []
        default_weights = {"LLM": 1.0, "Stochastic": 1.0}
        scheduler_cfg = self.parameters.get("scheduler", {})
        self.scheduler = Scheduler(
            initial_weights=self.parameters.get("initial_weights", default_weights),
            q_min=scheduler_cfg.get("q_min", llm_constants["DEFAULT_SCHEDULER"].get("q_min", 0.1)),
            eta=scheduler_cfg.get("eta", 0.3),
        )
        self.weights = dict(self.scheduler.weights)
        self.q_l = float(self.scheduler.q_l)
        self.rng = random.Random(int(self.parameters.get("seed", 1234)))
        self.status = STATUS_RUNNING
        self.iteration = 1
        self._pending_reason: dict[str, Any] | None = None

        self.input_features: dict[str, Any] = {}
        self.output_features: dict[str, Any] = {}

        self._truncate_k = int(self.parameters.get("prompt_parameters", {}).get("truncate_k", 8))
        self._truncate_k_prime = int(self.parameters.get("prompt_parameters", {}).get("truncate_k_prime", 2))
        self._execution_budget = int(
            self.parameters.get("execution_budget", llm_constants["DEFAULT_LOOP_PARAMETERS"].get("execution_budget", 1))
        )
        self._lineage_emitted = False
        self._lineage_plot_rendered = False
        # Evidence bundle counters for the R/P/E contract.
        self._evidence_stats = {
            "schema_rejections": 0,
            "constraint_rejections": 0,
            "inbatch_rejections": 0,
            "history_rejections": 0,
            "llm_calls": 0,
            "iterations_logged": 0,
            "interaction_failures": 0,
            "falsified": 0,
            "goal_reached": 0,
            "budget_exhausted": 0,
            "total_unexecuted": 0,
        }

    def _restore_from_ledger(self) -> None:
        """Restore run state (header, history, scheduler) from an existing ledger."""
        try:
            lines = self.ledger.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return

        records: list[dict[str, Any]] = []
        for line in lines:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict):
                records.append(rec)

        header = next((r for r in records if r.get("type") == "header"), None)
        if header:
            self.run_uuid = header.get("run_uuid", self.run_uuid)
            self.run_label = header.get("run_label", self.run_label)
            params_from_header = header.get("parameters") or {}
            # Prefer persisted parameters to keep replay/resume consistent.
            # Credentials are redacted in the ledger: take them from the
            # caller's parameters (or let the client read its env variable).
            self.parameters = restore_redacted(dict(params_from_header), self.parameters)

        iterations = [r for r in records if r.get("type") == "iteration"]
        iterations.sort(key=lambda r: int(r.get("iteration", 0)))

        history: list[dict[str, Any]] = []
        prompt_ids: list[int] = []
        for rec in records:
            if rec.get("type") == "prompt":
                ctx = rec.get("context") or {}
                try:
                    prompt_ids.append(int(ctx.get("prompt_id", 0)))
                except Exception:
                    continue

        if iterations:
            for rec in iterations:
                history.extend(rec.get("executed", []) or [])

            last_iter = iterations[-1]
            weights = last_iter.get("weights") or {}
            q_after = last_iter.get("q_l_after") or last_iter.get("q_l")
            self._set_scheduler_state(weights, q_after)
            self.iteration = int(last_iter.get("iteration", 0)) + 1
            self.status = last_iter.get("status", self.status)

        self.history = history
        if prompt_ids:
            self._restored_prompt_id = max(prompt_ids) + 1
        self._restored_from_ledger = bool(header or iterations)

        # When resuming, avoid re-emitting lineage unless we finish again.
        self._lineage_emitted = False

    def _rehydrate_from_ledger(self) -> None:
        """Reload scheduler and history from the latest committed ledger record."""
        if not self.ledger.path.exists():
            return
        try:
            lines = self.ledger.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return

        records: list[dict[str, Any]] = []
        for line in lines:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict):
                records.append(rec)

        iterations = [r for r in records if r.get("type") == "iteration"]
        iterations.sort(key=lambda r: int(r.get("iteration", 0)))

        history: list[dict[str, Any]] = []
        prompt_ids: list[int] = []
        for rec in records:
            if rec.get("type") == "prompt":
                ctx = rec.get("context") or {}
                try:
                    prompt_ids.append(int(ctx.get("prompt_id", 0)))
                except Exception:
                    continue

        if iterations:
            for rec in iterations:
                history.extend(rec.get("executed", []) or [])

            last_iter = iterations[-1]
            weights = last_iter.get("weights") or {}
            q_after = last_iter.get("q_l_after") or last_iter.get("q_l")
            self._set_scheduler_state(weights, q_after)
            self.iteration = int(last_iter.get("iteration", 0)) + 1
            self.status = last_iter.get("status", self.status)

        self.history = history
        if prompt_ids:
            self.generator.prompt_id = max(self.generator.prompt_id, max(prompt_ids) + 1)

        # Align artifacts with the ledger location for replay/resume.
        self.run_dir = self.ledger.path.parent
        self.parameters.setdefault("client_parameters", {})["log_base_dir"] = str(self.run_dir)

    def setup(
        self,
        input_features: dict[str, Any],
        output_features: dict[str, Any] | None = None,
        llm_input_features: dict[str, Any] | None = None,
        llm_output_features: dict[str, Any] | None = None,
        interface_alias_map: dict[str, Any] | None = None,
    ) -> None:
        self.input_features = dict(input_features or {})
        self.output_features = dict(output_features or {})
        llm_inputs = dict(llm_input_features or self.input_features)
        llm_outputs = dict(llm_output_features or self.output_features)

        self.generator.setup(
            input_features=llm_inputs,
            output_features=llm_outputs,
            canonical_input_features=self.input_features,
            interface_alias_map=interface_alias_map,
        )
        # Align prompt id if resuming
        if self._restored_prompt_id:
            self.generator.prompt_id = self._restored_prompt_id

        if not self._restored_from_ledger:
            self.ledger.log_header(
                self.run_uuid,
                self.run_label,
                self.parameters,
                self.input_features,
                toolchain={"python": sys.version, "platform": platform.platform()},
                paths={
                    "run_dir": str(self.run_dir),
                    "ledger": str(self.ledger.path),
                    "projection": str(self.ledger.projection_path),
                    "lineage_graph": str(self.ledger.graph_path),
                },
                replay_hint={"model_type": "replay", "ledger_path": str(self.ledger.path)},
            )
            self._write_schemas()
            self._write_interface_alias_map(interface_alias_map)

    def _write_interface_alias_map(self, interface_alias_map: dict[str, Any] | None) -> None:
        if not interface_alias_map:
            return
        filename = str((self.parameters.get("interface_aliasing", {}) or {}).get("dump_filename") or "interface_alias_map.json")
        path = self.run_dir / filename
        try:
            path.write_text(json.dumps(interface_alias_map, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            return

    def _propose_stochastic(
        self,
        budget_remaining: int,
        *,
        allow_features: list[str],
        allow_lineage: list[int],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        gate_outcomes: list[dict[str, Any]] = []
        if not self.generator.input_features:
            return accepted, rejected, {"prompt_id": None, "batch_size": 1, "allow_lineage": [0], "llm_io": [], "gate_outcomes": []}

        inp: dict[str, list[float]] = {}
        for name, meta in self.generator.canonical_input_features.items():
            count = int(meta.get("control_point", 1))
            lo, hi = float(meta.get("min", -1.0)), float(meta.get("max", 1.0))
            inp[name] = [self.rng.uniform(lo, hi) for _ in range(count)]

        cand = {
            "input": inp,
            "est_r": 0.0,
            "reason": "Exploration chosen by scheduler",
            "lineage_step": 0,
            "metadata": {},
        }

        history_hashes, history_inputs = build_history_index(self.history)
        novelty_tol = float(self.parameters.get("novelty_tol", 0.0))
        normalized, outcome = gate_candidate(
            cand,
            input_features=self.generator.canonical_input_features,
            allow_features=allow_features,
            allow_lineage=allow_lineage,
            history_hashes=history_hashes,
            history_inputs=history_inputs,
            seen_batch=set(),
            proposer_label="Stochastic",
            tol=novelty_tol,
        )
        gate_outcomes.append({"candidate": cand, "outcome": outcome})

        if normalized and outcome == GATE_PASS:
            normalized.update({"proposal_idx": 0, "batch_id": None})
            accepted.append(normalized)
        else:
            rejected.append({"candidate": cand, "reason": outcome})

        return accepted, rejected, {"prompt_id": None, "batch_size": 1, "allow_lineage": allow_lineage or [0], "llm_io": [], "gate_outcomes": gate_outcomes}

    def _set_scheduler_state(self, weights: dict[str, Any] | None, q_val: Any | None) -> None:
        if weights:
            self.scheduler.weights = dict(weights)
        if q_val is not None:
            try:
                self.scheduler.q_l = float(q_val)
            except Exception:
                self.scheduler.q_l = float(self.scheduler.compute_q_l())
        else:
            self.scheduler.q_l = float(self.scheduler.compute_q_l())
        self.weights = dict(self.scheduler.weights)
        self.q_l = float(self.scheduler.q_l)

    def _reason(
        self, budget_remaining: int, *, should_stop: Callable[[], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str, float]:
        allow_features = list(self.input_features.keys())
        proposer, draw = self.scheduler.choose(self.rng)

        if proposer == "LLM":
            accepted, rejected, meta = self.generator.generate_candidates(
                history=self.history,
                rejected=[],
                allow_features=allow_features,
                budget_remaining=budget_remaining,
                max_candidates=int(self.parameters.get("max_candidates", 1)),
                retry_limit=int(self.parameters.get("retry_limit", 1)),
                run_seed=int(self.parameters.get("seed", 1234)) + self.iteration,
                truncate_k=self._truncate_k,
                truncate_k_prime=self._truncate_k_prime,
                should_stop=should_stop,
            )
        else:
            accepted, rejected, meta = self._propose_stochastic(
                budget_remaining,
                allow_features=allow_features,
                allow_lineage=[0],
            )

        last_prompt_id = max(0, int(getattr(self.generator, "prompt_id", 1)) - 1)
        batch_size = (
            compute_batch_size(
                len(self.history),
                budget_remaining,
                int(self.parameters.get("max_candidates", 1)),
                prompt_id=last_prompt_id,
            )
            if proposer == "LLM"
            else 1
        )
        meta.setdefault("batch_size", batch_size)
        meta.setdefault("allow_lineage", [0])
        meta.setdefault("llm_io", [])
        meta.setdefault("gate_outcomes", [])

        return accepted, rejected, meta, proposer, draw

    def _observe(self, proposer: str, executed: list[dict[str, Any]]) -> float:
        if not executed:
            return 0.0
        reward = sum(1.0 - float(item.get("rho", 1.0)) for item in executed) / len(executed)
        self.scheduler.update(proposer, reward)
        self.weights = dict(self.scheduler.weights)
        self.q_l = float(self.scheduler.q_l)
        return reward

    def _emit_lineage_once(self) -> None:
        # Leave lineage plotting to downstream consumers (e.g., tests reading history.csv).
        self._lineage_emitted = True

    def _render_lineage_plot(self) -> str | None:
        # No DOT/PNG emission; history.csv is the source for external plotting.
        return None

    def _write_schemas(self) -> None:
        """Persist gate/request schemas in the run directory for audit/replay."""
        try:
            parser = CandidateResponseParser()
            candidate_model = parser.response_model("act", inputs=self.generator.input_features)
            schema = candidate_model.model_json_schema()
        except Exception:
            return

        out_dir = self.run_dir
        try:
            (out_dir / "llm_request_schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / "gate_schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            return

    def _write_evidence_bundle(self, final_status: str, unexecuted_plan: list[dict[str, Any]] | None) -> None:
        bundle_path = self.run_dir / "evidence_bundle.json"
        def _rho_key(item: dict[str, Any]) -> float:
            try:
                return float(item.get("rho", float("inf")))
            except Exception:
                return float("inf")

        best = min(
            self.history,
            key=lambda item: (_rho_key(item), int(item.get("k", 0))),
            default=None,
        )
        try:
            best_rho = float(best.get("rho")) if best and best.get("rho") is not None else None
        except Exception:
            best_rho = None
        lineage_plot_path = self._render_lineage_plot()
        evidence = {
            "run_uuid": self.run_uuid,
            "run_label": self.run_label,
            "status": final_status,
            "total_executed": len(self.history),
            "best": {
                "k": best.get("k") if best else None,
                "rho": best_rho,
                "input": best.get("input") if best else None,
                "lineage_step": best.get("lineage_step") if best else None,
                "proposer": best.get("proposer") if best else None,
            },
            "weights": dict(self.weights),
            "q_l": self.q_l,
            "toolchain": {
                "python": sys.version,
                "platform": platform.platform(),
            },
            "paths": {
                "run_dir": str(self.run_dir),
                "ledger": str(self.ledger.path),
                "projection": str(self.ledger.projection_path),
                "lineage_graph": str(self.ledger.graph_path),
            },
            "unexecuted_plan": unexecuted_plan or [],
            "rejections": {
                "schema": self._evidence_stats.get("schema_rejections", 0),
                "constraint": self._evidence_stats.get("constraint_rejections", 0),
                "inbatch": self._evidence_stats.get("inbatch_rejections", 0),
                "history": self._evidence_stats.get("history_rejections", 0),
            },
            "llm_calls": self._evidence_stats.get("llm_calls", 0),
            "iterations_logged": self._evidence_stats.get("iterations_logged", 0),
            "total_unexecuted": self._evidence_stats.get("total_unexecuted", 0),
            "termination_counts": {
                "interaction_failures": self._evidence_stats.get("interaction_failures", 0),
                "falsified": self._evidence_stats.get("falsified", 0),
                "goal_reached": self._evidence_stats.get("goal_reached", 0),
                "budget_exhausted": self._evidence_stats.get("budget_exhausted", 0),
            },
        }
        if lineage_plot_path:
            evidence["paths"]["lineage_plot"] = lineage_plot_path
        try:
            bundle_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            return

    def _accumulate_evidence(
        self,
        meta: dict[str, Any],
        executed: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        unexecuted_plan: list[dict[str, Any]] | None,
        status: str,
    ) -> None:
        gate_outcomes = meta.get("gate_outcomes") or []
        for outcome in gate_outcomes:
            reason = (outcome.get("outcome") or "").lower()
            if "schema" in reason:
                self._evidence_stats["schema_rejections"] += 1
            elif "constraint" in reason:
                self._evidence_stats["constraint_rejections"] += 1
            elif "inbatch" in reason:
                self._evidence_stats["inbatch_rejections"] += 1
            elif "history" in reason:
                self._evidence_stats["history_rejections"] += 1
        self._evidence_stats["llm_calls"] += len(meta.get("llm_io") or [])
        self._evidence_stats["iterations_logged"] += 1
        self._evidence_stats["total_unexecuted"] += len(unexecuted_plan or [])
        if status == STATUS_INTERACTION_FAILURE:
            self._evidence_stats["interaction_failures"] += 1
        if status == STATUS_FALSIFIED:
            self._evidence_stats["falsified"] += 1
        if status == STATUS_GOAL_REACHED:
            self._evidence_stats["goal_reached"] += 1
        if status == STATUS_BUDGET_EXHAUSTED:
            self._evidence_stats["budget_exhausted"] += 1

    def _log_iteration(
        self,
        *,
        proposer: str,
        draw: float,
        q_before: float,
        q_after: float,
        accepted: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        executed: list[dict[str, Any]],
        unexecuted_plan: list[dict[str, Any]] | None,
        reward: float,
        meta: dict[str, Any],
        status: str,
        budget_remaining: int,
    ) -> None:
        iteration_record = {
            "iteration": self.iteration,
            "proposer": proposer,
            "draw": draw,
            "q_l_before": q_before,
            "q_l_after": q_after,
            "accepted": accepted,
            "rejected": rejected,
            "executed": executed,
            "unexecuted_plan": unexecuted_plan or [],
            "reward": reward,
            "weights": dict(self.weights),
            "batch_size": meta.get("batch_size"),
            "allow_lineage": meta.get("allow_lineage"),
            "gate_outcomes": meta.get("gate_outcomes"),
            "llm_io": meta.get("llm_io"),
            "status": status,
            "budget_remaining": budget_remaining,
        }
        if "request_failure" in meta:
            iteration_record["request_failure"] = meta["request_failure"]
        if meta.get("request_stopped"):
            iteration_record["request_stopped"] = True
        self.ledger.log_iteration(iteration_record)
        self._write_llm_interactions_file(
            self.iteration,
            meta,
            executed=executed,
            rejected=rejected,
            unexecuted_plan=unexecuted_plan,
            status=status,
            reward=reward,
            q_before=q_before,
            q_after=q_after,
        )
        self._accumulate_evidence(meta, executed, rejected, unexecuted_plan, status)

        for item in executed:
            # Status is global at the iteration level, but history/projection rows should
            # reflect the outcome of each executed candidate. Otherwise a single falsified
            # candidate marks the whole batch as Falsified and mislabels the earlier
            # non-falsifying candidates. Compute a per-item status so history.csv remains
            # faithful to the individual robustness values.
            item_rho = item.get("rho")
            try:
                rho_val = float(item_rho) if item_rho is not None else float("inf")
            except Exception:
                rho_val = float("inf")

            item_status = status
            if rho_val <= 0.0:
                item_status = STATUS_FALSIFIED
            elif status == STATUS_FALSIFIED:
                item_status = STATUS_RUNNING
            elif status == STATUS_GOAL_REACHED:
                threshold = self.parameters.get("robustness_threshold", 0.0)
                item_status = STATUS_GOAL_REACHED if rho_val <= threshold else STATUS_RUNNING
            elif status == STATUS_BUDGET_EXHAUSTED:
                item_status = STATUS_BUDGET_EXHAUSTED
            elif status == STATUS_INTERACTION_FAILURE:
                item_status = STATUS_INTERACTION_FAILURE

            projection = {
                "k": item.get("k"),
                "batch_id": item.get("batch_id"),
                "prompt_id": meta.get("prompt_id"),
                "proposal_idx": item.get("proposal_idx"),
                "proposer": item.get("proposer"),
                "lineage_step": item.get("lineage_step"),
                "rho": item.get("rho"),
                "est_r": item.get("est_r"),
                "reason": item.get("reason"),
                "input": item.get("input"),
                "metadata": item.get("metadata"),
                "status": item_status,
            }
            self.ledger.log_projection_row(projection)

    def propose(
        self, budget_remaining: int, *, should_stop: Callable[[], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str, float]:
        # Refresh from the ledger so REASON uses the last committed state.
        self._rehydrate_from_ledger()
        q_before = self.q_l
        accepted, rejected, meta, proposer, draw = self._reason(budget_remaining, should_stop=should_stop)
        self._pending_reason = {
            "q_before": q_before,
            "draw": draw,
            "proposer": proposer,
            "meta": meta,
            "rejected": rejected,
        }
        return accepted, rejected, meta, proposer, draw

    def observe(
        self, proposer: str, batch_id: int | None, candidates: list[dict[str, Any]],
        rewards: list[float], status: str, *, robustnesses: list[float] | None = None,
    ) -> None:
        if robustnesses is not None and len(robustnesses) != len(rewards):
            raise ValueError("Each executed reward must have a robustness value")
        # Align with the latest committed state before committing a new iteration.
        self._rehydrate_from_ledger()
        info = self._pending_reason or {
            "q_before": self.q_l,
            "draw": 0.0,
            "proposer": proposer,
            "meta": {},
            "rejected": [],
        }

        executed: list[dict[str, Any]] = []
        unexecuted_plan: list[dict[str, Any]] = []
        for index, (cand, reward) in enumerate(zip(candidates, rewards)):
            # Reward conversion can erase small positive values or move a
            # threshold boundary. Preserve actual monitor values when supplied.
            rho = float(robustnesses[index]) if robustnesses is not None else 1.0 - float(reward)
            entry = {
                "k": len(self.history) + len(executed) + 1,
                "input": cand.get("input"),
                "rho": rho,
                "lineage_step": cand.get("lineage_step", 0),
                "reason": cand.get("reason", ""),
                "proposer": proposer,
                "metadata": cand.get("metadata", {}),
                "batch_id": batch_id,
                "proposal_idx": cand.get("proposal_idx"),
                "est_r": cand.get("est_r"),
            }
            executed.append(entry)

        if len(rewards) < len(candidates):
            unexecuted_plan = candidates[len(rewards) :]

        self.history.extend(executed)
        reward_val = self._observe(proposer, executed)
        self.status = status if status != STATUS_RUNNING else self.status

        self._log_iteration(
            proposer=proposer,
            draw=info.get("draw", 0.0),
            q_before=info.get("q_before", self.q_l),
            q_after=self.q_l,
            accepted=candidates,
            rejected=info.get("rejected", []),
            executed=executed,
            unexecuted_plan=unexecuted_plan,
            reward=reward_val,
            meta=info.get("meta", {}),
            status=self.status,
            budget_remaining=self._execution_budget - len(self.history),
        )

        self.iteration += 1
        self._pending_reason = None

        if self.status != STATUS_RUNNING:
            self._emit_lineage_once()
            self._write_evidence_bundle(self.status, unexecuted_plan)

    def _write_llm_interactions_file(
        self,
        iteration: int,
        meta: dict[str, Any],
        *,
        executed: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        unexecuted_plan: list[dict[str, Any]] | None,
        status: str,
        reward: float,
        q_before: float,
        q_after: float,
    ) -> None:
        llm_io = meta.get("llm_io") if isinstance(meta, dict) else None
        if not llm_io:
            return

        out_dir = self.run_dir / "parsed" / "interactions"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"llm_interactions_step_{iteration:03d}.txt"

        now = datetime.now(timezone.utc)
        ts = now.timestamp()
        ts_iso = now.isoformat().replace("+00:00", "Z")
        client_params = self.parameters.get("client_parameters", {})

        lines: list[str] = []
        for idx, record in enumerate(llm_io):
            prompt = record.get("prompt", "")
            raw = record.get("raw", "")
            attempt_no = record.get("attempt", idx)
            context = dict(record.get("context") or {})
            context.update(
                {
                    "iteration": iteration,
                    "attempt": attempt_no,
                    "status": status,
                    "reward": reward,
                    "q_l_before": q_before,
                    "q_l_after": q_after,
                    "executed_count": len(executed),
                    "rejected_count": len(rejected),
                    "unexecuted_count": len(unexecuted_plan or []),
                }
            )

            # Prefer response-provided model/effort when available, fall back to configured defaults.
            model_logged = context.get("response_model") or client_params.get("model")
            effort_logged = (
                context.get("response_effort")
                or client_params.get("effort")
                or client_params.get("generating_reasoning", {}).get("effort")
            )

            fallback_id = f"{iteration}-{attempt_no}"
            if "request_attempt" in context:
                fallback_id += f"-{context['request_attempt']}"
            lines.append(f"file_path: {self.run_dir / 'llm_interactions.jsonl'}")
            lines.append(f"id: {context.get('id', fallback_id)}")
            lines.append(f"ts: {ts}")
            lines.append(f"ts_iso_utc: {ts_iso}")
            lines.append("jsonl_line: -")
            lines.append(f"run_id: {self.run_uuid}")
            lines.append(f"model_type: {client_params.get('model_type')}")
            lines.append(f"model: {model_logged}")
            lines.append(f"effort: {effort_logged if effort_logged is not None else '-'}")
            lines.append("prompt_type: generation")
            lines.append("prompt:")
            lines.append("---")
            lines.extend(prompt.splitlines())
            lines.append("response:")
            lines.append("---")
            if isinstance(raw, (dict, list)):
                try:
                    raw_text = json.dumps(raw, ensure_ascii=False, indent=2)
                except Exception:
                    raw_text = str(raw)
            else:
                raw_text = str(raw)
            lines.extend(str(raw_text).splitlines())
            lines.append("context:")
            lines.append("---")
            try:
                ctx_text = json.dumps(context, ensure_ascii=False, indent=2)
            except Exception:
                ctx_text = str(context)
            lines.extend(str(ctx_text).splitlines())
            lines.append("---")
            lines.append("")

        try:
            path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        except OSError:
            return
