import json
from pathlib import Path

from stgem.testsuitegenerator.llm import LLMInLoop
from stgem.testsuitegenerator.parameters_inloop import get_LLM_inloop_parameters


def test_arch_comp_LLMGInLoop_smoke(tmp_path):
    # Configure a tiny budget and mock client for a fast smoke run.
    params = get_LLM_inloop_parameters("default")
    params["execution_budget"] = 3
    params["max_candidates"] = 2
    params["max_step"] = 2
    params["client_parameters"]["model_type"] = "mock"
    params["run_id"] = "inloop-smoke"

    ledger_path = tmp_path / "llm_inloop_ledger.jsonl"
    tsg = LLMInLoop(parameters=params, ledger_path=ledger_path)

    input_features = {
        "u": {
            "type": "PiecewiseConstantSignal",
            "min": -1.0,
            "max": 1.0,
            "control_point": 2,
            "duration": 1.0,
            "piece_durations": [0.5, 0.5],
        }
    }

    tsg.setup(input_features=input_features, output_features={})

    def evaluate(candidate: dict) -> float:
        # Deterministic reward for predictability in tests.
        return 0.5

    results = tsg.run(evaluate)

    assert len(tsg.history) <= params["execution_budget"]
    assert len(results) >= 1
    assert ledger_path.exists()
    # Ledger should contain header + at least one prompt/iteration record.
    with ledger_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    assert len(lines) >= 2

    # Each recorded candidate should carry input and est_r fields.
    for entry in tsg.history:
        assert "input" in entry
        assert "est_r" in entry
