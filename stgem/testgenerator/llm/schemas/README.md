What the three JSONs are (and how they map to your two scenarios)

stgem.candidate – used every step in Scenario 1 (LLM as a generator). The LLM returns candidate_inputs + optional estimated_robustness.
This corresponds to your “Iteration 1/2 candidate IO” text. 

LLM as a generato

stgem.policy_update – used at cadence (after each policy_update_frequency LLM steps) in both scenarios. The LLM replies with {summary, updated_policy, discipline_updates}.
This is your “after first … send extra prompt … what policy it used / updated …” block.

stgem.policy – the full, versioned policy snapshot. In Scenario 2 it drives the local sampler; in Scenario 1 you still keep it for auditing (so you can see incremental changes over time), even if it doesn’t yet change per-step generation. 

LLM as a hyperheuristic generat…