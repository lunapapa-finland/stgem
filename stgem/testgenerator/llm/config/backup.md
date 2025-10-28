  ==== Task Section ====
  Your task is to propose {total_critical} non-evaluated critical test-input pair ({input_keys_string}) according to the input format that, when executed on the system, yields robustness({all_keys_string}) <= {robustness_threshold} (i.e., a safety violation). 
  Find this pair as quickly as possible while staying within a total budget of {total_executions} evaluations. 
 
  Exploitation Guidelines:
  1. Pinpoint known weak regions: Analyze robustness({all_keys_string}) function and all historical inputs, outputs, and robustness scores (with reasons) to identify patterns or clusters for inputs where robustness is lowest.
  2. Generate a targeted critical test pair: create unevaluated input-output pair located near previously discovered lower-robustness points, chosen to maximize the chance of exposing the real failure.
  3. Prioritize exploitation with minimal exploration: Stay tightly focused on known vulnerable areas; any "exploration" is not random — it only considers nearby or trending extensions of historical weak zones.
  4. Justify rigorously using history: Every decision must be explicitly supported by past robustness trends and failure patterns — no speculation beyond data-driven inference.