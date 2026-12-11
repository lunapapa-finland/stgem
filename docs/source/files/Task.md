# Definition

This module provides an overview of various functions used for generating and falsifying tests for a system under test (
SUT). These functions utilize different generators and limits to create test scenarios and evaluate them against
specified conditions.

## Functions

All functions described here utilize the classes and methods provided by the stgem framework.

### as_TestGenerator

- **Description**: Converts a string or None into a corresponding TestGenerator object.
- **Key Points**:
    - Accepts a string or None and returns the appropriate TestGenerator instance.
    - Supports "None", "Random", "OGAN", "WOGAN", "Diffusion", "BO", or an existing TestGenerator instance.
    - Raises an exception if an unknown generator string is provided.

### falsify

- **Purpose**:
    - The `falsify` function aims to falsify an STL formula for a given system under test.
- **Use Cases**:
    - **Falsification Testing**: Getting falcified critical test immediately if it exists for fast testing purpose.
- **Key Points**:
    - Parameters include the `SystemUnderTest`, `STL.STL` object or STL fomula expression in `str` format, Number of
      execution, `Limit`, `TestGenerator`, and robustness threshold.
    - If both `n` and `limit` are specified, a ValueError is raised.
    - Combines the specified limit with `CriticalTestCount(1)` to stop when the first critical test is found.
    - Utilizes the `generate_critical_tests` function with specified parameters to perform the falsification.

### generate_critical_tests

- **Purpose**:
    - The `generate_critical_tests` function aims to identify critical tests that reveal specific issues or weaknesses
      in the SUT. It focuses on finding inputs that cause the system to violate certain properties defined by an STL
      formula.
- **Use Cases**:
    - **Falsification Testing**: When the objective is to find inputs that falsify a given specification or reveal
      critical faults in the SUT.
    - **Robustness Evaluation**: To test the robustness of the SUT by finding inputs that challenge the system's
      boundaries or operational limits.
- **Key Points**:
    - Uses the `ExploreExploitOneGoal` heuristic to balance exploration and exploitation during test generation.
    - Prioritizes finding inputs that meet specific robustness criteria or critical conditions.

### generate_tests_offline

- **Purpose**:
    - The `generate_tests_offline` function is designed to generate a set of tests for the SUT without considering the
      results of previous tests. It is a more straightforward approach to test generation that relies on predefined
      strategies to create diverse test cases.
- **Use Cases**:
    - **Exploratory Testing**: When you want to explore the behavior of the SUT across a broad range of inputs without
      specific goals for finding faults.
    - **Baseline Testing**: To establish a baseline set of tests that can be used for initial evaluations of the SUT.
- **Key Points**:
    - Supports various generation models like "Uniform", "LHS", and "Halton".
    - Ideal for generating a fixed number of test cases quickly.
    - Does not prioritize finding specific types of faults or critical conditions.
