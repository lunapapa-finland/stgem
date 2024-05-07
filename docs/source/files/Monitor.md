# Monitor
The monitor provides the objective function that calculates the fitness of a given test.

## Interface
All monitors inherit the abstract base class `Monitor`. The only method a monitor needs to provide is a `__call__` override that returns the fitness for a given input & output.