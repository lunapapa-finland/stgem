# Definition
Limits represent quantities that track available resources or achievement of goals. Each quantity starts at 0 and has a positive upper limit. Quantities are updated either by external calls or automatically(wall_time), and the remaining quantity is reported on a scale from 0 to 1.

## Interface
All classes inherit from the abstract base class `Limit` and follow the interface described below. This means they must include the attributes and methods defined below, some of which are already provided by the base class, while others need to be implemented by subclasses.

- **Attributes**:
  - *default_quantities* (list): Default quantities to be tracked.
  - *quantities* (dict): Dictionary to keep track of current quantities.
  - *limits* (dict): Dictionary to keep track of upper limits for each quantity.
  - *report* (dict): Dictionary of functions to report the current state of each quantity.

- **Methods**:
  - `__init__(self, limits: dict[str, float | int] = None)`: Initializes the limit object.
  - `__and__(self, other)`: Combines the current limit instance with another limit instance to create a `CombinedLimit`.
  - `start(self)`: Placeholder method to be overridden by subclasses.
  - `update_limits(self, limits: dict[str, float | int])`: Updates the limits for the quantities.
  - `add(self, quantity: str, amount: float | int = 1)`: Adds an amount to the specified quantity.
  - `used(self)`: Returns the usage ratio of each quantity as a number in [0,1].
  - `remaining(self)`: Returns the minimum remaining quantity among all quantities as a number in [0,1].
  - `resources_remaining(self)`: Placeholder method to return the remaining resources. To be overridden by subclasses.
  - `goals_remaining(self)`: Placeholder method to return the remaining goals. To be overridden by subclasses.
  - `finished(self)`: Checks if any of the quantities are used up.

## Class Inheritance
*Limit*
  - *ResourceLimit(Limit)*
  - *GoalLimit(Limit)*
  - *CombinedLimit(Limit)*

### ResourceLimit
- **Description**: Tracks available resources for test heuristics. Resources can be consumed by external calls or automatically.
- **Key Points**:
  - Tracks resources such as generated tests, executed tests, execution time, generation time, training time, and wall time.
  - Wall time is automatically consumed once the `start` method is called.
  - Provides methods to start tracking wall time and to report remaining resources.

### GoalLimit
- **Description**: Tracks the achievement of specific goals.
- **Key Points**:
  - Tracks goals such as the number of critical tests encountered.
  - Provides methods to report remaining goals.

### CombinedLimit
- **Description**: Combines several limit objects, ensuring separate tracking of resources and goals.
- **Key Points**:
  - Combines `ResourceLimit` and `GoalLimit` objects.
  - Provides methods to start all limits, update limits, and report used and remaining quantities.
  - Ensures that resources and goals are tracked separately.


