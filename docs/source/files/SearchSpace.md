# Definition
The `SearchSpace` class represents an n-dimensional search space where every input (decision variable) is normalized in the interval [-1,1] and the output (objective) is normalized in the interval [0,1]. It is used for optimizing and evaluating input-output relationships within these normalized bounds.

## Class Inheritance
*SearchSpace*

### SearchSpace
- **Description**: Represents an n-dimensional search space where inputs are normalized in the interval [-1,1] and outputs in the interval [0,1].
- **Key Points**:
  - Initializes with optional input feature vector, input dimension, output dimension, constraint function, and random seed.
  - Provides methods for sampling valid inputs, recording normalized input-output pairs, and retrieving known inputs and outputs.
  - Manages state of random number generators for reproducibility.

- **Attributes**:
  - *input_vector* (FeatureVector): The input feature vector.
  - *input_dimension* (int): The dimension of the input space.
  - *output_dimension* (int): The dimension of the output space.
  - *constraint* (function): A function to constrain valid inputs.
  - *seed* (int): The seed for random number generation.
  - *I* (np.array): The matrix of recorded inputs.
  - *O* (np.array): The matrix of recorded outputs.
  - *rng* (np.random.RandomState): The random number generator.

- **Methods**:
  - `__init__(self, input_vector: FeatureVector = None, input_dimension: int = 0, output_dimension: int = 1, constraint=None, seed: int = None)`: Initializes the search space object.
  - `rng_state(self) -> dict`: Gets the current state of the random number generators.
  - `rng_state(self, value: dict)`: Sets the state of the random number generators.
  - `new_ifv(self) -> FeatureVector`: Creates a new input feature vector with the same features as the current one.
  - `is_valid(self, input: np.array) -> bool`: Checks if a given input is valid according to the `constraint` function.
  - `sample_input_space(self, max_trials=10000) -> np.array`: Samples a valid input from the input space.
  - `record_normalized(self, input: np.array, output: Union[np.array, float])`: Records a normalized input-output pair.
  - `record(self, ifv: FeatureVector, output: Union[np.array, float])`: Records an input-output pair by normalizing the input feature vector.
  - `known_inputs(self) -> np.array`: Returns the known inputs recorded so far.
  - `known_outputs(self) -> np.array`: Returns the known outputs recorded so far.

