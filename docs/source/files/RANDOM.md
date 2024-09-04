# Definition

The `Random` generator is a testing framework component designed to generate test cases using various random sampling
techniques.

## Main Components

### 1. Random (ZeroLevelGenerator)

- **Description**: The `Random` class implements a generator that creates tests by sampling from a model. By default,
  the model uses `Uniform` random search on the input space.
- **Key Points**:
    - Inherits from `ZeroLevelGenerator`.
    - Uses models like `Uniform`, `Halton`, and `LHS` for generating tests.
    - Provides methods to train the model and generate test cases.

### 2. Random_Model (Model)

- **Description**: The `Random_Model` class extends the `Model` class and provides a base for different random sampling
  techniques.
- **Key Points**:
    - Manages the random sampling function.
    - Provides methods to generate tests and predict objectives.
    - Can be extended to implement specific random sampling models.

### 3. Specific Random Sampling Models

- **Uniform**: Implements a random test model using uniform random sampling.
- **Halton**: Implements random sampling using a Halton sequence.
- **LHS**: Implements a random test model based on Latin hypercube sampling.

## Class Hierarchy and Relationships

    Random (ZeroLevelGenerator)
    │
    ├── Random_Model (Model)
    │   ├── Uniform (Random_Model)
    │   ├── Halton (Random_Model)
    │   └── LHS (Random_Model)
    └── stgem.generators.random.model
        ├── Uniform (Random_Model)
        ├── Halton (Random_Model)
        └── LHS (Random_Model)