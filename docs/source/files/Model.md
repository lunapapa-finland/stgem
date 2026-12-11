# Definition
The `Model` represents the base class for various types of models used for generating and evaluating tests within a given search space. It provides a standardized way to define and interact with models, including generating tests, predicting objectives, and managing parameters. Its concrete instances mentioned below will be used in the concrete instances of `ZeroGenerator`, more detials can be found in the corresponding sections.

## Interface
All classes inherit from the abstract base class `Model` and follow the interface described below. This means they must include the attributes and methods defined below, some of which are already provided by the base class, while others need to be implemented by subclasses.

- **Attributes**:
  - `default_parameters` (dict): A dictionary of default parameters for the model.
  - `search_space` (SearchSpace): The search space within which the model operates.
  - `parameters` (dict): A dictionary of parameters for the model, merged with default parameters.

- **Methods**:
  - `__init__(self, parameters: dict = None)`: Initializes the model with optional parameters.
  - `__getattr__(self, name)`: Retrieves parameter values.
  - `generate_test(self, N: int = 1)`: Generates N random tests. Subclasses need to implement this method.
  - `predict_objective(self, test)`: Predicts the objective function value of the given tests. Subclasses need to implement this method.
  - `setup(self, search_space: SearchSpace)`: Sets up the model with the specified search space.
  - `reset(self)`: Resets the model.
  - `train_with_batch(self, dataX, dataY)`: Trains the model with a batch of data.

## Class Inheritance
`Model`
   - `Random_Model(Model)`
      - `Uniform(Random_Model)`
      - `Halton(Random_Model)`
      - `LHS(Random_Model)`
   - `WOGAN_Model(Model)`
      - `WOGAN_RandomModel(WOGAN_Model)`
   - `OGAN_Model(Model)`
   - `GP_Model(Model)`

### Random_Model
- **Description**: A model that generates random tests based on different random sampling techniques.
- **Key Points**:
  - It serves as a base class for various random sampling methods like Uniform, Halton, and LHS.
  - Subclasses need to implement the `generate_test` and `predict_objective` methods.

#### Uniform
- **Description**: A subclass of `Random_Model` that generates tests using uniform random sampling.
- **Key Points**:
  - Generates tests with uniformly distributed random samples.
  - Suitable for simple and evenly distributed test generation.

#### Halton
- **Description**: A subclass of `Random_Model` that generates tests using Halton sequences.
- **Key Points**:
  - Uses low-discrepancy sequences for test generation.
  - Provides better coverage of the search space compared to uniform sampling.

#### LHS
- **Description**: A subclass of `Random_Model` that generates tests using Latin Hypercube Sampling.
- **Key Points**:
  - Ensures that the entire range of each parameter is sampled.
  - Useful for creating evenly distributed test sets with a smaller number of samples.

### WOGAN_Model
- **Description**: A model that integrates Wasserstein Generative Adversarial Networks (WGAN) for test generation.
- **Key Points**:
  - Utilizes WGANs to generate realistic and diverse test cases.
  - Requires implementation of `generate_test` and `predict_objective` methods.

#### WOGAN_RandomModel
- **Description**: A subclass of `WOGAN_Model` that incorporates random sampling techniques.
- **Key Points**:
  - Combines WGAN-based generation with random sampling methods.
  - Provides flexibility in generating diverse test cases.

### GP_Model
- **Description**: A Gaussian process surrogate of the objective, used by the `BayesianOptimization`
  generator.
- **Key Points**:
  - Predicts both the mean and the standard deviation of the objective.
  - `generate_test` samples uniformly; the samples are candidates for the acquisition function.

### OGAN_Model
- **Description**: A model that uses general Generative Adversarial Network (GAN) for test generation.
- **Key Points**:
  - Employs GANs to create complex and varied test cases.
  - Requires implementation of `generate_test` and `predict_objective` methods.
