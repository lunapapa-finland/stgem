# Definition

The `TestGenerator` represents the base class for all generators used in the testing framework. It provides a structured
way to set up and execute generation algorithms, managing models and the search space to generate new test cases.

## Interface

All classes inherit from the abstract base class `TestGenerator` and follow the interface described below. This means
they must include the attributes and methods defined below, some of which are already provided by the base class, while
others need to be implemented by subclasses.

- **Attributes**:
    - `models` (List[Model]): List of models used by the generator. If the `model` argument is left to `None`, then a
      default model is created using the `model_parameters` argument. If `model_parameters` is also `None`, then the
      model's constructor will use default parameters. If the algorithm does not utilize models, these arguments can be
      left unspecified. At most one of `model_factory`, `model`, and `models` can equal not `None`. The value which is
      not `None` determines the model initialization. If `model_factory` is not `None`, it should be a function that
      returns instances of the `Model` class when called without arguments. If `model` is not `None`, then it should be
      an instance of the `Model` class, and all the required `Model` classes will be clones of this instance.
      If `models` is not `None`, then it should be a list of instances of the `Model` class to be used as models.
    - `parameters` (dict): Parameters for the generator, merged with default parameters.
    - `performance` (list): List to track performance metrics.
    - `search_space` (SearchSpace): The search space for the generator.
    - `setup_done` (bool): Indicates if the setup has been completed.

- **Methods**:
    - `__init__(self, models: List[Model] = None, parameters: dict = None, input_dimension: int = 0, search_space: SearchSpace = None)`:
      Initializes the generator with optional models, parameters, input dimension, and search space.
    - `__str__(self)`: Returns the name of the generator.
    - `setup(self, search_space: SearchSpace)`: Sets up the generator with a search space. This method is to be called
      from the constructor. The `setup` method needs to be idempotent meaning that calling it several times results in
      the same outcome. It is mandatory to call the parent class `setup` method with the search space when
      extending `TestGenerator`.
    - `__getattr__(self, name)`: Gets an attribute from parameters if it exists.
    - `initialize(self)`: Any initialization that does not naturally go into the `setup` method should go here. This is
      a good place to put resource-heavy initialization tasks. In this way several `TestGenerator` objects can be
      initialized and set up in advance without significant resource penalties.
    - `finalize(self)`: This can be used for cleanup tasks as after this the `TestGenerator` object is no longer used.
    - `get_models(self, *args, **kwargs)`: Returns the models based on indices.
    - `train(self, I: np.array, O: np.array, remaining: float = 1.0)`: Trains the generator with input and output
      arrays.
    - `train_on_search_space(self, remaining: float = 1.0)`: Trains the generator on the search space.
    - `generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float]`: Generates the next normalized
      input vector.
    - `generate_next(self, remaining: float = 1.0) -> tuple[FeatureVector, float]`: Generates the next input feature
      vector.

## Class Inheritance

A concrete generator, especially one utilizing machine learning algorithms, can make use of so-called models. Models
correspond to instances of the `Model` class, and their usage is internal to the generator class. The concrete
generators mentioned below will be explained in more details in the corresponding sections.

`TestGenerator`

- `BayesianOptimization(TestGenerator)`
- `OGAN(TestGenerator)`
- `Random(TestGenerator)`
- `WOGAN(TestGenerator)`



