# Definition
The `SystemUnderTest` represents the interface between the system being tested and the testing framework. It provides a standardized way to interact with different types of systems, including executing tests and converting between feature vectors and test inputs/outputs.

## Interface
All classes inherit from the abstract base class `SystemUnderTest` and follow the interface described below. This means they must include methods defined below, all need to be implemented by subclasses.

- **Methods**:
  - `new_ifv(self) -> FeatureVector`: Creates a new input feature vector.
  - `new_ofv(self) -> FeatureVector`: Creates a new output feature vector.
  - `from_ifv_to_testinput(self, input_fv: FeatureVector)`: Converts an input feature vector to a test input.
  - `from_testouput_to_ofv(self, output) -> FeatureVector`: Converts a test output to an output feature vector.
  - `execute_test_fv(self, input_fv: FeatureVector) -> FeatureVector`: Executes a test using the input feature vector and returns the output feature vector.
  - `execute_test(self, test_input)`: Executes the test with the given input.
  - `reset_system(self)`: Resets the system (method to be implemented).
  - `execute_test_step_fv(self, input_fv: FeatureVector, step: int)`: Executes a test step using the input feature vector.

## Class Inheritance
`SystemUnderTest`
   - `PythonFunctionSystemUnderTest(SystemUnderTest)`
   - `Matlab(SystemUnderTest)`
   - `FMU(SystemUnderTest)`

### PythonFunctionSystemUnderTest
- **Description**: Implements the `SystemUnderTest` interface for a Python function.
- **Key Points**:
  - Converts a Python function into a standardized `SystemUnderTest` by mapping the function's annotations to input and output features.
  - Ensures all input values are annotated and a return value is specified.
  - Provides methods to execute tests and convert between feature vectors and function inputs/outputs.

### Matlab
- **Description**: Implements the `SystemUnderTest` interface for using Matlab m-files or Simulink models.
- **Key Points**:
  - Supports both Matlab functions and Simulink models.
  - Initializes the Matlab engine and sets up the model for execution.
  - Provides methods to convert between feature vectors and Matlab inputs/outputs, and to execute tests in Matlab.

### FMU
- **Description**: Implements the `SystemUnderTest` interface for testing Functional Mock-up Units (FMUs) using the FMI interface.
- **Key Points**:
  - Handles both co-simulation and model exchange FMUs.
  - Extracts model information and sets up the FMU for execution.
  - Provides methods to convert between feature vectors and FMU inputs/outputs, and to execute tests using the FMU.
