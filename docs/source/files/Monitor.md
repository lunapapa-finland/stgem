# Definition
The `Monitors` represent tools used to evaluate certain properties or metrics of a system under test, such as robustness of signal traces against temporal logic specifications.

## Interface
All classes inherit from the abstract base class `Monitor`. All classes inherit from the abstract base class `Monitor` and follow the interface described below. This means they must include methods defined below, all need to be implemented by subclasses.

- **Methods**:
  - `__call__`: Returns the evaluation of the monitor using the given feature vector or dictionary.



## Class Inheritance
`Monitor`
   - `STLRobustness(Monitor)`

### STLRobustness
- **Description**: Provides scaled and unscaled STL robustness for an STL formula.
- **Key Points**:
  - Support converting formula in string format to `STL.STL` object using `pystl.stlParser`
  - By default, robustness is not scaled, but if `scale` is `True` and variable ranges are specified, robustness is scaled to [0, 1].
  - The `strict_horizon_check` parameter controls if an exception is raised if the signal is too short to determine the truth value of the formula.
  - *The `epsilon` parameter can be added to positive robustness values to make falsification harder, encouraging models to produce non-positive robustness.*
  - Implements methods to evaluate robustness for both feature vectors and dictionaries.

