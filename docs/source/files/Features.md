# Features
Features represent the input and output definitions for systems under test. They take various forms, listed below.

## Interface
All features inherit the abstract base class `Feature` and implement the following interface.
- `_default_values`
  - This should return a default value for the feature, for most this is just the minimum value of the feature.
- `_from_normalized_value`
  - This should return the denormalized value that is calculated from a normalized value in the range [-1, 1].
- `_normalized_value`
  - This should normalize the value into the range [-1, 1].
- `make_canonical`
  - This should return the "canonical" form of the data, e.g. for signals this returns a nested list with timestamps as the first element, and samples as the second.