# System Under Test
The class `SystemUnderTest` is an abstract class meant to be extended to wrap a system to be tested.

## Interface
Any inheriting classes should override the following methods:
- `new_ifv() -> FeatureVector`
  - This method should just return a fresh FeatureVector to be used by STGEM for inputs
- `new_ofv() -> FeatureVector`
  - Functionally the same as above, but for outputs.
- `from_ifv_to_testinput(input_fv: FeatureVector) -> any`
  - This method should transform the input_fv to a format your system can use, e.g. a list of floats.
- `from_testoutput_to_ofv(output: any) -> FeatureVector`
  - This method should transform the output from your system to a FeatureVector.
- `execute_test(input: any) -> any` (**not `execute_test_fv`**)
  - This method is responsible for actually executing the test on your system with the inputs given from STGEM and transformed by `from_ifv_to_testinput`.

## Existing implementations
This library provides an implementation for testing Matlab models/files, which can be used as a reference implementation for subsequent SUTs.