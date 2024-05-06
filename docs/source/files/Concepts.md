# Concepts

## Feature Vectors
A Feature Vector (referred to here as fv, ifv and ofv) is a vector defining the domains for inputs and outputs for the SUT. Feature Vectors consist of Features, such as Real, Integer, Signal, or Categorical. Each of these features defines their maximum and minimum values and any other properties they many have.

## System Under Test (SUT)
A system under test is represented by a class that inherits from the base class `SystemUnderTest` (`stgem.sut`). A SUT is a deterministic function that maps an input to an output. Both inputs and outputs can be either vectors or discrete signals. The execution of this function is achieved by the method `execute_test` which takes implementation defined input as defined in the class method `from_ifv_to_testinput`, and returns its output which is passed to `from_testoutput_to_ofv`.

## Search Space

## Budgets