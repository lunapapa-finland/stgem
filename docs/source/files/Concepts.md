# Concepts
This document gives a general overview of the concepts utilised in this library, details about the classes and functionality are described in the respective package pages.

## Features
A feature describes the inputs and outputs of a system under test. This includes the name, minimum and maximum values, and in some cases the length/duration, set (as in mathematics) and any other parameters that may be necessary for proper representation.

## Feature Vectors
A feature vector (referred to here as fv, ifv and ofv) is a vector defining the domains for inputs and outputs for the SUT. Feature Vectors consist of Features, as described above. These are the primary container for inputs and outputs.

## System Under Test (SUT)
A system under test is represented by a class that inherits from the base class `SystemUnderTest` (`stgem.sut`). A SUT is a deterministic function that maps an input to an output. Both inputs and outputs can be either vectors or discrete signals. The execution of this function is achieved by the method `execute_test` which takes implementation defined input as defined in the class method `from_ifv_to_testinput`, and returns its output which is passed to `from_testoutput_to_ofv`.

## Tasks
Tasks are the highest level API this library provides. They provide a "one function does it all" kind of approach. Their usage is fairly straightfoward, you provide a system to test, the formula, and budget and the function takes care of the rest.

Currently implemented tasks:
- falsify
- generate_critical_tests
- generate_tests_offline

## Test Heuristics

## Zero level generator
These generators are the underlying "engine" that power the testing, they generate the test inputs.

## Search Space

## Budgets
Budgets define the execution limits for the tasks.
Currently supported budgets:
- Executions
- Goal
- WallTime