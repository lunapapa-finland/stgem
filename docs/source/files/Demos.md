# Demonstration files

## [Complete `stgem` Workflow: AFC Benchmark Falsification](files/Demo2.md)

We demonstrate a falsification workflow using `stgem` on the Automotive Fuel Control (AFC) benchmark. This demo shows the complete pipeline from model configuration through test generation to result analysis, providing both a reference implementation for research and a practical starting point for using the framework.

This demonstration presents a comprehensive end-to-end falsification methodology within the `stgem` framework:

1. **Model Integration**: Configuration of the AFC benchmark leveraging MATLAB/Simulink Python integration to show `stgem`'s compatibility with established modeling environments (refer to `stgem/systems` for additional supported environments)
2. **Test Generation**: Implementation of the Online Generative Adversarial Network (OGAN) generator to find counterexamples to safety requirements (also known as falsification)
3. **Safety Requirement Specification**: Formalization of the AFC29 signal temporal logic formula (the safety requirement)
4. **Systematic Analysis**: Visualization and analysis of results gathered by the test generator

## [`stgem` API Demonstration: Core Components and Workflows](files/Demo3.md)

This notebook demonstrates the fundamental building blocks of the `stgem` framework through practical examples. We explore feature vectors, signal processing, test generation algorithms, and various testing workflows to provide a comprehensive understanding of the framework's capabilities.
