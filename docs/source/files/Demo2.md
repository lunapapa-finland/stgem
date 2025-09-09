# Complete `stgem` Workflow: AFC Benchmark Falsification

We demonstrate a falsification workflow using `stgem` on the Automotive Fuel Control (AFC) benchmark. This demo shows the complete pipeline from model configuration through test generation to result analysis, providing both a reference implementation for research and a practical starting point for using the framework.

This demonstration presents a comprehensive end-to-end falsification methodology within the `stgem` framework:

1. **Model Integration**: Configuration of the AFC benchmark leveraging MATLAB/Simulink Python integration to show `stgem`'s compatibility with established modeling environments (refer to `stgem/systems` for additional supported environments)
2. **Test Generation**: Implementation of the Online Generative Adversarial Network (OGAN) generator to find counterexamples to safety requirements (also known as falsification)
3. **Safety Requirement Specification**: Formalization of the AFC29 signal temporal logic formula (the safety requirement)
4. **Systematic Analysis**: Visualization and analysis of results gathered by the test generator

## Imports


```python
import pandas as pd

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.limit import TestCount
from stgem.system.matlab import Matlab
from stgem.task import falsify
from stgem.testgenerator.ogan import OGANGenerator
from stgem.rng import RandomNumberGenerator
```

## Model and Safety Requirement Setup

We configure the AFC benchmark to demonstrate STGEM's ability to handle realistic automotive control scenarios. Our configuration choices reflect common testing challenges in the automotive domain:

**Input Signal Design:**
- **THROTTLE**: A piecewise constant signal with 10 segments of 5 seconds each (0 to 61.2) to model driver behavior with discrete throttle positions
- **ENGINE**:A single 50-second constant RPM signal (900 to 1100) to focus the search on throttle-induced dynamics

**Output Monitoring:**
- **MU**: We monitor the fuel-to-air ratio deviation (-1 to 1)
- **MODE**: We track the engine operating mode (0 to 1)

**Safety Requirement (AFC29):**
1. The time window (11-45 seconds) when monitoring occurs
2. The trigger conditions (rapid throttle transitions between low < 8.8 and high > 40.0 within 0.10 seconds)
3. The safety response requirement (fuel-to-air ratio |MU| must stay < 0.008 for 1-5 seconds after the transition)


```python
powertrain = Matlab(
    init_model_file="afc/init_powertrain",
    model_file="afc/run_powertrain",
    inputs=FeatureVector(features=[
      PiecewiseConstantSignal(
        name="THROTTLE",
        min_value=0, max_value=61.2,
        piece_durations=[5] * 10, sampling_period=0.001), 
      PiecewiseConstantSignal(
        name="ENGINE",
        min_value=900, max_value=1100,
        piece_durations=[50], sampling_period=0.001)
    ]),
    outputs=FeatureVector(features=[
      Signal("MU", min_value=-1, max_value=1), 
      Signal("MODE", min_value=0, max_value=1)
    ])
)
safety_requirement = """
 always[11,45](
  ( (THROTTLE <  8.8) and (eventually[0,0.10](THROTTLE > 40.0)) or 
    (THROTTLE > 40.0) and (eventually[0,0.10](THROTTLE < 8.8))
  ) -> always[1,5](|MU| < 0.008)) 
"""
```

## Automated Falsification Using OGAN

We employ the Online Generative Adversarial Network (OGAN) algorithm for test generation for this demonstration (refer to `stgem/testgenerators` for more test generators)

**Falsification Configuration:**
We configure the search with a budget of 350 test executions. The fixed seed (2025) ensures reproducibility for validation and result replication.

**Output Data Structures:**
This execution produces three key data structures:
- **counterexamples**: All falsifying tests
- **tests**: All tests (including those that did not falsify the requirement)
- **generator**: Trained test generator

This approach provides automated falsification through a data-driven process for cyber-physical systems.


```python
counterexamples, tests, generator = falsify(sut=powertrain, formula=safety_requirement, 
    limit=TestCount(350), exploit_generator=OGANGenerator(), seed=2025)
```

    
    Attempting to falsify 
     always[11,45](
      ( (THROTTLE <  8.8) and (eventually[0,0.10](THROTTLE > 40.0)) or 
        (THROTTLE > 40.0) and (eventually[0,0.10](THROTTLE < 8.8))
      ) -> always[1,5](|MU| < 0.008)) 
     using ExploreExploitOneGoal(Random Generator,OGAN Generator) 


    |████████████████████████████████████████| 100% in 41.9s (0.02%/s) 
    2 tests generated and executed in 41.90 seconds, 0.05 tests/s.
    Found 1 counterexample for formula 
     always[11,45](
      ( (THROTTLE <  8.8) and (eventually[0,0.10](THROTTLE > 40.0)) or 
        (THROTTLE > 40.0) and (eventually[0,0.10](THROTTLE < 8.8))
      ) -> always[1,5](|MU| < 0.008)) 
    .
    
     idx generator  robustness  estimated_robustness                                                                                                                                                                                                THROTTLE                 ENGINE                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               MU                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             MODE
       2    Random         0.0                   1.0 [[49.024754899430086, 2.55313993650757, 47.090821762594075, 0.19407234542400786, 17.919934793427984, 37.387957159212995, 55.87727635494355, 18.36703829037176, 15.214236564247448, 40.783196820083724]] [[1097.5065821719631]] [[[0.0, 5.1062559083387753e-05, 0.00010212511816677551, 0.00015318767725016325, 0.00037792254964991406, 0.0006026574220496649, 0.0008273922944494157, 0.000999999999999993, 0.001, 0.001000000000000014, 0.0010808462604004346, 0.0011616925208008553, 0.001242538781201276, 0.0013233850416016968, 0.0016467700832033796, 0.0019701551248050625, 0.0022935401664067453, 0.002616925208008428, 0.0034418212878752565, 0.004266717367742085, 0.005091613447608913, 0.0059165095274757405, 0.0072809975108154915, 0.008645485494155242, 0.01, 0.010084020118188491, 0.010168040236376982, 0.010252060354565473, 0.010527860941946098, 0.010803661529326722, 0.011079462116707347, 0.011355262704087972, 0.012138320606518075, 0.012921378508948178, 0.01370443641137828, 0.014487494313808384, 0.015, 0.015512505686191615, 0.01602501137238323, 0.016537517058574848, 0.017050022744766462, 0.018848353934947826, 0.02, 0.02008842366752464, 0.02017684733504928, 0.02026527100257392, 0.02055552880932431, 0.020845786616074696, 0.021136044422825084, 0.02142630222957547, 0.022101911233910258, 0.022777520238245044, 0.02345312924257983, 0.024128738246914617, 0.025, 0.025871261753085385, 0.02674252350617077, 0.027613785259256153, 0.028485047012341537, 0.03, 0.030104592965511788, 0.030209185931023577, 0.030313778896535366, 0.030659483079206958, 0.03100518726187855, 0.031350891444550145, 0.03169659562722174, 0.03249886684102141, 0.03330113805482107, 0.03410340926862074, 0.034905680482420404, 0.035, 0.0350943195175796, 0.0351886390351592, 0.0352829585527388, 0.0362261537285348, 0.037169348904330796, 0.03811254408012679, 0.03905573925592279, 0.04, 0.0401243113477731, 0.040248622695546195, 0.04037293404331929, 0.04078432348875394, 0.04119571293418858, 0.04160710237962323, 0.042018491825057874, 0.04290608947309451, 0.043793687121131145, 0.04468128476916778, 0.045, 0.04531871523083222, 0.045637430461664436, 0.045956145692496654, 0.04702788959529969, 0.04809963349810272, 0.049171377400905755, 0.05, 0.050142875505368514, 0.050285751010737026, ...], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...]]] [[[0.0, 5.1062559083387753e-05, 0.00010212511816677551, 0.00015318767725016325, 0.00037792254964991406, 0.0006026574220496649, 0.0008273922944494157, 0.000999999999999993, 0.001, 0.001000000000000014, 0.0010808462604004346, 0.0011616925208008553, 0.001242538781201276, 0.0013233850416016968, 0.0016467700832033796, 0.0019701551248050625, 0.0022935401664067453, 0.002616925208008428, 0.0034418212878752565, 0.004266717367742085, 0.005091613447608913, 0.0059165095274757405, 0.0072809975108154915, 0.008645485494155242, 0.01, 0.010084020118188491, 0.010168040236376982, 0.010252060354565473, 0.010527860941946098, 0.010803661529326722, 0.011079462116707347, 0.011355262704087972, 0.012138320606518075, 0.012921378508948178, 0.01370443641137828, 0.014487494313808384, 0.015, 0.015512505686191615, 0.01602501137238323, 0.016537517058574848, 0.017050022744766462, 0.018848353934947826, 0.02, 0.02008842366752464, 0.02017684733504928, 0.02026527100257392, 0.02055552880932431, 0.020845786616074696, 0.021136044422825084, 0.02142630222957547, 0.022101911233910258, 0.022777520238245044, 0.02345312924257983, 0.024128738246914617, 0.025, 0.025871261753085385, 0.02674252350617077, 0.027613785259256153, 0.028485047012341537, 0.03, 0.030104592965511788, 0.030209185931023577, 0.030313778896535366, 0.030659483079206958, 0.03100518726187855, 0.031350891444550145, 0.03169659562722174, 0.03249886684102141, 0.03330113805482107, 0.03410340926862074, 0.034905680482420404, 0.035, 0.0350943195175796, 0.0351886390351592, 0.0352829585527388, 0.0362261537285348, 0.037169348904330796, 0.03811254408012679, 0.03905573925592279, 0.04, 0.0401243113477731, 0.040248622695546195, 0.04037293404331929, 0.04078432348875394, 0.04119571293418858, 0.04160710237962323, 0.042018491825057874, 0.04290608947309451, 0.043793687121131145, 0.04468128476916778, 0.045, 0.04531871523083222, 0.045637430461664436, 0.045956145692496654, 0.04702788959529969, 0.04809963349810272, 0.049171377400905755, 0.05, 0.050142875505368514, 0.050285751010737026, ...], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, ...]]]
    
    2 tests generated and executed in 41.90 seconds, 0.05 tests/s.
    Found 1 counterexample for formula 
     always[11,45](
      ( (THROTTLE <  8.8) and (eventually[0,0.10](THROTTLE > 40.0)) or 
        (THROTTLE > 40.0) and (eventually[0,0.10](THROTTLE < 8.8))
      ) -> always[1,5](|MU| < 0.008)) 
    .
    
     idx generator  robustness  estimated_robustness                                                                                                                                                                                                THROTTLE                 ENGINE                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               MU                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             MODE
       2    Random         0.0                   1.0 [[49.024754899430086, 2.55313993650757, 47.090821762594075, 0.19407234542400786, 17.919934793427984, 37.387957159212995, 55.87727635494355, 18.36703829037176, 15.214236564247448, 40.783196820083724]] [[1097.5065821719631]] [[[0.0, 5.1062559083387753e-05, 0.00010212511816677551, 0.00015318767725016325, 0.00037792254964991406, 0.0006026574220496649, 0.0008273922944494157, 0.000999999999999993, 0.001, 0.001000000000000014, 0.0010808462604004346, 0.0011616925208008553, 0.001242538781201276, 0.0013233850416016968, 0.0016467700832033796, 0.0019701551248050625, 0.0022935401664067453, 0.002616925208008428, 0.0034418212878752565, 0.004266717367742085, 0.005091613447608913, 0.0059165095274757405, 0.0072809975108154915, 0.008645485494155242, 0.01, 0.010084020118188491, 0.010168040236376982, 0.010252060354565473, 0.010527860941946098, 0.010803661529326722, 0.011079462116707347, 0.011355262704087972, 0.012138320606518075, 0.012921378508948178, 0.01370443641137828, 0.014487494313808384, 0.015, 0.015512505686191615, 0.01602501137238323, 0.016537517058574848, 0.017050022744766462, 0.018848353934947826, 0.02, 0.02008842366752464, 0.02017684733504928, 0.02026527100257392, 0.02055552880932431, 0.020845786616074696, 0.021136044422825084, 0.02142630222957547, 0.022101911233910258, 0.022777520238245044, 0.02345312924257983, 0.024128738246914617, 0.025, 0.025871261753085385, 0.02674252350617077, 0.027613785259256153, 0.028485047012341537, 0.03, 0.030104592965511788, 0.030209185931023577, 0.030313778896535366, 0.030659483079206958, 0.03100518726187855, 0.031350891444550145, 0.03169659562722174, 0.03249886684102141, 0.03330113805482107, 0.03410340926862074, 0.034905680482420404, 0.035, 0.0350943195175796, 0.0351886390351592, 0.0352829585527388, 0.0362261537285348, 0.037169348904330796, 0.03811254408012679, 0.03905573925592279, 0.04, 0.0401243113477731, 0.040248622695546195, 0.04037293404331929, 0.04078432348875394, 0.04119571293418858, 0.04160710237962323, 0.042018491825057874, 0.04290608947309451, 0.043793687121131145, 0.04468128476916778, 0.045, 0.04531871523083222, 0.045637430461664436, 0.045956145692496654, 0.04702788959529969, 0.04809963349810272, 0.049171377400905755, 0.05, 0.050142875505368514, 0.050285751010737026, ...], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...]]] [[[0.0, 5.1062559083387753e-05, 0.00010212511816677551, 0.00015318767725016325, 0.00037792254964991406, 0.0006026574220496649, 0.0008273922944494157, 0.000999999999999993, 0.001, 0.001000000000000014, 0.0010808462604004346, 0.0011616925208008553, 0.001242538781201276, 0.0013233850416016968, 0.0016467700832033796, 0.0019701551248050625, 0.0022935401664067453, 0.002616925208008428, 0.0034418212878752565, 0.004266717367742085, 0.005091613447608913, 0.0059165095274757405, 0.0072809975108154915, 0.008645485494155242, 0.01, 0.010084020118188491, 0.010168040236376982, 0.010252060354565473, 0.010527860941946098, 0.010803661529326722, 0.011079462116707347, 0.011355262704087972, 0.012138320606518075, 0.012921378508948178, 0.01370443641137828, 0.014487494313808384, 0.015, 0.015512505686191615, 0.01602501137238323, 0.016537517058574848, 0.017050022744766462, 0.018848353934947826, 0.02, 0.02008842366752464, 0.02017684733504928, 0.02026527100257392, 0.02055552880932431, 0.020845786616074696, 0.021136044422825084, 0.02142630222957547, 0.022101911233910258, 0.022777520238245044, 0.02345312924257983, 0.024128738246914617, 0.025, 0.025871261753085385, 0.02674252350617077, 0.027613785259256153, 0.028485047012341537, 0.03, 0.030104592965511788, 0.030209185931023577, 0.030313778896535366, 0.030659483079206958, 0.03100518726187855, 0.031350891444550145, 0.03169659562722174, 0.03249886684102141, 0.03330113805482107, 0.03410340926862074, 0.034905680482420404, 0.035, 0.0350943195175796, 0.0351886390351592, 0.0352829585527388, 0.0362261537285348, 0.037169348904330796, 0.03811254408012679, 0.03905573925592279, 0.04, 0.0401243113477731, 0.040248622695546195, 0.04037293404331929, 0.04078432348875394, 0.04119571293418858, 0.04160710237962323, 0.042018491825057874, 0.04290608947309451, 0.043793687121131145, 0.04468128476916778, 0.045, 0.04531871523083222, 0.045637430461664436, 0.045956145692496654, 0.04702788959529969, 0.04809963349810272, 0.049171377400905755, 0.05, 0.050142875505368514, 0.050285751010737026, ...], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, ...]]]


## Saving and Loading the Results

For later analysis, the counterexamples (falsifying test cases) are saved to a pickle file. This approach preserves the complete DataFrame structure including all signal data, metadata, and test execution information.

Loading the pickled data recreates the exact DataFrame that was saved, allowing seamless continuation of analysis work.


```python
# Saving the results in a pickle file
counterexamples.to_pickle("powertrain.pkl")
```


```python
# Loading the results as a pandas dataframe
counterexamples = pd.read_pickle("powertrain.pkl")
```

## Results Analysis and Plotting

This section analyzes and visualizes the test results to understand the system behavior and identify patterns in the falsifications.

**Data Exploration:**
The `tests` DataFrame contains all executed test cases with their inputs, outputs, and evaluation results, providing insight into the search process. The `counterexamples` DataFrame focuses specifically on the test cases that violated the safety requirement.

**Visualization Approach:**
The plotting function creates dual-axis plots that overlay:
- **THROTTLE signal** (blue, left y-axis): Shows the input throttle commands over time
- **MU signal** (green, right y-axis): Shows the resulting fuel-to-air ratio deviation
- **Requirement window** (orange shading): Highlights the critical time period [11,45] seconds
- **Safety bounds** (red dashed lines): Mark the ±0.008 limits for |MU|

**Violation Detection:**
For each counterexample, the analysis automatically detects and reports:
- The specific |MU| values that exceeded the 0.008 threshold
- Whether the throttle exhibited the required transition pattern (low ↔ high)
- The exact throttle values that triggered the safety requirement evaluation

```python
tests.head()
```

```python
counterexamples.head()
```

```python
import pylab as plt


def plot_signals(throttle, mu, i=1):
        fig, ax1 = plt.subplots()
        X_throttle, Y_throttle = throttle.synthesize_signal()
        ax1.plot(X_throttle, Y_throttle)
        ax1.autoscale()
        ax1.grid()
        ax1.set_title("Powertrain")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("THROTTLE", color='b')
        ax1.tick_params(axis='y', labelcolor='b')

        ax1.axvspan(11, 45, alpha=0.1, color='orange')
        ax1.text(30, ax1.get_ylim()[1]*0.25, 'Requirement window', 
                ha='center', va='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="orange", alpha=0.3),
                fontsize=10)

        ax2 = ax1.twinx()
        ax2.set_ylabel("MU", color='g')
        ax2.tick_params(axis='y', labelcolor='g')
        X, Y = mu.synthesize_signal()
        plt.plot(X, Y, color="g")
        plt.axhline(0.008, linestyle='dashed', color='r', linewidth=1)
        plt.axhline(-0.008, linestyle='dashed', color='r', linewidth=1)
        plt.savefig("powertrain" + str(i) + ".pdf", bbox_inches='tight')
        plt.show()

        print("Within the time horizon [11,45]")

        # Check for MU violations in time window [11,45]
        time_mask = (X >= 11) & (X <= 45)
        if any(time_mask):
                mu_in_window = Y[time_mask]
                violations = [abs(val) >= 0.008 for val in mu_in_window]
                if any(violations):
                        violation = max([abs(val) for val in mu_in_window if abs(val) >= 0.008])
                        print(f"|MU| value >= than 0.008: {violation:.6f}")

        # Check for THROTTLE violations in time window [11,45]
        throttle_time_mask = (X_throttle >= 11) & (X_throttle <= 45)
        if any(throttle_time_mask):
                throttle_in_window = Y_throttle[throttle_time_mask]
                has_low = any(val < 8.8 for val in throttle_in_window)
                has_high = any(val > 40.0 for val in throttle_in_window)
                if has_low and has_high:
                        print(f"THROTTLE transitions between low (<8.8) and high (>40.0):")
                        low_vals = [val for val in throttle_in_window if val < 8.8]
                        high_vals = [val for val in throttle_in_window if val > 40.0]
                        if low_vals:
                                print(f"Lowest THROTTLE value: {min(low_vals):.3f}")
                        if high_vals:
                                print(f"Highest THROTTLE value: {max(high_vals):.3f}")
```

## Visualizing Individual Counterexamples

This section reconstructs and visualizes each individual counterexample found during the falsification process. For each falsifying test case:

1. **Signal Reconstruction**: The raw test data is converted back into proper signal objects (PiecewiseConstantSignal for THROTTLE and Signal for MU) with their original parameters and sampled values

2. **Individual Plotting**: Each counterexample generates a separate plot showing the complete time-series behavior that led to the safety requirement violation

3. **Automated Analysis**: The plotting function automatically analyzes each case and prints diagnostic information about the specific violations detected within the requirement window


```python
for index, counterexample in counterexamples.iterrows():
    # Reconstruct the input signal object (throttle)
    throttle = PiecewiseConstantSignal(name="THROTTLE", min_value=0, max_value=61.2, piece_durations=[5] * 10, sampling_period=0.001)
    throttle.set(counterexample["THROTTLE"][0])

    # Reconstruct the output signal object (mu)
    mu = Signal(name="MU", min_value=-1, max_value=1)
    mu.set(counterexample["MU"][0])

    plot_signals(throttle, mu)

```


    
![png](Demo2_files/demo2_16_0.png)
    


    Within the time horizon [11,45]
    |MU| value >= than 0.008: 0.009110
    THROTTLE transitions between low (<8.8) and high (>40.0):
    Lowest THROTTLE value: 0.194
    Highest THROTTLE value: 55.877

