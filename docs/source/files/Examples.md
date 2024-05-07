# Examples
This document provides a few examples on how to use this library


```python
from matplotlib import pyplot as plt
from stgem.budget import WallTime, Executions
from stgem.features import *
from stgem.task import falsify, generate_critical_tests
```

The following is an example of how a python function is defined as the SUT. Here, the argument annotations are used as a way for defining the input and output features (see [features](./Features.md)).


```python
def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=300):
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result
```

Here, we use the task falsify to find a counterexample for the formula `result > 0` for the function f1. We give it a combined search budget of 10 seconds or 250 executions, whichever it reaches first. The falsify task also has an implicit goal budget of 1, meaning it will return as soon as it finds 1 counterexample, if it finds one.


```python
critical, all, tester = falsify(f1, "result>0", budget=WallTime(10) & Executions(250))
```

    
    Generating tests such not(result>0) using OGAN 


    |████████████████████████████████████████| 100% in 7.2s (0.14%/s) 
    98 tests executed in 7.21 seconds, 13.59 tests/s.
    Found 1 counterexample for formula result>0.
       generator  fitness        x1        x2        x3    result
    98      OGAN      0.0  1.542746  0.737062  0.497784 -2.185954


The return parameters contain the results and the test heuristic used. The first parameter cotains the critical tests, i.e. the counterexamples. The second one contains all tests, and the third the heuristic used.


```python
all
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>generator</th>
      <th>fitness</th>
      <th>x1</th>
      <th>x2</th>
      <th>x3</th>
      <th>result</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>5.175483</td>
      <td>6.040056</td>
      <td>3.627944</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Random</td>
      <td>0.271474</td>
      <td>2.055143</td>
      <td>4.542088</td>
      <td>4.601224</td>
      <td>81.442237</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>5.247979</td>
      <td>4.791768</td>
      <td>1.827440</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Random</td>
      <td>0.493863</td>
      <td>1.601533</td>
      <td>1.726332</td>
      <td>0.314676</td>
      <td>148.158920</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>2.201438</td>
      <td>0.052606</td>
      <td>5.832690</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>94</th>
      <td>OGAN</td>
      <td>0.026017</td>
      <td>2.036593</td>
      <td>0.770907</td>
      <td>0.526010</td>
      <td>7.805177</td>
    </tr>
    <tr>
      <th>95</th>
      <td>OGAN</td>
      <td>0.040126</td>
      <td>1.020604</td>
      <td>0.763844</td>
      <td>0.514374</td>
      <td>12.037670</td>
    </tr>
    <tr>
      <th>96</th>
      <td>OGAN</td>
      <td>0.100930</td>
      <td>1.378558</td>
      <td>0.616395</td>
      <td>0.280433</td>
      <td>30.278949</td>
    </tr>
    <tr>
      <th>97</th>
      <td>OGAN</td>
      <td>0.024469</td>
      <td>1.981449</td>
      <td>0.862487</td>
      <td>0.564124</td>
      <td>7.340662</td>
    </tr>
    <tr>
      <th>98</th>
      <td>OGAN</td>
      <td>0.000000</td>
      <td>1.542746</td>
      <td>0.737062</td>
      <td>0.497784</td>
      <td>-2.185954</td>
    </tr>
  </tbody>
</table>
<p>98 rows × 6 columns</p>
</div>



If we want to generate as many critical tests as possible, the function we should use is `generate_critical_tests`. Functionally it works the same, except without the implicit goal of 1 test.


```python
critical, all, tester = generate_critical_tests(f1, "result>0", budget=WallTime(20) & Executions(1000))
```

    
    Generating tests such not(result>0) using WOGAN 


    |████████████████████████████████████████| 100% in 20.0s (0.05%/s) 
    915 tests executed in 20.01 seconds, 45.72 tests/s.
    Found 3 counterexamples for formula result>0, 0.33% of all executed tests
        generator  fitness        x1        x2        x3    result
    539     WOGAN      0.0  1.623397  0.715261  0.499128 -1.596209
    563     WOGAN      0.0  1.604353  0.768597  0.530167 -2.866521
    777     WOGAN      0.0  1.670579  0.873157  0.506442 -0.812122



```python
plt.scatter(range(len(all)), all['fitness'])
```




    <matplotlib.collections.PathCollection at 0x7c94dbde5a50>




    
![png](Examples_files/Examples_10_1.png)
    


By defauly falsify uses OGAN, and generate_critical_tests uses WOGAN. These can both be changed to use any of the ZeroLevelGenerators.  
Currently implemented generators are:
- OGAN
- WOGAN
- Random
