# Examples
This document provides a few examples on how to use this library


```python
import math
from matplotlib import pyplot as plt
from stgem.limit import WallTime, ExecutionCount
from stgem.features import *
from stgem.task import falsify, generate_critical_tests
```

The following is an example of how a python function is defined as the SUT. Here, the argument annotations are used as a way for defining the input and output features (see [features](./files/Feature.md)).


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
critical, all, tester = falsify(f1, "result>0", limit=WallTime(10) & ExecutionCount(250))

```

    
    Generating tests for not(result>0) using ExploreExploitOneGoal(Random ZeroLevelGenerator,OGAN ZeroLevelGenerator) 


    |████████████████████████████████████████| 100% in 4.1s (0.24%/s) 

    


    82 tests executed in 4.51 seconds, 18.20 tests/s.
    Found 1 counterexample for formula result>0.
       generator  fitness        x1        x2        x3    result
    82      OGAN      0.0  1.640278  3.980349  0.524535 -2.181323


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
      <td>5.033192</td>
      <td>1.326353</td>
      <td>3.430521</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Random</td>
      <td>0.989244</td>
      <td>4.716575</td>
      <td>4.242745</td>
      <td>0.971618</td>
      <td>296.773299</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>5.227065</td>
      <td>3.195734</td>
      <td>3.850213</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Random</td>
      <td>0.754013</td>
      <td>2.104632</td>
      <td>0.297576</td>
      <td>6.028968</td>
      <td>226.203836</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>4.377077</td>
      <td>4.957028</td>
      <td>5.773708</td>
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
      <th>78</th>
      <td>OGAN</td>
      <td>0.189793</td>
      <td>1.220558</td>
      <td>3.972624</td>
      <td>0.883562</td>
      <td>56.938000</td>
    </tr>
    <tr>
      <th>79</th>
      <td>OGAN</td>
      <td>0.369687</td>
      <td>1.887247</td>
      <td>3.386497</td>
      <td>0.891081</td>
      <td>110.906002</td>
    </tr>
    <tr>
      <th>80</th>
      <td>OGAN</td>
      <td>0.026092</td>
      <td>1.545023</td>
      <td>4.125335</td>
      <td>0.604373</td>
      <td>7.827565</td>
    </tr>
    <tr>
      <th>81</th>
      <td>OGAN</td>
      <td>0.044046</td>
      <td>1.576362</td>
      <td>4.168709</td>
      <td>0.422192</td>
      <td>13.213770</td>
    </tr>
    <tr>
      <th>82</th>
      <td>OGAN</td>
      <td>0.000000</td>
      <td>1.640278</td>
      <td>3.980349</td>
      <td>0.524535</td>
      <td>-2.181323</td>
    </tr>
  </tbody>
</table>
<p>82 rows × 6 columns</p>
</div>



If we want to generate as many critical tests as possible, the function we should use is `generate_critical_tests`. Functionally it works the same, except without the implicit goal of 1 test.


```python
critical, all, tester = generate_critical_tests(f1, "result>0",  limit=WallTime(20) & ExecutionCount(1000))
```

    
    Generating tests for not(result>0) using ExploreExploitOneGoal(Random ZeroLevelGenerator,WOGAN ZeroLevelGenerator) 


    |████████████████████████████████████████| 100% in 18.6s (0.05%/s) 

    


    1000 tests executed in 18.62 seconds, 53.70 tests/s.
    Found 4 counterexamples for formula result>0, 0.40% of all executed tests
        generator  fitness        x1        x2        x3    result
    710     WOGAN      0.0  1.610890  0.699874  2.572457 -0.503921
    799     WOGAN      0.0  1.583482  0.706854  0.559600 -1.159756
    838     WOGAN      0.0  1.567339  0.762239  0.513974 -2.848979
    969     WOGAN      0.0  1.510320  0.786961  0.505842 -2.671584



```python
plt.scatter(range(len(all)), all['fitness'])
```




    <matplotlib.collections.PathCollection at 0x7f4440741570>




    
![png](files/Examples_files/Examples_10_1.png)
    


By defauly falsify uses OGAN, and generate_critical_tests uses WOGAN. These can both be changed to use any of the ZeroLevelGenerators.  
Currently implemented generators are:
- OGAN
- WOGAN
- Random
