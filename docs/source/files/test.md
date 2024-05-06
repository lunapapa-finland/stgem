# Title

This is a test blah blah


```python
from matplotlib import pyplot as plt

from stgem.budget import WallTime, Executions
from stgem.features import *
from stgem.task import falsify
```


```python
def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=300):
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result
```


```python
critical, all, tester = falsify(f1, "result>0", budget=WallTime(10) & Executions(250))
```

    
    Generating tests such not(result>0) using OGAN 
    |████████████████████████████████████████| 100% in 2.7s (0.38%/s) 
    101 tests executed in 2.67 seconds, 37.86 tests/s.
    Found 1 counterexample for formula result>0.
        generator  fitness        x1        x2        x3    result
    101      OGAN      0.0  1.725136  0.782735  2.634626 -1.672308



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
      <td>4.889228</td>
      <td>5.411488</td>
      <td>3.390797</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>3.764103</td>
      <td>4.442254</td>
      <td>1.545594</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>4.733561</td>
      <td>0.993166</td>
      <td>1.044811</td>
      <td>300.000000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Random</td>
      <td>0.688407</td>
      <td>1.881899</td>
      <td>0.920173</td>
      <td>1.524484</td>
      <td>206.522123</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Random</td>
      <td>1.000000</td>
      <td>0.561767</td>
      <td>6.005526</td>
      <td>4.126796</td>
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
      <th>97</th>
      <td>OGAN</td>
      <td>0.133333</td>
      <td>2.051174</td>
      <td>0.734727</td>
      <td>2.886578</td>
      <td>39.999918</td>
    </tr>
    <tr>
      <th>98</th>
      <td>OGAN</td>
      <td>0.091049</td>
      <td>1.986329</td>
      <td>0.685935</td>
      <td>2.829884</td>
      <td>27.314686</td>
    </tr>
    <tr>
      <th>99</th>
      <td>OGAN</td>
      <td>0.084316</td>
      <td>1.776639</td>
      <td>0.814225</td>
      <td>2.373390</td>
      <td>25.294775</td>
    </tr>
    <tr>
      <th>100</th>
      <td>OGAN</td>
      <td>0.068014</td>
      <td>1.794956</td>
      <td>1.107073</td>
      <td>2.656877</td>
      <td>20.404163</td>
    </tr>
    <tr>
      <th>101</th>
      <td>OGAN</td>
      <td>0.000000</td>
      <td>1.725136</td>
      <td>0.782735</td>
      <td>2.634626</td>
      <td>-1.672308</td>
    </tr>
  </tbody>
</table>
<p>101 rows × 6 columns</p>
</div>



Blah blah blah


```python
plt.scatter(range(len(all)), all["fitness"])
```




    <matplotlib.collections.PathCollection at 0x2cb4714d0>




    
![png](test_files/test_6_1.png)
    

