# `stgem` API Demonstration: Core Components and Workflows

This notebook demonstrates the fundamental building blocks of the `stgem` framework through practical examples. We explore feature vectors, signal processing, test generation algorithms, and various testing workflows to provide a comprehensive understanding of the framework's capabilities.

## Imports


```python
import math
import numpy
```

## Feature Vectors and Real-Valued Variables

Feature vectors are fundamental data structures in `stgem` that define the input and output spaces for system testing. Here we create an input feature vector with three real-valued variables, each representing angles in the range [0, 2π].


```python
from stgem.features import FeatureVector, Real

ifv = FeatureVector(features=[
    Real(name="x1", min_value=0, max_value=2*math.pi),
    Real(name="x2", min_value=0, max_value=2*math.pi),
    Real(name="x3", min_value=0, max_value=2*math.pi)])
```


```python
ifv.set([0, 3/4*math.pi, 0.8])
print(ifv.x1, ifv.x2, ifv.x3)
```

    0.0 2.356194490192345 0.8


### Setting and Accessing Feature Vector Values

Feature vectors can be populated with specific values and individual components can be accessed by name. This demonstrates the basic usage pattern for working with feature vectors in `stgem`.


```python
ofv = FeatureVector(features=[Real("result", min_value=-3, max_value=610)])
fv = ifv | ofv
```

### Combining Input and Output Feature Vectors

`stgem` allows combining separate input and output feature vectors using the `|` operator. This creates a unified feature vector that contains both input parameters and output results, which is essential for system modeling and analysis.


```python
normalized = ifv.pack()
```

### Normalization and Denormalization

`stgem` uses normalized representations internally for optimization algorithms. The `pack()` method converts values to the normalized range [-1, 1], while `unpack()` converts normalized values back to the original domain ranges.


```python
ifv.unpack([0, 0.5, 1])
```




    <stgem.features.FeatureVector at 0x308cb0350>



## Signal Processing with Piecewise Constant Signals

`stgem` supports time-series signal modeling through various signal types. Here we demonstrate piecewise constant signals, which are particularly useful for modeling control inputs that change at discrete time intervals.


```python
from stgem.features import PiecewiseConstantSignal

s = PiecewiseConstantSignal([3, 2, 1], sampling_period=0.1, min_value=0, max_value=100)
s.set([0, 25, 50])
s.synthesize_signal()
normalized_s = s.pack
```

## System Under Test Definition

We define a mathematical function that will serve as our system under test. This trigonometric function combines three sinusoidal components with different frequencies, creating a complex optimization landscape for testing algorithms.


```python
def sin3(fv):
    return 300 - 101*(math.sin(fv.x1) + math.sin(2*fv.x2) + math.sin(3*fv.x3))

```

## Search Space and Safety Rrequirement Monitoring

The search space defines the domain over which test generation algorithms operate. We also demonstrate STL (Signal Temporal Logic) robustness monitoring, which quantifies how well a system satisfies or violates a given safety requirement.


```python
from stgem.search import SearchSpace

ss = SearchSpace(input_vector=ifv)
```


```python
from stgem.monitor.stl import STLRobustness

fv.result = sin3(fv)
monitor = STLRobustness("result > 0", scale=True)
robustness = monitor(fv)
```

## Custom Test Generator Implementation

`stgem` allows implementation of custom test generation algorithms by extending the `TestGenerator` base class. Here we create a simple uniform random generator that samples from the normalized input space.


```python
from stgem.testsuitegenerator import TestGenerator

class UniformRandom(TestGenerator):
    def train_on_search_space(self):
        pass
    def generate_next_normalized(self, remaining: float = 1.0) -> numpy.array:
        return numpy.random.uniform(-1, 1, self.search_space.input_dimension)
```

## OGAN Generator Training Loop

This section demonstrates how to use the Online Generative Adversarial Network (OGAN) generator in a training loop. The generator learns from the search history to improve test case generation over time, searching for inputs that violate the specified safety requirement.


```python
from stgem.testgenerator.ogan import OGANGenerator

ogan = OGANGenerator()
ogan.setup(ss)

for _ in range(100):
    ogan.train_on_search_space()
    next_normalized_input, _, _ = ogan.generate_next_normalized()
    ifv.unpack(next_normalized_input)
    ofv.result = sin3(ifv)
    robustness = monitor(ifv | ofv)
    ss.record_normalized(next_normalized_input, robustness)
    if robustness == 0:
        print("Counterexample: ", ifv.x1, ifv.x2, ifv.x3)
```

## Explore-Exploit Strategies

`stgem` supports hybrid testing strategies that combine exploration and exploitation. We demonstrate two approaches: fixed threshold-based switching and probabilistic selection between generators.


```python
from stgem.testsuitegenerator import ExploreExploitOneGoal

class FixedExploreExploit(ExploreExploitOneGoal):
    def select_generator(self):
        if self.limit.resources_remaining() > 1 - 0.25:
            return self.explore_generator
        else:
            return self.exploit_generator
```


```python
class ProbabilisticExploreExploit(ExploreExploitOneGoal):
    def select_generator(self):
        if numpy.random.uniform(0,1) <= self.limit.resources_remaining()/2:
            return self.explore_generator
        else:
            return self.exploit_generator
```

## Complete Testing Workflow

Here we demonstrate a complete testing workflow using `stgem`'s high-level API. We define the system under test (SUT) as a function with type annotations, create a test suite generator with explore-exploit strategy, and execute the testing process.


```python
from stgem.sut import as_SystemUnderTest
from stgem.limit import ExecutionCount
from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import run

def f1(x1: Real(min_value=0, max_value=2 * math.pi),
       x2: Real(min_value=0, max_value=2 * math.pi),
       x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=610):
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result

sut = as_SystemUnderTest(f1)
tester = FixedExploreExploit(
    sut=sut,
    goal=monitor,
    limit=ExecutionCount(100),
    explore_generator=RandomGenerator(),
    exploit_generator=OGANGenerator())
run(tester)
```

    |████████████████████████████████████████| 100% in 43.8s (0.02%/s) 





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
      <th>idx</th>
      <th>generator</th>
      <th>robustness</th>
      <th>estimated_robustness</th>
      <th>x1</th>
      <th>x2</th>
      <th>x3</th>
      <th>result</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>Random</td>
      <td>0.816014</td>
      <td>1.000000</td>
      <td>3.195516</td>
      <td>5.419683</td>
      <td>5.896870</td>
      <td>497.768369</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>Random</td>
      <td>0.372527</td>
      <td>1.000000</td>
      <td>1.969696</td>
      <td>3.449032</td>
      <td>5.986043</td>
      <td>227.241737</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>Random</td>
      <td>0.621188</td>
      <td>1.000000</td>
      <td>1.362394</td>
      <td>5.198599</td>
      <td>5.881792</td>
      <td>378.924884</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>Random</td>
      <td>0.595821</td>
      <td>1.000000</td>
      <td>3.609714</td>
      <td>5.594586</td>
      <td>2.405896</td>
      <td>363.450806</td>
    </tr>
    <tr>
      <th>5</th>
      <td>5</td>
      <td>Random</td>
      <td>0.921577</td>
      <td>1.000000</td>
      <td>5.154717</td>
      <td>2.021412</td>
      <td>3.809443</td>
      <td>562.162092</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>96</th>
      <td>96</td>
      <td>OGAN</td>
      <td>0.045067</td>
      <td>0.045804</td>
      <td>2.356917</td>
      <td>0.753955</td>
      <td>2.656048</td>
      <td>27.490985</td>
    </tr>
    <tr>
      <th>97</th>
      <td>97</td>
      <td>OGAN</td>
      <td>0.045543</td>
      <td>0.046158</td>
      <td>2.356539</td>
      <td>0.785831</td>
      <td>2.668878</td>
      <td>27.781350</td>
    </tr>
    <tr>
      <th>98</th>
      <td>98</td>
      <td>OGAN</td>
      <td>0.044142</td>
      <td>0.046110</td>
      <td>2.348203</td>
      <td>0.745082</td>
      <td>2.653869</td>
      <td>26.926335</td>
    </tr>
    <tr>
      <th>99</th>
      <td>99</td>
      <td>OGAN</td>
      <td>0.044395</td>
      <td>0.046364</td>
      <td>2.351426</td>
      <td>0.728297</td>
      <td>2.637938</td>
      <td>27.081136</td>
    </tr>
    <tr>
      <th>100</th>
      <td>100</td>
      <td>OGAN</td>
      <td>0.045126</td>
      <td>0.045967</td>
      <td>2.355117</td>
      <td>0.772213</td>
      <td>2.664615</td>
      <td>27.526636</td>
    </tr>
  </tbody>
</table>
<p>100 rows × 8 columns</p>
</div>



## High-Level Testing Tasks

`stgem` provides convenient high-level functions for common testing scenarios. These functions abstract away the complexity of setting up generators, monitors, and search spaces, making it easy to perform standard testing tasks.

### Offline Test Generation

Generate test cases using Latin Hypercube Sampling (LHS) for systematic coverage of the input space without targeting specific properties.


```python
from stgem.task import generate_tests_offline
from stgem.limit import TestCount

generate_tests_offline(sut, generator="LHS", limit=TestCount(100))
```

    
    Generating tests using Random
    |████████████████████████████████████████| 100% in 0.0s (26.42%/s) 
    100 tests generated in 0.04 seconds, 2400.28 tests/s.
    All tests:
         idx        x1        x2        x3
    1      1  1.202099  5.910019  0.287147
    2      2  4.490367  5.538150  2.523128
    3      3  0.631044  2.076617  2.075270
    4      4  3.494471  2.592947  5.224703
    5      5  5.726321  5.066133  3.643629
    ..   ...       ...       ...       ...
    96    96  0.366349  1.006178  1.871822
    97    97  0.917567  5.645291  2.752117
    98    98  2.764037  2.574585  3.825396
    99    99  5.819353  6.015312  4.633815
    100  100  5.953258  3.404297  4.545009
    
    [100 rows x 4 columns]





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
      <th>idx</th>
      <th>x1</th>
      <th>x2</th>
      <th>x3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>1.202099</td>
      <td>5.910019</td>
      <td>0.287147</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>4.490367</td>
      <td>5.538150</td>
      <td>2.523128</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>0.631044</td>
      <td>2.076617</td>
      <td>2.075270</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>3.494471</td>
      <td>2.592947</td>
      <td>5.224703</td>
    </tr>
    <tr>
      <th>5</th>
      <td>5</td>
      <td>5.726321</td>
      <td>5.066133</td>
      <td>3.643629</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>96</th>
      <td>96</td>
      <td>0.366349</td>
      <td>1.006178</td>
      <td>1.871822</td>
    </tr>
    <tr>
      <th>97</th>
      <td>97</td>
      <td>0.917567</td>
      <td>5.645291</td>
      <td>2.752117</td>
    </tr>
    <tr>
      <th>98</th>
      <td>98</td>
      <td>2.764037</td>
      <td>2.574585</td>
      <td>3.825396</td>
    </tr>
    <tr>
      <th>99</th>
      <td>99</td>
      <td>5.819353</td>
      <td>6.015312</td>
      <td>4.633815</td>
    </tr>
    <tr>
      <th>100</th>
      <td>100</td>
      <td>5.953258</td>
      <td>3.404297</td>
      <td>4.545009</td>
    </tr>
  </tbody>
</table>
<p>100 rows × 4 columns</p>
</div>



### Critical Test Generation

Find test cases that violate a safety requirement (within a specified robustness threshold). This is useful for understanding system behavior near failure boundaries.


```python
from stgem.task import generate_critical_tests
from stgem.limit import CriticalTestCount

generate_critical_tests(sut, "result>0",
    limit=CriticalTestCount(10), robustness_threshold=0.2)
```

    
    Attempting to falsify result>0 using ExploreExploitOneGoal(Random Generator,None) 
    |████████████████████████████████████████| 100% in 0.1s (9.06%/s) 
    130 tests generated and executed in 0.12 seconds, 1116.06 tests/s.
    Found 10 critical tests for formula result>0, 7.69% of all executed tests
    
     idx generator  robustness  estimated_robustness       x1       x2       x3     result
      60    Random    0.029341                   1.0 1.108447 0.584581 0.594196  17.898275
     128    Random    0.076188                   1.0 2.471252 3.741466 4.614226  46.474743
     120    Random    0.141142                   1.0 1.954132 0.802056 4.252845  86.096919
      73    Random    0.144658                   1.0 1.240605 3.317815 4.500932  88.241519
      61    Random    0.152255                   1.0 2.678945 1.216191 4.609991  92.875249
      49    Random    0.172803                   1.0 2.804244 4.078925 0.232136 105.409572
     130    Random    0.177081                   1.0 1.851456 3.343620 0.192837 108.019206
      33    Random    0.180837                   1.0 2.877705 4.299711 2.781217 110.310552
      92    Random    0.182960                   1.0 1.530671 4.081571 6.254318 111.605776
      23    Random    0.198145                   1.0 0.659888 4.616123 0.606533 120.868304





    (     idx generator  robustness  estimated_robustness        x1        x2  \
     23    23    Random    0.198145                   1.0  0.659888  4.616123   
     33    33    Random    0.180837                   1.0  2.877705  4.299711   
     49    49    Random    0.172803                   1.0  2.804244  4.078925   
     60    60    Random    0.029341                   1.0  1.108447  0.584581   
     61    61    Random    0.152255                   1.0  2.678945  1.216191   
     73    73    Random    0.144658                   1.0  1.240605  3.317815   
     92    92    Random    0.182960                   1.0  1.530671  4.081571   
     120  120    Random    0.141142                   1.0  1.954132  0.802056   
     128  128    Random    0.076188                   1.0  2.471252  3.741466   
     130  130    Random    0.177081                   1.0  1.851456  3.343620   
     
                x3      result  
     23   0.606533  120.868304  
     33   2.781217  110.310552  
     49   0.232136  105.409572  
     60   0.594196   17.898275  
     61   4.609991   92.875249  
     73   4.500932   88.241519  
     92   6.254318  111.605776  
     120  4.252845   86.096919  
     128  4.614226   46.474743  
     130  0.192837  108.019206  ,
          idx generator  robustness  estimated_robustness        x1        x2  \
     1      1    Random    0.667898                   1.0  3.438270  3.056307   
     2      2    Random    0.386303                   1.0  3.845303  3.402577   
     3      3    Random    0.253231                   1.0  1.161504  0.488776   
     4      4    Random    0.460887                   1.0  0.726545  0.261142   
     5      5    Random    0.830327                   1.0  4.659156  1.648735   
     ..   ...       ...         ...                   ...       ...       ...   
     126  126    Random    0.606144                   1.0  1.883338  5.814977   
     127  127    Random    0.580333                   1.0  4.745907  4.869060   
     128  128    Random    0.076188                   1.0  2.471252  3.741466   
     129  129    Random    0.688914                   1.0  0.632342  2.690290   
     130  130    Random    0.177081                   1.0  1.851456  3.343620   
     
                x3      result  
     1    3.973684  407.417958  
     2    2.395639  235.645125  
     3    4.085249  154.470913  
     4    3.737706  281.141057  
     5    3.822484  506.499251  
     ..        ...         ...  
     126  3.471997  369.748099  
     127  0.752682  354.003186  
     128  4.614226   46.474743  
     129  1.543153  420.237677  
     130  0.192837  108.019206  
     
     [130 rows x 8 columns],
     <stgem.testsuitegenerator.ExploreExploitOneGoal at 0x31db6df90>)



### Falsification with Combined Limits

Perform falsification (search for counterexamples to safety requirements) using combined termination criteria. Here we use both wall-clock time and test count limits, with the search stopping when either limit is reached.


```python
from stgem.task import falsify
from stgem.limit import WallTime

falsify(sut, "result>0", limit=WallTime(1800) & TestCount(100))
```

    
    Attempting to falsify result>0 using ExploreExploitOneGoal(Random Generator,OGAN Generator) 
    |████████████████████████████████████████| 100% in 11.9s (0.08%/s) 
    60 tests generated and executed in 11.89 seconds, 5.05 tests/s.
    Found 1 counterexample for formula result>0.
    
     idx generator  robustness  estimated_robustness     x1       x2       x3    result
      60      OGAN         0.0              0.005176 1.7955 0.750153 0.516578 -0.187654





    (    idx generator  robustness  estimated_robustness      x1        x2  \
     60   60      OGAN         0.0              0.005176  1.7955  0.750153   
     
               x3    result  
     60  0.516578 -0.187654  ,
         idx generator  robustness  estimated_robustness        x1        x2  \
     1     1    Random    0.577772              1.000000  3.138540  3.385084   
     2     2    Random    0.521064              1.000000  2.026983  5.496540   
     3     3    Random    0.318759              1.000000  3.225592  3.532303   
     4     4    Random    0.370880              1.000000  0.106737  0.434016   
     5     5    Random    0.474880              1.000000  3.925936  6.261077   
     6     6    Random    0.415320              1.000000  3.670623  4.727174   
     7     7    Random    0.251694              1.000000  3.068391  3.405675   
     8     8    Random    0.356076              1.000000  3.074665  3.229217   
     9     9    Random    0.811286              1.000000  4.665527  2.788749   
     10   10    Random    0.562810              1.000000  5.836249  5.659349   
     11   11    Random    0.436490              1.000000  1.914561  5.098450   
     12   12    Random    0.518171              1.000000  2.756404  4.668146   
     13   13    Random    0.681541              1.000000  3.950396  5.808646   
     14   14    Random    0.186312              1.000000  1.495657  4.749481   
     15   15    Random    0.176894              1.000000  2.589270  0.618581   
     16   16    Random    0.068889              1.000000  1.489545  0.489786   
     17   17    Random    0.341906              1.000000  1.376466  2.392711   
     18   18    Random    0.504159              1.000000  2.083083  1.593742   
     19   19    Random    0.414825              1.000000  1.055767  2.479170   
     20   20    Random    0.904438              1.000000  4.883383  5.748886   
     21   21      OGAN    0.452880              0.124470  0.189421  0.005699   
     22   22      OGAN    0.412227              0.084307  2.673185  0.003209   
     23   23      OGAN    0.349974              0.166294  0.998457  0.000690   
     24   24      OGAN    0.326388              0.146098  1.439853  0.001457   
     25   25      OGAN    0.322697              0.206716  1.589808  0.002912   
     26   26      OGAN    0.170029              0.159332  1.349178  0.920731   
     27   27      OGAN    0.487271              0.014778  0.031236  6.281249   
     28   28      OGAN    0.505767              0.438757  0.013181  6.234274   
     29   29      OGAN    0.491745              0.515604  0.001507  6.282605   
     30   30      OGAN    0.491838              0.499987  0.001030  6.282563   
     31   31      OGAN    0.491786              0.496668  0.000493  6.282988   
     32   32      OGAN    0.491797              0.488429  0.000060  6.283174   
     33   33      OGAN    0.491819              0.494222  0.000094  6.283090   
     34   34      OGAN    0.491571              0.482144  0.000858  6.282785   
     35   35      OGAN    0.491782              0.496510  0.000133  6.283171   
     36   36      OGAN    0.491665              0.493022  0.000435  6.283100   
     37   37      OGAN    0.522551              0.101491  0.022141  6.266897   
     38   38      OGAN    0.665707              0.445930  0.007612  6.132921   
     39   39      OGAN    0.446153              0.352590  0.001733  1.434551   
     40   40      OGAN    0.172805              0.124721  1.522394  0.571044   
     41   41      OGAN    0.181238              0.138347  1.241549  0.588724   
     42   42      OGAN    0.202395              0.128422  1.286059  0.416721   
     43   43      OGAN    0.003623              0.133263  1.696675  0.637977   
     44   44      OGAN    0.003072              0.086846  1.861035  0.804410   
     45   45      OGAN    0.013230              0.054480  1.740659  0.690880   
     46   46      OGAN    0.072136              0.031137  1.985280  0.928199   
     47   47      OGAN    0.029873              0.033373  1.949419  0.693768   
     48   48      OGAN    0.043427              0.029574  1.818825  0.565686   
     49   49      OGAN    0.011341              0.018586  1.831891  0.672851   
     50   50      OGAN    0.003489              0.016698  1.885429  0.801653   
     51   51      OGAN    0.008923              0.013725  1.821330  0.672570   
     52   52      OGAN    0.002277              0.010760  1.845686  0.774885   
     53   53      OGAN    0.005928              0.013175  1.783559  0.685098   
     54   54      OGAN    0.000182              0.008811  1.773453  0.724488   
     55   55      OGAN    0.002901              0.009334  1.809312  0.854019   
     56   56      OGAN    0.008144              0.009247  1.861207  0.860074   
     57   57      OGAN    0.004645              0.008664  1.826507  0.838161   
     58   58      OGAN    0.005646              0.009478  1.721416  0.676010   
     59   59      OGAN    0.002954              0.008186  1.713145  0.693892   
     60   60      OGAN    0.000000              0.005176  1.795500  0.750153   
     
                   x3      result  
     1   1.617427e+00  352.440913  
     2   4.163946e+00  317.848926  
     3   4.335012e+00  194.442860  
     4   6.236613e+00  226.236578  
     5   7.067735e-01  289.676685  
     6   4.683284e+00  253.345169  
     7   4.542618e+00  153.533363  
     8   5.030355e+00  217.206481  
     9   6.187861e+00  494.884590  
     10  4.608258e+00  343.314121  
     11  5.205869e+00  266.259054  
     12  3.964449e+00  316.084075  
     13  5.102298e+00  415.739845  
     14  2.750533e+00  113.650146  
     15  2.992542e+00  107.905588  
     16  2.714476e-01   42.022264  
     17  4.579412e+00  208.562690  
     18  1.720854e+00  307.536690  
     19  5.036027e+00  253.043216  
     20  1.867121e+00  551.707270  
     21  1.179903e-02  276.257101  
     22  7.575528e-03  251.458493  
     23  4.859416e-03  213.483986  
     24  1.562818e-03  199.096833  
     25  5.231676e-03  196.844979  
     26  1.417696e-03  103.717687  
     27  3.745070e-06  297.235584  
     28  5.074570e-05  308.517713  
     29  1.310775e-06  299.964671  
     30  1.685282e-06  300.021144  
     31  2.434296e-06  299.989258  
     32  5.617605e-07  299.996123  
     33  5.617605e-07  300.009664  
     34  4.479104e-04  299.858477  
     35  8.051901e-06  299.987083  
     36  1.898751e-04  299.915725  
     37  3.200320e+00  318.756078  
     38  1.805650e+00  406.081193  
     39  1.614874e-03  272.153434  
     40  6.096974e-03  105.411175  
     41  1.924966e-03  110.555141  
     42  1.598115e-02  123.461040  
     43  5.128258e-01    2.210208  
     44  5.592281e-01    1.873697  
     45  3.915868e-01    8.070503  
     46  8.070093e-01   44.002812  
     47  3.568374e-01   18.222534  
     48  3.285440e-01   26.490358  
     49  4.301018e-01    6.918159  
     50  5.396199e-01    2.128091  
     51  4.459296e-01    5.443182  
     52  5.591705e-01    1.388906  
     53  4.521169e-01    3.616237  
     54  4.980962e-01    0.110889  
     55  5.696087e-01    1.769651  
     56  5.996092e-01    4.968144  
     57  5.898366e-01    2.833509  
     58  4.436240e-01    3.444018  
     59  4.556080e-01    1.802049  
     60  5.165781e-01   -0.187654  ,
     <stgem.testsuitegenerator.ExploreExploitOneGoal at 0x31bc5d2d0>)


