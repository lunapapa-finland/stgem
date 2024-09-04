# Definition

The `WOGAN` (Wasserstein Online Generative Adversarial Networks) generator is designed for online test generation.

## Main Components

### 1. WOGAN (ZeroLevelGenerator)

- **Description**: Implements the test suite generation based on online Wasserstein generative adversarial networks.
- **Key Points**:
    - Inherits from `ZeroLevelGenerator`.
    - Uses models like `WOGAN_Model` for generating tests.
    - Provides methods to train the model and generate test cases.

### 2. WOGAN_Model (Model)

- **Description**: Implements a WOGAN model variant for test generation and objective prediction, utilizing a triad of
  models (Analyzer, Generator, and Critic).
- **Key Points**:
    - Manages the analyzer, generator, and critic models.
    - Provides methods to generate tests and predict objectives.

### 3. Analyzer

- **Description**: Base class for WOGAN analyzers, used for predicting objective function values.
- **Key Points**:
    - Provides a structure for setting up, training, and predicting with analyzer models.

### 4. Sampler

- **Description**: Base class for samplers used in WOGAN.
- **Key Points**:
    - Provides functionality for sampling tests based on their objectives.

## Class Hierarchy and Relationships

    WOGAN (ZeroLevelGenerator)
    │
    ├── WOGAN_Model (Model)  --import--> stgem.generators.wogan.analyzer
    │   └── WOGAN_RandomModel (WOGAN_Model) --import--> stgem.generators.wogan.analyzer
    │
    ├── stgem.generators.wogan.mlm
    │   ├── WOGAN_NN (nn.Module)
    │   │   ├── CriticNetwork (WOGAN_NN)
    │   │   ├── GeneratorNetwork (WOGAN_NN)
    │   │   ├── AnalyzerNetwork (WOGAN_NN)
    │   │   └── AnalyzerNetwork_classifier (WOGAN_NN)
    │   └── AnalyzerNetwork_conv (nn.Module)
    │
    ├── stgem.generators.wogan.sampler
    │   └── Sampler
    │       ├── SBST_Sampler (Sampler)
    │       │   ├── Quantile_Sampler (SBST_Sampler)
    │       │   └── Random_Bin_Sampler (SBST_Sampler)
    │       └── Random_Sampler (Sampler)
    │
    └── stgem.generators.wogan.analyzer
        └── Analyzer
            ├── Analyzer_NN (Analyzer)
            │   └── Analyzer_NN_classifier (Analyzer_NN)
            ├── RandomAnalyzer (Analyzer)
            └── PerfectAnalyzer (Analyzer)

```
