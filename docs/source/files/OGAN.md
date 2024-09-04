# Definition

The `OGAN` (Online Generative Adversarial Network) generator is a sophisticated testing framework component designed to
generate test cases using neural network models.

## Main Components

### 1. OGAN (ZeroLevelGenerator)

- **Description**: The `OGAN` class implements the online generative adversarial network algorithm. It inherits
  from `ZeroLevelGenerator` and is responsible for generating and validating test cases using GANs.
- **Key Points**:
    - Uses GANs to generate test cases.
    - Manages the training process, performance metrics, and test generation.
    - Integrates with the `OGAN_Model` for neural network operations.

### 2. OGAN_Model (Model)

- **Description**: The `OGAN_Model` class extends the `Model` class and implements the specifics of the GAN, including
  the generator and discriminator networks. It handles the training, test generation, and objective prediction.
- **Key Points**:
    - Manages the GAN's generator (`GeneratorNetwork`) and discriminator (`DiscriminatorNetwork`
      or `DiscriminatorNetwork1dConv`).
    - Provides methods to train the GAN, generate tests, and predict objective values.
    - Integrates neural network models from `stgem.generators.ogan.mlm`.

### 3. Neural Network Models (stgem.generators.ogan.mlm)

#### GeneratorNetwork (nn.Module)

- **Description**: Defines the neural network model for the GAN generator.
- **Key Points**:
    - Initializes the generator network with specified dimensions and activation functions.
    - Implements the forward pass to generate test cases.

#### DiscriminatorNetwork (nn.Module)

- **Description**: Defines the neural network model for the GAN discriminator.
- **Key Points**:
    - Initializes the discriminator network with specified dimensions and activation functions.
    - Implements the forward pass to evaluate test cases.

#### DiscriminatorNetwork1dConv (nn.Module)

- **Description**: Defines a convolutional neural network model for the GAN discriminator, useful for time series data.
- **Key Points**:
    - Initializes convolutional layers and a final dense layer.
    - Implements the forward pass to evaluate test cases.

## Class Hierarchy and Relationships

    OGAN (ZeroLevelGenerator)
    │
    ├── OGAN_Model (Model)
    │   ├── GeneratorNetwork (nn.Module)
    │   ├── DiscriminatorNetwork (nn.Module)
    │   └── DiscriminatorNetwork1dConv (nn.Module)
    └── stgem.generators.ogan.mlm
        ├── GeneratorNetwork (nn.Module)
        ├── DiscriminatorNetwork (nn.Module)
        └── DiscriminatorNetwork1dConv (nn.Module)


