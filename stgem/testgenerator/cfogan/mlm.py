import torch
import torch.nn.functional as F
from stgem import logging
from stgem.testgenerator.ogan.mlm import GeneratorNetwork, DiscriminatorNetwork, DiscriminatorNetwork1dConv

class ContinousFalsificationGeneratorNetwork(GeneratorNetwork):
    """Generator network with adaptation layer capabilities."""

    def __init__(self, 
                # pylint: disable=too-many-arguments,too-many-positional-arguments
                noise_dim, 
                output_shape, 
                hidden_neurons, 
                hidden_activation, 
                rng=None, 
                pretrained_model=None):

        self.pretrained_model = pretrained_model

        hidden_activation_name = hidden_activation
        if hidden_activation is F.leaky_relu:
            hidden_activation_name = "leaky_relu"
        elif hidden_activation is F.relu:
            hidden_activation_name = "relu"
        elif hidden_activation is F.sigmoid:
            hidden_activation_name = "sigmoid"
        elif hidden_activation is F.tanh:
            hidden_activation_name = "tanh"        
        # Always call the parent constructor first
        super().__init__(noise_dim, output_shape, hidden_neurons, hidden_activation_name, rng)

    def forward(self, x):
        """Forward pass through the network"""

        for layer in self.layers[:-1]:
            x = self.hidden_activation(layer(x))
        x = torch.tanh(self.layers[-1](x))  # Squash the output values to [-1, 1].

        return x


    def freeze_except_last_layer(self, num_adaptation_layers=1, verbose=False):
        """Freeze all layers except the last N adaptation layers plus output layer.
        
        Args:
            num_adaptation_layers: Number of adaptation layers to keep trainable (default: 1)
            verbose: Whether to print verbose output
        """
        if verbose:
            logging.info(f"Generator freezing: {len(self.layers)} total layers")
        
        # Calculate how many layers to keep trainable
        # We want to keep: adaptation layers + output layer
        layers_to_keep_trainable = num_adaptation_layers + 1  # +1 for output layer
        freeze_up_to_layer = len(self.layers) - layers_to_keep_trainable
        
        # Freeze layers from beginning up to the adaptation layers
        for i in range(freeze_up_to_layer):
            if i < len(self.layers):
                for param in self.layers[i].parameters():
                    param.requires_grad = False
                if verbose:
                    logging.info(f"Frozen generator layer {i}")
        
        # Keep adaptation layers and output layer trainable
        if verbose:
            for i in range(freeze_up_to_layer, len(self.layers)):
                logging.info(f"Keeping generator layer {i} trainable")
        
        # Show parameter counts for all layers
        if verbose:
            for i, layer in enumerate(self.layers):
                params = sum(p.numel() for p in layer.parameters())
                trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
                logging.info(f"Generator layer {i}: {params} total, {trainable} trainable")

class ContinousFalsificationDiscriminatorNetwork(DiscriminatorNetwork):
    """Discriminator network with adaptation layer capabilities."""
    
    def __init__(self,
                # pylint: disable=too-many-arguments,too-many-positional-arguments
                input_shape, 
                hidden_neurons, 
                hidden_activation,
                discriminator_output_activation="sigmoid", 
                rng=None, 
                pretrained_model=None):

        self.pretrained_model = pretrained_model


        hidden_activation_name = hidden_activation
        if hidden_activation is F.leaky_relu:
            hidden_activation_name = "leaky_relu"
        elif hidden_activation is F.relu:
            hidden_activation_name = "relu"
        elif hidden_activation is F.sigmoid:
            hidden_activation_name = "sigmoid"
        elif hidden_activation is F.tanh:
            hidden_activation_name = "tanh"

        super().__init__(input_shape, hidden_neurons, hidden_activation_name, discriminator_output_activation, rng)

    def forward(self, x):
        """Forward pass through the network"""

        for layer in self.layers[:-1]:
            x = self.hidden_activation(layer(x))
        x = self.output_activation(self.layers[-1](x))

        return x

    def freeze_except_last_layer(self, num_adaptation_layers=1, verbose=False):
        """Freeze all layers except the last N adaptation layers plus output layer.
        
        Args:
            num_adaptation_layers: Number of adaptation layers to keep trainable (default: 1)
            verbose: Whether to print verbose output
        """
        if verbose:
            logging.info(f"Discriminator freezing: {len(self.layers)} total layers")
        
        # Calculate how many layers to keep trainable
        # We want to keep: adaptation layers + output layer
        layers_to_keep_trainable = num_adaptation_layers + 1  # +1 for output layer
        freeze_up_to_layer = len(self.layers) - layers_to_keep_trainable
        
        # Freeze layers from beginning up to the adaptation layers
        for i in range(freeze_up_to_layer):
            if i < len(self.layers):
                for param in self.layers[i].parameters():
                    param.requires_grad = False
                if verbose:
                    logging.info(f"Frozen discriminator layer {i}")
        
        # Keep adaptation layers and output layer trainable
        if verbose:
            for i in range(freeze_up_to_layer, len(self.layers)):
                logging.info(f"Keeping discriminator layer {i} trainable")
        
        # Show parameter counts for all layers
        if verbose:
            for i, layer in enumerate(self.layers):
                params = sum(p.numel() for p in layer.parameters())
                trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
                logging.info(f"Discriminator layer {i}: {params} total, {trainable} trainable")

class ContinousFalsificationDiscriminatorNetwork1dConv(DiscriminatorNetwork1dConv):
    def __init__(self,
                # pylint: disable=too-many-arguments,too-many-positional-arguments
                input_shape,
                feature_maps, 
                kernel_sizes,
                convolution_activation,
                dense_neurons,
                rng=None,
                pretrained_model=None):
                
        self.pretrained_model = pretrained_model
        super().__init__(input_shape, feature_maps, kernel_sizes, convolution_activation, dense_neurons, rng)

    def freeze_except_last_layer(self, num_adaptation_layers=1, verbose=False):
        """Freeze all layers except the last N adaptation layers.
        
        Args:
            num_adaptation_layers: Number of adaptation conv layers to keep trainable (default: 1)
            verbose: Whether to print verbose output
        """
        if verbose:
            logging.info(f"Discriminator (conv) freezing: {len(self.conv_layers)} conv layers")
        
        # Calculate how many conv layers to keep trainable
        freeze_up_to_layer = len(self.conv_layers) - num_adaptation_layers
        
        # Freeze conv layers from beginning up to the adaptation layers
        for i in range(freeze_up_to_layer):
            if i < len(self.conv_layers):
                for param in self.conv_layers[i].parameters():
                    param.requires_grad = False
                if verbose:
                    logging.info(f"Frozen conv layer {i}")
        
        # Keep adaptation conv layers trainable
        if verbose:
            for i in range(freeze_up_to_layer, len(self.conv_layers)):
                logging.info(f"Keeping conv layer {i} trainable")
        
        # Keep dense layer trainable as it is the output layer
        if verbose:
            logging.info("Keeping dense layer trainable")
        
        if verbose:
            for i, layer in enumerate(self.conv_layers):
                params = sum(p.numel() for p in layer.parameters())
                trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
                logging.info(f"Conv layer {i}: {params} total, {trainable} trainable")

            dense_params = sum(p.numel() for p in self.dense_layer.parameters())
            dense_trainable = sum(p.numel() for p in self.dense_layer.parameters() if p.requires_grad)
            logging.info(f"Dense layer: {dense_params} total, {dense_trainable} trainable")
        
