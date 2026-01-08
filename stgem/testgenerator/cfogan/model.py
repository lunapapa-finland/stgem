import copy
import importlib

import torch
import torch.nn as nn
from stgem import config, filter_arguments, logging, SearchSpace
from stgem.testgenerator.ogan.model import OGAN_Model
from stgem.testgenerator.cfogan.mlm import (
    ContinousFalsificationGeneratorNetwork,
    ContinousFalsificationDiscriminatorNetwork,
    ContinousFalsificationDiscriminatorNetwork1dConv,
)

import numpy as np

class ContinousFalsification_Model(OGAN_Model):
    """Implements the model for Continous Falsification with layer freezing for transfer learning."""

    def __init__(self, 
                parameters=None, 
                adaptation_mode="both", 
                shrink_factor=None,
                num_adaptation_layers=None,
                verbose=False):

        super().__init__(parameters)
        
        self._frozen = False
        self.adaptation_mode = adaptation_mode # both, generator, discriminator
        self.shrink_factor = shrink_factor
        self.num_adaptation_layers = num_adaptation_layers
        self.verbose = verbose
        
        if adaptation_mode not in ["both", "generator", "discriminator", None]:
            raise ValueError(f"Invalid adaptation mode: {adaptation_mode}. Choose from 'both', 'generator', or 'discriminator.")
    
        if verbose:
            print(f"ContinousFalsification initialized with adaptation_mode: {adaptation_mode}")
            if num_adaptation_layers is not None:
                print(f"Number of adaptation layers: {num_adaptation_layers}")

    def _initialize(self, hard_reset=False):
        module = importlib.import_module("stgem.testgenerator.cfogan.mlm")
        generator_class = getattr(module, "ContinousFalsificationGeneratorNetwork")
        if "feature_maps" in self.discriminator_mlm_parameters:
            discriminator_class = getattr(module, "ContinousFalsificationDiscriminatorNetwork1dConv")
        else:
            discriminator_class = getattr(module, "ContinousFalsificationDiscriminatorNetwork")
        
        if self.modelG is None or hard_reset:
            self.modelG = generator_class(rng=self.search_space.rng, **self.generator_mlm_parameters).to(config.device)
            self.modelD = discriminator_class(rng=self.search_space.rng, **self.discriminator_mlm_parameters).to(config.device)
        else:
            self.modelG = self.modelG.to(config.device)
            self.modelD = self.modelD.to(config.device)

        module = importlib.import_module("torch.optim")
        optimizer_class = getattr(module, self.optimizer)

        generator_parameters = {k[10:]: v for k, v in self.parameters.items() if k.startswith("generator")}
        self.optimizerG = optimizer_class(self.modelG.parameters(), **filter_arguments(generator_parameters, optimizer_class))
        
        discriminator_parameters = {k[14:]: v for k, v in self.parameters.items() if k.startswith("discriminator")}
        self.optimizerD = optimizer_class(self.modelD.parameters(), **filter_arguments(discriminator_parameters, optimizer_class))
        
        def get_loss(loss_s):
            loss_s = loss_s.lower()
            if loss_s == "mse":
                loss = torch.nn.MSELoss()
            elif loss_s == "l1":
                loss = torch.nn.L1Loss()
            elif loss_s == "mse,logit" or loss_s == "l1,logit":
                # When doing regression with values in [0, 1], we can use a
                # logit transformation to map the values from [0, 1] to \R
                # to make errors near 0 and 1 more drastic. Since logit is
                # undefined in 0 and 1, we actually first transform the values
                # to the interval [0.01, 0.99].
                L = 0.001
                g = torch.logit
                if loss_s == "mse,logit":
                    def f(X, Y):
                        return ((g(0.98*X + 0.01) - g(0.98*Y + 0.01))**2 + L * (g((1 + X - Y) / 2))**2).mean()
                else:
                    def f(X, Y):
                        return (torch.abs(g(0.98*X + 0.01) - g(0.98*Y + 0.01)) + L*torch.abs(g((1 + X - Y) / 2))).mean()
                loss = f
            else:
                raise Exception("Unknown loss function '{}'.".format(loss_s))

            return loss

        try:
            self.lossG = get_loss(self.generator_loss)
            self.lossD = get_loss(self.discriminator_loss)
        except:
            raise


    def _generate_test(self, N=1, max_retries=3):
        if self.modelG is None:
            raise Exception("No machine learning models available. Has the model been setup correctly?")

        if N <= 0:
            raise ValueError("The number of tests should be positive.")

        training_G = self.modelG.training
        self.modelG.train(False)
        
        attempts = 0
        while attempts < max_retries:
            try:
                # Generate uniform noise in [-1, 1].
                noise = (torch.rand(N, self.modelG.input_shape, generator=self.search_space.get_rng("torch"))*2 - 1).to(config.device)
                
                # Pass the noise through the generator.
                result = self.modelG(noise)
                
                # Check for invalid values
                if torch.any(torch.isinf(result)) or torch.any(torch.isnan(result)):
                    # Log the issue but don't crash
                    invalid_indices = torch.where(torch.isinf(result) | torch.isnan(result))
                    logging.debug(f"Generator produced inf/NaN values at indices: {invalid_indices}")
                    
                    # Try to fix the invalid values by clipping or replacing them
                    result = torch.nan_to_num(result, nan=0.5, posinf=1.0, neginf=-1.0)
                    logging.debug(f"Replaced invalid values in generated test (attempt {attempts+1}/{max_retries})")
                    break
                else:
                    break
            except Exception as e:
                logging.debug(f"Error during test generation (attempt {attempts+1}/{max_retries}): {str(e)}")
            
            attempts += 1
        
        self.modelG.train(training_G)
        
        if attempts == max_retries:
            logging.debug(f"Reached maximum retry attempts ({max_retries}). Using last generated result with replaced values.")
        
        return result.cpu().detach().numpy()

    def _calculate_generator_adaptation_layers(self):
        """Calculate the number of adaptation layers for the generator."""
        if self.num_adaptation_layers is not None:
            return self.num_adaptation_layers
        
        baseline_dense_layers = 3  # Standard [128, 128, 128]
        
        if hasattr(self.modelG, 'layers'):
            total_generator_layers = len(self.modelG.layers)
            adaptation_layers = max(0, total_generator_layers - baseline_dense_layers)
            # Only keep the newest adaptation layers, not all of them
            # If adaptation layers exist, keep only 1 (the newest), otherwise keep 1 for basic transfer learning
            return 1 if adaptation_layers > 0 else 1
        else:
            return 1
    
    def _calculate_discriminator_adaptation_layers(self):
        """Calculate the number of adaptation layers for the discriminator."""
        if self.num_adaptation_layers is not None:
            return self.num_adaptation_layers
            
        if hasattr(self.modelD, 'conv_layers'):
            # Convolutional discriminator
            baseline_conv_layers = 2  # Standard [16, 16]
            total_conv_layers = len(self.modelD.conv_layers)
            adaptation_layers = max(0, total_conv_layers - baseline_conv_layers)
            # Only keep the newest adaptation layer, not all of them
            # If adaptation layers exist, keep only 1 (the newest), otherwise keep 1 for basic transfer learning
            if adaptation_layers > 0:
                return 1  # Only the newest adaptation layer
            else:
                # For baseline networks, keep 1 layer but ensure we freeze at least one
                return min(1, max(0, total_conv_layers - 1))
        elif hasattr(self.modelD, 'layers'):
            # Dense discriminator
            baseline_dense_layers = 3  # Standard [128, 128, 128]
            total_discriminator_layers = len(self.modelD.layers)
            adaptation_layers = max(0, total_discriminator_layers - baseline_dense_layers)
            # Only keep the newest adaptation layer, not all of them
            return 1 if adaptation_layers > 0 else 1
        else:
            return 1

    def _calculate_num_adaptation_layers(self):
        """Calculate the number of adaptation layers based on network architecture.
        
        For dense networks, we assume the baseline is [128, 128, 128] (3 layers).
        For conv networks, we assume the baseline is [16, 16] (2 conv layers).
        Any additional layers are considered adaptation layers.
        """
        if self.num_adaptation_layers is not None:
            return self.num_adaptation_layers
        
        # Default baseline sizes
        baseline_dense_layers = 3  # Standard [128, 128, 128]
        baseline_conv_layers = 2   # Standard [16, 16]
        
        # For generator (always dense)
        if hasattr(self.modelG, 'layers'):
            # Total layers include input, hidden, and output layers
            # For a [128, 128, 128] network: input->128, 128->128, 128->output = 3 layers total
            total_generator_layers = len(self.modelG.layers)
            generator_adaptation_layers = max(0, total_generator_layers - baseline_dense_layers)
        else:
            generator_adaptation_layers = 0
        
        # For discriminator (can be dense or conv)
        if hasattr(self.modelD, 'conv_layers'):
            # Convolutional discriminator
            total_conv_layers = len(self.modelD.conv_layers)
            discriminator_adaptation_layers = max(0, total_conv_layers - baseline_conv_layers)
        elif hasattr(self.modelD, 'layers'):
            # Dense discriminator
            total_discriminator_layers = len(self.modelD.layers)
            discriminator_adaptation_layers = max(0, total_discriminator_layers - baseline_dense_layers)
        else:
            discriminator_adaptation_layers = 0
        
        if self.verbose:
            print(f"Auto-calculated adaptation layers - Generator: {generator_adaptation_layers}, Discriminator: {discriminator_adaptation_layers}")
        
        # If no adaptation layers detected, use 1 (keep 1 layer + output trainable)
        # If adaptation layers detected, use the actual number but ensure it's reasonable
        if generator_adaptation_layers == 0 and discriminator_adaptation_layers == 0:
            return 1  # Default: keep last layer + output trainable
        else:
            # Use the maximum but cap it reasonably
            calculated_layers = max(generator_adaptation_layers, discriminator_adaptation_layers)
            return min(max(calculated_layers, 1), 3)  # between 1 and 3

    def freeze_layers(self):
        """Freeze networks that ARE being adapted (keeping only adaptation layers trainable)."""

        if self.verbose:
            print(f"Applying freeze_layers with adaptation_mode: {self.adaptation_mode}")
        
        # Count trainable parameters before freezing
        g_trainable_before = sum(p.numel() for p in self.modelG.parameters() if p.requires_grad)
        d_trainable_before = sum(p.numel() for p in self.modelD.parameters() if p.requires_grad)
        if self.verbose:
            print(f"Before freezing - Generator trainable parameters: {g_trainable_before}")
            print(f"Before freezing - Discriminator trainable parameters: {d_trainable_before}")
        
        # Calculate adaptation layers for each network separately
        generator_adaptation_layers = self._calculate_generator_adaptation_layers()
        discriminator_adaptation_layers = self._calculate_discriminator_adaptation_layers()
        
        if self.verbose:
            print(f"Generator adaptation layers: {generator_adaptation_layers}")
            print(f"Discriminator adaptation layers: {discriminator_adaptation_layers}")
        
        # Freeze generator if it IS being adapted (keeping only adaptation layers trainable)
        if isinstance(self.modelG, ContinousFalsificationGeneratorNetwork) and self.adaptation_mode in ["both", "generator"]:
            if self.verbose:
                print("Freezing generator layers (keeping adaptation layers trainable)")
            self.modelG.freeze_except_last_layer(num_adaptation_layers=generator_adaptation_layers, verbose=self.verbose)
        elif isinstance(self.modelG, ContinousFalsificationGeneratorNetwork) and self.adaptation_mode in ["discriminator"]:
            if self.verbose:
                print("Keeping all generator layers trainable (not being adapted)")

        # Freeze discriminator if it IS being adapted (keeping only adaptation layers trainable)
        if (
            isinstance(self.modelD, ContinousFalsificationDiscriminatorNetwork1dConv)
            or isinstance(self.modelD, ContinousFalsificationDiscriminatorNetwork)
        ) and self.adaptation_mode in ["both", "discriminator"]:
            if self.verbose:
                print("Freezing discriminator layers (keeping adaptation layers trainable)")
            self.modelD.freeze_except_last_layer(num_adaptation_layers=discriminator_adaptation_layers, verbose=self.verbose)
        elif (
            isinstance(self.modelD, ContinousFalsificationDiscriminatorNetwork1dConv)
            or isinstance(self.modelD, ContinousFalsificationDiscriminatorNetwork)
        ) and self.adaptation_mode in ["generator"]:
            if self.verbose:
                print("Keeping all discriminator layers trainable (not being adapted)")
        
        self._frozen = True

        # Recreate optimizers with only trainable parameters
        self.optimizerG = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.modelG.parameters()),
            lr=self.generator_lr
        )
        
        if self.verbose:
            print(f"Generator LR rate: {self.generator_lr}")

        self.optimizerD = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.modelD.parameters()),
            lr=self.discriminator_lr
        )

        if self.verbose:
            print(f"Discriminator LR rate: {self.discriminator_lr}")

        #print("Recreated optimizers with only trainable parameters")
        
        # Count trainable parameters to verify
        g_trainable = sum(p.numel() for p in self.modelG.parameters() if p.requires_grad)
        d_trainable = sum(p.numel() for p in self.modelD.parameters() if p.requires_grad)
        
        if self.verbose:
            print(f"After freezing - Generator trainable: {g_trainable}/{g_trainable_before}")
            print(f"After freezing - Discriminator trainable: {d_trainable}/{d_trainable_before}")
        
        # Verify the expected behavior
        if self.adaptation_mode == "generator":
            if g_trainable >= g_trainable_before:
                if self.verbose:
                    print("WARNING: Generator should have frozen layers when adaptation_mode='generator'")
            if d_trainable < d_trainable_before:
                if self.verbose:
                    print("WARNING: Discriminator should not be frozen when adaptation_mode='generator'")
        elif self.adaptation_mode == "discriminator":
            if d_trainable >= d_trainable_before:
                if self.verbose:
                    print("WARNING: Discriminator should have frozen layers when adaptation_mode='discriminator'")
            if g_trainable < g_trainable_before:
                if self.verbose:
                    print("WARNING: Generator should not be frozen when adaptation_mode='discriminator'")
        elif self.adaptation_mode == "both":
            if g_trainable >= g_trainable_before:
                if self.verbose:
                    print("WARNING: Generator should have frozen layers when adaptation_mode='both'")
            if d_trainable >= d_trainable_before:
                if self.verbose:
                    print("WARNING: Discriminator should have frozen layers when adaptation_mode='both'")

    def save_pretrained_weights(self, generator_path=None, discriminator_path=None):
        """Save model weights for transfer learning."""
        if generator_path and self.modelG is not None:
            torch.save(self.modelG.state_dict(), generator_path)
            
        if discriminator_path and self.modelD is not None:
            torch.save(self.modelD.state_dict(), discriminator_path)
        
        return generator_path, discriminator_path

    def load_pretrained_weights(self, generator_path=None, discriminator_path=None):
        """Load pretrained weights for transfer learning."""
        if generator_path and self.modelG is not None:
            try:
                loaded_model = torch.load(generator_path, map_location=torch.device('cpu'))
                
                if hasattr(loaded_model, 'state_dict'):
                    loaded_state_dict = loaded_model.state_dict()
                else:
                    loaded_state_dict = loaded_model
                    
                current_state_dict = self.modelG.state_dict()
                
                compatible_state_dict = {}
                for key in loaded_state_dict:
                    if key in current_state_dict and loaded_state_dict[key].shape == current_state_dict[key].shape:
                        compatible_state_dict[key] = loaded_state_dict[key]
                        if self.verbose:
                            print(f"Loaded generator parameter: {key}")
                    else:
                        if key in current_state_dict:
                            if self.verbose:
                                print(f"Skipped incompatible generator layer: {key}")
                        else:
                            if self.verbose:
                                print(f"Skipped missing generator key: {key}")
                
                self.modelG.load_state_dict(compatible_state_dict, strict=False)
                if self.verbose:
                    print(f"Loaded {len(compatible_state_dict)} compatible generator parameters")
                
            except Exception as e:
                if self.verbose:
                    print(f"Error loading generator weights: {e}")
        
        if discriminator_path and self.modelD is not None:
            try:
                loaded_model = torch.load(discriminator_path, map_location=torch.device('cpu'))
                
                if hasattr(loaded_model, 'state_dict'):
                    loaded_state_dict = loaded_model.state_dict()
                else:
                    loaded_state_dict = loaded_model
                    
                current_state_dict = self.modelD.state_dict()
                
                compatible_state_dict = {}
                for key in loaded_state_dict:
                    if key in current_state_dict and loaded_state_dict[key].shape == current_state_dict[key].shape:
                        compatible_state_dict[key] = loaded_state_dict[key]
                        if self.verbose:
                            print(f"Loaded discriminator parameter: {key}")
                    else:
                        if key in current_state_dict:
                            if self.verbose:
                                print(f"Skipped incompatible discriminator layer: {key}")
                        else:
                            if self.verbose:
                                print(f"Skipped missing discriminator key: {key}")
                
                self.modelD.load_state_dict(compatible_state_dict, strict=False)
                if self.verbose:
                    print(f"Loaded {len(compatible_state_dict)} compatible discriminator parameters")
                
            except Exception as e:
                if self.verbose:
                    print(f"Error loading discriminator weights: {e}")
        
        return self

