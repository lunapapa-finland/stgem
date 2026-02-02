from __future__ import annotations

from copy import deepcopy
import os
from typing import Tuple

from stgem import logging

def build_transfer_parameters(
    *,
    base_parameters: dict,
    model_idx: int,
    replica_idx: int,
    formula_idx: int,
    shrink_factor: float = 0.9,
    adaptation_mode: str = "both",
    pretrained_root: str = "pretrained_models",
    verbose: bool = False,
) -> dict:
    # pylint: disable=too-many-arguments
    """Build CF-OGAN transfer-learning parameters for a mutated model revision."""
    if model_idx <= 0:
        return deepcopy(base_parameters)

    adapted_parameters = deepcopy(base_parameters)
    model_parameters = adapted_parameters["model_parameters"]

    base_hidden_neurons, base_neurons, adaptation_layers = _apply_generator_adaptation(
        model_parameters=model_parameters,
        model_idx=model_idx,
        shrink_factor=shrink_factor,
        adaptation_mode=adaptation_mode,
        verbose=verbose,
    )
    _apply_discriminator_adaptation(
        model_parameters=model_parameters,
        model_idx=model_idx,
        shrink_factor=shrink_factor,
        adaptation_mode=adaptation_mode,
        base_hidden_neurons=base_hidden_neurons,
        base_neurons=base_neurons,
        adaptation_layers=adaptation_layers,
        verbose=verbose,
    )

    generator_path, discriminator_path = pretrained_weight_paths(
        pretrained_root=pretrained_root,
        replica_idx=replica_idx,
        formula_idx=formula_idx,
        model_idx=model_idx - 1,
    )
    adapted_parameters["generator_parameters"].update(
        {
            "generator_pretrained": generator_path,
            "discriminator_pretrained": discriminator_path,
        }
    )

    adapted_parameters["exploration_warm_up"] = 0
    return adapted_parameters


def apply_transfer_adaptation(
    *,
    model_parameters: dict,
    model_idx: int,
    shrink_factor: float = 0.9,
    adaptation_mode: str = "both",
    verbose: bool = False,
) -> dict:
    """Apply CF-OGAN adaptation layers to model parameters in-place."""
    if model_idx <= 0:
        return model_parameters

    base_hidden_neurons, base_neurons, adaptation_layers = _apply_generator_adaptation(
        model_parameters=model_parameters,
        model_idx=model_idx,
        shrink_factor=shrink_factor,
        adaptation_mode=adaptation_mode,
        verbose=verbose,
    )
    _apply_discriminator_adaptation(
        model_parameters=model_parameters,
        model_idx=model_idx,
        shrink_factor=shrink_factor,
        adaptation_mode=adaptation_mode,
        base_hidden_neurons=base_hidden_neurons,
        base_neurons=base_neurons,
        adaptation_layers=adaptation_layers,
        verbose=verbose,
    )
    return model_parameters


def _apply_generator_adaptation(
    *,
    model_parameters: dict,
    model_idx: int,
    shrink_factor: float,
    adaptation_mode: str,
    verbose: bool,
):
    base_hidden_neurons = model_parameters["generator_mlm_parameters"]["hidden_neurons"]
    base_neurons = base_hidden_neurons[-1]
    adaptation_layers = []

    if adaptation_mode in ["both", "generator"]:
        for i in range(model_idx):
            layer_shrink = shrink_factor ** (i + 1)
            adaptation_neurons = int(
                max(base_neurons * 0.5, int(base_neurons * layer_shrink))
            )
            adaptation_layers.append(adaptation_neurons)
        hidden_neurons = base_hidden_neurons + adaptation_layers
        model_parameters["generator_mlm_parameters"]["hidden_neurons"] = hidden_neurons
        if verbose:
            logging.info(f"Generator hidden neurons (with adaptation): {hidden_neurons}")
    else:
        if verbose:
            logging.info(f"Generator hidden neurons (no adaptation): {base_hidden_neurons}")

    return base_hidden_neurons, base_neurons, adaptation_layers


def _apply_discriminator_adaptation(
    *,
    model_parameters: dict,
    model_idx: int,
    shrink_factor: float,
    adaptation_mode: str,
    base_hidden_neurons: list,
    base_neurons: int,
    adaptation_layers: list,
    verbose: bool,
):
    # pylint: disable=too-many-arguments
    if model_parameters.get("discriminator_mlm") == "DiscriminatorNetwork1dConv":
        _apply_conv_discriminator_adaptation(
            model_parameters=model_parameters,
            model_idx=model_idx,
            shrink_factor=shrink_factor,
            adaptation_mode=adaptation_mode,
            verbose=verbose,
        )
        return
    _apply_dense_discriminator_adaptation(
        model_parameters=model_parameters,
        model_idx=model_idx,
        shrink_factor=shrink_factor,
        adaptation_mode=adaptation_mode,
        base_hidden_neurons=base_hidden_neurons,
        base_neurons=base_neurons,
        adaptation_layers=adaptation_layers,
        verbose=verbose,
    )


def _apply_conv_discriminator_adaptation(
    *,
    model_parameters: dict,
    model_idx: int,
    shrink_factor: float,
    adaptation_mode: str,
    verbose: bool,
):
    base_feature_maps = model_parameters["discriminator_mlm_parameters"]["feature_maps"]
    base_kernel_sizes = model_parameters["discriminator_mlm_parameters"]["kernel_sizes"]
    base_dense_neurons = model_parameters["discriminator_mlm_parameters"]["dense_neurons"]

    if adaptation_mode in ["both", "discriminator"]:
        adaptation_feature_maps = []
        adaptation_kernel_sizes = []
        for i in range(model_idx):
            layer_shrink = shrink_factor ** (i + 1)
            feature_count = int(
                max(
                    base_feature_maps[-1] * 0.5,
                    int(base_feature_maps[-1] * layer_shrink),
                )
            )
            adaptation_feature_maps.append(feature_count)
            adaptation_kernel_sizes.append([2, 2])

        model_parameters["discriminator_mlm_parameters"].update(
            {
                "feature_maps": base_feature_maps + adaptation_feature_maps,
                "kernel_sizes": base_kernel_sizes + adaptation_kernel_sizes,
                "dense_neurons": base_dense_neurons,
            }
        )
        if verbose:
            logging.info(
                "Discriminator feature maps (with adaptation): "
                f"{base_feature_maps + adaptation_feature_maps}"
            )
    else:
        model_parameters["discriminator_mlm_parameters"].update(
            {
                "feature_maps": base_feature_maps,
                "kernel_sizes": base_kernel_sizes,
                "dense_neurons": base_dense_neurons,
            }
        )
        if verbose:
            logging.info(f"Discriminator feature maps (no adaptation): {base_feature_maps}")


def _apply_dense_discriminator_adaptation(
    *,
    model_parameters: dict,
    model_idx: int,
    shrink_factor: float,
    adaptation_mode: str,
    base_hidden_neurons: list,
    base_neurons: int,
    adaptation_layers: list,
    verbose: bool,
):
    # pylint: disable=too-many-arguments
    if adaptation_mode in ["both", "discriminator"]:
        discriminator_adaptation_layers = []
        for i in range(model_idx):
            layer_shrink = shrink_factor ** (i + 1)
            adaptation_neurons = int(
                max(base_neurons * 0.5, int(base_neurons * layer_shrink))
            )
            discriminator_adaptation_layers.append(adaptation_neurons)

        if adaptation_mode == "both":
            discriminator_hidden_neurons = base_hidden_neurons + adaptation_layers
        else:
            discriminator_hidden_neurons = base_hidden_neurons + discriminator_adaptation_layers

        model_parameters["discriminator_mlm_parameters"]["hidden_neurons"] = (
            discriminator_hidden_neurons
        )
        if verbose:
            logging.info(
                "Discriminator hidden neurons (with adaptation): "
                f"{discriminator_hidden_neurons}"
            )
    else:
        if verbose:
            logging.info(f"Discriminator hidden neurons (no adaptation): {base_hidden_neurons}")


def pretrained_weight_paths(
    *,
    pretrained_root: str,
    replica_idx: int,
    formula_idx: int,
    model_idx: int,
) -> Tuple[str, str]:
    """Return generator and discriminator checkpoint paths."""
    generator_path = os.path.join(
        pretrained_root,
        f"replica{replica_idx}",
        "generator",
        f"formula{formula_idx}_model{model_idx}.pth",
    )
    discriminator_path = os.path.join(
        pretrained_root,
        f"replica{replica_idx}",
        "discriminator",
        f"formula{formula_idx}_model{model_idx}.pth",
    )
    return generator_path, discriminator_path


def save_cfogan_weights(
    *,
    tsg,
    generator_path: str,
    discriminator_path: str,
) -> Tuple[str | None, str | None]:
    """Save CF-OGAN generator/discriminator weights from a test suite generator."""
    model = _get_cfogan_model(tsg)
    os.makedirs(os.path.dirname(generator_path), exist_ok=True)
    os.makedirs(os.path.dirname(discriminator_path), exist_ok=True)
    return model.save_pretrained_weights(
        generator_path=generator_path,
        discriminator_path=discriminator_path,
    )


def _get_cfogan_model(tsg):
    if hasattr(tsg, "get_generator"):
        generator = tsg.get_generator()
    else:
        generator = tsg
    if not hasattr(generator, "get_models"):
        raise TypeError("Expected a CF-OGAN generator or test suite generator.")
    models = generator.get_models()
    if not models:
        raise RuntimeError("No CF-OGAN models available to save.")
    return models[0]
