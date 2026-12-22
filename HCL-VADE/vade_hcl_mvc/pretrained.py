from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor, nn

from .models import MultiViewVaDE


def _linear_layers(module: nn.Sequential) -> list[nn.Linear]:
    return [layer for layer in module if isinstance(layer, nn.Linear)]


def _read_dataset(handle: h5py.File, key: str) -> np.ndarray:
    if key not in handle:
        raise KeyError(f"Missing dataset in DMVCVAE checkpoint: {key}")
    return np.asarray(handle[key], dtype=np.float32)


def _copy_tensor(target: Tensor, value: np.ndarray, source_name: str) -> None:
    if tuple(target.shape) != tuple(value.shape):
        raise ValueError(
            f"Shape mismatch for {source_name}: checkpoint={tuple(value.shape)} "
            f"model={tuple(target.shape)}"
        )
    with torch.no_grad():
        target.copy_(torch.as_tensor(value, dtype=target.dtype, device=target.device))


def _copy_dense(handle: h5py.File, layer: nn.Linear, keras_name: str) -> None:
    # Keras stores Dense kernels as [input, output]; PyTorch uses [output, input].
    weight = _read_dataset(handle, f"{keras_name}/{keras_name}_W").T
    bias = _read_dataset(handle, f"{keras_name}/{keras_name}_b")
    _copy_tensor(layer.weight, weight, f"{keras_name}_W")
    _copy_tensor(layer.bias, bias, f"{keras_name}_b")


def _copy_encoder(handle: h5py.File, encoder: nn.Sequential, view_index: int) -> None:
    layers = _linear_layers(encoder)
    if len(layers) != 4:
        raise ValueError(f"Expected four encoder Dense layers, found {len(layers)}.")

    for depth, layer in enumerate(layers[:3], start=1):
        _copy_dense(handle, layer, f"encode{depth}_x{view_index}")

    mean_name = f"mean_x{view_index}"
    var_name = f"var_x{view_index}"
    mean_weight = _read_dataset(handle, f"{mean_name}/{mean_name}_W")
    var_weight = _read_dataset(handle, f"{var_name}/{var_name}_W")
    mean_bias = _read_dataset(handle, f"{mean_name}/{mean_name}_b")
    var_bias = _read_dataset(handle, f"{var_name}/{var_name}_b")

    # The current encoder returns [mu, logvar] from one Linear layer.
    combined_weight = np.concatenate((mean_weight, var_weight), axis=1).T
    combined_bias = np.concatenate((mean_bias, var_bias), axis=0)
    _copy_tensor(layers[3].weight, combined_weight, f"{mean_name}+{var_name}_W")
    _copy_tensor(layers[3].bias, combined_bias, f"{mean_name}+{var_name}_b")


def _copy_decoder(handle: h5py.File, decoder: nn.Sequential, view_index: int) -> None:
    layers = _linear_layers(decoder)
    if len(layers) != 4:
        raise ValueError(f"Expected four decoder Dense layers, found {len(layers)}.")
    for depth, layer in enumerate(layers, start=1):
        _copy_dense(handle, layer, f"decode{depth}_x{view_index}")


def load_dmvcvae_pretrained(
    path: str | Path,
    multiview_model: MultiViewVaDE,
) -> dict[str, object]:
    """Load released Keras DMVCVAE encoder/decoder weights into PyTorch.

    The checkpoint contains no GMM parameters. GMM means, variances, and
    mixture weights must still be initialized after loading.
    """
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DMVCVAE pretrained checkpoint not found: {checkpoint}")

    num_views = len(multiview_model.encoders)
    if len(multiview_model.decoders) != num_views:
        raise ValueError("Multi-view encoder/decoder counts do not match.")

    with h5py.File(checkpoint, "r") as handle:
        for view_index, (encoder, decoder) in enumerate(
            zip(multiview_model.encoders, multiview_model.decoders), start=1
        ):
            _copy_encoder(handle, encoder, view_index)
            _copy_decoder(handle, decoder, view_index)

    return {
        "path": str(checkpoint),
        "num_views": num_views,
        "multiview_loaded": True,
        "single_views_loaded": False,
        "gmm_loaded": False,
    }
