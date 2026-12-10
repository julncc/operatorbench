"""A standard two-dimensional FNO using neuralop's model and blocks."""

from neuralop.models import FNO
import torch
from torch import nn


class FNO2d(FNO, name="operatorbench_fno2d"):
    """A neuralop FNO with configurable channels, width, modes and depth.

    Input and output use float32 (batch, channel, height, width) tensors.
    Height must be even because neuralop 2.0.0 shifts odd-height spectra
    incorrectly. The model returns a prediction tensor without auxiliary values.

    The default width 20 and four layers match the reference baseline. The
    default modes (24, 22) use neuralop's convention and keep the reference
    layer's 24 height and 12 real-FFT width frequencies on sufficiently large
    grids. All other settings keep neuralop 2.0.0 defaults, including grid
    coordinates, channel MLPs, lifting and projection. This is a standard
    neuralop FNO; its full architecture does not match the reference model.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        hidden_channels: int = 20,
        n_modes: tuple[int, int] = (24, 22),
        n_layers: int = 4,
    ):
        for name, value, minimum in (
            ("in_channels", in_channels, 1),
            ("out_channels", out_channels, 1),
            ("hidden_channels", hidden_channels, 2),
            ("n_layers", n_layers, 1),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if not isinstance(n_modes, (tuple, list)):
            raise TypeError("n_modes must be a tuple or list of two integers")
        if len(n_modes) != 2:
            raise ValueError("n_modes must contain exactly two integers")
        for mode in n_modes:
            if not isinstance(mode, int) or isinstance(mode, bool):
                raise TypeError("n_modes must contain integers")
            if mode < 1:
                raise ValueError("n_modes must contain positive integers")

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            n_modes=tuple(n_modes),
            n_layers=n_layers,
        )
        self._init_kwargs["n_modes"] = tuple(n_modes)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Use ordinary prefixed PyTorch state when nested in another module."""
        if prefix:
            return nn.Module.state_dict(
                self,
                destination=destination,
                prefix=prefix,
                keep_vars=keep_vars,
            )
        return super().state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.ndim != 4 or any(size == 0 for size in x.shape):
            raise ValueError(
                "x must have shape (batch, channels, height, width) with nonempty axes"
            )
        if x.dtype != torch.float32:
            raise TypeError("x must have float32 dtype")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"x must have {self.in_channels} channels")
        if x.shape[-2] % 2:
            raise ValueError("height must be even for neuralop 2.0.0 Fourier shifting")
        return super().forward(x)
