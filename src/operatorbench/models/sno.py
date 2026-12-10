"""A shearlet neural operator using neuralop's standard FNO blocks."""

from functools import partial

from neuralop.models import FNO
import torch
from torch import nn

from ..layers import ShearletConv2d


class _ShearletBlockConv(ShearletConv2d):
    """Adapt a fixed-grid shearlet convolution to neuralop's FNO blocks."""

    def __init__(
        self,
        in_channels,
        out_channels,
        n_modes,
        *,
        grid_size,
        train_grid_size,
        shears,
        resolution_scaling_factor,
        max_n_modes,
        rank,
        fixed_rank_modes,
        implementation,
        separable,
        factorization,
        fno_block_precision,
        decomposition_kwargs,
        complex_data,
    ):
        # The FNO shell supplies n_modes and its spectral options. The shearlet
        # basis is instead determined by the grids and shear schedule.
        if in_channels != out_channels:
            raise ValueError("shearlet blocks require equal input and output channels")
        super().__init__(
            in_channels, grid_size, reference_size=train_grid_size, shears=shears
        )

    def _check_output_shape(self, output_shape):
        if output_shape is not None and tuple(output_shape) != (self.size, self.size):
            raise ValueError("output_shape must match the shearlet grid")

    def transform(self, x, output_shape=None):
        """Keep the FNO skip connection on the same grid."""
        self._check_output_shape(output_shape)
        return x

    def forward(self, x, output_shape=None):
        self._check_output_shape(output_shape)
        return super().forward(x)


class SNO(FNO, name="operatorbench_sno"):
    """Predict one frame with standard FNO blocks and shearlet convolutions.

    Input is float32 (batch, history * channels_per_frame, grid_size, grid_size),
    ordered by time then field component. Output is a float32 prediction with
    shape (batch, channels_per_frame, grid_size, grid_size).

    Lifting, coordinates, skip connections, channel MLPs, activation and projection
    use the standard FNO defaults. The spectral layers use shearlet windows
    rather than Fourier modes. There is no transport, latest-frame residual or
    auxiliary loss. The square grid must have even size, as in the FNO baseline.

    train_grid_size defaults to grid_size. To transfer learned weights, build a
    model for the new grid with the original train_grid_size and load its state.
    Both grids must represent the same periodic domain.
    """

    def __init__(
        self,
        history,
        channels_per_frame,
        grid_size,
        *,
        train_grid_size=None,
        shears=None,
        hidden_channels=20,
        n_layers=4,
    ):
        for name, value, minimum in (
            ("history", history, 1),
            ("channels_per_frame", channels_per_frame, 1),
            ("hidden_channels", hidden_channels, 2),
            ("n_layers", n_layers, 1),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if train_grid_size is None:
            train_grid_size = grid_size
        for name, value in (
            ("grid_size", grid_size),
            ("train_grid_size", train_grid_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < 2:
                raise ValueError(f"{name} must be at least 2")
        if grid_size % 2:
            raise ValueError("grid_size must be even for the FNO baseline")

        convolution = partial(
            _ShearletBlockConv,
            grid_size=grid_size,
            train_grid_size=train_grid_size,
            shears=shears,
        )
        super().__init__(
            n_modes=(grid_size, grid_size),
            in_channels=history * channels_per_frame,
            out_channels=channels_per_frame,
            hidden_channels=hidden_channels,
            n_layers=n_layers,
            conv_module=convolution,
        )
        self.history, self.channels_per_frame = history, channels_per_frame
        self.grid_size, self.train_grid_size = grid_size, train_grid_size

    @property
    def n_modes(self):
        return self._n_modes

    @n_modes.setter
    def n_modes(self, value):
        raise AttributeError(
            "SNO uses a shear schedule rather than configurable Fourier modes"
        )

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Use ordinary prefixed PyTorch state when nested in another module."""
        if prefix:
            return nn.Module.state_dict(
                self, destination=destination, prefix=prefix, keep_vars=keep_vars
            )
        return super().state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )

    def forward(self, history):
        if not isinstance(history, torch.Tensor):
            raise TypeError("history must be a torch.Tensor")
        if history.ndim != 4 or any(size == 0 for size in history.shape):
            raise ValueError(
                "history must have shape (batch, channels, height, width) with nonempty axes"
            )
        if history.dtype != torch.float32:
            raise TypeError("history must have float32 dtype")
        if history.shape[1] != self.in_channels:
            raise ValueError(f"history must have {self.in_channels} channels")
        if history.shape[-2:] != (self.grid_size, self.grid_size):
            raise ValueError(
                f"history must have spatial shape ({self.grid_size}, {self.grid_size})"
            )
        return super().forward(history)
