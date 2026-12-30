"""Learned shearlet Fourier multiplier for two-dimensional fields."""

import math

import torch
from torch import nn

from operatorbench.layers.shearlets import _build_basis, default_shears, shearlet_basis
from operatorbench.utils import grid_shape


class ShearletConv2d(nn.Module):
    """Apply a learned channel mixer built from four terms per shearlet band.

    Input and output have shape (batch, channels, height, width) and dtype float32.
    Size is a square integer or (height, width) pair, fixed at construction.
    To transfer trained weights to a
    new grid, construct another layer with the same reference_size and shear
    schedule, then load its state dictionary. The reference size and schedule
    are saved with the weights and checked on load; basis buffers are rebuilt.
    The two grids represent the same
    periodic domain; the basis applies the reference-frequency cutoff.
    """

    def __init__(self, channels, size, *, reference_size=None, shears=None):
        super().__init__()
        if not isinstance(channels, int) or isinstance(channels, bool):
            raise TypeError("channels must be an integer")
        if channels < 1:
            raise ValueError("channels must be positive")

        basis = shearlet_basis(size, reference_size=reference_size, shears=shears)
        self.channels = channels
        self.shape = grid_shape(size, "size")
        self.size = size if isinstance(size, int) else self.shape
        reference = size if reference_size is None else reference_size
        reference_shape = grid_shape(reference, "reference_size")
        self.reference_size = (
            reference if isinstance(reference, int) else reference_shape
        )
        self.shears = (
            default_shears(self.reference_size) if shears is None else tuple(shears)
        )
        self.basis_version = 2
        self.register_buffer("basis_real", basis.real.contiguous(), persistent=False)
        self.register_buffer("basis_imag", basis.imag.contiguous(), persistent=False)
        bands, terms = basis.shape[:2]
        self.weight = nn.Parameter(
            torch.randn(bands, terms, channels, channels, dtype=torch.float32)
            / (channels * math.sqrt(terms))
        )

    def get_extra_state(self):
        """Save the construction settings required to interpret the weights."""
        return {
            "reference_size": self.reference_size,
            "shears": self.shears,
            "basis_version": self.basis_version,
        }

    def set_extra_state(self, state):
        """Restore the low-pass basis in which the saved matrices were trained."""
        if not isinstance(state, dict):
            raise RuntimeError("invalid shearlet basis settings")
        settings = state.copy()
        version = settings.pop("basis_version", 1)
        if settings != {"reference_size": self.reference_size, "shears": self.shears}:
            raise RuntimeError("saved reference_size and shears must match the layer")
        if type(version) is not int or version not in (1, 2):
            raise RuntimeError(f"unsupported shearlet basis version: {version!r}")
        if version != self.basis_version:
            lowpass = _build_basis(
                self.shape, self.reference_size, self.shears,
                lowpass_only=True, legacy_lowpass=(version == 1),
            )[0]
            self.basis_real[0].copy_(lowpass.real)
            self.basis_imag[0].copy_(lowpass.imag)
            self.basis_version = version

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.ndim != 4 or x.shape[0] == 0:
            raise ValueError(
                "x must have shape (batch, channels, height, width) with a nonempty batch"
            )
        if x.shape[1:] != (self.channels, *self.shape):
            raise ValueError(
                f"x must have shape (batch, {self.channels}, {self.shape[0]}, {self.shape[1]})"
            )
        if x.dtype != torch.float32:
            raise TypeError("x must have float32 dtype")

        kernel_real = torch.einsum("lbhw,lbio->iohw", self.basis_real, self.weight)
        kernel_imag = torch.einsum("lbhw,lbio->iohw", self.basis_imag, self.weight)
        spectrum = torch.fft.rfft2(x)
        output = torch.einsum(
            "bihw,iohw->bohw", spectrum, torch.complex(kernel_real, kernel_imag)
        )
        return torch.fft.irfft2(output, s=self.shape)
