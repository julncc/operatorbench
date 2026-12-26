"""Lagrangian shearlet neural operator for one-step prediction."""

import math
from numbers import Real

import torch
from torch import nn
import torch.nn.functional as F

from operatorbench.layers import ShearletConv2d, StreamWarp, periodic_sample
from operatorbench.layers.stream_warp import _gaussian_sigmas, _periodic_coordinates
from operatorbench.utils import grid_shape


class _ShearletCore(nn.Module):
    """Lift the warped history, apply shearlet blocks, and project a correction."""

    def __init__(
        self,
        input_channels,
        channels_per_frame,
        grid_size,
        train_grid_size,
        shears,
        width,
        layers,
    ):
        super().__init__()
        self.lift = nn.Conv2d(input_channels + 4, width, 1)
        self.spec = nn.ModuleList(
            [
                ShearletConv2d(
                    width, grid_size, reference_size=train_grid_size, shears=shears
                )
                for _ in range(layers)
            ]
        )
        self.w = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, channels_per_frame, 1)
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, history):
        hidden = self.lift(torch.cat((history, _periodic_coordinates(history)), dim=1))
        for index, (spectral, pointwise) in enumerate(zip(self.spec, self.w)):
            hidden = spectral(hidden) + pointwise(hidden)
            if index < len(self.spec) - 1:
                hidden = F.gelu(hidden)
        return self.proj(hidden)


class LSNO(nn.Module):
    """Predict one frame from a history using transport and a shearlet correction.

    Input is float32 (batch, history * channels_per_frame + static_channels,
    height, width), with dynamic channels ordered by time then field component,
    followed by stationary conditioning channels. Conditioning informs the
    transport predictor and correction core, but is neither transported nor
    predicted.
    Prediction and auxiliary['z_last'] have channels_per_frame output channels
    on the same grid. auxiliary['reg'] is the weighted sum of mean squared velocities.
    The training loop can use z_last and w_align for the separate alignment loss.

    Set warp_only=True for transport pretraining. In that mode the prediction
    is the transported latest frame and the shearlet core is not evaluated.
    The final core projection starts at zero, so joint training also starts
    from the transported latest frame.

    grid_size is the grid used by this model instance, including
    during training. train_grid_size is the training grid and defaults to
    grid_size. Each grid is an integer square size or a (height, width) pair.
    To transfer weights, construct a model with the new
    inference grid and the original training grid, representing the same domain.
    warp_sigma is a scalar or (height, width) pair in training-grid pixels.
    Each axis is scaled by its current/training grid ratio; defaults are
    4*height/256 and 4*width/256 pixels.

    Construction requires height >= 2*warp_modes and width//2+1 >= warp_modes.
    The Gaussian radius ceil(3*effective_sigma) must fit within each current
    grid axis after scaling. Incompatible settings fail before layers are built;
    modes and smoothing scales are not reduced automatically.
    """

    def __init__(
        self,
        history,
        channels_per_frame,
        grid_size,
        *,
        static_channels=0,
        train_grid_size=None,
        shears=None,
        core_width=10,
        core_layers=4,
        warp_flows=2,
        warp_width=8,
        warp_modes=8,
        warp_layers=3,
        warp_sigma=None,
        warp_steps=7,
        warp_scale=20.0,
        w_align=0.2,
        w_v=1e-3,
    ):
        super().__init__()
        for name, value, minimum in (
            ("history", history, 1),
            ("channels_per_frame", channels_per_frame, 1),
            ("static_channels", static_channels, 0),
            ("core_width", core_width, 1),
            ("core_layers", core_layers, 1),
            ("warp_modes", warp_modes, 1),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if train_grid_size is None:
            train_grid_size = grid_size
        shape = grid_shape(grid_size, "grid_size")
        reference_shape = grid_shape(train_grid_size, "train_grid_size")
        grid_size = grid_size if isinstance(grid_size, int) else shape
        train_grid_size = (
            train_grid_size if isinstance(train_grid_size, int) else reference_shape
        )
        for name, value in (("w_align", w_align), ("w_v", w_v)):
            if not isinstance(value, Real) or isinstance(value, bool):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if warp_sigma is not None:
            sigma_y, sigma_x = _gaussian_sigmas(warp_sigma, "warp_sigma")
            sigmas = (
                sigma_y * shape[0] / reference_shape[0],
                sigma_x * shape[1] / reference_shape[1],
            )
        else:
            sigmas = (4.0 * shape[0] / 256, 4.0 * shape[1] / 256)
        sigmas = _gaussian_sigmas(sigmas, "effective warp_sigma")
        height, width = shape
        maximum_modes = min(height // 2, width // 2 + 1)
        if warp_modes > maximum_modes:
            raise ValueError(
                f"warp_modes={warp_modes} is incompatible with grid_size={shape}; "
                f"requires height >= {2 * warp_modes} and width//2 + 1 >= {warp_modes}; "
                f"maximum warp_modes for this grid is {maximum_modes}"
            )
        for axis, size, effective_sigma in zip(("height", "width"), shape, sigmas):
            radius = 3 * effective_sigma
            if not math.isfinite(radius) or math.ceil(radius) > size:
                raise ValueError(
                    f"warp_sigma gives effective {axis} sigma {effective_sigma:g} "
                    f"on grid_size={shape}; Gaussian radius ceil(3*sigma) "
                    f"must not exceed {axis}={size}"
                )
        sigma = sigmas[0] if sigmas[0] == sigmas[1] else sigmas

        self.history, self.channels_per_frame = history, channels_per_frame
        self.static_channels = static_channels
        self.grid_shape = shape
        self.grid_size, self.train_grid_size = grid_size, train_grid_size
        self.w_align, self.w_v = float(w_align), float(w_v)
        self.warp_only = False
        input_channels = history * channels_per_frame + static_channels
        self.warp = StreamWarp(
            input_channels,
            flows=warp_flows,
            width=warp_width,
            modes=warp_modes,
            layers=warp_layers,
            sigma=sigma,
            steps=warp_steps,
            scale=warp_scale,
        )
        self.core = _ShearletCore(
            input_channels,
            channels_per_frame,
            grid_size,
            train_grid_size,
            shears,
            core_width,
            core_layers,
        )

    def forward(self, history):
        if (
            isinstance(history, torch.Tensor)
            and history.ndim == 4
            and history.shape[-2:] != self.grid_shape
        ):
            raise ValueError(f"history must have spatial shape {self.grid_shape}")
        mapping, velocities = self.warp(history)
        dynamic_channels = self.history * self.channels_per_frame
        dynamic = history[:, :dynamic_channels]
        warped = periodic_sample(dynamic, mapping, mode="bicubic")
        last = warped[:, -self.channels_per_frame :]
        regularization = self.w_v * sum(
            velocity.square().mean() for velocity in velocities
        )
        auxiliary = {"reg": regularization, "z_last": last}
        if self.warp_only:
            return last, auxiliary
        if self.static_channels:
            stationary = history[:, dynamic_channels:]
            warped = torch.cat((warped, stationary), dim=1)
        return last + self.core(warped), auxiliary
