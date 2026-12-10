"""Lagrangian shearlet neural operator for one-step prediction."""

import math
from numbers import Real

import torch
from torch import nn
import torch.nn.functional as F

from ..layers import ShearletConv2d, StreamWarp, periodic_sample
from ..layers.stream_warp import _periodic_coordinates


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

    Input is float32 (batch, history * channels_per_frame, grid_size,
    grid_size), with channels ordered by time then field component.
    Prediction and auxiliary['z_last'] have channels_per_frame output channels
    on the same grid. auxiliary['reg'] is the weighted sum of mean squared velocities.
    The training loop can use z_last and w_align for the separate alignment loss.

    Set warp_only=True for transport pretraining. In that mode the prediction
    is the transported latest frame and the shearlet core is not evaluated.
    The final core projection starts at zero, so joint training also starts
    from the transported latest frame.

    grid_size is the grid used by this model instance, including
    during training. train_grid_size is the training grid and defaults to
    grid_size. To transfer weights, construct a model with the new
    inference grid and the original training grid, representing the same domain.
    warp_sigma is measured in training-grid pixels and scaled by
    grid_size/train_grid_size; by default it is 4*grid_size/256.
    """

    def __init__(
        self,
        history,
        channels_per_frame,
        grid_size,
        *,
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
        for name, value in (
            ("history", history),
            ("channels_per_frame", channels_per_frame),
            ("core_width", core_width),
            ("core_layers", core_layers),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be positive")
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
        for name, value in (("w_align", w_align), ("w_v", w_v)):
            if not isinstance(value, Real) or isinstance(value, bool):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if warp_sigma is not None:
            if not isinstance(warp_sigma, Real) or isinstance(warp_sigma, bool):
                raise TypeError("warp_sigma must be a real number or None")
            sigma = warp_sigma * grid_size / train_grid_size
        else:
            sigma = 4.0 * grid_size / 256

        self.history, self.channels_per_frame = history, channels_per_frame
        self.grid_size, self.train_grid_size = grid_size, train_grid_size
        self.w_align, self.w_v = float(w_align), float(w_v)
        self.warp_only = False
        input_channels = history * channels_per_frame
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
            and history.shape[-2:] != (self.grid_size, self.grid_size)
        ):
            raise ValueError(
                f"history must have spatial shape ({self.grid_size}, {self.grid_size})"
            )
        mapping, velocities = self.warp(history)
        warped = periodic_sample(history, mapping, mode="bicubic")
        last = warped[:, -self.channels_per_frame :]
        regularization = self.w_v * sum(
            velocity.square().mean() for velocity in velocities
        )
        auxiliary = {"reg": regularization, "z_last": last}
        if self.warp_only:
            return last, auxiliary
        return last + self.core(warped), auxiliary
