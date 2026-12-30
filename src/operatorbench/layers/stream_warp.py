"""Predict and compose periodic flows from learned stream functions."""

import math
from numbers import Real

import torch
from torch import nn
import torch.nn.functional as F


def _field(field, channels=None):
    """Check the float32 image layout shared by the warp operations."""
    if not isinstance(field, torch.Tensor):
        raise TypeError("field must be a torch.Tensor")
    if field.ndim != 4 or field.shape[0] < 1 or field.shape[1] < 1:
        raise ValueError(
            "field must have shape (batch, channels, height, width) with nonempty batch and channels"
        )
    if min(field.shape[-2:]) < 2:
        raise ValueError("field height and width must be at least 2")
    if channels is not None and field.shape[1] != channels:
        raise ValueError(f"field must have {channels} channels")
    if field.dtype != torch.float32:
        raise TypeError("field must have float32 dtype")


def _identity_grid(field):
    """Return the align-corners coordinate of every input pixel."""
    batch, _, height, width = field.shape
    y = torch.linspace(-1, 1, height, device=field.device, dtype=field.dtype)
    x = torch.linspace(-1, 1, width, device=field.device, dtype=field.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1).expand(batch, -1, -1, 2)


def _sample(field, grid, mode):
    """Sample a padded periodic field at align-corners coordinates."""
    height, width = field.shape[-2:]
    x = torch.remainder((grid[..., 0] + 1) * (width - 1) / 2, width)
    y = torch.remainder((grid[..., 1] + 1) * (height - 1) / 2, height)
    if mode == "bilinear":
        padded = F.pad(field, (0, 1, 0, 1), mode="circular")
        coordinates = torch.stack((2 * x / width - 1, 2 * y / height - 1), dim=-1)
    else:
        padded = F.pad(field, (1, 2, 1, 2), mode="circular")
        coordinates = torch.stack(
            (2 * (x + 1) / (width + 2) - 1, 2 * (y + 1) / (height + 2) - 1), dim=-1
        )
    return F.grid_sample(
        padded, coordinates, mode=mode, padding_mode="border", align_corners=True
    )


def periodic_sample(field, grid, *, mode="bilinear"):
    """Sample a float32 field periodically at (batch, height, width, 2) coordinates.

    Grid coordinates are ordered (x, y) with align-corners spacing. A horizontal
    pixel is 2/(width-1), and a complete wrap is 2*width/(width-1); the vertical
    convention is analogous. Bilinear and bicubic interpolation are supported.
    The output grid may have a different spatial shape from the input field.
    """
    _field(field)
    if not isinstance(grid, torch.Tensor):
        raise TypeError("grid must be a torch.Tensor")
    if grid.ndim != 4 or grid.shape[0] != field.shape[0] or grid.shape[-1] != 2:
        raise ValueError(
            "grid must have shape (batch, height, width, 2) with the same batch as field"
        )
    if grid.shape[1] < 1 or grid.shape[2] < 1:
        raise ValueError("grid height and width must be nonempty")
    if grid.dtype != field.dtype:
        raise TypeError("grid and field must have the same dtype")
    if grid.device != field.device:
        raise ValueError("grid and field must be on the same device")
    if mode not in ("bilinear", "bicubic"):
        raise ValueError("mode must be 'bilinear' or 'bicubic'")
    return _sample(field, grid, mode)


def _periodic_coordinates(field):
    """Return sine and cosine coordinates for the input grid."""
    batch, _, height, width = field.shape
    y = torch.arange(height, device=field.device, dtype=field.dtype)[:, None].expand(
        height, width
    )
    x = torch.arange(width, device=field.device, dtype=field.dtype)[None, :].expand(
        height, width
    )
    ax, ay = 2 * math.pi * x / width, 2 * math.pi * y / height
    return torch.stack(
        (torch.sin(ax), torch.cos(ax), torch.sin(ay), torch.cos(ay))
    ).expand(batch, -1, -1, -1)


def _gaussian_sigmas(sigma, name="sigma"):
    """Validate a scalar or (height, width) Gaussian pixel scale."""
    values = sigma if isinstance(sigma, (tuple, list)) else (sigma, sigma)
    if len(values) != 2:
        raise ValueError(f"{name} must be a real number or a pair of real numbers")
    for value in values:
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"{name} must be a real number or a pair of real numbers")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    return tuple(float(value) for value in values)


def _smooth(field, sigma):
    """Apply a separable Gaussian with independent height/width pixel scales."""
    sigma_y, sigma_x = (sigma, sigma) if isinstance(sigma, Real) else sigma
    radius_y, radius_x = math.ceil(3 * sigma_y), math.ceil(3 * sigma_x)
    offsets_x = torch.arange(
        -radius_x, radius_x + 1, device=field.device, dtype=field.dtype
    )
    offsets_y = torch.arange(
        -radius_y, radius_y + 1, device=field.device, dtype=field.dtype
    )
    kernel_x = torch.exp(-0.5 * (offsets_x / sigma_x) ** 2)
    kernel_y = torch.exp(-0.5 * (offsets_y / sigma_y) ** 2)
    kernel_x, kernel_y = kernel_x / kernel_x.sum(), kernel_y / kernel_y.sum()
    channels = field.shape[1]
    horizontal = kernel_x.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel_y.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    field = F.conv2d(
        F.pad(field, (radius_x, radius_x, 0, 0), mode="circular"),
        horizontal,
        groups=channels,
    )
    return F.conv2d(
        F.pad(field, (0, 0, radius_y, radius_y), mode="circular"),
        vertical,
        groups=channels,
    )


class _FourierConv2d(nn.Module):
    """Mix channels on the positive and negative low-frequency blocks."""

    def __init__(self, channels, modes):
        super().__init__()
        self.modes = modes
        scale = 1 / (channels * channels)
        self.w1 = nn.Parameter(
            scale * torch.randn(channels, channels, modes, modes, dtype=torch.cfloat)
        )
        self.w2 = nn.Parameter(
            scale * torch.randn(channels, channels, modes, modes, dtype=torch.cfloat)
        )

    def forward(self, field):
        batch, channels, height, width = field.shape
        spectrum = torch.fft.rfft2(field)
        output = torch.zeros(
            batch,
            channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=field.device,
        )
        modes = self.modes
        output[:, :, :modes, :modes] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[:, :, :modes, :modes], self.w1
        )
        output[:, :, -modes:, :modes] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[:, :, -modes:, :modes], self.w2
        )
        return torch.fft.irfft2(output, s=(height, width))


class StreamWarp(nn.Module):
    """Predict periodic incompressible velocities and compose their flow maps.

    Input is float32 (batch, in_channels, height, width). Return a coordinate
    map (batch, height, width, 2) and a list of float32 velocities, each shaped
    (batch, 2, height, width). The map can sample fields using periodic_sample.
    Each flow combines a periodic stream-function curl with a spatially
    constant (x, y) velocity predicted from the pooled history features.
    Both projections start at zero, so the initial map is the identity.

    The grid must contain the requested modes and fit the Gaussian radius on
    each axis. Sigma is a positive scalar or (height, width) pair measured in
    pixels. Each velocity is integrated for unit
    time by `steps` scaling-and-squaring iterations using bilinear sampling.
    The spatial discretization and interpolation do not guarantee an exactly
    volume-preserving or invertible discrete map.
    """

    _version = 2  # Version 1 has only the stream-function branch.

    def __init__(
        self,
        in_channels,
        *,
        flows=2,
        width=8,
        modes=8,
        layers=3,
        sigma=4.0,
        steps=7,
        scale=20.0,
    ):
        super().__init__()
        for name, value, minimum in (
            ("in_channels", in_channels, 1),
            ("flows", flows, 1),
            ("width", width, 1),
            ("modes", modes, 1),
            ("layers", layers, 1),
            ("steps", steps, 0),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        sigmas = _gaussian_sigmas(sigma)
        if not isinstance(scale, Real) or isinstance(scale, bool):
            raise TypeError("scale must be a real number")
        if not math.isfinite(scale):
            raise ValueError("scale must be finite")

        self.in_channels, self.flows = in_channels, flows
        self.modes, self.steps = modes, steps
        self.sigma = float(sigma) if isinstance(sigma, Real) else sigmas
        self.lift = nn.Conv2d(in_channels + 4, width, 1)
        self.spec = nn.ModuleList([_FourierConv2d(width, modes) for _ in range(layers)])
        self.pw = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, 32, 1), nn.GELU(), nn.Conv2d(32, flows, 1)
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)
        self.scale = nn.Parameter(torch.tensor(float(scale), dtype=torch.float32))
        self.drift = nn.Linear(width, 2 * flows)
        nn.init.zeros_(self.drift.weight)
        nn.init.zeros_(self.drift.bias)

    @staticmethod
    def _is_legacy_state(state_dict, prefix, local_metadata):
        return (
            local_metadata.get("version", 1) < 2
            and prefix + "proj.2.weight" in state_dict
            and prefix + "drift.weight" not in state_dict
            and prefix + "drift.bias" not in state_dict
        )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        # Old checkpoints represent precisely zero drift, even when loaded into
        # a model whose drift has already been trained.
        if self._is_legacy_state(state_dict, prefix, local_metadata):
            stream_weight = state_dict[prefix + "proj.2.weight"]
            for name, parameter in self.drift.named_parameters():
                state_dict[prefix + "drift." + name] = stream_weight.new_zeros(parameter.shape)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def velocities(self, field):
        """Return mean drift plus periodic curl in backward sampling coordinates."""
        _field(field, self.in_channels)
        height, width = field.shape[-2:]
        if height < 2 * self.modes or width // 2 + 1 < self.modes:
            raise ValueError("field grid is too small for the requested modes")
        sigma_y, sigma_x = _gaussian_sigmas(self.sigma)
        if height < math.ceil(3 * sigma_y) or width < math.ceil(3 * sigma_x):
            raise ValueError("field grid is too small for the Gaussian sigma")

        hidden = self.lift(torch.cat((field, _periodic_coordinates(field)), dim=1))
        for index, (spectral, pointwise) in enumerate(zip(self.spec, self.pw)):
            hidden = spectral(hidden) + pointwise(hidden)
            if index < len(self.spec) - 1:
                hidden = F.gelu(hidden)
        stream = _smooth(self.proj(hidden), self.sigma) * self.scale
        dx = (torch.roll(stream, -1, -1) - torch.roll(stream, 1, -1)) * (width - 1) / 4
        dy = (torch.roll(stream, -1, -2) - torch.roll(stream, 1, -2)) * (height - 1) / 4
        drift = self.drift(hidden.mean(dim=(-2, -1))).reshape(
            field.shape[0], self.flows, 2, 1, 1
        )
        return [
            torch.stack((dy[:, k], -dx[:, k]), dim=1) + drift[:, k]
            for k in range(self.flows)
        ]

    def exp_disp(self, velocity):
        """Integrate a stationary velocity into a displacement for one unit of time."""
        _field(velocity, channels=2)
        grid = _identity_grid(velocity)
        displacement = velocity / (2**self.steps)
        for _ in range(self.steps):
            displaced = grid + displacement.permute(0, 2, 3, 1)
            displacement = displacement + _sample(displacement, displaced, "bilinear")
        return displacement

    def forward(self, field):
        velocities = self.velocities(field)
        grid = _identity_grid(field)
        displacement = self.exp_disp(velocities[-1])
        for velocity in reversed(velocities[:-1]):
            next_displacement = self.exp_disp(velocity)
            displaced = grid + displacement.permute(0, 2, 3, 1)
            displacement = displacement + _sample(
                next_displacement, displaced, "bilinear"
            )
        return grid + displacement.permute(0, 2, 3, 1), velocities
