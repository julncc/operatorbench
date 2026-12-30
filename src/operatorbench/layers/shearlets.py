"""Construct the fixed shearlet windows and four SNO frequency basis terms.

Each window contributes its power and a radial term. The low-pass window
also has independent vertical and horizontal phase terms. Directional bands
use an angular offset and a phase term along the band's direction.
Reference-grid statistics are reused on another grid.
"""

import math

import torch

from operatorbench.utils import grid_shape

__all__ = ["default_shears", "shearlet_windows", "shearlet_basis"]


def default_shears(reference_size):
    """Return the shear schedule selected by the largest training-grid axis."""
    shape = grid_shape(reference_size, "reference_size")
    if max(shape) <= 128:
        return (1, 1, 2, 2, 4, 4)
    return (1, 1, 2, 2, 4, 4, 8)


def _shears(shears, reference_size):
    if shears is None:
        return default_shears(reference_size)
    if not isinstance(shears, (tuple, list)):
        raise TypeError("shears must be a tuple or list of positive integers")
    for value in shears:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("shears must contain integers")
        if value < 1:
            raise ValueError("shears must contain positive integers")
    return tuple(shears)


def _frequencies(size):
    height, width = grid_shape(size, "size")
    ky = torch.fft.fftfreq(height, d=1.0 / height, dtype=torch.float32, device="cpu")
    kx = torch.fft.rfftfreq(width, d=1.0 / width, dtype=torch.float32, device="cpu")
    return torch.meshgrid(ky, kx, indexing="ij")


def _bump(offset):
    return torch.where(
        offset.abs() < 1, torch.cos(0.5 * math.pi * offset), torch.zeros_like(offset)
    )


def shearlet_windows(size, shears=None):
    """Return normalized float32 windows on a rectangular rFFT grid.

    Size is a square integer or a (height, width) pair. The result shape is
    (1 + 4*sum(shears), height, width//2 + 1). The first band is
    lowpass; each later scale contains horizontal bands followed by vertical
    interior bands. Empty bands remain in place. Default shears depend on size;
    an empty schedule creates one full-band window. Results are built on CPU.
    """
    grid_shape(size, "size")
    shears = _shears(shears, size)
    ky, kx = _frequencies(size)
    log_radius = torch.log2(torch.sqrt(kx**2 + ky**2).clamp_min(1e-9))
    radial = []
    for level in range(len(shears) + 1):
        window = _bump(log_radius - level)
        if level == 0:
            window = torch.where(log_radius <= 0, torch.ones_like(window), window)
        if level == len(shears):
            window = torch.where(log_radius >= level, torch.ones_like(window), window)
        radial.append(window)

    horizontal = (ky.abs() <= kx.abs()).float()
    vertical = 1.0 - horizontal
    slope_h = ky / kx.abs().clamp_min(1e-9) * torch.sign(kx + 1e-12)
    slope_v = kx / ky.abs().clamp_min(1e-9) * torch.sign(ky + 1e-12)
    windows = [radial[0]]
    for level, count in enumerate(shears, start=1):
        for shear in range(-count, count + 1):
            angular = horizontal * _bump(count * slope_h - shear)
            if abs(shear) == count:
                angular = angular + vertical * _bump(count * slope_v - shear)
            windows.append(radial[level] * angular)
        for shear in range(-count + 1, count):
            angular = vertical * _bump(count * slope_v - shear)
            windows.append(radial[level] * angular)
    windows = torch.stack(windows)
    return windows / torch.sqrt(windows.square().sum(0, keepdim=True)).clamp_min(1e-9)


def _band_statistics(windows, size):
    """Find each reference band's radial center, angle and spreads."""
    ky, kx = _frequencies(size)
    radius = torch.sqrt(kx**2 + ky**2)
    log_radius = torch.log2(radius.clamp_min(0.5))
    angle = torch.atan2(ky, kx)
    statistics = []
    for window in windows:
        power = window.square()
        total = power.sum()
        if total == 0:
            statistics.append(None)
            continue
        weights = power / total
        center = (weights * log_radius).sum()
        cosine = (weights * torch.cos(2 * angle)).sum()
        sine = (weights * torch.sin(2 * angle)).sum()
        isotropic = math.hypot(cosine.item(), sine.item()) < 0.3
        direction = 0.5 * torch.atan2(sine, cosine)
        radial_spread = (weights * (log_radius - center) ** 2).sum().sqrt() + 1e-6
        angle_offset = (
            torch.remainder(angle - direction + math.pi / 2, math.pi) - math.pi / 2
        )
        angular_spread = (weights * angle_offset**2).sum().sqrt() + 1e-6
        statistics.append((center, radial_spread, direction, angular_spread, isotropic))
    return statistics


def shearlet_basis(size, *, reference_size=None, shears=None):
    """Return complex64 SNO terms with shape (bands, 4, height, width//2+1).

    Size and reference_size are square integers or (height, width) pairs.
    Statistics and the default shear schedule come from reference_size, which
    defaults to size. On a different grid, frequencies are kept only when
    |ky| < reference_height//2 and kx < reference_width//2. At the reference
    resolution every frequency is kept. Frequencies count cycles along each
    normalized periodic domain axis; no physical aspect ratio is inferred.
    Results are built on CPU.

    A band with no reference-grid power has no defined statistics. Its first
    basis term remains its current-grid squared window; its other terms are
    zero. This preserves the band count and avoids undefined values.
    """
    return _build_basis(size, reference_size, shears)


def _build_basis(size, reference_size, shears, *, lowpass_only=False, legacy_lowpass=False):
    """Build all bands, or just band zero when restoring a checkpoint's layout."""
    shape = grid_shape(size, "size")
    if reference_size is None:
        reference_size = size
    reference_shape = grid_shape(reference_size, "reference_size")
    shears = _shears(shears, reference_size)
    reference = shearlet_windows(reference_size, shears)
    windows = reference if shape == reference_shape else shearlet_windows(size, shears)
    if lowpass_only:
        reference, windows = reference[:1], windows[:1]
    statistics = _band_statistics(reference, reference_size)
    ky, kx = _frequencies(size)
    radius = torch.sqrt(kx**2 + ky**2)
    log_radius = torch.log2(radius.clamp_min(0.5))
    angle = torch.atan2(ky, kx)
    if shape == reference_shape:
        keep = torch.ones_like(radius)
    else:
        keep = (
            (ky.abs() < reference_shape[0] // 2) & (kx.abs() < reference_shape[1] // 2)
        ).float()
    basis = torch.zeros(
        (len(windows), 4, *radius.shape), dtype=torch.complex64, device="cpu"
    )
    for index, stats in enumerate(statistics):
        power = windows[index].square() * keep
        basis[index, 0] = power
        if stats is None:
            continue
        center, radial_spread, direction, angular_spread, isotropic = stats
        radial = (log_radius - center) / radial_spread
        basis[index, 1] = power * radial
        if index == 0 and not legacy_lowpass:
            # Odd real-field multipliers vanish at their own axis's Nyquist
            # frequency, where positive and negative frequencies coincide.
            phase_y = ky / (radius + 1.0)
            phase_x = kx / (radius + 1.0)
            if shape[0] % 2 == 0:
                phase_y[shape[0] // 2, :] = 0
            if shape[1] % 2 == 0:
                phase_x[:, -1] = 0
            basis[0, 2] = 1j * power * phase_y
            basis[0, 3] = 1j * power * phase_x
            continue
        if isotropic:
            angular = torch.zeros_like(angle)
            dx, dy = 1.0, 0.0
        else:
            angular = (
                torch.remainder(angle - direction + math.pi / 2, math.pi) - math.pi / 2
            ) / angular_spread
            dx, dy = math.cos(direction.item()), math.sin(direction.item())
        directional = (kx * dx + ky * dy) / (radius + 1.0)
        basis[index, 2] = power * angular
        basis[index, 3] = 1j * power * directional
    if not torch.isfinite(basis).all():
        raise ValueError("shearlet basis contains nonfinite values")
    return basis
