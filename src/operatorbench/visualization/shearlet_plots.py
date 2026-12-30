"""Plot the fixed shearlet windows and SNO basis on the real-FFT grid."""

import math

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch

from operatorbench.layers import default_shears, shearlet_basis, shearlet_windows

__all__ = ["plot_shearlet_scale", "plot_shearlet_construction", "plot_shearlet_tiling"]


def _windows(size, reference_size, shears):
    """Build current-grid windows using the training-grid shear schedule."""
    reference_size = size if reference_size is None else reference_size
    default_schedule = default_shears(reference_size)
    if shears is None:
        shears = default_schedule
    windows = shearlet_windows(size, shears)
    return windows, tuple(shears), reference_size


def _scale_bands(shears, scale):
    """Return band indices and labels for one lowpass or directional scale."""
    if not isinstance(scale, int) or isinstance(scale, bool):
        raise TypeError("scale must be an integer")
    if not 0 <= scale <= len(shears):
        raise ValueError(f"scale must be between 0 and {len(shears)}")
    if scale == 0:
        return [0], ["Lowpass · band 0"]
    count = shears[scale - 1]
    first = 1 + 4 * sum(shears[: scale - 1])
    labels = []
    for shear in range(-count, count + 1):
        direction = "diagonal" if abs(shear) == count else "horizontal"
        labels.append(f"{direction}, shear {shear}")
    for shear in range(-count + 1, count):
        labels.append(f"vertical, shear {shear}")
    bands = list(range(first, first + len(labels)))
    return bands, [f"{label} · band {band}" for label, band in zip(labels, bands)]


def _image(axis, values, *, size, title, signed=False, maximum=None):
    """Display the stored rFFT half-grid with centered vertical frequencies."""
    values = torch.fft.fftshift(values, dim=-2).detach().cpu().numpy()
    limit = float(abs(values).max()) if maximum is None else maximum
    if limit == 0:
        limit = 1.0
    image = axis.imshow(
        values,
        origin="lower",
        extent=(-0.5, size // 2 + 0.5, -(size // 2) - 0.5, (size - 1) // 2 + 0.5),
        interpolation="nearest",
        cmap="RdBu_r" if signed else "viridis",
        vmin=-limit if signed else 0,
        vmax=limit,
    )
    axis.set_title(title)
    axis.set_xlabel("$k_x$ (cycles / domain)")
    axis.set_ylabel("$k_y$ (cycles / domain)")
    return image


def _full_plane(half_plane, size):
    """Mirror missing rFFT columns and center both frequency axes."""
    rows = (-torch.arange(size)) % size
    reflected = half_plane[rows, 1 : (size + 1) // 2].flip(-1)
    return torch.fft.fftshift(torch.cat((half_plane, reflected), dim=-1))


def _draw_boundaries(axis, labels, low_edge):
    """Draw boundaries between adjacent frequency bins with different labels."""
    y, x = np.nonzero(labels[:, 1:] != labels[:, :-1])
    vertical = [
        ((low_edge + col + 1, low_edge + row), (low_edge + col + 1, low_edge + row + 1))
        for row, col in zip(y, x)
    ]
    y, x = np.nonzero(labels[1:, :] != labels[:-1, :])
    horizontal = [
        ((low_edge + col, low_edge + row + 1), (low_edge + col + 1, low_edge + row + 1))
        for row, col in zip(y, x)
    ]
    axis.add_collection(
        LineCollection(vertical + horizontal, colors="0.25", linewidths=0.6)
    )


def plot_shearlet_tiling(size, *, band=None, reference_size=None, shears=None):
    """Show the lowpass, cones and dominant shearlet bands on the full plane.

    Each frequency is assigned to its strongest squared window; actual windows
    overlap, so boundaries are only a guide. Missing negative-kx frequencies
    are reflected from the stored rFFT plane. On a different grid, the plot
    includes the basis cutoff. An optional band highlights where it dominates.
    """
    windows, schedule, reference_size = _windows(size, reference_size, shears)
    if band is not None:
        if not isinstance(band, int) or isinstance(band, bool):
            raise TypeError("band must be an integer or None")
        if not 0 <= band < len(windows):
            raise ValueError(f"band must be between 0 and {len(windows) - 1}")

    basis = shearlet_basis(size, reference_size=reference_size, shears=schedule)
    strongest, winners = basis[:, 0].real.max(dim=0)
    winners = _full_plane(winners, size).numpy()
    covered = _full_plane(strongest, size).numpy() > 0
    labels = np.where(covered, winners, -1)

    frequencies = np.arange(-(size // 2), (size - 1) // 2 + 1)
    ky, kx = np.meshgrid(frequencies, frequencies, indexing="ij")
    cones = np.where(
        ~covered, 0, np.where(winners == 0, 1, np.where(np.abs(kx) >= np.abs(ky), 2, 3))
    )
    tiles = np.where(covered, 1, 0)
    if band is not None:
        tiles[covered & (winners == band)] = 2

    edge = -(size // 2) - 0.5
    extent = (edge, edge + size, edge, edge + size)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    axes[0].imshow(
        cones,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap=ListedColormap(["#eeeeee", "#ffffff", "#d2d2d2", "#a5a5a5"]),
        vmin=-0.5,
        vmax=3.5,
    )
    axes[1].imshow(
        tiles,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap=ListedColormap(["#eeeeee", "#ffffff", "#7897b2"]),
        vmin=-0.5,
        vmax=2.5,
    )
    _draw_boundaries(axes[1], labels, edge)
    axes[0].set_title("Lowpass and frequency cones")
    band_title = ""
    if band is not None:
        band_title = (
            f" · band {band} highlighted"
            if np.any(tiles == 2)
            else f" · band {band} has no dominant pixels"
        )
    axes[1].set_title("Dominant shearlet bands" + band_title)
    for axis in axes:
        axis.axhline(0, color="0.35", linewidth=0.7)
        axis.axvline(0, color="0.35", linewidth=0.7)
        axis.set_xlabel("$k_x$ (cycles / domain)")
        axis.set_ylabel("$k_y$ (cycles / domain)")
        axis.set_aspect("equal")
    legend = [
        Patch(facecolor="#ffffff", edgecolor="0.5", label="Lowpass dominant"),
        Patch(facecolor="#d2d2d2", label="Horizontal cone"),
        Patch(facecolor="#a5a5a5", label="Vertical cone"),
    ]
    if not covered.all():
        legend.append(
            Patch(facecolor="#eeeeee", edgecolor="0.5", label="Outside basis")
        )
    axes[0].legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.29),
        ncol=2 if len(legend) == 4 else 3,
        fontsize=8,
    )
    figure.suptitle(
        f"Shearlet frequency tiling · grid {size}, reference {reference_size}\n"
        "Strongest band at each frequency; windows overlap"
    )
    return figure, axes


def plot_shearlet_scale(size, *, scale=1, reference_size=None, shears=None):
    """Return a figure and axes showing the windows at one frequency scale.

    Scale 0 is the lowpass; scales 1 onward show the directional windows.
    The training reference determines the default shear schedule. The displayed
    windows are normalized before any different-resolution basis cutoff.
    Only stored real-FFT frequencies are shown: kx is nonnegative and ky is
    centered. The caller may save, show and close the returned figure.
    """
    windows, schedule, reference_size = _windows(size, reference_size, shears)
    bands, labels = _scale_bands(schedule, scale)
    columns = min(len(bands), 4)
    rows = math.ceil(len(bands) / columns)
    figure, grid = plt.subplots(
        rows,
        columns,
        figsize=(4 * columns, 3.6 * rows),
        squeeze=False,
        layout="constrained",
    )
    axes = list(grid.flat)
    for axis, band, label in zip(axes, bands, labels):
        image = _image(axis, windows[band], size=size, title=label, maximum=1.0)
    for axis in axes[len(bands) :]:
        axis.remove()
    axes = axes[: len(bands)]
    figure.colorbar(image, ax=axes, label="Window value", shrink=0.8)
    figure.suptitle(
        f"Shearlet windows · scale {scale} · grid {size}, reference {reference_size}\n"
        "Normalized windows before any transfer cutoff"
    )
    return figure, axes


def plot_shearlet_construction(size, *, band=1, reference_size=None, shears=None):
    """Return a figure and axes explaining one window and its SNO basis terms.

    Panels show all-window coverage, the selected scale's coverage, the selected
    normalized window, and its four actual basis terms. On a different grid,
    basis terms include the strict reference-frequency cutoff; windows and
    coverage do not. Signed terms use symmetric color scales. Frequencies show
    the stored rFFT half-grid with centered ky and nonnegative kx.
    """
    windows, schedule, reference_size = _windows(size, reference_size, shears)
    if not isinstance(band, int) or isinstance(band, bool):
        raise TypeError("band must be an integer")
    if not 0 <= band < len(windows):
        raise ValueError(f"band must be between 0 and {len(windows) - 1}")
    for scale in range(len(schedule) + 1):
        bands, labels = _scale_bands(schedule, scale)
        if band in bands:
            label = labels[bands.index(band)]
            break
    basis = shearlet_basis(size, reference_size=reference_size, shears=schedule)
    power = windows.square()
    if band == 0:
        phase_panels = (
            (basis[0, 2].imag, "Basis 3: vertical phase", True, None),
            (basis[0, 3].imag, "Basis 4: horizontal phase", True, None),
        )
    else:
        phase_panels = (
            (basis[band, 2].real, "Basis 3: P × angular offset", True, None),
            (basis[band, 3].imag, "Basis 4: imaginary direction", True, None),
        )
    panels = (
        (power.sum(0), "All-window squared coverage", False, 1.0),
        (power[bands].sum(0), f"Scale {scale} squared coverage", False, 1.0),
        (windows[band], "Selected window ψ", False, 1.0),
        (basis[band, 0].real, "Basis 1: P = ψ²", False, 1.0),
        (basis[band, 1].real, "Basis 2: P × radial offset", True, None),
        *phase_panels,
    )
    figure, grid = plt.subplots(
        2, 4, figsize=(18, 8), squeeze=False, layout="constrained"
    )
    axes = list(grid.flat)
    for axis, (values, title, signed, maximum) in zip(axes, panels):
        image = _image(
            axis, values, size=size, title=title, signed=signed, maximum=maximum
        )
        figure.colorbar(image, ax=axis, shrink=0.8)
    axes[-1].remove()
    figure.suptitle(
        f"Shearlet construction · {label} · grid {size}, reference {reference_size}\n"
        "Windows before cutoff; basis terms include any transfer cutoff"
    )
    return figure, axes[: len(panels)]
