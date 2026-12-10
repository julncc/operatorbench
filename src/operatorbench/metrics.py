"""Errors and radial field-power spectra for batches of trajectories.

Prediction and reference tensors have axes (trajectory, time, height, width,
variable). L1 and L2 are discrete norms of each complete trajectory, averaged
across trajectories. Relative errors use a joint norm over all variables.

The spectrum accepts scalar fields with axes (trajectory, height, width) and
uses the full two-dimensional FFT with forward normalization. It bins squared
Fourier amplitudes by rounded radial integer wavenumber and averages over the
batch. Its sum equals the mean spatial squared amplitude, up to FFT roundoff.
It is a field-power spectrum: it does not convert vorticity to velocity or
include the factor one half used in a physical kinetic-energy definition.

All functions return tensors on the input device, preserving float32 or float64
and gradient tracking. Relative error is undefined if a relevant reference
norm is zero, so those inputs raise ValueError. Inputs and results must be finite.
"""

import torch

__all__ = [
    "l1_error",
    "l2_error",
    "relative_l2_full",
    "relative_l2_per_step",
    "energy_spectrum",
]


def _field_tensor(value, name, ndim):
    """Check the tensor layout and numerical types used by these metrics."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have float32 or float64 dtype")
    if value.ndim != ndim or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have {ndim} nonempty axes")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")


def _error(prediction, reference):
    """Validate matching trajectory tensors and return their difference."""
    _field_tensor(prediction, "prediction", 5)
    _field_tensor(reference, "reference", 5)
    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference must have the same shape")
    if prediction.dtype != reference.dtype or prediction.device != reference.device:
        raise ValueError("prediction and reference must have the same dtype and device")
    return prediction - reference


def _finite_result(result):
    """Reject numerical overflow rather than return an invalid metric."""
    if not torch.isfinite(result).all():
        raise ValueError("metric result must be finite")
    return result


def l1_error(prediction, reference):
    """Mean over trajectories of the sum of absolute errors per trajectory."""
    error = _error(prediction, reference).flatten(start_dim=1)
    return _finite_result(error.abs().sum(dim=1).mean())


def l2_error(prediction, reference):
    """Mean over trajectories of the Euclidean error norm per trajectory."""
    error = _error(prediction, reference).flatten(start_dim=1)
    return _finite_result(torch.linalg.vector_norm(error, dim=1).mean())


def relative_l2_full(prediction, reference):
    """Mean of each trajectory's L2 error divided by its reference L2 norm."""
    error = _error(prediction, reference).flatten(start_dim=1)
    target_norm = _finite_result(
        torch.linalg.vector_norm(reference.flatten(start_dim=1), dim=1)
    )
    if (target_norm == 0).any():
        raise ValueError(
            "relative_l2_full requires nonzero reference norm for every trajectory"
        )
    ratios = torch.linalg.vector_norm(error, dim=1) / target_norm
    return _finite_result(ratios.mean())


def relative_l2_per_step(prediction, reference):
    """Return one mean relative L2 error per time step, averaged over trajectories."""
    error = _error(prediction, reference).flatten(start_dim=2)
    target_norm = _finite_result(
        torch.linalg.vector_norm(reference.flatten(start_dim=2), dim=2)
    )
    if (target_norm == 0).any():
        raise ValueError(
            "relative_l2_per_step requires nonzero reference norm for every frame"
        )
    ratios = torch.linalg.vector_norm(error, dim=2) / target_norm
    return _finite_result(ratios.mean(dim=0))


def energy_spectrum(fields):
    """Return mean squared Fourier amplitudes summed into all radial shells.

    fields is a batch of scalar fields (N, H, W) on a periodic rectangular
    grid. A bin with index k contains all integer-frequency pairs whose radius
    rounds to k; ties follow torch.round. Frequencies are cycles per domain
    in each direction, so equal physical domain lengths are assumed when
    interpreting the bins as isotropic physical wavenumbers. All represented
    corners and Nyquist frequencies are included. The returned one-dimensional
    tensor has bins from zero to the largest represented rounded radius.
    """
    _field_tensor(fields, "fields", 3)
    _, height, width = fields.shape
    ky = torch.fft.fftfreq(height, d=1 / height, device=fields.device)
    kx = torch.fft.fftfreq(width, d=1 / width, device=fields.device)
    y, x = torch.meshgrid(ky, kx, indexing="ij")
    shells = torch.round(torch.sqrt(y.square() + x.square())).long().flatten()
    power = torch.fft.fft2(fields, norm="forward").abs().square().mean(dim=0)
    spectrum = power.new_zeros(int(shells.max().item()) + 1)
    spectrum = spectrum.scatter_add(0, shells, power.flatten())
    return _finite_result(spectrum)
