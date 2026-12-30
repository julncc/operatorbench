"""Resolve a generated training recipe at one physical parameter value."""

from copy import deepcopy
import math
import sys


def _finite_parameter(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not -sys.float_info.max <= value <= sys.float_info.max:
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def fixed_parameters(
    source, *, diffusivity=None, wave_speed=None, principal_angle_degrees=None,
    speed_multiplier=None,
):
    """Copy the saved recipe, optionally choosing one fixed physical coefficient.

    A tensor angle retains its supplied representation, as in Datum's scalar
    recipes. The advection multiplier acts on the saved base velocity.
    """
    parameters = deepcopy(source["parameters"])
    overrides = {
        "diffusivity": diffusivity, "wave_speed": wave_speed,
        "principal_angle_degrees": principal_angle_degrees,
        "speed_multiplier": speed_multiplier,
    }
    selected = [(name, value) for name, value in overrides.items() if value is not None]
    if not selected:
        return parameters
    if len(selected) != 1:
        raise ValueError("choose only one physical parameter override per evaluation")
    name, value = selected[0]
    value = _finite_parameter(value, name)
    if name != "principal_angle_degrees" and value <= 0:
        raise ValueError(f"{name} must be positive")

    problem = source["problem"]
    ratio = _finite_parameter(parameters.get("anisotropy_ratio", 1), "anisotropy_ratio")
    if name in ("diffusivity", "wave_speed"):
        target = "controlled_diffusion" if name == "diffusivity" else "controlled_wave"
        if problem != target or ratio != 1:
            raise ValueError(f"{name} requires isotropic {target}")
        if name == "diffusivity":
            trace = 2.0 * value
            trace_key, population_key = "diffusion_trace", "diffusivities"
        else:
            trace = 2.0 * value * value
            trace_key, population_key = "wave_speed_squared_trace", "wave_speeds"
        if not math.isfinite(trace) or trace <= 0:
            raise ValueError(f"{name} must give a finite positive tensor trace")
        parameters.pop(population_key, None)
        parameters[trace_key] = trace
    elif name == "principal_angle_degrees":
        if problem not in ("controlled_diffusion", "controlled_wave") or ratio <= 1:
            raise ValueError("principal_angle_degrees requires anisotropic controlled diffusion or wave")
        parameters.pop("principal_angles_degrees", None)
        parameters["angle_degrees"] = value
    else:
        if problem != "linear_advection" or parameters.get("sampler", "fourier") != "fourier":
            raise ValueError("speed_multiplier requires Fourier linear_advection")
        # Defaults are the reference velocity of Datum's Fourier advection recipe.
        cx = _finite_parameter(parameters.get("cx", 1.0), "cx")
        cy = _finite_parameter(parameters.get("cy", 0.7), "cy")
        if cx == cy == 0:
            raise ValueError("speed_multiplier requires a nonzero base velocity")
        for key, base in (("cx", cx), ("cy", cy)):
            component = value * base
            if not math.isfinite(component) or (base != 0 and component == 0):
                raise ValueError("speed_multiplier gives an unrepresentable velocity")
            parameters[key] = component
        parameters.pop("speed_multipliers", None)
    return parameters
