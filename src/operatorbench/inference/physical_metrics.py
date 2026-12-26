"""Select physical diagnostics independently of model training and scaling.

Profiles name quantities supported by each native Well problem. Options are
explicit numerical or physical declarations, never fitted on test trajectories.
Scoring receives one physical-unit forecast and its already-loaded trajectory;
it does not read files, modify arrays, normalize fields or run a model.
"""

from copy import deepcopy
import math

_FLOW = (
    "mass",
    "mass_balance",
    "momentum",
    "kinetic_energy",
    "enstrophy",
    "vorticity",
    "turbulent_rms",
    "positivity",
    "temperature",
    "cold_mass_fraction",
    "temperature_histogram",
    "internal_energy",
    "total_energy",
)
_ACOUSTIC = ("amplitude", "phase", "harmonic", "pressure_power")
_AVAILABLE = {
    "turbulent_radiative_layer_2D": _FLOW,
    "helmholtz_staircase": _ACOUSTIC,
}
_OPTIONS = {
    "turbulent_radiative_layer_2D": ("gamma", "cold_temperature", "temperature_bins"),
    "helmholtz_staircase": ("fluid_mask_value", "phase_amplitude_floor", "omega"),
}


def _positive(value, label, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    try:
        valid = math.isfinite(value) and (value >= 0 if zero else value > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(
            f"{label} must be finite and {'nonnegative' if zero else 'positive'}"
        )


def normalize_physics_selection(dataset, value=None):
    """Validate a JSON-ready diagnostic profile; None explicitly disables it.

    A profile contains metrics and optional options. A saved normalized profile
    additionally includes dataset, which must match the requested source. Unknown
    names, duplicate metrics and missing physical parameters are errors. Return
    an independent copy so later caller mutation cannot change an experiment.
    """
    if dataset not in _AVAILABLE:
        raise ValueError(
            f"physical metrics require a supported Well dataset, got {dataset!r}"
        )
    if value is None:
        value = {"metrics": []}
    if not isinstance(value, dict):
        raise TypeError(f"physical metrics for {dataset} must be an object")
    unknown = value.keys() - {"dataset", "metrics", "options"}
    if unknown or "metrics" not in value:
        raise ValueError(
            f"physical metric profile requires metrics and has unknown keys {sorted(unknown)}"
        )
    if value.get("dataset", dataset) != dataset:
        raise ValueError(f"physical metric profile dataset differs from {dataset!r}")
    metrics = value["metrics"]
    if not isinstance(metrics, list) or any(
        not isinstance(name, str) for name in metrics
    ):
        raise TypeError("physical metrics must be a list of names")
    if len(set(metrics)) != len(metrics):
        raise ValueError("physical metrics must not contain duplicates")
    unknown = set(metrics) - set(_AVAILABLE[dataset])
    if unknown:
        raise ValueError(
            f"unsupported physical metrics for {dataset}: {sorted(unknown)}; choose {_AVAILABLE[dataset]}"
        )
    options = value.get("options", {})
    if not isinstance(options, dict):
        raise TypeError("physical metric options must be an object")
    unknown = options.keys() - set(_OPTIONS[dataset])
    if unknown:
        raise ValueError(
            f"unknown physical metric options for {dataset}: {sorted(unknown)}"
        )
    if "gamma" in options:
        _positive(options["gamma"], "gamma")
        if options["gamma"] <= 1:
            raise ValueError("gamma must be greater than one")
    if set(metrics) & {"internal_energy", "total_energy"} and "gamma" not in options:
        raise ValueError("internal_energy and total_energy require an explicit gamma")
    if "cold_temperature" in options:
        _positive(options["cold_temperature"], "cold_temperature")
    if "cold_mass_fraction" in metrics and "cold_temperature" not in options:
        raise ValueError(
            "cold_mass_fraction requires an explicit cold_temperature in native pressure/density units"
        )
    if "temperature_bins" in options:
        edges = options["temperature_bins"]
        if not isinstance(edges, list) or len(edges) < 2:
            raise ValueError(
                "temperature_bins must contain at least two increasing edges"
            )
        for edge in edges:
            _positive(edge, "temperature_bins edge")
        if any(right <= left for left, right in zip(edges, edges[1:])):
            raise ValueError("temperature_bins edges must be strictly increasing")
    if "temperature_histogram" in metrics and "temperature_bins" not in options:
        raise ValueError("temperature_histogram requires explicit temperature_bins")
    if "omega" in options:
        _positive(options["omega"], "omega")
    if "phase_amplitude_floor" in options:
        _positive(options["phase_amplitude_floor"], "phase_amplitude_floor", zero=True)
    if "fluid_mask_value" in options:
        mask = options["fluid_mask_value"]
        if type(mask) is not int or mask not in (0, 1):
            raise ValueError("fluid_mask_value must be integer zero or one")
    return {"dataset": dataset, "metrics": list(metrics), "options": deepcopy(options)}


def default_physics_profiles():
    """Return independent profiles for diagnostics with no extra physical choices."""
    return {
        "turbulent_radiative_layer_2D": normalize_physics_selection(
            "turbulent_radiative_layer_2D",
            {
                "metrics": [
                    "mass",
                    "mass_balance",
                    "momentum",
                    "kinetic_energy",
                    "enstrophy",
                    "vorticity",
                    "positivity",
                ]
            },
        ),
        "helmholtz_staircase": normalize_physics_selection(
            "helmholtz_staircase",
            {"metrics": list(_ACOUSTIC)},
        ),
    }


def physics_profiles(value):
    """Normalize an explicit per-dataset mapping; omitted datasets are disabled."""
    if not isinstance(value, dict):
        raise TypeError("physical metric profiles must be a per-dataset object")
    unknown = value.keys() - _AVAILABLE.keys()
    if unknown:
        raise ValueError(f"unknown physical metric datasets: {sorted(unknown)}")
    return {
        dataset: normalize_physics_selection(dataset, value.get(dataset))
        for dataset in _AVAILABLE
    }


def evaluate_physics(trajectory, prediction, selection):
    """Compute only selected diagnostics from one physical-unit prediction."""
    dataset = trajectory.provenance.get("dataset_name")
    profile = normalize_physics_selection(dataset, selection)
    if not profile["metrics"]:
        return {}
    if dataset == "turbulent_radiative_layer_2D":
        from operatorbench.inference.flow_metrics import evaluate_flow

        evaluate = evaluate_flow
    else:
        from operatorbench.inference.acoustic_metrics import evaluate_acoustic

        evaluate = evaluate_acoustic
    return evaluate(trajectory, prediction, profile["metrics"], profile["options"])
