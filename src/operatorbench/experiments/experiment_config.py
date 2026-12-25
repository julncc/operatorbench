"""Read and validate the settings for one operator experiment."""

from copy import deepcopy
from inspect import signature
import math
import multiprocessing
from pathlib import Path

from datum.config import WellSourceConfig

from operatorbench.data.data_config import parse_case_config
from operatorbench.utils import grid_shape, read_json
from operatorbench.layers.shearlets import default_shears
from operatorbench.models.model_config import MODEL_TYPES


def _section(value, required, defaults, label):
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - defaults.keys()
    if missing or unknown:
        raise ValueError(
            f"{label}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
        )
    result = deepcopy(defaults)
    result.update(value)
    return result


def _keys(value, required, label):
    """Check one exact configuration object without retaining a copy."""
    _section(value, required, {}, label)


def _integer(value, label, minimum):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")


def _real(value, label, *, allow_zero=False):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{label} must be a real number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (value == 0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be finite and {requirement}")


def _name(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonblank string")


def _data(value, base_dir):
    """Validate per-case declarations and make their paths JSON-ready."""
    _keys(value, ("workers", "cases"), "data")
    _integer(value["workers"], "data.workers", 1)
    cases = value["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("data.cases must be a nonempty list")
    names, paths = set(), set()
    for specification in cases:
        case = parse_case_config(specification, base_dir=base_dir)
        if case.name in names:
            raise ValueError("case names must be unique")
        names.add(case.name)
        path = str(case.artifact_path.resolve())
        if path in paths:
            raise ValueError("case artifact paths must be distinct")
        paths.add(path)
        specification["artifact_path"] = path
        specification["task"]["static_fields"] = list(case.task.static_fields)
        if isinstance(case.source, WellSourceConfig):
            specification["source"]["data_path"] = str(case.source.data_path.resolve())
            specification["source"]["revision"] = case.source.revision
            specification["source"]["nonfinite_policy"] = case.source.nonfinite_policy
        elif specification["source"].get("parameters") is None:
            specification["source"]["parameters"] = {}
        # Recheck after resolving paths, including aliases to the same directory.
        parse_case_config(specification)
    _check_source_artifact_paths(cases)


def _check_source_artifact_paths(cases):
    """Keep every case's artifacts outside every raw Well collection."""
    raw_paths = [
        (case["name"], Path(case["source"]["data_path"]))
        for case in cases
        if case["source"]["provider"] == "the_well"
    ]
    for case in cases:
        output = Path(case["artifact_path"])
        for source_name, raw in raw_paths:
            if output.is_relative_to(raw) or raw.is_relative_to(output):
                raise ValueError(
                    f"case {case['name']!r} artifact_path must not overlap "
                    f"Well case {source_name!r} raw data_path"
                )


def selected_case(settings):
    """Return the declared run case and verify its selected membership index."""
    name = settings["run"]["case"]
    cases = settings["data"]["cases"]
    matches = [case for case in cases if case["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"unknown case or duplicate case: {name!r}")
    case = parse_case_config(matches[0])
    fold = settings["run"]["fold"]
    _integer(fold, "run.fold", 0)
    if fold not in case.folds:
        raise ValueError(f"run.fold {fold} is not selected by case {name!r} folds")
    return case


def _select_case(settings, case_index):
    """Resolve defaults before checking model history for the selected case."""
    cases = settings["data"]["cases"]
    run = settings["run"]
    if case_index is not None:
        _integer(case_index, "case_index", 0)
        if case_index >= len(cases):
            raise ValueError("case_index exceeds configured case count")
        run["case"] = cases[case_index]["name"]
    elif run["case"] is None:
        run["case"] = cases[0]["name"]
    matches = [case for case in cases if case["name"] == run["case"]]
    if not matches:
        raise ValueError(f"unknown case: {run['case']!r}")
    if run["fold"] is None:
        run["fold"] = matches[0]["folds"][0]
    return selected_case(settings)


def _check_pretraining_sources(settings):
    """Prevent repeated full-source reads from temporal-window pretraining."""
    if not settings["pretraining"]["enabled"]:
        return
    for case in settings["data"]["cases"]:
        if case["source"]["provider"] == "the_well":
            raise ValueError(
                "Well cases require pretraining.enabled=False; on-demand "
                "transport-window pretraining is not supported"
            )


def _model(value, task):
    _keys(value, ("model", "parameters"), "model")
    name = value["model"]
    if not isinstance(name, str) or name not in MODEL_TYPES:
        raise ValueError("model.model must be fno, sno or lsno")
    parameters = value["parameters"]
    if not isinstance(parameters, dict):
        raise TypeError("model.parameters must be an object")
    try:
        arguments = signature(MODEL_TYPES[name].__init__).bind(None, **parameters)
    except TypeError as error:
        raise TypeError(f"model.parameters: {error}") from error
    arguments.apply_defaults()
    parameters = dict(arguments.arguments)
    del parameters["self"]
    history = task.history
    if name == "fno":
        _integer(parameters["in_channels"], "model.parameters.in_channels", 1)
        _integer(parameters["out_channels"], "model.parameters.out_channels", 1)
        dynamic_inputs = history * parameters["out_channels"]
        if not task.static_fields and parameters["in_channels"] != dynamic_inputs:
            raise ValueError(
                "FNO input channels must equal history times output channels"
            )
        if task.static_fields and parameters["in_channels"] < dynamic_inputs + len(
            task.static_fields
        ):
            raise ValueError(
                "FNO input channels must include history and selected static fields"
            )
        if isinstance(parameters["n_modes"], tuple):
            parameters["n_modes"] = list(parameters["n_modes"])
    else:
        _integer(parameters["history"], "model.parameters.history", 1)
        if parameters["history"] != history:
            raise ValueError("model history must match the selected case task.history")
        _integer(
            parameters["channels_per_frame"], "model.parameters.channels_per_frame", 1
        )
        _integer(parameters["static_channels"], "model.parameters.static_channels", 0)
        if not task.static_fields and parameters["static_channels"]:
            raise ValueError("model static_channels requires selected static fields")
        if parameters["static_channels"] < len(task.static_fields):
            raise ValueError("model static_channels must include selected static fields")
        grid_shape(parameters["grid_size"], "model.parameters.grid_size")
        if parameters["train_grid_size"] is None:
            parameters["train_grid_size"] = parameters["grid_size"]
        grid_shape(parameters["train_grid_size"], "model.parameters.train_grid_size")
        if parameters["shears"] is None:
            parameters["shears"] = list(default_shears(parameters["train_grid_size"]))
    value["parameters"] = parameters
    return name


def _training(value):
    has_normalization = isinstance(value, dict) and "normalization" in value
    settings = _section(
        value,
        ("loss",),
        {
            "epochs": 500,
            "batch_size": 4,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "scheduler_step": 100,
            "scheduler_gamma": 0.5,
            "gradient_clip_val": 10.0,
            "checkpoint_steps": True,
            "normalization": "max_abs",
            "rollout_steps": None,
            "window_stride": 1,
        },
        "training",
    )
    if settings["loss"] not in ("relative_l2", "mse"):
        raise ValueError("training.loss must be relative_l2 or mse")
    if settings["normalization"] not in ("none", "max_abs"):
        raise ValueError("training.normalization must be none or max_abs")
    for name in ("epochs", "batch_size", "scheduler_step"):
        _integer(settings[name], f"training.{name}", 1)
    if settings["rollout_steps"] is not None:
        _integer(settings["rollout_steps"], "training.rollout_steps", 1)
    _integer(settings["window_stride"], "training.window_stride", 1)
    for name in ("learning_rate", "scheduler_gamma"):
        _real(settings[name], f"training.{name}")
    for name in ("weight_decay", "gradient_clip_val"):
        _real(settings[name], f"training.{name}", allow_zero=True)
    if not isinstance(settings["checkpoint_steps"], bool):
        raise TypeError("training.checkpoint_steps must be a boolean")
    if not has_normalization:
        del settings["normalization"]
    return settings


def _check_training_horizons(training, cases):
    """Ensure the shared training horizon fits every declared case prefix."""
    horizon = training["rollout_steps"]
    if horizon is None:
        return
    for case in cases:
        task = case["task"]
        available = task["frames"] - task["history"]
        if horizon > available:
            raise ValueError(
                f"training.rollout_steps {horizon} exceeds case {case['name']!r} "
                f"task.frames - task.history ({available})"
            )


def _pretraining(value, model_name, joint_epochs):
    settings = _section(
        value,
        (),
        {
            "enabled": model_name == "lsno",
            "epochs": None,
            "learning_rate": 0.001,
        },
        "pretraining",
    )
    if not isinstance(settings["enabled"], bool):
        raise TypeError("pretraining.enabled must be a boolean")
    if settings["enabled"] and model_name != "lsno":
        raise ValueError("transport pretraining requires an lsno model")
    if settings["epochs"] is None:
        settings["epochs"] = max(1, joint_epochs // 10)
    _integer(settings["epochs"], "pretraining.epochs", 1)
    _real(settings["learning_rate"], "pretraining.learning_rate")
    return settings


def _execution(value):
    settings = _section(
        value,
        (),
        {
            "accelerator": "auto",
            "devices": 1,
            "strategy": "auto",
            "workers": 0,
            "pin_memory": False,
            "persistent_workers": None,
            "prefetch_factor": 1,
            "multiprocessing_context": None,
        },
        "execution",
    )
    if settings["accelerator"] not in ("auto", "cpu", "gpu"):
        raise ValueError("execution.accelerator must be auto, cpu or gpu")
    if settings["strategy"] not in ("auto", "ddp", "ddp_fork"):
        raise ValueError("execution.strategy must be auto, ddp or ddp_fork")
    _integer(settings["devices"], "execution.devices", 1)
    _integer(settings["workers"], "execution.workers", 0)
    if not isinstance(settings["pin_memory"], bool):
        raise TypeError("execution.pin_memory must be a boolean")
    persistent = settings["persistent_workers"]
    if persistent is not None and not isinstance(persistent, bool):
        raise TypeError("execution.persistent_workers must be a boolean or None")
    if persistent and settings["workers"] == 0:
        raise ValueError(
            "execution.persistent_workers requires workers greater than zero"
        )
    _integer(settings["prefetch_factor"], "execution.prefetch_factor", 1)
    context = settings["multiprocessing_context"]
    if context is not None:
        if not isinstance(context, str):
            raise TypeError(
                "execution.multiprocessing_context must be a string or None"
            )
        if context not in multiprocessing.get_all_start_methods():
            raise ValueError("execution.multiprocessing_context is not available")
        if settings["workers"] == 0:
            raise ValueError(
                "execution.multiprocessing_context requires workers greater than zero"
            )
    return settings


def _run(value):
    settings = _section(
        value,
        ("name", "seed"),
        {
            "case": None,
            "fold": None,
            "test_checkpoint": "last",
        },
        "run",
    )
    _name(settings["name"], "run.name")
    if settings["case"] is not None:
        _name(settings["case"], "run.case")
    if settings["fold"] is not None:
        _integer(settings["fold"], "run.fold", 0)
    name = settings["name"]
    if name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError("run.name must be a single directory name")
    _integer(settings["seed"], "run.seed", 0)
    if settings["seed"] > 2**32 - 1:
        raise ValueError("run.seed must be at most 4294967295")
    if settings["test_checkpoint"] not in ("last", "best"):
        raise ValueError("run.test_checkpoint must be last or best")
    return settings


def _experiment(config, path, case_index):
    """Resolve a single-model experiment relative to its configuration file."""
    _keys(
        config,
        ("data", "model", "training", "pretraining", "execution", "run"),
        "experiment",
    )
    config = deepcopy(config)
    config["run"] = _run(config["run"])
    _data(config["data"], path.parent)
    case = _select_case(config, case_index)
    name = _model(config["model"], case.task)
    config["training"] = _training(config["training"])
    _check_training_horizons(config["training"], config["data"]["cases"])
    config["pretraining"] = _pretraining(
        config["pretraining"], name, config["training"]["epochs"]
    )
    config["execution"] = _execution(config["execution"])
    _check_pretraining_sources(config)
    return config


def load_experiment(path, *, case_index=None):
    """Return resolved settings without generating data or constructing models.

    Each case declares its artifact path, source, split, task and selected folds.
    Paths are resolved relative to this JSON file. The run selects a case and
    one of its folds, defaulting to the first declared case and its first fold.
    An explicit case_index overrides run.case before model history validation;
    an explicit incompatible run.fold is rejected. Saved resolved files contain
    all selection and path information needed by workers. This function does
    not generate data, inspect HDF5 fields or construct a model.
    """
    path = Path(path).resolve()
    return _experiment(read_json(path), path, case_index)


def _comparison(value):
    """Validate the requested models and image count."""
    settings = _section(
        value,
        (),
        {
            "models": ["lsno", "sno", "fno"],
            "model_parameters": {},
            "trajectories_per_role": 5,
        },
        "comparison",
    )
    models = settings["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a nonempty object")
    if any(not isinstance(name, str) or name not in MODEL_TYPES for name in models):
        raise ValueError("models must contain lsno, sno or fno")
    if len(set(models)) != len(models):
        raise ValueError("models must not contain duplicates")

    parameters = deepcopy(settings["model_parameters"])
    settings["model_parameters"] = parameters
    if not isinstance(parameters, dict):
        raise TypeError("models must be an object")
    if parameters.keys() - set(models):
        raise ValueError("model settings must name selected models")
    for name in models:
        values = parameters.get(name, {})
        if not isinstance(values, dict):
            raise TypeError(f"models.{name} must be an object")
        if name in ("lsno", "sno") and values.get("shears") == "auto":
            values["shears"] = None
        if name == "lsno" and values.get("warp_sigma") == "auto":
            values["warp_sigma"] = None
        parameters[name] = values
        try:
            signature(MODEL_TYPES[name].__init__).bind_partial(None, **values)
        except TypeError as error:
            raise TypeError(f"models.{name}: {error}") from error

    _integer(
        settings["trajectories_per_role"], "visualization.trajectories_per_role", 1
    )
    return settings


def _comparison_experiment(config, path, case_index):
    """Resolve an in-memory campaign without creating files or loading records."""
    _keys(
        config,
        (
            "data",
            "models",
            "training",
            "pretraining",
            "execution",
            "run",
            "visualization",
        ),
        "experiment",
    )
    config = deepcopy(config)
    models = config.pop("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("models must be a nonempty object")
    visualization = config.pop("visualization")
    _keys(visualization, ("trajectories_per_role",), "visualization")
    config["run"] = _run(config["run"])
    _data(config["data"], path.parent)
    _select_case(config, case_index)
    config["training"] = _training(config["training"])
    _check_training_horizons(config["training"], config["data"]["cases"])
    config["pretraining"] = _pretraining(
        config["pretraining"], "lsno", config["training"]["epochs"]
    )
    config["execution"] = _execution(config["execution"])
    _check_pretraining_sources(config)
    comparison = {
        "models": list(models),
        "model_parameters": models,
        "trajectories_per_role": visualization["trajectories_per_role"],
    }
    return {
        "experiment": config,
        "comparison": _comparison(comparison),
    }


def load_comparison(path, *, case_index=None):
    """Resolve an ordered model campaign and its selected data folds.

    Each key in models selects a model, in order; its value supplies constructor
    settings. Each case declares its own folds and forecast task. The runner
    derives channel counts and grids per case and saves resolved model settings.
    visualization.trajectories_per_role controls the train and validation plots.
    """
    path = Path(path).resolve()
    return _comparison_experiment(read_json(path), path, case_index)
