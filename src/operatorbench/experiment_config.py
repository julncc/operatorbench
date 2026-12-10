"""Read and validate the settings for one operator experiment."""

from copy import deepcopy
from inspect import signature
import json
import math
from pathlib import Path

from datum.config import GeneratedSourceConfig
from datum.preparation import GroupKFoldConfig

from .data import _case, _keys, _split_config
from .layers.shearlets import default_shears
from .models import FNO2d, LSNO, SNO

_MODELS = {"fno": FNO2d, "sno": SNO, "lsno": LSNO}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON number: {value}")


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


def _paths_from_root(data, base_dir):
    """Derive each preparation directory from a shared root and case name."""
    if "root" not in data:
        return
    root = data.pop("root")
    _name(root, "data.root")
    root = (base_dir / root).resolve()
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise TypeError("data.cases must be a list")
    for case in cases:
        if not isinstance(case, dict):
            raise TypeError("each data case must be an object")
        if "path" in case:
            raise ValueError("case.path cannot be combined with data.root")
        name = case.get("name")
        _name(name, "case.name")
        if name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
            raise ValueError("case.name must be a single directory name with data.root")
        path = (root / name).resolve()
        if path.parent != root:
            raise ValueError(f"case {name!r} must remain inside data.root")
        case["path"] = str(path)


def _data(value, base_dir, case_name):
    """Check every case declaration and resolve its preparation path."""
    if not isinstance(value, dict):
        raise TypeError("data must be an object")
    _paths_from_root(value, base_dir)
    if case_name is None:
        cases = value.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("cases must be a nonempty list")
        if not isinstance(cases[0], dict):
            raise TypeError("each data case must be an object")
        case_name = cases[0].get("name")
    _case(value, case_name)
    split = _split_config(value["split"])
    fold_count = (
        split.n_splits if isinstance(split, GroupKFoldConfig) else split.n_repeats
    )
    if value["fold"] >= fold_count:
        raise ValueError("data.fold exceeds configured fold count")
    paths = set()
    for case in value["cases"]:
        _keys(
            case["source"],
            (
                "source_id",
                "provider",
                "problem",
                "n_records",
                "generation_seed",
                "parameters",
            ),
            "case.source",
        )
        source = GeneratedSourceConfig(**case["source"])
        if source.provider != "datum":
            raise ValueError("case.source.provider must be datum")
        path = str((base_dir / case["path"]).resolve())
        if path in paths:
            raise ValueError("case paths must be distinct")
        paths.add(path)
        case["path"] = path


def _rollout(value):
    _keys(value, ("history", "frames"), "rollout")
    _integer(value["history"], "rollout.history", 1)
    _integer(value["frames"], "rollout.frames", 2)
    if value["history"] >= value["frames"]:
        raise ValueError("rollout.history must be less than rollout.frames")


def _model(value, history):
    _keys(value, ("model", "parameters"), "model")
    name = value["model"]
    if not isinstance(name, str) or name not in _MODELS:
        raise ValueError("model.model must be fno, sno or lsno")
    parameters = value["parameters"]
    if not isinstance(parameters, dict):
        raise TypeError("model.parameters must be an object")
    try:
        arguments = signature(_MODELS[name].__init__).bind(None, **parameters)
    except TypeError as error:
        raise TypeError(f"model.parameters: {error}") from error
    arguments.apply_defaults()
    parameters = dict(arguments.arguments)
    del parameters["self"]
    if name == "fno":
        _integer(parameters["in_channels"], "model.parameters.in_channels", 1)
        _integer(parameters["out_channels"], "model.parameters.out_channels", 1)
        if parameters["in_channels"] != history * parameters["out_channels"]:
            raise ValueError(
                "FNO input channels must equal history times output channels"
            )
        if isinstance(parameters["n_modes"], tuple):
            parameters["n_modes"] = list(parameters["n_modes"])
    else:
        _integer(parameters["history"], "model.parameters.history", 1)
        if parameters["history"] != history:
            raise ValueError("model history must match rollout.history")
        _integer(
            parameters["channels_per_frame"], "model.parameters.channels_per_frame", 1
        )
        _integer(parameters["grid_size"], "model.parameters.grid_size", 2)
        if parameters["train_grid_size"] is None:
            parameters["train_grid_size"] = parameters["grid_size"]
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
        },
        "training",
    )
    if settings["loss"] not in ("relative_l2", "mse"):
        raise ValueError("training.loss must be relative_l2 or mse")
    if settings["normalization"] not in ("none", "max_abs"):
        raise ValueError("training.normalization must be none or max_abs")
    for name in ("epochs", "batch_size", "scheduler_step"):
        _integer(settings[name], f"training.{name}", 1)
    for name in ("learning_rate", "scheduler_gamma"):
        _real(settings[name], f"training.{name}")
    for name in ("weight_decay", "gradient_clip_val"):
        _real(settings[name], f"training.{name}", allow_zero=True)
    if not isinstance(settings["checkpoint_steps"], bool):
        raise TypeError("training.checkpoint_steps must be a boolean")
    if not has_normalization:
        del settings["normalization"]
    return settings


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
        },
        "execution",
    )
    if settings["accelerator"] not in ("auto", "cpu", "gpu"):
        raise ValueError("execution.accelerator must be auto, cpu or gpu")
    if settings["strategy"] not in ("auto", "ddp", "ddp_fork"):
        raise ValueError("execution.strategy must be auto, ddp or ddp_fork")
    _integer(settings["devices"], "execution.devices", 1)
    _integer(settings["workers"], "execution.workers", 0)
    return settings


def _run(value):
    settings = _section(
        value,
        ("name", "seed"),
        {
            "case": None,
            "test_checkpoint": "last",
        },
        "run",
    )
    _name(settings["name"], "run.name")
    if settings["case"] is not None:
        _name(settings["case"], "run.case")
    name = settings["name"]
    if name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError("run.name must be a single directory name")
    _integer(settings["seed"], "run.seed", 0)
    if settings["seed"] > 2**32 - 1:
        raise ValueError("run.seed must be at most 4294967295")
    if settings["test_checkpoint"] not in ("last", "best"):
        raise ValueError("run.test_checkpoint must be last or best")
    return settings


def _read_config(path):
    """Read finite JSON without allowing repeated keys."""
    with path.open(encoding="utf-8") as file:
        config = json.load(
            file, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant
        )
    try:
        json.dumps(config, allow_nan=False)
    except ValueError as error:
        raise ValueError("configuration contains a nonfinite JSON number") from error
    return config


def _experiment(config, path):
    """Resolve a single-model experiment relative to its configuration file."""
    _keys(
        config,
        ("data", "rollout", "model", "training", "pretraining", "execution", "run"),
        "experiment",
    )
    config = deepcopy(config)
    config["run"] = _run(config["run"])
    _data(config["data"], path.parent, config["run"]["case"])
    _rollout(config["rollout"])
    name = _model(config["model"], config["rollout"]["history"])
    config["training"] = _training(config["training"])
    config["pretraining"] = _pretraining(
        config["pretraining"], name, config["training"]["epochs"]
    )
    config["execution"] = _execution(config["execution"])
    return config


def load_experiment(path):
    """Return resolved settings without generating data or constructing models.

    Preparation paths are resolved relative to the configuration file. With
    data.root, each case directory is named after the case beneath that root;
    case.path and data.root cannot be used together. Resolved settings contain
    explicit case paths for the data loader. Model constructor values and
    numerical recipes are validated when those components are constructed.
    """
    path = Path(path).resolve()
    return _experiment(_read_config(path), path)


def _comparison(value, experiment):
    """Validate the requested models, folds and image count."""
    data = experiment["data"]
    settings = _section(
        value,
        (),
        {
            "models": ["lsno", "sno", "fno"],
            "model_parameters": {},
            "folds": [data["fold"]],
            "trajectories_per_role": 5,
        },
        "comparison",
    )
    models = settings["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a nonempty object")
    if any(not isinstance(name, str) or name not in _MODELS for name in models):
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
            signature(_MODELS[name].__init__).bind_partial(None, **values)
        except TypeError as error:
            raise TypeError(f"models.{name}: {error}") from error

    folds = settings["folds"]
    if not isinstance(folds, list) or not folds:
        raise ValueError("data.folds must be a nonempty list")
    split = _split_config(data["split"])
    count = split.n_splits if isinstance(split, GroupKFoldConfig) else split.n_repeats
    for fold in folds:
        _integer(fold, "data.folds entry", 0)
        if fold >= count:
            raise ValueError("data.folds entry exceeds configured fold count")
    if len(set(folds)) != len(folds):
        raise ValueError("data.folds must not contain duplicates")
    _integer(settings["trajectories_per_role"], "visualization.trajectories_per_role", 1)
    return settings


def load_comparison(path):
    """Resolve an ordered model campaign and its selected data folds.

    Each key in models selects a model, in order; its value supplies constructor
    settings. data.folds selects the folds. The runner derives channel counts and
    grids from each case and saves resolved model settings with each run.
    visualization.trajectories_per_role controls the train and validation plots.
    """
    path = Path(path).resolve()
    config = _read_config(path)
    _keys(
        config,
        ("data", "rollout", "models", "training", "pretraining", "execution", "run", "visualization"),
        "experiment",
    )
    config = deepcopy(config)
    models = config.pop("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("models must be a nonempty object")
    visualization = config.pop("visualization")
    _keys(visualization, ("trajectories_per_role",), "visualization")
    data = config["data"]
    if not isinstance(data, dict):
        raise TypeError("data must be an object")
    folds = data.pop("folds", None)
    if not isinstance(folds, list) or not folds:
        raise ValueError("data.folds must be a nonempty list")
    for fold in folds:
        _integer(fold, "data.folds entry", 0)
    if len(set(folds)) != len(folds):
        raise ValueError("data.folds must not contain duplicates")
    if "fold" in data:
        raise ValueError("data.fold cannot be combined with data.folds")
    data["fold"] = folds[0]
    config["run"] = _run(config["run"])
    _data(data, path.parent, config["run"]["case"])
    _rollout(config["rollout"])
    config["training"] = _training(config["training"])
    config["pretraining"] = _pretraining(
        config["pretraining"], "lsno", config["training"]["epochs"]
    )
    config["execution"] = _execution(config["execution"])
    comparison = {
        "models": list(models),
        "model_parameters": models,
        "folds": folds,
        "trajectories_per_role": visualization["trajectories_per_role"],
    }
    return {
        "experiment": config,
        "comparison": _comparison(comparison, config),
    }
