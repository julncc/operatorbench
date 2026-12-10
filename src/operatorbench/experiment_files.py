"""Create and inspect the files that describe an experiment run."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import tempfile

from .data import _case
from .experiment_config import _run

_PREPARATION_FILES = (
    "preparation.json",
    "split.csv",
    "folds.csv",
    "data/manifest.json",
)
_PACKAGES = ("datum", "operatorbench", "numpy", "torch", "neuraloperator", "lightning")
_TRANSITIONS = {
    "created": {"running"},
    "running": {"running", "failed", "completed"},
    "failed": {"running"},
    "completed": set(),
}


def _json_bytes(value):
    """Serialize before writing so invalid values cannot leave a partial file."""
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _write_json(path, value, *, replace=False):
    """Publish a complete JSON file, optionally replacing an existing file."""
    content = _json_bytes(value)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".tmp-", delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(content)
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _preparation_hashes(preparation):
    """Record the exact manifest and split files without loading the arrays."""
    return {name: _hash(preparation / name) for name in _PREPARATION_FILES}


def _versions():
    versions = {"python": platform.python_version()}
    for package in _PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _revisions(value):
    if value is None:
        return {"datum": None, "operatorbench": None}
    if not isinstance(value, dict):
        raise TypeError("source_revisions must be an object or None")
    result = {"datum": None, "operatorbench": None}
    for name, revision in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("source revision names must be nonblank strings")
        if revision is not None and (
            not isinstance(revision, str) or not revision.strip()
        ):
            raise ValueError(
                f"source revision {name!r} must be a nonblank string or None"
            )
        result[name] = revision
    return result


def _now():
    return datetime.now(timezone.utc).isoformat()


def _selected_preparation(settings):
    """Resolve the already-selected case without generating or reading arrays."""
    if not isinstance(settings, dict):
        raise TypeError("settings must be a resolved experiment configuration")
    run = _run(settings["run"])
    case = _case(settings["data"], run["case"])
    preparation = Path(case["path"])
    if not preparation.is_absolute():
        raise ValueError("case preparation path must be absolute")
    return preparation.resolve(), run


def create_run(settings, *, architecture, normalization=None, source_revisions=None):
    """Create one new run inside an existing Datum preparation.

    settings must be the resolved configuration returned by load_experiment;
    the caller must load and validate the Datum preparation before this call.
    architecture is a nonempty JSON object supplied by the caller. No model is
    inspected. For max-absolute normalization, normalization contains the
    training-fitted scales and their fold provenance. Source revisions are
    explicit; unavailable revisions are null.
    The four preparation file hashes identify the saved manifests and split,
    but do not independently verify the numerical arrays.

    An existing run is never overwritten. If a write fails after directory
    creation, an incomplete directory can remain and must be inspected manually.
    Only one process should create or update a particular run.
    """
    preparation, run = _selected_preparation(settings)
    if not isinstance(architecture, dict) or not architecture:
        raise ValueError("architecture must be a nonempty object")
    method = settings["training"].get("normalization", "none")
    if method == "max_abs" and not isinstance(normalization, dict):
        raise ValueError("max_abs normalization requires fitted statistics")
    if method == "none" and normalization is not None:
        raise ValueError("normalization statistics require max_abs normalization")
    revisions = _revisions(source_revisions)
    config_bytes = _json_bytes(settings)
    architecture_bytes = _json_bytes(architecture)
    hashes = _preparation_hashes(preparation)
    now = _now()
    metadata = {
        "status": "created",
        "created_at": now,
        "updated_at": now,
        "case": run["case"],
        "fold": settings["data"]["fold"],
        "seed": run["seed"],
        "preparation": str(preparation),
        "preparation_sha256": hashes,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "architecture_sha256": hashlib.sha256(architecture_bytes).hexdigest(),
        "source_revisions": revisions,
        "versions": _versions(),
    }
    if normalization is not None:
        metadata["normalization_sha256"] = hashlib.sha256(
            _json_bytes(normalization)
        ).hexdigest()
    _json_bytes(metadata)
    runs = preparation / "runs"
    runs.mkdir(exist_ok=True)
    if runs.is_symlink():
        raise ValueError("runs directory must not be a symbolic link")
    directory = runs / run["name"]
    directory.mkdir()
    _write_json(directory / "config.json", settings)
    _write_json(directory / "architecture.json", architecture)
    if normalization is not None:
        _write_json(directory / "normalization.json", normalization)
    _write_json(directory / "run.json", metadata)
    return directory


def create_pretraining(run_dir):
    """Create a separate pretraining stage below an existing run."""
    run_dir = Path(run_dir)
    parent = _read_json(run_dir / "run.json")
    if "preparation_sha256" not in parent:
        raise ValueError("run_dir must be an experiment run")
    if parent.get("status") != "running":
        raise ValueError("experiment run must be running to create pretraining")
    directory = run_dir / "pretraining"
    directory.mkdir()
    now = _now()
    _write_json(
        directory / "run.json",
        {
            "status": "created",
            "created_at": now,
            "updated_at": now,
            "stage": "pretraining",
            "parent": "..",
        },
    )
    return directory


def set_status(run_dir, status):
    """Set a valid run or pretraining status without discarding its provenance.

    A created stage can start running. A running stage can be marked failed or
    completed; a failed or interrupted running stage can be started again.
    Completed stages cannot be reopened. The caller coordinates all writers.
    """
    path = Path(run_dir) / "run.json"
    metadata = _read_json(path)
    current = metadata.get("status")
    if current not in _TRANSITIONS:
        raise ValueError(f"invalid saved status: {current!r}")
    if status not in _TRANSITIONS[current]:
        raise ValueError(f"invalid status transition: {current!r} to {status!r}")
    if status == "completed":
        result = _read_json(path.parent / "result.json")
        if not isinstance(result, dict) or not result:
            raise ValueError("a nonempty result is required to complete a run")
    metadata["status"] = status
    metadata["updated_at"] = _now()
    _write_json(path, metadata, replace=True)


def save_result(run_dir, result):
    """Save one JSON result for a run or pretraining stage without overwriting."""
    run_dir = Path(run_dir)
    metadata = _read_json(run_dir / "run.json")
    if metadata.get("status") != "running":
        raise ValueError("run must be running to save a result")
    if not isinstance(result, dict) or not result:
        raise ValueError("result must be a nonempty object")
    _write_json(run_dir / "result.json", result)


def verify_run(run_dir, settings):
    """Check saved settings and preparation files before an explicit resume.

    This detects changed metadata files and configuration, not changes to the
    arrays. The caller must also use Datum's loader to validate those arrays.
    It does not inspect checkpoints, code changes or environment compatibility.
    """
    run_dir = Path(run_dir)
    metadata = _read_json(run_dir / "run.json")
    if _hash(run_dir / "config.json") != metadata["config_sha256"]:
        raise ValueError("saved config.json has changed")
    if _hash(run_dir / "architecture.json") != metadata["architecture_sha256"]:
        raise ValueError("saved architecture.json has changed")
    if settings["training"].get("normalization", "none") == "max_abs":
        path = run_dir / "normalization.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("saved normalization.json must be a local file")
        if _hash(path) != metadata.get("normalization_sha256"):
            raise ValueError("saved normalization.json has changed")
    if _json_bytes(settings) != (run_dir / "config.json").read_bytes():
        raise ValueError("resolved settings do not match the saved run")
    preparation = Path(metadata["preparation"])
    if set(metadata["preparation_sha256"]) != set(_PREPARATION_FILES):
        raise ValueError("saved preparation hashes are incomplete")
    actual = _preparation_hashes(preparation)
    for name, expected in metadata["preparation_sha256"].items():
        if actual.get(name) != expected:
            raise ValueError(f"preparation file has changed: {name}")
