"""Small shared helpers for file I/O and tensor contracts."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


def checked_output_path(path, *, root, forbidden=()):
    """Validate one artifact destination without creating or changing anything.

    Destinations must stay below the declared output root and outside every
    forbidden input tree. Existing symbolic links, including dangling links,
    and multiply linked regular files are rejected: writing through either
    could alter bytes outside the output folder. Existing parents must be
    directories and destinations must be ordinary files or directories.
    Callers must coordinate writers; this check does not lock the filesystem.
    """
    declared_path = Path(path)
    declared_root = Path(root)
    if not declared_path.is_absolute():
        declared_path = Path.cwd() / declared_path
    if not declared_root.is_absolute():
        declared_root = Path.cwd() / declared_root
    path = Path(os.path.abspath(declared_path))
    root = Path(os.path.abspath(declared_root))
    if not path.is_relative_to(root):
        raise ValueError(
            f"artifact destination must stay inside output root {root}: {path}"
        )
    for source in forbidden:
        source = Path(source).resolve()
        for destination in (declared_root.resolve(), declared_path.resolve()):
            if destination.is_relative_to(source) or source.is_relative_to(destination):
                raise ValueError(
                    f"output path must not overlap raw data_path {source}: {path}"
                )
    for declared in (declared_root, declared_path):
        for component in (*reversed(declared.parents), declared):
            try:
                status = component.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(status.st_mode):
                raise ValueError(
                    f"output path must not contain a symbolic link: {component}"
                )
            if stat.S_ISREG(status.st_mode):
                if component != declared:
                    raise ValueError(f"output parent must be a directory: {component}")
                if status.st_nlink != 1:
                    raise ValueError(
                        f"output file must not have hard links: {component}"
                    )
            elif not stat.S_ISDIR(status.st_mode):
                raise ValueError(
                    f"output path must be an ordinary file or directory: {component}"
                )
    return path


def check_output_tree(path, *, root=None, forbidden=()):
    """Validate an existing artifact tree before a stage can mutate any of it.

    Traversal never follows links. This catches aliases in destinations whose
    filenames are chosen by a logger, checkpoint callback or plot renderer.
    Missing directories are validated without being created.
    """
    if root is None:
        root = path
    path = checked_output_path(path, root=root, forbidden=forbidden)
    if path.exists() and not path.is_dir():
        raise ValueError(f"output tree must be a directory: {path}")
    pending = [path] if path.exists() else []
    while pending:
        directory = pending.pop()
        for child in directory.iterdir():
            checked_output_path(child, root=root, forbidden=forbidden)
            if child.is_dir():
                pending.append(child)
    return path


@contextmanager
def atomic_output(path, *, root=None):
    """Publish an artifact by replacement instead of truncating an existing inode.

    The temporary file stays beside its destination, inside the output tree.
    Writers receive its path and must finish before this context exits.
    """
    if root is None:
        root = Path(path).parent
    path = checked_output_path(path, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".tmp-", suffix=path.suffix, delete=False
        ) as file:
            temporary = Path(file.name)
        yield temporary
        checked_output_path(path, root=root)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _unique_keys(pairs):
    """Reject repeated JSON keys rather than silently selecting one value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def read_json(path):
    """Read finite JSON while rejecting duplicate keys and overflowed numbers."""
    with Path(path).open(encoding="utf-8") as file:
        value = json.load(
            file, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant
        )
    try:
        json.dumps(value, allow_nan=False)
    except ValueError as error:
        raise ValueError("configuration contains a nonfinite JSON number") from error
    return value


def file_sha256(path):
    """Hash a file in bounded blocks without loading its contents into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grid_shape(size, name):
    """Return an explicit two-axis grid from an integer or height/width pair.

    Every axis must be a Python integer of at least two. A returned tuple never
    aliases a caller-owned list, so later configuration edits cannot change it.
    """
    if isinstance(size, int) and not isinstance(size, bool):
        shape = (size, size)
    elif isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"{name} must contain exactly two dimensions")
        shape = tuple(size)
    else:
        raise TypeError(f"{name} must be an integer or a height/width pair")
    for axis in shape:
        if not isinstance(axis, int) or isinstance(axis, bool):
            raise TypeError(f"{name} dimensions must be integers")
        if axis < 2:
            raise ValueError(f"{name} dimensions must be at least 2")
    return shape


def validate_float_tensor(value, name, dimensions, *, finite=True):
    """Require a nonempty float32/float64 tensor with the declared axis count.

    Model execution can postpone the finite check to report forecast positions.
    The local import keeps configuration-only imports independent of PyTorch.
    """
    import torch

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have float32 or float64 dtype")
    if value.ndim != dimensions or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have {dimensions} nonempty axes")
    if finite and not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")
