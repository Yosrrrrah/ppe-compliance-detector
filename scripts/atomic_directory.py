"""Helpers for promoting a complete staged directory without exposing partial files."""

import ctypes
import errno
import os
import shutil
from pathlib import Path


def _rename_exchange(first: Path, second: Path) -> bool:
    """Use the operating system's atomic directory exchange when it is available."""
    if os.name == "nt":
        return False
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except (AttributeError, OSError):
        return False
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(first),
        -100,
        os.fsencode(second),
        2,
    )
    if result == 0:
        return True
    error_number = ctypes.get_errno()
    if error_number in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
        return False
    raise OSError(error_number, os.strerror(error_number), f"{first} <-> {second}")


def exchange_directories(staging: Path, production: Path) -> None:
    """Promote a complete sibling staging directory and restore the old one on failure."""
    staging = Path(staging)
    production = Path(production)
    if staging.parent != production.parent:
        raise ValueError("Staging and production directories must have the same parent")
    if not staging.is_dir() or staging.is_symlink():
        raise ValueError(f"Staging directory is missing or unsafe: {staging}")
    if production.exists() and (not production.is_dir() or production.is_symlink()):
        raise ValueError(f"Production path is not a regular directory: {production}")

    if not production.exists():
        os.replace(staging, production)
        return
    if _rename_exchange(staging, production):
        shutil.rmtree(staging)
        return
    raise OSError(
        "This platform does not support atomic exchange of two existing directories; "
        "production was left unchanged."
    )
