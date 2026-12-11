"""Read the release and the commit of a solver binary from its bytes, and refuse old releases."""

import logging
import mmap
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from .binary_manager import MINIMUM_BINARY_RELEASE

logger = logging.getLogger("__main__." + __name__)

VERSION_TEXT_PATTERN = re.compile(rb"version ([\w.\-]+) commit ([\w.\-]+)\x00")
RELEASE_TAG_PATTERN = re.compile(r"fullwave_bin_v(\d+(?:\.\d+)+)")
UPGRADE_STEPS = (
    "download the current release (remove FULLWAVE25_BINARY_TAG if it names an older one), "
    "rebuild the binary from the current solver source, or replace the file at this path"
)


class BinaryVersion(NamedTuple):
    """The version text built into a solver binary."""

    version: str
    commit: str


class BinaryTooOldError(RuntimeError):
    """Raised when the solver binary is older than the minimum release."""


@lru_cache(maxsize=64)
def _read_version(path: Path, size: int, mtime_ns: int) -> BinaryVersion | None:  # noqa: ARG001
    if size == 0:
        return None
    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mm,
        memoryview(mm) as view,
    ):
        match = VERSION_TEXT_PATTERN.search(view)
        if match is None:
            return None
        return BinaryVersion(version=bytes(match[1]).decode(), commit=bytes(match[2]).decode())


def read_binary_version(binary: str | Path) -> BinaryVersion | None:
    """Return the version and the commit built into ``binary``, without running it.

    Parameters
    ----------
    binary : str | Path
        The solver binary.

    Returns
    -------
    BinaryVersion | None
        The version and the commit, or None when the binary has no version text.
        The answer is cached until the file changes.

    """
    path = Path(binary).resolve()
    stat = path.stat()
    return _read_version(path, stat.st_size, stat.st_mtime_ns)


def release_number(version: str) -> tuple[int, ...] | None:
    """Return the number parts of a release tag such as ``fullwave_bin_v1.10.1``.

    Parameters
    ----------
    version : str
        The version text of a binary.

    Returns
    -------
    tuple[int, ...] | None
        The release number, for example (1, 10, 1), or None when ``version`` is not a
        release tag.

    """
    match = RELEASE_TAG_PATTERN.fullmatch(version)
    if match is None:
        return None
    return tuple(int(part) for part in match[1].split("."))


@lru_cache(maxsize=64)
def _warn_unchecked_release(binary_name: str, version: BinaryVersion) -> None:
    logger.warning(
        "Solver binary %s has version %s, not a release tag, so its release cannot be "
        "checked against %s.",
        binary_name,
        version.version,
        MINIMUM_BINARY_RELEASE,
    )


def check_binary_version(
    binary: str | Path, *, minimum_release: str = MINIMUM_BINARY_RELEASE
) -> BinaryVersion:
    """Refuse a binary older than ``minimum_release`` and return its version.

    A binary built without a release tag (a local build) is accepted with a warning.

    Parameters
    ----------
    binary : str | Path
        The solver binary.
    minimum_release : str, optional
        The oldest release tag accepted.

    Returns
    -------
    BinaryVersion
        The version and the commit built into the binary.

    Raises
    ------
    BinaryTooOldError
        When the binary has no version text or its release is older than ``minimum_release``.
    ValueError
        When ``minimum_release`` is not a release tag.

    """
    minimum_number = release_number(minimum_release)
    if minimum_number is None:
        message = (
            f"minimum_release must be a release tag such as {MINIMUM_BINARY_RELEASE}, "
            f"not {minimum_release!r}."
        )
        raise ValueError(message)
    path = Path(binary)
    version = read_binary_version(path)
    if version is None:
        message = (
            f"Solver binary {path} has no version text, so it is older than "
            f"{minimum_release}. To fix it, {UPGRADE_STEPS}."
        )
        raise BinaryTooOldError(message)
    found_number = release_number(version.version)
    if found_number is None:
        _warn_unchecked_release(path.name, version)
        return version
    if found_number < minimum_number:
        message = (
            f"Solver binary {path} is release {version.version}, older than the required "
            f"{minimum_release}. To fix it, {UPGRADE_STEPS}."
        )
        raise BinaryTooOldError(message)
    return version
