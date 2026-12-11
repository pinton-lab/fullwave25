"""Binary manager for fullwave solver executables.

Handles locating, caching, and downloading solver binaries from GitHub releases.

Priority order when resolving a binary:
1. Bundled binary (shipped with the package or dev install).
2. Local cache at ``~/.cache/fullwave25/bins/``.
3. Download from the GitHub release pinned by ``BINARY_RELEASE_TAG``.

Binaries are versioned independently from the Python package — update
``BINARY_RELEASE_TAG`` only when new binaries are published.

The release tag can be overridden at runtime with the environment variable
``FULLWAVE25_BINARY_TAG`` (e.g. ``export FULLWAVE25_BINARY_TAG=fullwave_bin_v1.10``).
Tags older than ``MINIMUM_BINARY_RELEASE`` are refused when the Solver starts.
"""

import logging
import os
import ssl
import stat
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger("__main__." + __name__)

GITHUB_REPO = "pinton-lab/fullwave25"
CACHE_DIR = Path.home() / ".cache" / "fullwave25" / "bins"

# Pinned release tag for the solver binaries.
# Update this only when new binaries are uploaded to a GitHub release.
BINARY_RELEASE_TAG = "fullwave_bin_v1.10"
MINIMUM_BINARY_RELEASE = "fullwave_bin_v1.10"

_CERTIFICATE_HELP = (
    "Python does not trust the certificate it received for github.com. "
    "Networks that inspect HTTPS present their own certificate: ask IT for the "
    "network's root certificate and point Python to a bundle that contains it with "
    "SSL_CERT_FILE."
)


def _download_url(filename: str, tag: str) -> str:
    return f"https://github.com/{GITHUB_REPO}/releases/download/{tag}/{filename}"


def _download_binary(url: str, dest: Path) -> None:
    """Download *url* to *dest*, showing a tqdm progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download_tmp")
    try:

        class _Hook:
            def __init__(self) -> None:
                self._bar: tqdm | None = None

            def __call__(self, block: int, block_size: int, total: int) -> None:  # noqa: ARG002
                if self._bar is None:
                    self._bar = tqdm(
                        total=total if total > 0 else None,
                        unit="B",
                        unit_scale=True,
                        desc=dest.name,
                    )
                self._bar.update(block_size)

            def close(self) -> None:
                if self._bar is not None:
                    self._bar.close()

        hook = _Hook()
        try:
            urllib.request.urlretrieve(url, tmp, reporthook=hook)  # noqa: S310
        finally:
            hook.close()

        tmp.rename(dest)
        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        logger.info("Binary saved to %s", dest)

    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _make_executable_for_owner(*, path: Path) -> None:
    """Add the owner execute bit to *path* if it is missing, keeping other bits."""
    if os.access(path, os.X_OK):
        return
    try:
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    except OSError as e:
        msg = (
            f"The solver binary at {path} is not executable and cannot be changed.\n"
            f"Run:  chmod +x {path}"
        )
        raise RuntimeError(msg) from e
    logger.info("Cached binary %s was not executable; added the owner execute bit.", path)


def _is_certificate_failure(*, error: BaseException) -> bool:
    """Return True if *error* is an SSL certificate failure, possibly wrapped in URLError."""
    if isinstance(error, ssl.SSLCertVerificationError):
        return True
    reason = getattr(error, "reason", None)
    return isinstance(reason, ssl.SSLCertVerificationError)


def _manual_placement_steps(*, url: str, cached: Path) -> str:
    """Return the error-message bullet for downloading and placing the binary by hand."""
    return (
        f"  • Or download it yourself from:  {url}\n"
        f"    and place it in the folder (create it if needed):  {cached.parent}\n"
        f"    then run:  chmod +x {cached}\n"
    )


def ensure_binary(local_path: Path) -> Path:
    """Return an executable path for the solver binary.

    Parameters
    ----------
    local_path:
        The expected bundled path (as computed by ``_retrieve_fullwave_simulation_path``).

    Returns
    -------
    Path
        Resolved path to an executable binary.

    Raises
    ------
    RuntimeError
        If the binary cannot be found locally and the download fails.

    """
    # 1. Bundled binary present (dev install or package that still ships binaries).
    if local_path.exists():
        logger.debug("Using bundled binary: %s", local_path)
        return local_path

    filename = local_path.name

    # Resolve the required tag first so cache lookup is always tag-specific.
    # This ensures that when BINARY_RELEASE_TAG is bumped (e.g. after a package
    # update) the old cached binary is not silently reused — each tag gets its
    # own subdirectory under CACHE_DIR.
    tag = os.environ.get("FULLWAVE25_BINARY_TAG", BINARY_RELEASE_TAG)
    cached = CACHE_DIR / tag / filename

    # 2. Previously downloaded and cached for this exact tag.
    if cached.exists():
        _make_executable_for_owner(path=cached)
        logger.debug("Using cached binary: %s", cached)
        return cached

    # 3. Download from GitHub releases.
    url = _download_url(filename, tag)

    logger.info(
        "Binary '%s' not found locally. Downloading from GitHub release '%s' …",
        filename,
        tag,
    )

    try:
        _download_binary(url, cached)
    except urllib.error.HTTPError as e:
        msg = (
            f"Could not download binary '{filename}' from:\n  {url}\n"
            f"HTTP error: {e.code} {e.reason}\n\n"
            "Possible fixes:\n"
            f"  • Check that release '{tag}' exists and contains '{filename}'.\n"
            f"  • Override the tag:  export FULLWAVE25_BINARY_TAG=<tag>\n"
            f"{_manual_placement_steps(url=url, cached=cached)}"
        )
        raise RuntimeError(msg) from e
    except Exception as e:
        msg = (
            f"Failed to download binary '{filename}' from:\n  {url}\n"
            f"Error: {e}\n\n"
            f"  • Override the tag:  export FULLWAVE25_BINARY_TAG=<tag>\n"
            f"{_manual_placement_steps(url=url, cached=cached)}"
        )
        if _is_certificate_failure(error=e):
            msg += f"  • {_CERTIFICATE_HELP}\n"
        raise RuntimeError(msg) from e

    return cached
