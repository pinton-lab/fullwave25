"""Bytes for stand-in solver binaries in the tests."""

from fullwave.solver.binary_manager import MINIMUM_BINARY_RELEASE

RELEASE_VERSION_TEXT = f"version {MINIMUM_BINARY_RELEASE} commit 0000000\x00".encode()
