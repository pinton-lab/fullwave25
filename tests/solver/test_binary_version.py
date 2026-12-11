"""Tests of reading the version text of a solver binary and of the minimum release check."""

import logging

import pytest

from fullwave.solver.binary_manager import MINIMUM_BINARY_RELEASE
from fullwave.solver.binary_version import (
    BinaryTooOldError,
    BinaryVersion,
    check_binary_version,
    read_binary_version,
    release_number,
)


def write_binary(tmp_path, *, version_text, name="fullwave2_2d_n_relax_multi_gpu"):
    path = tmp_path / name
    padding = b"\x7fELF\x00other text\x00"
    body = b"" if version_text is None else version_text.encode() + b"\x00"
    path.write_bytes(padding + body + b"more\x00")
    return path


def test_read_returns_version_and_commit(tmp_path):
    binary = write_binary(tmp_path, version_text="version fullwave_bin_v1.10 commit 2cc09a0")
    assert read_binary_version(binary) == BinaryVersion("fullwave_bin_v1.10", "2cc09a0")


def test_read_returns_none_without_version_text(tmp_path):
    assert read_binary_version(write_binary(tmp_path, version_text=None)) is None


def test_release_number_compares_minor_as_number():
    assert release_number("fullwave_bin_v1.10") > release_number("fullwave_bin_v1.9")


def test_release_number_of_commit_hash_is_none():
    assert release_number("2cc09a0") is None


def test_minimum_release_is_accepted(tmp_path):
    binary = write_binary(tmp_path, version_text=f"version {MINIMUM_BINARY_RELEASE} commit abc1234")
    assert check_binary_version(binary).version == MINIMUM_BINARY_RELEASE


@pytest.mark.parametrize("release", ["fullwave_bin_v2.0", "fullwave_bin_v1.10.1"])
def test_newer_release_is_accepted(tmp_path, release):
    binary = write_binary(tmp_path, version_text=f"version {release} commit abc1234")
    assert check_binary_version(binary, minimum_release="fullwave_bin_v1.10").version == release


@pytest.mark.parametrize("release", ["fullwave_bin_v1.9", "fullwave_bin_v1.9.1"])
def test_older_release_is_refused_with_found_and_required(tmp_path, release):
    binary = write_binary(tmp_path, version_text=f"version {release} commit abc1234")
    with pytest.raises(BinaryTooOldError, match=rf"{release}, older than.*fullwave_bin_v1\.10"):
        check_binary_version(binary, minimum_release="fullwave_bin_v1.10")


def test_refusal_names_the_full_path(tmp_path):
    binary = write_binary(tmp_path, version_text=None)
    with pytest.raises(BinaryTooOldError, match="replace the file at this path") as refusal:
        check_binary_version(binary)
    assert str(binary) in str(refusal.value)


def test_minimum_release_that_is_not_a_release_tag_is_an_error(tmp_path):
    binary = write_binary(tmp_path, version_text="version fullwave_bin_v1.10 commit abc1234")
    with pytest.raises(ValueError, match="minimum_release must be a release tag"):
        check_binary_version(binary, minimum_release="1.10")


@pytest.mark.parametrize("version", ["2cc09a0", "unknown"])
def test_local_build_runs_with_a_warning(tmp_path, caplog, version):
    binary = write_binary(
        tmp_path, version_text=f"version {version} commit 2cc09a0", name=f"solver_{version}"
    )
    with caplog.at_level(logging.WARNING):
        assert check_binary_version(binary).version == version
    assert "cannot be checked" in caplog.text


def test_binary_without_version_text_is_refused(tmp_path):
    binary = write_binary(tmp_path, version_text=None)
    with pytest.raises(BinaryTooOldError, match=f"older than {MINIMUM_BINARY_RELEASE}"):
        check_binary_version(binary)


def test_solver_refuses_a_binary_without_version_text(build_solver, tmp_path):
    binary = write_binary(tmp_path, version_text=None)
    with pytest.raises(BinaryTooOldError):
        build_solver(
            use_ultra=False, ultra_sponge_thickness_px=None, path_fullwave_simulation_bin=binary
        )


def test_use_ultra_binary_is_not_checked(build_solver, tmp_path):
    binary = write_binary(tmp_path, version_text=None)
    binary.write_bytes(binary.read_bytes() + b"nTzero.dat nszero0.dat ncoords_add.dat\x00")
    build_solver(path_fullwave_simulation_bin=binary)


def test_run_logs_the_binary_version(build_solver, caplog):
    solver = build_solver(use_ultra=False, ultra_sponge_thickness_px=None, verify_gpu=False)
    with caplog.at_level(logging.INFO):
        solver.run(generate_input_only=True)
    assert f"bench_2d_batch version {MINIMUM_BINARY_RELEASE} commit 0000000" in caplog.text


def test_rebuilt_binary_is_read_again(tmp_path):
    binary = write_binary(tmp_path, version_text="version fullwave_bin_v1.9 commit abc1234")
    read_binary_version(binary)
    write_binary(tmp_path, version_text="version fullwave_bin_v1.10 commit def5678")
    assert read_binary_version(binary).commit == "def5678"
