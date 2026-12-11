from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import fullwave
from fullwave.solver.shipped_database import ShippedDatabase
from fullwave.solver.solver import (
    COMPATIBLE_CUDA_ARCHITECTURES,
    COMPATIBLE_CUDA_VERSIONS_ARCHITECTURES_set,
    _check_compatible_set,
    _make_cuda_arch_option,
    _make_cuda_version_option,
    _retrieve_fullwave_simulation_path,
)
from tests.solver.stand_in_binary import RELEASE_VERSION_TEXT


def test_make_cuda_version_option_gpu_mode():
    """Test _make_cuda_version_option in GPU mode with compatible versions."""
    # Test with compatible version
    with patch("fullwave.solver.solver.retrieve_cuda_version", return_value=11.8):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda118", 11.8)

    with patch("fullwave.solver.solver.retrieve_cuda_version", return_value=12.4):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda124", 12.4)


def test_make_cuda_version_option_cpu_mode():
    """In CPU mode the driver version is returned unchecked, even with no build for it."""
    with patch("fullwave.solver.solver.retrieve_cuda_version", return_value=13.2):
        result = _make_cuda_version_option(use_gpu=False, cuda_arch="sm_89")
        assert result == ("cuda132", 13.2)


def test_make_cuda_version_option_no_cuda():
    """Test _make_cuda_version_option when CUDA is not available."""
    with (
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=-1),
        pytest.raises(ValueError, match="Could not retrieve CUDA version"),
    ):
        _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")


def test_make_cuda_version_option_unverified_version_warning():
    """Test _make_cuda_version_option with unverified but compatible CUDA version."""
    with (
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=11.8),
        patch("fullwave.solver.solver.logger") as mock_logger,
    ):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda118", 11.8)
        mock_logger.warning.assert_called_once()
        assert "is not in the verified versions" in str(mock_logger.warning.call_args)


def test_make_cuda_version_option_fallback_to_compatible():
    """Test _make_cuda_version_option falls back to compatible version."""
    with (
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=12.8),
        patch(
            "fullwave.solver.solver.logger",
        ) as mock_logger,
    ):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda124", 12.4)
        mock_logger.warning.assert_called()
        warning_call = str(mock_logger.warning.call_args)
        assert "Using the closest compatible version 12.4 instead" in warning_call


def test_make_cuda_version_option_newer_driver_takes_the_newest_build():
    """A driver newer than every build runs the newest build for its architecture."""
    for driver_version, arch in ((13.2, "sm_90"), (14.0, "sm_89")):
        with (
            patch("fullwave.solver.solver.retrieve_cuda_version", return_value=driver_version),
            patch("fullwave.solver.solver.logger") as mock_logger,
        ):
            result = _make_cuda_version_option(use_gpu=True, cuda_arch=arch)
            assert result == ("cuda130", 13.0)
            warning_call = str(mock_logger.warning.call_args_list[0])
            assert "Using the closest compatible version 13.0 instead" in warning_call


def test_make_cuda_version_option_skips_versions_without_a_build_for_the_architecture():
    """Pascal has no CUDA 13.0 build, so a newer driver runs the 12.9 build."""
    with patch("fullwave.solver.solver.retrieve_cuda_version", return_value=13.2):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_61")
        assert result == ("cuda129", 12.9)


@pytest.mark.parametrize("arch", ["sm_100", "sm_101", "sm_103", "sm_120", "sm_121"])
def test_make_cuda_version_option_blackwell_on_a_12_8_driver(arch):
    """Blackwell builds start at CUDA 12.9, and a 12.8 driver runs them by minor version."""
    with (
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=12.8),
        patch("fullwave.solver.solver.logger") as mock_logger,
    ):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch=arch)
        assert result == ("cuda129", 12.9)
        warning_call = str(mock_logger.warning.call_args_list[0])
        assert "Using the closest compatible version 12.9 instead" in warning_call
        assert "minor version compatibility" in warning_call


def test_make_cuda_version_option_prefers_an_older_build_to_minor_version_compatibility():
    """A 12.6 driver on Ada has the 12.4 build, so the 12.9 build is not taken."""
    with (
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=12.6),
        patch("fullwave.solver.solver.logger") as mock_logger,
    ):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda124", 12.4)
        assert "minor version compatibility" not in str(mock_logger.warning.call_args_list[0])


def test_make_cuda_version_option_takes_the_driver_version_where_it_has_a_build():
    """A 12.9 driver on Ada runs the 12.9 build, not an older one of the same major version."""
    with (
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=12.9),
        patch("fullwave.solver.solver.logger") as mock_logger,
    ):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda129", 12.9)
        assert "closest compatible version" not in str(mock_logger.warning.call_args_list)


def test_make_cuda_version_option_minor_version_takes_the_oldest_newer_build():
    """Of two newer builds of the driver's major version, the older one is taken."""
    builds = {(12.4, "sm_89"), (12.9, "sm_89")}
    with (
        patch("fullwave.solver.solver.COMPATIBLE_CUDA_VERSIONS_ARCHITECTURES_set", builds),
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=12.2),
    ):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda124", 12.4)


def test_make_cuda_version_option_driver_older_than_every_build_of_its_major_version():
    """An 11.4 driver on Ada has no older build, and it runs the 11.8 build by minor version."""
    with patch("fullwave.solver.solver.retrieve_cuda_version", return_value=11.4):
        result = _make_cuda_version_option(use_gpu=True, cuda_arch="sm_89")
        assert result == ("cuda118", 11.8)


@pytest.mark.parametrize(("driver_version", "arch"), [(10.2, "sm_89"), (11.8, "sm_120")])
def test_make_cuda_version_option_no_build_of_the_driver_major_version(driver_version, arch):
    """A driver with no build as old as it and none of its major version is refused."""
    with (
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=driver_version),
        pytest.raises(ValueError, match=rf"No binary for architecture {arch} runs on a driver"),
    ):
        _make_cuda_version_option(use_gpu=True, cuda_arch=arch)


def test_every_compatible_architecture_has_a_build_and_every_build_is_compatible():
    """The architecture list and the version and architecture set name the same GPUs."""
    built_architectures = {arch for _, arch in COMPATIBLE_CUDA_VERSIONS_ARCHITECTURES_set}
    assert built_architectures == set(COMPATIBLE_CUDA_ARCHITECTURES)


def test_retrieve_fullwave_simulation_path_newer_driver_on_hopper():
    """A driver that supports CUDA 13.2 on an H100 resolves to the CUDA 13.0 build."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_90"),
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=13.2),
    ):
        result = _retrieve_fullwave_simulation_path(use_gpu=True, is_3d=True)
    assert result.name == "fullwave2_3d_n_relax_multi_gpu_cuda130"


def test_retrieve_fullwave_simulation_path_passes_the_architecture_to_the_version_choice():
    """Pascal has no CUDA 13.0 build, so a 13.2 driver resolves to the CUDA 12.9 build."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_61"),
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=13.2),
    ):
        result = _retrieve_fullwave_simulation_path(use_gpu=True, is_3d=True)
    assert result.name == "fullwave2_3d_n_relax_multi_gpu_cuda129"


def test_retrieve_fullwave_simulation_path_blackwell_on_a_12_8_driver():
    """An RTX 50 series GPU on a CUDA 12.8 driver resolves to the CUDA 12.9 build."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_120"),
        patch("fullwave.solver.solver.retrieve_cuda_version", return_value=12.8),
    ):
        result = _retrieve_fullwave_simulation_path(use_gpu=True, is_3d=False)
    assert result.name == "fullwave2_2d_n_relax_multi_gpu_cuda129"


def test_retrieve_fullwave_simulation_path_refuses_a_pair_without_a_build():
    """A CUDA version and architecture pair with no build is refused."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_89"),
        patch("fullwave.solver.solver._make_cuda_version_option", return_value=("cuda131", 13.1)),
        pytest.raises(
            ValueError, match=r"No binary is built with CUDA 13.1 for architecture sm_89"
        ),
    ):
        _retrieve_fullwave_simulation_path(use_gpu=True, is_3d=True)


def test_make_cuda_arch_option_gpu_mode_compatible():
    """Test _make_cuda_arch_option in GPU mode with compatible architecture."""
    with patch(
        "fullwave.solver.solver.get_cuda_architecture",
        return_value=[{"compute_capability": (8, 9)}],
    ):
        result = _make_cuda_arch_option(use_gpu=True)
        assert result == "sm_89"


def test_make_cuda_arch_option_cpu_mode():
    """Test _make_cuda_arch_option in CPU mode."""
    with patch(
        "fullwave.solver.solver.get_cuda_architecture",
        return_value=[{"compute_capability": (8, 9)}],
    ):
        result = _make_cuda_arch_option(use_gpu=False)
        assert result == "sm_89"


def test_make_cuda_arch_option_incompatible_architecture():
    """Test _make_cuda_arch_option with incompatible CUDA architecture."""
    with (
        patch(
            "fullwave.solver.solver.get_cuda_architecture",
            return_value=[{"compute_capability": (4, 0)}],
        ),
        pytest.raises(ValueError, match=r"CUDA architecture sm_40 is not compatible"),
    ):
        _make_cuda_arch_option(use_gpu=True)


def test_make_cuda_arch_option_unverified_architecture_warning():
    """Test _make_cuda_arch_option with compatible but unverified architecture."""
    with (
        patch(
            "fullwave.solver.solver.get_cuda_architecture",
            return_value=[{"compute_capability": (7, 0)}],
        ),
        patch("fullwave.solver.solver.logger") as mock_logger,
    ):
        result = _make_cuda_arch_option(use_gpu=True)
        assert result == "sm_70"
        mock_logger.warning.assert_called_once()
        assert "is not verified" in str(mock_logger.warning.call_args)


def test_make_cuda_arch_option_verified_architecture():
    """Test _make_cuda_arch_option with verified architecture (no warning)."""
    with (
        patch(
            "fullwave.solver.solver.get_cuda_architecture",
            return_value=[{"compute_capability": (8, 9)}],
        ),
        patch("fullwave.solver.solver.logger") as mock_logger,
    ):
        result = _make_cuda_arch_option(use_gpu=True)
        assert result == "sm_89"
        mock_logger.warning.assert_not_called()


def test_make_cuda_arch_option_multiple_devices():
    """Test _make_cuda_arch_option uses first device when multiple devices available."""
    mock_devices = [
        {"compute_capability": (8, 9)},
        {"compute_capability": (7, 5)},
    ]
    with patch("fullwave.solver.solver.get_cuda_architecture", return_value=mock_devices):
        result = _make_cuda_arch_option(use_gpu=True)
        assert result == "sm_89"


def test_check_compatible_set_valid_combinations():
    """Test _check_compatible_set with valid CUDA version and architecture combinations."""
    # Test some known valid combinations
    assert _check_compatible_set(11.8, "sm_89") is True
    assert _check_compatible_set(12.4, "sm_80") is True
    assert _check_compatible_set(12.9, "sm_100") is True
    assert _check_compatible_set(12.4, "sm_75") is True


def test_check_compatible_set_invalid_combinations():
    """Test _check_compatible_set with invalid CUDA version and architecture combinations."""
    # Test combinations that are not in the set
    assert _check_compatible_set(10.0, "sm_89") is False
    assert _check_compatible_set(11.8, "sm_100") is False  # sm_100 not available in 11.8
    assert _check_compatible_set(13.0, "sm_123") is False
    assert _check_compatible_set(12.4, "sm_999") is False


def test_check_compatible_set_edge_cases():
    """Test _check_compatible_set with edge cases and boundary values."""
    # Test with architectures that exist in some versions but not others
    assert _check_compatible_set(12.9, "sm_120") is True  # sm_120 builds start at 12.9
    assert _check_compatible_set(12.6, "sm_120") is False  # Not available in 12.6

    # Test with older architectures
    assert _check_compatible_set(11.8, "sm_61") is True
    assert _check_compatible_set(12.9, "sm_61") is True


def test_retrieve_fullwave_simulation_path_2d_gpu():
    """Test _retrieve_fullwave_simulation_path for 2D GPU mode."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_89"),
        patch("fullwave.solver.solver._make_cuda_version_option", return_value=("cuda124", 12.4)),
        patch("fullwave.solver.solver._check_compatible_set", return_value=True),
    ):
        result = _retrieve_fullwave_simulation_path(
            use_gpu=True,
            is_3d=False,
            use_isotropic_relaxation=True,
        )
        expected_path = (
            Path(__file__).parent.parent.parent
            / "fullwave"
            / "solver"
            / "bins"
            / "gpu"
            / "2d"
            / "fullwave2_2d_n_relax_multi_gpu_cuda124"
        )
        assert result == expected_path


def test_the_released_counts_are_three_and_four():
    """The release calibrates two counts and it serves four without being asked."""
    assert sorted(ShippedDatabase.stems) == [3, 4]
    assert ShippedDatabase.default_mechanisms == 4
    assert ShippedDatabase.mechanisms == 4
    for mechanisms in ShippedDatabase.stems:
        assert ShippedDatabase.table_of(mechanisms).exists()
        assert ShippedDatabase.invalid_cells_of(mechanisms).exists()


def test_an_unreleased_count_has_no_shipped_table():
    """A count the release did not calibrate must be refused by name."""
    with pytest.raises(KeyError, match="No shipped table for 2"):
        ShippedDatabase.table_of(2)


def test_retrieve_fullwave_simulation_path_3d_gpu():
    """Test _retrieve_fullwave_simulation_path for 3D GPU mode."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_80"),
        patch("fullwave.solver.solver._make_cuda_version_option", return_value=("cuda118", 11.8)),
        patch("fullwave.solver.solver._check_compatible_set", return_value=True),
    ):
        result = _retrieve_fullwave_simulation_path(
            use_gpu=True,
            is_3d=True,
            use_isotropic_relaxation=True,
        )
        expected_path = (
            Path(__file__).parent.parent.parent
            / "fullwave"
            / "solver"
            / "bins"
            / "gpu"
            / "3d"
            / "fullwave2_3d_n_relax_multi_gpu_cuda118"
        )
        assert result == expected_path


def test_retrieve_fullwave_simulation_path_2d_cpu_not_implemented():
    """Test _retrieve_fullwave_simulation_path for 2D CPU mode raises NotImplementedError."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_89"),
        patch("fullwave.solver.solver._make_cuda_version_option", return_value=("cuda126", 12.6)),
        pytest.raises(
            NotImplementedError,
            match="Currently, 2D simulation is not supported in CPU mode",
        ),
    ):
        _retrieve_fullwave_simulation_path(use_gpu=False, is_3d=False)


def test_retrieve_fullwave_simulation_path_3d_cpu_not_implemented():
    """Test _retrieve_fullwave_simulation_path for 3D CPU mode raises NotImplementedError."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_89"),
        patch("fullwave.solver.solver._make_cuda_version_option", return_value=("cuda126", 12.6)),
        pytest.raises(
            NotImplementedError,
            match="Currently, 3D simulation is not supported in CPU mode",
        ),
    ):
        _retrieve_fullwave_simulation_path(use_gpu=False, is_3d=True)


def test_retrieve_fullwave_simulation_path_calls_helper_functions():
    """Test _retrieve_fullwave_simulation_path calls required helper functions."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option") as mock_arch,
        patch("fullwave.solver.solver._make_cuda_version_option") as mock_version,
        patch("fullwave.solver.solver._check_compatible_set") as mock_check,
    ):
        mock_arch.return_value = "sm_89"
        mock_version.return_value = ("cuda124", 12.4)
        mock_check.return_value = True

        _retrieve_fullwave_simulation_path(
            use_gpu=True,
            is_3d=False,
            use_isotropic_relaxation=True,
        )

        mock_arch.assert_called_once_with(use_gpu=True)
        mock_version.assert_called_once_with(use_gpu=True, cuda_arch="sm_89")
        mock_check.assert_called_once_with(cuda_version=12.4, cuda_arch="sm_89")


def test_retrieve_fullwave_simulation_path_different_arch_versions():
    """Test _retrieve_fullwave_simulation_path.

    with different architecture and version combinations
    """
    test_cases = [
        ("sm_75", "cuda124", 12.4),
        ("sm_100", "cuda129", 12.9),
        ("sm_86", "cuda118", 11.8),
    ]

    for arch, version_str, version_float in test_cases:
        with (
            patch("fullwave.solver.solver._make_cuda_arch_option", return_value=arch),
            patch(
                "fullwave.solver.solver._make_cuda_version_option",
                return_value=(version_str, version_float),
            ),
            patch("fullwave.solver.solver._check_compatible_set", return_value=True),
        ):
            result = _retrieve_fullwave_simulation_path(
                use_gpu=True,
                is_3d=True,
                use_isotropic_relaxation=True,
            )
            expected_path = (
                Path(__file__).parent.parent.parent
                / "fullwave"
                / "solver"
                / "bins"
                / "gpu"
                / "3d"
                / f"fullwave2_3d_n_relax_multi_gpu_{version_str}"
            )
            assert result == expected_path


def _get_solver(
    tmp_path,
    use_isotropic_relaxation_medium,
    use_isotropic_relaxation_solver,
):
    work_dir = tmp_path / "test_solver_use_isotropic_relaxation"
    work_dir.mkdir(parents=True, exist_ok=True)

    domain_size = (1e-2, 1e-2)  # meters
    f0 = 1e6 / 10
    c0 = 1540
    duration = domain_size[0] / c0 * 2

    grid = fullwave.Grid(
        domain_size=domain_size,
        f0=f0,
        duration=duration,
        c0=c0,
    )

    sound_speed_map = 1540 * np.ones((grid.nx, grid.ny))  # m/s
    density_map = 1000 * np.ones((grid.nx, grid.ny))  # kg/m^3
    alpha_coeff_map = 0.5 * np.ones((grid.nx, grid.ny))  # dB/(MHz^y cm)
    alpha_power_map = 1.0 * np.ones((grid.nx, grid.ny))  # power law exponent
    beta_map = 0.0 * np.ones((grid.nx, grid.ny))  # nonlinearity parameter

    medium = fullwave.Medium(
        grid=grid,
        sound_speed=sound_speed_map,
        density=density_map,
        alpha_coeff=alpha_coeff_map,
        alpha_power=alpha_power_map,
        beta=beta_map,
        use_isotropic_relaxation=use_isotropic_relaxation_medium,
    )
    p_mask = np.zeros((grid.nx, grid.ny), dtype=bool)
    p_mask[grid.nx // 2, :] = True
    p0 = np.ones((p_mask.sum(), grid.nt))  # [n_sources, nt]

    source = fullwave.Source(p0, p_mask)

    sensor_mask = np.zeros((grid.nx, grid.ny), dtype=bool)
    sensor_mask[:, :] = True

    sensor = fullwave.Sensor(mask=sensor_mask, sampling_modulus_time=7)

    fw_solver = fullwave.Solver(
        work_dir=work_dir,
        grid=grid,
        medium=medium,
        source=source,
        sensor=sensor,
        use_isotropic_relaxation=use_isotropic_relaxation_solver,
    )
    return fw_solver


@pytest.mark.parametrize(
    ("use_isotropic_relaxation_medium", "use_isotropic_relaxation_solver", "warning_expected"),
    [
        (True, True, False),
        (False, False, False),
        (True, False, True),
        (False, True, True),
    ],
)
def test_use_isotropic_relaxation(
    tmp_path,
    use_isotropic_relaxation_medium,
    use_isotropic_relaxation_solver,
    warning_expected,
    monkeypatch,
):
    """Test Solver with and without isotropic relaxation medium and solver."""
    import fullwave.solver.solver as sovler_module
    from fullwave.solver import launcher as launcher_module

    # A real file, so the resolution never reaches the cache or the network.
    fullwave_binary_path = tmp_path / "fullwave2_2d_n_relax_multi_gpu_cuda124"
    fullwave_binary_path.write_bytes(RELEASE_VERSION_TEXT)
    monkeypatch.setattr(
        sovler_module,
        "_retrieve_fullwave_simulation_path",
        lambda use_gpu,  # noqa: ARG005
        is_3d,  # noqa: ARG005
        use_exponential_attenuation,  # noqa: ARG005
        use_isotropic_relaxation: fullwave_binary_path,  # noqa: ARG005
    )
    monkeypatch.setattr(launcher_module.Launcher, "_verify_cuda_devices_exist", lambda x: "0")  # noqa: ARG005

    with (
        patch("fullwave.solver.solver.logger") as mock_logger,
    ):
        if warning_expected:
            _ = _get_solver(
                tmp_path,
                use_isotropic_relaxation_medium=use_isotropic_relaxation_medium,
                use_isotropic_relaxation_solver=use_isotropic_relaxation_solver,
            )
            mock_logger.warning.assert_called_once()
        else:
            _ = _get_solver(
                tmp_path,
                use_isotropic_relaxation_medium=use_isotropic_relaxation_medium,
                use_isotropic_relaxation_solver=use_isotropic_relaxation_solver,
            )
            mock_logger.warning.assert_not_called()


def test_both_dimensions_resolve_to_one_binary_for_every_count():
    """The count reaches the kernel through `n_relax.dat`, so it is not in the name."""
    with (
        patch("fullwave.solver.solver._make_cuda_arch_option", return_value="sm_89"),
        patch("fullwave.solver.solver._make_cuda_version_option", return_value=("cuda124", 12.4)),
        patch("fullwave.solver.solver._check_compatible_set", return_value=True),
    ):
        for is_3d, expected in (
            (False, "fullwave2_2d_n_relax_multi_gpu_cuda124"),
            (True, "fullwave2_3d_n_relax_multi_gpu_cuda124"),
        ):
            resolved = _retrieve_fullwave_simulation_path(
                use_gpu=True,
                is_3d=is_3d,
                use_isotropic_relaxation=True,
            )
            assert resolved.name == expected
