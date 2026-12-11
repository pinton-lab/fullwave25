"""Reflection of a sheet of partly reflecting air cells in water, run on a GPU.

Set FULLWAVE25_PARTIAL_HOLD_BINARY to a 2D multiple relaxation binary and
FULLWAVE25_PARTIAL_HOLD_BINARY_3D to a 3D one, each reading ``ncoords_partial_hold.dat``.
A test is skipped without its binary or without a CUDA device.
"""

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

import fullwave
from fullwave.solver.binary_markers import PARTIAL_HOLD_MARKER, binary_has_marker

cp = pytest.importorskip("cupy")

F0_HZ = 5.2e6
SOUND_SPEED = 1540.0
SOURCE_ROWS = 3
LEFT_STRENGTH, RIGHT_STRENGTH = 0.3, 0.6
STRENGTH_3D = 0.4
COLUMNS_FROM_SPLIT_M = (5e-3, 15e-3)
CENTER_HALF_WIDTH_3D_M = (4e-3, 2e-3)
GATE_HALF_WIDTH_S = 1.2e-6
TOLERANCE = 0.02


class Geometry(NamedTuple):
    """Domain, timing and depths of a case; the 3D domain is shallow and wide to stay plane."""

    domain_size_m: tuple[float, ...]
    points_per_wavelength: int
    duration_s: float
    receiver_depth_m: float
    air_row_depth_m: float

    @property
    def echo_delay_s(self) -> float:
        return 2 * (self.air_row_depth_m - self.receiver_depth_m) / SOUND_SPEED


GEOMETRY_2D = Geometry((0.015, 0.050), 12, 14e-6, 0.004, 0.010)
GEOMETRY_3D = Geometry((0.004, 0.020, 0.010), 6, 6e-6, 0.0015, 0.0025)


def _count_cuda_devices() -> int:
    try:
        return cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        return 0


def _binary_from_environment(*, name: str) -> tuple[Path | None, str]:
    path = os.environ.get(name)
    if not path or not Path(path).is_file():
        return None, f"needs {name} set to a binary file"
    if not binary_has_marker(path, marker=PARTIAL_HOLD_MARKER):
        return None, f"{name} does not read {PARTIAL_HOLD_MARKER.decode()}"
    return Path(path), ""


BINARY_2D, PROBLEM_2D = _binary_from_environment(name="FULLWAVE25_PARTIAL_HOLD_BINARY")
BINARY_3D, PROBLEM_3D = _binary_from_environment(name="FULLWAVE25_PARTIAL_HOLD_BINARY_3D")
pytestmark = pytest.mark.skipif(_count_cuda_devices() < 1, reason="needs a CUDA device")


def make_grid(*, geometry):
    return fullwave.Grid(
        domain_size=geometry.domain_size_m,
        f0=F0_HZ,
        duration=geometry.duration_s,
        c0=SOUND_SPEED,
        ppw=geometry.points_per_wavelength,
    )


def grid_shape(*, grid):
    return (grid.nx, grid.ny, grid.nz) if grid.is_3d else (grid.nx, grid.ny)


def plane_wave_source(grid, *, geometry):
    shape = grid_shape(grid=grid)
    mask = np.zeros(shape, dtype=bool)
    mask[:SOURCE_ROWS] = True
    drive_steps = int(4 / F0_HZ / grid.dt)
    rows = [
        fullwave.utils.pulse.gaussian_modulated_sinusoidal_signal(
            nt=grid.nt,
            f0=F0_HZ,
            duration=geometry.duration_s,
            ncycles=2,
            drop_off=2,
            p0=1e5,
            i_layer=layer,
            dt_for_layer_delay=grid.dt,
            cfl_for_layer_delay=grid.cfl,
        )[:drive_steps]
        for layer in range(SOURCE_ROWS)
    ]
    points_per_row = int(np.prod(shape[1:]))
    return fullwave.Source(np.repeat(np.stack(rows), points_per_row, axis=0), mask)


def air_sheet_coords(grid, *, geometry):
    lateral_shape = grid_shape(grid=grid)[1:]
    lateral = np.indices(lateral_shape).reshape(len(lateral_shape), -1).T
    air_row = round(geometry.air_row_depth_m / grid.dx)
    return np.column_stack([np.full(len(lateral), air_row), lateral])


def receiver_traces(tmp_path, *, grid, geometry, binary, air_reflection=None):
    shape = grid_shape(grid=grid)
    sensor_mask = np.zeros(shape, dtype=bool)
    sensor_mask[round(geometry.receiver_depth_m / grid.dx)] = True
    air_coords = None if air_reflection is None else air_sheet_coords(grid, geometry=geometry)
    medium = fullwave.Medium(
        grid=grid,
        sound_speed=np.full(shape, SOUND_SPEED),
        density=np.full(shape, 1000.0),
        alpha_coeff=np.zeros(shape),
        alpha_power=np.ones(shape),
        beta=np.zeros(shape),
        air_coords=air_coords,
        air_reflection=air_reflection,
    )
    solver = fullwave.Solver(
        work_dir=tmp_path,
        grid=grid,
        medium=medium,
        source=plane_wave_source(grid, geometry=geometry),
        sensor=fullwave.Sensor(mask=sensor_mask, sampling_modulus_time=1),
        path_fullwave_simulation_bin=binary,
        run_on_memory=True,
    )
    return np.asarray(solver.run(), dtype=np.float64)


def reflection_of_gated_pulses(*, incident, reflected, dt, delay_s):
    """Return the reflected pulse projected on the incident pulse at the best lag.

    For a frequency-independent reflection this is R; otherwise it is R averaged over the
    band, weighted by the incident power.
    """
    half_width = round(GATE_HALF_WIDTH_S / dt)
    peak = int(np.argmax(np.abs(incident)))
    incident_pulse = incident[peak - half_width : peak + half_width + 1]
    center = peak + round(delay_s / dt)
    reflected_window = reflected[center - 2 * half_width : center + 2 * half_width + 1]
    correlation = np.correlate(reflected_window, incident_pulse, mode="valid")
    best = correlation[np.argmax(np.abs(correlation))]
    return best / np.dot(incident_pulse, incident_pulse)


@pytest.mark.skipif(BINARY_2D is None, reason=PROBLEM_2D)
def test_a_row_reflects_with_the_strength_it_was_given(tmp_path):
    geometry = GEOMETRY_2D
    grid = make_grid(geometry=geometry)
    lateral_m = (np.arange(grid.ny) - (grid.ny - 1) / 2) * grid.dy
    strength = np.where(lateral_m < 0, LEFT_STRENGTH, RIGHT_STRENGTH)
    incident = receiver_traces(
        tmp_path / "reference", grid=grid, geometry=geometry, binary=BINARY_2D
    )
    with_row = receiver_traces(
        tmp_path / "row",
        grid=grid,
        geometry=geometry,
        binary=BINARY_2D,
        air_reflection=strength,
    )
    reflected = with_row - incident
    near, far = COLUMNS_FROM_SPLIT_M
    for side, expected_strength in ((-1, LEFT_STRENGTH), (1, RIGHT_STRENGTH)):
        columns = (np.sign(lateral_m) == side) & (np.abs(lateral_m) >= near)
        columns &= np.abs(lateral_m) <= far
        measured = reflection_of_gated_pulses(
            incident=incident[columns].mean(axis=0),
            reflected=reflected[columns].mean(axis=0),
            dt=grid.dt,
            delay_s=geometry.echo_delay_s,
        )
        print(f"2D side {side:+d}: measured R {measured:.4f}, expected {-expected_strength:.4f}")
        assert measured == pytest.approx(-expected_strength, abs=TOLERANCE)


@pytest.mark.skipif(BINARY_3D is None, reason=PROBLEM_3D)
@pytest.mark.filterwarnings("ignore:ppw=6 is below 8")
def test_a_3d_sheet_reflects_with_the_strength_it_was_given(tmp_path):
    geometry = GEOMETRY_3D
    grid = make_grid(geometry=geometry)
    sheet_strength = np.full(len(air_sheet_coords(grid, geometry=geometry)), STRENGTH_3D)
    incident = receiver_traces(
        tmp_path / "reference", grid=grid, geometry=geometry, binary=BINARY_3D
    )
    with_sheet = receiver_traces(
        tmp_path / "sheet",
        grid=grid,
        geometry=geometry,
        binary=BINARY_3D,
        air_reflection=sheet_strength,
    )
    reflected = with_sheet - incident
    lateral = np.indices((grid.ny, grid.nz)).reshape(2, -1).T
    offset_m = np.abs((lateral - (np.array([grid.ny, grid.nz]) - 1) / 2) * grid.dy)
    center = (offset_m <= CENTER_HALF_WIDTH_3D_M).all(axis=1)
    measured = reflection_of_gated_pulses(
        incident=incident[center].mean(axis=0),
        reflected=reflected[center].mean(axis=0),
        dt=grid.dt,
        delay_s=geometry.echo_delay_s,
    )
    print(f"3D sheet: measured R {measured:.4f}, expected {-STRENGTH_3D:.4f}")
    assert measured == pytest.approx(-STRENGTH_3D, abs=TOLERANCE)
