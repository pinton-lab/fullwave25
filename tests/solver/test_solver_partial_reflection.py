"""Tests of partly reflecting air cells: conversion, Medium checks, written files, refusals."""

from pathlib import Path

import numpy as np
import pytest

import fullwave
from fullwave.partial_reflection import (
    hold_fraction_from_reflection,
    reflection_from_hold_fraction,
)
from fullwave.solver import launcher as launcher_module
from fullwave.solver import solver as solver_module
from fullwave.solver.binary_markers import PartialHoldUnsupportedError
from tests.solver.stand_in_binary import RELEASE_VERSION_TEXT

N_STEPS = 100
BINARY_BYTES = b"hold_source.dat ncoords_partial_hold.dat"
BINARY_NAME = "fullwave2_2d_n_relax_multi_gpu_batch"
FAST_SOUND_SPEED = 1800.0
AIR_COLUMNS = (6, 1, 3, 5)
AIR_REFLECTION = (0.3, 0.6, 1.0, 0.9)
BINARY_NAME_3D = "fullwave2_3d_n_relax_multi_gpu"
AIR_COLUMNS_3D = (6, 1, 3)
AIR_REFLECTION_3D = (0.3, 0.6, 1.0)
PARTIAL_HOLD_FILES = {"icc_partial_hold.dat", "ncoords_partial_hold.dat", "partial_hold.dat"}


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch):
    monkeypatch.setattr(launcher_module.Launcher, "_verify_cuda_devices_exist", lambda _: "0")
    monkeypatch.setattr(solver_module, "free_gpu_memory_bytes", lambda _: None)


def make_grid():
    return fullwave.Grid(domain_size=(1e-3, 1e-3), f0=1e6, duration=1.3e-6, c0=1540)


def air_cells(grid):
    row = grid.nx // 2
    return np.array([[row, column] for column in AIR_COLUMNS])


def make_medium(grid, **air):
    shape = (grid.nx, grid.ny)
    sound_speed = np.full(shape, 1540.0)
    sound_speed[:, AIR_COLUMNS[1]] = FAST_SOUND_SPEED
    return fullwave.Medium(
        grid=grid,
        sound_speed=sound_speed,
        density=np.full(shape, 1000.0),
        alpha_coeff=np.full(shape, 0.5),
        alpha_power=np.full(shape, 1.0),
        beta=np.zeros(shape),
        use_isotropic_relaxation=True,
        **air,
    )


def make_source(grid):
    mask = np.zeros((grid.nx, grid.ny), dtype=bool)
    mask[grid.nx // 4, :] = True
    signal = np.zeros((int(mask.sum()), N_STEPS))
    signal[:, :40] = 1.0
    return fullwave.Source(signal, mask)


def make_solver(
    tmp_path,
    *,
    medium,
    binary_bytes=BINARY_BYTES,
    use_ultra=False,
    use_exponential_attenuation=False,
):
    grid = medium.grid
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / BINARY_NAME
    path.write_bytes(RELEASE_VERSION_TEXT + binary_bytes)
    return fullwave.Solver(
        work_dir=tmp_path / "work",
        grid=grid,
        medium=medium,
        source=make_source(grid),
        sensor=fullwave.Sensor(mask=np.ones((grid.nx, grid.ny), dtype=bool)),
        path_fullwave_simulation_bin=path,
        use_isotropic_relaxation=True,
        use_exponential_attenuation=use_exponential_attenuation,
        source_type="hard",
        use_ultra=use_ultra,
        run_on_memory=True,
        verify_gpu=False,
    )


def partly_reflecting_solver(tmp_path, **options):
    grid = make_grid()
    medium = make_medium(grid, air_coords=air_cells(grid), air_reflection=AIR_REFLECTION)
    return make_solver(tmp_path, medium=medium, **options)


def read_file(folder, name, dtype):
    return np.fromfile(Path(folder) / name, dtype=dtype)


@pytest.mark.parametrize("courant", [0.1, 0.2, 0.4, 0.75])
def test_the_hold_fraction_returns_the_reflection_it_was_made_from(courant):
    reflection = np.linspace(-0.99, -0.01, 50)
    hold_fraction = hold_fraction_from_reflection(reflection=reflection, courant=courant)
    returned = reflection_from_hold_fraction(hold_fraction=hold_fraction, courant=courant)
    np.testing.assert_allclose(returned, reflection, rtol=0, atol=1e-12)


def test_the_hold_fraction_follows_the_sink_model():
    reflection = np.array([-0.3, -0.6])
    hold_fraction = hold_fraction_from_reflection(reflection=reflection, courant=0.2)
    g = -2 * reflection / (1 + reflection)
    np.testing.assert_allclose(hold_fraction, g * 0.2 / (1 + g * 0.2), rtol=1e-12)
    assert hold_fraction[1] == pytest.approx(0.375)


def test_a_full_reflection_holds_the_cell_like_air():
    assert hold_fraction_from_reflection(reflection=-1.0, courant=0.2) == 1.0
    assert reflection_from_hold_fraction(hold_fraction=1.0, courant=0.2) == -1.0


@pytest.mark.parametrize("reflection", [0.0, 0.2, -1.01, np.nan])
def test_a_reflection_outside_minus_one_to_zero_is_refused(reflection):
    with pytest.raises(ValueError, match=r"\[-1, 0\)"):
        hold_fraction_from_reflection(reflection=reflection, courant=0.2)


def test_without_air_reflection_every_air_cell_reflects_fully():
    grid = make_grid()
    medium = make_medium(grid, air_coords=air_cells(grid))
    assert medium.air_reflection is None
    assert medium.n_air == len(AIR_COLUMNS)


def test_the_partly_reflecting_cells_count_as_air_cells():
    grid = make_grid()
    medium = make_medium(grid, air_coords=air_cells(grid), air_reflection=AIR_REFLECTION)
    assert medium.n_air == len(AIR_COLUMNS)
    assert medium.air_reflection.tolist() == list(AIR_REFLECTION)


def test_air_reflection_with_an_air_map_is_refused():
    grid = make_grid()
    air_map = np.zeros((grid.nx, grid.ny), dtype=int)
    air_map[2, 3] = 1
    with pytest.raises(ValueError, match="needs air_coords"):
        make_medium(grid, air_map=air_map, air_reflection=[0.5])


def test_air_reflection_without_air_cells_is_refused():
    with pytest.raises(ValueError, match="needs air_coords"):
        make_medium(make_grid(), air_reflection=[0.5])


def test_air_reflection_of_the_wrong_length_is_refused():
    grid = make_grid()
    with pytest.raises(ValueError, match="one value per air cell"):
        make_medium(grid, air_coords=air_cells(grid), air_reflection=[0.5, 0.5])


@pytest.mark.parametrize("value", [0.0, -0.3, 1.1, np.nan])
def test_air_reflection_outside_zero_to_one_is_refused(value):
    grid = make_grid()
    reflection = [0.5, value, 1.0, 1.0]
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        make_medium(grid, air_coords=air_cells(grid), air_reflection=reflection)


def test_an_air_cell_listed_twice_with_air_reflection_is_refused():
    grid = make_grid()
    cells = air_cells(grid)[[0, 0]]
    with pytest.raises(ValueError, match="twice"):
        make_medium(grid, air_coords=cells, air_reflection=[0.5, 0.5])


def make_grid_3d():
    return fullwave.Grid(domain_size=(1e-3, 1e-3, 1e-3), f0=1e6, duration=1.3e-6, c0=1540)


def air_cells_3d(*, grid):
    row, middle = grid.nx // 2, grid.ny // 2
    return np.array([[row, middle, column] for column in AIR_COLUMNS_3D])


def make_solver_3d(tmp_path, *, air_reflection, binary_bytes=BINARY_BYTES):
    grid = make_grid_3d()
    shape = (grid.nx, grid.ny, grid.nz)
    sound_speed = np.full(shape, 1540.0)
    sound_speed[:, :, AIR_COLUMNS_3D[1]] = FAST_SOUND_SPEED
    medium = fullwave.Medium(
        grid=grid,
        sound_speed=sound_speed,
        density=np.full(shape, 1000.0),
        alpha_coeff=np.full(shape, 0.5),
        alpha_power=np.full(shape, 1.0),
        beta=np.zeros(shape),
        air_coords=air_cells_3d(grid=grid),
        air_reflection=air_reflection,
    )
    mask = np.zeros(shape, dtype=bool)
    mask[grid.nx // 4, :, :] = True
    signal = np.zeros((int(mask.sum()), N_STEPS))
    signal[:, :40] = 1.0
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / BINARY_NAME_3D
    path.write_bytes(RELEASE_VERSION_TEXT + binary_bytes)
    return fullwave.Solver(
        work_dir=tmp_path / "work",
        grid=grid,
        medium=medium,
        source=fullwave.Source(signal, mask),
        sensor=fullwave.Sensor(mask=mask),
        path_fullwave_simulation_bin=path,
        use_isotropic_relaxation=True,
        source_type="hard",
        run_on_memory=True,
        verify_gpu=False,
    )


def test_a_partly_reflecting_cell_on_a_3d_grid_is_accepted():
    grid = make_grid_3d()
    shape = (grid.nx, grid.ny, grid.nz)
    medium = fullwave.Medium(
        grid=grid,
        sound_speed=np.full(shape, 1540.0),
        density=np.full(shape, 1000.0),
        alpha_coeff=np.full(shape, 0.5),
        alpha_power=np.full(shape, 1.0),
        beta=np.zeros(shape),
        air_coords=np.array([[4, 3, 3]]),
        air_reflection=[0.5],
    )
    assert medium.air_reflection.tolist() == [0.5]


@pytest.mark.parametrize("use_exponential_attenuation", [False, True])
def test_the_partly_reflecting_cells_are_written_shifted_in_the_given_order(
    tmp_path, use_exponential_attenuation
):
    solver = partly_reflecting_solver(
        tmp_path, use_exponential_attenuation=use_exponential_attenuation
    )
    folder = solver.run(generate_input_only=True)
    shifted = air_cells(solver.grid) + solver.pml_builder.num_boundary_points
    partly = np.array(AIR_REFLECTION) < 1
    written = read_file(folder, "icc_partial_hold.dat", np.int32)
    assert written.tolist() == shifted[partly].ravel().tolist()
    assert read_file(folder, "ncoords_partial_hold.dat", np.int32).tolist() == [3]


def test_the_fully_reflecting_cells_stay_air_cells(tmp_path):
    solver = partly_reflecting_solver(tmp_path)
    folder = solver.run(generate_input_only=True)
    shifted = air_cells(solver.grid) + solver.pml_builder.num_boundary_points
    full = np.array(AIR_REFLECTION) == 1
    assert read_file(folder, "icczero.dat", np.int32).tolist() == shifted[full].ravel().tolist()
    assert read_file(folder, "ncoordszero.dat", np.int32).tolist() == [1]


def expected_hold_fraction(grid):
    courant = grid.cfl * np.array([1.0, FAST_SOUND_SPEED / 1540.0, 1.0])
    expected = hold_fraction_from_reflection(reflection=[-0.3, -0.6, -0.9], courant=courant)
    return expected.astype(np.float32)


@pytest.mark.parametrize("use_exponential_attenuation", [False, True])
def test_the_hold_fraction_uses_the_sound_speed_of_each_cell(tmp_path, use_exponential_attenuation):
    solver = partly_reflecting_solver(
        tmp_path, use_exponential_attenuation=use_exponential_attenuation
    )
    folder = solver.run(generate_input_only=True)
    written = read_file(folder, "partial_hold.dat", np.float32)
    np.testing.assert_array_equal(written, expected_hold_fraction(solver.grid))


def test_a_batch_writes_the_hold_fractions(tmp_path):
    solver = partly_reflecting_solver(tmp_path)
    transmits = [make_source(solver.grid), make_source(solver.grid)]
    (folder,) = solver.run_batch(transmits, generate_input_only=True)
    assert read_file(folder, "nsims.dat", np.int32).tolist() == [2]
    written = read_file(folder, "partial_hold.dat", np.float32)
    np.testing.assert_array_equal(written, expected_hold_fraction(solver.grid))


def test_a_batch_binary_that_does_not_read_the_files_is_refused(tmp_path):
    solver = partly_reflecting_solver(tmp_path)
    (tmp_path / BINARY_NAME).write_bytes(
        RELEASE_VERSION_TEXT + b"hold_source.dat, without the partial hold file"
    )
    transmits = [make_source(solver.grid), make_source(solver.grid)]
    with pytest.raises(PartialHoldUnsupportedError, match="ncoords_partial_hold.dat"):
        solver.run_batch(transmits, generate_input_only=True)


def test_air_reflection_of_ones_writes_the_same_files_as_none(tmp_path):
    grid = make_grid()
    cells = air_cells(grid)
    folders = []
    for name, reflection in (("none", None), ("ones", np.ones(len(cells)))):
        medium = make_medium(grid, air_coords=cells, air_reflection=reflection)
        solver = make_solver(tmp_path / name, medium=medium)
        folders.append((solver, Path(solver.run(generate_input_only=True))))
    (_, without), (_, with_ones) = folders
    names = sorted(path.name for path in without.iterdir())
    assert names == sorted(path.name for path in with_ones.iterdir())
    assert not set(names) & PARTIAL_HOLD_FILES
    for name in names:
        assert (without / name).read_bytes() == (with_ones / name).read_bytes(), name


def test_a_binary_that_does_not_read_the_files_is_refused(tmp_path):
    with pytest.raises(PartialHoldUnsupportedError, match="ncoords_partial_hold.dat"):
        partly_reflecting_solver(tmp_path, binary_bytes=b"hold_source.dat")


def test_fully_reflecting_cells_need_no_new_binary(tmp_path):
    grid = make_grid()
    medium = make_medium(grid, air_coords=air_cells(grid), air_reflection=np.ones(4))
    make_solver(tmp_path, medium=medium, binary_bytes=b"hold_source.dat")


def test_the_3d_partly_reflecting_cells_are_written_with_their_hold_fractions(tmp_path):
    solver = make_solver_3d(tmp_path, air_reflection=AIR_REFLECTION_3D)
    folder = solver.run(generate_input_only=True)
    shifted = air_cells_3d(grid=solver.grid) + solver.pml_builder.num_boundary_points
    partly = np.array(AIR_REFLECTION_3D) < 1
    written = read_file(folder, "icc_partial_hold.dat", np.int32)
    assert written.tolist() == shifted[partly].ravel().tolist()
    assert read_file(folder, "ncoords_partial_hold.dat", np.int32).tolist() == [2]
    courant = solver.grid.cfl * np.array([1.0, FAST_SOUND_SPEED / 1540.0])
    expected = hold_fraction_from_reflection(reflection=[-0.3, -0.6], courant=courant)
    written_hold = read_file(folder, "partial_hold.dat", np.float32)
    np.testing.assert_array_equal(written_hold, expected.astype(np.float32))


def test_the_3d_fully_reflecting_cell_stays_an_air_cell(tmp_path):
    solver = make_solver_3d(tmp_path, air_reflection=AIR_REFLECTION_3D)
    folder = solver.run(generate_input_only=True)
    shifted = air_cells_3d(grid=solver.grid) + solver.pml_builder.num_boundary_points
    assert read_file(folder, "icczero.dat", np.int32).tolist() == shifted[2].tolist()
    assert read_file(folder, "ncoordszero.dat", np.int32).tolist() == [1]


def test_a_3d_binary_that_does_not_read_the_files_is_refused(tmp_path):
    with pytest.raises(PartialHoldUnsupportedError, match="ncoords_partial_hold.dat"):
        make_solver_3d(tmp_path, air_reflection=AIR_REFLECTION_3D, binary_bytes=b"hold_source.dat")


def test_the_ultra_backend_is_refused(tmp_path):
    with pytest.raises(ValueError, match="use_ultra=True"):
        partly_reflecting_solver(
            tmp_path,
            binary_bytes=b"nTzero.dat nszero0.dat soft_source.dat ncoords_add.dat nkerf0.dat",
            use_ultra=True,
        )
