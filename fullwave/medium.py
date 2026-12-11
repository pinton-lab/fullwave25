"""Medium class for Fullwave."""

from __future__ import annotations

import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numexpr as ne
import numpy as np

from fullwave import Grid
from fullwave.solver.cuda_utils import peer_access_is_allowed_for_visible_gpus
from fullwave.solver.shipped_database import ShippedDatabase
from fullwave.solver.utils import initialize_relaxation_param_dict
from fullwave.utils import check_functions, plot_utils
from fullwave.utils.coordinates import coords_to_map, map_to_coords
from fullwave.utils.relaxation_parameters import (
    RelaxationParametersGenerator,
    _array_module,
    band_scaled_sound_speed,
    generate_relaxation_params,
)

if TYPE_CHECKING:
    from types import ModuleType

    from numpy.typing import NDArray

logger = logging.getLogger("__main__." + __name__)

_CUPY_AVAILABLE: bool | None = None


def _check_cupy() -> bool:
    """Return True if CuPy is importable; result is cached after the first call."""
    global _CUPY_AVAILABLE  # noqa: PLW0603
    if _CUPY_AVAILABLE is None:
        try:
            import cupy  # noqa: F401, PLC0415

            _CUPY_AVAILABLE = True
        except ImportError:
            _CUPY_AVAILABLE = False
    return _CUPY_AVAILABLE


def _get_array_module(*, use_gpu: bool) -> ModuleType:
    """Return ``cupy`` when *use_gpu* is True and CuPy is available, else ``numpy``."""
    if use_gpu and _check_cupy():
        import cupy  # noqa: PLC0415

        return cupy
    return np


def _cleanup_gpu_arrays(obj: object, attr_names: list[str]) -> None:
    """Delete partially allocated GPU arrays and free CuPy memory pool."""
    for attr in attr_names:
        if hasattr(obj, attr):
            delattr(obj, attr)
    try:
        import cupy as cp  # noqa: PLC0415

        cp.get_default_memory_pool().free_all_blocks()
    except ImportError:
        pass


def _upload_arrays_multi_gpu(
    named_arrays: list[tuple[str, np.ndarray]],
    dtype: np.dtype,
    target_device: int = 0,
) -> dict[str, object]:
    """Upload numpy arrays to *target_device* using parallel PCIe via multiple GPUs.

    Each array is first transferred to a different GPU (one per PCIe link),
    then copied to *target_device* via peer-to-peer (NVLink when available).

    Parameters
    ----------
    named_arrays
        List of (name, numpy_array) pairs to upload.
    dtype
        Target CuPy dtype for the arrays.
    target_device
        CUDA device ID where all arrays should end up (default 0).

    Returns
    -------
    dict mapping name -> CuPy array on *target_device*.

    """
    import cupy as cp  # noqa: PLC0415

    n_gpus = cp.cuda.runtime.getDeviceCount()
    n_arrays = len(named_arrays)
    n_workers = min(n_gpus, n_arrays)
    results: dict[str, object] = {}

    logger.info(
        "Uploading %d arrays to GPU using %d devices (of %d available).",
        n_arrays,
        n_workers,
        n_gpus,
    )

    def _upload_one(name: str, arr_np: np.ndarray, device_id: int) -> tuple[str, object]:
        with cp.cuda.Device(device_id):
            gpu_arr = cp.asarray(arr_np, dtype=dtype)
            if device_id != target_device:
                # A cross-device copy is not ordered with the work of either device: the
                # upload must finish before the copy, and the copy before gpu_arr is freed.
                cp.cuda.Device(device_id).synchronize()
                with cp.cuda.Device(target_device):
                    result = cp.array(gpu_arr)
                    cp.cuda.Device(target_device).synchronize()
                del gpu_arr
                cp.get_default_memory_pool().free_all_blocks()
                return name, result
            return name, gpu_arr

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(_upload_one, name, arr, i % n_gpus)
            for i, (name, arr) in enumerate(named_arrays)
        ]
        for future in as_completed(futures):
            name, result = future.result()
            results[name] = result

    return results


def _upload_or_convert_arrays(
    xp: object,
    dtype: np.dtype,
    named_arrays: list[tuple[str, np.ndarray]],
) -> dict[str, object]:
    """Upload arrays to GPU (multi-GPU if available) or convert with numpy/cupy.

    Returns dict mapping name -> array on the target backend.
    """
    if xp is np:
        return {
            name: np.atleast_2d(np.asarray(arr)).astype(dtype, copy=False)
            for name, arr in named_arrays
        }

    sample_arr = np.asarray(named_arrays[0][1])
    if sample_arr.ndim >= 3 and _check_cupy():
        import cupy as cp  # noqa: PLC0415

        n_gpus = cp.cuda.runtime.getDeviceCount()
        if n_gpus > 1 and peer_access_is_allowed_for_visible_gpus(
            n_devices=min(n_gpus, len(named_arrays)),
        ):
            np_arrays = [(name, np.atleast_2d(np.asarray(arr))) for name, arr in named_arrays]
            return _upload_arrays_multi_gpu(np_arrays, dtype)

    return {
        name: xp.atleast_2d(xp.asarray(arr)).astype(dtype, copy=False) for name, arr in named_arrays
    }


def lossless_value_of(parameter_name: str) -> float:
    """Return what a lossless voxel holds for one relaxation parameter.

    A stretching factor of 1 and a damping of 0 give a wavenumber of exactly
    omega over c.

    Parameters
    ----------
    parameter_name : str
        The name of the relaxation parameter.

    Returns
    -------
    float
        The value a lossless voxel holds.

    """
    return 1.0 if parameter_name.startswith("kappa") else 0.0


def _make_the_lossless_voxels_lossless(
    relaxation_param_dict: dict[str, NDArray[np.float64]],
    alpha_coeff: NDArray[np.float64] | float,
) -> None:
    """Write the lossless values wherever the attenuation coefficient is zero.

    Parameters
    ----------
    relaxation_param_dict : dict[str, NDArray[np.float64]]
        The parameters, changed in place.
    alpha_coeff : NDArray[np.float64] | float
        The attenuation coefficient of each voxel [dB/(MHz^y cm)].

    Returns
    -------
    None

    """
    if not relaxation_param_dict:
        return
    xp = np if np.ndim(alpha_coeff) == 0 else _array_module(alpha_coeff)
    coefficient = xp.asarray(alpha_coeff)
    if coefficient.ndim == 0:
        if float(coefficient) != 0.0:
            return
        for name, values in relaxation_param_dict.items():
            values[...] = lossless_value_of(name)
        return
    lossless = coefficient == 0
    if not bool(lossless.any()):
        return
    for name, values in relaxation_param_dict.items():
        values[lossless] = lossless_value_of(name)


def _resolve_lossless_marking(
    alpha_coeff: NDArray[np.float64] | float | None,
    lossless_coords: NDArray[np.int64] | None,
    xp: ModuleType,
    dtype: np.dtype,
) -> tuple[NDArray[np.float64] | float | None, NDArray[np.int64] | None]:
    """Return the stored `(alpha_coeff, lossless_coords)` pair.

    A scalar stays a scalar and coordinates stay coordinates, so neither costs a
    domain-sized array.
    """
    if lossless_coords is not None and np.ndim(alpha_coeff) > 0:
        message = (
            "lossless_coords and an array alpha_coeff both mark the lossless voxels, "
            "so give one or the other"
        )
        raise ValueError(message)
    if alpha_coeff is None:
        stored_coefficient = None
    elif np.ndim(alpha_coeff) == 0:
        stored_coefficient = float(alpha_coeff)
    else:
        stored_coefficient = xp.atleast_2d(xp.asarray(alpha_coeff)).astype(dtype, copy=False)
    stored_coords = None if lossless_coords is None else np.asarray(lossless_coords, dtype=np.int64)
    return stored_coefficient, stored_coords


def _resolve_air_cells(
    *,
    air_map: NDArray[np.int64] | None,
    air_coords: NDArray[np.int64] | None,
    air_reflection: NDArray[np.float64] | None,
    is_3d: bool,
) -> tuple[NDArray[np.int64], NDArray[np.float64] | None]:
    """Return the air cells as ``(n_air, ndim)`` coordinates and their reflection or None.

    Parameters
    ----------
    air_map : NDArray[np.int64] | None
        Binary map of the air cells.
    air_coords : NDArray[np.int64] | None
        Coordinates of the air cells, shape [n_air, ndim].
    air_reflection : NDArray[np.float64] | None
        Reflection strength of each cell of ``air_coords`` in (0, 1], or None for 1 everywhere.
    is_3d : bool
        Whether the grid is 3D.

    Returns
    -------
    tuple[NDArray[np.int64], NDArray[np.float64] | None]
        The coordinates and the reflection strengths, or None when none were given.

    Raises
    ------
    ValueError
        When air_map and air_coords are both given, air_reflection comes without
        air_coords, has another length, lies outside (0, 1] or is NaN, or lists a cell twice.

    """
    if air_coords is not None and air_map is not None:
        msg = "air_map and air_coords are mutually exclusive"
        raise ValueError(msg)
    if air_reflection is not None and air_coords is None:
        msg = "air_reflection needs air_coords; give the air cells as coordinates"
        raise ValueError(msg)
    if air_coords is not None:
        coords = np.atleast_2d(air_coords).astype(np.int64, copy=False)
    elif air_map is not None:
        coords = map_to_coords(np.atleast_2d(air_map))
    else:
        coords = np.empty((0, 3 if is_3d else 2), dtype=np.int64)
    if air_reflection is None:
        return coords, None
    reflection = np.asarray(air_reflection, dtype=np.float64)
    if reflection.shape != (len(coords),):
        msg = f"air_reflection must have shape [{len(coords)}], one value per air cell"
        raise ValueError(msg)
    if not ((reflection > 0.0) & (reflection <= 1.0)).all():
        msg = "every air_reflection must lie in (0, 1]; 1 is a fully reflecting air cell"
        raise ValueError(msg)
    if len(np.unique(coords, axis=0)) != len(coords):
        msg = "air_coords list a cell twice; give one air_reflection per cell"
        raise ValueError(msg)
    return coords, reflection


def split_air_cells_by_reflection(
    *, air_coords: NDArray[np.int64], air_reflection: NDArray[np.float64] | None
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Split the air cells into fully and partly reflecting cells.

    Parameters
    ----------
    air_coords : NDArray[np.int64]
        The air cells, shape [n_air, ndim].
    air_reflection : NDArray[np.float64] | None
        The reflection strength of each cell in (0, 1], or None when every cell reflects
        fully.

    Returns
    -------
    tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]
        The fully reflecting cells, the partly reflecting cells and the reflection strength
        of each partly reflecting cell, each in the order of ``air_coords``.

    """
    if air_reflection is None:
        return air_coords, air_coords[:0], np.empty(0, dtype=np.float64)
    partly = air_reflection < 1.0
    return air_coords[~partly], air_coords[partly], air_reflection[partly]


@dataclass
class MediumRelaxationMaps:
    """Medium class for Fullwave."""

    grid: Grid
    sound_speed: NDArray[np.float64]
    density: NDArray[np.float64]
    beta: NDArray[np.float64]
    air_coords: NDArray[np.int64]
    air_reflection: NDArray[np.float64] | None
    relaxation_param_dict: dict[str, NDArray[np.float64]]
    relaxation_param_dict_for_fw2: dict[str, NDArray[np.float64]]
    alpha_coeff: NDArray[np.float64] | float | None
    lossless_coords: NDArray[np.int64] | None
    use_regression: bool = False

    def __init__(
        self,
        grid: Grid,
        sound_speed: NDArray[np.float64],
        density: NDArray[np.float64],
        beta: NDArray[np.float64],
        relaxation_param_dict: dict[str, NDArray[np.float64]],
        *,
        alpha_coeff: NDArray[np.float64] | float | None = None,
        lossless_coords: NDArray[np.int64] | None = None,
        air_map: NDArray[np.int64] | None = None,
        air_coords: NDArray[np.int64] | None = None,
        air_reflection: NDArray[np.float64] | None = None,
        n_relaxation_mechanisms: int = ShippedDatabase.mechanisms,
        use_isotropic_relaxation: bool = True,
        n_jobs: int = -1,
        dtype: type = np.float64,
        use_gpu: bool = False,
        compute_coefficients: bool = True,
    ) -> None:
        """Medium class for Fullwave.

        Parameters
        ----------
        grid : Grid
            Grid instance.
        sound_speed : NDArray[np.float64]
            Sound speed in the medium [m/s].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        density : NDArray[np.float64]
            Density of the medium [kg/m^3].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        beta : NDArray[np.float64]
            nonlinearity [unitless].
            beta = 1 + B/A / 2
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        relaxation_param_dict: dict[str, NDArray[np.float64]]
            relaxation parameter map dict.
            key: kappa_x1, kappa_x2, d_x1_nu{i}, alpha_x1_nu{i}, d_x2_nu{i}, alpha_x2_nu{i}
            value.shape: [nx, ny] for 2D, [nx, ny, nz] for 3D for each value
            see Pinton, G. (2021) http://arxiv.org/abs/2106.11476 for more detail.
        alpha_coeff : float or NDArray[np.float64], optional
            Attenuation coefficient the relaxation parameters were built for
            [dB/(MHz^y cm)]. Marks a voxel lossless where it is exactly 0, which
            the relaxation maps alone cannot express because the lookup clips a
            smaller request to its minimum. Prefer a scalar, or lossless_coords.
            None leaves the zero-attenuation gate a no-op for this medium.
        lossless_coords : NDArray[np.int64], optional
            Coordinates of the voxels that carry no attenuation, shape
            [n_lossless, ndim], as air_coords does for air. Mutually exclusive
            with an array alpha_coeff.
        air_map: NDArray[np.int64], optional
            Binary matrix where the medium is air.
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
            Mutually exclusive with air_coords.
        air_coords: NDArray[np.int64], optional
            Coordinate array of air positions, shape [n_air, ndim].
            Mutually exclusive with air_map.
        air_reflection: NDArray[np.float64], optional
            Reflection strength of each cell of air_coords in (0, 1], shape [n_air]; the
            reflection coefficient is ``-air_reflection``. 1 is a fully reflecting air cell,
            and None, the default, makes every cell one. A value below 1 makes a partly
            reflecting cell (see ``fullwave.partial_reflection``). Needs air_coords.
        n_relaxation_mechanisms : int, optional
            Number of relaxation mechanisms, by default 2
        use_isotropic_relaxation : bool, optional
            Whether to use isotropic relaxation mechanisms for attenuation modeling
            to reduce memory usage while retaining accuracy.
            For 2D it will reduce the memory usage by approximately 15%.
            For 3D it will reduce the memory usage by approximately 25%.
            This option omits the anisotropic relaxation mechanisms to model the attenuation.
            We usually recommend using isotropic relaxation mechanisms
            unless the anisotropic attenuation is required for the simulation.
        n_jobs : int, optional
            Number of parallel jobs for relaxation parameter calculations.
        dtype : type, optional
            Data type for medium arrays. Default is np.float64.
            Use np.float32 to reduce Python-side memory usage by ~50%.
        use_gpu : bool, optional
            If True, use CuPy for GPU-accelerated computation (default is False).
            Requires CuPy to be installed. Falls back to CPU if CuPy is unavailable.
        compute_coefficients : bool, optional
            If True (the default), compute ``relaxation_param_dict_for_fw2``
            here. False leaves it empty for a caller that writes every entry
            itself, as the PML builder does.

        """
        check_functions.check_compatible_value(
            n_relaxation_mechanisms,
            [1, 2, 3, 4, 5, 6],
            "n_relaxation_mechanisms must be between 1 and 6. "
            "A count other than 2 needs the n_relax solver kernel, "
            "which reads the count from n_relax.dat.",
        )
        self.use_gpu = use_gpu
        self.xp: ModuleType = _get_array_module(use_gpu=use_gpu)
        if self.xp is not np:
            logger.info("MediumRelaxationMaps: using CuPy GPU backend")
        elif use_gpu:
            logger.warning(
                "MediumRelaxationMaps: use_gpu=True but CuPy is not available. "
                "Falling back to CPU (numpy)."
            )
        self.n_relaxation_mechanisms = n_relaxation_mechanisms
        self.dtype = np.dtype(dtype)
        xp = self.xp
        try:
            self.relaxation_param_dict = initialize_relaxation_param_dict(
                n_relaxation_mechanisms=n_relaxation_mechanisms,
            )
            self.grid = grid
            self.is_3d = grid.is_3d

            self.sound_speed = xp.atleast_2d(xp.asarray(sound_speed)).astype(self.dtype, copy=False)
            self.density = xp.atleast_2d(xp.asarray(density)).astype(self.dtype, copy=False)
            self.beta = xp.atleast_2d(xp.asarray(beta)).astype(self.dtype, copy=False)
            self.alpha_coeff, self.lossless_coords = _resolve_lossless_marking(
                alpha_coeff, lossless_coords, xp, self.dtype
            )
        except Exception:
            if xp is np:
                raise
            logger.warning("GPU OOM in MediumRelaxationMaps.__init__. Falling back to CPU (numpy).")
            _cleanup_gpu_arrays(self, ["sound_speed", "density", "beta"])
            if hasattr(self, "relaxation_param_dict"):
                del self.relaxation_param_dict
            import cupy as cp  # noqa: PLC0415

            cp.get_default_memory_pool().free_all_blocks()
            self.xp = np
            xp = np
            self.relaxation_param_dict = initialize_relaxation_param_dict(
                n_relaxation_mechanisms=n_relaxation_mechanisms,
            )
            self.grid = grid
            self.is_3d = grid.is_3d
            self.sound_speed = np.atleast_2d(np.asarray(sound_speed)).astype(self.dtype, copy=False)
            self.density = np.atleast_2d(np.asarray(density)).astype(self.dtype, copy=False)
            self.beta = np.atleast_2d(np.asarray(beta)).astype(self.dtype, copy=False)

        self.air_coords, self.air_reflection = _resolve_air_cells(
            air_map=air_map,
            air_coords=air_coords,
            air_reflection=air_reflection,
            is_3d=self.is_3d,
        )

        self.n_jobs = n_jobs

        self._update_relaxation_param_dict(
            relaxation_param_updates=relaxation_param_dict,
        )
        self.use_isotropic_relaxation = use_isotropic_relaxation
        self.relaxation_param_dict_for_fw2 = (
            self._calc_relaxation_param_dict_for_fw2(
                use_isotropic_relaxation=self.use_isotropic_relaxation,
            )
            if compute_coefficients
            else {}
        )
        self.check_fields()
        logger.debug("MediumRelaxationMaps instance created.")

    def build_coefficients(self) -> None:
        """Compute ``relaxation_param_dict_for_fw2`` if the constructor was told to skip it."""
        if not self.relaxation_param_dict_for_fw2:
            self.relaxation_param_dict_for_fw2 = self._calc_relaxation_param_dict_for_fw2(
                use_isotropic_relaxation=self.use_isotropic_relaxation,
            )

    def _update_relaxation_param_dict(
        self,
        relaxation_param_updates: dict[str, NDArray[np.float64]],
    ) -> None:
        self.check_relaxation_param_dict(
            relaxation_param_dict=relaxation_param_updates,
            contents_shape=self.sound_speed.shape,
            n_relaxation_mechanisms=self.n_relaxation_mechanisms,
        )

        logger.debug("Updating relaxation parameters")

        n_nu = self.n_relaxation_mechanisms
        kappa_x1 = relaxation_param_updates["kappa_x1"]
        kappa_x2 = relaxation_param_updates["kappa_x2"]

        # Work directly with lists of contiguous array references.
        # This eliminates the costly copies into non-contiguous stacked array slices.
        d_x1 = [relaxation_param_updates[f"d_x1_nu{i + 1}"] for i in range(n_nu)]
        a_x1 = [relaxation_param_updates[f"alpha_x1_nu{i + 1}"] for i in range(n_nu)]
        d_x2 = [relaxation_param_updates[f"d_x2_nu{i + 1}"] for i in range(n_nu)]
        a_x2 = [relaxation_param_updates[f"alpha_x2_nu{i + 1}"] for i in range(n_nu)]

        # Vectorized compare-and-swap sort by time constant (d/kappa + alpha).
        # O(n_nu^2) vectorized passes — each comparison and swap is a full
        # SIMD/cache-friendly pass over contiguous arrays.
        # x1 and x2 directions are independent, so run in parallel threads
        # (numpy/numexpr release the GIL during computation).
        xp = self.xp
        use_gpu = xp is not np

        def _sort_by_time_const_cpu(
            d_arrays: list[NDArray[np.float64]],
            a_arrays: list[NDArray[np.float64]],
            kappa: NDArray[np.float64],  # noqa: ARG001
        ) -> None:
            for i in range(n_nu):
                for j in range(i + 1, n_nu):
                    di, dj = d_arrays[i], d_arrays[j]
                    ai, aj = a_arrays[i], a_arrays[j]
                    swap = ne.evaluate("di / kappa + ai > dj / kappa + aj")
                    if not swap.any():
                        continue
                    d_arrays[i] = np.where(swap, dj, di)
                    d_arrays[j] = np.where(swap, di, dj)
                    a_arrays[i] = np.where(swap, aj, ai)
                    a_arrays[j] = np.where(swap, ai, aj)

        def _sort_by_time_const_gpu(
            d_arrays: list,
            a_arrays: list,
            kappa: NDArray[np.float64],
        ) -> None:
            kappa_gpu = xp.asarray(kappa)
            d_gpu = [xp.asarray(d) for d in d_arrays]
            a_gpu = [xp.asarray(a) for a in a_arrays]
            for i in range(n_nu):
                for j in range(i + 1, n_nu):
                    swap = d_gpu[i] / kappa_gpu + a_gpu[i] > d_gpu[j] / kappa_gpu + a_gpu[j]
                    d_gpu[i], d_gpu[j] = (
                        xp.where(swap, d_gpu[j], d_gpu[i]),
                        xp.where(swap, d_gpu[i], d_gpu[j]),
                    )
                    a_gpu[i], a_gpu[j] = (
                        xp.where(swap, a_gpu[j], a_gpu[i]),
                        xp.where(swap, a_gpu[i], a_gpu[j]),
                    )
            for i in range(n_nu):
                d_arrays[i] = d_gpu[i]
                a_arrays[i] = a_gpu[i]

        if use_gpu:
            _sort_by_time_const_gpu(d_x1, a_x1, kappa_x1)
            _sort_by_time_const_gpu(d_x2, a_x2, kappa_x2)
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_x1 = pool.submit(_sort_by_time_const_cpu, d_x1, a_x1, kappa_x1)
                fut_x2 = pool.submit(_sort_by_time_const_cpu, d_x2, a_x2, kappa_x2)
                fut_x1.result()
                fut_x2.result()

        # Write results into relaxation_param_dict
        param_dict = self.relaxation_param_dict
        param_dict["kappa_x1"] = xp.atleast_2d(xp.asarray(kappa_x1))
        param_dict["kappa_x2"] = xp.atleast_2d(xp.asarray(kappa_x2))

        for i in range(n_nu):
            nu = i + 1
            param_dict[f"d_x1_nu{nu}"] = xp.atleast_2d(xp.asarray(d_x1[i]))
            param_dict[f"alpha_x1_nu{nu}"] = xp.atleast_2d(xp.asarray(a_x1[i]))
            param_dict[f"d_x2_nu{nu}"] = xp.atleast_2d(xp.asarray(d_x2[i]))
            param_dict[f"alpha_x2_nu{nu}"] = xp.atleast_2d(xp.asarray(a_x2[i]))

        # Cache and check keys
        desired_key_set = getattr(
            self,
            "_relax_param_keys",
            None,
        )
        if desired_key_set is None:
            desired_key_set = set(
                initialize_relaxation_param_dict(
                    n_relaxation_mechanisms=self.n_relaxation_mechanisms,
                ).keys(),
            )
            self._relax_param_keys = desired_key_set

        key_set = set(param_dict.keys())
        if key_set != desired_key_set:
            error_msg = f"Unknown relaxation parameter keys: {key_set - desired_key_set}"
            raise ValueError(error_msg)

        logger.debug("Relaxation parameters updated.")

    def check_relaxation_param_dict(
        self,
        relaxation_param_dict: dict[str, NDArray[np.float64]],
        contents_shape: NDArray[np.int64] | tuple[int, ...],
        n_relaxation_mechanisms: int = ShippedDatabase.mechanisms,
    ) -> None:
        """Check if the relaxation parameter updates have valid keys and matching shapes.

        Raises
        ------
            ValueError: If the keys do not match the desired keys or
            if the shapes of the values do not match the domain shape.

        """
        desired_dict = initialize_relaxation_param_dict(
            n_relaxation_mechanisms=n_relaxation_mechanisms,
        )
        # key check
        key_set = set(relaxation_param_dict.keys())
        desired_key_set = set(desired_dict.keys())
        if key_set != desired_key_set:
            error_msg = f"Unknown relaxation parameter keys: {key_set - desired_key_set}"
            raise ValueError(error_msg)

        for value in relaxation_param_dict.values():
            if value.shape != contents_shape:
                error_msg = (
                    "Relaxation parameter map shape error: "
                    f"{value.shape} != {self.sound_speed.shape} (domain shape)"
                )
                raise ValueError(error_msg)

    def _to_numpy(self, arr: NDArray) -> NDArray:
        """Transfer array to CPU numpy. No-op if already numpy."""
        if self.xp is not np:
            return self.xp.asnumpy(arr)
        return arr

    @property
    def bulk_modulus(self) -> NDArray:
        """Return the bulk_modulus (stays on same device as source arrays)."""
        xp = self.xp
        return xp.multiply(self.sound_speed**2, self.density)

    @property
    def air_map(self) -> NDArray[np.int64]:
        """Returns the air map.

        it calculates the air map from the air coordinates to reduce the memory usage.
        """
        grid_shape = (
            (self.grid.nx, self.grid.ny, self.grid.nz)
            if self.is_3d
            else (self.grid.nx, self.grid.ny)
        )
        if self.air_coords.shape[0] == 0:
            return np.zeros(grid_shape, dtype=int)
        return coords_to_map(self.air_coords, grid_shape=grid_shape, is_3d=self.is_3d)

    @property
    def n_coords_zero(self) -> int:
        """Return the number of air coordinates.

        (alias for self.n_air)
        """
        return self.n_air

    @property
    def n_air(self) -> int:
        """Return the number of air coordinates."""
        return self.air_coords.shape[0]

    def _calc_a_and_b(
        self,
        dx: float | NDArray[np.float64],
        kappa_x: float | NDArray[np.float64],
        alpha_x: float | NDArray[np.float64],
        dt: float | NDArray[np.float64],
        output_dtype: np.dtype | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        xp = self.xp

        dx = xp.asarray(dx, dtype=xp.float64)
        kappa_x = xp.asarray(kappa_x, dtype=xp.float64)
        alpha_x = xp.asarray(alpha_x, dtype=xp.float64)
        dt = xp.asarray(dt, dtype=xp.float64)

        eps = xp.finfo(xp.float64).eps
        two_over_dt = 2.0 / dt

        if xp is np:
            rate = ne.evaluate("dx / kappa_x + alpha_x")
            total = ne.evaluate("two_over_dt + rate")
            b = ne.evaluate("(two_over_dt - rate) / total")
            a = ne.evaluate("-(dx / (kappa_x ** 2 + eps)) / total")
        else:
            rate = dx / kappa_x + alpha_x
            total = two_over_dt + rate
            b = (two_over_dt - rate) / total
            a = -(dx / (kappa_x**2 + eps)) / total

        if output_dtype is not None and output_dtype != xp.float64:
            a = a.astype(output_dtype, copy=False)
            b = b.astype(output_dtype, copy=False)

        return a, b

    @staticmethod
    def _calc_time_constants(
        dx: float | NDArray[np.float64],
        kappa: float | NDArray[np.float64],
        alpha: float | NDArray[np.float64],
        out: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        dx = np.asarray(dx, dtype=np.float64)
        kappa = np.asarray(kappa, dtype=np.float64)
        alpha = np.asarray(alpha, dtype=np.float64)

        if out is None:
            out = np.empty(np.broadcast(dx, kappa, alpha).shape, dtype=np.float64)

        np.divide(dx, kappa, out=out)  # out = dx/kappa
        np.add(out, alpha, out=out)  # out += alpha
        return out

    def _calculate_relaxation_coefficients(self) -> dict[str, NDArray[np.float64]]:
        """Calculate relaxation coefficients for all mechanisms.

        Returns
        -------
            dict[str, NDArray[np.float64]]: Dictionary with calculated coefficients.

        """
        relaxation_coefficients = {}
        relaxation_coefficients["kappa_x1"] = self.relaxation_param_dict["kappa_x1"]
        relaxation_coefficients["kappa_x2"] = self.relaxation_param_dict["kappa_x2"]

        for nu in range(1, self.n_relaxation_mechanisms + 1):
            (
                relaxation_coefficients[f"a_pml_x1_nu{nu}"],
                relaxation_coefficients[f"b_pml_x1_nu{nu}"],
            ) = self._calc_a_and_b(
                dx=self.relaxation_param_dict[f"d_x1_nu{nu}"],
                kappa_x=self.relaxation_param_dict["kappa_x1"],
                alpha_x=self.relaxation_param_dict[f"alpha_x1_nu{nu}"],
                dt=self.grid.dt,
                output_dtype=self.dtype,
            )
            (
                relaxation_coefficients[f"a_pml_x2_nu{nu}"],
                relaxation_coefficients[f"b_pml_x2_nu{nu}"],
            ) = self._calc_a_and_b(
                dx=self.relaxation_param_dict[f"d_x2_nu{nu}"],
                kappa_x=self.relaxation_param_dict["kappa_x2"],
                alpha_x=self.relaxation_param_dict[f"alpha_x2_nu{nu}"],
                dt=self.grid.dt,
                output_dtype=self.dtype,
            )
        return relaxation_coefficients

    def _calc_relaxation_param_dict_for_fw2(
        self,
        *,
        use_isotropic_relaxation: bool = True,
    ) -> dict[str, NDArray[np.float64]]:
        """Return the relaxation parameter dict for Fullwave2.

        Parameters
        ----------
        use_isotropic_relaxation : bool, optional
            Whether to use isotropic relaxation mechanisms for attenuation modeling
            to reduce memory usage while retaining accuracy.
            For 2D it will reduce the GPU memory usage by approximately 15%.
            For 3D it will reduce the GPU memory usage by approximately 30%
            and CPU memory usage by approximately 20%.
            This option omits the anisotropic relaxation mechanisms to model the attenuation.
            We usually recommend using isotropic relaxation mechanisms
            unless the anisotropic attenuation is required for the simulation.

        Returns
        -------
            dict[str, NDArray[np.float64]]: A dictionary with the calculated relaxation parameters
            formatted for Fullwave2.

        """
        logger.debug("Calculating relaxation parameters")
        if use_isotropic_relaxation:
            rename_dict = {
                "kappa_x": "kappa_x2",
                "kappa_u": "kappa_x1",
            }
            for nu in range(1, self.n_relaxation_mechanisms + 1):
                rename_dict[f"a_pml_u{nu}"] = f"a_pml_x1_nu{nu}"
                rename_dict[f"b_pml_u{nu}"] = f"b_pml_x1_nu{nu}"
                rename_dict[f"a_pml_x{nu}"] = f"a_pml_x2_nu{nu}"
                rename_dict[f"b_pml_x{nu}"] = f"b_pml_x2_nu{nu}"

            relaxation_coefficients = self._calculate_relaxation_coefficients()
            out_dict = {}
            for new_key, key in rename_dict.items():
                out_dict[new_key] = relaxation_coefficients[key]
            return out_dict

        rename_dict = {
            "kappa_x": "kappa_x2",
            "kappa_y": "kappa_x2",
            "kappa_u": "kappa_x1",
            "kappa_w": "kappa_x1",
        }
        if self.is_3d:
            rename_dict["kappa_z"] = "kappa_x2"
            rename_dict["kappa_v"] = "kappa_x1"
        for nu in range(1, self.n_relaxation_mechanisms + 1):
            rename_dict[f"a_pml_u{nu}"] = f"a_pml_x1_nu{nu}"
            rename_dict[f"b_pml_u{nu}"] = f"b_pml_x1_nu{nu}"
            rename_dict[f"a_pml_w{nu}"] = f"a_pml_x1_nu{nu}"
            rename_dict[f"b_pml_w{nu}"] = f"b_pml_x1_nu{nu}"
            if self.is_3d:
                rename_dict[f"a_pml_v{nu}"] = f"a_pml_x1_nu{nu}"
                rename_dict[f"b_pml_v{nu}"] = f"b_pml_x1_nu{nu}"

            rename_dict[f"a_pml_x{nu}"] = f"a_pml_x2_nu{nu}"
            rename_dict[f"b_pml_x{nu}"] = f"b_pml_x2_nu{nu}"
            rename_dict[f"a_pml_y{nu}"] = f"a_pml_x2_nu{nu}"
            rename_dict[f"b_pml_y{nu}"] = f"b_pml_x2_nu{nu}"
            if self.is_3d:
                rename_dict[f"a_pml_z{nu}"] = f"a_pml_x2_nu{nu}"
                rename_dict[f"b_pml_z{nu}"] = f"b_pml_x2_nu{nu}"

        relaxation_coefficients = self._calculate_relaxation_coefficients()

        # extend it to x and y directions and rename the keys to Fullwave2 format
        out_dict = {}
        for new_key, key in rename_dict.items():
            out_dict[new_key] = relaxation_coefficients[key]
        logger.debug("Relaxation parameters calculated.")
        return out_dict

    def check_fields(self) -> None:
        """Check if the fields have the correct shape."""
        grid_shape = (
            (self.grid.nx, self.grid.ny, self.grid.nz)
            if self.is_3d
            else (self.grid.nx, self.grid.ny)
        )

        def _error_msg(
            field: NDArray[np.float64 | np.int64],
            grid_shape: NDArray[np.int64] | tuple[int, ...],
        ) -> str:
            return f"map shape error: {field.shape} != {grid_shape}"

        assert self.sound_speed.shape == grid_shape, _error_msg(self.sound_speed, grid_shape)
        assert self.density.shape == grid_shape, _error_msg(self.density, grid_shape)
        assert self.beta.shape == grid_shape, _error_msg(self.beta, grid_shape)
        for value in self.relaxation_param_dict.values():
            assert value.shape == grid_shape, _error_msg(value, grid_shape)

    def plot(
        self,
        export_path: Path | str | None = Path("./temp/temp.png"),
        *,
        show: bool = False,
        dpi: int = 300,
        plot_fw2_params: bool = False,
    ) -> None:
        """Plot the medium fields using matplotlib."""
        if self.is_3d:
            error_msg = "3D plotting is not implemented yet."
            raise NotImplementedError(error_msg)

        _np = self._to_numpy
        if plot_fw2_params:
            target_map_dict: OrderedDict = OrderedDict(
                [
                    ("Sound speed", _np(self.sound_speed)),
                    ("Density", _np(self.density)),
                    ("Beta", _np(self.beta)),
                    ("Air map", self.air_map),
                ],
            )
            for key in self.relaxation_param_dict_for_fw2:
                target_map_dict[key] = _np(self.relaxation_param_dict_for_fw2[key])
        else:
            relaxation_param_dict_keys = initialize_relaxation_param_dict(
                n_relaxation_mechanisms=self.n_relaxation_mechanisms,
            ).keys()

            target_map_dict: OrderedDict = OrderedDict(
                [
                    ("Sound speed", _np(self.sound_speed)),
                    ("Density", _np(self.density)),
                    ("Beta", _np(self.beta)),
                    ("Air map", self.air_map),
                ],
            )
            for key in relaxation_param_dict_keys:
                target_map_dict[key] = _np(self.relaxation_param_dict[key])

        num_plots = len(target_map_dict)
        # calculate subplot shape to make a square
        n_rows = int(np.sqrt(num_plots)) + 1
        n_cols = int(np.ceil(num_plots / n_rows))
        # adjust the fig size
        fig_size = (n_cols * 5, n_rows * 5)

        plt.close("all")
        _, axes = plt.subplots(n_rows, n_cols, figsize=fig_size)

        for ax, (title, map_data) in zip(
            axes.flatten(),
            target_map_dict.items(),
            strict=False,
        ):
            plot_utils.plot_array_on_ax(
                ax,
                map_data,
                title=title,
                **plot_utils.mm_axes_kwargs(self.grid),
            )
        plt.tight_layout()

        if export_path is not None:
            export_path = Path(export_path)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(export_path, dpi=dpi)
        if show:
            plt.show()
        plt.close("all")

    def print_info(self) -> None:
        """Print grid information."""
        print(str(self))

    def summary(self) -> None:
        """Alias for print_info."""
        self.print_info()

    def __str__(self) -> str:
        """Return a string representation of the Medium.

        Returns
        -------
        str
            A string summarizing the Medium properties.

        """
        xp = self.xp
        return (
            f"Relaxation Medium:\n"
            f"  Grid: {self.grid}\n"
            "\n"
            f"  Sound speed: min {float(xp.min(self.sound_speed)):.2f} m/s, "
            f"max {float(xp.max(self.sound_speed)):.2f} m/s\n"
            f"  Density: min {float(xp.min(self.density)):.2f} kg/m^3, "
            f"max {float(xp.max(self.density)):.2f} kg/m^3\n"
            f"  Beta: min {float(xp.min(self.beta)):.2f}, max {float(xp.max(self.beta)):.2f}\n"
            f"  Number of air coordinates: {self.n_air}\n"
            f"  Number of relaxation mechanisms: {self.n_relaxation_mechanisms}\n"
            f"  Relaxation parameters:\n"
        ) + "".join(
            [
                f"    {key}: min {float(xp.min(value)):.4e}, max {float(xp.max(value)):.4e}\n"
                for key, value in self.relaxation_param_dict.items()
            ],
        )

    def __repr__(self) -> str:
        """Return a detailed string representation of the Medium.

        Returns
        -------
        str
            A detailed string representation of the Medium instance.

        """
        return str(self)

    def build(self) -> MediumRelaxationMaps:
        """Build the MediumRelaxationMaps instance.

        It returns self for compatibility with Solver class.

        We can pass the MediumRelaxationMaps instance
        directly to Solver instead of Medium.

        We can pass the relaxation_param_dict directly to the simulation
        bypassing the Medium.build() step.

        Returns
        -------
        MediumRelaxationMaps

        """
        return self


@dataclass
class MediumExponentialAttenuation:
    """Medium class for Fullwave with exponential attenuation."""

    grid: Grid
    sound_speed: NDArray[np.float64]
    density: NDArray[np.float64]
    alpha_exp: NDArray[np.float64]
    beta: NDArray[np.float64]
    air_coords: NDArray[np.int64]
    air_reflection: NDArray[np.float64] | None

    def __init__(
        self,
        grid: Grid,
        sound_speed: NDArray[np.float64],
        density: NDArray[np.float64],
        alpha_exp: NDArray[np.float64],
        beta: NDArray[np.float64],
        *,
        air_map: NDArray[np.int64] | None = None,
        air_coords: NDArray[np.int64] | None = None,
        air_reflection: NDArray[np.float64] | None = None,
        dtype: type = np.float64,
        use_gpu: bool = False,
    ) -> None:
        """Medium class for Fullwave.

        Parameters
        ----------
        grid: Grid
            Grid instance.
        sound_speed : NDArray[np.float64]
            Sound speed in the medium [m/s].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        density : NDArray[np.float64]
            Density of the medium [kg/m^3].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        alpha_exp : NDArray[np.float64]
            Exponential attenuation coefficient converted from alpha coeff.
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        beta : NDArray[np.float64]
            nonlinearity [unitless].
            beta = 1 + B/A / 2
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        air_map: NDArray[np.int64], optional
            Binary matrix where the medium is air.
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
            Mutually exclusive with air_coords.
        air_coords: NDArray[np.int64], optional
            Coordinate array of air positions, shape [n_air, ndim].
            Mutually exclusive with air_map.
        air_reflection: NDArray[np.float64], optional
            Reflection strength of each cell of air_coords in (0, 1], shape [n_air]; the
            reflection coefficient is ``-air_reflection``. 1 is a fully reflecting air cell,
            and None, the default, makes every cell one. A value below 1 makes a partly
            reflecting cell (see ``fullwave.partial_reflection``). Needs air_coords.
        dtype : type, optional
            Data type for medium arrays. Default is np.float64.
            Use np.float32 to reduce Python-side memory usage by ~50%.
        use_gpu : bool, optional
            If True, use CuPy for GPU-accelerated computation (default is False).
            Requires CuPy to be installed. Falls back to CPU if CuPy is unavailable.

        """
        check_functions.check_instance(grid, Grid)
        self.use_gpu = use_gpu
        self.xp: ModuleType = _get_array_module(use_gpu=use_gpu)
        if self.xp is not np:
            logger.info("MediumExponentialAttenuation: using CuPy GPU backend")
        elif use_gpu:
            logger.warning(
                "MediumExponentialAttenuation: use_gpu=True but CuPy is not available. "
                "Falling back to CPU (numpy)."
            )
        self.grid = grid
        self.is_3d = grid.is_3d
        self.dtype = np.dtype(dtype)

        xp = self.xp
        attr_names = ["sound_speed", "density", "alpha_exp", "beta"]
        named_inputs = [
            ("sound_speed", sound_speed),
            ("density", density),
            ("alpha_exp", alpha_exp),
            ("beta", beta),
        ]
        try:
            gpu_arrays = _upload_or_convert_arrays(xp, self.dtype, named_inputs)
            for name in attr_names:
                setattr(self, name, gpu_arrays[name])
        except Exception:
            if xp is np:
                raise
            logger.warning(
                "GPU OOM in MediumExponentialAttenuation.__init__. Falling back to CPU (numpy)."
            )
            _cleanup_gpu_arrays(self, attr_names)
            self.xp = np
            gpu_arrays = _upload_or_convert_arrays(np, self.dtype, named_inputs)
            for name in attr_names:
                setattr(self, name, gpu_arrays[name])

        self.air_coords, self.air_reflection = _resolve_air_cells(
            air_map=air_map,
            air_coords=air_coords,
            air_reflection=air_reflection,
            is_3d=self.is_3d,
        )

        self.check_fields()

    def check_fields(self) -> None:
        """Check if the fields have the correct shape."""
        grid_shape: tuple[int, ...]
        if self.is_3d:
            grid_shape = (self.grid.nx, self.grid.ny, self.grid.nz)
        else:
            grid_shape = (self.grid.nx, self.grid.ny)

        def _error_msg(
            field: NDArray[np.float64 | np.int64],
            grid_shape: NDArray[np.int64] | tuple[int, ...],
        ) -> str:
            return f"map shape error: {field.shape} != {grid_shape}"

        assert self.sound_speed.shape == grid_shape, _error_msg(self.sound_speed, grid_shape)
        assert self.density.shape == grid_shape, _error_msg(self.density, grid_shape)
        assert self.alpha_exp.shape == grid_shape, _error_msg(self.alpha_exp, grid_shape)
        assert self.beta.shape == grid_shape, _error_msg(self.beta, grid_shape)

    def _to_numpy(self, arr: NDArray) -> NDArray:
        """Transfer array to CPU numpy. No-op if already numpy."""
        if self.xp is not np:
            return self.xp.asnumpy(arr)
        return arr

    @property
    def air_map(self) -> NDArray[np.int64]:
        """Returns the air map.

        it calculates the air map from the air coordinates to reduce the memory usage.
        """
        grid_shape = (
            (self.grid.nx, self.grid.ny, self.grid.nz)
            if self.is_3d
            else (self.grid.nx, self.grid.ny)
        )
        if self.air_coords.shape[0] == 0:
            return np.zeros(grid_shape, dtype=int)
        return coords_to_map(self.air_coords, grid_shape=grid_shape, is_3d=self.is_3d)

    @property
    def bulk_modulus(self) -> NDArray:
        """Return the bulk_modulus (stays on same device as source arrays)."""
        xp = self.xp
        return xp.multiply(self.sound_speed**2, self.density)

    @property
    def n_coords_zero(self) -> int:
        """Return the number of air coordinates.

        (alias for self.n_air)
        """
        return self.n_air

    @property
    def n_air(self) -> int:
        """Return the number of air coordinates."""
        return self.air_coords.shape[0]

    def plot(
        self,
        export_path: Path | str | None = Path("./temp/temp.png"),
        *,
        show: bool = False,
        cmap: str = "turbo",
        dpi: int = 300,
    ) -> None:
        """Plot the medium fields using matplotlib."""
        if self.is_3d:
            error_msg = "3D plotting is not implemented yet."
            raise NotImplementedError(error_msg)
        plt.close("all")
        _, axes = plt.subplots(2, 3, figsize=(15, 10))

        for ax, map_data, title in zip(
            axes.flatten(),
            [
                self.sound_speed,
                self.density,
                self.alpha_exp,
                self.beta,
                self.air_map,
            ],
            ["Sound speed", "Density", "Alpha exp", "Beta", "Air map"],
            strict=False,
        ):
            plot_utils.plot_array_on_ax(
                ax,
                map_data,
                title=title,
                cmap=cmap,
                **plot_utils.mm_axes_kwargs(self.grid),
            )
        plt.tight_layout()

        if export_path is not None:
            plt.savefig(export_path, dpi=dpi)
        if show:
            plt.show()
        plt.close("all")

    def print_info(self) -> None:
        """Print grid information."""
        print(str(self))

    def summary(self) -> None:
        """Alias for print_info."""
        self.print_info()

    def __str__(self) -> str:
        """Return a string representation of the Medium.

        Returns
        -------
        str
            A string summarizing the Medium properties.

        """
        return (
            f"Relaxation Medium:\n"
            f"  Grid: {self.grid}\n"
            "\n"
            f"  Sound speed: min {np.min(self.sound_speed):.2f} m/s, "
            f"max {np.max(self.sound_speed):.2f} m/s\n"
            f"  Density: min {np.min(self.density):.2f} kg/m^3, "
            f"max {np.max(self.density):.2f} kg/m^3\n"
            f"  Beta: min {np.min(self.beta):.2f}, max {np.max(self.beta):.2f}\n"
            f"  Number of air coordinates: {self.n_air}\n"
            f"  Exponential attenuation coefficient: min {np.min(self.alpha_exp):.2f}, "
            f"max {np.max(self.alpha_exp):.2f}\n"
        )

    def __repr__(self) -> str:
        """Return a detailed string representation of the Medium.

        Returns
        -------
        str
            A detailed string representation of the Medium instance.

        """
        return str(self)


@dataclass
class Medium:
    """Medium class for Fullwave."""

    grid: Grid
    sound_speed: NDArray[np.float64]
    density: NDArray[np.float64]
    alpha_coeff: NDArray[np.float64]
    alpha_power: NDArray[np.float64]
    beta: NDArray[np.float64]
    air_coords: NDArray[np.int64]
    air_reflection: NDArray[np.float64] | None
    attenuation_builder: str = "lookup"

    def __init__(
        self,
        grid: Grid,
        sound_speed: NDArray[np.float64],
        density: NDArray[np.float64],
        alpha_coeff: NDArray[np.float64],
        alpha_power: NDArray[np.float64],
        beta: NDArray[np.float64],
        *,
        air_map: NDArray[np.int64] | None = None,
        air_coords: NDArray[np.int64] | None = None,
        air_reflection: NDArray[np.float64] | None = None,
        path_relaxation_parameters_database: Path = ShippedDatabase.table,
        path_invalid_cells: Path | None = None,
        n_relaxation_mechanisms: int = ShippedDatabase.mechanisms,
        attenuation_builder: str = "lookup",
        use_isotropic_relaxation: bool = True,
        sound_speed_transfer: bool = True,
        band_scale: float = 1.0,
        scale_to_requested_alpha_coeff: bool = False,
        n_jobs: int = -1,
        dtype: type = np.float64,
        use_gpu: bool = False,
    ) -> None:
        """Medium class for Fullwave.

        Parameters
        ----------
        grid: Grid
            Grid instance.
        sound_speed : NDArray[np.float64]
            Sound speed in the medium [m/s].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        density : NDArray[np.float64]
            Density of the medium [kg/m^3].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        alpha_coeff : NDArray[np.float64]
            Attenuation coefficient [dB/cm/MHz^gamma].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        alpha_power : NDArray[np.float64]
            Attenuation power [unitless].
            gamma in the attenuation coefficient (power law)
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        beta : NDArray[np.float64]
            nonlinearity [unitless].
            beta = 1 + B/A / 2
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
        air_map: NDArray[np.int64], optional
            Binary matrix where the medium is air.
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D
            Mutually exclusive with air_coords.
        air_coords: NDArray[np.int64], optional
            Coordinate array of air positions, shape [n_air, ndim].
            Mutually exclusive with air_map.
        air_reflection: NDArray[np.float64], optional
            Reflection strength of each cell of air_coords in (0, 1], shape [n_air]; the
            reflection coefficient is ``-air_reflection``. 1 is a fully reflecting air cell,
            and None, the default, makes every cell one. A value below 1 makes a partly
            reflecting cell (see ``fullwave.partial_reflection``). Needs air_coords.
        path_relaxation_parameters_database : Path, optional
            Path to the relaxation parameters database.
        path_invalid_cells : Path, optional
            Path to the JSON record an evaluation wrote, which names every
            invalid cell of the table and why it is invalid. Without it, the
            record ``<table stem>_invalid_cells.json`` beside the table is read
            where it exists. A voxel on a ``not_fitted`` cell uses the nearest
            fitted exponent of the same row, and a voxel on another invalid cell
            uses that cell and warns.
        n_relaxation_mechanisms : int, optional
            Number of relaxation mechanisms, by default 4
        attenuation_builder : str, optional
            Attenuation builder method, by default "lookup".
            Options are "lookup", "interpolation", and "regression".
        use_isotropic_relaxation : bool, optional
            Whether to use isotropic relaxation mechanisms for attenuation modeling
            to reduce memory usage while retaining accuracy.
            For 2D it will reduce the memory usage by approximately 15%.
            For 3D it will reduce the memory usage by approximately 25%.
            This option omits the anisotropic relaxation mechanisms to model the attenuation.
            We usually recommend using isotropic relaxation mechanisms
            unless the anisotropic attenuation is required for the simulation.
        sound_speed_transfer : bool, optional
            Correct the looked-up relaxation parameters for the medium's sound
            speed. The table was calibrated at 1540 m/s, where this is the
            identity. Elsewhere the uncorrected attenuation is wrong by
            1540/c, reaching 9.1% at a fat sound speed of 1412 m/s. Set False
            to reproduce a result produced before this existed.
        band_scale : float, optional
            Transfer the calibration to a frequency band scaled by this factor,
            so 0.1 moves the usable band from 1-20 MHz to 0.1-2 MHz. Give it
            explicitly rather than deriving it from the transmit frequency,
            which needs no transfer while it lies inside the calibrated band.
            A value other than 1.0 also moves the sound speed the built medium
            carries, by up to 0.5%, because the transfer re-anchors the
            Kramers-Kronig phase velocity. ``sound_speed`` is then the speed the
            medium carries at the calibration reference frequency of 5 MHz, and
            ``MediumRelaxationMaps.sound_speed`` reports the base speed that
            gives it. See ``band_scaled_sound_speed``.
        scale_to_requested_alpha_coeff : bool, optional
            Give the specified attenuation coefficient rather than the
            coefficient of the cell used. The coefficient axis holds
            0.0022, then 0.01 to 1.00 in steps of 0.01, then 1.1 to 2.0 in
            steps of 0.1, then 3 to 20 in steps of 1, so a specified value
            between two nodes maps to the node above and a value past either
            end maps to the last node. Above 1.0 the table fits only some
            exponents, so a cell it does not fit maps to the fitted exponent
            nearest to it in the same coefficient row. The lookup logs a warning
            that names each specified value and the cell used. Setting this True
            scales the relaxation departure by the shortfall instead. It matters
            most under a band transfer, which multiplies the specified
            coefficient by a factor and often carries it off the axis. False,
            the default, reproduces every result produced before this existed.
        n_jobs : int, optional
            Number of parallel jobs for relaxation parameter calculation.
            Default is -1, which uses all available CPUs.
        dtype : type, optional
            Data type for medium arrays. Default is np.float64.
            Use np.float32 to reduce Python-side memory usage by ~50%.
            The CUDA solver reads all data as float32, so float32 storage
            avoids redundant conversion copies.
        use_gpu : bool, optional
            If True, use CuPy for GPU-accelerated computation (default is False).
            Requires CuPy to be installed. Falls back to CPU if CuPy is unavailable.

        """
        check_functions.check_compatible_value(
            n_relaxation_mechanisms,
            [1, 2, 3, 4, 5, 6],
            "n_relaxation_mechanisms must be between 1 and 6. "
            "A count other than 2 needs the n_relax solver kernel, "
            "which reads the count from n_relax.dat.",
        )
        check_functions.check_instance(grid, Grid)
        check_functions.check_path_exists(path_relaxation_parameters_database)
        self.use_gpu = use_gpu
        self.xp: ModuleType = _get_array_module(use_gpu=use_gpu)
        if self.xp is not np:
            logger.info("Medium: using CuPy GPU backend")
        elif use_gpu:
            logger.warning(
                "Medium: use_gpu=True but CuPy is not available. Falling back to CPU (numpy)."
            )
        self.grid = grid
        self.is_3d = grid.is_3d
        self.dtype = np.dtype(dtype)

        xp = self.xp
        attr_names = ["sound_speed", "density", "alpha_coeff", "alpha_power", "beta"]
        named_inputs = [
            ("sound_speed", sound_speed),
            ("density", density),
            ("alpha_coeff", alpha_coeff),
            ("alpha_power", alpha_power),
            ("beta", beta),
        ]
        try:
            gpu_arrays = _upload_or_convert_arrays(xp, self.dtype, named_inputs)
            for name in attr_names:
                setattr(self, name, gpu_arrays[name])
        except Exception:
            if xp is np:
                raise
            logger.warning("GPU OOM in Medium.__init__. Falling back to CPU (numpy).")
            _cleanup_gpu_arrays(self, attr_names)
            self.xp = np
            gpu_arrays = _upload_or_convert_arrays(np, self.dtype, named_inputs)
            for name in attr_names:
                setattr(self, name, gpu_arrays[name])

        self.air_coords, self.air_reflection = _resolve_air_cells(
            air_map=air_map,
            air_coords=air_coords,
            air_reflection=air_reflection,
            is_3d=self.is_3d,
        )

        self.path_relaxation_parameters_database = path_relaxation_parameters_database
        self.path_invalid_cells = path_invalid_cells
        self.n_relaxation_mechanisms = n_relaxation_mechanisms
        self.use_isotropic_relaxation = use_isotropic_relaxation

        self.attenuation_builder = attenuation_builder
        self.sound_speed_transfer = sound_speed_transfer
        self.band_scale = band_scale
        self.scale_to_requested_alpha_coeff = scale_to_requested_alpha_coeff
        self.n_jobs = n_jobs
        self.check_fields()
        logger.debug("Medium instance created.")

    def check_fields(self) -> None:
        """Check if the fields have the correct shape."""
        grid_shape: tuple[int, ...]
        if self.is_3d:
            grid_shape = (self.grid.nx, self.grid.ny, self.grid.nz)
        else:
            grid_shape = (self.grid.nx, self.grid.ny)

        def _error_msg(
            field: NDArray[np.float64 | np.int64],
            grid_shape: NDArray[np.int64] | tuple[int, ...],
        ) -> str:
            return f"map shape error: {field.shape} != {grid_shape}"

        assert self.sound_speed.shape == grid_shape, _error_msg(self.sound_speed, grid_shape)
        assert self.density.shape == grid_shape, _error_msg(self.density, grid_shape)
        assert self.alpha_coeff.shape == grid_shape, _error_msg(self.alpha_coeff, grid_shape)
        assert self.alpha_power.shape == grid_shape, _error_msg(self.alpha_power, grid_shape)
        assert self.beta.shape == grid_shape, _error_msg(self.beta, grid_shape)
        logger.debug("All medium fields have correct shapes.")

    @property
    def air_map(self) -> NDArray[np.int64]:
        """Returns the air map.

        it calculates the air map from the air coordinates to reduce the memory usage.
        """
        grid_shape = (
            (self.grid.nx, self.grid.ny, self.grid.nz)
            if self.is_3d
            else (self.grid.nx, self.grid.ny)
        )
        if self.air_coords.shape[0] == 0:
            return np.zeros(grid_shape, dtype=int)
        return coords_to_map(self.air_coords, grid_shape=grid_shape, is_3d=self.is_3d)

    def _to_numpy(self, arr: NDArray) -> NDArray:
        """Transfer array to CPU numpy. No-op if already numpy."""
        if self.xp is not np:
            return self.xp.asnumpy(arr)
        return arr

    @property
    def bulk_modulus(self) -> NDArray:
        """Return the bulk_modulus (stays on same device as source arrays)."""
        xp = self.xp
        return xp.multiply(self.sound_speed**2, self.density)

    @property
    def n_coords_zero(self) -> int:
        """Return the number of air coordinates.

        (alias for self.n_air)
        """
        return self.n_air

    @property
    def n_air(self) -> int:
        """Return the number of air coordinates."""
        return self.air_coords.shape[0]

    def plot(
        self,
        export_path: Path | str | None = Path("./temp/temp.png"),
        *,
        show: bool = False,
        cmap: str = "turbo",
        figsize: tuple = (20, 6),
        fontsize_title: int = 20,
        dpi: int = 300,
    ) -> None:
        """Plot the medium fields using matplotlib."""
        _np = self._to_numpy
        if self.is_3d:
            plt.close("all")
            _, axes = plt.subplots(2, 6, figsize=figsize)
            # plot the x-y axis and x-z axis slices
            for ax, map_data, title in zip(
                axes.flatten(),
                [
                    _np(self.sound_speed[:, :, self.grid.nz // 2]),
                    _np(self.sound_speed[:, self.grid.ny // 2, :]),
                    _np(self.density[:, :, self.grid.nz // 2]),
                    _np(self.density[:, self.grid.ny // 2, :]),
                    _np(self.alpha_coeff[:, :, self.grid.nz // 2]),
                    _np(self.alpha_coeff[:, self.grid.ny // 2, :]),
                    _np(self.alpha_power[:, :, self.grid.nz // 2]),
                    _np(self.alpha_power[:, self.grid.ny // 2, :]),
                    _np(self.beta[:, :, self.grid.nz // 2]),
                    _np(self.beta[:, self.grid.ny // 2, :]),
                    self.air_map[:, :, self.grid.nz // 2],
                    self.air_map[:, self.grid.ny // 2, :],
                ],
                [
                    "Sound speed (x-y slice)",
                    "Sound speed (x-z slice)",
                    "Density (x-y slice)",
                    "Density (x-z slice)",
                    "Alpha coeff (x-y slice)",
                    "Alpha coeff (x-z slice)",
                    "Alpha power (x-y slice)",
                    "Alpha power (x-z slice)",
                    "Beta (x-y slice)",
                    "Beta (x-z slice)",
                    "Air map (x-y slice)",
                    "Air map (x-z slice)",
                ],
                strict=False,
            ):
                plot_utils.plot_array_on_ax(
                    ax,
                    map_data,
                    title=title,
                    cmap=cmap,
                )
            plt.tight_layout()
            if export_path is not None:
                plt.savefig(export_path, dpi=dpi)
            if show:
                plt.show()
            plt.close("all")
        else:
            plt.close("all")
            _, axes = plt.subplots(2, 3, figsize=(15, 10))

            for ax, map_data, title in zip(
                axes.flatten(),
                [
                    _np(self.sound_speed),
                    _np(self.density),
                    _np(self.alpha_coeff),
                    _np(self.alpha_power),
                    _np(self.beta),
                    self.air_map,
                ],
                [
                    (
                        "Sound speed\n"
                        r"$c$"
                    ),
                    (
                        "Density\n"
                        r"$\rho$"
                    ),
                    (
                        "Alpha coefficient\n"
                        r"$\alpha_0$"
                    ),
                    (
                        "Power law exponent\n"
                        r"$\gamma$"
                    ),
                    (
                        "Nonlinearity\n"
                        r"$\beta=1+\frac{B}{2A}$"
                    ),
                    "Air map",
                ],
                strict=False,
            ):
                plot_utils.plot_array_on_ax(
                    ax,
                    map_data,
                    title=title,
                    cmap=cmap,
                    **plot_utils.mm_axes_kwargs(self.grid),
                )
                ax.title.set_fontsize(fontsize_title)
            plt.tight_layout()

            if export_path is not None:
                plt.savefig(export_path, dpi=dpi)
            if show:
                plt.show()
            plt.close("all")

    # ---

    def _relaxation_parameters_of(
        self,
        sound_speed: NDArray[np.float64],
        alpha_coeff: NDArray[np.float64],
        alpha_power: NDArray[np.float64],
    ) -> dict[str, NDArray[np.float64]]:
        """Look up the relaxation parameters of the given maps.

        Parameters
        ----------
        sound_speed : NDArray[np.float64]
            The band scaled sound speed the parameters are built at [m/s].
        alpha_coeff : NDArray[np.float64]
            Attenuation coefficient [dB/cm/MHz^y].
        alpha_power : NDArray[np.float64]
            Attenuation power [-].

        Returns
        -------
        dict[str, NDArray[np.float64]]
            One entry for each relaxation parameter, of the shape given.

        Raises
        ------
        ValueError
            If the attenuation builder is not the lookup.

        """
        if self.attenuation_builder != "lookup":
            error_msg = (
                f"Unknown attenuation_builder: {self.attenuation_builder}. "
                'Only "lookup" is supported currently.'
            )
            raise ValueError(error_msg)
        relaxation_param_dict = generate_relaxation_params(
            n_relaxation_mechanisms=self.n_relaxation_mechanisms,
            alpha_coeff=alpha_coeff,
            alpha_power=alpha_power,
            path_database=self.path_relaxation_parameters_database,
            path_invalid_cells=self.path_invalid_cells,
            band_scale=self.band_scale,
            sound_speed=sound_speed if self.sound_speed_transfer else None,
            scale_to_requested_alpha_coeff=self.scale_to_requested_alpha_coeff,
        )
        _make_the_lossless_voxels_lossless(relaxation_param_dict, alpha_coeff)
        if self.dtype != np.float64:
            relaxation_param_dict = {
                key: value.astype(self.dtype, copy=False)
                for key, value in relaxation_param_dict.items()
            }
        return relaxation_param_dict

    def _exponent_used(
        self,
        alpha_coeff: NDArray[np.float64],
        alpha_power: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the exponent of the cell each voxel uses, which sets the band anchor."""
        if self.band_scale == 1.0:
            return alpha_power
        return RelaxationParametersGenerator(
            n_relaxation_mechanisms=self.n_relaxation_mechanisms,
            path_database=self.path_relaxation_parameters_database,
            path_invalid_cells=self.path_invalid_cells,
        )._exponent_used(alpha_coeff, alpha_power, band_scale=self.band_scale)

    def relaxation_parameters_at(
        self,
        coords: NDArray[np.int64],
    ) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
        """Return the relaxation parameters and the sound speed at the given positions.

        Parameters
        ----------
        coords : NDArray[np.int64]
            Positions, shape [n_positions, ndim].

        Returns
        -------
        tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]
            One value for each relaxation parameter at each position, and the
            band scaled sound speed at each position [m/s].

        """
        index = tuple(np.asarray(coords).T)
        alpha_coeff = self._to_numpy(self.alpha_coeff[index])
        alpha_power = self._to_numpy(self.alpha_power[index])
        sound_speed = band_scaled_sound_speed(
            self._to_numpy(self.sound_speed[index]),
            alpha_coeff,
            self._exponent_used(alpha_coeff, alpha_power),
            self.band_scale,
        )
        parameters = self._relaxation_parameters_of(sound_speed, alpha_coeff, alpha_power)
        return parameters, sound_speed

    def build(self, *, compute_coefficients: bool = True) -> MediumRelaxationMaps:
        """Retrieve the relaxation parameters from alpha and power maps.

        it uses the relaxation parameters look up table
        to generate the relaxation parameters.

        Parameters
        ----------
        compute_coefficients : bool, optional
            Passed to `MediumRelaxationMaps`. False skips the solver
            coefficients, which a caller that extends the maps first does not use.

        Returns
        -------
            MediumRelaxationMaps: An instance of MediumRelaxationMaps
            built from the retrieved relaxation parameters.

        Raises
        ------
            ValueError: If an unknown attenuation_builder is specified.

        """
        logger.debug("Building MediumRelaxationMaps from alpha and power maps.")
        sound_speed = band_scaled_sound_speed(
            self.sound_speed,
            self.alpha_coeff,
            self._exponent_used(self.alpha_coeff, self.alpha_power),
            self.band_scale,
        )
        relaxation_param_dict = self._relaxation_parameters_of(
            sound_speed,
            self.alpha_coeff,
            self.alpha_power,
        )
        # Convert relaxation params to GPU if needed (MediumRelaxationMaps will
        # call xp.asarray on them in __init__)
        return MediumRelaxationMaps(
            grid=self.grid,
            sound_speed=sound_speed,
            density=self.density,
            beta=self.beta,
            relaxation_param_dict=relaxation_param_dict,
            alpha_coeff=self.alpha_coeff,
            air_coords=self.air_coords,
            air_reflection=self.air_reflection,
            n_relaxation_mechanisms=self.n_relaxation_mechanisms,
            use_isotropic_relaxation=self.use_isotropic_relaxation,
            n_jobs=self.n_jobs,
            dtype=self.dtype,
            use_gpu=self.use_gpu,
            compute_coefficients=compute_coefficients,
        )

    def _db_mhz_cm_to_a_exp(
        self,
        alpha_coeff: np.ndarray,
    ) -> np.ndarray:
        """Convert alpha in [dB/cm/MHz] to a_exp for Fullwave.

        Parameters
        ----------
        alpha_coeff : np.ndarray
            Attenuation coefficient [dB/cm/MHz].
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D

        Returns
        -------
        np.ndarray
            a_exp for Fullwave.
            shape: [nx, ny] for 2D, [nx, ny, nz] for 3D

        """
        # Scalars
        np_factor = -10.0 * np.log10(np.exp(-1.0))  # scalar
        f0 = self.grid.omega / (2.0 * np.pi * 1e6)  # scalar
        att_factor_dt = -self.grid.dt * 0.5 * f0 * self.grid.c0 / (1e-2 * np_factor)

        xp = self.xp
        if xp is not np:
            # alpha_coeff may already be a CuPy array; asarray is a no-op in that case
            alpha_gpu = xp.asarray(alpha_coeff)
            return xp.exp(att_factor_dt * alpha_gpu)
        return ne.evaluate("exp(att * a)", local_dict={"a": alpha_coeff, "att": att_factor_dt})

    def build_exponential(self) -> MediumExponentialAttenuation:
        """Build MediumExponentialAttenuation from alpha and power maps.

        Returns
        -------
            MediumExponentialAttenuation: An instance of MediumExponentialAttenuation
            built from the alpha and power maps.

        """
        logger.debug("Building MediumExponentialAttenuation from alpha and power maps.")
        alpha_exp = self._db_mhz_cm_to_a_exp(
            self.alpha_coeff,
        )
        return MediumExponentialAttenuation(
            grid=self.grid,
            sound_speed=self.sound_speed,
            density=self.density,
            alpha_exp=alpha_exp,
            beta=self.beta,
            air_coords=self.air_coords,
            air_reflection=self.air_reflection,
            dtype=self.dtype,
            use_gpu=self.use_gpu,
        )

    def print_info(self) -> None:
        """Print grid information."""
        print(str(self))

    def summary(self) -> None:
        """Alias for print_info."""
        self.print_info()

    def __str__(self) -> str:
        """Return a string representation of the Medium.

        Returns
        -------
        str
            A string summarizing the Medium properties.

        """
        xp = self.xp
        return (
            f"Medium: \n"
            f"  Grid: {self.grid}\n"
            "\n"
            f"  Sound speed: min={float(xp.min(self.sound_speed)):.2f}, "
            f"max={float(xp.max(self.sound_speed)):.2f}\n"
            f"  Density: min={float(xp.min(self.density)):.2f}, "
            f"max={float(xp.max(self.density)):.2f}\n"
            f"  Alpha coeff: min={float(xp.min(self.alpha_coeff)):.2f}, "
            f"max={float(xp.max(self.alpha_coeff)):.2f}\n"
            f"  Alpha power: min={float(xp.min(self.alpha_power)):.2f}, "
            f"max={float(xp.max(self.alpha_power)):.2f}\n"
            f"  Beta: min={float(xp.min(self.beta)):.2f}, max={float(xp.max(self.beta)):.2f}\n"
            f"  Number of air coords: {self.n_air}\n"
            f"  Attenuation builder: {self.attenuation_builder}\n"
        )

    def __repr__(self) -> str:
        """Return a detailed string representation of the Medium.

        Returns
        -------
        str
            A detailed string representation of the Medium instance.

        """
        return str(self)
