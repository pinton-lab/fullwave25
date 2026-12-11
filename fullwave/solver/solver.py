"""solver module."""

import contextlib
import copy
import logging
import os
import time
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

import fullwave
from fullwave.solver.input_file_writer import InputFileWriter
from fullwave.solver.launcher import Launcher
from fullwave.solver.pml_builder import PMLBuilder, PMLBuilderExponentialAttenuation
from fullwave.solver.source_type import (
    HARD_RELEASED_AFTER,
    SOURCE_TYPES,
    as_additive_source,
    is_hard_held,
    is_soft,
    kerf_refusal,
)
from fullwave.ultra import attenuation_parameters as power_law_attenuation
from fullwave.ultra import backend, binary, factory
from fullwave.utils import (
    check_functions,
    run_directory_in_memory,
)
from fullwave.utils.gpu_memory import (
    free_gpu_memory_bytes,
    members_that_fit,
    release_gpu_memory_pools,
)
from fullwave.utils.signal_filter import apply_filter

from .binary_manager import ensure_binary
from .binary_markers import (
    KERF_MARKER,
    binary_has_marker,
    check_binary_holds_kerf,
    check_binary_holds_partial_cells,
    check_binary_holds_source,
)
from .binary_version import check_binary_version
from .cuda_utils import get_cuda_architecture, retrieve_cuda_version
from .utils import load_dat_data

logger = logging.getLogger("__main__." + __name__)

# The default largest number of transmits in one batch simulation. In a 2D L7-4 abdomen test
# (2489 x 1136 cells) the time per transmit stopped falling at 16 to 32 transmits and rose above
# that, so a larger run only costs memory.
DEFAULT_MAX_MEMBERS_PER_RUN = 32

# The smallest points per wavelength (ppw) the relaxation attenuation model is validated for.
MIN_VALIDATED_PPW_RELAXATION = 8


def _has_partly_reflecting_air(*, medium: fullwave.Medium) -> bool:
    """Return whether an air cell of ``medium`` has an air_reflection below 1."""
    reflection = medium.air_reflection
    return reflection is not None and bool((reflection < 1.0).any())


def _split_evenly(members: list, largest: int) -> list[list]:
    """Split the transmits into the fewest runs of at most ``largest``, of nearly equal size.

    Parameters
    ----------
    members : list
        The transmits, in order.
    largest : int
        The largest number of transmits in one run.

    Returns
    -------
    list[list]
        The runs, in order. Their sizes differ by at most one, the larger ones first.

    """
    n_runs = -(-len(members) // largest)
    base, extra = divmod(len(members), n_runs)
    runs, first = [], 0
    for index in range(n_runs):
        size = base + (1 if index < extra else 0)
        runs.append(members[first : first + size])
        first += size
    return runs


COMPATIBLE_CUDA_ARCHITECTURES = [
    "sm_50",  # Maxwell: GTX 750, GTX 750 Ti
    "sm_52",  # Maxwell: GTX 980, GTX 970
    "sm_60",  # Pascal: Tesla P100
    "sm_61",  # Pascal: GTX 10*0
    "sm_70",  # Volta: V100, GTX 1180
    "sm_75",  # Turing: RTX 20*0
    "sm_80",  # Ampere: A100
    "sm_86",  # Ampere: RTX 3080, RTX 3090, etc
    "sm_89",  # Ada: RTX 4090, L40, RTX6000
    "sm_90",  # Hopper: H100, H200
    "sm_100",  # Blackwell: RTX 50 series
    "sm_101",  # Blackwell: RTX 50 series
    "sm_103",  # Blackwell
    "sm_120",  # Blackwell: RTX 50 series
    "sm_121",  # Blackwell: RTX 50 series
]

VERIFIED_CUDA_ARCHITECTURES = [
    "sm_80",  # Ampere: A100
    "sm_86",  # Ampere: RTX 3080, RTX 3090, etc
    "sm_89",  # Ada: RTX 4090, L40, RTX6000
    "sm_120",  # Blackwell: RTX 50 series
    "sm_75",  # Turing: RTX 20*0, T4
    "sm_90",  # Hopper: H100, H200
]


VERIFIED_CUDA_VERSIONS = [
    12.4,
    12.9,
]

COMPATIBLE_CUDA_VERSIONS_ARCHITECTURES_set = {
    (11.8, "sm_50"),
    (11.8, "sm_52"),
    (11.8, "sm_60"),
    (11.8, "sm_61"),
    (11.8, "sm_70"),
    (11.8, "sm_75"),
    (11.8, "sm_80"),
    (11.8, "sm_86"),
    (11.8, "sm_89"),
    (11.8, "sm_90"),
    # ---
    (12.4, "sm_50"),
    (12.4, "sm_52"),
    (12.4, "sm_60"),
    (12.4, "sm_61"),
    (12.4, "sm_70"),
    (12.4, "sm_75"),
    (12.4, "sm_80"),
    (12.4, "sm_86"),
    (12.4, "sm_89"),
    (12.4, "sm_90"),
    # ---
    (12.9, "sm_50"),
    (12.9, "sm_52"),
    (12.9, "sm_60"),
    (12.9, "sm_61"),
    (12.9, "sm_70"),
    (12.9, "sm_75"),
    (12.9, "sm_80"),
    (12.9, "sm_86"),
    (12.9, "sm_89"),
    (12.9, "sm_90"),
    (12.9, "sm_100"),
    (12.9, "sm_101"),
    (12.9, "sm_103"),
    (12.9, "sm_120"),
    (12.9, "sm_121"),
    # ---
    (13.0, "sm_75"),
    (13.0, "sm_80"),
    (13.0, "sm_86"),
    (13.0, "sm_89"),
    (13.0, "sm_90"),
    (13.0, "sm_100"),
    (13.0, "sm_103"),
    (13.0, "sm_120"),
    (13.0, "sm_121"),
}


def _make_cuda_arch_option(*, use_gpu: bool = True) -> str:
    cuda_archtecture_dict = get_cuda_architecture()[0]  # Get the first device's architecture
    arch_option = (
        "sm_"
        + str(cuda_archtecture_dict["compute_capability"][0])
        + str(cuda_archtecture_dict["compute_capability"][1])
    )

    if use_gpu and arch_option not in COMPATIBLE_CUDA_ARCHITECTURES:
        error_msg = (
            f"CUDA architecture {arch_option} is not compatible. "
            f"Please use one of the following architectures: "
            f"{COMPATIBLE_CUDA_ARCHITECTURES}"
        )
        logger.error(error_msg)
        raise ValueError(error_msg)
    if use_gpu and arch_option not in VERIFIED_CUDA_ARCHITECTURES:
        warning_msg = (
            f"Warning: CUDA architecture {arch_option} is not verified. "
            f"The simulation may work, but it has not been tested extensively. \n"
            f"Verified architectures are: {VERIFIED_CUDA_ARCHITECTURES}. \n"
        )
        logger.warning(warning_msg)
    return arch_option


def _make_cuda_version_option(*, cuda_arch: str, use_gpu: bool = True) -> tuple[str, float]:
    """Return the CUDA tag of the binary to run on this driver and architecture.

    The driver reports the newest CUDA version it supports, and it also runs a binary
    built with an older CUDA version. The choice is therefore the newest CUDA version
    with a build for the architecture that is not newer than the driver. Where no such
    build exists, the choice is the oldest build of the driver's CUDA major version,
    which runs through CUDA minor version compatibility. A Blackwell GPU on a CUDA 12.8
    driver takes this path, because its first build is CUDA 12.9.

    Parameters
    ----------
    cuda_arch : str
        The architecture option of the first GPU, such as "sm_90".
    use_gpu : bool, optional
        Whether the simulation runs on the GPU. Without it, the driver version is
        returned unchecked.

    Returns
    -------
    tuple[str, float]
        The tag the binary name ends with, such as "cuda129", and its CUDA version.

    Raises
    ------
    ValueError
        If the driver version cannot be read, or the architecture has no build as
        old as the driver and none of the driver's CUDA major version.

    """
    cuda_version: float = retrieve_cuda_version()
    if use_gpu and cuda_version == -1:
        error_msg = (
            "Could not retrieve CUDA version. "
            "Please ensure that the CUDA toolkit is properly installed."
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    if use_gpu:
        built_versions = sorted(
            version
            for version, arch in COMPATIBLE_CUDA_VERSIONS_ARCHITECTURES_set
            if arch == cuda_arch
        )
        older_versions = [version for version in built_versions if version <= cuda_version]
        same_major_versions = [
            version for version in built_versions if int(version) == int(cuda_version)
        ]
        if older_versions:
            closest_version = older_versions[-1]
        elif same_major_versions:
            closest_version = same_major_versions[0]
        else:
            error_msg = (
                f"No binary for architecture {cuda_arch} runs on a driver that supports "
                f"CUDA {cuda_version}. The binaries for this architecture are built with "
                f"CUDA {built_versions}. Please update the NVIDIA driver."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        if closest_version != cuda_version:
            message = (
                f"Warning: CUDA version {cuda_version} of the driver has no binary for "
                f"architecture {cuda_arch}. "
                f"Using the closest compatible version {closest_version} instead."
            )
            if closest_version > cuda_version:
                message += " It runs through CUDA minor version compatibility."
            logger.warning(message)
            cuda_version = closest_version

    if use_gpu and cuda_version not in VERIFIED_CUDA_VERSIONS:
        warning_msg = (
            f"Warning: CUDA version {cuda_version} is not in the verified versions: "
            f"{VERIFIED_CUDA_VERSIONS}. The simulation may not run correctly."
        )
        logger.warning(warning_msg)

    return ("cuda" + str(cuda_version).replace(".", ""), cuda_version)


def _check_compatible_set(cuda_version: float, cuda_arch: str) -> bool:
    return (cuda_version, cuda_arch) in COMPATIBLE_CUDA_VERSIONS_ARCHITECTURES_set


def _relaxation_binary_path(
    *,
    dimension: str,
    cuda_version_option: str,
    isotropic_str: str = "",
    batch_str: str = "",
) -> Path:
    """Return where the relaxation solver binary sits.

    One binary serves every mechanism count, because the kernel reads the count
    from ``n_relax.dat`` at run time rather than from its own name.

    Parameters
    ----------
    dimension : str
        Either "2d" or "3d".
    cuda_version_option : str
        The CUDA tag the binary name ends with, such as "cuda124".
    isotropic_str : str, optional
        The anisotropy tag the name carries, empty for the isotropic solver.
    batch_str : str, optional
        "_batch" for the binary that runs several transmits in one simulation,
        empty otherwise.

    Returns
    -------
    Path
        The bundled path of the binary, which may not exist.

    """
    root = Path(__file__).parent / "bins" / "gpu" / dimension
    model = f"n_relax{isotropic_str}_multi_gpu{batch_str}"
    return root / f"fullwave2_{dimension}_{model}_{cuda_version_option}"


def _batch_suffix(*, batch: bool, is_3d: bool, use_gpu: bool) -> str:
    """Return the tag that the name of a batch binary carries, or "" for other binaries.

    Parameters
    ----------
    batch : bool
        Whether the binary runs several transmits in one simulation.
    is_3d : bool
        Whether the simulation is 3D.
    use_gpu : bool
        Whether the simulation runs on GPUs.

    Returns
    -------
    str
        "_batch" or "".

    Raises
    ------
    NotImplementedError
        For a batch binary of a 3D or CPU simulation, which does not exist.

    """
    if not batch:
        return ""
    if is_3d or not use_gpu:
        error_msg = "The batch binaries support 2D GPU simulations only."
        logger.error(error_msg)
        raise NotImplementedError(error_msg)
    return "_batch"


def _retrieve_fullwave_simulation_path(
    *,
    use_gpu: bool = True,
    is_3d: bool = False,
    use_exponential_attenuation: bool = False,
    use_isotropic_relaxation: bool = True,
    batch: bool = False,
) -> Path:
    arch_option = _make_cuda_arch_option(use_gpu=use_gpu)
    cuda_version_option, cuda_version = _make_cuda_version_option(
        use_gpu=use_gpu,
        cuda_arch=arch_option,
    )
    if use_isotropic_relaxation is False:
        error_msg = (
            "Currently, only isotropic relaxation is supported. "
            "Please set use_isotropic_relaxation to True for the simulation."
        )
        raise NotImplementedError(error_msg)

    # isotropic_str = "_isotropic" if use_isotropic_relaxation else ""
    isotropic_str = ""
    batch_str = _batch_suffix(batch=batch, is_3d=is_3d, use_gpu=use_gpu)

    if use_gpu and not _check_compatible_set(
        cuda_version=cuda_version,
        cuda_arch=arch_option,
    ):
        error_msg = f"No binary is built with CUDA {cuda_version} for architecture {arch_option}."
        logger.error(error_msg)
        raise ValueError(error_msg)
    if use_exponential_attenuation:
        if is_3d and use_gpu:
            path_fullwave_simulation_bin = (
                Path(__file__).parent
                / "bins"
                / "exponential_attenuation"
                / "gpu"
                / "3d"
                / f"fullwave2_3d_exponential_attenuation_multi_gpu_{cuda_version_option}"
            )
        elif not is_3d and use_gpu:
            path_fullwave_simulation_bin = (
                Path(__file__).parent
                / "bins"
                / "exponential_attenuation"
                / "gpu"
                / "2d"
                / f"fullwave2_2d_exponential_attenuation_multi_gpu{batch_str}_{cuda_version_option}"
            )
        else:
            error_msg = (
                "Currently, exponential attenuation model is only supported in GPU mode. "
                "Please use GPU mode for exponential attenuation simulations."
            )
            logger.error(error_msg)
            raise NotImplementedError(error_msg)
    elif is_3d:
        if use_gpu:
            path_fullwave_simulation_bin = _relaxation_binary_path(
                dimension="3d",
                cuda_version_option=cuda_version_option,
                isotropic_str=isotropic_str,
            )
        else:
            path_fullwave_simulation_bin = (
                Path(__file__).parent / "bins" / "cpu" / "3d" / "fullwave2_3d_2_relax_multi_cpu"
            )
            error_msg = (
                "Currently, 3D simulation is not supported in CPU mode. "
                "Please use GPU mode for 3D simulations."
            )
            logger.error(error_msg)
            raise NotImplementedError(error_msg)
    else:  # noqa: PLR5501
        if use_gpu:
            path_fullwave_simulation_bin = _relaxation_binary_path(
                dimension="2d",
                cuda_version_option=cuda_version_option,
                isotropic_str=isotropic_str,
                batch_str=batch_str,
            )
        else:
            path_fullwave_simulation_bin = (
                Path(__file__).parent / "bins" / "cpu" / "2d" / "fullwave2_2d_2_relax_multi_cpu"
            )
            error_msg = (
                "Currently, 2D simulation is not supported in CPU mode. "
                "Please use GPU mode for 3D simulations."
            )
            logger.error(error_msg)
            raise NotImplementedError(error_msg)
    return path_fullwave_simulation_bin


class Solver:
    """Solver for fullwave simulation tasks.

    The Solver class manages the setup, input validation, and execution of a fullwave simulation.
    It configures the simulation environment based on the provided
    grid, medium, source, sensor, or transducer,
    generates the required input files, and runs the simulation executable.
    """

    #: The experimental fullwave2-ultra backend; set only by ``use_ultra=True``.
    ultra = None

    def __init__(  # noqa: PLR0912
        self,
        work_dir: Path,
        grid: fullwave.Grid,
        medium: fullwave.Medium,
        source: fullwave.Source | None = None,
        sensor: fullwave.Sensor | None = None,
        *,
        transducer: fullwave.Transducer | None = None,
        path_fullwave_simulation_bin: Path | None = None,
        use_pml: bool = True,
        m_spatial_order: int = 8,
        pml_layer_thickness_px: int | None = None,
        n_transition_layer: int | None = None,
        exponential_attenuation_pml_thickness_px: int | None = None,
        run_on_memory: bool | None = None,
        use_gpu: bool = True,
        use_exponential_attenuation: bool = False,
        use_isotropic_relaxation: bool = True,
        cuda_device_id: str | int | list | None = None,
        save_gpu_memory: bool = False,
        verify_gpu: bool = True,
        use_gpu_pml: bool = False,
        pml_alpha_entrance: float | None = None,
        source_type: str | None = None,
        write_maps_the_solver_does_not_read: bool = False,
        use_ultra: bool = False,
        ultra_sponge_thickness_px: int | None = None,
        ultra_attenuation_parameters: str | Path | None = None,
        ultra_unlimited_materials: bool = False,
    ) -> None:
        """Initialize a Solver instance for the fullwave simulation.

        This initializer sets up the simulation
        by assigning the provided grid, medium, source, sensor, and
        transducer (if provided).
        It validates input consistency, generates necessary working directories,
        and prepares the input generator and simulation launcher.

        Parameters
        ----------
        work_dir : (Path)
            Directory to store simulation data and temporary files.
        grid : (fullwave.Grid)
            Instance representing the simulation computational grid.
        medium : (fullwave.MediumRelaxationMaps)
            Instance representing the physical medium where simulations occur.
        source : (fullwave.Source, optional)
            Source defining the simulation input. Optional if a transducer is given.
        sensor : (fullwave.Sensor, optional)
            Sensor defining the simulation output. Optional if a transducer is given.
        transducer : (fullwave.Transducer, optional)
            Transducer instance combining source and sensor information.
            Must not be provided together with source or sensor.
        path_fullwave_simulation_bin : (Path, optional):
            Path to the fullwave simulation binary executable.
            Defaults to a binary in the 'bins' directory relative to this file.
        use_pml : (bool, optional)
            Flag indicating whether to use Perfectly Matched Layer (PML) boundaries.
            Defaults to True.
        m_spatial_order : int, optional
            fullwave simulation's spatial order (default is 8).
            It depends on the fullwave simulation binary version.
            Fullwave simulation has 2M th order spatial accuracy and fourth order accuracy in time.
            see Pinton, G. (2021) http://arxiv.org/abs/2106.11476 for more detail.
        pml_layer_thickness_px : int, optional
            Width of the margin between the interior and the grid edge, in grid
            points. For the relaxation model the default is 4 wavelengths.
            For the exponential attenuation model the default is the depth of
            whichever absorber is in use, so no cell of the margin is idle.
        n_transition_layer : int, optional
            Number of transition layers (default is 3 ppw).
        exponential_attenuation_pml_thickness_px : int, optional
            Thickness of the C-PML absorbing layer in grid points.
            The C-PML belongs to the exponential attenuation model, so this
            argument is refused when ``use_exponential_attenuation`` is False.
            The relaxation model absorbs with its own two stage layer, which
            ``pml_layer_thickness_px`` sizes.
            None, the default, gives 2 wavelengths.
            0 turns the layer off and tapers ``alpha_exp`` in the margin instead,
            which is what every release before this one did.
        run_on_memory : bool, optional
            Flag indicating whether to run the simulation in memory.
            Defaults to True, which keeps the input files and the recorded
            field off the disk. A run writes several arrays of the whole grid
            and reads back one array for each recorded step, and none of that
            needs to survive the run, because ``run`` returns the field.
            If True, a temporary directory is created in memory.
            it uses the /run/user/{uid} directory if available.
            the maximum size depends on the system configuration.
            if needed, increase the size of /run/user/{uid} using the following website:
            https://wiki.archlinux.org/title/Profile-sync-daemon#Allocate_more_memory_to_accommodate_profiles_in_/run/user/xxxx
            It falls back to the disk when no such directory is available.
            None, the default, means memory, and it steps aside for a static
            map, which needs the files on a disk. An explicit True refuses a
            static map rather than stepping aside. Set it to False to keep the
            simulation directory.
        use_gpu : bool, optional
            Whether to use GPU for the simulation.
            Currently, only GPU version is supported.
            Defaults to True.
            In the future support the simulation will be run on multi-core CPU version if False.
        use_exponential_attenuation : bool, optional
            Whether to use exponential attenuation model.
            Defaults to False. If True, the simulation will use exponential attenuation.
            Exponential attenuation is memory efficient and faster
            than the relaxation mechanism model at the cost of attenuation accuracy.
            The exponential attenuation model does not use relaxation mechanisms
            and does not supports frequency power law attenuation.
        use_isotropic_relaxation : bool, optional
            Whether to use isotropic relaxation mechanisms for attenuation modeling
            to reduce memory usage while retaining accuracy.
            For 2D it will reduce the GPU memory usage by approximately 15%.
            For 3D it will reduce the GPU memory usage by approximately 30%
            and CPU memory usage by approximately 20%.
            This option omits the anisotropic relaxation mechanisms to model the attenuation.
            We usually recommend using isotropic relaxation mechanisms
            unless the anisotropic attenuation is required for the simulation.
        cuda_device_id : str | int | list | None, optional
            The CUDA device ID(s) to use for the simulation.
            Defaults to None. If None, the default device ID "0" will be used.
            for multiple GPUs, provide a list of device IDs.
            example 1: [0, 1] for using GPU 0 and GPU 1. or "0,1" as a string.
            example 2: 2 for using GPU 2 or "2" as a string.
            As in CuPy and PyTorch, the IDs count within ``CUDA_VISIBLE_DEVICES``
            when it is set: with ``CUDA_VISIBLE_DEVICES=2,3``, [0, 1] uses GPUs 2 and 3.
        save_gpu_memory : bool, optional
            Whether to save GPU memory by using ICMAT_MEMORY_SAVING flag in the simulation.
        use_gpu_pml : bool, optional
            Whether to use CuPy for GPU-accelerated PML computation (default is False).
            Requires CuPy to be installed. Falls back to CPU if CuPy is unavailable.
            This accelerates the PML array padding and transition computations
            using the GPU, which is especially beneficial for large 3D grids.
            The simulation does not load initial conditions into GPU memory and
            it loads the slice of the wavefield needed for the current time step
            from CPU memory at each time step.
            Defaults to False. If True, it may significantly reduce GPU memory usage,
            but it may also increase the simulation time
            due to the overhead of data transfer between CPU and GPU
            depending on the hardware and the simulation settings.
            useful in 3D simulations with large grid sizes
            where GPU memory is a limiting factor.
        verify_gpu : bool, optional
            Whether to verify that the specified CUDA devices exist on the system.
            Defaults to True. Set to False when generating input files only
            (``generate_input_only=True``) on a machine that may not have
            the target GPUs available.
        write_maps_the_solver_does_not_read : bool, optional
            Whether to write the momentum operator maps the n-relaxation solver
            never reads, which are kappax and, above the first mechanism, apmlx
            and bpmlx. False, the default, skips them and saves one map plus two
            for each mechanism above the first, which is 7 of 18 maps at 4
            mechanisms. The record they are replaced by is
            impedance_constraint.dat, and the writer always writes it on the
            relaxation path. Set it to True for a solver binary that predates
            that record. Such a binary stops with an error on kappax.dat rather
            than returning a wrong answer.
        source_type : str | None, optional
            How the source drives the field. None, the default, takes the type of the
            ``transducer`` when one is given, and "hard_released_after" otherwise. A
            value that differs from the transducer's type raises ValueError.
            "hard_released_after" assigns the source pressure while the drive signal
            plays, then lets the source cells evolve freely. "hard" assigns it for the
            whole run, so the cells stay at zero pressure after the signal ends.
            "soft" adds the signal to the field. ``use_ultra`` follows the same three values.
        use_ultra : bool, optional
            Experimental. Run a user-supplied fullwave2-ultra binary (not shipped; pass it
            as ``path_fullwave_simulation_bin`` or set ``FW2U_BATCH_BIN``): ``bench_2d_batch``
            for a 2D grid, ``bench_3d_opt`` for a 3D grid.
            The backend runs the exponential attenuation model (frequency-independent:
            the same attenuation at every frequency). A source with ``p0_additive`` and
            ``source_type="soft"`` are added to the pressure through the binary's additive
            channel, which needs a binary that reads ``ncoords_add.dat`` (and ``icmat_add.dat``
            on a 3D grid). Options that only tune the native solver are ignored with a
            warning; the README lists them.
            Other unsupported options raise ``UltraUnsupportedError``.
        ultra_sponge_thickness_px : int, optional
            Width of the absorbing sponge of the ``use_ultra`` backend, in cells.
            None, the default, gives 6 wavelengths in 2D and 4 wavelengths in 3D.
            Used only with ``use_ultra=True``.
        ultra_attenuation_parameters : str | Path, optional
            Power-law attenuation for the ``use_ultra`` backend. Give "centered", "author",
            or the path of a parameter file. Needs ``use_ultra=True`` and
            ``use_exponential_attenuation=False``.
        ultra_unlimited_materials : bool, optional
            If True, allow any number of distinct materials (uses more GPU memory). Needs
            ``ultra_attenuation_parameters``.

        Raises
        ------
        ValueError:
            If neither a source nor a transducer is provided,
            if neither a sensor nor a transducer is provided,
            or if both source and transducer (or sensor
            and transducer) are defined simultaneously.

        """
        source_type = self._resolve_source_type(source_type=source_type, transducer=transducer)
        self._drops_transducer_kerf = False
        self.ultra = None
        power_law_attenuation.check_unlimited_materials(
            unlimited_materials=ultra_unlimited_materials,
            parameters=ultra_attenuation_parameters,
            use_ultra=use_ultra,
        )
        if ultra_attenuation_parameters is not None:
            request = power_law_attenuation.check_request(
                parameters=ultra_attenuation_parameters,
                use_ultra=use_ultra,
                use_exponential_attenuation=use_exponential_attenuation,
                binary=path_fullwave_simulation_bin,
                is_3d=grid.is_3d,
                unlimited_materials=ultra_unlimited_materials,
            )
            ultra_attenuation_parameters = request.parameter_file
            path_fullwave_simulation_bin = request.binary
        if use_ultra:
            self._init_ultra(
                attenuation_parameters=ultra_attenuation_parameters,
                unlimited_materials=ultra_unlimited_materials,
                work_dir=work_dir,
                grid=grid,
                medium=medium,
                source=source,
                sensor=sensor,
                transducer=transducer,
                path_fullwave_simulation_bin=path_fullwave_simulation_bin,
                run_on_memory=run_on_memory,
                cuda_device_id=cuda_device_id,
                verify_gpu=verify_gpu,
                nbdy=ultra_sponge_thickness_px,
                options={
                    "use_pml": use_pml,
                    "m_spatial_order": m_spatial_order,
                    "use_gpu": use_gpu,
                    "source_type": source_type,
                    "use_exponential_attenuation": use_exponential_attenuation,
                    "native_only_options": {
                        "pml_layer_thickness_px": pml_layer_thickness_px,
                        "n_transition_layer": n_transition_layer,
                        "pml_alpha_entrance": pml_alpha_entrance,
                        "exponential_attenuation_pml_thickness_px": (
                            exponential_attenuation_pml_thickness_px
                        ),
                        "use_gpu_pml": use_gpu_pml,
                        "save_gpu_memory": save_gpu_memory,
                        "write_maps_the_solver_does_not_read": (
                            write_maps_the_solver_does_not_read
                        ),
                        "use_isotropic_relaxation": use_isotropic_relaxation,
                    },
                },
            )
            return
        if ultra_sponge_thickness_px is not None:
            backend.warn_sponge_without_ultra()
        if exponential_attenuation_pml_thickness_px is not None and not use_exponential_attenuation:
            error_msg = (
                "exponential_attenuation_pml_thickness_px belongs to the exponential "
                "attenuation model, and this run uses the relaxation model. Set "
                "use_exponential_attenuation=True, or size the relaxation PML with "
                "pml_layer_thickness_px."
            )
            raise ValueError(error_msg)

        if not use_exponential_attenuation and grid.ppw < MIN_VALIDATED_PPW_RELAXATION:
            warnings.warn(
                f"ppw={grid.ppw} is below {MIN_VALIDATED_PPW_RELAXATION}. "
                f"The relaxation model is validated for ppw >= {MIN_VALIDATED_PPW_RELAXATION}.",
                UserWarning,
                stacklevel=2,
            )

        # type hints
        self.source: fullwave.Source
        self.sensor: fullwave.Sensor
        self.medium: fullwave.Medium
        self.grid: fullwave.Grid
        self.input_file_writer: InputFileWriter
        self.save_gpu_memory = save_gpu_memory

        # None means memory, and it steps aside for a static map. An explicit
        # True refuses one instead, because the caller asked for memory.
        self.run_on_memory_is_stated = run_on_memory is not None
        self.work_dir_on_disk = Path(work_dir)
        run_on_memory = True if run_on_memory is None else run_on_memory
        self.run_on_memory = run_on_memory
        if run_on_memory:
            message = (
                "\nrun_on_memory is set to True."
                "\nThis simulation will be executed in RAM-based temporary directory. "
                "\n"
                "\nIt speeds up the simulation significantly, "
                "\nhowever you need to ensure that sufficient memory"
                "is available for the simulation. "
                "\n"
                "\nIf you encounter memory issues, consider setting run_on_memory to False. "
                "\n"
                "\nThe temporary directory will be created in /run/user/{uid} if available. "
                f"\nThe simulation output will not be saved in {work_dir}. "
                "\n"
                "\nThe maximum size depends on the system configuration. "
                "\nIf needed, increase the size of /run/user/{uid} using the following website: "
                "\nhttps://wiki.archlinux.org/title/Profile-sync-daemon#Allocate_more_memory_to_accommodate_profiles_in_/run/user/xxxx"
                "\n"
            )
            logger.info(message)
            self.tempdir = run_directory_in_memory()
            self.work_dir = Path(self.tempdir.name)
        else:
            self.work_dir = work_dir
            self.work_dir.mkdir(exist_ok=True, parents=True)

        self.grid = grid
        self.is_3d = grid.is_3d
        self.use_gpu = use_gpu
        self.use_exponential_attenuation = use_exponential_attenuation
        self.use_isotropic_relaxation = use_isotropic_relaxation
        self.write_maps_the_solver_does_not_read = write_maps_the_solver_does_not_read

        self.n_relax_mechanisms = medium.n_relaxation_mechanisms

        # run_batch picks the batch binary itself only when the user did not pick one.
        self._uses_default_binary = path_fullwave_simulation_bin is None
        if path_fullwave_simulation_bin is None:
            local_path = _retrieve_fullwave_simulation_path(
                use_gpu=use_gpu,
                is_3d=self.is_3d,
                use_exponential_attenuation=self.use_exponential_attenuation,
                use_isotropic_relaxation=use_isotropic_relaxation,
            )
            path_fullwave_simulation_bin = ensure_binary(local_path)
        else:
            check_functions.check_path_exists(path_fullwave_simulation_bin)
        check_binary_version(path_fullwave_simulation_bin)

        self._check_input(
            grid,
            medium,
            source,
            sensor,
            transducer,
            path_fullwave_simulation_bin,
        )

        self.medium = medium
        if use_isotropic_relaxation:
            if self.medium.use_isotropic_relaxation is False:
                message = (
                    "Solver is set to use isotropic relaxation, "
                    "but the provided medium is using anisotropic relaxation. "
                    "Overriding the medium to use isotropic relaxation. "
                )
                # warning
                logger.warning(message, UserWarning)
            self.medium.use_isotropic_relaxation = True
        else:
            if self.medium.use_isotropic_relaxation is True:
                message = (
                    "Solver is set to use anisotropic relaxation, "
                    "but the provided medium is using isotropic relaxation. "
                    "Overriding the medium to use anisotropic relaxation. "
                )
                logger.warning(message, UserWarning)
            self.medium.use_isotropic_relaxation = False

        self.use_pml = use_pml
        if not use_pml:
            if exponential_attenuation_pml_thickness_px:
                error_msg = (
                    "use_pml=False asks for no PML, and "
                    "exponential_attenuation_pml_thickness_px="
                    f"{exponential_attenuation_pml_thickness_px} asks for one. Set use_pml=True, "
                    "or drop the thickness."
                )
                raise ValueError(error_msg)
            exponential_attenuation_pml_thickness_px = 0
            pml_layer_thickness_px = 0
            n_transition_layer = 0

        # The exponential attenuation builder sizes its own margin, because the
        # margin holds one absorber and nothing else, and only that builder
        # knows which of its two absorbers is in use.
        if pml_layer_thickness_px is None and not use_exponential_attenuation:
            pml_layer_thickness_px = self.grid.ppw * 4
        if n_transition_layer is None:
            n_transition_layer = self.grid.ppw * 2

        if source_type not in SOURCE_TYPES:
            error_msg = f"source_type {source_type!r} is not one of {SOURCE_TYPES}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        self.source_type = source_type
        if transducer is not None:
            self._drops_transducer_kerf = self._transducer_kerf_is_dropped(
                transducer=transducer,
                binary=Path(path_fullwave_simulation_bin),
                source_type=source_type,
            )
        if source is not None:
            self.source = source
        elif transducer is not None:
            self.source = self._without_dropped_kerf(transducer.source)
        else:
            error_msg = "source or transducer must be provided"
            raise ValueError(error_msg)
        if self.source.n_kerf and (refusal := kerf_refusal(source_type)):
            raise ValueError(refusal)
        source_is_the_transducers = source is None and transducer is not None
        self._source_is_the_transducers = source_is_the_transducers
        if is_soft(source_type) and source_is_the_transducers:
            logger.info(
                "source_type=%s, the transducer's source is driven by addition", source_type
            )
        elif is_soft(source_type) and self.source.p0_additive is not None:
            error_msg = (
                "this source already carries an additive signal. source_type='soft' "
                "converts a hard source into a soft one, and this source holds no "
                "hard source positions, so its signal would be lost. Set the source type "
                "in one place, either on the Transducer or on the Solver."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        if not is_soft(source_type) and self.source.p0_additive is not None:
            self._warn_if_the_additive_signal_was_not_scaled()
        if is_soft(source_type) and not source_is_the_transducers:
            self.source = as_additive_source(
                self.source,
                self.grid,
                self.medium,
                use_exponential_attenuation=use_exponential_attenuation,
            )
            logger.info("source_type=%s, the source is driven by addition", source_type)
        self._check_binary_reads_the_run_inputs(binary=path_fullwave_simulation_bin)

        if sensor is not None:
            self.sensor = sensor
        elif transducer is not None:
            self.sensor = transducer.sensor
        else:
            error_msg = "sensor or transducer must be provided"
            logger.error(error_msg)
            raise ValueError(error_msg)

        self.transducer: fullwave.Transducer | None = transducer

        self.path_fullwave_simulation_bin = path_fullwave_simulation_bin
        self.cuda_device_id = cuda_device_id
        self.use_gpu_pml = use_gpu_pml

        self.fullwave_launcher = Launcher(
            path_fullwave_simulation_bin,
            is_3d=self.is_3d,
            use_gpu=self.use_gpu,
            cuda_device_id=self.cuda_device_id,
            save_gpu_memory=self.save_gpu_memory,
            verify_gpu=verify_gpu,
        )

        if use_exponential_attenuation:
            self.pml_builder = PMLBuilderExponentialAttenuation(
                grid=self.grid,
                medium=self.medium,
                source=self.source,
                sensor=self.sensor,
                m_spatial_order=m_spatial_order,
                n_pml_layer=pml_layer_thickness_px,
                exponential_attenuation_pml_thickness_px=exponential_attenuation_pml_thickness_px,
                use_gpu=use_gpu_pml,
            )
        else:
            self.pml_builder = PMLBuilder(
                grid=self.grid,
                medium=self.medium,
                source=self.source,
                sensor=self.sensor,
                m_spatial_order=m_spatial_order,
                n_pml_layer=pml_layer_thickness_px,
                n_transition_layer=n_transition_layer,
                use_isotropic_relaxation=use_isotropic_relaxation,
                use_gpu=use_gpu_pml,
                pml_alpha_entrance=pml_alpha_entrance,
            )

    def _init_ultra(
        self,
        *,
        work_dir: Path,
        grid: fullwave.Grid,
        medium: fullwave.Medium,
        source: fullwave.Source | None,
        sensor: fullwave.Sensor | None,
        transducer: fullwave.Transducer | None,
        path_fullwave_simulation_bin: Path | None,
        run_on_memory: bool | None,
        cuda_device_id: str | int | list | None,
        verify_gpu: bool,
        nbdy: int | None,
        options: dict,
        attenuation_parameters: Path | None,
        unlimited_materials: bool,
    ) -> None:
        """Set up the experimental fullwave2-ultra backend (see ``fullwave.ultra``)."""
        backend.warn_experimental()
        backend.warn_ppw_above_speed_optimum(ppw=grid.ppw)
        backend.check_solver_options(
            **options, has_attenuation_parameters=attenuation_parameters is not None
        )
        binary_name = binary.BINARY_NAME_3D if grid.is_3d else binary.BINARY_NAME_2D
        ultra_binary = binary.resolve_binary(path_fullwave_simulation_bin, name=binary_name)
        self._check_input(grid, medium, source, sensor, transducer, ultra_binary)
        if _has_partly_reflecting_air(medium=medium):
            error_msg = (
                "an air_reflection below 1 is not read by the use_ultra=True backend; run it "
                "with use_ultra=False"
            )
            raise ValueError(error_msg)
        if transducer is not None:
            self._drops_transducer_kerf = self._transducer_kerf_is_dropped(
                transducer=transducer, binary=ultra_binary, source_type=options["source_type"]
            )
        if source is None:
            source = self._without_dropped_kerf(transducer.source)
        if sensor is None:
            sensor = transducer.sensor
        self.grid, self.medium, self.source, self.sensor = grid, medium, source, sensor
        self.is_3d = grid.is_3d
        self.ultra = factory.make_backend(
            work_dir=Path(work_dir),
            grid=grid,
            medium=medium,
            source=source,
            sensor=sensor,
            binary=ultra_binary,
            run_on_memory=run_on_memory,
            nbdy=nbdy,
            cuda_device_id=cuda_device_id,
            verify_gpu=verify_gpu,
            source_type=options["source_type"],
            attenuation_parameters=attenuation_parameters,
            unlimited_materials=unlimited_materials,
        )

    @staticmethod
    def _transducer_kerf_is_dropped(
        *,
        transducer: fullwave.Transducer,
        binary: Path,
        source_type: str,
    ) -> bool:
        """Return whether the kerf of ``transducer`` cannot be held, and log one warning if so.

        The kerf cannot be held with a source type other than "hard" or by a binary that does
        not read ``nkerf0.dat``. A kerf given in an explicit ``Source`` is never dropped; it is
        refused.
        """
        if not transducer.hold_kerf:
            return False
        reason = kerf_refusal(source_type)
        if reason is None and not binary_has_marker(binary, marker=KERF_MARKER):
            reason = f"the binary {binary} does not read nkerf0.dat"
        if reason is None:
            return False
        logger.warning(
            "The hold_kerf=True of the transducer is not applied, so its kerf is not held: %s.",
            reason,
        )
        return True

    def _without_dropped_kerf(self, source: fullwave.Source) -> fullwave.Source:
        """Return ``source`` without kerf pixels if this Solver drops the kerf of its transducer."""
        return source.without_kerf() if self._drops_transducer_kerf else source

    @contextlib.contextmanager
    def _transducer_kerf_decided_on(self, binary: Path) -> Iterator[None]:
        """Decide in the block whether the transducer kerf is dropped for ``binary``.

        The Solver's source and the extended source of its PML builder follow the decision,
        and the Solver's own decision is restored afterwards.
        """
        builder = self.pml_builder
        decided = (self._drops_transducer_kerf, self.source, builder.extended_source)
        self._drops_transducer_kerf = self._transducer_kerf_is_dropped(
            transducer=self.transducer, binary=binary, source_type=self.source_type
        )
        self.source = self._without_dropped_kerf(self.transducer.source)
        builder.extended_source = copy.copy(builder.extended_source)
        builder.extended_source.kerf_coords = self.source.kerf_coords + builder.num_boundary_points
        try:
            yield
        finally:
            self._drops_transducer_kerf, self.source, builder.extended_source = decided

    @staticmethod
    def _resolve_source_type(
        *, source_type: str | None, transducer: fullwave.Transducer | None
    ) -> str:
        """Return the source type of the run.

        Parameters
        ----------
        source_type : str | None
            The Solver's own argument.
        transducer : fullwave.Transducer | None
            The transducer that drives the run, if any.

        Returns
        -------
        str
            The transducer's type when the argument is None and a transducer is given,
            the argument when it is given, and "hard_released_after" otherwise.

        Raises
        ------
        ValueError
            If the argument differs from the transducer's type.
        """
        if transducer is None:
            return HARD_RELEASED_AFTER if source_type is None else source_type
        if source_type is None:
            return transducer.source_type
        if source_type != transducer.source_type:
            error_msg = (
                f"Solver source_type {source_type!r} differs from the transducer's "
                f"source_type {transducer.source_type!r}. Set the source type in one "
                "place, on the Transducer, and leave the Solver's source_type unset."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        return source_type

    def _warn_if_the_additive_signal_was_not_scaled(self) -> None:
        """Say so when an additive signal was built by hand and may carry no scale.

        An additive source adds a value to the pressure of its own nodes on every
        step, so it radiates the signal times `dx / (2 c dt)`. A signal built by
        hand and not scaled therefore radiates an amplitude that follows the
        Courant number.
        """
        if getattr(self.source, "additive_signal_is_scaled", False):
            return
        message = (
            "this source carries an additive signal that was built by hand, and the solver "
            "uses it exactly as given. An additive signal radiates p0_additive * dx / (2 c dt), "
            "so it must already carry the 2 c dt / dx scale. Build it with "
            "fullwave.Source.additive(...), or pass a hard source with "
            "Solver(source_type='soft'), or set the source type on a Transducer, "
            "and the scale is applied for you."
        )
        logger.warning(message)

    @staticmethod
    def _check_input(
        grid: fullwave.Grid,
        medium: fullwave.Medium,
        source: fullwave.Source | None,
        sensor: fullwave.Sensor | None,
        transducer: fullwave.Transducer | None,
        path_fullwave_simulation_bin: Path,
    ) -> None:
        """Check the input values.

        Raises
        ------
        ValueError
            If neither source nor transducer is defined,
            if neither sensor nor transducer is defined,
            or if both source and transducer (or sensor and transducer) are defined simultaneously.

        """
        # check if the source and sensor have value or transducer has value
        if source is None and transducer is None:
            error_msg = "source or transducer must be defined"
            logger.error(error_msg)
            raise ValueError(error_msg)
        if sensor is None and transducer is None:
            error_msg = "sensor or transducer must be defined"
            logger.error(error_msg)
            raise ValueError(error_msg)
        if transducer is not None and source is not None:
            error_msg = "source and transducer cannot be defined at the same time"
            logger.error(error_msg)
            raise ValueError(error_msg)

        if transducer is not None and sensor is not None:
            warning_msg = (
                "sensor and transducer are defined at the same time. "
                "It uses sensor instead of transducer.sensor."
            )
            logger.warning(warning_msg)

        if source is not None and transducer is None:
            check_functions.check_instance(source, fullwave.Source)
        if sensor is not None and transducer is None:
            check_functions.check_instance(sensor, fullwave.Sensor)
        if transducer is not None:
            check_functions.check_instance(transducer, fullwave.Transducer)

        # validate the instances
        check_functions.check_instance(grid, fullwave.Grid)
        check_functions.check_instance(medium, [fullwave.Medium, fullwave.MediumRelaxationMaps])

        if source is not None:
            grid_shape = (grid.nx, grid.ny, grid.nz) if grid.is_3d else (grid.nx, grid.ny)
            source.validate(grid_shape=grid_shape)
        if sensor is not None:
            grid_shape = (grid.nx, grid.ny, grid.nz) if grid.is_3d else (grid.nx, grid.ny)
            sensor.validate(grid_shape=grid_shape)

        error_msg = f"{path_fullwave_simulation_bin} does not exist"
        assert path_fullwave_simulation_bin.exists(), error_msg

    @staticmethod
    def _validate_filter_params(
        highpass_cutoff_mhz: float | None,
        bandpass_cutoff_mhz: tuple[float, float] | None,
        *,
        load_results: bool,
    ) -> None:
        """Validate high-pass / band-pass filter arguments passed to run().

        Raises
        ------
        ValueError
            If both filter options are set simultaneously, or if a filter is
            requested without ``load_results=True``.

        """
        if highpass_cutoff_mhz is not None and bandpass_cutoff_mhz is not None:
            error_msg = (
                "highpass_cutoff_mhz and bandpass_cutoff_mhz cannot both be specified. "
                "Use highpass_cutoff_mhz for a simple high-pass filter or "
                "bandpass_cutoff_mhz for a band-pass filter."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        if (highpass_cutoff_mhz is not None or bandpass_cutoff_mhz is not None) and (
            not load_results
        ):
            error_msg = (
                "Filtering requires load_results=True. "
                "Set load_results=True or disable the filter options."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

    @staticmethod
    def _apply_output_filter(
        result: NDArray[np.float64],
        dt: float,
        highpass_cutoff_mhz: float | None,
        bandpass_cutoff_mhz: tuple[float, float] | None,
    ) -> NDArray[np.float64]:
        """Apply the optional frequency filter to the reshaped sensor output.

        Parameters
        ----------
        result : NDArray[np.float64]
            Sensor data shaped ``[n_sensors, n_t]``.
        dt : float
            Grid time step in seconds.
        highpass_cutoff_mhz : float | None
            High-pass edge in MHz, or ``None``.
        bandpass_cutoff_mhz : tuple[float, float] | None
            ``(f_low_mhz, f_high_mhz)`` band-pass edges, or ``None``.

        Returns
        -------
        NDArray[np.float64]
            Filtered (or unchanged) sensor data.

        """
        if highpass_cutoff_mhz is not None:
            logger.info("Applying high-pass filter at %.4g MHz...", highpass_cutoff_mhz)
            return apply_filter(result, dt, f_low_hz=highpass_cutoff_mhz * 1e6)
        if bandpass_cutoff_mhz is not None:
            f_low_hz = bandpass_cutoff_mhz[0] * 1e6
            f_high_hz = bandpass_cutoff_mhz[1] * 1e6
            logger.info(
                "Applying band-pass filter %.4g-%.4g MHz...",
                bandpass_cutoff_mhz[0],
                bandpass_cutoff_mhz[1],
            )
            return apply_filter(result, dt, f_low_hz=f_low_hz, f_high_hz=f_high_hz)
        return result

    @staticmethod
    def _reshape_sensor_data(
        raw_sensor_output: NDArray[np.float64],
        sensor: fullwave.Sensor,
        *,
        n_t: int | None = None,
    ) -> NDArray[np.float64]:
        """Reshape the raw sensor output data.

        Parameters
        ----------
        raw_sensor_output: NDArray[np.float64]
            The raw sensor output data from the simulation. [nt*ncoordsout, 1]
        sensor: fullwave.Sensor
            The sensor object used in the simulation.
        n_t: int | None
            Number of time steps in the extended grid.  Required for sparse-grid
            sensors because n_sensors is not known at Python time.

        Returns
        -------
        NDArray[np.float64]: The reshaped sensor output data. [ncoordsout, nt]

        """
        if sensor.is_sparse_grid:
            if n_t is None:
                msg = "n_t is required to reshape sparse-grid sensor output"
                raise ValueError(msg)
            n_t_recorded = -(-n_t // sensor.sampling_modulus_time)  # ceiling division
            return raw_sensor_output.reshape(n_t_recorded, -1).T
        return raw_sensor_output.reshape(-1, sensor.n_sensors).T

    def run(
        self,
        simulation_dir_name: str | Path = "txrx_0",
        *,
        is_static_map: bool = False,
        recalculate_pml: bool = True,
        record_whole_domain: bool = False,
        sampling_modulus_time_whole_domain: int = 1,
        load_results: bool = True,
        generate_input_only: bool = False,
        release_after_write: bool = False,
        highpass_cutoff_mhz: float | None = None,
        bandpass_cutoff_mhz: tuple[float, float] | None = None,
        gpu_memory_estimate: bool = True,
    ) -> NDArray[np.float64] | Path:
        r"""Run the fullwave simulation and return the result as a NumPy array.

        This method generates the simulation input via the input generator,
        launches the simulation through the external executable,
        and retrieves the output data.
        The simulation directory may be customized,
        and additional parameters control the simulation behavior
        such as static map generation
        and recalculation of the Perfectly Matched Layer (PML).

        Parameters
        ----------
        simulation_dir_name : Path
            The directory name where simulation files will be stored.
            The directory will be created under the work directory.
            This is the directory, where Fullwave2 will be executed
        is_static_map : bool
            Flag indicating if a static map is used.\n
            static map is a map that does not change
            during the transmission events such as plane wave and synthetic aperture sequence.\n
            non-static map is a map that changes
            during the transmission events such as walking aperture implementation
            for focused transmit implementation.\n
            if it is a static map, the input files are stored inside the work directory and
            symbolic links are created in the simulation directory.\n
        recalculate_pml : bool
            Flag indicating whether to re-calculate PML parameters.
            default is True.
            you can store the value false
            if you are using the same PML parameters in case of static map simulation.
            set True if you are using different PML parameters for each transmit event
            such as walking aperture.
            set False if you are using the same PML parameters for each transmit event
            such as plane wave
            AND this is the second or later transmit event.
        record_whole_domain : bool
            Flag indicating whether to record the whole domain.
            If True, the simulation will record data for the entire grid.
        sampling_modulus_time_whole_domain : int
            Sampling modulus in time. Default is 1 (record at every time step).
            Changing this value to n will record the pressure every n time steps.
            It reduces the size of the output data.
            This will only change the sensor class if record_whole_domain is True.
            If record_whole_domain is False,
            the sampling sampling_modulus_time_whole_domain is ignored.
        load_results : bool
            Whether to load the results from genout.dat after the simulation.
            Default is True. If set to False, it returns the genout.dat file path instead.
        generate_input_only : bool
            If True, only generate the input files in the simulation directory and
            skip launching the external Fullwave executable.
            In this case the method returns the simulation directory path.
            Default is False.
        release_after_write : bool
            Whether to release the input files after writing them.
            If True, the memory used by the input files will be released after writing them to disk.
            This is useful when run_on_memory is True to free up memory space for the simulation
            or when the input files are large. Default is False.
        highpass_cutoff_mhz : float | None
            Apply a high-pass filter to the sensor recordings after the simulation.
            Removes low-frequency PML drift by attenuating frequencies below this value (in MHz).
            Uses a cosine (Hann) taper to avoid Gibbs ringing.
            Cannot be combined with ``bandpass_cutoff_mhz``.
            Requires ``load_results=True``.  Default is ``None`` (no filtering).
        bandpass_cutoff_mhz : tuple[float, float] | None
            Apply a band-pass filter ``(f_low_mhz, f_high_mhz)`` to the sensor recordings
            after the simulation.  Retains only frequencies inside the specified band.
            Uses cosine (Hann) tapers on both edges.
            Cannot be combined with ``highpass_cutoff_mhz``.
            Requires ``load_results=True``.  Default is ``None`` (no filtering).
        gpu_memory_estimate : bool
            Whether to estimate GPU memory usage before running the simulation.
            Default is True. If True, it estimates the GPU memory usage.

        Returns
        -------
        NDArray[np.float64] | Path
            The simulation output data as a NumPy array when load_results is True
            and generate_input_only is False.
            Otherwise, a Path to either the 'genout.dat' file
            (when load_results is False) or the simulation directory
            (when generate_input_only is True).

        Raises
        ------
        ValueError
            If run_on_memory is True when is_static_map is True.
            Static map simulations require input files to be stored on a disk.
            run_on_memory, on the other hand, removes the input files
            after the simulation is complete.
            Also raised if both ``highpass_cutoff_mhz`` and ``bandpass_cutoff_mhz`` are given,
            or if either filter option is set but ``load_results=False``.

        """
        if self.ultra is not None:
            return self.ultra.run(
                simulation_dir_name,
                is_static_map=is_static_map,
                record_whole_domain=record_whole_domain,
                load_results=load_results,
                generate_input_only=generate_input_only,
                highpass_cutoff_mhz=highpass_cutoff_mhz,
                bandpass_cutoff_mhz=bandpass_cutoff_mhz,
            )
        return self._run_one(
            simulation_dir_name,
            members=None,
            is_static_map=is_static_map,
            recalculate_pml=recalculate_pml,
            record_whole_domain=record_whole_domain,
            sampling_modulus_time_whole_domain=sampling_modulus_time_whole_domain,
            load_results=load_results,
            generate_input_only=generate_input_only,
            release_after_write=release_after_write,
            highpass_cutoff_mhz=highpass_cutoff_mhz,
            bandpass_cutoff_mhz=bandpass_cutoff_mhz,
            gpu_memory_estimate=gpu_memory_estimate,
        )

    def _run_one(
        self,
        simulation_dir_name: str | Path,
        *,
        members: list[fullwave.Source] | None,
        is_static_map: bool,
        recalculate_pml: bool,
        record_whole_domain: bool,
        sampling_modulus_time_whole_domain: int,
        load_results: bool,
        generate_input_only: bool,
        release_after_write: bool,
        highpass_cutoff_mhz: float | None,
        bandpass_cutoff_mhz: tuple[float, float] | None,
        gpu_memory_estimate: bool,
    ) -> NDArray[np.float64] | Path | list[Path]:
        """Write the inputs of one simulation, run it, and return its output.

        ``members`` None runs the single transmit of ``self.source``, as ``run`` documents.
        A list runs those transmits in one simulation and returns
        [n_members, n_sensors, n_t] (or the output paths, in member order).
        """
        # self._save_data_for_beamforming()

        # pml setup
        message = f"Starting Fullwave 2.5 v{fullwave.__version__}..."
        logger.info(message)
        binary_version = check_binary_version(self.path_fullwave_simulation_bin)
        logger.info(
            "Solver binary %s version %s commit %s",
            Path(self.path_fullwave_simulation_bin).name,
            binary_version.version,
            binary_version.commit,
        )

        message = f"simulation settings overview: \n{self!s}"
        logger.debug(message)

        if self.run_on_memory and is_static_map:
            if self.run_on_memory_is_stated:
                error_msg = (
                    "run_on_memory cannot be True when is_static_map is True. "
                    "Static map simulations require input files to be stored on a disk. "
                    "run_on_memory, on the other hand, removes the input files after the "
                    "simulation is complete. Please set run_on_memory to False when using "
                    "static map."
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
            message = (
                "A static map needs the input files on a disk, so this run uses work_dir "
                f"{self.work_dir_on_disk} rather than memory. Pass run_on_memory=False to "
                "say so, or run_on_memory=True to refuse a static map."
            )
            logger.warning(message)
            self.run_on_memory = False
            self.work_dir = self.work_dir_on_disk
            self.work_dir.mkdir(exist_ok=True, parents=True)

        self._validate_filter_params(
            highpass_cutoff_mhz,
            bandpass_cutoff_mhz,
            load_results=load_results,
        )

        start_time = time.time()
        extended_medium = self.pml_builder.run(use_pml=self.use_pml)
        end_pml_builder_time = time.time()
        message = f"PML building completed in {end_pml_builder_time - start_time:.2e} seconds."
        logger.debug(message)

        if sampling_modulus_time_whole_domain != 1 and record_whole_domain is False:
            warning_msg = (
                f"Warning: sampling_modulus_time_whole_domain value "
                f"{sampling_modulus_time_whole_domain} is ignored "
                "when record_whole_domain is False. "
                f"The sampling_modulus_time {self.sensor.sampling_modulus_time} "
                "in the sensor object is prioritized."
            )
            logger.warning(warning_msg)

        sensor = self._output_sensor(
            record_whole_domain=record_whole_domain,
            sampling_modulus_time_whole_domain=sampling_modulus_time_whole_domain,
        )

        # pml_thickness = PML + transition layers on each side, excluding ghost cells.
        # Used by the binary to locate the interior domain when building a sparse sensor grid.
        interior_offset = self.pml_builder.num_boundary_points - self.pml_builder.m_spatial_order
        pml_thickness = 0 if record_whole_domain else interior_offset
        exponential_attenuation_pml_thickness_px = (
            self.pml_builder.exponential_attenuation_pml_thickness_px
        )

        start_input_file_writer_time = time.time()
        input_file_writer = InputFileWriter(
            work_dir=self.work_dir,
            grid=self.pml_builder.extended_grid,
            medium=extended_medium,
            source=self.pml_builder.extended_source,
            sensor=sensor,
            path_fullwave_simulation_bin=self.path_fullwave_simulation_bin,
            use_exponential_attenuation=self.use_exponential_attenuation,
            use_isotropic_relaxation=self.use_isotropic_relaxation,
            release_after_write=release_after_write,
            pml_thickness=pml_thickness,
            exponential_attenuation_pml_thickness_px=exponential_attenuation_pml_thickness_px,
            exponential_attenuation_pml_interior_offset_px=interior_offset,
            use_gpu=self.use_gpu_pml,
            write_maps_the_solver_does_not_read=self.write_maps_the_solver_does_not_read,
            hold_hard_source=is_hard_held(self.source_type),
        )
        simulation_dir = input_file_writer.run(
            simulation_dir_name,
            is_static_map=is_static_map,
            recalculate_pml=recalculate_pml,
            members=members,
        )
        end_input_file_writer_time = time.time()
        message = (
            f"Input file writing completed in "
            f"{end_input_file_writer_time - start_input_file_writer_time:.2e} seconds."
        )
        logger.debug(message)

        if gpu_memory_estimate:
            self._estimate_gpu_memory(sensor, n_members=1 if members is None else len(members))

        if generate_input_only:
            logger.info(
                "Input data generation completed in %s. Skipping simulation execution.",
                simulation_dir,
            )
            release_gpu_memory_pools()
            return simulation_dir

        release_gpu_memory_pools()

        if members is not None:
            return self._run_members(
                simulation_dir,
                len(members),
                sensor,
                load_results=load_results,
                highpass_cutoff_mhz=highpass_cutoff_mhz,
                bandpass_cutoff_mhz=bandpass_cutoff_mhz,
            )

        sim_result = self.fullwave_launcher.run(
            simulation_dir,
            load_results=load_results,
        )

        if load_results:
            logger.info("reshaping the result...")

            start_loading_time = time.time()
            result = self._reshape_sensor_data(
                sim_result,
                sensor=sensor,
                n_t=self.pml_builder.extended_grid.nt,
            )
            end_loading_time = time.time()
            message = (
                f"Result reshaping completed in "
                f"{end_loading_time - start_loading_time:.2e} seconds."
            )
            logger.info(message)

            return self._apply_output_filter(
                result,
                self.grid.dt,
                highpass_cutoff_mhz,
                bandpass_cutoff_mhz,
            )
        # if load_results is False, return the raw result
        # which is a list of file names
        return sim_result

    def _output_sensor(
        self,
        *,
        record_whole_domain: bool,
        sampling_modulus_time_whole_domain: int,
    ) -> fullwave.Sensor:
        """Return the sensor written to the input files.

        Parameters
        ----------
        record_whole_domain : bool
            True records the whole domain on a sparse grid instead of the sensor.
        sampling_modulus_time_whole_domain : int
            The time sampling modulus of the whole-domain recording.

        Returns
        -------
        fullwave.Sensor
            The whole-domain sensor, or the sensor on the extended grid.

        """
        if record_whole_domain:
            # Sensor reads mod_z as a count and treats 0 as two dimensions.
            return fullwave.Sensor(
                mod_x=1,
                mod_y=1,
                mod_z=1 if self.is_3d else 0,
                sampling_modulus_time=sampling_modulus_time_whole_domain,
            )
        return self.pml_builder.extended_sensor

    def _run_members(
        self,
        simulation_dir: Path,
        n_members: int,
        sensor: fullwave.Sensor,
        *,
        load_results: bool,
        highpass_cutoff_mhz: float | None,
        bandpass_cutoff_mhz: tuple[float, float] | None,
    ) -> NDArray[np.float64] | list[Path]:
        """Run one batch simulation and return the output of each member.

        Parameters
        ----------
        simulation_dir : Path
            The simulation directory with the input files.
        n_members : int
            The number of transmits in this simulation.
        sensor : fullwave.Sensor
            The sensor written to the input files.
        load_results : bool
            True loads the outputs, False returns their paths.
        highpass_cutoff_mhz : float | None
            See ``run``.
        bandpass_cutoff_mhz : tuple[float, float] | None
            See ``run``.

        Returns
        -------
        NDArray[np.float64] | list[Path]
            [n_members, n_sensors, n_t], or the output file of each member in order.

        """
        first_output = self.fullwave_launcher.run(simulation_dir, load_results=False)
        paths = [first_output] + [
            first_output.parent / f"genout_s{member}.dat" for member in range(1, n_members)
        ]
        if not load_results:
            return paths
        outputs = []
        for path in paths:
            result = self._reshape_sensor_data(
                load_dat_data(path),
                sensor=sensor,
                n_t=self.pml_builder.extended_grid.nt,
            )
            outputs.append(
                self._apply_output_filter(
                    result,
                    self.grid.dt,
                    highpass_cutoff_mhz,
                    bandpass_cutoff_mhz,
                ),
            )
        return np.stack(outputs)

    def run_batch(
        self,
        sources: Sequence[fullwave.Source],
        simulation_dir_name: str | Path = "txrx_batch",
        *,
        max_members_per_run: int | None = None,
        is_static_map: bool = False,
        record_whole_domain: bool = False,
        sampling_modulus_time_whole_domain: int = 1,
        load_results: bool = True,
        generate_input_only: bool = False,
        release_after_write: bool = False,
        highpass_cutoff_mhz: float | None = None,
        bandpass_cutoff_mhz: tuple[float, float] | None = None,
        gpu_memory_estimate: bool = True,
    ) -> NDArray[np.float64] | list[Path]:
        r"""Run several transmits on the same medium as one batch and return every output.

        A batch runs a transmit sequence, such as the angles of a plane wave sequence,
        the lines of a focused sequence or the elements of a synthetic aperture sequence,
        in fewer and faster simulations than one ``run`` per transmit.
        The transmits of a batch share the medium, the sensor and the source coordinates,
        and differ only in their signals.
        A Transducer gives such transmits: set the transmit
        (``plane_wave``, ``focus``, ``synthetic_aperture`` ...)
        and take ``transducer.source`` for each one.

        A simulation of several transmits runs on a 2D batch solver binary.
        Without ``path_fullwave_simulation_bin``, run_batch downloads it like the
        other binaries. A binary passed as ``path_fullwave_simulation_bin`` must be
        a batch binary, whose file name contains "batch".

        Parameters
        ----------
        sources : Sequence[fullwave.Source]
            The transmits, in order. Each one must have the same source coordinates
            and the same signal kinds as the Solver's source. The signals may differ in
            length and are padded with trailing zeros to the longest drive; with
            ``use_ultra=True`` they must have one length.
            The Solver's ``source_type`` applies to every transmit.
        simulation_dir_name : str | Path
            The directory name of the simulation under the work directory.
            When the batch runs as several simulations,
            simulation k uses ``<simulation_dir_name>_<k>``.
        max_members_per_run : int | None
            The largest number of transmits in one simulation.
            None, the default, takes the smaller of DEFAULT_MAX_MEMBERS_PER_RUN (32) and the
            number that the GPU memory estimate fits into the free memory of every GPU.
            The transmits are split into simulations of nearly equal size,
            for example 128 transmits into 4 of 32, and 7 into 3, 2 and 2.
        is_static_map : bool
            See ``run``.
            The medium files are written by the first simulation and shared by the others.
        record_whole_domain : bool
            See ``run``.
        sampling_modulus_time_whole_domain : int
            See ``run``.
        load_results : bool
            True returns the outputs. False returns the output file of every transmit.
        generate_input_only : bool
            True writes the input files and returns the simulation directories.
        release_after_write : bool
            See ``run``.
        highpass_cutoff_mhz : float | None
            See ``run``.
        bandpass_cutoff_mhz : tuple[float, float] | None
            See ``run``.
        gpu_memory_estimate : bool
            See ``run``.

        Returns
        -------
        NDArray[np.float64] | list[Path]
            [n_transmits, n_sensors, n_t] in transmit order when load_results is True.
            Otherwise the output file of each transmit in order, or the simulation
            directories when generate_input_only is True.

        Raises
        ------
        ValueError
            If ``sources`` is empty, if a transmit does not match the Solver's source,
            if ``max_members_per_run`` is smaller than 1, or if a simulation of more than
            one transmit would run on a binary that is not a batch binary.
        NotImplementedError
            For a 3D grid, or for velocity output (OUTPUT_VELOCITY) of more than one
            transmit in one simulation.

        """
        if self.ultra is not None:
            return self.ultra.run_batch(
                [self._without_dropped_kerf(source) for source in sources],
                simulation_dir_name,
                max_members_per_run=max_members_per_run,
                is_static_map=is_static_map,
                record_whole_domain=record_whole_domain,
                load_results=load_results,
                generate_input_only=generate_input_only,
                highpass_cutoff_mhz=highpass_cutoff_mhz,
                bandpass_cutoff_mhz=bandpass_cutoff_mhz,
            )
        with contextlib.ExitStack() as kerf_decision:
            if self._kerf_follows_the_batch_binary(
                n_transmits=len(sources), max_members_per_run=max_members_per_run
            ):
                kerf_decision.enter_context(self._transducer_kerf_decided_on(self._batch_binary()))
            members = self._batch_members(
                self._pad_to_longest_drive([self._without_dropped_kerf(s) for s in sources])
            )
            # The sensor and the sizing below need the extended grid and medium.
            self.pml_builder.run(use_pml=self.use_pml)
            sensor = self._output_sensor(
                record_whole_domain=record_whole_domain,
                sampling_modulus_time_whole_domain=sampling_modulus_time_whole_domain,
            )
            per_run = self._members_per_run(len(members), max_members_per_run, sensor)
            binary = self._batch_binary() if per_run > 1 else self.path_fullwave_simulation_bin
            check_binary_version(binary)
            self._check_binary_reads_the_run_inputs(binary=binary)
            runs = _split_evenly(members, per_run)
            logger.info(
                "Running %d transmits as %d simulation(s) of up to %d transmits.",
                len(members),
                len(runs),
                per_run,
            )

            outputs = []
            with self._binary_in_use(binary):
                for index, run_members in enumerate(runs):
                    name = (
                        simulation_dir_name if len(runs) == 1 else f"{simulation_dir_name}_{index}"
                    )
                    outputs.append(
                        self._run_one(
                            name,
                            members=run_members,
                            is_static_map=is_static_map,
                            recalculate_pml=index == 0 or not is_static_map,
                            record_whole_domain=record_whole_domain,
                            sampling_modulus_time_whole_domain=sampling_modulus_time_whole_domain,
                            load_results=load_results,
                            generate_input_only=generate_input_only,
                            release_after_write=release_after_write,
                            highpass_cutoff_mhz=highpass_cutoff_mhz,
                            bandpass_cutoff_mhz=bandpass_cutoff_mhz,
                            gpu_memory_estimate=gpu_memory_estimate,
                        ),
                    )
        if generate_input_only:
            return outputs
        if not load_results:
            return [path for run_paths in outputs for path in run_paths]
        return np.concatenate(outputs, axis=0)

    def _kerf_follows_the_batch_binary(
        self, *, n_transmits: int, max_members_per_run: int | None
    ) -> bool:
        """Return whether the kerf of the transducer must be decided on the batch binary.

        This is so when the Solver's source is the transducer's and requests a kerf hold, the
        batch binary is a different binary downloaded by default, and the batch runs on it.
        """
        return (
            self._source_is_the_transducers
            and self.transducer.hold_kerf
            and self._uses_default_binary
            and n_transmits > 1
            and max_members_per_run != 1
        )

    def _pad_to_longest_drive(self, sources: Sequence[fullwave.Source]) -> list[fullwave.Source]:
        """Return the transmits with every signal padded with zeros to the longest drive.

        The longest drive is the longest signal among the transmits and the Solver's
        source. The transmits are copied; the given sources stay as they are.

        Parameters
        ----------
        sources : Sequence[fullwave.Source]
            The transmits, in order.

        Returns
        -------
        list[fullwave.Source]
            The transmits, with signals of equal length.

        """
        names = ("p0", "p0_additive", "u0", "v0", "w0")
        reference = [self.source] if getattr(self, "source", None) is not None else []
        padded = []
        for source in sources:
            member = copy.copy(source)
            for name in names:
                signal = getattr(member, name, None)
                if signal is None:
                    continue
                length = max(
                    np.shape(getattr(other, name, None))[-1]
                    for other in [*sources, *reference]
                    if getattr(other, name, None) is not None
                )
                if np.shape(signal)[-1] < length:
                    pad = [(0, 0)] * (np.ndim(signal) - 1) + [(0, length - np.shape(signal)[-1])]
                    setattr(member, name, np.pad(signal, pad))
            padded.append(member)
        return padded

    def _batch_members(self, sources: Sequence[fullwave.Source]) -> list[fullwave.Source]:
        """Check the transmits of a batch against the Solver's source and return them.

        The Solver's source_type is applied to every transmit, as it is to the Solver's
        source.

        Parameters
        ----------
        sources : Sequence[fullwave.Source]
            The transmits, in order.

        Returns
        -------
        list[fullwave.Source]
            The transmits, converted to the Solver's source type.

        Raises
        ------
        ValueError
            If there is no transmit, or a transmit does not match the Solver's source.
        NotImplementedError
            For a 3D grid.

        """
        if self.is_3d:
            error_msg = "run_batch supports 2D simulations only."
            logger.error(error_msg)
            raise NotImplementedError(error_msg)
        if len(sources) == 0:
            error_msg = "run_batch needs at least one source."
            logger.error(error_msg)
            raise ValueError(error_msg)
        members = []
        for index, source in enumerate(sources):
            member = source
            if is_soft(self.source_type):
                member = as_additive_source(
                    source,
                    self.grid,
                    self.medium,
                    use_exponential_attenuation=self.use_exponential_attenuation,
                )
            mismatch = self._batch_member_mismatch(member)
            if mismatch is not None:
                error_msg = (
                    f"source {index} of the batch does not match the Solver's source: "
                    f"{mismatch}. The transmits of a batch share the source coordinates and "
                    "differ only in their signals."
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
            members.append(member)
        return members

    def _batch_member_mismatch(self, member: fullwave.Source) -> str | None:
        """Return how a transmit differs from the Solver's source, or None if it matches.

        Parameters
        ----------
        member : fullwave.Source
            One transmit of a batch.

        Returns
        -------
        str | None
            A description of the first difference, or None.

        """
        if tuple(member.grid_shape) != tuple(self.source.grid_shape):
            return f"grid shape {member.grid_shape} != {self.source.grid_shape}"
        for kind, signal, coords in (
            ("pressure", "icmat", "incoords"),
            ("additive pressure", "p0_additive", "incoords_add"),
            ("u velocity", "u0", "incoords_u"),
            ("v velocity", "v0", "incoords_v"),
            ("w velocity", "w0", "incoords_w"),
        ):
            expected = getattr(self.source, signal, None)
            found = getattr(member, signal, None)
            if (expected is None) != (found is None):
                return f"the {kind} signal is present in only one of them"
            if expected is None:
                continue
            if (
                np.shape(found)[:-1] != np.shape(expected)[:-1]
                or np.shape(found)[-1] < np.shape(expected)[-1]
            ):
                return f"the {kind} signal shape {np.shape(found)} != {np.shape(expected)}"
            expected_coords = getattr(self.source, coords, None)
            found_coords = getattr(member, coords, None)
            if (expected_coords is None) != (found_coords is None) or (
                expected_coords is not None
                and not np.array_equal(np.asarray(found_coords), np.asarray(expected_coords))
            ):
                return f"the {kind} coordinates differ"
        if not np.array_equal(member.kerf_coords, self.source.kerf_coords):
            return "the kerf coordinates differ"
        return None

    def _batch_binary(self) -> Path:
        """Return the binary for a simulation of several transmits.

        Without a binary from the user, this is the batch binary of the same model and
        CUDA version as the Solver's binary, downloaded on first use.
        A binary without batch support reads only the first transmit's signals,
        so its output would look valid and be wrong for every other transmit.

        Returns
        -------
        Path
            The batch binary.

        Raises
        ------
        ValueError
            If the user's binary file name does not contain "batch".
        NotImplementedError
            If velocity output is requested (OUTPUT_VELOCITY=1).

        """
        if os.environ.get("OUTPUT_VELOCITY") == "1":
            error_msg = (
                "velocity output (OUTPUT_VELOCITY=1) is not supported for several "
                "transmits in one simulation. Set max_members_per_run=1."
            )
            logger.error(error_msg)
            raise NotImplementedError(error_msg)
        if self._uses_default_binary:
            local_path = _retrieve_fullwave_simulation_path(
                use_gpu=self.use_gpu,
                is_3d=self.is_3d,
                use_exponential_attenuation=self.use_exponential_attenuation,
                use_isotropic_relaxation=self.use_isotropic_relaxation,
                batch=True,
            )
            return ensure_binary(local_path)
        name = Path(self.path_fullwave_simulation_bin).name
        if "batch" not in name:
            error_msg = (
                f"the binary {name} cannot run several transmits in one simulation. "
                "Pass a batch binary (its file name contains 'batch') as "
                "path_fullwave_simulation_bin, or set max_members_per_run=1."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        return Path(self.path_fullwave_simulation_bin)

    def _check_binary_reads_the_run_inputs(self, *, binary: Path) -> None:
        """Refuse a binary that cannot hold the source, the kerf or partly reflecting air cells.

        Parameters
        ----------
        binary : Path
            The binary that runs the simulation.

        """
        holds_source = (
            is_hard_held(self.source_type)
            and self.source.n_sources > 0
            and self.source.icmat.shape[1] < self.grid.nt
        )
        if holds_source:
            check_binary_holds_source(binary)
        if self.source.n_kerf:
            check_binary_holds_kerf(binary)
        if _has_partly_reflecting_air(medium=self.medium):
            check_binary_holds_partial_cells(binary)

    @contextlib.contextmanager
    def _binary_in_use(self, binary: Path) -> Iterator[None]:
        """Run the simulations of the block on ``binary``, then restore the Solver's binary.

        Parameters
        ----------
        binary : Path
            The binary for the simulations of the block.

        Yields
        ------
        None
            Control to the block.

        """
        previous = self.path_fullwave_simulation_bin, self.fullwave_launcher
        if binary != self.path_fullwave_simulation_bin:
            self.path_fullwave_simulation_bin = binary
            self.fullwave_launcher = self.fullwave_launcher.with_binary(binary)
        try:
            yield
        finally:
            self.path_fullwave_simulation_bin, self.fullwave_launcher = previous

    def _members_per_run(
        self,
        n_members: int,
        max_members_per_run: int | None,
        sensor: fullwave.Sensor,
    ) -> int:
        """Return the number of transmits in one simulation of a batch.

        Parameters
        ----------
        n_members : int
            The number of transmits in the batch.
        max_members_per_run : int | None
            The user's limit, or None to size from the GPU memory estimate.
        sensor : fullwave.Sensor
            The sensor written to the input files.

        Returns
        -------
        int
            Between 1 and n_members.

        Raises
        ------
        ValueError
            If max_members_per_run is smaller than 1.

        """
        if max_members_per_run is not None:
            if max_members_per_run < 1:
                error_msg = f"max_members_per_run must be 1 or more, not {max_members_per_run}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            return min(n_members, max_members_per_run)
        fit = self._members_that_fit(sensor)
        if fit is None:
            logger.warning(
                "The free GPU memory could not be read, so up to %d transmits run in one "
                "simulation. Set max_members_per_run to limit it.",
                DEFAULT_MAX_MEMBERS_PER_RUN,
            )
            return min(n_members, DEFAULT_MAX_MEMBERS_PER_RUN)
        if fit < 1:
            logger.warning(
                "The GPU memory estimate of one transmit exceeds the free GPU memory. "
                "The transmits run one per simulation.",
            )
            return 1
        logger.info("The free GPU memory fits about %d transmits per simulation.", fit)
        return min(n_members, fit, DEFAULT_MAX_MEMBERS_PER_RUN)

    def _members_that_fit(self, sensor: fullwave.Sensor) -> int | None:
        """Return how many transmits the GPU memory estimate fits into the free memory.

        The estimate of one GPU grows by the same amount for each transmit. The count is the
        smallest over the GPUs.

        Parameters
        ----------
        sensor : fullwave.Sensor
            The sensor written to the input files.

        Returns
        -------
        int | None
            The count, or None when the free memory cannot be read.

        """
        free = free_gpu_memory_bytes(self.fullwave_launcher.cuda_device_id.split(","))
        if free is None:
            return None
        one = self._gpu_memory_bytes(sensor, n_members=1)
        two = self._gpu_memory_bytes(sensor, n_members=2)
        counts = []
        for (device, one_bytes, *_), (_, two_bytes, *_) in zip(one, two, strict=True):
            per_member_bytes = max(two_bytes - one_bytes, 1)
            counts.append(
                members_that_fit(
                    free_bytes=free.get(device, 0),
                    shared_bytes=one_bytes - per_member_bytes,
                    per_member_bytes=per_member_bytes,
                )
            )
        return min(counts)

    def _estimate_gpu_memory(
        self,
        sensor: fullwave.Sensor,
        n_members: int = 1,
    ) -> None:
        """Estimate and log GPU memory usage per device.

        Provides a pre-launch estimate so users can verify that the simulation
        fits in GPU memory before the binary starts allocating.

        Parameters
        ----------
        sensor : fullwave.Sensor
            The sensor that will actually be written to the input files (may
            differ from ``self.sensor`` when ``record_whole_domain=True``).
        n_members : int
            The number of transmits in the simulation (a batch has more than one).

        """
        # show that this is an experimental feature
        logger.info("Estimating GPU memory usage... (experimental feature, may be inaccurate)")
        gib = 1024.0**3
        mode = "exponential" if self.use_exponential_attenuation else "relaxation"
        saving = ", save_gpu_memory=True" if self.save_gpu_memory else ""
        if n_members > 1:
            saving += f", batch of {n_members} transmits"
        for dev_id, total, depth_this, halo, lateral in self._gpu_memory_bytes(
            sensor,
            n_members=n_members,
        ):
            logger.info(
                "GPU memory estimate [GPU %s] (%s mode%s): "
                "%.2f GiB  (depth=%d +%d halo, lateral=%d)",
                dev_id,
                mode,
                saving,
                total / gib,
                depth_this,
                halo,
                lateral,
            )

    def _gpu_memory_bytes(
        self,
        sensor: fullwave.Sensor,
        n_members: int = 1,
    ) -> list[tuple[str, int, int, int, int]]:
        """Return the estimated GPU memory of each device.

        Parameters
        ----------
        sensor : fullwave.Sensor
            The sensor written to the input files.
        n_members : int
            The number of transmits in the simulation.

        Returns
        -------
        list[tuple[str, int, int, int, int]]
            For each device: its id, the estimated bytes, its depth, its halo depth
            and the lateral size.

        """
        device_ids = self.fullwave_launcher.cuda_device_id.split(",")
        n_gpus = len(device_ids)

        grid = self.pml_builder.extended_grid
        source = self.pml_builder.extended_source
        medium = self.pml_builder.extended_medium

        depth = grid.nx
        lateral = grid.ny * grid.nz if self.is_3d else grid.ny
        halo_depth = 8

        float_bytes = 4
        int_bytes = 4

        c_map = medium.sound_speed
        c_range = int(np.rint(c_map.max()) - np.rint(c_map.min()))
        n_deriv_levels = 1 if c_range == 0 else c_range + 1

        n_source_timesteps = source.icmat.shape[1]

        base_depth = depth // n_gpus
        remainder = depth % n_gpus

        box, hole = (None, None)
        if not self.use_exponential_attenuation:
            box, hole = self._relaxation_regions(medium)
        # Every GPU holds every source matrix and every zero pressure coordinate.
        source_points = sum(
            getattr(source, name, 0) or 0
            for name in ("n_sources", "n_sources_add", "n_sources_u", "n_sources_v", "n_sources_w")
        )
        body_start = 0
        estimates = []

        for rank, dev_id in enumerate(device_ids):
            depth_this = base_depth + (1 if rank < remainder else 0)

            if n_gpus == 1:
                n_halo_sides = 0
            elif rank == 0 or rank == n_gpus - 1:
                n_halo_sides = 1
            else:
                n_halo_sides = 2
            local_depth = depth_this + n_halo_sides * halo_depth
            slab = local_depth * lateral
            low = max(body_start - (halo_depth if rank > 0 else 0), 0)
            high = min(body_start + depth_this + (halo_depth if rank < n_gpus - 1 else 0), depth)
            body_start += depth_this

            n_sources = max(source.n_sources // n_gpus, 0)
            n_sensors = max(sensor.n_sensors // n_gpus, 0)

            if self.use_exponential_attenuation:
                total = self._mem_exponential(
                    slab,
                    n_deriv_levels,
                    n_sources,
                    n_source_timesteps,
                    save_gpu_memory=self.save_gpu_memory,
                    n_sensors=n_sensors,
                    float_bytes=float_bytes,
                    int_bytes=int_bytes,
                    is_3d=self.is_3d,
                    n_members=n_members,
                )
            else:
                band, interior = self._band_and_interior(low, high, grid.shape, box, hole)
                total = self._mem_relaxation(
                    slab,
                    n_deriv_levels,
                    source_points,
                    n_source_timesteps,
                    save_gpu_memory=self.save_gpu_memory,
                    n_air=medium.n_air,
                    n_sensors=n_sensors,
                    n_relax=self.n_relax_mechanisms,
                    float_bytes=float_bytes,
                    int_bytes=int_bytes,
                    is_3d=self.is_3d,
                    band=band,
                    interior=interior,
                    n_members=n_members,
                )

            estimates.append(
                (dev_id.strip(), total, depth_this, n_halo_sides * halo_depth, lateral),
            )
        return estimates

    @staticmethod
    def _mem_exponential(
        slab: int,
        n_deriv_levels: int,
        n_sources: int,
        n_source_timesteps: int,
        *,
        save_gpu_memory: bool,
        n_sensors: int,
        float_bytes: int,
        int_bytes: int,
        is_3d: bool,
        n_members: int = 1,
    ) -> int:
        """Return estimated GPU bytes for exponential-attenuation solver.

        Parameters
        ----------
        slab : int
            Grid points per GPU slab (local_depth * lateral).
        n_deriv_levels : int
            Number of derivative-map levels.
        n_sources : int
            Approximate source count on this GPU.
        n_source_timesteps : int
            Number of source time steps.
        save_gpu_memory : bool
            Whether memory-saving mode is active.
        n_sensors : int
            Approximate sensor count on this GPU.
        float_bytes : int
            Bytes per float (4).
        int_bytes : int
            Bytes per int (4).
        is_3d: bool,
            Whether the simulation is 3D (affects sensor memory).
        n_members : int
            The number of transmits in the simulation. Each one holds its own wave fields,
            source signals and recorded frame.

        Returns
        -------
        int
            Total estimated bytes.

        """
        fb = float_bytes
        ib = int_bytes
        ndim = 3 if is_3d else 2
        n_fields = 4 if is_3d else 3  # p, u, [v], w

        # wave fields: n_fields pairs x 2 time levels
        mem = n_fields * 2 * slab * fb * n_members
        # material: rho + K + beta + a_exp
        mem += 4 * slab * fb
        # derivative maps (dmap + dcmap)
        mem += 9 * 2 * n_deriv_levels * fb + slab * ib
        # source (icmat + coords)
        if n_sources > 0:
            samples = n_sources if save_gpu_memory else n_sources * n_source_timesteps
            mem += samples * fb * n_members
            mem += ndim * n_sources * ib
        # sensor (genoutframe + coordsout_local + p_idx_array)
        if n_sensors > 0:
            mem += n_sensors * fb * n_members
            mem += (ndim + 1) * n_sensors * ib
            mem += n_sensors * ib
        return mem

    @staticmethod
    def _mem_relaxation(
        slab: int,
        n_deriv_levels: int,
        n_sources: int,
        n_source_timesteps: int,
        *,
        save_gpu_memory: bool,
        n_air: int,
        n_sensors: int,
        n_relax: int,
        float_bytes: int,
        int_bytes: int,
        is_3d: bool,
        band: int | None = None,
        interior: int | None = None,
        n_members: int = 1,
    ) -> int:
        """Return estimated GPU bytes for the relaxation (power-law) solver.

        The count follows the allocation of the region trimmed kernel, the same
        count as ``nrelax_device_bytes`` in the solver's ``gpu_memory_nrelax.cuh``.
        Over the whole slab the card holds the pressure and one velocity for each
        axis at two time levels, ``kappa_x2``, ``rho``, ``K``, the two finite
        amplitude maps and ``dcmap``, and mechanism 1 of the pressure memory, its
        ``a``, ``b`` and one memory variable for each axis. The mechanisms above
        the first hold the same over the interior box alone, and the momentum
        absorbing layer holds its ``a``, ``b`` and one memory variable for each
        axis over the band around the hole alone.

        Parameters
        ----------
        slab : int
            Grid points per GPU slab (local_depth * lateral).
        n_deriv_levels : int
            Number of derivative-map levels.
        n_sources : int
            Source points this GPU holds, summed over every source kind.
        n_source_timesteps : int
            Number of source time steps.
        save_gpu_memory : bool
            Whether memory-saving mode is active.
        n_air : int
            Number of zero-pressure (air) coordinates on this GPU.
        n_sensors : int
            Approximate sensor count on this GPU.
        n_relax : int
            Number of relaxation mechanisms.
        float_bytes : int
            Bytes per float (4).
        int_bytes : int
            Bytes per int (4).
        is_3d : bool
            Whether the simulation is 3D.
        band : int | None
            Grid points of the momentum layer band on this GPU. None takes the slab.
        interior : int | None
            Grid points of this GPU's share of the interior box of the mechanisms
            above the first. None takes the slab.
        n_members : int
            The number of transmits in the simulation. Each one holds its own wave fields,
            memory variables, source signals and recorded frame; the medium and the
            coefficients are held once.

        Returns
        -------
        int
            Total estimated bytes.

        """
        fb = float_bytes
        ib = int_bytes
        axes = 3 if is_3d else 2
        band = slab if band is None else band
        interior = slab if interior is None else interior
        # Each mechanism holds a and b (shared) and one memory variable per axis (per member).
        per_mechanism = 2 + axes * n_members
        mechanism_cells = slab + max(n_relax - 1, 0) * interior + band

        mem = 2 * (axes + 1) * slab * fb * n_members
        mem += 5 * slab * fb
        mem += slab * ib
        mem += per_mechanism * mechanism_cells * fb
        mem += 9 * 2 * n_deriv_levels * fb
        if n_sources > 0:
            samples = n_sources if save_gpu_memory else n_sources * n_source_timesteps
            mem += samples * fb * n_members + axes * n_sources * ib
        if n_air > 0:
            mem += axes * n_air * ib
        if n_sensors > 0:
            mem += n_sensors * (fb * n_members + (axes + 2) * ib)
        return mem

    @staticmethod
    def _center_line_span(values: NDArray, axis: int, *, zeros: bool) -> tuple[int, int]:
        """Return the first and one past the last index of a map's center line along one axis.

        Parameters
        ----------
        values : NDArray
            The map, on the host or on the GPU.
        axis : int
            The axis the line runs along. The other axes sit at their centers.
        zeros : bool
            True spans the zero cells, False the nonzero cells.

        Returns
        -------
        tuple[int, int]
            The span, empty as ``(0, 0)`` when no cell matches.

        """
        index = tuple(
            slice(None) if a == axis else size // 2 for a, size in enumerate(values.shape)
        )
        line = values[index]
        line = line.get() if hasattr(line, "get") else np.asarray(line)
        found = np.flatnonzero(line == 0 if zeros else line != 0)
        if found.size == 0:
            return (0, 0)
        return (int(found[0]), int(found[-1]) + 1)

    def _relaxation_regions(
        self,
        medium: fullwave.MediumRelaxationMaps,
    ) -> tuple[list[tuple[int, int]] | None, list[tuple[int, int]] | None]:
        """Return the interior box and the momentum layer hole the kernel will measure.

        The kernel stores every mechanism above the first over the box where its
        ``a`` is nonzero, and the momentum absorbing layer over the band around the
        box where the first momentum ``a`` is zero. Both are read here along the
        center lines of each axis, which is how the kernel finds the hole, and a
        clean box shape is assumed for both.

        Parameters
        ----------
        medium : fullwave.MediumRelaxationMaps
            The extended medium after the absorbing layer is built.

        Returns
        -------
        tuple
            The box and the hole as one ``(start, end)`` span for each axis. None
            stands for a map the medium does not carry, which counts as the whole
            slab.

        """
        maps = medium.relaxation_param_dict_for_fw2
        box_maps = [maps.get(f"a_pml_u{nu}") for nu in range(2, self.n_relax_mechanisms + 1)]
        box_maps = [values for values in box_maps if values is not None]
        box = None
        if self.n_relax_mechanisms > 1 and len(box_maps) == self.n_relax_mechanisms - 1:
            box = []
            for axis in range(box_maps[0].ndim):
                spans = [self._center_line_span(values, axis, zeros=False) for values in box_maps]
                spans = [span for span in spans if span[1] > span[0]]
                box.append(
                    (min(s for s, _ in spans), max(e for _, e in spans)) if spans else (0, 0)
                )
        hole = None
        if maps.get("a_pml_x1") is not None:
            values = maps["a_pml_x1"]
            hole = [self._center_line_span(values, axis, zeros=True) for axis in range(values.ndim)]
            if any(end <= start for start, end in hole):
                hole = [(0, 0)] * values.ndim
        return box, hole

    @staticmethod
    def _band_and_interior(
        low: int,
        high: int,
        shape: tuple[int, ...],
        box: list[tuple[int, int]] | None,
        hole: list[tuple[int, int]] | None,
    ) -> tuple[int, int]:
        """Return one GPU's band and interior box cells, as the kernel counts them.

        Parameters
        ----------
        low : int
            The first grid row the GPU holds, its halo included.
        high : int
            One past the last grid row the GPU holds, its halo included.
        shape : tuple[int, ...]
            The extended grid shape.
        box : list[tuple[int, int]] | None
            The interior box, one span for each axis, or None for the whole slab.
        hole : list[tuple[int, int]] | None
            The momentum layer hole, one span for each axis, or None for the whole slab.

        Returns
        -------
        tuple[int, int]
            The band cells and the interior cells of this GPU.

        """
        rows = high - low
        lateral = int(np.prod(shape[1:]))
        if box is None:
            interior = rows * lateral
        else:
            box_rows = max(0, min(high, box[0][1]) - max(low, box[0][0]))
            interior = box_rows * int(np.prod([end - start for start, end in box[1:]]))
        if hole is None:
            return rows * lateral, interior
        hole_low = min(max(hole[0][0] - low, 0), rows)
        hole_high = max(min(max(hole[0][1] - low, 0), rows), hole_low)
        hole_rows = hole_high - hole_low
        band = (rows - hole_rows) * lateral
        hole_columns = hole[1][1] - hole[1][0]
        strip_columns = shape[1] - hole_columns
        if len(shape) == 3:
            strip_depths = shape[2] - (hole[2][1] - hole[2][0])
            band += hole_rows * (strip_columns * shape[2] + hole_columns * strip_depths)
        else:
            band += hole_rows * strip_columns
        return band, interior

    def print_info(self) -> None:
        """Print the Solver instance information."""
        print(str(self))

    def summary(self) -> None:
        """Alias for print_info."""
        self.print_info()

    def __str__(self) -> str:
        """Return a string representation of the Solver instance.

        Returns
        -------
        str
            A formatted string containing the Solver's attributes.

        """
        n_transition_layer = (
            self.pml_builder.n_transition_layer
            if hasattr(self.pml_builder, "n_transition_layer")
            else 0
        )
        return (
            f"\nSolver(\n"
            f"  version={fullwave.__version__}\n"
            f"  work_dir={self.work_dir}\n\n"
            f"  medium={self.medium}\n"
            f"  source={self.source}\n"
            f"  sensor={self.sensor}\n"
            f"  transducer={self.transducer}\n\n"
            f"  path_fullwave_simulation_bin={self.path_fullwave_simulation_bin}\n"
            f"  use_pml={self.use_pml}\n"
            f"  pml_thickness_px={self.pml_builder.n_pml_layer}\n"
            f"  n_transition_layer={n_transition_layer}\n"
            f"  is_3d={self.is_3d}\n"
            f"  use_gpu={self.use_gpu}\n"
            f"  use_exponential_attenuation={self.use_exponential_attenuation}\n"
            f"  use_isotropic_relaxation={self.use_isotropic_relaxation}\n"
            f")"
        )

    def __repr__(self) -> str:
        """Return a string representation of the Solver instance.

        Returns
        -------
        str
            A formatted string containing the Solver's attributes.

        """
        return self.__str__()
