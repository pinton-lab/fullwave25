"""Convert between the reflection of a partly reflecting cell and the hold fraction it needs.

After every pressure update the solver multiplies the pressure of a partly reflecting cell by
``1 - h``, with the hold fraction ``h`` in [0, 1]. For a sheet one cell thick and a normal
plane wave this acts as a pressure sink, and its low-frequency reflection coefficient is

    g = h / ((1 - h) C),    R = -g / (2 + g),

with the local Courant number ``C = cfl * c / c0`` of the cell (``c`` its sound speed). The
inverse is ``g = -2 R / (1 + R)``, ``h = g C / (1 + g C)``. ``R = -1`` gives ``h = 1``, a
pressure-release cell like an air cell. The density does not enter.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def hold_fraction_from_reflection(
    *, reflection: ArrayLike, courant: ArrayLike
) -> NDArray[np.float64]:
    """Return the hold fraction h that gives a one-cell sheet the reflection R.

    Parameters
    ----------
    reflection : ArrayLike
        Reflection coefficients R in [-1, 0).
    courant : ArrayLike
        Local Courant numbers ``C = cfl * c / c0`` of the cells.

    Returns
    -------
    NDArray[np.float64]
        ``h = -2 R C / (1 + R - 2 R C)``, the same as ``h = g C / (1 + g C)`` with
        ``g = -2 R / (1 + R)``; R = -1 gives h = 1.

    Raises
    ------
    ValueError
        When a reflection is NaN or outside [-1, 0).

    """
    reflection = np.asarray(reflection, dtype=np.float64)
    if not ((reflection >= -1.0) & (reflection < 0.0)).all():
        error_msg = "every reflection R must lie in [-1, 0)"
        raise ValueError(error_msg)
    courant = np.asarray(courant, dtype=np.float64)
    return -2.0 * reflection * courant / (1.0 + reflection - 2.0 * reflection * courant)


def reflection_from_hold_fraction(
    *, hold_fraction: ArrayLike, courant: ArrayLike
) -> NDArray[np.float64]:
    """Return the reflection R of a one-cell sheet held with the hold fraction h.

    Parameters
    ----------
    hold_fraction : ArrayLike
        Hold fractions h in [0, 1].
    courant : ArrayLike
        Local Courant numbers ``C = cfl * c / c0`` of the cells.

    Returns
    -------
    NDArray[np.float64]
        ``R = -h / (h + 2 (1 - h) C)``, the same as ``R = -g / (2 + g)`` with
        ``g = h / ((1 - h) C)``; h = 1 gives R = -1.

    """
    hold_fraction = np.asarray(hold_fraction, dtype=np.float64)
    courant = np.asarray(courant, dtype=np.float64)
    return -hold_fraction / (hold_fraction + 2.0 * (1.0 - hold_fraction) * courant)
