from collections.abc import Sequence
from typing import TypeAlias
import numpy as np
from numpy.typing import NDArray

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_Vec3Like: TypeAlias = Sequence[float] | NDArray[np.float64]

def tpors(xi: float, eta: float, a: float, b: float) -> tuple[float, float, float, float, int]: ...
def tpors_batch(
    xi: _FloatOrArray,
    eta: _FloatOrArray,
    a: _FloatOrArray,
    b: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int32],
]: ...
def tporv(
    xi: float,
    eta: float,
    v: _Vec3Like,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]: ...
def tpsts(xi: float, eta: float, a0: float, b0: float) -> tuple[float, float]: ...
def tpsts_batch(
    xi: _FloatOrArray,
    eta: _FloatOrArray,
    a0: _FloatOrArray,
    b0: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def tpstv(xi: float, eta: float, v0: _Vec3Like) -> NDArray[np.float64]: ...
def tpxes(a: float, b: float, a0: float, b0: float) -> tuple[float, float, int]: ...
def tpxes_batch(
    a: _FloatOrArray,
    b: _FloatOrArray,
    a0: _FloatOrArray,
    b0: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]: ...
def tpxev(v: _Vec3Like, v0: _Vec3Like) -> tuple[float, float, int]: ...

__all__ = [
    "tpors",
    "tpors_batch",
    "tporv",
    "tpsts",
    "tpsts_batch",
    "tpstv",
    "tpxes",
    "tpxes_batch",
    "tpxev",
]
