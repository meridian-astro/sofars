from typing import Literal, TypeAlias
import numpy as np
from numpy.typing import NDArray

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_OnError: TypeAlias = Literal["raise", "nan"]

def fk425(
    r1950: float,
    d1950: float,
    dr1950: float,
    dd1950: float,
    p1950: float,
    v1950: float,
) -> tuple[float, float, float, float, float, float]: ...
def fk425_batch(
    r1950: _FloatOrArray,
    d1950: _FloatOrArray,
    dr1950: _FloatOrArray,
    dd1950: _FloatOrArray,
    p1950: _FloatOrArray,
    v1950: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def fk45z(r1950: float, d1950: float, bepoch: float) -> tuple[float, float]: ...
def fk45z_batch(
    r1950: _FloatOrArray,
    d1950: _FloatOrArray,
    bepoch: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def fk524(
    r2000: float,
    d2000: float,
    dr2000: float,
    dd2000: float,
    p2000: float,
    v2000: float,
) -> tuple[float, float, float, float, float, float]: ...
def fk524_batch(
    r2000: _FloatOrArray,
    d2000: _FloatOrArray,
    dr2000: _FloatOrArray,
    dd2000: _FloatOrArray,
    p2000: _FloatOrArray,
    v2000: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def fk52h(
    r5: float,
    d5: float,
    dr5: float,
    dd5: float,
    px5: float,
    rv5: float,
) -> tuple[float, float, float, float, float, float]: ...
def fk52h_batch(
    r5: _FloatOrArray,
    d5: _FloatOrArray,
    dr5: _FloatOrArray,
    dd5: _FloatOrArray,
    px5: _FloatOrArray,
    rv5: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def fk54z(r2000: float, d2000: float, bepoch: float) -> tuple[float, float, float, float]: ...
def fk54z_batch(
    r2000: _FloatOrArray,
    d2000: _FloatOrArray,
    bepoch: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def fk5hip() -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def fk5hz(r5: float, d5: float, date1: float, date2: float) -> tuple[float, float]: ...
def fk5hz_batch(
    r5: _FloatOrArray,
    d5: _FloatOrArray,
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def h2fk5(
    rh: float,
    dh: float,
    drh: float,
    ddh: float,
    pxh: float,
    rvh: float,
) -> tuple[float, float, float, float, float, float]: ...
def h2fk5_batch(
    rh: _FloatOrArray,
    dh: _FloatOrArray,
    drh: _FloatOrArray,
    ddh: _FloatOrArray,
    pxh: _FloatOrArray,
    rvh: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def hfk5z(rh: float, dh: float, date1: float, date2: float) -> tuple[float, float, float, float]: ...
def hfk5z_batch(
    rh: _FloatOrArray,
    dh: _FloatOrArray,
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

__all__ = [
    "fk425",
    "fk425_batch",
    "fk45z",
    "fk45z_batch",
    "fk524",
    "fk524_batch",
    "fk52h",
    "fk52h_batch",
    "fk54z",
    "fk54z_batch",
    "fk5hip",
    "fk5hz",
    "fk5hz_batch",
    "h2fk5",
    "h2fk5_batch",
    "hfk5z",
    "hfk5z_batch",
]
