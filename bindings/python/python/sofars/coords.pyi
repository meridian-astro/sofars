from collections.abc import Sequence
from typing import TypeAlias
import numpy as np
from numpy.typing import NDArray

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_Vec3Like: TypeAlias = Sequence[float] | NDArray[np.float64]

def ae2hd(az: float, el: float, phi: float) -> tuple[float, float]: ...
def ae2hd_batch(
    az: _FloatOrArray,
    el: _FloatOrArray,
    phi: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def eceq06(date1: float, date2: float, dl: float, db: float) -> tuple[float, float]: ...
def eceq06_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    dl: _FloatOrArray,
    db: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def ecm06(date1: float, date2: float) -> NDArray[np.float64]: ...
def eform(n: int) -> tuple[float, float]: ...
def eqec06(date1: float, date2: float, dr: float, dd: float) -> tuple[float, float]: ...
def eqec06_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    dr: _FloatOrArray,
    dd: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def g2icrs(dl: float, db: float) -> tuple[float, float]: ...
def g2icrs_batch(
    dl: _FloatOrArray,
    db: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def gc2gd(n: int, xyz: _Vec3Like) -> tuple[float, float, float]: ...
def gc2gde(a: float, f: float, xyz: _Vec3Like) -> tuple[float, float, float]: ...
def gd2gc(n: int, elong: float, phi: float, height: float) -> NDArray[np.float64]: ...
def gd2gce(a: float, f: float, elong: float, phi: float, height: float) -> NDArray[np.float64]: ...
def hd2ae(ha: float, dec: float, phi: float) -> tuple[float, float]: ...
def hd2ae_batch(
    ha: _FloatOrArray,
    dec: _FloatOrArray,
    phi: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def hd2pa(ha: float, dec: float, phi: float) -> float: ...
def hd2pa_batch(
    ha: _FloatOrArray,
    dec: _FloatOrArray,
    phi: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def icrs2g(dr: float, dd: float) -> tuple[float, float]: ...
def icrs2g_batch(
    dr: _FloatOrArray,
    dd: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def lteceq(epj: float, dl: float, db: float) -> tuple[float, float]: ...
def lteceq_batch(
    epj: _FloatOrArray,
    dl: _FloatOrArray,
    db: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def ltecm(epj: float) -> NDArray[np.float64]: ...
def lteqec(epj: float, dr: float, dd: float) -> tuple[float, float]: ...
def lteqec_batch(
    epj: _FloatOrArray,
    dr: _FloatOrArray,
    dd: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

__all__ = [
    "ae2hd",
    "ae2hd_batch",
    "eceq06",
    "eceq06_batch",
    "ecm06",
    "eform",
    "eqec06",
    "eqec06_batch",
    "g2icrs",
    "g2icrs_batch",
    "gc2gd",
    "gc2gde",
    "gd2gc",
    "gd2gce",
    "hd2ae",
    "hd2ae_batch",
    "hd2pa",
    "hd2pa_batch",
    "icrs2g",
    "icrs2g_batch",
    "lteceq",
    "lteceq_batch",
    "ltecm",
    "lteqec",
    "lteqec_batch",
]
