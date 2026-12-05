from collections.abc import Sequence
from typing import TypeAlias
import numpy as np
from numpy.typing import NDArray

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_Mat3Like: TypeAlias = Sequence[Sequence[float]] | NDArray[np.float64]

def ee00(date1: float, date2: float, epsa: float, dpsi: float) -> float: ...
def ee00_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    epsa: _FloatOrArray,
    dpsi: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def ee00a(date1: float, date2: float) -> float: ...
def ee00a_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def ee00b(date1: float, date2: float) -> float: ...
def ee00b_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def ee06a(date1: float, date2: float) -> float: ...
def ee06a_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def eect00(date1: float, date2: float) -> float: ...
def eect00_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def eqeq94(date1: float, date2: float) -> float: ...
def eqeq94_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def era00(dj1: float, dj2: float) -> float: ...
def era00_batch(
    dj1: _FloatOrArray,
    dj2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def gmst00(uta: float, utb: float, tta: float, ttb: float) -> float: ...
def gmst00_batch(
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def gmst06(uta: float, utb: float, tta: float, ttb: float) -> float: ...
def gmst06_batch(
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def gmst82(dj1: float, dj2: float) -> float: ...
def gmst82_batch(
    dj1: _FloatOrArray,
    dj2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def gst00a(uta: float, utb: float, tta: float, ttb: float) -> float: ...
def gst00a_batch(
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def gst00b(uta: float, utb: float) -> float: ...
def gst00b_batch(
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def gst06(uta: float, utb: float, tta: float, ttb: float, rnpb: _Mat3Like) -> float: ...
def gst06a(uta: float, utb: float, tta: float, ttb: float) -> float: ...
def gst06a_batch(
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def gst94(uta: float, utb: float) -> float: ...
def gst94_batch(
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...

__all__ = [
    "ee00",
    "ee00_batch",
    "ee00a",
    "ee00a_batch",
    "ee00b",
    "ee00b_batch",
    "ee06a",
    "ee06a_batch",
    "eect00",
    "eect00_batch",
    "eqeq94",
    "eqeq94_batch",
    "era00",
    "era00_batch",
    "gmst00",
    "gmst00_batch",
    "gmst06",
    "gmst06_batch",
    "gmst82",
    "gmst82_batch",
    "gst00a",
    "gst00a_batch",
    "gst00b",
    "gst00b_batch",
    "gst06",
    "gst06a",
    "gst06a_batch",
    "gst94",
    "gst94_batch",
]
