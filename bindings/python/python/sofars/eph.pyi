from typing import Literal, TypeAlias
import numpy as np
from numpy.typing import NDArray

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_OnError: TypeAlias = Literal["raise", "nan"]

def epv00(date1: float, date2: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def epv00_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def moon98(date1: float, date2: float) -> NDArray[np.float64]: ...
def moon98_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def plan94(date1: float, date2: float, np: int) -> tuple[NDArray[np.float64], int]: ...
def plan94_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    np: int,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.int32]]: ...

__all__ = [
    "epv00",
    "epv00_batch",
    "moon98",
    "moon98_batch",
    "plan94",
    "plan94_batch",
]
