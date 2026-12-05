from typing import Literal, TypeAlias
import numpy as np
from numpy.typing import NDArray

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_OnError: TypeAlias = Literal["raise", "nan"]

def d2dtf(scale: str, ndp: int, d1: float, d2: float) -> tuple[int, int, int, tuple[int, int, int, int]]: ...
def dat(iy: int, im: int, id: int, fd: float) -> float: ...
def dtdb(date1: float, date2: float, ut: float, elong: float, u: float, v: float) -> float: ...
def dtdb_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    ut: _FloatOrArray,
    elong: _FloatOrArray,
    u: _FloatOrArray,
    v: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def dtf2d(scale: str, iy: int, im: int, id: int, ihr: int, imn: int, sec: float) -> tuple[float, float]: ...

def taitt(tai1: float, tai2: float) -> tuple[float, float]: ...
def taitt_batch(
    tai1: _FloatOrArray,
    tai2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def taiut1(tai1: float, tai2: float, dta: float) -> tuple[float, float]: ...
def taiut1_batch(
    tai1: _FloatOrArray,
    tai2: _FloatOrArray,
    dta: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def taiutc(tai1: float, tai2: float) -> tuple[float, float]: ...
def taiutc_batch(
    tai1: _FloatOrArray,
    tai2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def tcbtdb(tcb1: float, tcb2: float) -> tuple[float, float]: ...
def tcbtdb_batch(
    tcb1: _FloatOrArray,
    tcb2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def tcgtt(tcg1: float, tcg2: float) -> tuple[float, float]: ...
def tcgtt_batch(
    tcg1: _FloatOrArray,
    tcg2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def tdbtcb(tdb1: float, tdb2: float) -> tuple[float, float]: ...
def tdbtcb_batch(
    tdb1: _FloatOrArray,
    tdb2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def tdbtt(tdb1: float, tdb2: float, dtr: float) -> tuple[float, float]: ...
def tdbtt_batch(
    tdb1: _FloatOrArray,
    tdb2: _FloatOrArray,
    dtr: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def tttai(tt1: float, tt2: float) -> tuple[float, float]: ...
def tttai_batch(
    tt1: _FloatOrArray,
    tt2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def tttcg(tt1: float, tt2: float) -> tuple[float, float]: ...
def tttcg_batch(
    tt1: _FloatOrArray,
    tt2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def tttdb(tt1: float, tt2: float, dtr: float) -> tuple[float, float]: ...
def tttdb_batch(
    tt1: _FloatOrArray,
    tt2: _FloatOrArray,
    dtr: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def ttut1(tt1: float, tt2: float, dt: float) -> tuple[float, float]: ...
def ttut1_batch(
    tt1: _FloatOrArray,
    tt2: _FloatOrArray,
    dt: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def ut1tai(ut11: float, ut12: float, dta: float) -> tuple[float, float]: ...
def ut1tai_batch(
    ut11: _FloatOrArray,
    ut12: _FloatOrArray,
    dta: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def ut1tt(ut11: float, ut12: float, dt: float) -> tuple[float, float]: ...
def ut1tt_batch(
    ut11: _FloatOrArray,
    ut12: _FloatOrArray,
    dt: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def ut1utc(ut11: float, ut12: float, dut1: float) -> tuple[float, float]: ...
def ut1utc_batch(
    ut11: _FloatOrArray,
    ut12: _FloatOrArray,
    dut1: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def utctai(utc1: float, utc2: float) -> tuple[float, float]: ...
def utctai_batch(
    utc1: _FloatOrArray,
    utc2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def utcut1(utc1: float, utc2: float, dut1: float) -> tuple[float, float]: ...
def utcut1_batch(
    utc1: _FloatOrArray,
    utc2: _FloatOrArray,
    dut1: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

__all__ = [
    "d2dtf",
    "dat",
    "dtdb",
    "dtdb_batch",
    "dtf2d",
    "taitt",
    "taitt_batch",
    "taiut1",
    "taiut1_batch",
    "taiutc",
    "taiutc_batch",
    "tcbtdb",
    "tcbtdb_batch",
    "tcgtt",
    "tcgtt_batch",
    "tdbtcb",
    "tdbtcb_batch",
    "tdbtt",
    "tdbtt_batch",
    "tttai",
    "tttai_batch",
    "tttcg",
    "tttcg_batch",
    "tttdb",
    "tttdb_batch",
    "ttut1",
    "ttut1_batch",
    "ut1tai",
    "ut1tai_batch",
    "ut1tt",
    "ut1tt_batch",
    "ut1utc",
    "ut1utc_batch",
    "utctai",
    "utctai_batch",
    "utcut1",
    "utcut1_batch",
]
