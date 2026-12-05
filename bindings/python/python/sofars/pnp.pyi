from collections.abc import Sequence
from typing import TypeAlias
import numpy as np
from numpy.typing import NDArray

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_Mat3Like: TypeAlias = Sequence[Sequence[float]] | NDArray[np.float64]

def bi00() -> tuple[float, float, float]: ...
def bp00(date1: float, date2: float) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def bp06(date1: float, date2: float) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def bpn2xy(rbpn: _Mat3Like) -> tuple[float, float]: ...

def c2i00a(date1: float, date2: float) -> NDArray[np.float64]: ...
def c2i00a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def c2i00b(date1: float, date2: float) -> NDArray[np.float64]: ...
def c2i00b_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def c2i06a(date1: float, date2: float) -> NDArray[np.float64]: ...
def c2i06a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def c2ibpn(date1: float, date2: float, rbpn: _Mat3Like) -> NDArray[np.float64]: ...
def c2ixy(date1: float, date2: float, x: float, y: float) -> NDArray[np.float64]: ...
def c2ixy_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    x: _FloatOrArray,
    y: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def c2ixys(x: float, y: float, s: float) -> NDArray[np.float64]: ...
def c2ixys_batch(
    x: _FloatOrArray,
    y: _FloatOrArray,
    s: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...

def c2t00a(tta: float, ttb: float, uta: float, utb: float, xp: float, yp: float) -> NDArray[np.float64]: ...
def c2t00a_batch(
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def c2t00b(tta: float, ttb: float, uta: float, utb: float, xp: float, yp: float) -> NDArray[np.float64]: ...
def c2t00b_batch(
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def c2t06a(tta: float, ttb: float, uta: float, utb: float, xp: float, yp: float) -> NDArray[np.float64]: ...
def c2t06a_batch(
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def c2tcio(rc2i: _Mat3Like, era: float, rpom: _Mat3Like) -> NDArray[np.float64]: ...
def c2teqx(rbpn: _Mat3Like, gst: float, rpom: _Mat3Like) -> NDArray[np.float64]: ...
def c2tpe(
    tta: float,
    ttb: float,
    uta: float,
    utb: float,
    dpsi: float,
    deps: float,
    xp: float,
    yp: float,
) -> NDArray[np.float64]: ...
def c2tpe_batch(
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    dpsi: _FloatOrArray,
    deps: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def c2txy(
    tta: float,
    ttb: float,
    uta: float,
    utb: float,
    x: float,
    y: float,
    xp: float,
    yp: float,
) -> NDArray[np.float64]: ...
def c2txy_batch(
    tta: _FloatOrArray,
    ttb: _FloatOrArray,
    uta: _FloatOrArray,
    utb: _FloatOrArray,
    x: _FloatOrArray,
    y: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...

def eo06a(date1: float, date2: float) -> float: ...
def eo06a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def eors(rnpb: _Mat3Like, s: float) -> float: ...

def fw2m(gamb: float, phib: float, psi: float, eps: float) -> NDArray[np.float64]: ...
def fw2m_batch(
    gamb: _FloatOrArray,
    phib: _FloatOrArray,
    psi: _FloatOrArray,
    eps: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def fw2xy(gamb: float, phib: float, psi: float, eps: float) -> tuple[float, float]: ...
def fw2xy_batch(
    gamb: _FloatOrArray,
    phib: _FloatOrArray,
    psi: _FloatOrArray,
    eps: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def ltp(epj: float) -> NDArray[np.float64]: ...
def ltp_batch(epj: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def ltpb(epj: float) -> NDArray[np.float64]: ...
def ltpb_batch(epj: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def ltpecl(epj: float) -> NDArray[np.float64]: ...
def ltpequ(epj: float) -> NDArray[np.float64]: ...

def num00a(date1: float, date2: float) -> NDArray[np.float64]: ...
def num00a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def num00b(date1: float, date2: float) -> NDArray[np.float64]: ...
def num00b_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def num06a(date1: float, date2: float) -> NDArray[np.float64]: ...
def num06a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def numat(epsa: float, dpsi: float, deps: float) -> NDArray[np.float64]: ...
def numat_batch(
    epsa: _FloatOrArray,
    dpsi: _FloatOrArray,
    deps: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...

def nut00a(date1: float, date2: float) -> tuple[float, float]: ...
def nut00a_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def nut00b(date1: float, date2: float) -> tuple[float, float]: ...
def nut00b_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def nut06a(date1: float, date2: float) -> tuple[float, float]: ...
def nut06a_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def nut80(date1: float, date2: float) -> tuple[float, float]: ...
def nut80_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def nutm80(date1: float, date2: float) -> NDArray[np.float64]: ...
def nutm80_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...

def obl06(date1: float, date2: float) -> float: ...
def obl06_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def obl80(date1: float, date2: float) -> float: ...
def obl80_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...

def p06e(
    date1: float,
    date2: float,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]: ...
def pb06(date1: float, date2: float) -> tuple[float, float, float]: ...
def pb06_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def pfw06(date1: float, date2: float) -> tuple[float, float, float, float]: ...
def pfw06_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def pmat00(date1: float, date2: float) -> NDArray[np.float64]: ...
def pmat00_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def pmat06(date1: float, date2: float) -> NDArray[np.float64]: ...
def pmat06_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def pmat76(date1: float, date2: float) -> NDArray[np.float64]: ...
def pmat76_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...

def pn00(
    date1: float,
    date2: float,
    dpsi: float,
    deps: float,
) -> tuple[
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def pn00a(
    date1: float,
    date2: float,
) -> tuple[
    float,
    float,
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def pn00b(
    date1: float,
    date2: float,
) -> tuple[
    float,
    float,
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def pn06(
    date1: float,
    date2: float,
    dpsi: float,
    deps: float,
) -> tuple[
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def pn06a(
    date1: float,
    date2: float,
) -> tuple[
    float,
    float,
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def pnm00a(date1: float, date2: float) -> NDArray[np.float64]: ...
def pnm00a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def pnm00b(date1: float, date2: float) -> NDArray[np.float64]: ...
def pnm00b_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def pnm06a(date1: float, date2: float) -> NDArray[np.float64]: ...
def pnm06a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def pnm80(date1: float, date2: float) -> NDArray[np.float64]: ...
def pnm80_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def pom00(xp: float, yp: float, sp: float) -> NDArray[np.float64]: ...
def pom00_batch(
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    sp: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def pr00(date1: float, date2: float) -> tuple[float, float]: ...
def pr00_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def prec76(date01: float, date02: float, date11: float, date12: float) -> tuple[float, float, float]: ...
def prec76_batch(
    date01: _FloatOrArray,
    date02: _FloatOrArray,
    date11: _FloatOrArray,
    date12: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def s00(date1: float, date2: float, x: float, y: float) -> float: ...
def s00_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    x: _FloatOrArray,
    y: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def s00a(date1: float, date2: float) -> float: ...
def s00a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def s00b(date1: float, date2: float) -> float: ...
def s00b_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def s06(date1: float, date2: float, x: float, y: float) -> float: ...
def s06_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    x: _FloatOrArray,
    y: _FloatOrArray,
    *,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def s06a(date1: float, date2: float) -> float: ...
def s06a_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...
def sp00(date1: float, date2: float) -> float: ...
def sp00_batch(date1: _FloatOrArray, date2: _FloatOrArray, *, parallel: bool = True) -> NDArray[np.float64]: ...

def xy06(date1: float, date2: float) -> tuple[float, float]: ...
def xy06_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def xys00a(date1: float, date2: float) -> tuple[float, float, float]: ...
def xys00a_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def xys00b(date1: float, date2: float) -> tuple[float, float, float]: ...
def xys00b_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def xys06a(date1: float, date2: float) -> tuple[float, float, float]: ...
def xys06a_batch(
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

__all__ = [
    "bi00",
    "bp00",
    "bp06",
    "bpn2xy",
    "c2i00a",
    "c2i00a_batch",
    "c2i00b",
    "c2i00b_batch",
    "c2i06a",
    "c2i06a_batch",
    "c2ibpn",
    "c2ixy",
    "c2ixy_batch",
    "c2ixys",
    "c2ixys_batch",
    "c2t00a",
    "c2t00a_batch",
    "c2t00b",
    "c2t00b_batch",
    "c2t06a",
    "c2t06a_batch",
    "c2tcio",
    "c2teqx",
    "c2tpe",
    "c2tpe_batch",
    "c2txy",
    "c2txy_batch",
    "eo06a",
    "eo06a_batch",
    "eors",
    "fw2m",
    "fw2m_batch",
    "fw2xy",
    "fw2xy_batch",
    "ltp",
    "ltp_batch",
    "ltpb",
    "ltpb_batch",
    "ltpecl",
    "ltpequ",
    "num00a",
    "num00a_batch",
    "num00b",
    "num00b_batch",
    "num06a",
    "num06a_batch",
    "numat",
    "numat_batch",
    "nut00a",
    "nut00a_batch",
    "nut00b",
    "nut00b_batch",
    "nut06a",
    "nut06a_batch",
    "nut80",
    "nut80_batch",
    "nutm80",
    "nutm80_batch",
    "obl06",
    "obl06_batch",
    "obl80",
    "obl80_batch",
    "p06e",
    "pb06",
    "pb06_batch",
    "pfw06",
    "pfw06_batch",
    "pmat00",
    "pmat00_batch",
    "pmat06",
    "pmat06_batch",
    "pmat76",
    "pmat76_batch",
    "pn00",
    "pn00a",
    "pn00b",
    "pn06",
    "pn06a",
    "pnm00a",
    "pnm00a_batch",
    "pnm00b",
    "pnm00b_batch",
    "pnm06a",
    "pnm06a_batch",
    "pnm80",
    "pnm80_batch",
    "pom00",
    "pom00_batch",
    "pr00",
    "pr00_batch",
    "prec76",
    "prec76_batch",
    "s00",
    "s00_batch",
    "s00a",
    "s00a_batch",
    "s00b",
    "s00b_batch",
    "s06",
    "s06_batch",
    "s06a",
    "s06a_batch",
    "sp00",
    "sp00_batch",
    "xy06",
    "xy06_batch",
    "xys00a",
    "xys00a_batch",
    "xys00b",
    "xys00b_batch",
    "xys06a",
    "xys06a_batch",
]
