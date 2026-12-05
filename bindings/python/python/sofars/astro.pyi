from collections.abc import Sequence
from typing import Literal, TypeAlias
import numpy as np
from numpy.typing import NDArray
from . import Astrom, LdBody

_FloatOrArray: TypeAlias = float | NDArray[np.float64]
_OnError: TypeAlias = Literal["raise", "nan"]
_Vec3Like: TypeAlias = Sequence[float] | NDArray[np.float64]
_PvLike: TypeAlias = Sequence[Sequence[float]] | NDArray[np.float64]

def ab(pnat: _Vec3Like, v: _Vec3Like, s: float, bm1: float) -> NDArray[np.float64]: ...
def apcg(date1: float, date2: float, ebpv: _PvLike, ehp: _Vec3Like) -> Astrom: ...
def apcg13(date1: float, date2: float) -> Astrom: ...
def apci(date1: float, date2: float, ebpv: _PvLike, ehp: _Vec3Like, x: float, y: float, s: float) -> Astrom: ...
def apci13(date1: float, date2: float) -> tuple[Astrom, float]: ...
def apco(
    date1: float,
    date2: float,
    ebpv: _PvLike,
    ehp: _Vec3Like,
    x: float,
    y: float,
    s: float,
    theta: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    sp: float,
    refa: float,
    refb: float,
) -> Astrom: ...
def apco13(
    utc1: float,
    utc2: float,
    dut1: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    phpa: float,
    tc: float,
    rh: float,
    wl: float,
) -> tuple[Astrom, float]: ...
def apcs(date1: float, date2: float, pv: _PvLike, ebpv: _PvLike, ehp: _Vec3Like) -> Astrom: ...
def apcs13(date1: float, date2: float, pv: _PvLike) -> Astrom: ...
def aper(theta: float, astrom: Astrom) -> Astrom: ...
def aper13(ut11: float, ut12: float, astrom: Astrom) -> Astrom: ...
def apio(
    sp: float,
    theta: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    refa: float,
    refb: float,
) -> Astrom: ...
def apio13(
    utc1: float,
    utc2: float,
    dut1: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    phpa: float,
    tc: float,
    rh: float,
    wl: float,
) -> Astrom: ...

def atcc13(
    rc: float,
    dc: float,
    pr: float,
    pd: float,
    px: float,
    rv: float,
    date1: float,
    date2: float,
) -> tuple[float, float]: ...
def atcc13_batch(
    rc: _FloatOrArray,
    dc: _FloatOrArray,
    pr: _FloatOrArray,
    pd: _FloatOrArray,
    px: _FloatOrArray,
    rv: _FloatOrArray,
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atccq(
    rc: float,
    dc: float,
    pr: float,
    pd: float,
    px: float,
    rv: float,
    astrom: Astrom,
) -> tuple[float, float]: ...
def atccq_batch(
    rc: _FloatOrArray,
    dc: _FloatOrArray,
    pr: _FloatOrArray,
    pd: _FloatOrArray,
    px: _FloatOrArray,
    rv: _FloatOrArray,
    astrom: Astrom,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atci13(
    rc: float,
    dc: float,
    pr: float,
    pd: float,
    px: float,
    rv: float,
    date1: float,
    date2: float,
) -> tuple[float, float, float]: ...
def atci13_batch(
    rc: _FloatOrArray,
    dc: _FloatOrArray,
    pr: _FloatOrArray,
    pd: _FloatOrArray,
    px: _FloatOrArray,
    rv: _FloatOrArray,
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def atciq(
    rc: float,
    dc: float,
    pr: float,
    pd: float,
    px: float,
    rv: float,
    astrom: Astrom,
) -> tuple[float, float]: ...
def atciq_batch(
    rc: _FloatOrArray,
    dc: _FloatOrArray,
    pr: _FloatOrArray,
    pd: _FloatOrArray,
    px: _FloatOrArray,
    rv: _FloatOrArray,
    astrom: Astrom,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atciqn(
    rc: float,
    dc: float,
    pr: float,
    pd: float,
    px: float,
    rv: float,
    astrom: Astrom,
    bodies: Sequence[LdBody],
) -> tuple[float, float]: ...
def atciqn_batch(
    rc: _FloatOrArray,
    dc: _FloatOrArray,
    pr: _FloatOrArray,
    pd: _FloatOrArray,
    px: _FloatOrArray,
    rv: _FloatOrArray,
    astrom: Astrom,
    bodies: Sequence[LdBody],
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atciqz(rc: float, dc: float, astrom: Astrom) -> tuple[float, float]: ...
def atciqz_batch(
    rc: _FloatOrArray,
    dc: _FloatOrArray,
    astrom: Astrom,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atco13(
    rc: float,
    dc: float,
    pr: float,
    pd: float,
    px: float,
    rv: float,
    utc1: float,
    utc2: float,
    dut1: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    phpa: float,
    tc: float,
    rh: float,
    wl: float,
) -> tuple[float, float, float, float, float, float]: ...
def atco13_batch(
    rc: _FloatOrArray,
    dc: _FloatOrArray,
    pr: _FloatOrArray,
    pd: _FloatOrArray,
    px: _FloatOrArray,
    rv: _FloatOrArray,
    utc1: _FloatOrArray,
    utc2: _FloatOrArray,
    dut1: _FloatOrArray,
    elong: _FloatOrArray,
    phi: _FloatOrArray,
    hm: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    phpa: _FloatOrArray,
    tc: _FloatOrArray,
    rh: _FloatOrArray,
    wl: _FloatOrArray,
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

def atic13(ri: float, di: float, date1: float, date2: float) -> tuple[float, float, float]: ...
def atic13_batch(
    ri: _FloatOrArray,
    di: _FloatOrArray,
    date1: _FloatOrArray,
    date2: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def aticq(ri: float, di: float, astrom: Astrom) -> tuple[float, float]: ...
def aticq_batch(
    ri: _FloatOrArray,
    di: _FloatOrArray,
    astrom: Astrom,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def aticqn(ri: float, di: float, astrom: Astrom, bodies: Sequence[LdBody]) -> tuple[float, float]: ...
def aticqn_batch(
    ri: _FloatOrArray,
    di: _FloatOrArray,
    astrom: Astrom,
    bodies: Sequence[LdBody],
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atio13(
    ri: float,
    di: float,
    utc1: float,
    utc2: float,
    dut1: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    phpa: float,
    tc: float,
    rh: float,
    wl: float,
) -> tuple[float, float, float, float, float]: ...
def atio13_batch(
    ri: _FloatOrArray,
    di: _FloatOrArray,
    utc1: _FloatOrArray,
    utc2: _FloatOrArray,
    dut1: _FloatOrArray,
    elong: _FloatOrArray,
    phi: _FloatOrArray,
    hm: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    phpa: _FloatOrArray,
    tc: _FloatOrArray,
    rh: _FloatOrArray,
    wl: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def atioq(ri: float, di: float, astrom: Astrom) -> tuple[float, float, float, float, float]: ...
def atioq_batch(
    ri: _FloatOrArray,
    di: _FloatOrArray,
    astrom: Astrom,
    *,
    parallel: bool = True,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...

def atoc13(
    type_: str,
    ob1: float,
    ob2: float,
    utc1: float,
    utc2: float,
    dut1: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    phpa: float,
    tc: float,
    rh: float,
    wl: float,
) -> tuple[float, float]: ...
def atoc13_batch(
    type_: str,
    ob1: _FloatOrArray,
    ob2: _FloatOrArray,
    utc1: _FloatOrArray,
    utc2: _FloatOrArray,
    dut1: _FloatOrArray,
    elong: _FloatOrArray,
    phi: _FloatOrArray,
    hm: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    phpa: _FloatOrArray,
    tc: _FloatOrArray,
    rh: _FloatOrArray,
    wl: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atoi13(
    type_: str,
    ob1: float,
    ob2: float,
    utc1: float,
    utc2: float,
    dut1: float,
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    phpa: float,
    tc: float,
    rh: float,
    wl: float,
) -> tuple[float, float]: ...
def atoi13_batch(
    type_: str,
    ob1: _FloatOrArray,
    ob2: _FloatOrArray,
    utc1: _FloatOrArray,
    utc2: _FloatOrArray,
    dut1: _FloatOrArray,
    elong: _FloatOrArray,
    phi: _FloatOrArray,
    hm: _FloatOrArray,
    xp: _FloatOrArray,
    yp: _FloatOrArray,
    phpa: _FloatOrArray,
    tc: _FloatOrArray,
    rh: _FloatOrArray,
    wl: _FloatOrArray,
    *,
    parallel: bool = True,
    on_error: _OnError = "raise",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def atoiq(type_: str, ob1: float, ob2: float, astrom: Astrom) -> tuple[float, float]: ...
def atoiq_batch(
    type_: str,
    ob1: _FloatOrArray,
    ob2: _FloatOrArray,
    astrom: Astrom,
    *,
    parallel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def ld(bm: float, p: _Vec3Like, q: _Vec3Like, e: _Vec3Like, em: float, dlim: float) -> NDArray[np.float64]: ...
def ldn(bodies: Sequence[LdBody], ob: _Vec3Like, sc: _Vec3Like) -> NDArray[np.float64]: ...
def ldsun(p: _Vec3Like, e: _Vec3Like, em: float) -> NDArray[np.float64]: ...
def pmpx(
    rc: float,
    dc: float,
    pr: float,
    pd: float,
    px: float,
    rv: float,
    pmt: float,
    pob: _Vec3Like,
) -> NDArray[np.float64]: ...

def pmsafe(
    ra1: float,
    dec1: float,
    pmr1: float,
    pmd1: float,
    px1: float,
    rv1: float,
    ep1a: float,
    ep1b: float,
    ep2a: float,
    ep2b: float,
) -> tuple[float, float, float, float, float, float, int]: ...
def pmsafe_batch(
    ra1: _FloatOrArray,
    dec1: _FloatOrArray,
    pmr1: _FloatOrArray,
    pmd1: _FloatOrArray,
    px1: _FloatOrArray,
    rv1: _FloatOrArray,
    ep1a: _FloatOrArray,
    ep1b: _FloatOrArray,
    ep2a: _FloatOrArray,
    ep2b: _FloatOrArray,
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

def pvstar(pv: _PvLike) -> tuple[float, float, float, float, float, float]: ...
def pvtob(
    elong: float,
    phi: float,
    hm: float,
    xp: float,
    yp: float,
    sp: float,
    theta: float,
) -> NDArray[np.float64]: ...
def refco(phpa: float, tc: float, rh: float, wl: float) -> tuple[float, float]: ...

def starpm(
    ra1: float,
    dec1: float,
    pmr1: float,
    pmd1: float,
    px1: float,
    rv1: float,
    ep1a: float,
    ep1b: float,
    ep2a: float,
    ep2b: float,
) -> tuple[float, float, float, float, float, float, int]: ...
def starpm_batch(
    ra1: _FloatOrArray,
    dec1: _FloatOrArray,
    pmr1: _FloatOrArray,
    pmd1: _FloatOrArray,
    px1: _FloatOrArray,
    rv1: _FloatOrArray,
    ep1a: _FloatOrArray,
    ep1b: _FloatOrArray,
    ep2a: _FloatOrArray,
    ep2b: _FloatOrArray,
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

def starpv(
    ra: float,
    dec: float,
    pmr: float,
    pmd: float,
    px: float,
    rv: float,
) -> tuple[NDArray[np.float64], int]: ...

__all__ = [
    "ab",
    "apcg",
    "apcg13",
    "apci",
    "apci13",
    "apco",
    "apco13",
    "apcs",
    "apcs13",
    "aper",
    "aper13",
    "apio",
    "apio13",
    "atcc13",
    "atcc13_batch",
    "atccq",
    "atccq_batch",
    "atci13",
    "atci13_batch",
    "atciq",
    "atciq_batch",
    "atciqn",
    "atciqn_batch",
    "atciqz",
    "atciqz_batch",
    "atco13",
    "atco13_batch",
    "atic13",
    "atic13_batch",
    "aticq",
    "aticq_batch",
    "aticqn",
    "aticqn_batch",
    "atio13",
    "atio13_batch",
    "atioq",
    "atioq_batch",
    "atoc13",
    "atoc13_batch",
    "atoi13",
    "atoi13_batch",
    "atoiq",
    "atoiq_batch",
    "ld",
    "ldn",
    "ldsun",
    "pmpx",
    "pmsafe",
    "pmsafe_batch",
    "pvstar",
    "pvtob",
    "refco",
    "starpm",
    "starpm_batch",
    "starpv",
]
