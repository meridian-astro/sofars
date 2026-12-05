import numpy as np
from numpy.typing import NDArray

import sofars
from sofars import (
    Astrom,
    LdBody,
    StatusError,
    astro,
    cal,
    consts,
    coords,
    eph,
    erst,
    fundargs,
    pnp,
    projection,
    star,
    ts,
    vm,
)


def check_types() -> None:
    pi_val: float = consts.DPI
    m_tab: tuple[int, ...] = consts.MTAB
    _ = (pi_val, m_tab)

    u1, u2 = ts.dtf2d("UTC", 2020, 1, 1, 0, 0, 0.0)
    t1, t2 = ts.utctai(u1, u2)
    arr = np.array([t1, t1], dtype=np.float64)
    tt1, tt2 = ts.taitt_batch(arr, t2, parallel=True, on_error="nan")
    _ = (tt1, tt2)

    astrom, eo = astro.apco13(u1, u2, 0.1, -0.5, 0.5, 100.0, 0.0, 0.0, 1013.0, 15.0, 0.5, 0.55)
    astrom2: Astrom = astro.aper(0.1, astrom)
    body = LdBody(1.0, 6e-6, np.zeros((2, 3), dtype=np.float64))
    ri, di = astro.atciqn_batch(arr, 0.2, 0.0, 0.0, 0.0, 0.0, astrom2, [body])
    aob, zob, hob, dob, rob = astro.atioq_batch(ri, di, astrom2)
    _check: tuple[NDArray[np.float64], ...] = (aob, zob, hob, dob, rob)
    _eo: float = eo

    # Phase 2 modules
    _c1, _c2 = cal.cal2jd(2024, 1, 1)
    _epj = cal.epj_batch(arr, t2)
    _gl, _gb = coords.icrs2g_batch(arr, 0.1)
    _xyz = coords.gd2gc(consts.WGS84, 0.1, 0.2, 10.0)
    _pvh, _pvb = eph.epv00_batch(arr, t2, on_error="nan")
    _pl_pv, _pl_st = eph.plan94_batch(arr, t2, 3)
    _era = erst.era00_batch(arr, t2)
    _fa = fundargs.fad03_batch(arr)
    _c2t = pnp.c2t06a_batch(arr, t2, arr, t2, 0.0, 0.0)
    _p06 = pnp.p06e(t1, t2)
    _xi, _eta, _pst = projection.tpxes_batch(arr, 0.2, 1.0, 0.2)
    _fk_res = star.fk52h_batch(arr, 0.2, 0.0, 0.0, 0.01, 0.0, on_error="raise")
    _sign, _parts = vm.a2af(4, 1.2)
    _rm = vm.rx(0.1, vm.ir())
    _anp = vm.anp_batch(arr)

    try:
        ts.utctai(-1e9, 0.0)
    except StatusError as err:
        _code: int = err.code
        _idx: int | None = err.index
        _ = (_code, _idx)

    _ver: str = sofars.__version__
    _ = (
        _check, _eo, _ver, _c1, _c2, _epj, _gl, _gb, _xyz, _pvh, _pvb,
        _pl_pv, _pl_st, _era, _fa, _c2t, _p06, _xi, _eta, _pst, _fk_res,
        _sign, _parts, _rm, _anp,
    )
