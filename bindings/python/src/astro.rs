use numpy::ndarray::arr2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sofars::astro::{self as rastro, IauAstrom, IauLdBody};

use crate::batch::{
    Out2, Out3, Out5, Out6, ParallelHint, nan_array, parse_batch_arg, resolve_batch_len,
    run_batch_2, run_batch_5, run_fallible_batch_2, run_fallible_batch_3, run_fallible_batch_5,
    run_fallible_batch_6,
};
use crate::error::{
    OnError, check_epv00_range, check_utc_epv00_range, check_utc_finite, status_err,
};
use crate::types::{Astrom, LdBody, extract_pv, extract_vec3};

fn extract_ld_bodies(bodies: &Bound<'_, PyAny>) -> PyResult<Vec<IauLdBody>> {
    let iter = bodies.try_iter()?;
    let mut out = Vec::new();
    for item in iter {
        let item = item?;
        let body = item.cast::<LdBody>()?.get();
        out.push(IauLdBody::new(body.inner.bm, body.inner.dl, body.inner.pv));
    }
    if out.len() > i32::MAX as usize {
        return Err(PyValueError::new_err("too many LdBody entries"));
    }
    Ok(out)
}

#[inline]
fn apco13_guarded(
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> Result<(IauAstrom, f64), i32> {
    check_utc_epv00_range(utc1, utc2)?;
    let mut astrom = IauAstrom::default();
    let mut eo = 0.0;
    rastro::apco13(
        utc1,
        utc2,
        dut1,
        elong,
        phi,
        hm,
        xp,
        yp,
        phpa,
        tc,
        rh,
        wl,
        &mut astrom,
        &mut eo,
    )?;
    Ok((astrom, eo))
}

#[inline]
fn apio13_guarded(
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> Result<IauAstrom, i32> {
    check_utc_finite(utc1, utc2)?;
    let mut astrom = IauAstrom::default();
    rastro::apio13(
        utc1,
        utc2,
        dut1,
        elong,
        phi,
        hm,
        xp,
        yp,
        phpa,
        tc,
        rh,
        wl,
        &mut astrom,
    )?;
    Ok(astrom)
}

#[inline]
fn apci13_guarded(date1: f64, date2: f64) -> Result<(IauAstrom, f64), i32> {
    check_epv00_range(date1, date2)?;
    let mut astrom = IauAstrom::default();
    let mut eo = 0.0;
    rastro::apci13(date1, date2, &mut astrom, &mut eo);
    Ok((astrom, eo))
}

// -----------------------------------------------------------------------------
// Star-independent parameter preparation & helpers (scalar)
// -----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (date1, date2, ebpv, ehp))]
fn apcg(
    date1: f64,
    date2: f64,
    ebpv: &Bound<'_, PyAny>,
    ehp: &Bound<'_, PyAny>,
) -> PyResult<Astrom> {
    let ebpv_arr = extract_pv(ebpv, "ebpv")?;
    let ehp_arr = extract_vec3(ehp, "ehp")?;
    let mut astrom = IauAstrom::default();
    rastro::apcg(date1, date2, &ebpv_arr, &ehp_arr, &mut astrom);
    Ok(Astrom::from_inner(astrom))
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn apcg13(py: Python<'_>, date1: f64, date2: f64) -> PyResult<Astrom> {
    if let Err(code) = check_epv00_range(date1, date2) {
        return Err(status_err(py, "apcg13", code, None));
    }
    let mut astrom = IauAstrom::default();
    rastro::apcg13(date1, date2, &mut astrom);
    Ok(Astrom::from_inner(astrom))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, ebpv, ehp, x, y, s))]
fn apci(
    date1: f64,
    date2: f64,
    ebpv: &Bound<'_, PyAny>,
    ehp: &Bound<'_, PyAny>,
    x: f64,
    y: f64,
    s: f64,
) -> PyResult<Astrom> {
    let ebpv_arr = extract_pv(ebpv, "ebpv")?;
    let ehp_arr = extract_vec3(ehp, "ehp")?;
    let mut astrom = IauAstrom::default();
    rastro::apci(date1, date2, &ebpv_arr, &ehp_arr, x, y, s, &mut astrom);
    Ok(Astrom::from_inner(astrom))
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn apci13(py: Python<'_>, date1: f64, date2: f64) -> PyResult<(Astrom, f64)> {
    let (astrom, eo) =
        apci13_guarded(date1, date2).map_err(|code| status_err(py, "apci13", code, None))?;
    Ok((Astrom::from_inner(astrom), eo))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, ebpv, ehp, x, y, s, theta, elong, phi, hm, xp, yp, sp, refa, refb))]
#[allow(clippy::too_many_arguments)]
fn apco(
    date1: f64,
    date2: f64,
    ebpv: &Bound<'_, PyAny>,
    ehp: &Bound<'_, PyAny>,
    x: f64,
    y: f64,
    s: f64,
    theta: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    sp: f64,
    refa: f64,
    refb: f64,
) -> PyResult<Astrom> {
    let ebpv_arr = extract_pv(ebpv, "ebpv")?;
    let ehp_arr = extract_vec3(ehp, "ehp")?;
    let mut astrom = IauAstrom::default();
    rastro::apco(
        date1,
        date2,
        &ebpv_arr,
        &ehp_arr,
        x,
        y,
        s,
        theta,
        elong,
        phi,
        hm,
        xp,
        yp,
        sp,
        refa,
        refb,
        &mut astrom,
    );
    Ok(Astrom::from_inner(astrom))
}

#[pyfunction]
#[pyo3(signature = (utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl))]
#[allow(clippy::too_many_arguments)]
fn apco13(
    py: Python<'_>,
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> PyResult<(Astrom, f64)> {
    let (astrom, eo) = apco13_guarded(utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl)
        .map_err(|code| status_err(py, "apco13", code, None))?;
    Ok((Astrom::from_inner(astrom), eo))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, pv, ebpv, ehp))]
fn apcs(
    date1: f64,
    date2: f64,
    pv: &Bound<'_, PyAny>,
    ebpv: &Bound<'_, PyAny>,
    ehp: &Bound<'_, PyAny>,
) -> PyResult<Astrom> {
    let pv_arr = extract_pv(pv, "pv")?;
    let ebpv_arr = extract_pv(ebpv, "ebpv")?;
    let ehp_arr = extract_vec3(ehp, "ehp")?;
    let mut astrom = IauAstrom::default();
    rastro::apcs(date1, date2, &pv_arr, &ebpv_arr, &ehp_arr, &mut astrom);
    Ok(Astrom::from_inner(astrom))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, pv))]
fn apcs13(py: Python<'_>, date1: f64, date2: f64, pv: &Bound<'_, PyAny>) -> PyResult<Astrom> {
    let pv_arr = extract_pv(pv, "pv")?;
    if let Err(code) = check_epv00_range(date1, date2) {
        return Err(status_err(py, "apcs13", code, None));
    }
    let mut astrom = IauAstrom::default();
    rastro::apcs13(date1, date2, &pv_arr, &mut astrom);
    Ok(Astrom::from_inner(astrom))
}

#[pyfunction]
#[pyo3(signature = (theta, astrom))]
fn aper(theta: f64, astrom: &Astrom) -> Astrom {
    let mut out = astrom.inner;
    rastro::aper(theta, &mut out);
    Astrom::from_inner(out)
}

#[pyfunction]
#[pyo3(signature = (ut11, ut12, astrom))]
fn aper13(ut11: f64, ut12: f64, astrom: &Astrom) -> Astrom {
    let mut out = astrom.inner;
    rastro::aper13(ut11, ut12, &mut out);
    Astrom::from_inner(out)
}

#[pyfunction]
#[pyo3(signature = (sp, theta, elong, phi, hm, xp, yp, refa, refb))]
#[allow(clippy::too_many_arguments)]
fn apio(
    sp: f64,
    theta: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    refa: f64,
    refb: f64,
) -> Astrom {
    let mut astrom = IauAstrom::default();
    rastro::apio(sp, theta, elong, phi, hm, xp, yp, refa, refb, &mut astrom);
    Astrom::from_inner(astrom)
}

#[pyfunction]
#[pyo3(signature = (utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl))]
#[allow(clippy::too_many_arguments)]
fn apio13(
    py: Python<'_>,
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> PyResult<Astrom> {
    let astrom = apio13_guarded(utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl)
        .map_err(|code| status_err(py, "apio13", code, None))?;
    Ok(Astrom::from_inner(astrom))
}

#[pyfunction]
#[pyo3(signature = (phpa, tc, rh, wl))]
fn refco(phpa: f64, tc: f64, rh: f64, wl: f64) -> (f64, f64) {
    rastro::refco(phpa, tc, rh, wl)
}

#[pyfunction]
#[pyo3(signature = (elong, phi, hm, xp, yp, sp, theta))]
fn pvtob<'py>(
    py: Python<'py>,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    sp: f64,
    theta: f64,
) -> Bound<'py, PyArray2<f64>> {
    let mut pv = [[0.0_f64; 3]; 2];
    rastro::pvtob(elong, phi, hm, xp, yp, sp, theta, &mut pv);
    arr2(&pv).into_pyarray(py)
}

// -----------------------------------------------------------------------------
// Quick Astrom-reusing transforms (scalar + _batch)
// -----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, astrom))]
fn atccq(rc: f64, dc: f64, pr: f64, pd: f64, px: f64, rv: f64, astrom: &Astrom) -> (f64, f64) {
    rastro::atccq(rc, dc, pr, pd, px, rv, &astrom.inner)
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, astrom, *, parallel = true))]
#[allow(clippy::too_many_arguments)]
fn atccq_batch<'py>(
    py: Python<'py>,
    rc: &Bound<'py, PyAny>,
    dc: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    pd: &Bound<'py, PyAny>,
    px: &Bound<'py, PyAny>,
    rv: &Bound<'py, PyAny>,
    astrom: &Astrom,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p_rc = parse_batch_arg(rc, "rc")?;
    let p_dc = parse_batch_arg(dc, "dc")?;
    let p_pr = parse_batch_arg(pr, "pr")?;
    let p_pd = parse_batch_arg(pd, "pd")?;
    let p_px = parse_batch_arg(px, "px")?;
    let p_rv = parse_batch_arg(rv, "rv")?;
    let n = resolve_batch_len(&[
        ("rc", &p_rc),
        ("dc", &p_dc),
        ("pr", &p_pr),
        ("pd", &p_pd),
        ("px", &p_px),
        ("rv", &p_rv),
    ])?;
    let c_rc = p_rc.to_contiguous();
    let c_dc = p_dc.to_contiguous();
    let c_pr = p_pr.to_contiguous();
    let c_pd = p_pd.to_contiguous();
    let c_px = p_px.to_contiguous();
    let c_rv = p_rv.to_contiguous();
    let i_rc = c_rc.as_input();
    let i_dc = c_dc.as_input();
    let i_pr = c_pr.as_input();
    let i_pd = c_pd.as_input();
    let i_px = c_px.as_input();
    let i_rv = c_rv.as_input();
    let a = astrom.inner;
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        rastro::atccq(
            i_rc.get(i),
            i_dc.get(i),
            i_pr.get(i),
            i_pd.get(i),
            i_px.get(i),
            i_rv.get(i),
            &a,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, astrom))]
fn atciq(rc: f64, dc: f64, pr: f64, pd: f64, px: f64, rv: f64, astrom: &Astrom) -> (f64, f64) {
    let mut a = astrom.inner;
    rastro::atciq(rc, dc, pr, pd, px, rv, &mut a)
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, astrom, *, parallel = true))]
#[allow(clippy::too_many_arguments)]
fn atciq_batch<'py>(
    py: Python<'py>,
    rc: &Bound<'py, PyAny>,
    dc: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    pd: &Bound<'py, PyAny>,
    px: &Bound<'py, PyAny>,
    rv: &Bound<'py, PyAny>,
    astrom: &Astrom,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p_rc = parse_batch_arg(rc, "rc")?;
    let p_dc = parse_batch_arg(dc, "dc")?;
    let p_pr = parse_batch_arg(pr, "pr")?;
    let p_pd = parse_batch_arg(pd, "pd")?;
    let p_px = parse_batch_arg(px, "px")?;
    let p_rv = parse_batch_arg(rv, "rv")?;
    let n = resolve_batch_len(&[
        ("rc", &p_rc),
        ("dc", &p_dc),
        ("pr", &p_pr),
        ("pd", &p_pd),
        ("px", &p_px),
        ("rv", &p_rv),
    ])?;
    let c_rc = p_rc.to_contiguous();
    let c_dc = p_dc.to_contiguous();
    let c_pr = p_pr.to_contiguous();
    let c_pd = p_pd.to_contiguous();
    let c_px = p_px.to_contiguous();
    let c_rv = p_rv.to_contiguous();
    let i_rc = c_rc.as_input();
    let i_dc = c_dc.as_input();
    let i_pr = c_pr.as_input();
    let i_pd = c_pd.as_input();
    let i_px = c_px.as_input();
    let i_rv = c_rv.as_input();
    let base_astrom = astrom.inner;
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        let mut a = base_astrom;
        rastro::atciq(
            i_rc.get(i),
            i_dc.get(i),
            i_pr.get(i),
            i_pd.get(i),
            i_px.get(i),
            i_rv.get(i),
            &mut a,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, astrom))]
fn atciqz(rc: f64, dc: f64, astrom: &Astrom) -> (f64, f64) {
    let mut a = astrom.inner;
    rastro::atciqz(rc, dc, &mut a)
}

#[pyfunction]
#[pyo3(signature = (rc, dc, astrom, *, parallel = true))]
fn atciqz_batch<'py>(
    py: Python<'py>,
    rc: &Bound<'py, PyAny>,
    dc: &Bound<'py, PyAny>,
    astrom: &Astrom,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p_rc = parse_batch_arg(rc, "rc")?;
    let p_dc = parse_batch_arg(dc, "dc")?;
    let n = resolve_batch_len(&[("rc", &p_rc), ("dc", &p_dc)])?;
    let c_rc = p_rc.to_contiguous();
    let c_dc = p_dc.to_contiguous();
    let i_rc = c_rc.as_input();
    let i_dc = c_dc.as_input();
    let base_astrom = astrom.inner;
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        let mut a = base_astrom;
        rastro::atciqz(i_rc.get(i), i_dc.get(i), &mut a)
    }))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, astrom, bodies))]
#[allow(clippy::too_many_arguments)]
fn atciqn(
    rc: f64,
    dc: f64,
    pr: f64,
    pd: f64,
    px: f64,
    rv: f64,
    astrom: &Astrom,
    bodies: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64)> {
    let b = extract_ld_bodies(bodies)?;
    let mut a = astrom.inner;
    Ok(rastro::atciqn(
        rc,
        dc,
        pr,
        pd,
        px,
        rv,
        &mut a,
        b.len() as i32,
        &b,
    ))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, astrom, bodies, *, parallel = true))]
#[allow(clippy::too_many_arguments)]
fn atciqn_batch<'py>(
    py: Python<'py>,
    rc: &Bound<'py, PyAny>,
    dc: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    pd: &Bound<'py, PyAny>,
    px: &Bound<'py, PyAny>,
    rv: &Bound<'py, PyAny>,
    astrom: &Astrom,
    bodies: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let b = extract_ld_bodies(bodies)?;
    let nb = b.len() as i32;
    let p_rc = parse_batch_arg(rc, "rc")?;
    let p_dc = parse_batch_arg(dc, "dc")?;
    let p_pr = parse_batch_arg(pr, "pr")?;
    let p_pd = parse_batch_arg(pd, "pd")?;
    let p_px = parse_batch_arg(px, "px")?;
    let p_rv = parse_batch_arg(rv, "rv")?;
    let n = resolve_batch_len(&[
        ("rc", &p_rc),
        ("dc", &p_dc),
        ("pr", &p_pr),
        ("pd", &p_pd),
        ("px", &p_px),
        ("rv", &p_rv),
    ])?;
    let c_rc = p_rc.to_contiguous();
    let c_dc = p_dc.to_contiguous();
    let c_pr = p_pr.to_contiguous();
    let c_pd = p_pd.to_contiguous();
    let c_px = p_px.to_contiguous();
    let c_rv = p_rv.to_contiguous();
    let i_rc = c_rc.as_input();
    let i_dc = c_dc.as_input();
    let i_pr = c_pr.as_input();
    let i_pd = c_pd.as_input();
    let i_px = c_px.as_input();
    let i_rv = c_rv.as_input();
    let base_astrom = astrom.inner;
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        let mut a = base_astrom;
        rastro::atciqn(
            i_rc.get(i),
            i_dc.get(i),
            i_pr.get(i),
            i_pd.get(i),
            i_px.get(i),
            i_rv.get(i),
            &mut a,
            nb,
            &b,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (ri, di, astrom))]
fn aticq(ri: f64, di: f64, astrom: &Astrom) -> (f64, f64) {
    let mut a = astrom.inner;
    rastro::aticq(ri, di, &mut a)
}

#[pyfunction]
#[pyo3(signature = (ri, di, astrom, *, parallel = true))]
fn aticq_batch<'py>(
    py: Python<'py>,
    ri: &Bound<'py, PyAny>,
    di: &Bound<'py, PyAny>,
    astrom: &Astrom,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p_ri = parse_batch_arg(ri, "ri")?;
    let p_di = parse_batch_arg(di, "di")?;
    let n = resolve_batch_len(&[("ri", &p_ri), ("di", &p_di)])?;
    let c_ri = p_ri.to_contiguous();
    let c_di = p_di.to_contiguous();
    let i_ri = c_ri.as_input();
    let i_di = c_di.as_input();
    let base_astrom = astrom.inner;
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        let mut a = base_astrom;
        rastro::aticq(i_ri.get(i), i_di.get(i), &mut a)
    }))
}

#[pyfunction]
#[pyo3(signature = (ri, di, astrom, bodies))]
fn aticqn(ri: f64, di: f64, astrom: &Astrom, bodies: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let b = extract_ld_bodies(bodies)?;
    let mut a = astrom.inner;
    Ok(rastro::aticqn(ri, di, &mut a, b.len() as i32, &b))
}

#[pyfunction]
#[pyo3(signature = (ri, di, astrom, bodies, *, parallel = true))]
fn aticqn_batch<'py>(
    py: Python<'py>,
    ri: &Bound<'py, PyAny>,
    di: &Bound<'py, PyAny>,
    astrom: &Astrom,
    bodies: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let b = extract_ld_bodies(bodies)?;
    let nb = b.len() as i32;
    let p_ri = parse_batch_arg(ri, "ri")?;
    let p_di = parse_batch_arg(di, "di")?;
    let n = resolve_batch_len(&[("ri", &p_ri), ("di", &p_di)])?;
    let c_ri = p_ri.to_contiguous();
    let c_di = p_di.to_contiguous();
    let i_ri = c_ri.as_input();
    let i_di = c_di.as_input();
    let base_astrom = astrom.inner;
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        let mut a = base_astrom;
        rastro::aticqn(i_ri.get(i), i_di.get(i), &mut a, nb, &b)
    }))
}

#[pyfunction]
#[pyo3(signature = (ri, di, astrom))]
fn atioq(ri: f64, di: f64, astrom: &Astrom) -> (f64, f64, f64, f64, f64) {
    rastro::atioq(ri, di, &astrom.inner)
}

#[pyfunction]
#[pyo3(signature = (ri, di, astrom, *, parallel = true))]
fn atioq_batch<'py>(
    py: Python<'py>,
    ri: &Bound<'py, PyAny>,
    di: &Bound<'py, PyAny>,
    astrom: &Astrom,
    parallel: bool,
) -> PyResult<Out5<'py>> {
    let p_ri = parse_batch_arg(ri, "ri")?;
    let p_di = parse_batch_arg(di, "di")?;
    let n = resolve_batch_len(&[("ri", &p_ri), ("di", &p_di)])?;
    let c_ri = p_ri.to_contiguous();
    let c_di = p_di.to_contiguous();
    let i_ri = c_ri.as_input();
    let i_di = c_di.as_input();
    let a = astrom.inner;
    Ok(run_batch_5(py, n, parallel, ParallelHint::Default, |i| {
        rastro::atioq(i_ri.get(i), i_di.get(i), &a)
    }))
}

#[pyfunction]
#[pyo3(signature = (type_, ob1, ob2, astrom))]
fn atoiq(type_: &str, ob1: f64, ob2: f64, astrom: &Astrom) -> (f64, f64) {
    rastro::atoiq(type_, ob1, ob2, &astrom.inner)
}

#[pyfunction]
#[pyo3(signature = (type_, ob1, ob2, astrom, *, parallel = true))]
fn atoiq_batch<'py>(
    py: Python<'py>,
    type_: &str,
    ob1: &Bound<'py, PyAny>,
    ob2: &Bound<'py, PyAny>,
    astrom: &Astrom,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p_ob1 = parse_batch_arg(ob1, "ob1")?;
    let p_ob2 = parse_batch_arg(ob2, "ob2")?;
    let n = resolve_batch_len(&[("ob1", &p_ob1), ("ob2", &p_ob2)])?;
    let c_ob1 = p_ob1.to_contiguous();
    let c_ob2 = p_ob2.to_contiguous();
    let i_ob1 = c_ob1.as_input();
    let i_ob2 = c_ob2.as_input();
    let a = astrom.inner;
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        rastro::atoiq(type_, i_ob1.get(i), i_ob2.get(i), &a)
    }))
}

// -----------------------------------------------------------------------------
// All-in-one *13 transforms (scalar + _batch with automatic hoisting)
// -----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, date1, date2))]
#[allow(clippy::too_many_arguments)]
fn atcc13(
    py: Python<'_>,
    rc: f64,
    dc: f64,
    pr: f64,
    pd: f64,
    px: f64,
    rv: f64,
    date1: f64,
    date2: f64,
) -> PyResult<(f64, f64)> {
    if let Err(code) = check_epv00_range(date1, date2) {
        return Err(status_err(py, "atcc13", code, None));
    }
    Ok(rastro::atcc13(rc, dc, pr, pd, px, rv, date1, date2))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, date1, date2, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn atcc13_batch<'py>(
    py: Python<'py>,
    rc: &Bound<'py, PyAny>,
    dc: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    pd: &Bound<'py, PyAny>,
    px: &Bound<'py, PyAny>,
    rv: &Bound<'py, PyAny>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out2<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p_rc = parse_batch_arg(rc, "rc")?;
    let p_dc = parse_batch_arg(dc, "dc")?;
    let p_pr = parse_batch_arg(pr, "pr")?;
    let p_pd = parse_batch_arg(pd, "pd")?;
    let p_px = parse_batch_arg(px, "px")?;
    let p_rv = parse_batch_arg(rv, "rv")?;
    let p_d1 = parse_batch_arg(date1, "date1")?;
    let p_d2 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[
        ("rc", &p_rc),
        ("dc", &p_dc),
        ("pr", &p_pr),
        ("pd", &p_pd),
        ("px", &p_px),
        ("rv", &p_rv),
        ("date1", &p_d1),
        ("date2", &p_d2),
    ])?;
    let c_rc = p_rc.to_contiguous();
    let c_dc = p_dc.to_contiguous();
    let c_pr = p_pr.to_contiguous();
    let c_pd = p_pd.to_contiguous();
    let c_px = p_px.to_contiguous();
    let c_rv = p_rv.to_contiguous();
    let c_d1 = p_d1.to_contiguous();
    let c_d2 = p_d2.to_contiguous();
    let i_rc = c_rc.as_input();
    let i_dc = c_dc.as_input();
    let i_pr = c_pr.as_input();
    let i_pd = c_pd.as_input();
    let i_px = c_px.as_input();
    let i_rv = c_rv.as_input();
    let i_d1 = c_d1.as_input();
    let i_d2 = c_d2.as_input();

    if n == 0 {
        return Ok((nan_array(py, 0), nan_array(py, 0)));
    }

    if i_d1.is_scalar() && i_d2.is_scalar() {
        let d1 = i_d1.get(0);
        let d2 = i_d2.get(0);
        match apci13_guarded(d1, d2) {
            Ok((astrom, _)) => Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
                rastro::atccq(
                    i_rc.get(i),
                    i_dc.get(i),
                    i_pr.get(i),
                    i_pd.get(i),
                    i_px.get(i),
                    i_rv.get(i),
                    &astrom,
                )
            })),
            Err(code) => match err_mode {
                OnError::Raise => Err(status_err(py, "atcc13_batch", code, Some(0))),
                OnError::Nan => Ok((nan_array(py, n), nan_array(py, n))),
            },
        }
    } else {
        run_fallible_batch_2(
            py,
            "atcc13_batch",
            n,
            parallel,
            ParallelHint::Heavy,
            err_mode,
            |i| {
                let d1 = i_d1.get(i);
                let d2 = i_d2.get(i);
                check_epv00_range(d1, d2)?;
                Ok(rastro::atcc13(
                    i_rc.get(i),
                    i_dc.get(i),
                    i_pr.get(i),
                    i_pd.get(i),
                    i_px.get(i),
                    i_rv.get(i),
                    d1,
                    d2,
                ))
            },
        )
    }
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, date1, date2))]
#[allow(clippy::too_many_arguments)]
fn atci13(
    py: Python<'_>,
    rc: f64,
    dc: f64,
    pr: f64,
    pd: f64,
    px: f64,
    rv: f64,
    date1: f64,
    date2: f64,
) -> PyResult<(f64, f64, f64)> {
    if let Err(code) = check_epv00_range(date1, date2) {
        return Err(status_err(py, "atci13", code, None));
    }
    Ok(rastro::atci13(rc, dc, pr, pd, px, rv, date1, date2))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, date1, date2, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn atci13_batch<'py>(
    py: Python<'py>,
    rc: &Bound<'py, PyAny>,
    dc: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    pd: &Bound<'py, PyAny>,
    px: &Bound<'py, PyAny>,
    rv: &Bound<'py, PyAny>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out3<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p_rc = parse_batch_arg(rc, "rc")?;
    let p_dc = parse_batch_arg(dc, "dc")?;
    let p_pr = parse_batch_arg(pr, "pr")?;
    let p_pd = parse_batch_arg(pd, "pd")?;
    let p_px = parse_batch_arg(px, "px")?;
    let p_rv = parse_batch_arg(rv, "rv")?;
    let p_d1 = parse_batch_arg(date1, "date1")?;
    let p_d2 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[
        ("rc", &p_rc),
        ("dc", &p_dc),
        ("pr", &p_pr),
        ("pd", &p_pd),
        ("px", &p_px),
        ("rv", &p_rv),
        ("date1", &p_d1),
        ("date2", &p_d2),
    ])?;
    let c_rc = p_rc.to_contiguous();
    let c_dc = p_dc.to_contiguous();
    let c_pr = p_pr.to_contiguous();
    let c_pd = p_pd.to_contiguous();
    let c_px = p_px.to_contiguous();
    let c_rv = p_rv.to_contiguous();
    let c_d1 = p_d1.to_contiguous();
    let c_d2 = p_d2.to_contiguous();
    let i_rc = c_rc.as_input();
    let i_dc = c_dc.as_input();
    let i_pr = c_pr.as_input();
    let i_pd = c_pd.as_input();
    let i_px = c_px.as_input();
    let i_rv = c_rv.as_input();
    let i_d1 = c_d1.as_input();
    let i_d2 = c_d2.as_input();

    if n == 0 {
        return Ok((nan_array(py, 0), nan_array(py, 0), nan_array(py, 0)));
    }

    if i_d1.is_scalar() && i_d2.is_scalar() {
        let d1 = i_d1.get(0);
        let d2 = i_d2.get(0);
        match apci13_guarded(d1, d2) {
            Ok((base_astrom, eo)) => {
                let (ri_arr, di_arr) = run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
                    let mut a = base_astrom;
                    rastro::atciq(
                        i_rc.get(i),
                        i_dc.get(i),
                        i_pr.get(i),
                        i_pd.get(i),
                        i_px.get(i),
                        i_rv.get(i),
                        &mut a,
                    )
                });
                let eo_arr = PyArray1::from_vec(py, vec![eo; n]);
                Ok((ri_arr, di_arr, eo_arr))
            }
            Err(code) => match err_mode {
                OnError::Raise => Err(status_err(py, "atci13_batch", code, Some(0))),
                OnError::Nan => Ok((nan_array(py, n), nan_array(py, n), nan_array(py, n))),
            },
        }
    } else {
        run_fallible_batch_3(
            py,
            "atci13_batch",
            n,
            parallel,
            ParallelHint::Heavy,
            err_mode,
            |i| {
                let d1 = i_d1.get(i);
                let d2 = i_d2.get(i);
                check_epv00_range(d1, d2)?;
                Ok(rastro::atci13(
                    i_rc.get(i),
                    i_dc.get(i),
                    i_pr.get(i),
                    i_pd.get(i),
                    i_px.get(i),
                    i_rv.get(i),
                    d1,
                    d2,
                ))
            },
        )
    }
}

#[pyfunction]
#[pyo3(signature = (ri, di, date1, date2))]
fn atic13(py: Python<'_>, ri: f64, di: f64, date1: f64, date2: f64) -> PyResult<(f64, f64, f64)> {
    if let Err(code) = check_epv00_range(date1, date2) {
        return Err(status_err(py, "atic13", code, None));
    }
    Ok(rastro::atic13(ri, di, date1, date2))
}

#[pyfunction]
#[pyo3(signature = (ri, di, date1, date2, *, parallel = true, on_error = "raise"))]
fn atic13_batch<'py>(
    py: Python<'py>,
    ri: &Bound<'py, PyAny>,
    di: &Bound<'py, PyAny>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out3<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p_ri = parse_batch_arg(ri, "ri")?;
    let p_di = parse_batch_arg(di, "di")?;
    let p_d1 = parse_batch_arg(date1, "date1")?;
    let p_d2 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[
        ("ri", &p_ri),
        ("di", &p_di),
        ("date1", &p_d1),
        ("date2", &p_d2),
    ])?;
    let c_ri = p_ri.to_contiguous();
    let c_di = p_di.to_contiguous();
    let c_d1 = p_d1.to_contiguous();
    let c_d2 = p_d2.to_contiguous();
    let i_ri = c_ri.as_input();
    let i_di = c_di.as_input();
    let i_d1 = c_d1.as_input();
    let i_d2 = c_d2.as_input();

    if n == 0 {
        return Ok((nan_array(py, 0), nan_array(py, 0), nan_array(py, 0)));
    }

    if i_d1.is_scalar() && i_d2.is_scalar() {
        let d1 = i_d1.get(0);
        let d2 = i_d2.get(0);
        match apci13_guarded(d1, d2) {
            Ok((base_astrom, eo)) => {
                let (rc_arr, dc_arr) = run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
                    let mut a = base_astrom;
                    rastro::aticq(i_ri.get(i), i_di.get(i), &mut a)
                });
                let eo_arr = PyArray1::from_vec(py, vec![eo; n]);
                Ok((rc_arr, dc_arr, eo_arr))
            }
            Err(code) => match err_mode {
                OnError::Raise => Err(status_err(py, "atic13_batch", code, Some(0))),
                OnError::Nan => Ok((nan_array(py, n), nan_array(py, n), nan_array(py, n))),
            },
        }
    } else {
        run_fallible_batch_3(
            py,
            "atic13_batch",
            n,
            parallel,
            ParallelHint::Heavy,
            err_mode,
            |i| {
                let d1 = i_d1.get(i);
                let d2 = i_d2.get(i);
                check_epv00_range(d1, d2)?;
                Ok(rastro::atic13(i_ri.get(i), i_di.get(i), d1, d2))
            },
        )
    }
}

#[pyfunction]
#[pyo3(signature = (ri, di, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl))]
#[allow(clippy::too_many_arguments)]
fn atio13(
    py: Python<'_>,
    ri: f64,
    di: f64,
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    if let Err(code) = check_utc_finite(utc1, utc2) {
        return Err(status_err(py, "atio13", code, None));
    }
    rastro::atio13(
        ri, di, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    .map_err(|code| status_err(py, "atio13", code, None))
}

#[pyfunction]
#[pyo3(signature = (ri, di, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn atio13_batch<'py>(
    py: Python<'py>,
    ri: &Bound<'py, PyAny>,
    di: &Bound<'py, PyAny>,
    utc1: &Bound<'py, PyAny>,
    utc2: &Bound<'py, PyAny>,
    dut1: &Bound<'py, PyAny>,
    elong: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    hm: &Bound<'py, PyAny>,
    xp: &Bound<'py, PyAny>,
    yp: &Bound<'py, PyAny>,
    phpa: &Bound<'py, PyAny>,
    tc: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    wl: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out5<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p_ri = parse_batch_arg(ri, "ri")?;
    let p_di = parse_batch_arg(di, "di")?;
    let p_utc1 = parse_batch_arg(utc1, "utc1")?;
    let p_utc2 = parse_batch_arg(utc2, "utc2")?;
    let p_dut1 = parse_batch_arg(dut1, "dut1")?;
    let p_elong = parse_batch_arg(elong, "elong")?;
    let p_phi = parse_batch_arg(phi, "phi")?;
    let p_hm = parse_batch_arg(hm, "hm")?;
    let p_xp = parse_batch_arg(xp, "xp")?;
    let p_yp = parse_batch_arg(yp, "yp")?;
    let p_phpa = parse_batch_arg(phpa, "phpa")?;
    let p_tc = parse_batch_arg(tc, "tc")?;
    let p_rh = parse_batch_arg(rh, "rh")?;
    let p_wl = parse_batch_arg(wl, "wl")?;
    let n = resolve_batch_len(&[
        ("ri", &p_ri),
        ("di", &p_di),
        ("utc1", &p_utc1),
        ("utc2", &p_utc2),
        ("dut1", &p_dut1),
        ("elong", &p_elong),
        ("phi", &p_phi),
        ("hm", &p_hm),
        ("xp", &p_xp),
        ("yp", &p_yp),
        ("phpa", &p_phpa),
        ("tc", &p_tc),
        ("rh", &p_rh),
        ("wl", &p_wl),
    ])?;
    let c_ri = p_ri.to_contiguous();
    let c_di = p_di.to_contiguous();
    let c_utc1 = p_utc1.to_contiguous();
    let c_utc2 = p_utc2.to_contiguous();
    let c_dut1 = p_dut1.to_contiguous();
    let c_elong = p_elong.to_contiguous();
    let c_phi = p_phi.to_contiguous();
    let c_hm = p_hm.to_contiguous();
    let c_xp = p_xp.to_contiguous();
    let c_yp = p_yp.to_contiguous();
    let c_phpa = p_phpa.to_contiguous();
    let c_tc = p_tc.to_contiguous();
    let c_rh = p_rh.to_contiguous();
    let c_wl = p_wl.to_contiguous();

    let i_ri = c_ri.as_input();
    let i_di = c_di.as_input();
    let i_utc1 = c_utc1.as_input();
    let i_utc2 = c_utc2.as_input();
    let i_dut1 = c_dut1.as_input();
    let i_elong = c_elong.as_input();
    let i_phi = c_phi.as_input();
    let i_hm = c_hm.as_input();
    let i_xp = c_xp.as_input();
    let i_yp = c_yp.as_input();
    let i_phpa = c_phpa.as_input();
    let i_tc = c_tc.as_input();
    let i_rh = c_rh.as_input();
    let i_wl = c_wl.as_input();

    if n == 0 {
        return Ok((
            nan_array(py, 0),
            nan_array(py, 0),
            nan_array(py, 0),
            nan_array(py, 0),
            nan_array(py, 0),
        ));
    }

    let star_indep_scalar = i_utc1.is_scalar()
        && i_utc2.is_scalar()
        && i_dut1.is_scalar()
        && i_elong.is_scalar()
        && i_phi.is_scalar()
        && i_hm.is_scalar()
        && i_xp.is_scalar()
        && i_yp.is_scalar()
        && i_phpa.is_scalar()
        && i_tc.is_scalar()
        && i_rh.is_scalar()
        && i_wl.is_scalar();

    if star_indep_scalar {
        match apio13_guarded(
            i_utc1.get(0),
            i_utc2.get(0),
            i_dut1.get(0),
            i_elong.get(0),
            i_phi.get(0),
            i_hm.get(0),
            i_xp.get(0),
            i_yp.get(0),
            i_phpa.get(0),
            i_tc.get(0),
            i_rh.get(0),
            i_wl.get(0),
        ) {
            Ok(astrom) => Ok(run_batch_5(py, n, parallel, ParallelHint::Default, |i| {
                rastro::atioq(i_ri.get(i), i_di.get(i), &astrom)
            })),
            Err(code) => match err_mode {
                OnError::Raise => Err(status_err(py, "atio13_batch", code, Some(0))),
                OnError::Nan => Ok((
                    nan_array(py, n),
                    nan_array(py, n),
                    nan_array(py, n),
                    nan_array(py, n),
                    nan_array(py, n),
                )),
            },
        }
    } else {
        run_fallible_batch_5(
            py,
            "atio13_batch",
            n,
            parallel,
            ParallelHint::Heavy,
            err_mode,
            |i| {
                let u1 = i_utc1.get(i);
                let u2 = i_utc2.get(i);
                check_utc_finite(u1, u2)?;
                rastro::atio13(
                    i_ri.get(i),
                    i_di.get(i),
                    u1,
                    u2,
                    i_dut1.get(i),
                    i_elong.get(i),
                    i_phi.get(i),
                    i_hm.get(i),
                    i_xp.get(i),
                    i_yp.get(i),
                    i_phpa.get(i),
                    i_tc.get(i),
                    i_rh.get(i),
                    i_wl.get(i),
                )
            },
        )
    }
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl))]
#[allow(clippy::too_many_arguments)]
fn atco13(
    py: Python<'_>,
    rc: f64,
    dc: f64,
    pr: f64,
    pd: f64,
    px: f64,
    rv: f64,
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    if let Err(code) = check_utc_epv00_range(utc1, utc2) {
        return Err(status_err(py, "atco13", code, None));
    }
    rastro::atco13(
        rc, dc, pr, pd, px, rv, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    .map_err(|code| status_err(py, "atco13", code, None))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn atco13_batch<'py>(
    py: Python<'py>,
    rc: &Bound<'py, PyAny>,
    dc: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    pd: &Bound<'py, PyAny>,
    px: &Bound<'py, PyAny>,
    rv: &Bound<'py, PyAny>,
    utc1: &Bound<'py, PyAny>,
    utc2: &Bound<'py, PyAny>,
    dut1: &Bound<'py, PyAny>,
    elong: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    hm: &Bound<'py, PyAny>,
    xp: &Bound<'py, PyAny>,
    yp: &Bound<'py, PyAny>,
    phpa: &Bound<'py, PyAny>,
    tc: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    wl: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out6<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p_rc = parse_batch_arg(rc, "rc")?;
    let p_dc = parse_batch_arg(dc, "dc")?;
    let p_pr = parse_batch_arg(pr, "pr")?;
    let p_pd = parse_batch_arg(pd, "pd")?;
    let p_px = parse_batch_arg(px, "px")?;
    let p_rv = parse_batch_arg(rv, "rv")?;
    let p_utc1 = parse_batch_arg(utc1, "utc1")?;
    let p_utc2 = parse_batch_arg(utc2, "utc2")?;
    let p_dut1 = parse_batch_arg(dut1, "dut1")?;
    let p_elong = parse_batch_arg(elong, "elong")?;
    let p_phi = parse_batch_arg(phi, "phi")?;
    let p_hm = parse_batch_arg(hm, "hm")?;
    let p_xp = parse_batch_arg(xp, "xp")?;
    let p_yp = parse_batch_arg(yp, "yp")?;
    let p_phpa = parse_batch_arg(phpa, "phpa")?;
    let p_tc = parse_batch_arg(tc, "tc")?;
    let p_rh = parse_batch_arg(rh, "rh")?;
    let p_wl = parse_batch_arg(wl, "wl")?;

    let n = resolve_batch_len(&[
        ("rc", &p_rc),
        ("dc", &p_dc),
        ("pr", &p_pr),
        ("pd", &p_pd),
        ("px", &p_px),
        ("rv", &p_rv),
        ("utc1", &p_utc1),
        ("utc2", &p_utc2),
        ("dut1", &p_dut1),
        ("elong", &p_elong),
        ("phi", &p_phi),
        ("hm", &p_hm),
        ("xp", &p_xp),
        ("yp", &p_yp),
        ("phpa", &p_phpa),
        ("tc", &p_tc),
        ("rh", &p_rh),
        ("wl", &p_wl),
    ])?;

    let c_rc = p_rc.to_contiguous();
    let c_dc = p_dc.to_contiguous();
    let c_pr = p_pr.to_contiguous();
    let c_pd = p_pd.to_contiguous();
    let c_px = p_px.to_contiguous();
    let c_rv = p_rv.to_contiguous();
    let c_utc1 = p_utc1.to_contiguous();
    let c_utc2 = p_utc2.to_contiguous();
    let c_dut1 = p_dut1.to_contiguous();
    let c_elong = p_elong.to_contiguous();
    let c_phi = p_phi.to_contiguous();
    let c_hm = p_hm.to_contiguous();
    let c_xp = p_xp.to_contiguous();
    let c_yp = p_yp.to_contiguous();
    let c_phpa = p_phpa.to_contiguous();
    let c_tc = p_tc.to_contiguous();
    let c_rh = p_rh.to_contiguous();
    let c_wl = p_wl.to_contiguous();

    let i_rc = c_rc.as_input();
    let i_dc = c_dc.as_input();
    let i_pr = c_pr.as_input();
    let i_pd = c_pd.as_input();
    let i_px = c_px.as_input();
    let i_rv = c_rv.as_input();
    let i_utc1 = c_utc1.as_input();
    let i_utc2 = c_utc2.as_input();
    let i_dut1 = c_dut1.as_input();
    let i_elong = c_elong.as_input();
    let i_phi = c_phi.as_input();
    let i_hm = c_hm.as_input();
    let i_xp = c_xp.as_input();
    let i_yp = c_yp.as_input();
    let i_phpa = c_phpa.as_input();
    let i_tc = c_tc.as_input();
    let i_rh = c_rh.as_input();
    let i_wl = c_wl.as_input();

    if n == 0 {
        return Ok((
            nan_array(py, 0),
            nan_array(py, 0),
            nan_array(py, 0),
            nan_array(py, 0),
            nan_array(py, 0),
            nan_array(py, 0),
        ));
    }

    let star_indep_scalar = i_utc1.is_scalar()
        && i_utc2.is_scalar()
        && i_dut1.is_scalar()
        && i_elong.is_scalar()
        && i_phi.is_scalar()
        && i_hm.is_scalar()
        && i_xp.is_scalar()
        && i_yp.is_scalar()
        && i_phpa.is_scalar()
        && i_tc.is_scalar()
        && i_rh.is_scalar()
        && i_wl.is_scalar();

    if star_indep_scalar {
        match apco13_guarded(
            i_utc1.get(0),
            i_utc2.get(0),
            i_dut1.get(0),
            i_elong.get(0),
            i_phi.get(0),
            i_hm.get(0),
            i_xp.get(0),
            i_yp.get(0),
            i_phpa.get(0),
            i_tc.get(0),
            i_rh.get(0),
            i_wl.get(0),
        ) {
            Ok((base_astrom, eo)) => {
                let (aob, zob, hob, dob, rob) =
                    run_batch_5(py, n, parallel, ParallelHint::Default, |i| {
                        let mut a = base_astrom;
                        let (ri, di) = rastro::atciq(
                            i_rc.get(i),
                            i_dc.get(i),
                            i_pr.get(i),
                            i_pd.get(i),
                            i_px.get(i),
                            i_rv.get(i),
                            &mut a,
                        );
                        rastro::atioq(ri, di, &a)
                    });
                let eo_arr = PyArray1::from_vec(py, vec![eo; n]);
                Ok((aob, zob, hob, dob, rob, eo_arr))
            }
            Err(code) => match err_mode {
                OnError::Raise => Err(status_err(py, "atco13_batch", code, Some(0))),
                OnError::Nan => Ok((
                    nan_array(py, n),
                    nan_array(py, n),
                    nan_array(py, n),
                    nan_array(py, n),
                    nan_array(py, n),
                    nan_array(py, n),
                )),
            },
        }
    } else {
        run_fallible_batch_6(
            py,
            "atco13_batch",
            n,
            parallel,
            ParallelHint::Heavy,
            err_mode,
            |i| {
                let u1 = i_utc1.get(i);
                let u2 = i_utc2.get(i);
                check_utc_epv00_range(u1, u2)?;
                rastro::atco13(
                    i_rc.get(i),
                    i_dc.get(i),
                    i_pr.get(i),
                    i_pd.get(i),
                    i_px.get(i),
                    i_rv.get(i),
                    u1,
                    u2,
                    i_dut1.get(i),
                    i_elong.get(i),
                    i_phi.get(i),
                    i_hm.get(i),
                    i_xp.get(i),
                    i_yp.get(i),
                    i_phpa.get(i),
                    i_tc.get(i),
                    i_rh.get(i),
                    i_wl.get(i),
                )
            },
        )
    }
}

#[pyfunction]
#[pyo3(signature = (type_, ob1, ob2, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl))]
#[allow(clippy::too_many_arguments)]
fn atoc13(
    py: Python<'_>,
    type_: &str,
    ob1: f64,
    ob2: f64,
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> PyResult<(f64, f64)> {
    if let Err(code) = check_utc_epv00_range(utc1, utc2) {
        return Err(status_err(py, "atoc13", code, None));
    }
    rastro::atoc13(
        type_, ob1, ob2, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    .map_err(|code| status_err(py, "atoc13", code, None))
}

#[pyfunction]
#[pyo3(signature = (type_, ob1, ob2, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn atoc13_batch<'py>(
    py: Python<'py>,
    type_: &str,
    ob1: &Bound<'py, PyAny>,
    ob2: &Bound<'py, PyAny>,
    utc1: &Bound<'py, PyAny>,
    utc2: &Bound<'py, PyAny>,
    dut1: &Bound<'py, PyAny>,
    elong: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    hm: &Bound<'py, PyAny>,
    xp: &Bound<'py, PyAny>,
    yp: &Bound<'py, PyAny>,
    phpa: &Bound<'py, PyAny>,
    tc: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    wl: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out2<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p_ob1 = parse_batch_arg(ob1, "ob1")?;
    let p_ob2 = parse_batch_arg(ob2, "ob2")?;
    let p_utc1 = parse_batch_arg(utc1, "utc1")?;
    let p_utc2 = parse_batch_arg(utc2, "utc2")?;
    let p_dut1 = parse_batch_arg(dut1, "dut1")?;
    let p_elong = parse_batch_arg(elong, "elong")?;
    let p_phi = parse_batch_arg(phi, "phi")?;
    let p_hm = parse_batch_arg(hm, "hm")?;
    let p_xp = parse_batch_arg(xp, "xp")?;
    let p_yp = parse_batch_arg(yp, "yp")?;
    let p_phpa = parse_batch_arg(phpa, "phpa")?;
    let p_tc = parse_batch_arg(tc, "tc")?;
    let p_rh = parse_batch_arg(rh, "rh")?;
    let p_wl = parse_batch_arg(wl, "wl")?;

    let n = resolve_batch_len(&[
        ("ob1", &p_ob1),
        ("ob2", &p_ob2),
        ("utc1", &p_utc1),
        ("utc2", &p_utc2),
        ("dut1", &p_dut1),
        ("elong", &p_elong),
        ("phi", &p_phi),
        ("hm", &p_hm),
        ("xp", &p_xp),
        ("yp", &p_yp),
        ("phpa", &p_phpa),
        ("tc", &p_tc),
        ("rh", &p_rh),
        ("wl", &p_wl),
    ])?;

    let c_ob1 = p_ob1.to_contiguous();
    let c_ob2 = p_ob2.to_contiguous();
    let c_utc1 = p_utc1.to_contiguous();
    let c_utc2 = p_utc2.to_contiguous();
    let c_dut1 = p_dut1.to_contiguous();
    let c_elong = p_elong.to_contiguous();
    let c_phi = p_phi.to_contiguous();
    let c_hm = p_hm.to_contiguous();
    let c_xp = p_xp.to_contiguous();
    let c_yp = p_yp.to_contiguous();
    let c_phpa = p_phpa.to_contiguous();
    let c_tc = p_tc.to_contiguous();
    let c_rh = p_rh.to_contiguous();
    let c_wl = p_wl.to_contiguous();

    let i_ob1 = c_ob1.as_input();
    let i_ob2 = c_ob2.as_input();
    let i_utc1 = c_utc1.as_input();
    let i_utc2 = c_utc2.as_input();
    let i_dut1 = c_dut1.as_input();
    let i_elong = c_elong.as_input();
    let i_phi = c_phi.as_input();
    let i_hm = c_hm.as_input();
    let i_xp = c_xp.as_input();
    let i_yp = c_yp.as_input();
    let i_phpa = c_phpa.as_input();
    let i_tc = c_tc.as_input();
    let i_rh = c_rh.as_input();
    let i_wl = c_wl.as_input();

    if n == 0 {
        return Ok((nan_array(py, 0), nan_array(py, 0)));
    }

    let star_indep_scalar = i_utc1.is_scalar()
        && i_utc2.is_scalar()
        && i_dut1.is_scalar()
        && i_elong.is_scalar()
        && i_phi.is_scalar()
        && i_hm.is_scalar()
        && i_xp.is_scalar()
        && i_yp.is_scalar()
        && i_phpa.is_scalar()
        && i_tc.is_scalar()
        && i_rh.is_scalar()
        && i_wl.is_scalar();

    if star_indep_scalar {
        match apco13_guarded(
            i_utc1.get(0),
            i_utc2.get(0),
            i_dut1.get(0),
            i_elong.get(0),
            i_phi.get(0),
            i_hm.get(0),
            i_xp.get(0),
            i_yp.get(0),
            i_phpa.get(0),
            i_tc.get(0),
            i_rh.get(0),
            i_wl.get(0),
        ) {
            Ok((base_astrom, _)) => Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
                let mut a = base_astrom;
                let (ri, di) = rastro::atoiq(type_, i_ob1.get(i), i_ob2.get(i), &a);
                rastro::aticq(ri, di, &mut a)
            })),
            Err(code) => match err_mode {
                OnError::Raise => Err(status_err(py, "atoc13_batch", code, Some(0))),
                OnError::Nan => Ok((nan_array(py, n), nan_array(py, n))),
            },
        }
    } else {
        run_fallible_batch_2(
            py,
            "atoc13_batch",
            n,
            parallel,
            ParallelHint::Heavy,
            err_mode,
            |i| {
                let u1 = i_utc1.get(i);
                let u2 = i_utc2.get(i);
                check_utc_epv00_range(u1, u2)?;
                rastro::atoc13(
                    type_,
                    i_ob1.get(i),
                    i_ob2.get(i),
                    u1,
                    u2,
                    i_dut1.get(i),
                    i_elong.get(i),
                    i_phi.get(i),
                    i_hm.get(i),
                    i_xp.get(i),
                    i_yp.get(i),
                    i_phpa.get(i),
                    i_tc.get(i),
                    i_rh.get(i),
                    i_wl.get(i),
                )
            },
        )
    }
}

#[pyfunction]
#[pyo3(signature = (type_, ob1, ob2, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl))]
#[allow(clippy::too_many_arguments)]
fn atoi13(
    py: Python<'_>,
    type_: &str,
    ob1: f64,
    ob2: f64,
    utc1: f64,
    utc2: f64,
    dut1: f64,
    elong: f64,
    phi: f64,
    hm: f64,
    xp: f64,
    yp: f64,
    phpa: f64,
    tc: f64,
    rh: f64,
    wl: f64,
) -> PyResult<(f64, f64)> {
    if let Err(code) = check_utc_finite(utc1, utc2) {
        return Err(status_err(py, "atoi13", code, None));
    }
    rastro::atoi13(
        type_, ob1, ob2, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    .map_err(|code| status_err(py, "atoi13", code, None))
}

#[pyfunction]
#[pyo3(signature = (type_, ob1, ob2, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn atoi13_batch<'py>(
    py: Python<'py>,
    type_: &str,
    ob1: &Bound<'py, PyAny>,
    ob2: &Bound<'py, PyAny>,
    utc1: &Bound<'py, PyAny>,
    utc2: &Bound<'py, PyAny>,
    dut1: &Bound<'py, PyAny>,
    elong: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    hm: &Bound<'py, PyAny>,
    xp: &Bound<'py, PyAny>,
    yp: &Bound<'py, PyAny>,
    phpa: &Bound<'py, PyAny>,
    tc: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    wl: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out2<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p_ob1 = parse_batch_arg(ob1, "ob1")?;
    let p_ob2 = parse_batch_arg(ob2, "ob2")?;
    let p_utc1 = parse_batch_arg(utc1, "utc1")?;
    let p_utc2 = parse_batch_arg(utc2, "utc2")?;
    let p_dut1 = parse_batch_arg(dut1, "dut1")?;
    let p_elong = parse_batch_arg(elong, "elong")?;
    let p_phi = parse_batch_arg(phi, "phi")?;
    let p_hm = parse_batch_arg(hm, "hm")?;
    let p_xp = parse_batch_arg(xp, "xp")?;
    let p_yp = parse_batch_arg(yp, "yp")?;
    let p_phpa = parse_batch_arg(phpa, "phpa")?;
    let p_tc = parse_batch_arg(tc, "tc")?;
    let p_rh = parse_batch_arg(rh, "rh")?;
    let p_wl = parse_batch_arg(wl, "wl")?;

    let n = resolve_batch_len(&[
        ("ob1", &p_ob1),
        ("ob2", &p_ob2),
        ("utc1", &p_utc1),
        ("utc2", &p_utc2),
        ("dut1", &p_dut1),
        ("elong", &p_elong),
        ("phi", &p_phi),
        ("hm", &p_hm),
        ("xp", &p_xp),
        ("yp", &p_yp),
        ("phpa", &p_phpa),
        ("tc", &p_tc),
        ("rh", &p_rh),
        ("wl", &p_wl),
    ])?;

    let c_ob1 = p_ob1.to_contiguous();
    let c_ob2 = p_ob2.to_contiguous();
    let c_utc1 = p_utc1.to_contiguous();
    let c_utc2 = p_utc2.to_contiguous();
    let c_dut1 = p_dut1.to_contiguous();
    let c_elong = p_elong.to_contiguous();
    let c_phi = p_phi.to_contiguous();
    let c_hm = p_hm.to_contiguous();
    let c_xp = p_xp.to_contiguous();
    let c_yp = p_yp.to_contiguous();
    let c_phpa = p_phpa.to_contiguous();
    let c_tc = p_tc.to_contiguous();
    let c_rh = p_rh.to_contiguous();
    let c_wl = p_wl.to_contiguous();

    let i_ob1 = c_ob1.as_input();
    let i_ob2 = c_ob2.as_input();
    let i_utc1 = c_utc1.as_input();
    let i_utc2 = c_utc2.as_input();
    let i_dut1 = c_dut1.as_input();
    let i_elong = c_elong.as_input();
    let i_phi = c_phi.as_input();
    let i_hm = c_hm.as_input();
    let i_xp = c_xp.as_input();
    let i_yp = c_yp.as_input();
    let i_phpa = c_phpa.as_input();
    let i_tc = c_tc.as_input();
    let i_rh = c_rh.as_input();
    let i_wl = c_wl.as_input();

    if n == 0 {
        return Ok((nan_array(py, 0), nan_array(py, 0)));
    }

    let star_indep_scalar = i_utc1.is_scalar()
        && i_utc2.is_scalar()
        && i_dut1.is_scalar()
        && i_elong.is_scalar()
        && i_phi.is_scalar()
        && i_hm.is_scalar()
        && i_xp.is_scalar()
        && i_yp.is_scalar()
        && i_phpa.is_scalar()
        && i_tc.is_scalar()
        && i_rh.is_scalar()
        && i_wl.is_scalar();

    if star_indep_scalar {
        match apio13_guarded(
            i_utc1.get(0),
            i_utc2.get(0),
            i_dut1.get(0),
            i_elong.get(0),
            i_phi.get(0),
            i_hm.get(0),
            i_xp.get(0),
            i_yp.get(0),
            i_phpa.get(0),
            i_tc.get(0),
            i_rh.get(0),
            i_wl.get(0),
        ) {
            Ok(astrom) => Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
                rastro::atoiq(type_, i_ob1.get(i), i_ob2.get(i), &astrom)
            })),
            Err(code) => match err_mode {
                OnError::Raise => Err(status_err(py, "atoi13_batch", code, Some(0))),
                OnError::Nan => Ok((nan_array(py, n), nan_array(py, n))),
            },
        }
    } else {
        run_fallible_batch_2(
            py,
            "atoi13_batch",
            n,
            parallel,
            ParallelHint::Heavy,
            err_mode,
            |i| {
                let u1 = i_utc1.get(i);
                let u2 = i_utc2.get(i);
                check_utc_finite(u1, u2)?;
                rastro::atoi13(
                    type_,
                    i_ob1.get(i),
                    i_ob2.get(i),
                    u1,
                    u2,
                    i_dut1.get(i),
                    i_elong.get(i),
                    i_phi.get(i),
                    i_hm.get(i),
                    i_xp.get(i),
                    i_yp.get(i),
                    i_phpa.get(i),
                    i_tc.get(i),
                    i_rh.get(i),
                    i_wl.get(i),
                )
            },
        )
    }
}

// -----------------------------------------------------------------------------
// Space motion & remaining astro routines
// -----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (ra1, dec1, pmr1, pmd1, px1, rv1, ep1a, ep1b, ep2a, ep2b))]
#[allow(clippy::too_many_arguments)]
fn pmsafe(
    py: Python<'_>,
    ra1: f64,
    dec1: f64,
    pmr1: f64,
    pmd1: f64,
    px1: f64,
    rv1: f64,
    ep1a: f64,
    ep1b: f64,
    ep2a: f64,
    ep2b: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, i32)> {
    let (res, status) = rastro::pmsafe(ra1, dec1, pmr1, pmd1, px1, rv1, ep1a, ep1b, ep2a, ep2b)
        .map_err(|code| status_err(py, "pmsafe", code, None))?;
    Ok((res[0], res[1], res[2], res[3], res[4], res[5], status))
}

#[pyfunction]
#[pyo3(signature = (ra1, dec1, pmr1, pmd1, px1, rv1, ep1a, ep1b, ep2a, ep2b, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn pmsafe_batch<'py>(
    py: Python<'py>,
    ra1: &Bound<'py, PyAny>,
    dec1: &Bound<'py, PyAny>,
    pmr1: &Bound<'py, PyAny>,
    pmd1: &Bound<'py, PyAny>,
    px1: &Bound<'py, PyAny>,
    rv1: &Bound<'py, PyAny>,
    ep1a: &Bound<'py, PyAny>,
    ep1b: &Bound<'py, PyAny>,
    ep2a: &Bound<'py, PyAny>,
    ep2b: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out6<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p0 = parse_batch_arg(ra1, "ra1")?;
    let p1 = parse_batch_arg(dec1, "dec1")?;
    let p2 = parse_batch_arg(pmr1, "pmr1")?;
    let p3 = parse_batch_arg(pmd1, "pmd1")?;
    let p4 = parse_batch_arg(px1, "px1")?;
    let p5 = parse_batch_arg(rv1, "rv1")?;
    let p6 = parse_batch_arg(ep1a, "ep1a")?;
    let p7 = parse_batch_arg(ep1b, "ep1b")?;
    let p8 = parse_batch_arg(ep2a, "ep2a")?;
    let p9 = parse_batch_arg(ep2b, "ep2b")?;
    let n = resolve_batch_len(&[
        ("ra1", &p0),
        ("dec1", &p1),
        ("pmr1", &p2),
        ("pmd1", &p3),
        ("px1", &p4),
        ("rv1", &p5),
        ("ep1a", &p6),
        ("ep1b", &p7),
        ("ep2a", &p8),
        ("ep2b", &p9),
    ])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let c4 = p4.to_contiguous();
    let c5 = p5.to_contiguous();
    let c6 = p6.to_contiguous();
    let c7 = p7.to_contiguous();
    let c8 = p8.to_contiguous();
    let c9 = p9.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    let i4 = c4.as_input();
    let i5 = c5.as_input();
    let i6 = c6.as_input();
    let i7 = c7.as_input();
    let i8 = c8.as_input();
    let i9 = c9.as_input();
    run_fallible_batch_6(
        py,
        "pmsafe_batch",
        n,
        parallel,
        ParallelHint::Default,
        err_mode,
        |i| {
            let (res, _) = rastro::pmsafe(
                i0.get(i),
                i1.get(i),
                i2.get(i),
                i3.get(i),
                i4.get(i),
                i5.get(i),
                i6.get(i),
                i7.get(i),
                i8.get(i),
                i9.get(i),
            )?;
            Ok((res[0], res[1], res[2], res[3], res[4], res[5]))
        },
    )
}

#[pyfunction]
#[pyo3(signature = (ra1, dec1, pmr1, pmd1, px1, rv1, ep1a, ep1b, ep2a, ep2b))]
#[allow(clippy::too_many_arguments)]
fn starpm(
    py: Python<'_>,
    ra1: f64,
    dec1: f64,
    pmr1: f64,
    pmd1: f64,
    px1: f64,
    rv1: f64,
    ep1a: f64,
    ep1b: f64,
    ep2a: f64,
    ep2b: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, i32)> {
    let (res, status) = rastro::starpm(ra1, dec1, pmr1, pmd1, px1, rv1, ep1a, ep1b, ep2a, ep2b)
        .map_err(|code| status_err(py, "starpm", code, None))?;
    Ok((res[0], res[1], res[2], res[3], res[4], res[5], status))
}

#[pyfunction]
#[pyo3(signature = (ra1, dec1, pmr1, pmd1, px1, rv1, ep1a, ep1b, ep2a, ep2b, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn starpm_batch<'py>(
    py: Python<'py>,
    ra1: &Bound<'py, PyAny>,
    dec1: &Bound<'py, PyAny>,
    pmr1: &Bound<'py, PyAny>,
    pmd1: &Bound<'py, PyAny>,
    px1: &Bound<'py, PyAny>,
    rv1: &Bound<'py, PyAny>,
    ep1a: &Bound<'py, PyAny>,
    ep1b: &Bound<'py, PyAny>,
    ep2a: &Bound<'py, PyAny>,
    ep2b: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out6<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p0 = parse_batch_arg(ra1, "ra1")?;
    let p1 = parse_batch_arg(dec1, "dec1")?;
    let p2 = parse_batch_arg(pmr1, "pmr1")?;
    let p3 = parse_batch_arg(pmd1, "pmd1")?;
    let p4 = parse_batch_arg(px1, "px1")?;
    let p5 = parse_batch_arg(rv1, "rv1")?;
    let p6 = parse_batch_arg(ep1a, "ep1a")?;
    let p7 = parse_batch_arg(ep1b, "ep1b")?;
    let p8 = parse_batch_arg(ep2a, "ep2a")?;
    let p9 = parse_batch_arg(ep2b, "ep2b")?;
    let n = resolve_batch_len(&[
        ("ra1", &p0),
        ("dec1", &p1),
        ("pmr1", &p2),
        ("pmd1", &p3),
        ("px1", &p4),
        ("rv1", &p5),
        ("ep1a", &p6),
        ("ep1b", &p7),
        ("ep2a", &p8),
        ("ep2b", &p9),
    ])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let c4 = p4.to_contiguous();
    let c5 = p5.to_contiguous();
    let c6 = p6.to_contiguous();
    let c7 = p7.to_contiguous();
    let c8 = p8.to_contiguous();
    let c9 = p9.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    let i4 = c4.as_input();
    let i5 = c5.as_input();
    let i6 = c6.as_input();
    let i7 = c7.as_input();
    let i8 = c8.as_input();
    let i9 = c9.as_input();
    run_fallible_batch_6(
        py,
        "starpm_batch",
        n,
        parallel,
        ParallelHint::Default,
        err_mode,
        |i| {
            let (res, _) = rastro::starpm(
                i0.get(i),
                i1.get(i),
                i2.get(i),
                i3.get(i),
                i4.get(i),
                i5.get(i),
                i6.get(i),
                i7.get(i),
                i8.get(i),
                i9.get(i),
            )?;
            Ok((res[0], res[1], res[2], res[3], res[4], res[5]))
        },
    )
}

#[pyfunction]
#[pyo3(signature = (pnat, v, s, bm1))]
fn ab<'py>(
    py: Python<'py>,
    pnat: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    s: f64,
    bm1: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let pnat_arr = extract_vec3(pnat, "pnat")?;
    let v_arr = extract_vec3(v, "v")?;
    let out = rastro::ab(&pnat_arr, &v_arr, s, bm1);
    Ok(PyArray1::from_slice(py, &out))
}

#[pyfunction]
#[pyo3(signature = (bm, p, q, e, em, dlim))]
fn ld<'py>(
    py: Python<'py>,
    bm: f64,
    p: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    em: f64,
    dlim: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p_arr = extract_vec3(p, "p")?;
    let q_arr = extract_vec3(q, "q")?;
    let e_arr = extract_vec3(e, "e")?;
    let out = rastro::ld(bm, p_arr, q_arr, e_arr, em, dlim);
    Ok(PyArray1::from_slice(py, &out))
}

#[pyfunction]
#[pyo3(signature = (bodies, ob, sc))]
fn ldn<'py>(
    py: Python<'py>,
    bodies: &Bound<'py, PyAny>,
    ob: &Bound<'py, PyAny>,
    sc: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let b = extract_ld_bodies(bodies)?;
    let ob_arr = extract_vec3(ob, "ob")?;
    let sc_arr = extract_vec3(sc, "sc")?;
    let out = rastro::ldn(b.len() as i32, &b, &ob_arr, &sc_arr);
    Ok(PyArray1::from_slice(py, &out))
}

#[pyfunction]
#[pyo3(signature = (p, e, em))]
fn ldsun<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    em: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p_arr = extract_vec3(p, "p")?;
    let e_arr = extract_vec3(e, "e")?;
    let out = rastro::ldsun(p_arr, e_arr, em);
    Ok(PyArray1::from_slice(py, &out))
}

#[pyfunction]
#[pyo3(signature = (rc, dc, pr, pd, px, rv, pmt, pob))]
#[allow(clippy::too_many_arguments)]
fn pmpx<'py>(
    py: Python<'py>,
    rc: f64,
    dc: f64,
    pr: f64,
    pd: f64,
    px: f64,
    rv: f64,
    pmt: f64,
    pob: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let pob_arr = extract_vec3(pob, "pob")?;
    let out = rastro::pmpx(rc, dc, pr, pd, px, rv, pmt, pob_arr);
    Ok(PyArray1::from_slice(py, &out))
}

#[pyfunction]
#[pyo3(signature = (pv))]
fn pvstar(py: Python<'_>, pv: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let pv_arr = extract_pv(pv, "pv")?;
    let res = rastro::pvstar(&pv_arr).map_err(|code| status_err(py, "pvstar", code, None))?;
    Ok((res[0], res[1], res[2], res[3], res[4], res[5]))
}

#[pyfunction]
#[pyo3(signature = (ra, dec, pmr, pmd, px, rv))]
fn starpv<'py>(
    py: Python<'py>,
    ra: f64,
    dec: f64,
    pmr: f64,
    pmd: f64,
    px: f64,
    rv: f64,
) -> (Bound<'py, PyArray2<f64>>, i32) {
    let (pv, status) = rastro::starpv(ra, dec, pmr, pmd, px, rv);
    (arr2(&pv).into_pyarray(py), status)
}

pub fn register_astro(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ab, m)?)?;
    m.add_function(wrap_pyfunction!(apcg, m)?)?;
    m.add_function(wrap_pyfunction!(apcg13, m)?)?;
    m.add_function(wrap_pyfunction!(apci, m)?)?;
    m.add_function(wrap_pyfunction!(apci13, m)?)?;
    m.add_function(wrap_pyfunction!(apco, m)?)?;
    m.add_function(wrap_pyfunction!(apco13, m)?)?;
    m.add_function(wrap_pyfunction!(apcs, m)?)?;
    m.add_function(wrap_pyfunction!(apcs13, m)?)?;
    m.add_function(wrap_pyfunction!(aper, m)?)?;
    m.add_function(wrap_pyfunction!(aper13, m)?)?;
    m.add_function(wrap_pyfunction!(apio, m)?)?;
    m.add_function(wrap_pyfunction!(apio13, m)?)?;
    m.add_function(wrap_pyfunction!(atcc13, m)?)?;
    m.add_function(wrap_pyfunction!(atcc13_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atccq, m)?)?;
    m.add_function(wrap_pyfunction!(atccq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atci13, m)?)?;
    m.add_function(wrap_pyfunction!(atci13_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atciq, m)?)?;
    m.add_function(wrap_pyfunction!(atciq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atciqn, m)?)?;
    m.add_function(wrap_pyfunction!(atciqn_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atciqz, m)?)?;
    m.add_function(wrap_pyfunction!(atciqz_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atco13, m)?)?;
    m.add_function(wrap_pyfunction!(atco13_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atic13, m)?)?;
    m.add_function(wrap_pyfunction!(atic13_batch, m)?)?;
    m.add_function(wrap_pyfunction!(aticq, m)?)?;
    m.add_function(wrap_pyfunction!(aticq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(aticqn, m)?)?;
    m.add_function(wrap_pyfunction!(aticqn_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atio13, m)?)?;
    m.add_function(wrap_pyfunction!(atio13_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atioq, m)?)?;
    m.add_function(wrap_pyfunction!(atioq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atoc13, m)?)?;
    m.add_function(wrap_pyfunction!(atoc13_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atoi13, m)?)?;
    m.add_function(wrap_pyfunction!(atoi13_batch, m)?)?;
    m.add_function(wrap_pyfunction!(atoiq, m)?)?;
    m.add_function(wrap_pyfunction!(atoiq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ld, m)?)?;
    m.add_function(wrap_pyfunction!(ldn, m)?)?;
    m.add_function(wrap_pyfunction!(ldsun, m)?)?;
    m.add_function(wrap_pyfunction!(pmpx, m)?)?;
    m.add_function(wrap_pyfunction!(pmsafe, m)?)?;
    m.add_function(wrap_pyfunction!(pmsafe_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pvstar, m)?)?;
    m.add_function(wrap_pyfunction!(pvtob, m)?)?;
    m.add_function(wrap_pyfunction!(refco, m)?)?;
    m.add_function(wrap_pyfunction!(starpm, m)?)?;
    m.add_function(wrap_pyfunction!(starpm_batch, m)?)?;
    m.add_function(wrap_pyfunction!(starpv, m)?)?;
    Ok(())
}
