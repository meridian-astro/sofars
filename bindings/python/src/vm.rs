use numpy::ndarray::arr2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sofars::vm as rvm;

use crate::batch::{ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_1};
use crate::error::status_err;
use crate::types::{extract_mat3, extract_pv, extract_vec3};

#[inline]
fn validate_ndp(ndp: i32) -> PyResult<()> {
    if !(-9..=9).contains(&ndp) {
        return Err(PyValueError::new_err(format!(
            "ndp must be between -9 and 9, got {ndp}"
        )));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (ndp, angle))]
fn a2af(ndp: i32, angle: f64) -> PyResult<(String, (i32, i32, i32, i32))> {
    validate_ndp(ndp)?;
    let (sign, idmsf) = rvm::a2af(ndp, angle);
    Ok((sign.to_string(), (idmsf[0], idmsf[1], idmsf[2], idmsf[3])))
}

#[pyfunction]
#[pyo3(signature = (ndp, angle))]
fn a2tf(ndp: i32, angle: f64) -> PyResult<(String, (i32, i32, i32, i32))> {
    validate_ndp(ndp)?;
    let (sign, ihmsf) = rvm::a2tf(ndp, angle);
    Ok((sign.to_string(), (ihmsf[0], ihmsf[1], ihmsf[2], ihmsf[3])))
}

#[pyfunction]
#[pyo3(signature = (s, ideg, iamin, asec))]
fn af2a(py: Python<'_>, s: char, ideg: i32, iamin: i32, asec: f64) -> PyResult<f64> {
    rvm::af2a(s, ideg, iamin, asec).map_err(|code| status_err(py, "af2a", code, None))
}

#[pyfunction]
#[pyo3(signature = (a))]
fn anp(a: f64) -> f64 {
    rvm::anp(a)
}

#[pyfunction]
#[pyo3(signature = (a, *, parallel = true))]
fn anp_batch<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p0 = parse_batch_arg(a, "a")?;
    let n = resolve_batch_len(&[("a", &p0)])?;
    let c0 = p0.to_contiguous();
    let i0 = c0.as_input();
    Ok(run_batch_1(py, n, parallel, ParallelHint::Light, |i| {
        rvm::anp(i0.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (a))]
fn anpm(a: f64) -> f64 {
    rvm::anpm(a)
}

#[pyfunction]
#[pyo3(signature = (a, *, parallel = true))]
fn anpm_batch<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p0 = parse_batch_arg(a, "a")?;
    let n = resolve_batch_len(&[("a", &p0)])?;
    let c0 = p0.to_contiguous();
    let i0 = c0.as_input();
    Ok(run_batch_1(py, n, parallel, ParallelHint::Light, |i| {
        rvm::anpm(i0.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (p))]
fn c2s(p: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let p_arr = extract_vec3(p, "p")?;
    Ok(rvm::c2s(&p_arr))
}

#[pyfunction]
#[pyo3(signature = (p))]
fn cp<'py>(py: Python<'py>, p: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p_arr = extract_vec3(p, "p")?;
    let mut out = [0.0; 3];
    rvm::cp(&p_arr, &mut out);
    Ok(PyArray1::from_slice(py, &out))
}

#[pyfunction]
#[pyo3(signature = (r))]
fn cr<'py>(py: Python<'py>, r: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r_mat = extract_mat3(r, "r")?;
    let mut out = [[0.0; 3]; 3];
    rvm::cr(&r_mat, &mut out);
    Ok(arr2(&out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (ndp, days))]
fn d2tf(ndp: i32, days: f64) -> PyResult<(String, (i32, i32, i32, i32))> {
    validate_ndp(ndp)?;
    let (sign, ihmsf) = rvm::d2tf(ndp, days);
    Ok((sign.to_string(), (ihmsf[0], ihmsf[1], ihmsf[2], ihmsf[3])))
}

#[pyfunction]
#[pyo3(signature = ())]
fn ir<'py>(py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
    let mut out = [[0.0; 3]; 3];
    rvm::ir(&mut out);
    arr2(&out).into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn pdp(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a_arr = extract_vec3(a, "a")?;
    let b_arr = extract_vec3(b, "b")?;
    Ok(rvm::pdp(&a_arr, &b_arr))
}

#[pyfunction]
#[pyo3(signature = (p))]
fn pm(p: &Bound<'_, PyAny>) -> PyResult<f64> {
    let p_arr = extract_vec3(p, "p")?;
    Ok(rvm::pm(p_arr))
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn pmp<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_arr = extract_vec3(a, "a")?;
    let b_arr = extract_vec3(b, "b")?;
    Ok(PyArray1::from_slice(py, &rvm::pmp(&a_arr, &b_arr)))
}

#[pyfunction]
#[pyo3(signature = (p))]
fn pn<'py>(py: Python<'py>, p: &Bound<'py, PyAny>) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
    let p_arr = extract_vec3(p, "p")?;
    let (r, u) = rvm::pn(&p_arr);
    Ok((r, PyArray1::from_slice(py, &u)))
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn ppp<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_arr = extract_vec3(a, "a")?;
    let b_arr = extract_vec3(b, "b")?;
    Ok(PyArray1::from_slice(py, &rvm::ppp(&a_arr, &b_arr)))
}

#[pyfunction]
#[pyo3(signature = (a, s, b))]
fn ppsp<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    s: f64,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_arr = extract_vec3(a, "a")?;
    let b_arr = extract_vec3(b, "b")?;
    Ok(PyArray1::from_slice(py, &rvm::ppsp(&a_arr, s, &b_arr)))
}

#[pyfunction]
#[pyo3(signature = (pv))]
fn pv2s(pv: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let pv_arr = extract_pv(pv, "pv")?;
    Ok(rvm::pv2s(&pv_arr))
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn pvmpv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_arr = extract_pv(a, "a")?;
    let b_arr = extract_pv(b, "b")?;
    Ok(arr2(&rvm::pvmpv(&a_arr, &b_arr)).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn pvppv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_arr = extract_pv(a, "a")?;
    let b_arr = extract_pv(b, "b")?;
    Ok(arr2(&rvm::pvppv(&a_arr, &b_arr)).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (dt, pv))]
fn pvu<'py>(
    py: Python<'py>,
    dt: f64,
    pv: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pv_arr = extract_pv(pv, "pv")?;
    Ok(arr2(&rvm::pvu(dt, &pv_arr)).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn pxp<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_arr = extract_vec3(a, "a")?;
    let b_arr = extract_vec3(b, "b")?;
    Ok(PyArray1::from_slice(py, &rvm::pxp(&a_arr, &b_arr)))
}

#[pyfunction]
#[pyo3(signature = (w))]
fn rv2m<'py>(py: Python<'py>, w: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let w_arr = extract_vec3(w, "w")?;
    let mut r = [[0.0; 3]; 3];
    rvm::rv2m(&w_arr, &mut r);
    Ok(arr2(&r).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (phi, r))]
fn rx<'py>(
    py: Python<'py>,
    phi: f64,
    r: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut r_mat = extract_mat3(r, "r")?;
    rvm::rx(phi, &mut r_mat);
    Ok(arr2(&r_mat).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (r, p))]
fn rxp<'py>(
    py: Python<'py>,
    r: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let r_mat = extract_mat3(r, "r")?;
    let p_arr = extract_vec3(p, "p")?;
    let mut rp = [0.0; 3];
    rvm::rxp(&r_mat, &p_arr, &mut rp);
    Ok(PyArray1::from_slice(py, &rp))
}

#[pyfunction]
#[pyo3(signature = (r, pv))]
fn rxpv<'py>(
    py: Python<'py>,
    r: &Bound<'py, PyAny>,
    pv: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r_mat = extract_mat3(r, "r")?;
    let pv_arr = extract_pv(pv, "pv")?;
    let mut rpv = [[0.0; 3]; 2];
    rvm::rxpv(&r_mat, &pv_arr, &mut rpv);
    Ok(arr2(&rpv).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn rxr<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_mat = extract_mat3(a, "a")?;
    let b_mat = extract_mat3(b, "b")?;
    let mut atb = [[0.0; 3]; 3];
    rvm::rxr(&a_mat, &b_mat, &mut atb);
    Ok(arr2(&atb).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (theta, r))]
fn ry<'py>(
    py: Python<'py>,
    theta: f64,
    r: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut r_mat = extract_mat3(r, "r")?;
    rvm::ry(theta, &mut r_mat);
    Ok(arr2(&r_mat).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (psi, r))]
fn rz<'py>(
    py: Python<'py>,
    psi: f64,
    r: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut r_mat = extract_mat3(r, "r")?;
    rvm::rz(psi, &mut r_mat);
    Ok(arr2(&r_mat).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (theta, phi))]
fn s2c<'py>(py: Python<'py>, theta: f64, phi: f64) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, &rvm::s2c(theta, phi))
}

#[pyfunction]
#[pyo3(signature = (theta, phi, r, td, pd, rd))]
fn s2pv<'py>(
    py: Python<'py>,
    theta: f64,
    phi: f64,
    r: f64,
    td: f64,
    pd: f64,
    rd: f64,
) -> Bound<'py, PyArray2<f64>> {
    arr2(&rvm::s2pv(theta, phi, r, td, pd, rd)).into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (a, b))]
fn sepp(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a_arr = extract_vec3(a, "a")?;
    let b_arr = extract_vec3(b, "b")?;
    Ok(rvm::sepp(&a_arr, &b_arr))
}

#[pyfunction]
#[pyo3(signature = (al, ap, bl, bp))]
fn seps(al: f64, ap: f64, bl: f64, bp: f64) -> f64 {
    rvm::seps(al, ap, bl, bp)
}

#[pyfunction]
#[pyo3(signature = (al, ap, bl, bp, *, parallel = true))]
fn seps_batch<'py>(
    py: Python<'py>,
    al: &Bound<'py, PyAny>,
    ap: &Bound<'py, PyAny>,
    bl: &Bound<'py, PyAny>,
    bp: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p0 = parse_batch_arg(al, "al")?;
    let p1 = parse_batch_arg(ap, "ap")?;
    let p2 = parse_batch_arg(bl, "bl")?;
    let p3 = parse_batch_arg(bp, "bp")?;
    let n = resolve_batch_len(&[("al", &p0), ("ap", &p1), ("bl", &p2), ("bp", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    Ok(run_batch_1(py, n, parallel, ParallelHint::Default, |i| {
        rvm::seps(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (s, p))]
fn sxp<'py>(py: Python<'py>, s: f64, p: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p_arr = extract_vec3(p, "p")?;
    Ok(PyArray1::from_slice(py, &rvm::sxp(s, &p_arr)))
}

#[pyfunction]
#[pyo3(signature = (s, ihour, imin, sec))]
fn tf2a(py: Python<'_>, s: char, ihour: i32, imin: i32, sec: f64) -> PyResult<f64> {
    rvm::tf2a(s, ihour, imin, sec).map_err(|code| status_err(py, "tf2a", code, None))
}

#[pyfunction]
#[pyo3(signature = (r))]
fn tr<'py>(py: Python<'py>, r: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r_mat = extract_mat3(r, "r")?;
    let mut rt = [[0.0; 3]; 3];
    rvm::tr(&r_mat, &mut rt);
    Ok(arr2(&rt).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (r, p))]
fn trxp<'py>(
    py: Python<'py>,
    r: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let r_mat = extract_mat3(r, "r")?;
    let p_arr = extract_vec3(p, "p")?;
    let mut trp = [0.0; 3];
    rvm::trxp(&r_mat, &p_arr, &mut trp);
    Ok(PyArray1::from_slice(py, &trp))
}

#[pyfunction]
#[pyo3(signature = (r, pv))]
fn trxpv<'py>(
    py: Python<'py>,
    r: &Bound<'py, PyAny>,
    pv: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r_mat = extract_mat3(r, "r")?;
    let pv_arr = extract_pv(pv, "pv")?;
    let mut trpv = [[0.0; 3]; 2];
    rvm::trxpv(&r_mat, &pv_arr, &mut trpv);
    Ok(arr2(&trpv).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = ())]
fn zp<'py>(py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
    let mut p = [0.0; 3];
    rvm::zp(&mut p);
    PyArray1::from_slice(py, &p)
}

pub fn register_vm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(a2af, m)?)?;
    m.add_function(wrap_pyfunction!(a2tf, m)?)?;
    m.add_function(wrap_pyfunction!(af2a, m)?)?;
    m.add_function(wrap_pyfunction!(anp, m)?)?;
    m.add_function(wrap_pyfunction!(anp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(anpm, m)?)?;
    m.add_function(wrap_pyfunction!(anpm_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2s, m)?)?;
    m.add_function(wrap_pyfunction!(cp, m)?)?;
    m.add_function(wrap_pyfunction!(cr, m)?)?;
    m.add_function(wrap_pyfunction!(d2tf, m)?)?;
    m.add_function(wrap_pyfunction!(ir, m)?)?;
    m.add_function(wrap_pyfunction!(pdp, m)?)?;
    m.add_function(wrap_pyfunction!(pm, m)?)?;
    m.add_function(wrap_pyfunction!(pmp, m)?)?;
    m.add_function(wrap_pyfunction!(pn, m)?)?;
    m.add_function(wrap_pyfunction!(ppp, m)?)?;
    m.add_function(wrap_pyfunction!(ppsp, m)?)?;
    m.add_function(wrap_pyfunction!(pv2s, m)?)?;
    m.add_function(wrap_pyfunction!(pvmpv, m)?)?;
    m.add_function(wrap_pyfunction!(pvppv, m)?)?;
    m.add_function(wrap_pyfunction!(pvu, m)?)?;
    m.add_function(wrap_pyfunction!(pxp, m)?)?;
    m.add_function(wrap_pyfunction!(rv2m, m)?)?;
    m.add_function(wrap_pyfunction!(rx, m)?)?;
    m.add_function(wrap_pyfunction!(rxp, m)?)?;
    m.add_function(wrap_pyfunction!(rxpv, m)?)?;
    m.add_function(wrap_pyfunction!(rxr, m)?)?;
    m.add_function(wrap_pyfunction!(ry, m)?)?;
    m.add_function(wrap_pyfunction!(rz, m)?)?;
    m.add_function(wrap_pyfunction!(s2c, m)?)?;
    m.add_function(wrap_pyfunction!(s2pv, m)?)?;
    m.add_function(wrap_pyfunction!(sepp, m)?)?;
    m.add_function(wrap_pyfunction!(seps, m)?)?;
    m.add_function(wrap_pyfunction!(seps_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sxp, m)?)?;
    m.add_function(wrap_pyfunction!(tf2a, m)?)?;
    m.add_function(wrap_pyfunction!(tr, m)?)?;
    m.add_function(wrap_pyfunction!(trxp, m)?)?;
    m.add_function(wrap_pyfunction!(trxpv, m)?)?;
    m.add_function(wrap_pyfunction!(zp, m)?)?;
    Ok(())
}
