use numpy::ndarray::arr2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sofars::coords as rcoords;
use sofars::vm as rvm;

use crate::batch::{
    Out2, ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_1, run_batch_2,
};
use crate::error::status_err;
use crate::types::extract_vec3;

#[pyfunction]
#[pyo3(signature = (az, el, phi))]
fn ae2hd(az: f64, el: f64, phi: f64) -> (f64, f64) {
    let [ha, dec] = rcoords::ae2hd(az, el, phi);
    (ha, dec)
}

#[pyfunction]
#[pyo3(signature = (az, el, phi, *, parallel = true))]
fn ae2hd_batch<'py>(
    py: Python<'py>,
    az: &Bound<'py, PyAny>,
    el: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(az, "az")?;
    let p1 = parse_batch_arg(el, "el")?;
    let p2 = parse_batch_arg(phi, "phi")?;
    let n = resolve_batch_len(&[("az", &p0), ("el", &p1), ("phi", &p2)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        let [ha, dec] = rcoords::ae2hd(i0.get(i), i1.get(i), i2.get(i));
        (ha, dec)
    }))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, dl, db))]
fn eceq06(date1: f64, date2: f64, dl: f64, db: f64) -> (f64, f64) {
    rcoords::eceq06(date1, date2, dl, db)
}

#[pyfunction]
#[pyo3(signature = (date1, date2, dl, db, *, parallel = true))]
fn eceq06_batch<'py>(
    py: Python<'py>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    dl: &Bound<'py, PyAny>,
    db: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(date1, "date1")?;
    let p1 = parse_batch_arg(date2, "date2")?;
    let p2 = parse_batch_arg(dl, "dl")?;
    let p3 = parse_batch_arg(db, "db")?;
    let n = resolve_batch_len(&[("date1", &p0), ("date2", &p1), ("dl", &p2), ("db", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    if i0.is_scalar() && i1.is_scalar() {
        let rm = rcoords::ecm06(i0.get(0), i1.get(0));
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            let v1 = rvm::s2c(i2.get(i), i3.get(i));
            let mut v2 = [0.0; 3];
            rvm::trxp(&rm, &v1, &mut v2);
            let (a, b) = rvm::c2s(&v2);
            (rvm::anp(a), rvm::anpm(b))
        }))
    } else {
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            rcoords::eceq06(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
        }))
    }
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn ecm06<'py>(py: Python<'py>, date1: f64, date2: f64) -> Bound<'py, PyArray2<f64>> {
    arr2(&rcoords::ecm06(date1, date2)).into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (n))]
fn eform(py: Python<'_>, n: i32) -> PyResult<(f64, f64)> {
    rcoords::eform(n).map_err(|code| status_err(py, "eform", code, None))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, dr, dd))]
fn eqec06(date1: f64, date2: f64, dr: f64, dd: f64) -> (f64, f64) {
    rcoords::eqec06(date1, date2, dr, dd)
}

#[pyfunction]
#[pyo3(signature = (date1, date2, dr, dd, *, parallel = true))]
fn eqec06_batch<'py>(
    py: Python<'py>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    dr: &Bound<'py, PyAny>,
    dd: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(date1, "date1")?;
    let p1 = parse_batch_arg(date2, "date2")?;
    let p2 = parse_batch_arg(dr, "dr")?;
    let p3 = parse_batch_arg(dd, "dd")?;
    let n = resolve_batch_len(&[("date1", &p0), ("date2", &p1), ("dr", &p2), ("dd", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    if i0.is_scalar() && i1.is_scalar() {
        let rm = rcoords::ecm06(i0.get(0), i1.get(0));
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            let v1 = rvm::s2c(i2.get(i), i3.get(i));
            let mut v2 = [0.0; 3];
            rvm::rxp(&rm, &v1, &mut v2);
            let (a, b) = rvm::c2s(&v2);
            (rvm::anp(a), rvm::anpm(b))
        }))
    } else {
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            rcoords::eqec06(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
        }))
    }
}

#[pyfunction]
#[pyo3(signature = (dl, db))]
fn g2icrs(dl: f64, db: f64) -> (f64, f64) {
    rcoords::g2icrs(dl, db)
}

#[pyfunction]
#[pyo3(signature = (dl, db, *, parallel = true))]
fn g2icrs_batch<'py>(
    py: Python<'py>,
    dl: &Bound<'py, PyAny>,
    db: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(dl, "dl")?;
    let p1 = parse_batch_arg(db, "db")?;
    let n = resolve_batch_len(&[("dl", &p0), ("db", &p1)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        rcoords::g2icrs(i0.get(i), i1.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (n, xyz))]
fn gc2gd(py: Python<'_>, n: i32, xyz: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
    let xyz_arr = extract_vec3(xyz, "xyz")?;
    rcoords::gc2gd(n, xyz_arr).map_err(|code| status_err(py, "gc2gd", code, None))
}

#[pyfunction]
#[pyo3(signature = (a, f, xyz))]
fn gc2gde(py: Python<'_>, a: f64, f: f64, xyz: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
    let xyz_arr = extract_vec3(xyz, "xyz")?;
    rcoords::gc2gde(a, f, xyz_arr).map_err(|code| status_err(py, "gc2gde", code, None))
}

#[pyfunction]
#[pyo3(signature = (n, elong, phi, height))]
fn gd2gc<'py>(
    py: Python<'py>,
    n: i32,
    elong: f64,
    phi: f64,
    height: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xyz = rcoords::gd2gc(n, elong, phi, height)
        .map_err(|code| status_err(py, "gd2gc", code, None))?;
    Ok(PyArray1::from_slice(py, &xyz))
}

#[pyfunction]
#[pyo3(signature = (a, f, elong, phi, height))]
fn gd2gce<'py>(
    py: Python<'py>,
    a: f64,
    f: f64,
    elong: f64,
    phi: f64,
    height: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xyz = rcoords::gd2gce(a, f, elong, phi, height)
        .map_err(|code| status_err(py, "gd2gce", code, None))?;
    Ok(PyArray1::from_slice(py, &xyz))
}

#[pyfunction]
#[pyo3(signature = (ha, dec, phi))]
fn hd2ae(ha: f64, dec: f64, phi: f64) -> (f64, f64) {
    let [az, el] = rcoords::hd2ae(ha, dec, phi);
    (az, el)
}

#[pyfunction]
#[pyo3(signature = (ha, dec, phi, *, parallel = true))]
fn hd2ae_batch<'py>(
    py: Python<'py>,
    ha: &Bound<'py, PyAny>,
    dec: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(ha, "ha")?;
    let p1 = parse_batch_arg(dec, "dec")?;
    let p2 = parse_batch_arg(phi, "phi")?;
    let n = resolve_batch_len(&[("ha", &p0), ("dec", &p1), ("phi", &p2)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        let [az, el] = rcoords::hd2ae(i0.get(i), i1.get(i), i2.get(i));
        (az, el)
    }))
}

#[pyfunction]
#[pyo3(signature = (ha, dec, phi))]
fn hd2pa(ha: f64, dec: f64, phi: f64) -> f64 {
    rcoords::hd2pa(ha, dec, phi)
}

#[pyfunction]
#[pyo3(signature = (ha, dec, phi, *, parallel = true))]
fn hd2pa_batch<'py>(
    py: Python<'py>,
    ha: &Bound<'py, PyAny>,
    dec: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p0 = parse_batch_arg(ha, "ha")?;
    let p1 = parse_batch_arg(dec, "dec")?;
    let p2 = parse_batch_arg(phi, "phi")?;
    let n = resolve_batch_len(&[("ha", &p0), ("dec", &p1), ("phi", &p2)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    Ok(run_batch_1(py, n, parallel, ParallelHint::Default, |i| {
        rcoords::hd2pa(i0.get(i), i1.get(i), i2.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (dr, dd))]
fn icrs2g(dr: f64, dd: f64) -> (f64, f64) {
    rcoords::icrs2g(dr, dd)
}

#[pyfunction]
#[pyo3(signature = (dr, dd, *, parallel = true))]
fn icrs2g_batch<'py>(
    py: Python<'py>,
    dr: &Bound<'py, PyAny>,
    dd: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(dr, "dr")?;
    let p1 = parse_batch_arg(dd, "dd")?;
    let n = resolve_batch_len(&[("dr", &p0), ("dd", &p1)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        rcoords::icrs2g(i0.get(i), i1.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (epj, dl, db))]
fn lteceq(epj: f64, dl: f64, db: f64) -> (f64, f64) {
    rcoords::lteceq(epj, dl, db)
}

#[pyfunction]
#[pyo3(signature = (epj, dl, db, *, parallel = true))]
fn lteceq_batch<'py>(
    py: Python<'py>,
    epj: &Bound<'py, PyAny>,
    dl: &Bound<'py, PyAny>,
    db: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(epj, "epj")?;
    let p1 = parse_batch_arg(dl, "dl")?;
    let p2 = parse_batch_arg(db, "db")?;
    let n = resolve_batch_len(&[("epj", &p0), ("dl", &p1), ("db", &p2)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    if i0.is_scalar() {
        let rm = rcoords::ltecm(i0.get(0));
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            let v1 = rvm::s2c(i1.get(i), i2.get(i));
            let mut v2 = [0.0; 3];
            rvm::trxp(&rm, &v1, &mut v2);
            let (a, b) = rvm::c2s(&v2);
            (rvm::anp(a), rvm::anpm(b))
        }))
    } else {
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            rcoords::lteceq(i0.get(i), i1.get(i), i2.get(i))
        }))
    }
}

#[pyfunction]
#[pyo3(signature = (epj))]
fn ltecm<'py>(py: Python<'py>, epj: f64) -> Bound<'py, PyArray2<f64>> {
    arr2(&rcoords::ltecm(epj)).into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (epj, dr, dd))]
fn lteqec(epj: f64, dr: f64, dd: f64) -> (f64, f64) {
    rcoords::lteqec(epj, dr, dd)
}

#[pyfunction]
#[pyo3(signature = (epj, dr, dd, *, parallel = true))]
fn lteqec_batch<'py>(
    py: Python<'py>,
    epj: &Bound<'py, PyAny>,
    dr: &Bound<'py, PyAny>,
    dd: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(epj, "epj")?;
    let p1 = parse_batch_arg(dr, "dr")?;
    let p2 = parse_batch_arg(dd, "dd")?;
    let n = resolve_batch_len(&[("epj", &p0), ("dr", &p1), ("dd", &p2)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    if i0.is_scalar() {
        let rm = rcoords::ltecm(i0.get(0));
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            let v1 = rvm::s2c(i1.get(i), i2.get(i));
            let mut v2 = [0.0; 3];
            rvm::rxp(&rm, &v1, &mut v2);
            let (a, b) = rvm::c2s(&v2);
            (rvm::anp(a), rvm::anpm(b))
        }))
    } else {
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            rcoords::lteqec(i0.get(i), i1.get(i), i2.get(i))
        }))
    }
}

pub fn register_coords(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ae2hd, m)?)?;
    m.add_function(wrap_pyfunction!(ae2hd_batch, m)?)?;
    m.add_function(wrap_pyfunction!(eceq06, m)?)?;
    m.add_function(wrap_pyfunction!(eceq06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ecm06, m)?)?;
    m.add_function(wrap_pyfunction!(eform, m)?)?;
    m.add_function(wrap_pyfunction!(eqec06, m)?)?;
    m.add_function(wrap_pyfunction!(eqec06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(g2icrs, m)?)?;
    m.add_function(wrap_pyfunction!(g2icrs_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gc2gd, m)?)?;
    m.add_function(wrap_pyfunction!(gc2gde, m)?)?;
    m.add_function(wrap_pyfunction!(gd2gc, m)?)?;
    m.add_function(wrap_pyfunction!(gd2gce, m)?)?;
    m.add_function(wrap_pyfunction!(hd2ae, m)?)?;
    m.add_function(wrap_pyfunction!(hd2ae_batch, m)?)?;
    m.add_function(wrap_pyfunction!(hd2pa, m)?)?;
    m.add_function(wrap_pyfunction!(hd2pa_batch, m)?)?;
    m.add_function(wrap_pyfunction!(icrs2g, m)?)?;
    m.add_function(wrap_pyfunction!(icrs2g_batch, m)?)?;
    m.add_function(wrap_pyfunction!(lteceq, m)?)?;
    m.add_function(wrap_pyfunction!(lteceq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ltecm, m)?)?;
    m.add_function(wrap_pyfunction!(lteqec, m)?)?;
    m.add_function(wrap_pyfunction!(lteqec_batch, m)?)?;
    Ok(())
}
