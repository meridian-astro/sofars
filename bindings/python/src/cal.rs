use pyo3::prelude::*;
use sofars::cal as rcal;

use crate::batch::{
    Out2, ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_1, run_batch_2,
};
use crate::error::{check_jd_finite, status_err};

#[pyfunction]
#[pyo3(signature = (iy, im, id))]
fn cal2jd(py: Python<'_>, iy: i32, im: i32, id: i32) -> PyResult<(f64, f64)> {
    rcal::cal2jd(iy, im, id).map_err(|code| status_err(py, "cal2jd", code, None))
}

#[pyfunction]
#[pyo3(signature = (dj1, dj2))]
fn jd2cal(py: Python<'_>, dj1: f64, dj2: f64) -> PyResult<(i32, i32, i32, f64)> {
    check_jd_finite(dj1, dj2).map_err(|code| status_err(py, "jd2cal", code, None))?;
    rcal::jd2cal(dj1, dj2).map_err(|code| status_err(py, "jd2cal", code, None))
}

#[pyfunction]
#[pyo3(signature = (ndp, dj1, dj2))]
fn jdcalf(py: Python<'_>, ndp: i32, dj1: f64, dj2: f64) -> PyResult<(i32, i32, i32, i32, i32)> {
    check_jd_finite(dj1, dj2).map_err(|code| status_err(py, "jdcalf", code, None))?;
    rcal::jdcalf(ndp, dj1, dj2).map_err(|code| status_err(py, "jdcalf", code, None))
}

#[pyfunction]
#[pyo3(signature = (dj1, dj2))]
fn epb(dj1: f64, dj2: f64) -> f64 {
    rcal::epb(dj1, dj2)
}

#[pyfunction]
#[pyo3(signature = (dj1, dj2, *, parallel = true))]
fn epb_batch<'py>(
    py: Python<'py>,
    dj1: &Bound<'py, PyAny>,
    dj2: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let p0 = parse_batch_arg(dj1, "dj1")?;
    let p1 = parse_batch_arg(dj2, "dj2")?;
    let n = resolve_batch_len(&[("dj1", &p0), ("dj2", &p1)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    Ok(run_batch_1(py, n, parallel, ParallelHint::Light, |i| {
        rcal::epb(i0.get(i), i1.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (epb))]
fn epb2jd(epb: f64) -> (f64, f64) {
    rcal::epb2jd(epb)
}

#[pyfunction]
#[pyo3(signature = (epb, *, parallel = true))]
fn epb2jd_batch<'py>(
    py: Python<'py>,
    epb: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(epb, "epb")?;
    let n = resolve_batch_len(&[("epb", &p0)])?;
    let c0 = p0.to_contiguous();
    let i0 = c0.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Light, |i| {
        rcal::epb2jd(i0.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (dj1, dj2))]
fn epj(dj1: f64, dj2: f64) -> f64 {
    rcal::epj(dj1, dj2)
}

#[pyfunction]
#[pyo3(signature = (dj1, dj2, *, parallel = true))]
fn epj_batch<'py>(
    py: Python<'py>,
    dj1: &Bound<'py, PyAny>,
    dj2: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let p0 = parse_batch_arg(dj1, "dj1")?;
    let p1 = parse_batch_arg(dj2, "dj2")?;
    let n = resolve_batch_len(&[("dj1", &p0), ("dj2", &p1)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    Ok(run_batch_1(py, n, parallel, ParallelHint::Light, |i| {
        rcal::epj(i0.get(i), i1.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (epj))]
fn epj2jd(epj: f64) -> (f64, f64) {
    rcal::epj2jd(epj)
}

#[pyfunction]
#[pyo3(signature = (epj, *, parallel = true))]
fn epj2jd_batch<'py>(
    py: Python<'py>,
    epj: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(epj, "epj")?;
    let n = resolve_batch_len(&[("epj", &p0)])?;
    let c0 = p0.to_contiguous();
    let i0 = c0.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Light, |i| {
        rcal::epj2jd(i0.get(i))
    }))
}

pub fn register_cal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cal2jd, m)?)?;
    m.add_function(wrap_pyfunction!(epb, m)?)?;
    m.add_function(wrap_pyfunction!(epb_batch, m)?)?;
    m.add_function(wrap_pyfunction!(epb2jd, m)?)?;
    m.add_function(wrap_pyfunction!(epb2jd_batch, m)?)?;
    m.add_function(wrap_pyfunction!(epj, m)?)?;
    m.add_function(wrap_pyfunction!(epj_batch, m)?)?;
    m.add_function(wrap_pyfunction!(epj2jd, m)?)?;
    m.add_function(wrap_pyfunction!(epj2jd_batch, m)?)?;
    m.add_function(wrap_pyfunction!(jd2cal, m)?)?;
    m.add_function(wrap_pyfunction!(jdcalf, m)?)?;
    Ok(())
}
