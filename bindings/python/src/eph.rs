use numpy::ndarray::arr2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sofars::eph as reph;

use crate::batch::{
    OutPv, OutPv2, OutPvI32, ParallelHint, nan_pv_array, parse_batch_arg, resolve_batch_len,
    run_batch_pv, run_fallible_batch_pv_i32, run_fallible_batch_pv2,
};
use crate::error::{OnError, status_err};

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn epv00<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let (pvh, pvb) = reph::epv00(date1, date2).ok_or_else(|| status_err(py, "epv00", -1, None))?;
    Ok((arr2(&pvh).into_pyarray(py), arr2(&pvb).into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, *, parallel = true, on_error = "raise"))]
fn epv00_batch<'py>(
    py: Python<'py>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<OutPv2<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p0 = parse_batch_arg(date1, "date1")?;
    let p1 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[("date1", &p0), ("date2", &p1)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    run_fallible_batch_pv2(
        py,
        "epv00_batch",
        n,
        parallel,
        ParallelHint::Heavy,
        err_mode,
        |i| reph::epv00(i0.get(i), i1.get(i)).ok_or(-1),
    )
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn moon98<'py>(py: Python<'py>, date1: f64, date2: f64) -> Bound<'py, PyArray2<f64>> {
    arr2(&reph::moon98(date1, date2)).into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (date1, date2, *, parallel = true))]
fn moon98_batch<'py>(
    py: Python<'py>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<OutPv<'py>> {
    let p0 = parse_batch_arg(date1, "date1")?;
    let p1 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[("date1", &p0), ("date2", &p1)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    Ok(run_batch_pv(py, n, parallel, ParallelHint::Default, |i| {
        reph::moon98(i0.get(i), i1.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, np))]
fn plan94<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
    np: i32,
) -> PyResult<(Bound<'py, PyArray2<f64>>, i32)> {
    let (pv, status) =
        reph::plan94(date1, date2, np).map_err(|code| status_err(py, "plan94", code, None))?;
    Ok((arr2(&pv).into_pyarray(py), status))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, np, *, parallel = true, on_error = "raise"))]
fn plan94_batch<'py>(
    py: Python<'py>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    np: i32,
    parallel: bool,
    on_error: &str,
) -> PyResult<OutPvI32<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p0 = parse_batch_arg(date1, "date1")?;
    let p1 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[("date1", &p0), ("date2", &p1)])?;
    if n > 0 && !(1..=8).contains(&np) {
        return match err_mode {
            OnError::Raise => Err(status_err(py, "plan94_batch", -1, Some(0))),
            OnError::Nan => Ok((nan_pv_array(py, n), PyArray1::from_vec(py, vec![-1_i32; n]))),
        };
    }
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    run_fallible_batch_pv_i32(
        py,
        "plan94_batch",
        n,
        parallel,
        ParallelHint::Default,
        err_mode,
        |i| reph::plan94(i0.get(i), i1.get(i), np),
    )
}

pub fn register_eph(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(epv00, m)?)?;
    m.add_function(wrap_pyfunction!(epv00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(moon98, m)?)?;
    m.add_function(wrap_pyfunction!(moon98_batch, m)?)?;
    m.add_function(wrap_pyfunction!(plan94, m)?)?;
    m.add_function(wrap_pyfunction!(plan94_batch, m)?)?;
    Ok(())
}
