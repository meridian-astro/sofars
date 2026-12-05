use numpy::PyArray1;
use pyo3::prelude::*;
use sofars::projection as rproj;

use crate::batch::{
    Out2, Out2I32, Out4I32, ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_2,
    run_batch_2_i32, run_batch_4_i32,
};
use crate::types::extract_vec3;

#[pyfunction]
#[pyo3(signature = (xi, eta, a, b))]
fn tpors(xi: f64, eta: f64, a: f64, b: f64) -> (f64, f64, f64, f64, i32) {
    rproj::tpors(xi, eta, a, b)
}

#[pyfunction]
#[pyo3(signature = (xi, eta, a, b, *, parallel = true))]
fn tpors_batch<'py>(
    py: Python<'py>,
    xi: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out4I32<'py>> {
    let p0 = parse_batch_arg(xi, "xi")?;
    let p1 = parse_batch_arg(eta, "eta")?;
    let p2 = parse_batch_arg(a, "a")?;
    let p3 = parse_batch_arg(b, "b")?;
    let n = resolve_batch_len(&[("xi", &p0), ("eta", &p1), ("a", &p2), ("b", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    Ok(run_batch_4_i32(
        py,
        n,
        parallel,
        ParallelHint::Default,
        |i| rproj::tpors(i0.get(i), i1.get(i), i2.get(i), i3.get(i)),
    ))
}

#[pyfunction]
#[pyo3(signature = (xi, eta, v))]
fn tporv<'py>(
    py: Python<'py>,
    xi: f64,
    eta: f64,
    v: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, i32)> {
    let v_arr = extract_vec3(v, "v")?;
    let (v01, v02, count) = rproj::tporv(xi, eta, v_arr);
    Ok((
        PyArray1::from_slice(py, &v01),
        PyArray1::from_slice(py, &v02),
        count,
    ))
}

#[pyfunction]
#[pyo3(signature = (xi, eta, a0, b0))]
fn tpsts(xi: f64, eta: f64, a0: f64, b0: f64) -> (f64, f64) {
    rproj::tpsts(xi, eta, a0, b0)
}

#[pyfunction]
#[pyo3(signature = (xi, eta, a0, b0, *, parallel = true))]
fn tpsts_batch<'py>(
    py: Python<'py>,
    xi: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    a0: &Bound<'py, PyAny>,
    b0: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(xi, "xi")?;
    let p1 = parse_batch_arg(eta, "eta")?;
    let p2 = parse_batch_arg(a0, "a0")?;
    let p3 = parse_batch_arg(b0, "b0")?;
    let n = resolve_batch_len(&[("xi", &p0), ("eta", &p1), ("a0", &p2), ("b0", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        rproj::tpsts(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (xi, eta, v0))]
fn tpstv<'py>(
    py: Python<'py>,
    xi: f64,
    eta: f64,
    v0: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v0_arr = extract_vec3(v0, "v0")?;
    let v = rproj::tpstv(xi, eta, v0_arr);
    Ok(PyArray1::from_slice(py, &v))
}

#[pyfunction]
#[pyo3(signature = (a, b, a0, b0))]
fn tpxes(a: f64, b: f64, a0: f64, b0: f64) -> (f64, f64, i32) {
    rproj::tpxes(a, b, a0, b0)
}

#[pyfunction]
#[pyo3(signature = (a, b, a0, b0, *, parallel = true))]
fn tpxes_batch<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    a0: &Bound<'py, PyAny>,
    b0: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2I32<'py>> {
    let p0 = parse_batch_arg(a, "a")?;
    let p1 = parse_batch_arg(b, "b")?;
    let p2 = parse_batch_arg(a0, "a0")?;
    let p3 = parse_batch_arg(b0, "b0")?;
    let n = resolve_batch_len(&[("a", &p0), ("b", &p1), ("a0", &p2), ("b0", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    Ok(run_batch_2_i32(
        py,
        n,
        parallel,
        ParallelHint::Default,
        |i| rproj::tpxes(i0.get(i), i1.get(i), i2.get(i), i3.get(i)),
    ))
}

#[pyfunction]
#[pyo3(signature = (v, v0))]
fn tpxev(v: &Bound<'_, PyAny>, v0: &Bound<'_, PyAny>) -> PyResult<(f64, f64, i32)> {
    let v_arr = extract_vec3(v, "v")?;
    let v0_arr = extract_vec3(v0, "v0")?;
    Ok(rproj::tpxev(v_arr, v0_arr))
}

pub fn register_projection(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tpors, m)?)?;
    m.add_function(wrap_pyfunction!(tpors_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tporv, m)?)?;
    m.add_function(wrap_pyfunction!(tpsts, m)?)?;
    m.add_function(wrap_pyfunction!(tpsts_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tpstv, m)?)?;
    m.add_function(wrap_pyfunction!(tpxes, m)?)?;
    m.add_function(wrap_pyfunction!(tpxes_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tpxev, m)?)?;
    Ok(())
}
