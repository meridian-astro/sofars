use numpy::ndarray::arr2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sofars::consts::{DJ00, DJY};
use sofars::star as rstar;
use sofars::vm as rvm;

use crate::batch::{
    Out2, Out4, Out6, ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_2, run_batch_4,
    run_batch_6, run_fallible_batch_6,
};
use crate::error::{OnError, check_fk5_hip_inputs, status_err};

#[pyfunction]
#[pyo3(signature = (r1950, d1950, dr1950, dd1950, p1950, v1950))]
fn fk425(
    r1950: f64,
    d1950: f64,
    dr1950: f64,
    dd1950: f64,
    p1950: f64,
    v1950: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    rstar::fk425(r1950, d1950, dr1950, dd1950, p1950, v1950)
}

#[pyfunction]
#[pyo3(signature = (r1950, d1950, dr1950, dd1950, p1950, v1950, *, parallel = true))]
#[allow(clippy::too_many_arguments)]
fn fk425_batch<'py>(
    py: Python<'py>,
    r1950: &Bound<'py, PyAny>,
    d1950: &Bound<'py, PyAny>,
    dr1950: &Bound<'py, PyAny>,
    dd1950: &Bound<'py, PyAny>,
    p1950: &Bound<'py, PyAny>,
    v1950: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out6<'py>> {
    let p0 = parse_batch_arg(r1950, "r1950")?;
    let p1 = parse_batch_arg(d1950, "d1950")?;
    let p2 = parse_batch_arg(dr1950, "dr1950")?;
    let p3 = parse_batch_arg(dd1950, "dd1950")?;
    let p4 = parse_batch_arg(p1950, "p1950")?;
    let p5 = parse_batch_arg(v1950, "v1950")?;
    let n = resolve_batch_len(&[
        ("r1950", &p0),
        ("d1950", &p1),
        ("dr1950", &p2),
        ("dd1950", &p3),
        ("p1950", &p4),
        ("v1950", &p5),
    ])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let c4 = p4.to_contiguous();
    let c5 = p5.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    let i4 = c4.as_input();
    let i5 = c5.as_input();
    Ok(run_batch_6(py, n, parallel, ParallelHint::Default, |i| {
        rstar::fk425(
            i0.get(i),
            i1.get(i),
            i2.get(i),
            i3.get(i),
            i4.get(i),
            i5.get(i),
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (r1950, d1950, bepoch))]
fn fk45z(r1950: f64, d1950: f64, bepoch: f64) -> (f64, f64) {
    rstar::fk45z(r1950, d1950, bepoch)
}

#[pyfunction]
#[pyo3(signature = (r1950, d1950, bepoch, *, parallel = true))]
fn fk45z_batch<'py>(
    py: Python<'py>,
    r1950: &Bound<'py, PyAny>,
    d1950: &Bound<'py, PyAny>,
    bepoch: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(r1950, "r1950")?;
    let p1 = parse_batch_arg(d1950, "d1950")?;
    let p2 = parse_batch_arg(bepoch, "bepoch")?;
    let n = resolve_batch_len(&[("r1950", &p0), ("d1950", &p1), ("bepoch", &p2)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
        rstar::fk45z(i0.get(i), i1.get(i), i2.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = (r2000, d2000, dr2000, dd2000, p2000, v2000))]
fn fk524(
    r2000: f64,
    d2000: f64,
    dr2000: f64,
    dd2000: f64,
    p2000: f64,
    v2000: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    rstar::fk524(r2000, d2000, dr2000, dd2000, p2000, v2000)
}

#[pyfunction]
#[pyo3(signature = (r2000, d2000, dr2000, dd2000, p2000, v2000, *, parallel = true))]
#[allow(clippy::too_many_arguments)]
fn fk524_batch<'py>(
    py: Python<'py>,
    r2000: &Bound<'py, PyAny>,
    d2000: &Bound<'py, PyAny>,
    dr2000: &Bound<'py, PyAny>,
    dd2000: &Bound<'py, PyAny>,
    p2000: &Bound<'py, PyAny>,
    v2000: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out6<'py>> {
    let p0 = parse_batch_arg(r2000, "r2000")?;
    let p1 = parse_batch_arg(d2000, "d2000")?;
    let p2 = parse_batch_arg(dr2000, "dr2000")?;
    let p3 = parse_batch_arg(dd2000, "dd2000")?;
    let p4 = parse_batch_arg(p2000, "p2000")?;
    let p5 = parse_batch_arg(v2000, "v2000")?;
    let n = resolve_batch_len(&[
        ("r2000", &p0),
        ("d2000", &p1),
        ("dr2000", &p2),
        ("dd2000", &p3),
        ("p2000", &p4),
        ("v2000", &p5),
    ])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let c4 = p4.to_contiguous();
    let c5 = p5.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    let i4 = c4.as_input();
    let i5 = c5.as_input();
    Ok(run_batch_6(py, n, parallel, ParallelHint::Default, |i| {
        rstar::fk524(
            i0.get(i),
            i1.get(i),
            i2.get(i),
            i3.get(i),
            i4.get(i),
            i5.get(i),
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (r5, d5, dr5, dd5, px5, rv5))]
fn fk52h(
    py: Python<'_>,
    r5: f64,
    d5: f64,
    dr5: f64,
    dd5: f64,
    px5: f64,
    rv5: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    check_fk5_hip_inputs(r5, d5, dr5, dd5, px5, rv5)
        .map_err(|code| status_err(py, "fk52h", code, None))?;
    Ok(rstar::fk52h(r5, d5, dr5, dd5, px5, rv5))
}

#[pyfunction]
#[pyo3(signature = (r5, d5, dr5, dd5, px5, rv5, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn fk52h_batch<'py>(
    py: Python<'py>,
    r5: &Bound<'py, PyAny>,
    d5: &Bound<'py, PyAny>,
    dr5: &Bound<'py, PyAny>,
    dd5: &Bound<'py, PyAny>,
    px5: &Bound<'py, PyAny>,
    rv5: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out6<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p0 = parse_batch_arg(r5, "r5")?;
    let p1 = parse_batch_arg(d5, "d5")?;
    let p2 = parse_batch_arg(dr5, "dr5")?;
    let p3 = parse_batch_arg(dd5, "dd5")?;
    let p4 = parse_batch_arg(px5, "px5")?;
    let p5 = parse_batch_arg(rv5, "rv5")?;
    let n = resolve_batch_len(&[
        ("r5", &p0),
        ("d5", &p1),
        ("dr5", &p2),
        ("dd5", &p3),
        ("px5", &p4),
        ("rv5", &p5),
    ])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let c4 = p4.to_contiguous();
    let c5 = p5.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    let i4 = c4.as_input();
    let i5 = c5.as_input();
    run_fallible_batch_6(
        py,
        "fk52h_batch",
        n,
        parallel,
        ParallelHint::Default,
        err_mode,
        |i| {
            let a0 = i0.get(i);
            let a1 = i1.get(i);
            let a2 = i2.get(i);
            let a3 = i3.get(i);
            let a4 = i4.get(i);
            let a5 = i5.get(i);
            check_fk5_hip_inputs(a0, a1, a2, a3, a4, a5)?;
            Ok(rstar::fk52h(a0, a1, a2, a3, a4, a5))
        },
    )
}

#[pyfunction]
#[pyo3(signature = (r2000, d2000, bepoch))]
fn fk54z(r2000: f64, d2000: f64, bepoch: f64) -> (f64, f64, f64, f64) {
    rstar::fk54z(r2000, d2000, bepoch)
}

#[pyfunction]
#[pyo3(signature = (r2000, d2000, bepoch, *, parallel = true))]
fn fk54z_batch<'py>(
    py: Python<'py>,
    r2000: &Bound<'py, PyAny>,
    d2000: &Bound<'py, PyAny>,
    bepoch: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out4<'py>> {
    let p0 = parse_batch_arg(r2000, "r2000")?;
    let p1 = parse_batch_arg(d2000, "d2000")?;
    let p2 = parse_batch_arg(bepoch, "bepoch")?;
    let n = resolve_batch_len(&[("r2000", &p0), ("d2000", &p1), ("bepoch", &p2)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    Ok(run_batch_4(py, n, parallel, ParallelHint::Default, |i| {
        rstar::fk54z(i0.get(i), i1.get(i), i2.get(i))
    }))
}

#[pyfunction]
#[pyo3(signature = ())]
fn fk5hip<'py>(py: Python<'py>) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>) {
    let (r5h, s5h) = rstar::fk5hip();
    (arr2(&r5h).into_pyarray(py), PyArray1::from_slice(py, &s5h))
}

#[pyfunction]
#[pyo3(signature = (r5, d5, date1, date2))]
fn fk5hz(r5: f64, d5: f64, date1: f64, date2: f64) -> (f64, f64) {
    rstar::fk5hz(r5, d5, date1, date2)
}

#[pyfunction]
#[pyo3(signature = (r5, d5, date1, date2, *, parallel = true))]
fn fk5hz_batch<'py>(
    py: Python<'py>,
    r5: &Bound<'py, PyAny>,
    d5: &Bound<'py, PyAny>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out2<'py>> {
    let p0 = parse_batch_arg(r5, "r5")?;
    let p1 = parse_batch_arg(d5, "d5")?;
    let p2 = parse_batch_arg(date1, "date1")?;
    let p3 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[("r5", &p0), ("d5", &p1), ("date1", &p2), ("date2", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    if i2.is_scalar() && i3.is_scalar() {
        let t = -((i2.get(0) - DJ00) + i3.get(0)) / DJY;
        let (r5h, s5h) = rstar::fk5hip();
        let vst = rvm::sxp(t, &s5h);
        let mut rst = [[0.0; 3]; 3];
        rvm::rv2m(&vst, &mut rst);
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            let p5e = rvm::s2c(i0.get(i), i1.get(i));
            let mut p5 = [0.0; 3];
            let mut ph = [0.0; 3];
            rvm::trxp(&rst, &p5e, &mut p5);
            rvm::rxp(&r5h, &p5, &mut ph);
            let (w, dh) = rvm::c2s(&ph);
            (rvm::anp(w), dh)
        }))
    } else {
        Ok(run_batch_2(py, n, parallel, ParallelHint::Default, |i| {
            rstar::fk5hz(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
        }))
    }
}

#[pyfunction]
#[pyo3(signature = (rh, dh, drh, ddh, pxh, rvh))]
fn h2fk5(
    py: Python<'_>,
    rh: f64,
    dh: f64,
    drh: f64,
    ddh: f64,
    pxh: f64,
    rvh: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    check_fk5_hip_inputs(rh, dh, drh, ddh, pxh, rvh)
        .map_err(|code| status_err(py, "h2fk5", code, None))?;
    Ok(rstar::h2fk5(rh, dh, drh, ddh, pxh, rvh))
}

#[pyfunction]
#[pyo3(signature = (rh, dh, drh, ddh, pxh, rvh, *, parallel = true, on_error = "raise"))]
#[allow(clippy::too_many_arguments)]
fn h2fk5_batch<'py>(
    py: Python<'py>,
    rh: &Bound<'py, PyAny>,
    dh: &Bound<'py, PyAny>,
    drh: &Bound<'py, PyAny>,
    ddh: &Bound<'py, PyAny>,
    pxh: &Bound<'py, PyAny>,
    rvh: &Bound<'py, PyAny>,
    parallel: bool,
    on_error: &str,
) -> PyResult<Out6<'py>> {
    let err_mode = OnError::parse(on_error)?;
    let p0 = parse_batch_arg(rh, "rh")?;
    let p1 = parse_batch_arg(dh, "dh")?;
    let p2 = parse_batch_arg(drh, "drh")?;
    let p3 = parse_batch_arg(ddh, "ddh")?;
    let p4 = parse_batch_arg(pxh, "pxh")?;
    let p5 = parse_batch_arg(rvh, "rvh")?;
    let n = resolve_batch_len(&[
        ("rh", &p0),
        ("dh", &p1),
        ("drh", &p2),
        ("ddh", &p3),
        ("pxh", &p4),
        ("rvh", &p5),
    ])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let c4 = p4.to_contiguous();
    let c5 = p5.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    let i4 = c4.as_input();
    let i5 = c5.as_input();
    run_fallible_batch_6(
        py,
        "h2fk5_batch",
        n,
        parallel,
        ParallelHint::Default,
        err_mode,
        |i| {
            let a0 = i0.get(i);
            let a1 = i1.get(i);
            let a2 = i2.get(i);
            let a3 = i3.get(i);
            let a4 = i4.get(i);
            let a5 = i5.get(i);
            check_fk5_hip_inputs(a0, a1, a2, a3, a4, a5)?;
            Ok(rstar::h2fk5(a0, a1, a2, a3, a4, a5))
        },
    )
}

#[pyfunction]
#[pyo3(signature = (rh, dh, date1, date2))]
fn hfk5z(rh: f64, dh: f64, date1: f64, date2: f64) -> (f64, f64, f64, f64) {
    rstar::hfk5z(rh, dh, date1, date2)
}

#[pyfunction]
#[pyo3(signature = (rh, dh, date1, date2, *, parallel = true))]
fn hfk5z_batch<'py>(
    py: Python<'py>,
    rh: &Bound<'py, PyAny>,
    dh: &Bound<'py, PyAny>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Out4<'py>> {
    let p0 = parse_batch_arg(rh, "rh")?;
    let p1 = parse_batch_arg(dh, "dh")?;
    let p2 = parse_batch_arg(date1, "date1")?;
    let p3 = parse_batch_arg(date2, "date2")?;
    let n = resolve_batch_len(&[("rh", &p0), ("dh", &p1), ("date1", &p2), ("date2", &p3)])?;
    let c0 = p0.to_contiguous();
    let c1 = p1.to_contiguous();
    let c2 = p2.to_contiguous();
    let c3 = p3.to_contiguous();
    let i0 = c0.as_input();
    let i1 = c1.as_input();
    let i2 = c2.as_input();
    let i3 = c3.as_input();
    if i2.is_scalar() && i3.is_scalar() {
        let t = ((i2.get(0) - DJ00) + i3.get(0)) / DJY;
        let (r5h, s5h) = rstar::fk5hip();
        let mut sh = [0.0; 3];
        rvm::rxp(&r5h, &s5h, &mut sh);
        let vst = rvm::sxp(t, &s5h);
        let mut rst = [[0.0; 3]; 3];
        let mut r5ht = [[0.0; 3]; 3];
        rvm::rv2m(&vst, &mut rst);
        rvm::rxr(&r5h, &rst, &mut r5ht);
        Ok(run_batch_4(py, n, parallel, ParallelHint::Default, |i| {
            let ph = rvm::s2c(i0.get(i), i1.get(i));
            let mut pv5e = [[0.0; 3]; 2];
            rvm::trxp(&r5ht, &ph, &mut pv5e[0]);
            let vv = rvm::pxp(&sh, &ph);
            rvm::trxp(&r5ht, &vv, &mut pv5e[1]);
            let (w, d5, _, dr5, dd5, _) = rvm::pv2s(&pv5e);
            (rvm::anp(w), d5, dr5, dd5)
        }))
    } else {
        Ok(run_batch_4(py, n, parallel, ParallelHint::Default, |i| {
            rstar::hfk5z(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
        }))
    }
}

pub fn register_star(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fk425, m)?)?;
    m.add_function(wrap_pyfunction!(fk425_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fk45z, m)?)?;
    m.add_function(wrap_pyfunction!(fk45z_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fk524, m)?)?;
    m.add_function(wrap_pyfunction!(fk524_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fk52h, m)?)?;
    m.add_function(wrap_pyfunction!(fk52h_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fk54z, m)?)?;
    m.add_function(wrap_pyfunction!(fk54z_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fk5hip, m)?)?;
    m.add_function(wrap_pyfunction!(fk5hz, m)?)?;
    m.add_function(wrap_pyfunction!(fk5hz_batch, m)?)?;
    m.add_function(wrap_pyfunction!(h2fk5, m)?)?;
    m.add_function(wrap_pyfunction!(h2fk5_batch, m)?)?;
    m.add_function(wrap_pyfunction!(hfk5z, m)?)?;
    m.add_function(wrap_pyfunction!(hfk5z_batch, m)?)?;
    Ok(())
}
