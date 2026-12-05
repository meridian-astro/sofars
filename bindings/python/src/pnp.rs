use numpy::ndarray::arr2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use sofars::pnp as rpnp;

use crate::batch::{
    Out2, Out3, Out4, OutMat3, ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_1,
    run_batch_2, run_batch_3, run_batch_4, run_batch_mat3,
};
use crate::types::extract_mat3;

type Mat3Pair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
type Mat3Triple<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type Pn5Mat<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

#[pyfunction]
#[pyo3(signature = ())]
fn bi00() -> (f64, f64, f64) {
    rpnp::bi00()
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn bp00<'py>(py: Python<'py>, date1: f64, date2: f64) -> Mat3Triple<'py> {
    let (rb, rp, rbp) = rpnp::bp00(date1, date2);
    (
        arr2(&rb).into_pyarray(py),
        arr2(&rp).into_pyarray(py),
        arr2(&rbp).into_pyarray(py),
    )
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn bp06<'py>(py: Python<'py>, date1: f64, date2: f64) -> Mat3Triple<'py> {
    let (rb, rp, rbp) = rpnp::bp06(date1, date2);
    (
        arr2(&rb).into_pyarray(py),
        arr2(&rp).into_pyarray(py),
        arr2(&rbp).into_pyarray(py),
    )
}

#[pyfunction]
#[pyo3(signature = (rbpn))]
fn bpn2xy(rbpn: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let mat = extract_mat3(rbpn, "rbpn")?;
    Ok(rpnp::bpn2xy(&mat))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, rbpn))]
fn c2ibpn<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
    rbpn: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mat = extract_mat3(rbpn, "rbpn")?;
    Ok(arr2(&rpnp::c2ibpn(date1, date2, &mat)).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (rc2i, era, rpom))]
fn c2tcio<'py>(
    py: Python<'py>,
    rc2i: &Bound<'py, PyAny>,
    era: f64,
    rpom: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m1 = extract_mat3(rc2i, "rc2i")?;
    let m2 = extract_mat3(rpom, "rpom")?;
    Ok(arr2(&rpnp::c2tcio(&m1, era, &m2)).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (rbpn, gst, rpom))]
fn c2teqx<'py>(
    py: Python<'py>,
    rbpn: &Bound<'py, PyAny>,
    gst: f64,
    rpom: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m1 = extract_mat3(rbpn, "rbpn")?;
    let m2 = extract_mat3(rpom, "rpom")?;
    Ok(arr2(&rpnp::c2teqx(&m1, gst, &m2)).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (rnpb, s))]
fn eors(rnpb: &Bound<'_, PyAny>, s: f64) -> PyResult<f64> {
    let mat = extract_mat3(rnpb, "rnpb")?;
    Ok(rpnp::eors(&mat, s))
}

#[pyfunction]
#[pyo3(signature = (epj))]
fn ltpecl<'py>(py: Python<'py>, epj: f64) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, &rpnp::ltpecl(epj))
}

#[pyfunction]
#[pyo3(signature = (epj))]
fn ltpequ<'py>(py: Python<'py>, epj: f64) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, &rpnp::ltpequ(epj))
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn p06e<'py>(py: Python<'py>, date1: f64, date2: f64) -> PyResult<Bound<'py, PyTuple>> {
    let (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15) =
        rpnp::p06e(date1, date2);
    PyTuple::new(
        py,
        [
            v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        ],
    )
}

#[pyfunction]
#[pyo3(signature = (date1, date2, dpsi, deps))]
fn pn00<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
    dpsi: f64,
    deps: f64,
) -> (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
) {
    let (epsa, rb, rp, rbp, rn, rbpn) = rpnp::pn00(date1, date2, dpsi, deps);
    (
        epsa,
        arr2(&rb).into_pyarray(py),
        arr2(&rp).into_pyarray(py),
        arr2(&rbp).into_pyarray(py),
        arr2(&rn).into_pyarray(py),
        arr2(&rbpn).into_pyarray(py),
    )
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn pn00a<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
) -> (
    f64,
    f64,
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
) {
    let (dpsi, deps, epsa, rb, rp, rbp, rn, rbpn) = rpnp::pn00a(date1, date2);
    let mats: Pn5Mat<'py> = (
        arr2(&rb).into_pyarray(py),
        arr2(&rp).into_pyarray(py),
        arr2(&rbp).into_pyarray(py),
        arr2(&rn).into_pyarray(py),
        arr2(&rbpn).into_pyarray(py),
    );
    (dpsi, deps, epsa, mats.0, mats.1, mats.2, mats.3, mats.4)
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn pn00b<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
) -> (
    f64,
    f64,
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
) {
    let (dpsi, deps, epsa, rb, rp, rbp, rn, rbpn) = rpnp::pn00b(date1, date2);
    let mats: Pn5Mat<'py> = (
        arr2(&rb).into_pyarray(py),
        arr2(&rp).into_pyarray(py),
        arr2(&rbp).into_pyarray(py),
        arr2(&rn).into_pyarray(py),
        arr2(&rbpn).into_pyarray(py),
    );
    (dpsi, deps, epsa, mats.0, mats.1, mats.2, mats.3, mats.4)
}

#[pyfunction]
#[pyo3(signature = (date1, date2, dpsi, deps))]
fn pn06<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
    dpsi: f64,
    deps: f64,
) -> (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
) {
    let (epsa, rb, rp, rbp, rn, rbpn) = rpnp::pn06(date1, date2, dpsi, deps);
    let _pair_unused: Option<Mat3Pair<'py>> = None;
    (
        epsa,
        arr2(&rb).into_pyarray(py),
        arr2(&rp).into_pyarray(py),
        arr2(&rbp).into_pyarray(py),
        arr2(&rn).into_pyarray(py),
        arr2(&rbpn).into_pyarray(py),
    )
}

#[pyfunction]
#[pyo3(signature = (date1, date2))]
fn pn06a<'py>(
    py: Python<'py>,
    date1: f64,
    date2: f64,
) -> (
    f64,
    f64,
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
) {
    let (dpsi, deps, epsa, rb, rp, rbp, rn, rbpn) = rpnp::pn06a(date1, date2);
    (
        dpsi,
        deps,
        epsa,
        arr2(&rb).into_pyarray(py),
        arr2(&rp).into_pyarray(py),
        arr2(&rbp).into_pyarray(py),
        arr2(&rn).into_pyarray(py),
        arr2(&rbpn).into_pyarray(py),
    )
}

macro_rules! pnp_s2_f1 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1))]
        fn $fn_name($a0: f64, $a1: f64) -> f64 {
            rpnp::$fn_name($a0, $a1)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Bound<'py, PyArray1<f64>>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let n = resolve_batch_len(&[(stringify!($a0), &p0), (stringify!($a1), &p1)])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            Ok(run_batch_1(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i))
            }))
        }
    };
}

macro_rules! pnp_s4_f1 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3))]
        fn $fn_name($a0: f64, $a1: f64, $a2: f64, $a3: f64) -> f64 {
            rpnp::$fn_name($a0, $a1, $a2, $a3)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            $a3: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Bound<'py, PyArray1<f64>>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let p2 = parse_batch_arg($a2, stringify!($a2))?;
            let p3 = parse_batch_arg($a3, stringify!($a3))?;
            let n = resolve_batch_len(&[
                (stringify!($a0), &p0),
                (stringify!($a1), &p1),
                (stringify!($a2), &p2),
                (stringify!($a3), &p3),
            ])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let c2 = p2.to_contiguous();
            let c3 = p3.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            let i2 = c2.as_input();
            let i3 = c3.as_input();
            Ok(run_batch_1(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
            }))
        }
    };
}

macro_rules! pnp_s2_f2 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1))]
        fn $fn_name($a0: f64, $a1: f64) -> (f64, f64) {
            rpnp::$fn_name($a0, $a1)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Out2<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let n = resolve_batch_len(&[(stringify!($a0), &p0), (stringify!($a1), &p1)])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            Ok(run_batch_2(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i))
            }))
        }
    };
}

macro_rules! pnp_s4_f2 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3))]
        fn $fn_name($a0: f64, $a1: f64, $a2: f64, $a3: f64) -> (f64, f64) {
            rpnp::$fn_name($a0, $a1, $a2, $a3)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            $a3: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Out2<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let p2 = parse_batch_arg($a2, stringify!($a2))?;
            let p3 = parse_batch_arg($a3, stringify!($a3))?;
            let n = resolve_batch_len(&[
                (stringify!($a0), &p0),
                (stringify!($a1), &p1),
                (stringify!($a2), &p2),
                (stringify!($a3), &p3),
            ])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let c2 = p2.to_contiguous();
            let c3 = p3.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            let i2 = c2.as_input();
            let i3 = c3.as_input();
            Ok(run_batch_2(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
            }))
        }
    };
}

macro_rules! pnp_s2_f3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1))]
        fn $fn_name($a0: f64, $a1: f64) -> (f64, f64, f64) {
            rpnp::$fn_name($a0, $a1)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Out3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let n = resolve_batch_len(&[(stringify!($a0), &p0), (stringify!($a1), &p1)])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            Ok(run_batch_3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i))
            }))
        }
    };
}

macro_rules! pnp_s4_f3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3))]
        fn $fn_name($a0: f64, $a1: f64, $a2: f64, $a3: f64) -> (f64, f64, f64) {
            rpnp::$fn_name($a0, $a1, $a2, $a3)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            $a3: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Out3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let p2 = parse_batch_arg($a2, stringify!($a2))?;
            let p3 = parse_batch_arg($a3, stringify!($a3))?;
            let n = resolve_batch_len(&[
                (stringify!($a0), &p0),
                (stringify!($a1), &p1),
                (stringify!($a2), &p2),
                (stringify!($a3), &p3),
            ])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let c2 = p2.to_contiguous();
            let c3 = p3.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            let i2 = c2.as_input();
            let i3 = c3.as_input();
            Ok(run_batch_3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
            }))
        }
    };
}

macro_rules! pnp_s2_f4 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1))]
        fn $fn_name($a0: f64, $a1: f64) -> (f64, f64, f64, f64) {
            rpnp::$fn_name($a0, $a1)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Out4<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let n = resolve_batch_len(&[(stringify!($a0), &p0), (stringify!($a1), &p1)])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            Ok(run_batch_4(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i))
            }))
        }
    };
}

macro_rules! pnp_s1_m3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0))]
        fn $fn_name<'py>(py: Python<'py>, $a0: f64) -> Bound<'py, PyArray2<f64>> {
            arr2(&rpnp::$fn_name($a0)).into_pyarray(py)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<OutMat3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let n = resolve_batch_len(&[(stringify!($a0), &p0)])?;
            let c0 = p0.to_contiguous();
            let i0 = c0.as_input();
            Ok(run_batch_mat3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i))
            }))
        }
    };
}

macro_rules! pnp_s2_m3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1))]
        fn $fn_name<'py>(py: Python<'py>, $a0: f64, $a1: f64) -> Bound<'py, PyArray2<f64>> {
            arr2(&rpnp::$fn_name($a0, $a1)).into_pyarray(py)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<OutMat3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let n = resolve_batch_len(&[(stringify!($a0), &p0), (stringify!($a1), &p1)])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            Ok(run_batch_mat3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i))
            }))
        }
    };
}

macro_rules! pnp_s3_m3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2))]
        fn $fn_name<'py>(
            py: Python<'py>,
            $a0: f64,
            $a1: f64,
            $a2: f64,
        ) -> Bound<'py, PyArray2<f64>> {
            arr2(&rpnp::$fn_name($a0, $a1, $a2)).into_pyarray(py)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<OutMat3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let p2 = parse_batch_arg($a2, stringify!($a2))?;
            let n = resolve_batch_len(&[
                (stringify!($a0), &p0),
                (stringify!($a1), &p1),
                (stringify!($a2), &p2),
            ])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let c2 = p2.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            let i2 = c2.as_input();
            Ok(run_batch_mat3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i), i2.get(i))
            }))
        }
    };
}

macro_rules! pnp_s4_m3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3))]
        fn $fn_name<'py>(
            py: Python<'py>,
            $a0: f64,
            $a1: f64,
            $a2: f64,
            $a3: f64,
        ) -> Bound<'py, PyArray2<f64>> {
            arr2(&rpnp::$fn_name($a0, $a1, $a2, $a3)).into_pyarray(py)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            $a3: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<OutMat3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let p2 = parse_batch_arg($a2, stringify!($a2))?;
            let p3 = parse_batch_arg($a3, stringify!($a3))?;
            let n = resolve_batch_len(&[
                (stringify!($a0), &p0),
                (stringify!($a1), &p1),
                (stringify!($a2), &p2),
                (stringify!($a3), &p3),
            ])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let c2 = p2.to_contiguous();
            let c3 = p3.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            let i2 = c2.as_input();
            let i3 = c3.as_input();
            Ok(run_batch_mat3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
            }))
        }
    };
}

macro_rules! pnp_s6_m3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, $a4, $a5))]
        fn $fn_name<'py>(
            py: Python<'py>,
            $a0: f64,
            $a1: f64,
            $a2: f64,
            $a3: f64,
            $a4: f64,
            $a5: f64,
        ) -> Bound<'py, PyArray2<f64>> {
            arr2(&rpnp::$fn_name($a0, $a1, $a2, $a3, $a4, $a5)).into_pyarray(py)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, $a4, $a5, *, parallel = true))]
        #[allow(clippy::too_many_arguments)]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            $a3: &Bound<'py, PyAny>,
            $a4: &Bound<'py, PyAny>,
            $a5: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<OutMat3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let p2 = parse_batch_arg($a2, stringify!($a2))?;
            let p3 = parse_batch_arg($a3, stringify!($a3))?;
            let p4 = parse_batch_arg($a4, stringify!($a4))?;
            let p5 = parse_batch_arg($a5, stringify!($a5))?;
            let n = resolve_batch_len(&[
                (stringify!($a0), &p0),
                (stringify!($a1), &p1),
                (stringify!($a2), &p2),
                (stringify!($a3), &p3),
                (stringify!($a4), &p4),
                (stringify!($a5), &p5),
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
            Ok(run_batch_mat3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(
                    i0.get(i),
                    i1.get(i),
                    i2.get(i),
                    i3.get(i),
                    i4.get(i),
                    i5.get(i),
                )
            }))
        }
    };
}

macro_rules! pnp_s8_m3 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident, $a7:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, $a4, $a5, $a6, $a7))]
        #[allow(clippy::too_many_arguments)]
        fn $fn_name<'py>(
            py: Python<'py>,
            $a0: f64,
            $a1: f64,
            $a2: f64,
            $a3: f64,
            $a4: f64,
            $a5: f64,
            $a6: f64,
            $a7: f64,
        ) -> Bound<'py, PyArray2<f64>> {
            arr2(&rpnp::$fn_name($a0, $a1, $a2, $a3, $a4, $a5, $a6, $a7)).into_pyarray(py)
        }

        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3, $a4, $a5, $a6, $a7, *, parallel = true))]
        #[allow(clippy::too_many_arguments)]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a0: &Bound<'py, PyAny>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            $a3: &Bound<'py, PyAny>,
            $a4: &Bound<'py, PyAny>,
            $a5: &Bound<'py, PyAny>,
            $a6: &Bound<'py, PyAny>,
            $a7: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<OutMat3<'py>> {
            let p0 = parse_batch_arg($a0, stringify!($a0))?;
            let p1 = parse_batch_arg($a1, stringify!($a1))?;
            let p2 = parse_batch_arg($a2, stringify!($a2))?;
            let p3 = parse_batch_arg($a3, stringify!($a3))?;
            let p4 = parse_batch_arg($a4, stringify!($a4))?;
            let p5 = parse_batch_arg($a5, stringify!($a5))?;
            let p6 = parse_batch_arg($a6, stringify!($a6))?;
            let p7 = parse_batch_arg($a7, stringify!($a7))?;
            let n = resolve_batch_len(&[
                (stringify!($a0), &p0),
                (stringify!($a1), &p1),
                (stringify!($a2), &p2),
                (stringify!($a3), &p3),
                (stringify!($a4), &p4),
                (stringify!($a5), &p5),
                (stringify!($a6), &p6),
                (stringify!($a7), &p7),
            ])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let c2 = p2.to_contiguous();
            let c3 = p3.to_contiguous();
            let c4 = p4.to_contiguous();
            let c5 = p5.to_contiguous();
            let c6 = p6.to_contiguous();
            let c7 = p7.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            let i2 = c2.as_input();
            let i3 = c3.as_input();
            let i4 = c4.as_input();
            let i5 = c5.as_input();
            let i6 = c6.as_input();
            let i7 = c7.as_input();
            Ok(run_batch_mat3(py, n, parallel, $hint, |i| {
                rpnp::$fn_name(
                    i0.get(i),
                    i1.get(i),
                    i2.get(i),
                    i3.get(i),
                    i4.get(i),
                    i5.get(i),
                    i6.get(i),
                    i7.get(i),
                )
            }))
        }
    };
}

// 1-out scalar + batch (9)
pnp_s2_f1!(eo06a, eo06a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f1!(s00a, s00a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f1!(s06a, s06a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f1!(s00b, s00b_batch, date1, date2, ParallelHint::Default);
pnp_s4_f1!(s00, s00_batch, date1, date2, x, y, ParallelHint::Default);
pnp_s4_f1!(s06, s06_batch, date1, date2, x, y, ParallelHint::Default);
pnp_s2_f1!(obl06, obl06_batch, date1, date2, ParallelHint::Light);
pnp_s2_f1!(obl80, obl80_batch, date1, date2, ParallelHint::Light);
pnp_s2_f1!(sp00, sp00_batch, date1, date2, ParallelHint::Light);

// 2-out scalar + batch (7)
pnp_s2_f2!(nut00a, nut00a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f2!(nut06a, nut06a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f2!(xy06, xy06_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f2!(nut00b, nut00b_batch, date1, date2, ParallelHint::Default);
pnp_s2_f2!(nut80, nut80_batch, date1, date2, ParallelHint::Default);
pnp_s4_f2!(
    fw2xy,
    fw2xy_batch,
    gamb,
    phib,
    psi,
    eps,
    ParallelHint::Default
);
pnp_s2_f2!(pr00, pr00_batch, date1, date2, ParallelHint::Light);

// 3-out scalar + batch (5)
pnp_s2_f3!(xys00a, xys00a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f3!(xys06a, xys06a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_f3!(xys00b, xys00b_batch, date1, date2, ParallelHint::Default);
pnp_s2_f3!(pb06, pb06_batch, date1, date2, ParallelHint::Light);
pnp_s4_f3!(
    prec76,
    prec76_batch,
    date01,
    date02,
    date11,
    date12,
    ParallelHint::Light
);

// 4-out scalar + batch (1)
pnp_s2_f4!(pfw06, pfw06_batch, date1, date2, ParallelHint::Light);

// 3x3 mat3 scalar + batch (26: 8 Heavy + 18 Default)
pnp_s2_m3!(c2i00a, c2i00a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_m3!(c2i06a, c2i06a_batch, date1, date2, ParallelHint::Heavy);
pnp_s6_m3!(
    c2t00a,
    c2t00a_batch,
    tta,
    ttb,
    uta,
    utb,
    xp,
    yp,
    ParallelHint::Heavy
);
pnp_s6_m3!(
    c2t06a,
    c2t06a_batch,
    tta,
    ttb,
    uta,
    utb,
    xp,
    yp,
    ParallelHint::Heavy
);
pnp_s2_m3!(num00a, num00a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_m3!(num06a, num06a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_m3!(pnm00a, pnm00a_batch, date1, date2, ParallelHint::Heavy);
pnp_s2_m3!(pnm06a, pnm06a_batch, date1, date2, ParallelHint::Heavy);

pnp_s2_m3!(c2i00b, c2i00b_batch, date1, date2, ParallelHint::Default);
pnp_s4_m3!(
    c2ixy,
    c2ixy_batch,
    date1,
    date2,
    x,
    y,
    ParallelHint::Default
);
pnp_s3_m3!(c2ixys, c2ixys_batch, x, y, s, ParallelHint::Default);
pnp_s6_m3!(
    c2t00b,
    c2t00b_batch,
    tta,
    ttb,
    uta,
    utb,
    xp,
    yp,
    ParallelHint::Default
);
pnp_s8_m3!(
    c2tpe,
    c2tpe_batch,
    tta,
    ttb,
    uta,
    utb,
    dpsi,
    deps,
    xp,
    yp,
    ParallelHint::Default
);
pnp_s8_m3!(
    c2txy,
    c2txy_batch,
    tta,
    ttb,
    uta,
    utb,
    x,
    y,
    xp,
    yp,
    ParallelHint::Default
);
pnp_s4_m3!(
    fw2m,
    fw2m_batch,
    gamb,
    phib,
    psi,
    eps,
    ParallelHint::Default
);
pnp_s1_m3!(ltp, ltp_batch, epj, ParallelHint::Default);
pnp_s1_m3!(ltpb, ltpb_batch, epj, ParallelHint::Default);
pnp_s2_m3!(num00b, num00b_batch, date1, date2, ParallelHint::Default);
pnp_s3_m3!(numat, numat_batch, epsa, dpsi, deps, ParallelHint::Default);
pnp_s2_m3!(nutm80, nutm80_batch, date1, date2, ParallelHint::Default);
pnp_s2_m3!(pmat00, pmat00_batch, date1, date2, ParallelHint::Default);
pnp_s2_m3!(pmat06, pmat06_batch, date1, date2, ParallelHint::Default);
pnp_s2_m3!(pmat76, pmat76_batch, date1, date2, ParallelHint::Default);
pnp_s2_m3!(pnm00b, pnm00b_batch, date1, date2, ParallelHint::Default);
pnp_s2_m3!(pnm80, pnm80_batch, date1, date2, ParallelHint::Default);
pnp_s3_m3!(pom00, pom00_batch, xp, yp, sp, ParallelHint::Default);

pub fn register_pnp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bi00, m)?)?;
    m.add_function(wrap_pyfunction!(bp00, m)?)?;
    m.add_function(wrap_pyfunction!(bp06, m)?)?;
    m.add_function(wrap_pyfunction!(bpn2xy, m)?)?;
    m.add_function(wrap_pyfunction!(c2i00a, m)?)?;
    m.add_function(wrap_pyfunction!(c2i00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2i00b, m)?)?;
    m.add_function(wrap_pyfunction!(c2i00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2i06a, m)?)?;
    m.add_function(wrap_pyfunction!(c2i06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2ibpn, m)?)?;
    m.add_function(wrap_pyfunction!(c2ixy, m)?)?;
    m.add_function(wrap_pyfunction!(c2ixy_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2ixys, m)?)?;
    m.add_function(wrap_pyfunction!(c2ixys_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2t00a, m)?)?;
    m.add_function(wrap_pyfunction!(c2t00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2t00b, m)?)?;
    m.add_function(wrap_pyfunction!(c2t00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2t06a, m)?)?;
    m.add_function(wrap_pyfunction!(c2t06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2tcio, m)?)?;
    m.add_function(wrap_pyfunction!(c2teqx, m)?)?;
    m.add_function(wrap_pyfunction!(c2tpe, m)?)?;
    m.add_function(wrap_pyfunction!(c2tpe_batch, m)?)?;
    m.add_function(wrap_pyfunction!(c2txy, m)?)?;
    m.add_function(wrap_pyfunction!(c2txy_batch, m)?)?;
    m.add_function(wrap_pyfunction!(eo06a, m)?)?;
    m.add_function(wrap_pyfunction!(eo06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(eors, m)?)?;
    m.add_function(wrap_pyfunction!(fw2m, m)?)?;
    m.add_function(wrap_pyfunction!(fw2m_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fw2xy, m)?)?;
    m.add_function(wrap_pyfunction!(fw2xy_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ltp, m)?)?;
    m.add_function(wrap_pyfunction!(ltp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ltpb, m)?)?;
    m.add_function(wrap_pyfunction!(ltpb_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ltpecl, m)?)?;
    m.add_function(wrap_pyfunction!(ltpequ, m)?)?;
    m.add_function(wrap_pyfunction!(num00a, m)?)?;
    m.add_function(wrap_pyfunction!(num00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(num00b, m)?)?;
    m.add_function(wrap_pyfunction!(num00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(num06a, m)?)?;
    m.add_function(wrap_pyfunction!(num06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(numat, m)?)?;
    m.add_function(wrap_pyfunction!(numat_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nut00a, m)?)?;
    m.add_function(wrap_pyfunction!(nut00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nut00b, m)?)?;
    m.add_function(wrap_pyfunction!(nut00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nut06a, m)?)?;
    m.add_function(wrap_pyfunction!(nut06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nut80, m)?)?;
    m.add_function(wrap_pyfunction!(nut80_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nutm80, m)?)?;
    m.add_function(wrap_pyfunction!(nutm80_batch, m)?)?;
    m.add_function(wrap_pyfunction!(obl06, m)?)?;
    m.add_function(wrap_pyfunction!(obl06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(obl80, m)?)?;
    m.add_function(wrap_pyfunction!(obl80_batch, m)?)?;
    m.add_function(wrap_pyfunction!(p06e, m)?)?;
    m.add_function(wrap_pyfunction!(pb06, m)?)?;
    m.add_function(wrap_pyfunction!(pb06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pfw06, m)?)?;
    m.add_function(wrap_pyfunction!(pfw06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pmat00, m)?)?;
    m.add_function(wrap_pyfunction!(pmat00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pmat06, m)?)?;
    m.add_function(wrap_pyfunction!(pmat06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pmat76, m)?)?;
    m.add_function(wrap_pyfunction!(pmat76_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pn00, m)?)?;
    m.add_function(wrap_pyfunction!(pn00a, m)?)?;
    m.add_function(wrap_pyfunction!(pn00b, m)?)?;
    m.add_function(wrap_pyfunction!(pn06, m)?)?;
    m.add_function(wrap_pyfunction!(pn06a, m)?)?;
    m.add_function(wrap_pyfunction!(pnm00a, m)?)?;
    m.add_function(wrap_pyfunction!(pnm00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pnm00b, m)?)?;
    m.add_function(wrap_pyfunction!(pnm00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pnm06a, m)?)?;
    m.add_function(wrap_pyfunction!(pnm06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pnm80, m)?)?;
    m.add_function(wrap_pyfunction!(pnm80_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pom00, m)?)?;
    m.add_function(wrap_pyfunction!(pom00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pr00, m)?)?;
    m.add_function(wrap_pyfunction!(pr00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(prec76, m)?)?;
    m.add_function(wrap_pyfunction!(prec76_batch, m)?)?;
    m.add_function(wrap_pyfunction!(s00, m)?)?;
    m.add_function(wrap_pyfunction!(s00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(s00a, m)?)?;
    m.add_function(wrap_pyfunction!(s00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(s00b, m)?)?;
    m.add_function(wrap_pyfunction!(s00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(s06, m)?)?;
    m.add_function(wrap_pyfunction!(s06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(s06a, m)?)?;
    m.add_function(wrap_pyfunction!(s06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sp00, m)?)?;
    m.add_function(wrap_pyfunction!(sp00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(xy06, m)?)?;
    m.add_function(wrap_pyfunction!(xy06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(xys00a, m)?)?;
    m.add_function(wrap_pyfunction!(xys00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(xys00b, m)?)?;
    m.add_function(wrap_pyfunction!(xys00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(xys06a, m)?)?;
    m.add_function(wrap_pyfunction!(xys06a_batch, m)?)?;
    Ok(())
}
