use numpy::PyArray1;
use pyo3::prelude::*;
use sofars::erst as rerst;

use crate::batch::{ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_1};
use crate::types::extract_mat3;

macro_rules! erst_fn_2 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1))]
        fn $fn_name($a0: f64, $a1: f64) -> f64 {
            rerst::$fn_name($a0, $a1)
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
                rerst::$fn_name(i0.get(i), i1.get(i))
            }))
        }
    };
}

macro_rules! erst_fn_4 {
    ($fn_name:ident, $batch_name:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a0, $a1, $a2, $a3))]
        fn $fn_name($a0: f64, $a1: f64, $a2: f64, $a3: f64) -> f64 {
            rerst::$fn_name($a0, $a1, $a2, $a3)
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
                rerst::$fn_name(i0.get(i), i1.get(i), i2.get(i), i3.get(i))
            }))
        }
    };
}

erst_fn_4!(
    ee00,
    ee00_batch,
    date1,
    date2,
    epsa,
    dpsi,
    ParallelHint::Light
);
erst_fn_2!(ee00a, ee00a_batch, date1, date2, ParallelHint::Heavy);
erst_fn_2!(ee00b, ee00b_batch, date1, date2, ParallelHint::Default);
erst_fn_2!(ee06a, ee06a_batch, date1, date2, ParallelHint::Heavy);
erst_fn_2!(eect00, eect00_batch, date1, date2, ParallelHint::Default);
erst_fn_2!(eqeq94, eqeq94_batch, date1, date2, ParallelHint::Default);
erst_fn_2!(era00, era00_batch, dj1, dj2, ParallelHint::Light);
erst_fn_4!(
    gmst00,
    gmst00_batch,
    uta,
    utb,
    tta,
    ttb,
    ParallelHint::Light
);
erst_fn_4!(
    gmst06,
    gmst06_batch,
    uta,
    utb,
    tta,
    ttb,
    ParallelHint::Light
);
erst_fn_2!(gmst82, gmst82_batch, dj1, dj2, ParallelHint::Light);
erst_fn_4!(
    gst00a,
    gst00a_batch,
    uta,
    utb,
    tta,
    ttb,
    ParallelHint::Heavy
);
erst_fn_2!(gst00b, gst00b_batch, uta, utb, ParallelHint::Default);
erst_fn_4!(
    gst06a,
    gst06a_batch,
    uta,
    utb,
    tta,
    ttb,
    ParallelHint::Heavy
);
erst_fn_2!(gst94, gst94_batch, uta, utb, ParallelHint::Default);

#[pyfunction]
#[pyo3(signature = (uta, utb, tta, ttb, rnpb))]
fn gst06(uta: f64, utb: f64, tta: f64, ttb: f64, rnpb: &Bound<'_, PyAny>) -> PyResult<f64> {
    let mat = extract_mat3(rnpb, "rnpb")?;
    Ok(rerst::gst06(uta, utb, tta, ttb, &mat))
}

pub fn register_erst(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ee00, m)?)?;
    m.add_function(wrap_pyfunction!(ee00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ee00a, m)?)?;
    m.add_function(wrap_pyfunction!(ee00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ee00b, m)?)?;
    m.add_function(wrap_pyfunction!(ee00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ee06a, m)?)?;
    m.add_function(wrap_pyfunction!(ee06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(eect00, m)?)?;
    m.add_function(wrap_pyfunction!(eect00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(eqeq94, m)?)?;
    m.add_function(wrap_pyfunction!(eqeq94_batch, m)?)?;
    m.add_function(wrap_pyfunction!(era00, m)?)?;
    m.add_function(wrap_pyfunction!(era00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gmst00, m)?)?;
    m.add_function(wrap_pyfunction!(gmst00_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gmst06, m)?)?;
    m.add_function(wrap_pyfunction!(gmst06_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gmst82, m)?)?;
    m.add_function(wrap_pyfunction!(gmst82_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gst00a, m)?)?;
    m.add_function(wrap_pyfunction!(gst00a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gst00b, m)?)?;
    m.add_function(wrap_pyfunction!(gst00b_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gst06, m)?)?;
    m.add_function(wrap_pyfunction!(gst06a, m)?)?;
    m.add_function(wrap_pyfunction!(gst06a_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gst94, m)?)?;
    m.add_function(wrap_pyfunction!(gst94_batch, m)?)?;
    Ok(())
}
