use numpy::PyArray1;
use pyo3::prelude::*;
use sofars::fundargs as rfa;

use crate::batch::{ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_1};

macro_rules! fundarg_fn {
    ($fn_name:ident, $batch_name:ident) => {
        #[pyfunction]
        #[pyo3(signature = (t))]
        fn $fn_name(t: f64) -> f64 {
            rfa::$fn_name(t)
        }

        #[pyfunction]
        #[pyo3(signature = (t, *, parallel = true))]
        fn $batch_name<'py>(
            py: Python<'py>,
            t: &Bound<'py, PyAny>,
            parallel: bool,
        ) -> PyResult<Bound<'py, PyArray1<f64>>> {
            let p0 = parse_batch_arg(t, "t")?;
            let n = resolve_batch_len(&[("t", &p0)])?;
            let c0 = p0.to_contiguous();
            let i0 = c0.as_input();
            Ok(run_batch_1(py, n, parallel, ParallelHint::Light, |i| {
                rfa::$fn_name(i0.get(i))
            }))
        }
    };
}

fundarg_fn!(fad03, fad03_batch);
fundarg_fn!(fae03, fae03_batch);
fundarg_fn!(faf03, faf03_batch);
fundarg_fn!(faju03, faju03_batch);
fundarg_fn!(fal03, fal03_batch);
fundarg_fn!(falp03, falp03_batch);
fundarg_fn!(fama03, fama03_batch);
fundarg_fn!(fame03, fame03_batch);
fundarg_fn!(fane03, fane03_batch);
fundarg_fn!(faom03, faom03_batch);
fundarg_fn!(fapa03, fapa03_batch);
fundarg_fn!(fasa03, fasa03_batch);
fundarg_fn!(faur03, faur03_batch);
fundarg_fn!(fave03, fave03_batch);

pub fn register_fundargs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fad03, m)?)?;
    m.add_function(wrap_pyfunction!(fad03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fae03, m)?)?;
    m.add_function(wrap_pyfunction!(fae03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(faf03, m)?)?;
    m.add_function(wrap_pyfunction!(faf03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(faju03, m)?)?;
    m.add_function(wrap_pyfunction!(faju03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fal03, m)?)?;
    m.add_function(wrap_pyfunction!(fal03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(falp03, m)?)?;
    m.add_function(wrap_pyfunction!(falp03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fama03, m)?)?;
    m.add_function(wrap_pyfunction!(fama03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fame03, m)?)?;
    m.add_function(wrap_pyfunction!(fame03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fane03, m)?)?;
    m.add_function(wrap_pyfunction!(fane03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(faom03, m)?)?;
    m.add_function(wrap_pyfunction!(faom03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fapa03, m)?)?;
    m.add_function(wrap_pyfunction!(fapa03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fasa03, m)?)?;
    m.add_function(wrap_pyfunction!(fasa03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(faur03, m)?)?;
    m.add_function(wrap_pyfunction!(faur03_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fave03, m)?)?;
    m.add_function(wrap_pyfunction!(fave03_batch, m)?)?;
    Ok(())
}
