use numpy::PyArray1;
use pyo3::prelude::*;
use sofars::ts as rts;

use crate::batch::{
    Out2, ParallelHint, parse_batch_arg, resolve_batch_len, run_batch_1, run_fallible_batch_2,
};
use crate::error::{OnError, status_err};

#[pyfunction]
#[pyo3(signature = (scale, ndp, d1, d2))]
fn d2dtf(
    py: Python<'_>,
    scale: &str,
    ndp: i32,
    d1: f64,
    d2: f64,
) -> PyResult<(i32, i32, i32, (i32, i32, i32, i32))> {
    rts::d2dtf(scale, ndp, d1, d2)
        .map(|(iy, im, id, ihmsf)| (iy, im, id, (ihmsf[0], ihmsf[1], ihmsf[2], ihmsf[3])))
        .map_err(|code| status_err(py, "d2dtf", code, None))
}

#[pyfunction]
#[pyo3(signature = (iy, im, id, fd))]
fn dat(py: Python<'_>, iy: i32, im: i32, id: i32, fd: f64) -> PyResult<f64> {
    rts::dat(iy, im, id, fd).map_err(|code| status_err(py, "dat", code, None))
}

#[pyfunction]
#[pyo3(signature = (date1, date2, ut, elong, u, v))]
fn dtdb(date1: f64, date2: f64, ut: f64, elong: f64, u: f64, v: f64) -> f64 {
    rts::dtdb(date1, date2, ut, elong, u, v)
}

#[pyfunction]
#[pyo3(signature = (date1, date2, ut, elong, u, v, *, parallel = true))]
fn dtdb_batch<'py>(
    py: Python<'py>,
    date1: &Bound<'py, PyAny>,
    date2: &Bound<'py, PyAny>,
    ut: &Bound<'py, PyAny>,
    elong: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p0 = parse_batch_arg(date1, "date1")?;
    let p1 = parse_batch_arg(date2, "date2")?;
    let p2 = parse_batch_arg(ut, "ut")?;
    let p3 = parse_batch_arg(elong, "elong")?;
    let p4 = parse_batch_arg(u, "u")?;
    let p5 = parse_batch_arg(v, "v")?;
    let n = resolve_batch_len(&[
        ("date1", &p0),
        ("date2", &p1),
        ("ut", &p2),
        ("elong", &p3),
        ("u", &p4),
        ("v", &p5),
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
    Ok(run_batch_1(py, n, parallel, ParallelHint::Default, |i| {
        rts::dtdb(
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
#[pyo3(signature = (scale, iy, im, id, ihr, imn, sec))]
fn dtf2d(
    py: Python<'_>,
    scale: &str,
    iy: i32,
    im: i32,
    id: i32,
    ihr: i32,
    imn: i32,
    sec: f64,
) -> PyResult<(f64, f64)> {
    rts::dtf2d(scale, iy, im, id, ihr, imn, sec).map_err(|code| status_err(py, "dtf2d", code, None))
}

macro_rules! ts_scale_2 {
    ($fn_name:ident, $batch_name:ident, $a1:ident, $a2:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a1, $a2))]
        fn $fn_name(py: Python<'_>, $a1: f64, $a2: f64) -> PyResult<(f64, f64)> {
            rts::$fn_name($a1, $a2).map_err(|code| status_err(py, stringify!($fn_name), code, None))
        }

        #[pyfunction]
        #[pyo3(signature = ($a1, $a2, *, parallel = true, on_error = "raise"))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            parallel: bool,
            on_error: &str,
        ) -> PyResult<Out2<'py>> {
            let err_mode = OnError::parse(on_error)?;
            let p0 = parse_batch_arg($a1, stringify!($a1))?;
            let p1 = parse_batch_arg($a2, stringify!($a2))?;
            let n = resolve_batch_len(&[(stringify!($a1), &p0), (stringify!($a2), &p1)])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            run_fallible_batch_2(
                py,
                stringify!($batch_name),
                n,
                parallel,
                $hint,
                err_mode,
                |i| rts::$fn_name(i0.get(i), i1.get(i)),
            )
        }
    };
}

macro_rules! ts_scale_3 {
    ($fn_name:ident, $batch_name:ident, $a1:ident, $a2:ident, $a3:ident, $hint:expr) => {
        #[pyfunction]
        #[pyo3(signature = ($a1, $a2, $a3))]
        fn $fn_name(py: Python<'_>, $a1: f64, $a2: f64, $a3: f64) -> PyResult<(f64, f64)> {
            rts::$fn_name($a1, $a2, $a3)
                .map_err(|code| status_err(py, stringify!($fn_name), code, None))
        }

        #[pyfunction]
        #[pyo3(signature = ($a1, $a2, $a3, *, parallel = true, on_error = "raise"))]
        fn $batch_name<'py>(
            py: Python<'py>,
            $a1: &Bound<'py, PyAny>,
            $a2: &Bound<'py, PyAny>,
            $a3: &Bound<'py, PyAny>,
            parallel: bool,
            on_error: &str,
        ) -> PyResult<Out2<'py>> {
            let err_mode = OnError::parse(on_error)?;
            let p0 = parse_batch_arg($a1, stringify!($a1))?;
            let p1 = parse_batch_arg($a2, stringify!($a2))?;
            let p2 = parse_batch_arg($a3, stringify!($a3))?;
            let n = resolve_batch_len(&[
                (stringify!($a1), &p0),
                (stringify!($a2), &p1),
                (stringify!($a3), &p2),
            ])?;
            let c0 = p0.to_contiguous();
            let c1 = p1.to_contiguous();
            let c2 = p2.to_contiguous();
            let i0 = c0.as_input();
            let i1 = c1.as_input();
            let i2 = c2.as_input();
            run_fallible_batch_2(
                py,
                stringify!($batch_name),
                n,
                parallel,
                $hint,
                err_mode,
                |i| rts::$fn_name(i0.get(i), i1.get(i), i2.get(i)),
            )
        }
    };
}

ts_scale_2!(taitt, taitt_batch, tai1, tai2, ParallelHint::Light);
ts_scale_3!(taiut1, taiut1_batch, tai1, tai2, dta, ParallelHint::Light);
ts_scale_2!(taiutc, taiutc_batch, tai1, tai2, ParallelHint::Default);
ts_scale_2!(tcbtdb, tcbtdb_batch, tcb1, tcb2, ParallelHint::Light);
ts_scale_2!(tcgtt, tcgtt_batch, tcg1, tcg2, ParallelHint::Light);
ts_scale_2!(tdbtcb, tdbtcb_batch, tdb1, tdb2, ParallelHint::Light);
ts_scale_3!(tdbtt, tdbtt_batch, tdb1, tdb2, dtr, ParallelHint::Light);
ts_scale_2!(tttai, tttai_batch, tt1, tt2, ParallelHint::Light);
ts_scale_2!(tttcg, tttcg_batch, tt1, tt2, ParallelHint::Light);
ts_scale_3!(tttdb, tttdb_batch, tt1, tt2, dtr, ParallelHint::Light);
ts_scale_3!(ttut1, ttut1_batch, tt1, tt2, dt, ParallelHint::Light);
ts_scale_3!(ut1tai, ut1tai_batch, ut11, ut12, dta, ParallelHint::Light);
ts_scale_3!(ut1tt, ut1tt_batch, ut11, ut12, dt, ParallelHint::Light);
ts_scale_3!(
    ut1utc,
    ut1utc_batch,
    ut11,
    ut12,
    dut1,
    ParallelHint::Default
);
ts_scale_2!(utctai, utctai_batch, utc1, utc2, ParallelHint::Default);
ts_scale_3!(
    utcut1,
    utcut1_batch,
    utc1,
    utc2,
    dut1,
    ParallelHint::Default
);

pub fn register_ts(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(d2dtf, m)?)?;
    m.add_function(wrap_pyfunction!(dat, m)?)?;
    m.add_function(wrap_pyfunction!(dtdb, m)?)?;
    m.add_function(wrap_pyfunction!(dtdb_batch, m)?)?;
    m.add_function(wrap_pyfunction!(dtf2d, m)?)?;
    m.add_function(wrap_pyfunction!(taitt, m)?)?;
    m.add_function(wrap_pyfunction!(taitt_batch, m)?)?;
    m.add_function(wrap_pyfunction!(taiut1, m)?)?;
    m.add_function(wrap_pyfunction!(taiut1_batch, m)?)?;
    m.add_function(wrap_pyfunction!(taiutc, m)?)?;
    m.add_function(wrap_pyfunction!(taiutc_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tcbtdb, m)?)?;
    m.add_function(wrap_pyfunction!(tcbtdb_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tcgtt, m)?)?;
    m.add_function(wrap_pyfunction!(tcgtt_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tdbtcb, m)?)?;
    m.add_function(wrap_pyfunction!(tdbtcb_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tdbtt, m)?)?;
    m.add_function(wrap_pyfunction!(tdbtt_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tttai, m)?)?;
    m.add_function(wrap_pyfunction!(tttai_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tttcg, m)?)?;
    m.add_function(wrap_pyfunction!(tttcg_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tttdb, m)?)?;
    m.add_function(wrap_pyfunction!(tttdb_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ttut1, m)?)?;
    m.add_function(wrap_pyfunction!(ttut1_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ut1tai, m)?)?;
    m.add_function(wrap_pyfunction!(ut1tai_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ut1tt, m)?)?;
    m.add_function(wrap_pyfunction!(ut1tt_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ut1utc, m)?)?;
    m.add_function(wrap_pyfunction!(ut1utc_batch, m)?)?;
    m.add_function(wrap_pyfunction!(utctai, m)?)?;
    m.add_function(wrap_pyfunction!(utctai_batch, m)?)?;
    m.add_function(wrap_pyfunction!(utcut1, m)?)?;
    m.add_function(wrap_pyfunction!(utcut1_batch, m)?)?;
    Ok(())
}
