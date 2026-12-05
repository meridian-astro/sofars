use numpy::ndarray::Array3;
use numpy::{
    IntoPyArray, PyArray1, PyArray3, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;
use rayon::prelude::*;

use crate::error::{FirstError, OnError, status_err};

/// Workload classification controlling parallel dispatch threshold and Rayon chunk size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelHint {
    /// Non-hoisted `*13` routines (~165 us/elem): multi-core pays off even at small `N`.
    Heavy,
    /// Standard trig/astrometry & calendar-table time-scale routines (~150-300 ns/elem).
    Default,
    /// Pure-arithmetic time-scale conversions (~5-15 ns/elem): memory-bound, requires larger `N`.
    Light,
}

impl ParallelHint {
    #[inline(always)]
    pub const fn threshold(self) -> usize {
        match self {
            Self::Heavy => 64,
            Self::Default => 4_096,
            Self::Light => 65_536,
        }
    }

    #[inline(always)]
    pub const fn chunk_size(self) -> usize {
        match self {
            Self::Heavy => 16,
            Self::Default => 1_024,
            Self::Light => 8_192,
        }
    }
}

pub enum ParsedArg<'py> {
    Scalar(f64),
    Array(PyReadonlyArray1<'py, f64>),
}

pub enum ContiguousArg<'a> {
    Scalar(f64),
    Borrowed(&'a [f64]),
    Owned(Vec<f64>),
}

#[derive(Clone, Copy)]
pub enum BatchInput<'a> {
    Scalar(f64),
    Slice(&'a [f64]),
}

impl<'a> BatchInput<'a> {
    #[inline(always)]
    pub fn get(&self, i: usize) -> f64 {
        match *self {
            Self::Scalar(v) => v,
            Self::Slice(s) => s[i],
        }
    }

    #[inline(always)]
    pub fn is_scalar(&self) -> bool {
        matches!(self, Self::Scalar(_))
    }
}

impl<'py> ParsedArg<'py> {
    pub fn to_contiguous<'a>(&'a self) -> ContiguousArg<'a> {
        match self {
            Self::Scalar(v) => ContiguousArg::Scalar(*v),
            Self::Array(arr) => match arr.as_slice() {
                Ok(slice) => ContiguousArg::Borrowed(slice),
                Err(_) => ContiguousArg::Owned(arr.as_array().iter().copied().collect()),
            },
        }
    }
}

impl<'a> ContiguousArg<'a> {
    #[inline]
    pub fn as_input(&'a self) -> BatchInput<'a> {
        match self {
            Self::Scalar(v) => BatchInput::Scalar(*v),
            Self::Borrowed(s) => BatchInput::Slice(s),
            Self::Owned(v) => BatchInput::Slice(v.as_slice()),
        }
    }
}

pub fn parse_batch_arg<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<ParsedArg<'py>> {
    if obj.is_instance_of::<PyUntypedArray>() {
        let untyped = obj.cast::<PyUntypedArray>()?;
        let ndim = untyped.ndim();
        if ndim != 1 {
            return Err(PyValueError::new_err(format!(
                "{name} must be a 1D float64 array, got {ndim}D"
            )));
        }
        let arr = obj
            .extract::<PyReadonlyArray1<'py, f64>>()
            .map_err(|_| PyTypeError::new_err(format!("{name} must have dtype float64")))?;
        return Ok(ParsedArg::Array(arr));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D float64 array or float scalar, got bool"
        )));
    }
    let val = obj.extract::<f64>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1D float64 array or float scalar"))
    })?;
    Ok(ParsedArg::Scalar(val))
}

pub fn resolve_batch_len(args: &[(&str, &ParsedArg<'_>)]) -> PyResult<usize> {
    let mut expected: Option<(&str, usize)> = None;
    for &(name, arg) in args {
        if let ParsedArg::Array(arr) = arg {
            let len = arr.len();
            match expected {
                None => expected = Some((name, len)),
                Some((prev_name, prev_len)) if prev_len != len => {
                    return Err(PyValueError::new_err(format!(
                        "batch array length mismatch: {prev_name} has length {prev_len}, {name} has length {len}"
                    )));
                }
                _ => {}
            }
        }
    }
    match expected {
        Some((_, len)) => Ok(len),
        None => Err(PyTypeError::new_err(
            "at least one argument must be a 1D float64 numpy.ndarray; use the scalar function for scalar-only calls",
        )),
    }
}

#[inline]
fn use_parallel(parallel: bool, n: usize, hint: ParallelHint) -> bool {
    parallel && n >= hint.threshold()
}

#[inline]
pub fn nan_array<'py>(py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, vec![f64::NAN; n])
}

pub fn run_batch_1<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Bound<'py, PyArray1<f64>>
where
    F: Fn(usize) -> f64 + Sync,
{
    if n == 0 {
        return PyArray1::from_vec(py, Vec::new());
    }
    let mut o0 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk).enumerate().for_each(|(cidx, c0)| {
                let base = cidx * chunk;
                for (j, slot) in c0.iter_mut().enumerate() {
                    *slot = f(base + j);
                }
            });
        } else {
            for (i, slot) in o0.iter_mut().enumerate() {
                *slot = f(i);
            }
        }
    });
    PyArray1::from_vec(py, o0)
}

pub type Out2<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
pub type Out3<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);
pub type Out5<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);
pub type Out6<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

pub fn run_batch_2<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Out2<'py>
where
    F: Fn(usize) -> (f64, f64) + Sync,
{
    if n == 0 {
        return (
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        );
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk)
                .zip(o1.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(cidx, (c0, c1))| {
                    let base = cidx * chunk;
                    for j in 0..c0.len() {
                        let (v0, v1) = f(base + j);
                        c0[j] = v0;
                        c1[j] = v1;
                    }
                });
        } else {
            for i in 0..n {
                let (v0, v1) = f(i);
                o0[i] = v0;
                o1[i] = v1;
            }
        }
    });
    (PyArray1::from_vec(py, o0), PyArray1::from_vec(py, o1))
}

pub fn run_batch_5<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Out5<'py>
where
    F: Fn(usize) -> (f64, f64, f64, f64, f64) + Sync,
{
    if n == 0 {
        return (
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        );
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let mut o3 = vec![0.0_f64; n];
    let mut o4 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk)
                .zip(o1.par_chunks_mut(chunk))
                .zip(o2.par_chunks_mut(chunk))
                .zip(o3.par_chunks_mut(chunk))
                .zip(o4.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(cidx, ((((c0, c1), c2), c3), c4))| {
                    let base = cidx * chunk;
                    for j in 0..c0.len() {
                        let (v0, v1, v2, v3, v4) = f(base + j);
                        c0[j] = v0;
                        c1[j] = v1;
                        c2[j] = v2;
                        c3[j] = v3;
                        c4[j] = v4;
                    }
                });
        } else {
            for i in 0..n {
                let (v0, v1, v2, v3, v4) = f(i);
                o0[i] = v0;
                o1[i] = v1;
                o2[i] = v2;
                o3[i] = v3;
                o4[i] = v4;
            }
        }
    });
    (
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
        PyArray1::from_vec(py, o3),
        PyArray1::from_vec(py, o4),
    )
}

pub fn run_fallible_batch_2<'py, F>(
    py: Python<'py>,
    func_name: &str,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    on_error: OnError,
    f: F,
) -> PyResult<Out2<'py>>
where
    F: Fn(usize) -> Result<(f64, f64), i32> + Sync,
{
    if n == 0 {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    let err = py.detach(|| -> Result<(), (usize, i32)> {
        match on_error {
            OnError::Raise => {
                if use_parallel(parallel, n, hint) {
                    let first_err = FirstError::new();
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, (c0, c1))| {
                            let base = cidx * chunk;
                            if first_err.should_skip(base) {
                                return;
                            }
                            for j in 0..c0.len() {
                                let idx = base + j;
                                if first_err.should_skip(idx) {
                                    break;
                                }
                                match f(idx) {
                                    Ok((v0, v1)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                    }
                                    Err(code) => {
                                        first_err.record(idx, code);
                                        break;
                                    }
                                }
                            }
                        });
                    first_err.into_result()
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                            }
                            Err(code) => return Err((i, code)),
                        }
                    }
                    Ok(())
                }
            }
            OnError::Nan => {
                if use_parallel(parallel, n, hint) {
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, (c0, c1))| {
                            let base = cidx * chunk;
                            for j in 0..c0.len() {
                                match f(base + j) {
                                    Ok((v0, v1)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                    }
                                    Err(_) => {
                                        c0[j] = f64::NAN;
                                        c1[j] = f64::NAN;
                                    }
                                }
                            }
                        });
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                            }
                            Err(_) => {
                                o0[i] = f64::NAN;
                                o1[i] = f64::NAN;
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    });
    if let Err((idx, code)) = err {
        return Err(status_err(py, func_name, code, Some(idx)));
    }
    Ok((PyArray1::from_vec(py, o0), PyArray1::from_vec(py, o1)))
}

pub fn run_fallible_batch_3<'py, F>(
    py: Python<'py>,
    func_name: &str,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    on_error: OnError,
    f: F,
) -> PyResult<Out3<'py>>
where
    F: Fn(usize) -> Result<(f64, f64, f64), i32> + Sync,
{
    if n == 0 {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    let err = py.detach(|| -> Result<(), (usize, i32)> {
        match on_error {
            OnError::Raise => {
                if use_parallel(parallel, n, hint) {
                    let first_err = FirstError::new();
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .zip(o2.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, ((c0, c1), c2))| {
                            let base = cidx * chunk;
                            if first_err.should_skip(base) {
                                return;
                            }
                            for j in 0..c0.len() {
                                let idx = base + j;
                                if first_err.should_skip(idx) {
                                    break;
                                }
                                match f(idx) {
                                    Ok((v0, v1, v2)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                        c2[j] = v2;
                                    }
                                    Err(code) => {
                                        first_err.record(idx, code);
                                        break;
                                    }
                                }
                            }
                        });
                    first_err.into_result()
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1, v2)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                                o2[i] = v2;
                            }
                            Err(code) => return Err((i, code)),
                        }
                    }
                    Ok(())
                }
            }
            OnError::Nan => {
                if use_parallel(parallel, n, hint) {
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .zip(o2.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, ((c0, c1), c2))| {
                            let base = cidx * chunk;
                            for j in 0..c0.len() {
                                match f(base + j) {
                                    Ok((v0, v1, v2)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                        c2[j] = v2;
                                    }
                                    Err(_) => {
                                        c0[j] = f64::NAN;
                                        c1[j] = f64::NAN;
                                        c2[j] = f64::NAN;
                                    }
                                }
                            }
                        });
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1, v2)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                                o2[i] = v2;
                            }
                            Err(_) => {
                                o0[i] = f64::NAN;
                                o1[i] = f64::NAN;
                                o2[i] = f64::NAN;
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    });
    if let Err((idx, code)) = err {
        return Err(status_err(py, func_name, code, Some(idx)));
    }
    Ok((
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
    ))
}

pub fn run_fallible_batch_5<'py, F>(
    py: Python<'py>,
    func_name: &str,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    on_error: OnError,
    f: F,
) -> PyResult<Out5<'py>>
where
    F: Fn(usize) -> Result<(f64, f64, f64, f64, f64), i32> + Sync,
{
    if n == 0 {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let mut o3 = vec![0.0_f64; n];
    let mut o4 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    let err = py.detach(|| -> Result<(), (usize, i32)> {
        match on_error {
            OnError::Raise => {
                if use_parallel(parallel, n, hint) {
                    let first_err = FirstError::new();
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .zip(o2.par_chunks_mut(chunk))
                        .zip(o3.par_chunks_mut(chunk))
                        .zip(o4.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, ((((c0, c1), c2), c3), c4))| {
                            let base = cidx * chunk;
                            if first_err.should_skip(base) {
                                return;
                            }
                            for j in 0..c0.len() {
                                let idx = base + j;
                                if first_err.should_skip(idx) {
                                    break;
                                }
                                match f(idx) {
                                    Ok((v0, v1, v2, v3, v4)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                        c2[j] = v2;
                                        c3[j] = v3;
                                        c4[j] = v4;
                                    }
                                    Err(code) => {
                                        first_err.record(idx, code);
                                        break;
                                    }
                                }
                            }
                        });
                    first_err.into_result()
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1, v2, v3, v4)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                                o2[i] = v2;
                                o3[i] = v3;
                                o4[i] = v4;
                            }
                            Err(code) => return Err((i, code)),
                        }
                    }
                    Ok(())
                }
            }
            OnError::Nan => {
                if use_parallel(parallel, n, hint) {
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .zip(o2.par_chunks_mut(chunk))
                        .zip(o3.par_chunks_mut(chunk))
                        .zip(o4.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, ((((c0, c1), c2), c3), c4))| {
                            let base = cidx * chunk;
                            for j in 0..c0.len() {
                                match f(base + j) {
                                    Ok((v0, v1, v2, v3, v4)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                        c2[j] = v2;
                                        c3[j] = v3;
                                        c4[j] = v4;
                                    }
                                    Err(_) => {
                                        c0[j] = f64::NAN;
                                        c1[j] = f64::NAN;
                                        c2[j] = f64::NAN;
                                        c3[j] = f64::NAN;
                                        c4[j] = f64::NAN;
                                    }
                                }
                            }
                        });
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1, v2, v3, v4)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                                o2[i] = v2;
                                o3[i] = v3;
                                o4[i] = v4;
                            }
                            Err(_) => {
                                o0[i] = f64::NAN;
                                o1[i] = f64::NAN;
                                o2[i] = f64::NAN;
                                o3[i] = f64::NAN;
                                o4[i] = f64::NAN;
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    });
    if let Err((idx, code)) = err {
        return Err(status_err(py, func_name, code, Some(idx)));
    }
    Ok((
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
        PyArray1::from_vec(py, o3),
        PyArray1::from_vec(py, o4),
    ))
}

pub fn run_fallible_batch_6<'py, F>(
    py: Python<'py>,
    func_name: &str,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    on_error: OnError,
    f: F,
) -> PyResult<Out6<'py>>
where
    F: Fn(usize) -> Result<(f64, f64, f64, f64, f64, f64), i32> + Sync,
{
    if n == 0 {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let mut o3 = vec![0.0_f64; n];
    let mut o4 = vec![0.0_f64; n];
    let mut o5 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    let err = py.detach(|| -> Result<(), (usize, i32)> {
        match on_error {
            OnError::Raise => {
                if use_parallel(parallel, n, hint) {
                    let first_err = FirstError::new();
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .zip(o2.par_chunks_mut(chunk))
                        .zip(o3.par_chunks_mut(chunk))
                        .zip(o4.par_chunks_mut(chunk))
                        .zip(o5.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, (((((c0, c1), c2), c3), c4), c5))| {
                            let base = cidx * chunk;
                            if first_err.should_skip(base) {
                                return;
                            }
                            for j in 0..c0.len() {
                                let idx = base + j;
                                if first_err.should_skip(idx) {
                                    break;
                                }
                                match f(idx) {
                                    Ok((v0, v1, v2, v3, v4, v5)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                        c2[j] = v2;
                                        c3[j] = v3;
                                        c4[j] = v4;
                                        c5[j] = v5;
                                    }
                                    Err(code) => {
                                        first_err.record(idx, code);
                                        break;
                                    }
                                }
                            }
                        });
                    first_err.into_result()
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1, v2, v3, v4, v5)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                                o2[i] = v2;
                                o3[i] = v3;
                                o4[i] = v4;
                                o5[i] = v5;
                            }
                            Err(code) => return Err((i, code)),
                        }
                    }
                    Ok(())
                }
            }
            OnError::Nan => {
                if use_parallel(parallel, n, hint) {
                    o0.par_chunks_mut(chunk)
                        .zip(o1.par_chunks_mut(chunk))
                        .zip(o2.par_chunks_mut(chunk))
                        .zip(o3.par_chunks_mut(chunk))
                        .zip(o4.par_chunks_mut(chunk))
                        .zip(o5.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, (((((c0, c1), c2), c3), c4), c5))| {
                            let base = cidx * chunk;
                            for j in 0..c0.len() {
                                match f(base + j) {
                                    Ok((v0, v1, v2, v3, v4, v5)) => {
                                        c0[j] = v0;
                                        c1[j] = v1;
                                        c2[j] = v2;
                                        c3[j] = v3;
                                        c4[j] = v4;
                                        c5[j] = v5;
                                    }
                                    Err(_) => {
                                        c0[j] = f64::NAN;
                                        c1[j] = f64::NAN;
                                        c2[j] = f64::NAN;
                                        c3[j] = f64::NAN;
                                        c4[j] = f64::NAN;
                                        c5[j] = f64::NAN;
                                    }
                                }
                            }
                        });
                } else {
                    for i in 0..n {
                        match f(i) {
                            Ok((v0, v1, v2, v3, v4, v5)) => {
                                o0[i] = v0;
                                o1[i] = v1;
                                o2[i] = v2;
                                o3[i] = v3;
                                o4[i] = v4;
                                o5[i] = v5;
                            }
                            Err(_) => {
                                o0[i] = f64::NAN;
                                o1[i] = f64::NAN;
                                o2[i] = f64::NAN;
                                o3[i] = f64::NAN;
                                o4[i] = f64::NAN;
                                o5[i] = f64::NAN;
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    });
    if let Err((idx, code)) = err {
        return Err(status_err(py, func_name, code, Some(idx)));
    }
    Ok((
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
        PyArray1::from_vec(py, o3),
        PyArray1::from_vec(py, o4),
        PyArray1::from_vec(py, o5),
    ))
}

pub type Out4<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);
pub type Out2I32<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
);
pub type Out4I32<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
);
pub type OutMat3<'py> = Bound<'py, PyArray3<f64>>;
pub type OutPv<'py> = Bound<'py, PyArray3<f64>>;
pub type OutPv2<'py> = (Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>);
pub type OutPvI32<'py> = (Bound<'py, PyArray3<f64>>, Bound<'py, PyArray1<i32>>);

#[inline]
pub fn nan_pv_array<'py>(py: Python<'py>, n: usize) -> OutPv<'py> {
    Array3::from_elem((n, 2, 3), f64::NAN).into_pyarray(py)
}

pub fn run_batch_3<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Out3<'py>
where
    F: Fn(usize) -> (f64, f64, f64) + Sync,
{
    if n == 0 {
        return (
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        );
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk)
                .zip(o1.par_chunks_mut(chunk))
                .zip(o2.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(cidx, ((c0, c1), c2))| {
                    let base = cidx * chunk;
                    for j in 0..c0.len() {
                        let (v0, v1, v2) = f(base + j);
                        c0[j] = v0;
                        c1[j] = v1;
                        c2[j] = v2;
                    }
                });
        } else {
            for i in 0..n {
                let (v0, v1, v2) = f(i);
                o0[i] = v0;
                o1[i] = v1;
                o2[i] = v2;
            }
        }
    });
    (
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
    )
}

pub fn run_batch_4<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Out4<'py>
where
    F: Fn(usize) -> (f64, f64, f64, f64) + Sync,
{
    if n == 0 {
        return (
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        );
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let mut o3 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk)
                .zip(o1.par_chunks_mut(chunk))
                .zip(o2.par_chunks_mut(chunk))
                .zip(o3.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(cidx, (((c0, c1), c2), c3))| {
                    let base = cidx * chunk;
                    for j in 0..c0.len() {
                        let (v0, v1, v2, v3) = f(base + j);
                        c0[j] = v0;
                        c1[j] = v1;
                        c2[j] = v2;
                        c3[j] = v3;
                    }
                });
        } else {
            for i in 0..n {
                let (v0, v1, v2, v3) = f(i);
                o0[i] = v0;
                o1[i] = v1;
                o2[i] = v2;
                o3[i] = v3;
            }
        }
    });
    (
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
        PyArray1::from_vec(py, o3),
    )
}

pub fn run_batch_6<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Out6<'py>
where
    F: Fn(usize) -> (f64, f64, f64, f64, f64, f64) + Sync,
{
    if n == 0 {
        return (
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        );
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let mut o3 = vec![0.0_f64; n];
    let mut o4 = vec![0.0_f64; n];
    let mut o5 = vec![0.0_f64; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk)
                .zip(o1.par_chunks_mut(chunk))
                .zip(o2.par_chunks_mut(chunk))
                .zip(o3.par_chunks_mut(chunk))
                .zip(o4.par_chunks_mut(chunk))
                .zip(o5.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(cidx, (((((c0, c1), c2), c3), c4), c5))| {
                    let base = cidx * chunk;
                    for j in 0..c0.len() {
                        let (v0, v1, v2, v3, v4, v5) = f(base + j);
                        c0[j] = v0;
                        c1[j] = v1;
                        c2[j] = v2;
                        c3[j] = v3;
                        c4[j] = v4;
                        c5[j] = v5;
                    }
                });
        } else {
            for i in 0..n {
                let (v0, v1, v2, v3, v4, v5) = f(i);
                o0[i] = v0;
                o1[i] = v1;
                o2[i] = v2;
                o3[i] = v3;
                o4[i] = v4;
                o5[i] = v5;
            }
        }
    });
    (
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
        PyArray1::from_vec(py, o3),
        PyArray1::from_vec(py, o4),
        PyArray1::from_vec(py, o5),
    )
}

pub fn run_batch_2_i32<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Out2I32<'py>
where
    F: Fn(usize) -> (f64, f64, i32) + Sync,
{
    if n == 0 {
        return (
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        );
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut st = vec![0_i32; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk)
                .zip(o1.par_chunks_mut(chunk))
                .zip(st.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(cidx, ((c0, c1), cs))| {
                    let base = cidx * chunk;
                    for j in 0..c0.len() {
                        let (v0, v1, s) = f(base + j);
                        c0[j] = v0;
                        c1[j] = v1;
                        cs[j] = s;
                    }
                });
        } else {
            for i in 0..n {
                let (v0, v1, s) = f(i);
                o0[i] = v0;
                o1[i] = v1;
                st[i] = s;
            }
        }
    });
    (
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, st),
    )
}

pub fn run_batch_4_i32<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> Out4I32<'py>
where
    F: Fn(usize) -> (f64, f64, f64, f64, i32) + Sync,
{
    if n == 0 {
        return (
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        );
    }
    let mut o0 = vec![0.0_f64; n];
    let mut o1 = vec![0.0_f64; n];
    let mut o2 = vec![0.0_f64; n];
    let mut o3 = vec![0.0_f64; n];
    let mut st = vec![0_i32; n];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            o0.par_chunks_mut(chunk)
                .zip(o1.par_chunks_mut(chunk))
                .zip(o2.par_chunks_mut(chunk))
                .zip(o3.par_chunks_mut(chunk))
                .zip(st.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(cidx, ((((c0, c1), c2), c3), cs))| {
                    let base = cidx * chunk;
                    for j in 0..c0.len() {
                        let (v0, v1, v2, v3, s) = f(base + j);
                        c0[j] = v0;
                        c1[j] = v1;
                        c2[j] = v2;
                        c3[j] = v3;
                        cs[j] = s;
                    }
                });
        } else {
            for i in 0..n {
                let (v0, v1, v2, v3, s) = f(i);
                o0[i] = v0;
                o1[i] = v1;
                o2[i] = v2;
                o3[i] = v3;
                st[i] = s;
            }
        }
    });
    (
        PyArray1::from_vec(py, o0),
        PyArray1::from_vec(py, o1),
        PyArray1::from_vec(py, o2),
        PyArray1::from_vec(py, o3),
        PyArray1::from_vec(py, st),
    )
}

#[inline(always)]
fn write_mat3(dst: &mut [f64], m: &[[f64; 3]; 3]) {
    dst[0] = m[0][0];
    dst[1] = m[0][1];
    dst[2] = m[0][2];
    dst[3] = m[1][0];
    dst[4] = m[1][1];
    dst[5] = m[1][2];
    dst[6] = m[2][0];
    dst[7] = m[2][1];
    dst[8] = m[2][2];
}

#[inline(always)]
fn write_pv(dst: &mut [f64], pv: &[[f64; 3]; 2]) {
    dst[0] = pv[0][0];
    dst[1] = pv[0][1];
    dst[2] = pv[0][2];
    dst[3] = pv[1][0];
    dst[4] = pv[1][1];
    dst[5] = pv[1][2];
}

pub fn run_batch_mat3<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> OutMat3<'py>
where
    F: Fn(usize) -> [[f64; 3]; 3] + Sync,
{
    if n == 0 {
        return Array3::from_shape_vec((0, 3, 3), Vec::new())
            .expect("valid empty mat3 buffer")
            .into_pyarray(py);
    }
    let mut buf = vec![0.0_f64; n * 9];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            buf.par_chunks_mut(chunk * 9)
                .enumerate()
                .for_each(|(cidx, cbuf)| {
                    let base = cidx * chunk;
                    for (j, slot) in cbuf.chunks_exact_mut(9).enumerate() {
                        let m = f(base + j);
                        write_mat3(slot, &m);
                    }
                });
        } else {
            for (i, slot) in buf.chunks_exact_mut(9).enumerate() {
                let m = f(i);
                write_mat3(slot, &m);
            }
        }
    });
    Array3::from_shape_vec((n, 3, 3), buf)
        .expect("valid mat3 buffer")
        .into_pyarray(py)
}

pub fn run_batch_pv<'py, F>(
    py: Python<'py>,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    f: F,
) -> OutPv<'py>
where
    F: Fn(usize) -> [[f64; 3]; 2] + Sync,
{
    if n == 0 {
        return Array3::from_shape_vec((0, 2, 3), Vec::new())
            .expect("valid empty pv buffer")
            .into_pyarray(py);
    }
    let mut buf = vec![0.0_f64; n * 6];
    let chunk = hint.chunk_size();
    py.detach(|| {
        if use_parallel(parallel, n, hint) {
            buf.par_chunks_mut(chunk * 6)
                .enumerate()
                .for_each(|(cidx, cbuf)| {
                    let base = cidx * chunk;
                    for (j, slot) in cbuf.chunks_exact_mut(6).enumerate() {
                        let pv = f(base + j);
                        write_pv(slot, &pv);
                    }
                });
        } else {
            for (i, slot) in buf.chunks_exact_mut(6).enumerate() {
                let pv = f(i);
                write_pv(slot, &pv);
            }
        }
    });
    Array3::from_shape_vec((n, 2, 3), buf)
        .expect("valid pv buffer")
        .into_pyarray(py)
}

pub fn run_fallible_batch_pv2<'py, F>(
    py: Python<'py>,
    func_name: &str,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    on_error: OnError,
    f: F,
) -> PyResult<OutPv2<'py>>
where
    F: Fn(usize) -> Result<([[f64; 3]; 2], [[f64; 3]; 2]), i32> + Sync,
{
    if n == 0 {
        return Ok((
            Array3::from_shape_vec((0, 2, 3), Vec::new())
                .expect("valid empty pv buffer")
                .into_pyarray(py),
            Array3::from_shape_vec((0, 2, 3), Vec::new())
                .expect("valid empty pv buffer")
                .into_pyarray(py),
        ));
    }
    let mut b0 = vec![0.0_f64; n * 6];
    let mut b1 = vec![0.0_f64; n * 6];
    let chunk = hint.chunk_size();
    let err = py.detach(|| -> Result<(), (usize, i32)> {
        match on_error {
            OnError::Raise => {
                if use_parallel(parallel, n, hint) {
                    let first_err = FirstError::new();
                    b0.par_chunks_mut(chunk * 6)
                        .zip(b1.par_chunks_mut(chunk * 6))
                        .enumerate()
                        .for_each(|(cidx, (c0, c1))| {
                            let base = cidx * chunk;
                            if first_err.should_skip(base) {
                                return;
                            }
                            for (j, (s0, s1)) in c0
                                .chunks_exact_mut(6)
                                .zip(c1.chunks_exact_mut(6))
                                .enumerate()
                            {
                                let idx = base + j;
                                if first_err.should_skip(idx) {
                                    break;
                                }
                                match f(idx) {
                                    Ok((pv0, pv1)) => {
                                        write_pv(s0, &pv0);
                                        write_pv(s1, &pv1);
                                    }
                                    Err(code) => {
                                        first_err.record(idx, code);
                                        break;
                                    }
                                }
                            }
                        });
                    first_err.into_result()
                } else {
                    for (i, (s0, s1)) in b0
                        .chunks_exact_mut(6)
                        .zip(b1.chunks_exact_mut(6))
                        .enumerate()
                    {
                        match f(i) {
                            Ok((pv0, pv1)) => {
                                write_pv(s0, &pv0);
                                write_pv(s1, &pv1);
                            }
                            Err(code) => return Err((i, code)),
                        }
                    }
                    Ok(())
                }
            }
            OnError::Nan => {
                if use_parallel(parallel, n, hint) {
                    b0.par_chunks_mut(chunk * 6)
                        .zip(b1.par_chunks_mut(chunk * 6))
                        .enumerate()
                        .for_each(|(cidx, (c0, c1))| {
                            let base = cidx * chunk;
                            for (j, (s0, s1)) in c0
                                .chunks_exact_mut(6)
                                .zip(c1.chunks_exact_mut(6))
                                .enumerate()
                            {
                                match f(base + j) {
                                    Ok((pv0, pv1)) => {
                                        write_pv(s0, &pv0);
                                        write_pv(s1, &pv1);
                                    }
                                    Err(_) => {
                                        s0.fill(f64::NAN);
                                        s1.fill(f64::NAN);
                                    }
                                }
                            }
                        });
                } else {
                    for (i, (s0, s1)) in b0
                        .chunks_exact_mut(6)
                        .zip(b1.chunks_exact_mut(6))
                        .enumerate()
                    {
                        match f(i) {
                            Ok((pv0, pv1)) => {
                                write_pv(s0, &pv0);
                                write_pv(s1, &pv1);
                            }
                            Err(_) => {
                                s0.fill(f64::NAN);
                                s1.fill(f64::NAN);
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    });
    if let Err((idx, code)) = err {
        return Err(status_err(py, func_name, code, Some(idx)));
    }
    Ok((
        Array3::from_shape_vec((n, 2, 3), b0)
            .expect("valid pv buffer")
            .into_pyarray(py),
        Array3::from_shape_vec((n, 2, 3), b1)
            .expect("valid pv buffer")
            .into_pyarray(py),
    ))
}

pub fn run_fallible_batch_pv_i32<'py, F>(
    py: Python<'py>,
    func_name: &str,
    n: usize,
    parallel: bool,
    hint: ParallelHint,
    on_error: OnError,
    f: F,
) -> PyResult<OutPvI32<'py>>
where
    F: Fn(usize) -> Result<([[f64; 3]; 2], i32), i32> + Sync,
{
    if n == 0 {
        return Ok((
            Array3::from_shape_vec((0, 2, 3), Vec::new())
                .expect("valid empty pv buffer")
                .into_pyarray(py),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let mut buf = vec![0.0_f64; n * 6];
    let mut st = vec![0_i32; n];
    let chunk = hint.chunk_size();
    let err = py.detach(|| -> Result<(), (usize, i32)> {
        match on_error {
            OnError::Raise => {
                if use_parallel(parallel, n, hint) {
                    let first_err = FirstError::new();
                    buf.par_chunks_mut(chunk * 6)
                        .zip(st.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, (cbuf, cst))| {
                            let base = cidx * chunk;
                            if first_err.should_skip(base) {
                                return;
                            }
                            for (j, (slot, s_slot)) in
                                cbuf.chunks_exact_mut(6).zip(cst.iter_mut()).enumerate()
                            {
                                let idx = base + j;
                                if first_err.should_skip(idx) {
                                    break;
                                }
                                match f(idx) {
                                    Ok((pv, code)) => {
                                        write_pv(slot, &pv);
                                        *s_slot = code;
                                    }
                                    Err(code) => {
                                        first_err.record(idx, code);
                                        break;
                                    }
                                }
                            }
                        });
                    first_err.into_result()
                } else {
                    for (i, (slot, s_slot)) in
                        buf.chunks_exact_mut(6).zip(st.iter_mut()).enumerate()
                    {
                        match f(i) {
                            Ok((pv, code)) => {
                                write_pv(slot, &pv);
                                *s_slot = code;
                            }
                            Err(code) => return Err((i, code)),
                        }
                    }
                    Ok(())
                }
            }
            OnError::Nan => {
                if use_parallel(parallel, n, hint) {
                    buf.par_chunks_mut(chunk * 6)
                        .zip(st.par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(cidx, (cbuf, cst))| {
                            let base = cidx * chunk;
                            for (j, (slot, s_slot)) in
                                cbuf.chunks_exact_mut(6).zip(cst.iter_mut()).enumerate()
                            {
                                match f(base + j) {
                                    Ok((pv, code)) => {
                                        write_pv(slot, &pv);
                                        *s_slot = code;
                                    }
                                    Err(code) => {
                                        slot.fill(f64::NAN);
                                        *s_slot = code;
                                    }
                                }
                            }
                        });
                } else {
                    for (i, (slot, s_slot)) in
                        buf.chunks_exact_mut(6).zip(st.iter_mut()).enumerate()
                    {
                        match f(i) {
                            Ok((pv, code)) => {
                                write_pv(slot, &pv);
                                *s_slot = code;
                            }
                            Err(code) => {
                                slot.fill(f64::NAN);
                                *s_slot = code;
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    });
    if let Err((idx, code)) = err {
        return Err(status_err(py, func_name, code, Some(idx)));
    }
    Ok((
        Array3::from_shape_vec((n, 2, 3), buf)
            .expect("valid pv buffer")
            .into_pyarray(py),
        PyArray1::from_vec(py, st),
    ))
}
