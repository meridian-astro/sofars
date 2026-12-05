use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

create_exception!(
    sofars._sofars,
    StatusError,
    PyValueError,
    "Error status returned by an underlying sofars routine."
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnError {
    Raise,
    Nan,
}

impl OnError {
    pub fn parse(s: &str) -> PyResult<Self> {
        match s {
            "raise" => Ok(Self::Raise),
            "nan" => Ok(Self::Nan),
            _ => Err(PyValueError::new_err(format!(
                "invalid on_error={s:?}; expected 'raise' or 'nan'"
            ))),
        }
    }
}

pub fn status_err(py: Python<'_>, func: &str, code: i32, index: Option<usize>) -> PyErr {
    let msg = match index {
        Some(i) => format!("{func} failed at index {i} with status code {code}"),
        None => format!("{func} failed with status code {code}"),
    };
    let err = StatusError::new_err(msg);
    let exc = err.value(py);
    let _ = exc.setattr("code", code);
    let _ = exc.setattr("index", index);
    err
}

/// Deterministic error collector for parallel batch operations.
///
/// Tracks the smallest failing element index across Rayon worker threads so
/// that errors always report the earliest bad row regardless of thread scheduling.
pub struct FirstError {
    min_idx: AtomicUsize,
    detail: Mutex<Option<(usize, i32)>>,
}

impl FirstError {
    pub fn new() -> Self {
        Self {
            min_idx: AtomicUsize::new(usize::MAX),
            detail: Mutex::new(None),
        }
    }

    #[inline(always)]
    pub fn should_skip(&self, idx: usize) -> bool {
        idx > self.min_idx.load(Ordering::Relaxed)
    }

    #[cold]
    pub fn record(&self, idx: usize, code: i32) {
        let prev = self.min_idx.fetch_min(idx, Ordering::AcqRel);
        if idx < prev {
            if let Ok(mut guard) = self.detail.lock() {
                match *guard {
                    Some((cur_idx, _)) if cur_idx <= idx => {}
                    _ => *guard = Some((idx, code)),
                }
            }
        }
    }

    pub fn into_result(self) -> Result<(), (usize, i32)> {
        match self.detail.into_inner() {
            Ok(Some(pair)) => Err(pair),
            Ok(None) => Ok(()),
            Err(poisoned) => match poisoned.into_inner() {
                Some(pair) => Err(pair),
                None => Ok(()),
            },
        }
    }
}

/// Guards calls that internally invoke `sofars::eph::epv00(...).unwrap()`.
///
/// `epv00` returns `None` outside |t| <= 100 Julian years of J2000.0 or on NaN,
/// which would panic inside `apcg13`/`apci13`/`apco13`/`apcs13`.
#[inline]
pub fn check_epv00_range(date1: f64, date2: f64) -> Result<(), i32> {
    if !date1.is_finite() || !date2.is_finite() {
        return Err(-1);
    }
    let t = ((date1 - sofars::consts::DJ00) + date2) / sofars::consts::DJY;
    if !t.is_finite() || t.abs() > 100.0 {
        return Err(-1);
    }
    Ok(())
}

/// Guards UTC-based `*13` routines (`apco13`, `atco13`, `atoc13`) against
/// `NaN` or dates whose TT falls outside `epv00`'s J1900.0–J2100.0 domain.
#[inline]
pub fn check_utc_epv00_range(utc1: f64, utc2: f64) -> Result<(), i32> {
    if !utc1.is_finite() || !utc2.is_finite() {
        return Err(-1);
    }
    let (tai1, tai2) = sofars::ts::utctai(utc1, utc2)?;
    let (tt1, tt2) = sofars::ts::taitt(tai1, tai2)?;
    check_epv00_range(tt1, tt2)
}

/// Guards UTC-based `*13` routines that do not call `epv00` (`apio13`,
/// `atio13`, `atoi13`) against `NaN`/`Inf` dates (since `jd2cal` does not reject NaN).
#[inline]
pub fn check_utc_finite(utc1: f64, utc2: f64) -> Result<(), i32> {
    if !utc1.is_finite() || !utc2.is_finite() {
        return Err(-1);
    }
    Ok(())
}

/// Guards calendar routines (`jd2cal`, `jdcalf`) against `NaN`/`Inf` dates
/// since IEEE NaN comparisons evaluate false in `dj < DJMIN || dj > DJMAX`.
#[inline]
pub fn check_jd_finite(dj1: f64, dj2: f64) -> Result<(), i32> {
    if !dj1.is_finite() || !dj2.is_finite() {
        return Err(-1);
    }
    Ok(())
}

/// Guards `star::fk52h` and `star::h2fk5` against non-finite inputs or extreme
/// parallax (`px > 1e150`, where `r = DR2AS / px` underflows toward zero and
/// `pvstar` returns `Err(-2)`, causing `.unwrap()` inside `sofars::star` to panic).
#[inline]
pub fn check_fk5_hip_inputs(r: f64, d: f64, dr: f64, dd: f64, px: f64, rv: f64) -> Result<(), i32> {
    if !r.is_finite()
        || !d.is_finite()
        || !dr.is_finite()
        || !dd.is_finite()
        || !px.is_finite()
        || !rv.is_finite()
        || px > 1e150
    {
        return Err(-1);
    }
    Ok(())
}
