use numpy::ndarray::arr2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use sofars::astro::{IauAstrom, IauLdBody};

#[pyclass(frozen, name = "Astrom", module = "sofars")]
#[derive(Clone, Copy, Debug)]
pub struct Astrom {
    pub(crate) inner: IauAstrom,
}

impl Astrom {
    #[inline]
    pub fn from_inner(inner: IauAstrom) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl Astrom {
    #[getter]
    fn pmt(&self) -> f64 {
        self.inner.pmt
    }

    #[getter]
    fn eb<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.eb)
    }

    #[getter]
    fn eh<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.eh)
    }

    #[getter]
    fn em(&self) -> f64 {
        self.inner.em
    }

    #[getter]
    fn v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.v)
    }

    #[getter]
    fn bm1(&self) -> f64 {
        self.inner.bm1
    }

    #[getter]
    fn bpn<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        arr2(&self.inner.bpn).into_pyarray(py)
    }

    #[getter]
    fn along(&self) -> f64 {
        self.inner.along
    }

    #[getter]
    fn phi(&self) -> f64 {
        self.inner.phi
    }

    #[getter]
    fn xpl(&self) -> f64 {
        self.inner.xpl
    }

    #[getter]
    fn ypl(&self) -> f64 {
        self.inner.ypl
    }

    #[getter]
    fn sphi(&self) -> f64 {
        self.inner.sphi
    }

    #[getter]
    fn cphi(&self) -> f64 {
        self.inner.cphi
    }

    #[getter]
    fn diurab(&self) -> f64 {
        self.inner.diurab
    }

    #[getter]
    fn eral(&self) -> f64 {
        self.inner.eral
    }

    #[getter]
    fn refa(&self) -> f64 {
        self.inner.refa
    }

    #[getter]
    fn refb(&self) -> f64 {
        self.inner.refb
    }

    fn __repr__(&self) -> String {
        format!(
            "Astrom(pmt={:.6}, em={:.6}, eral={:.6}, phi={:.6})",
            self.inner.pmt, self.inner.em, self.inner.eral, self.inner.phi
        )
    }
}

#[pyclass(frozen, name = "LdBody", module = "sofars")]
pub struct LdBody {
    pub(crate) inner: IauLdBody,
}

#[pymethods]
impl LdBody {
    #[new]
    fn new(bm: f64, dl: f64, pv: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pv_arr = extract_pv(pv, "pv")?;
        Ok(Self {
            inner: IauLdBody::new(bm, dl, pv_arr),
        })
    }

    #[getter]
    fn bm(&self) -> f64 {
        self.inner.bm
    }

    #[getter]
    fn dl(&self) -> f64 {
        self.inner.dl
    }

    #[getter]
    fn pv<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        arr2(&self.inner.pv).into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!("LdBody(bm={:.6e}, dl={:.6e})", self.inner.bm, self.inner.dl)
    }
}

pub fn extract_vec3(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 3]> {
    if obj.is_instance_of::<PyUntypedArray>() {
        let untyped = obj.cast::<PyUntypedArray>()?;
        let shape = untyped.shape();
        if shape != [3] {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (3,), got {shape:?}"
            )));
        }
        let arr = obj
            .extract::<PyReadonlyArray1<'_, f64>>()
            .map_err(|_| PyTypeError::new_err(format!("{name} must have dtype float64")))?;
        let view = arr.as_array();
        return Ok([view[0], view[1], view[2]]);
    }
    obj.extract::<[f64; 3]>()
}

pub fn extract_pv(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[[f64; 3]; 2]> {
    if obj.is_instance_of::<PyUntypedArray>() {
        let untyped = obj.cast::<PyUntypedArray>()?;
        let shape = untyped.shape();
        if shape != [2, 3] {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (2, 3), got {shape:?}"
            )));
        }
        let arr = obj
            .extract::<PyReadonlyArray2<'_, f64>>()
            .map_err(|_| PyTypeError::new_err(format!("{name} must have dtype float64")))?;
        let view = arr.as_array();
        return Ok([
            [view[[0, 0]], view[[0, 1]], view[[0, 2]]],
            [view[[1, 0]], view[[1, 1]], view[[1, 2]]],
        ]);
    }
    obj.extract::<[[f64; 3]; 2]>()
}

pub fn extract_mat3(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[[f64; 3]; 3]> {
    if obj.is_instance_of::<PyUntypedArray>() {
        let untyped = obj.cast::<PyUntypedArray>()?;
        let shape = untyped.shape();
        if shape != [3, 3] {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (3, 3), got {shape:?}"
            )));
        }
        let arr = obj
            .extract::<PyReadonlyArray2<'_, f64>>()
            .map_err(|_| PyTypeError::new_err(format!("{name} must have dtype float64")))?;
        let view = arr.as_array();
        return Ok([
            [view[[0, 0]], view[[0, 1]], view[[0, 2]]],
            [view[[1, 0]], view[[1, 1]], view[[1, 2]]],
            [view[[2, 0]], view[[2, 1]], view[[2, 2]]],
        ]);
    }
    obj.extract::<[[f64; 3]; 3]>()
}
