use pyo3::prelude::*;

mod astro;
mod batch;
mod cal;
mod consts;
mod coords;
mod eph;
mod error;
mod erst;
mod fundargs;
mod pnp;
mod projection;
mod star;
mod ts;
mod types;
mod vm;

#[pymodule]
mod _sofars {
    use super::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("StatusError", py.get_type::<error::StatusError>())?;
        m.add_class::<types::Astrom>()?;
        m.add_class::<types::LdBody>()?;

        let consts_mod = PyModule::new(py, "sofars._sofars.consts")?;
        consts::register_consts(&consts_mod)?;
        m.add_submodule(&consts_mod)?;

        let ts_mod = PyModule::new(py, "sofars._sofars.ts")?;
        ts::register_ts(&ts_mod)?;
        m.add_submodule(&ts_mod)?;

        let astro_mod = PyModule::new(py, "sofars._sofars.astro")?;
        astro::register_astro(&astro_mod)?;
        m.add_submodule(&astro_mod)?;

        let cal_mod = PyModule::new(py, "sofars._sofars.cal")?;
        cal::register_cal(&cal_mod)?;
        m.add_submodule(&cal_mod)?;

        let coords_mod = PyModule::new(py, "sofars._sofars.coords")?;
        coords::register_coords(&coords_mod)?;
        m.add_submodule(&coords_mod)?;

        let eph_mod = PyModule::new(py, "sofars._sofars.eph")?;
        eph::register_eph(&eph_mod)?;
        m.add_submodule(&eph_mod)?;

        let erst_mod = PyModule::new(py, "sofars._sofars.erst")?;
        erst::register_erst(&erst_mod)?;
        m.add_submodule(&erst_mod)?;

        let fundargs_mod = PyModule::new(py, "sofars._sofars.fundargs")?;
        fundargs::register_fundargs(&fundargs_mod)?;
        m.add_submodule(&fundargs_mod)?;

        let pnp_mod = PyModule::new(py, "sofars._sofars.pnp")?;
        pnp::register_pnp(&pnp_mod)?;
        m.add_submodule(&pnp_mod)?;

        let projection_mod = PyModule::new(py, "sofars._sofars.projection")?;
        projection::register_projection(&projection_mod)?;
        m.add_submodule(&projection_mod)?;

        let star_mod = PyModule::new(py, "sofars._sofars.star")?;
        star::register_star(&star_mod)?;
        m.add_submodule(&star_mod)?;

        let vm_mod = PyModule::new(py, "sofars._sofars.vm")?;
        vm::register_vm(&vm_mod)?;
        m.add_submodule(&vm_mod)?;

        Ok(())
    }
}
