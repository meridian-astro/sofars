use pyo3::prelude::*;
use sofars::consts as c;

pub fn register_consts(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("DPI", c::DPI)?;
    m.add("D2PI", c::D2PI)?;
    m.add("DR2D", c::DR2D)?;
    m.add("DD2R", c::DD2R)?;
    m.add("DR2AS", c::DR2AS)?;
    m.add("DAS2R", c::DAS2R)?;
    m.add("DS2R", c::DS2R)?;
    m.add("TURNAS", c::TURNAS)?;
    m.add("DMAS2R", c::DMAS2R)?;
    m.add("DTY", c::DTY)?;
    m.add("DAYSEC", c::DAYSEC)?;
    m.add("DJY", c::DJY)?;
    m.add("DJC", c::DJC)?;
    m.add("DJM", c::DJM)?;
    m.add("DJ00", c::DJ00)?;
    m.add("DJM0", c::DJM0)?;
    m.add("DJM00", c::DJM00)?;
    m.add("DJM77", c::DJM77)?;
    m.add("TTMTAI", c::TTMTAI)?;
    m.add("DAU", c::DAU)?;
    m.add("CMPS", c::CMPS)?;
    m.add("AULT", c::AULT)?;
    m.add("DC", c::DC)?;
    m.add("ELG", c::ELG)?;
    m.add("ELB", c::ELB)?;
    m.add("TDB0", c::TDB0)?;
    m.add("SRS", c::SRS)?;
    m.add("WGS84", c::WGS84)?;
    m.add("GRS80", c::GRS80)?;
    m.add("WGS72", c::WGS72)?;
    m.add("IYMIN", c::IYMIN)?;
    m.add("MTAB", c::MTAB)?;
    m.add("D1900", c::D1900)?;
    Ok(())
}
