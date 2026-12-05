import math
import numpy as np
import pytest

from sofars import Astrom, LdBody, StatusError, astro, ts


def test_astrom_immutability_and_aper_copy() -> None:
    astrom, _ = astro.apco13(
        2456384.5, 0.969254051, 0.1550675, -0.527800806, -1.2345856, 2738.0,
        2.47230737e-7, 1.82640464e-6, 731.0, 12.8, 0.59, 0.55,
    )
    with pytest.raises(AttributeError):
        astrom.eral = 0.0  # type: ignore[misc]

    orig_eral = astrom.eral
    updated = astro.aper(1.2345, astrom)
    assert isinstance(updated, Astrom)
    assert astrom.eral == orig_eral
    assert updated.eral != orig_eral

    updated13 = astro.aper13(2456385.5, 0.25, astrom)
    assert astrom.eral == orig_eral
    assert updated13.eral != orig_eral


def test_batch_scalar_mix_empty_singleton_and_thresholds() -> None:
    astrom, _ = astro.apco13(
        2456384.5, 0.969254051, 0.1550675, -0.527800806, -1.2345856, 2738.0,
        2.47230737e-7, 1.82640464e-6, 731.0, 12.8, 0.59, 0.55,
    )

    # Empty arrays
    empty = np.array([], dtype=np.float64)
    ri0, di0 = astro.atciq_batch(empty, empty, 0.0, 0.0, 0.0, 0.0, astrom)
    assert ri0.shape == (0,) and di0.shape == (0,)

    aob0, zob0, hob0, dob0, rob0, eo0 = astro.atco13_batch(
        empty, empty, 0.0, 0.0, 0.0, 0.0,
        2456384.5, 0.5, 0.1, -0.5, 0.5, 100.0, 0.0, 0.0, 1013.0, 15.0, 0.5, 0.55,
    )
    assert all(arr.shape == (0,) for arr in (aob0, zob0, hob0, dob0, rob0, eo0))

    # Singleton
    one_rc = np.array([2.71], dtype=np.float64)
    one_dc = np.array([0.174], dtype=np.float64)
    ri1, di1 = astro.atciq_batch(one_rc, one_dc, 1e-5, 5e-6, 0.1, 55.0, astrom)
    s_ri, s_di = astro.atciq(2.71, 0.174, 1e-5, 5e-6, 0.1, 55.0, astrom)
    assert ri1[0] == s_ri and di1[0] == s_di

    # Threshold boundaries (Default: 4095 / 4096 / 4097)
    for n in (4095, 4096, 4097):
        rc = np.linspace(0.1, 6.1, n, dtype=np.float64)
        dc = np.linspace(-1.4, 1.4, n, dtype=np.float64)
        s_ri_arr, s_di_arr = astro.atciq_batch(rc, dc, 1e-5, -1e-5, 0.02, 10.0, astrom, parallel=False)
        p_ri_arr, p_di_arr = astro.atciq_batch(rc, dc, 1e-5, -1e-5, 0.02, 10.0, astrom, parallel=True)
        np.testing.assert_array_equal(s_ri_arr.view(np.uint64), p_ri_arr.view(np.uint64))
        np.testing.assert_array_equal(s_di_arr.view(np.uint64), p_di_arr.view(np.uint64))

    # Light threshold boundaries (65535 / 65536 / 65537)
    for n in (65_535, 65_536, 65_537):
        tai1 = np.full(n, 2456384.5, dtype=np.float64)
        tai2 = np.linspace(0.0, 0.99, n, dtype=np.float64)
        s_tt1, s_tt2 = ts.taitt_batch(tai1, tai2, parallel=False)
        p_tt1, p_tt2 = ts.taitt_batch(tai1, tai2, parallel=True)
        np.testing.assert_array_equal(s_tt1.view(np.uint64), p_tt1.view(np.uint64))
        np.testing.assert_array_equal(s_tt2.view(np.uint64), p_tt2.view(np.uint64))

    # Heavy threshold (>= 64) for non-hoisted varying-epoch *13_batch
    n_heavy = 128
    h_rc = np.linspace(0.1, 6.1, n_heavy, dtype=np.float64)
    h_dc = np.linspace(-1.2, 1.2, n_heavy, dtype=np.float64)
    h_utc2 = np.linspace(0.1, 0.9, n_heavy, dtype=np.float64)
    s_heavy = astro.atco13_batch(
        h_rc, h_dc, 0.0, 0.0, 0.0, 0.0,
        2456384.5, h_utc2, 0.15, -0.52, -1.23, 2738.0, 2.47e-7, 1.83e-6, 731.0, 12.8, 0.59, 0.55,
        parallel=False,
    )
    p_heavy = astro.atco13_batch(
        h_rc, h_dc, 0.0, 0.0, 0.0, 0.0,
        2456384.5, h_utc2, 0.15, -0.52, -1.23, 2738.0, 2.47e-7, 1.83e-6, 731.0, 12.8, 0.59, 0.55,
        parallel=True,
    )
    for sa, pa in zip(s_heavy, p_heavy, strict=True):
        np.testing.assert_array_equal(sa.view(np.uint64), pa.view(np.uint64))


def test_batch_non_contiguous_and_input_validation() -> None:
    astrom, _ = astro.apci13(2456165.5, 0.401182685)
    base_rc = np.linspace(0.0, 6.0, 200, dtype=np.float64)
    base_dc = np.linspace(-1.0, 1.0, 200, dtype=np.float64)
    strided_rc = base_rc[::2]
    strided_dc = base_dc[::2]
    assert not strided_rc.flags["C_CONTIGUOUS"]

    r1, d1 = astro.atciq_batch(strided_rc, strided_dc, 0.0, 0.0, 0.0, 0.0, astrom)
    r2, d2 = astro.atciq_batch(
        np.ascontiguousarray(strided_rc),
        np.ascontiguousarray(strided_dc),
        0.0, 0.0, 0.0, 0.0, astrom,
    )
    np.testing.assert_array_equal(r1.view(np.uint64), r2.view(np.uint64))
    np.testing.assert_array_equal(d1.view(np.uint64), d2.view(np.uint64))

    # All scalars rejected in _batch
    with pytest.raises(TypeError):
        astro.atciq_batch(1.0, 0.2, 0.0, 0.0, 0.0, 0.0, astrom)  # type: ignore[arg-type]

    # Length mismatch -> ValueError
    with pytest.raises(ValueError, match="length mismatch"):
        astro.atciq_batch(np.zeros(10), np.zeros(11), 0.0, 0.0, 0.0, 0.0, astrom)

    # Wrong dtype -> TypeError
    with pytest.raises(TypeError, match="float64"):
        astro.atciq_batch(np.zeros(10, dtype=np.float32), np.zeros(10), 0.0, 0.0, 0.0, 0.0, astrom)

    # Wrong ndim -> ValueError
    with pytest.raises(ValueError, match="1D"):
        astro.atciq_batch(np.zeros((2, 5)), np.zeros(10), 0.0, 0.0, 0.0, 0.0, astrom)

    # Bool rejected -> TypeError
    with pytest.raises(TypeError, match="bool"):
        astro.atciq_batch(np.zeros(10), True, 0.0, 0.0, 0.0, 0.0, astrom)  # type: ignore[arg-type]

    # Invalid on_error -> ValueError
    with pytest.raises(ValueError, match="on_error"):
        ts.utctai_batch(np.array([2453750.5]), 0.5, on_error="ignore")  # type: ignore[arg-type]


def test_deterministic_first_error_and_nan_mode() -> None:
    assert issubclass(StatusError, ValueError)

    # Large array with two invalid dates at idx=100 and idx=50000
    n = 80_000
    u1 = np.full(n, 2453750.5, dtype=np.float64)
    u2 = np.linspace(0.0, 0.9, n, dtype=np.float64)
    u1[100] = -1e9
    u1[50_000] = -1e9

    for _ in range(5):
        with pytest.raises(StatusError) as exc_info:
            ts.utctai_batch(u1, u2, parallel=True, on_error="raise")
        assert exc_info.value.index == 100
        assert exc_info.value.code == -1

    # on_error="nan" populates NaN at bad indices and preserves 0-ULP on valid indices
    t1, t2 = ts.utctai_batch(u1, u2, parallel=True, on_error="nan")
    assert math.isnan(t1[100]) and math.isnan(t2[100])
    assert math.isnan(t1[50_000]) and math.isnan(t2[50_000])
    ref1, ref2 = ts.utctai(float(u1[1234]), float(u2[1234]))
    assert t1[1234] == ref1 and t2[1234] == ref2


def test_epv00_bounds_and_nan_never_panic() -> None:
    # Out-of-range epochs (year ~1800 and ~2200) and NaN must raise StatusError, never PanicException
    for bad_jd in (2378496.5, 2524593.5, float("nan"), float("inf")):
        with pytest.raises(StatusError) as exc_info:
            astro.apcg13(bad_jd, 0.0)
        assert exc_info.value.code == -1

        with pytest.raises(StatusError):
            astro.apci13(bad_jd, 0.0)

        with pytest.raises(StatusError):
            astro.apco13(bad_jd, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 15.0, 0.5, 0.55)

        with pytest.raises(StatusError):
            astro.atci13(1.0, 0.2, 0.0, 0.0, 0.0, 0.0, bad_jd, 0.0)

        with pytest.raises(StatusError):
            astro.atco13(
                1.0, 0.2, 0.0, 0.0, 0.0, 0.0,
                bad_jd, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 15.0, 0.5, 0.55,
            )

        with pytest.raises(StatusError):
            astro.atoc13(
                "A", 1.0, 0.5,
                bad_jd, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 15.0, 0.5, 0.55,
            )

    # Hoisted batch error with scalar bad epoch
    rc = np.zeros(10, dtype=np.float64)
    dc = np.zeros(10, dtype=np.float64)
    with pytest.raises(StatusError) as exc_info:
        astro.atci13_batch(rc, dc, 0.0, 0.0, 0.0, 0.0, 2378496.5, 0.0)
    assert exc_info.value.index == 0

    ri, di, eo = astro.atci13_batch(rc, dc, 0.0, 0.0, 0.0, 0.0, 2378496.5, 0.0, on_error="nan")
    assert np.all(np.isnan(ri)) and np.all(np.isnan(di)) and np.all(np.isnan(eo))

    # Varying epoch batch with single bad element in middle
    dates = np.full(6000, 2456165.5, dtype=np.float64)
    dates[5000] = 2524593.5
    rc_v = np.linspace(0.0, 6.0, 6000, dtype=np.float64)
    dc_v = np.linspace(-1.0, 1.0, 6000, dtype=np.float64)
    with pytest.raises(StatusError) as exc_info:
        astro.atci13_batch(rc_v, dc_v, 0.0, 0.0, 0.0, 0.0, dates, 0.4, on_error="raise")
    assert exc_info.value.index == 5000

    ri_v, di_v, eo_v = astro.atci13_batch(rc_v, dc_v, 0.0, 0.0, 0.0, 0.0, dates, 0.4, on_error="nan")
    assert math.isnan(ri_v[5000]) and math.isnan(di_v[5000]) and math.isnan(eo_v[5000])
    assert not math.isnan(ri_v[4999])


def test_ldbody_validation() -> None:
    body = LdBody(1.0, 6e-6, np.zeros((2, 3), dtype=np.float64))
    assert body.pv.shape == (2, 3)

    with pytest.raises(ValueError, match="shape"):
        LdBody(1.0, 6e-6, np.zeros((3, 2), dtype=np.float64))

    with pytest.raises(TypeError, match="float64"):
        LdBody(1.0, 6e-6, np.zeros((2, 3), dtype=np.float32))


def test_all_astrom_and_ldbody_getters() -> None:
    astrom, _ = astro.apco13(
        2456384.5, 0.969254051, 0.1550675, -0.527800806, -1.2345856, 2738.0,
        2.47230737e-7, 1.82640464e-6, 731.0, 12.8, 0.59, 0.55,
    )
    assert isinstance(astrom.pmt, float)
    assert astrom.eb.shape == (3,)
    assert astrom.eh.shape == (3,)
    assert isinstance(astrom.em, float)
    assert astrom.v.shape == (3,)
    assert isinstance(astrom.bm1, float)
    assert astrom.bpn.shape == (3, 3)
    for attr in ("along", "phi", "xpl", "ypl", "sphi", "cphi", "diurab", "eral", "refa", "refb"):
        assert isinstance(getattr(astrom, attr), float)
    assert "Astrom(" in repr(astrom)

    body = LdBody(0.5, 1e-8, [[1.0, 2.0, 3.0], [0.1, 0.2, 0.3]])
    assert body.bm == 0.5
    assert body.dl == 1e-8
    assert body.pv.shape == (2, 3)
    assert "LdBody(" in repr(body)

