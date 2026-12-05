import math
import numpy as np
import pytest

from sofars import StatusError, cal, coords, eph, erst, fundargs, pnp, projection, star, vm


def test_phase2_empty_singleton_and_non_contiguous() -> None:
    empty = np.array([], dtype=np.float64)
    assert cal.epj_batch(empty, empty).shape == (0,)
    assert coords.ae2hd_batch(empty, empty, 0.5)[0].shape == (0,)
    assert pnp.c2t06a_batch(empty, empty, empty, empty, 0.0, 0.0).shape == (0, 3, 3)
    assert eph.moon98_batch(empty, empty).shape == (0, 2, 3)
    pvh0, pvb0 = eph.epv00_batch(empty, empty)
    assert pvh0.shape == (0, 2, 3) and pvb0.shape == (0, 2, 3)
    pl0, st0 = eph.plan94_batch(empty, empty, 0)  # empty short-circuits cleanly
    assert pl0.shape == (0, 2, 3) and st0.shape == (0,)

    # Singleton & non-contiguous strided slice
    base = np.linspace(0.0, 100.0, 200, dtype=np.float64)
    strided = base[::3]
    assert not strided.flags["C_CONTIGUOUS"]
    s_o = pnp.c2i06a_batch(2456384.5, strided)
    c_o = pnp.c2i06a_batch(2456384.5, np.ascontiguousarray(strided))
    np.testing.assert_array_equal(s_o.view(np.uint64), c_o.view(np.uint64))

    m1 = pnp.c2i06a_batch(2456384.5, np.array([0.5], dtype=np.float64))
    assert m1.shape == (1, 3, 3)
    np.testing.assert_array_equal(m1[0].view(np.uint64), pnp.c2i06a(2456384.5, 0.5).view(np.uint64))


def test_phase2_parallel_hint_threshold_boundaries() -> None:
    # Heavy (63 / 64 / 65)
    for n in (63, 64, 65):
        d2 = np.linspace(-100.0, 100.0, n, dtype=np.float64)
        s_m = pnp.c2t06a_batch(2456384.5, d2, 2456384.5, d2, 1e-7, 2e-7, parallel=False)
        p_m = pnp.c2t06a_batch(2456384.5, d2, 2456384.5, d2, 1e-7, 2e-7, parallel=True)
        np.testing.assert_array_equal(s_m.view(np.uint64), p_m.view(np.uint64))

        s_h, s_b = eph.epv00_batch(2456384.5, d2, parallel=False)
        p_h, p_b = eph.epv00_batch(2456384.5, d2, parallel=True)
        np.testing.assert_array_equal(s_h.view(np.uint64), p_h.view(np.uint64))
        np.testing.assert_array_equal(s_b.view(np.uint64), p_b.view(np.uint64))

    # Default (4095 / 4096 / 4097)
    for n in (4095, 4096, 4097):
        ra = np.linspace(0.1, 6.1, n, dtype=np.float64)
        dec = np.linspace(-1.2, 1.2, n, dtype=np.float64)
        for s_arr, p_arr in zip(
            coords.eqec06_batch(2456384.5, 0.5, ra, dec, parallel=False),
            coords.eqec06_batch(2456384.5, 0.5, ra, dec, parallel=True),
            strict=True,
        ):
            np.testing.assert_array_equal(s_arr.view(np.uint64), p_arr.view(np.uint64))

        s_t, s_e, s_st = projection.tpxes_batch(ra, dec, 1.0, 0.2, parallel=False)
        p_t, p_e, p_st = projection.tpxes_batch(ra, dec, 1.0, 0.2, parallel=True)
        np.testing.assert_array_equal(s_t.view(np.uint64), p_t.view(np.uint64))
        np.testing.assert_array_equal(s_e.view(np.uint64), p_e.view(np.uint64))
        np.testing.assert_array_equal(s_st, p_st)

        for sa, pa in zip(
            star.fk52h_batch(ra, dec, 1e-5, -1e-5, 0.05, 10.0, parallel=False),
            star.fk52h_batch(ra, dec, 1e-5, -1e-5, 0.05, 10.0, parallel=True),
            strict=True,
        ):
            np.testing.assert_array_equal(sa.view(np.uint64), pa.view(np.uint64))

    # Light (65535 / 65536 / 65537)
    for n in (65_535, 65_536, 65_537):
        t = np.linspace(-1.0, 1.0, n, dtype=np.float64)
        np.testing.assert_array_equal(
            cal.epj_batch(2451545.0, t, parallel=False).view(np.uint64),
            cal.epj_batch(2451545.0, t, parallel=True).view(np.uint64),
        )
        np.testing.assert_array_equal(
            vm.anp_batch(t * 10.0, parallel=False).view(np.uint64),
            vm.anp_batch(t * 10.0, parallel=True).view(np.uint64),
        )
        np.testing.assert_array_equal(
            fundargs.fad03_batch(t, parallel=False).view(np.uint64),
            fundargs.fad03_batch(t, parallel=True).view(np.uint64),
        )


def test_phase2_fallible_batch_first_error_and_nan() -> None:
    n = 6_000
    d2 = np.zeros(n, dtype=np.float64)
    d2[100] = 200_000.0
    d2[5000] = 200_000.0
    for _ in range(5):
        with pytest.raises(StatusError) as exc_info:
            eph.epv00_batch(2451545.0, d2, parallel=True, on_error="raise")
        assert exc_info.value.index == 100
        assert exc_info.value.code == -1

    pvh, pvb = eph.epv00_batch(2451545.0, d2, parallel=True, on_error="nan")
    assert np.all(np.isnan(pvh[100])) and np.all(np.isnan(pvb[100]))
    assert np.all(np.isnan(pvh[5000])) and np.all(np.isnan(pvb[5000]))
    assert not np.any(np.isnan(pvh[99]))

    # plan94_batch invalid planet fast-path
    with pytest.raises(StatusError) as exc_p:
        eph.plan94_batch(2451545.0, np.zeros(5, dtype=np.float64), 9, on_error="raise")
    assert exc_p.value.index == 0 and exc_p.value.code == -1
    pl_nan, st_nan = eph.plan94_batch(2451545.0, np.zeros(5, dtype=np.float64), 9, on_error="nan")
    assert pl_nan.shape == (5, 2, 3) and np.all(np.isnan(pl_nan)) and np.all(st_nan == -1)

    # fk52h_batch & h2fk5_batch deterministic FirstError & NaN
    ra = np.linspace(0.1, 6.0, n, dtype=np.float64)
    dec = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    px = np.full(n, 0.05, dtype=np.float64)
    px[100] = 1e200
    px[5000] = float("nan")
    for fn in (star.fk52h_batch, star.h2fk5_batch):
        with pytest.raises(StatusError) as exc_s:
            fn(ra, dec, 0.0, 0.0, px, 0.0, parallel=True, on_error="raise")
        assert exc_s.value.index == 100 and exc_s.value.code == -1

        out_nan = fn(ra, dec, 0.0, 0.0, px, 0.0, parallel=True, on_error="nan")
        for arr_o in out_nan:
            assert math.isnan(arr_o[100]) and math.isnan(arr_o[5000])
            assert not math.isnan(arr_o[99])


def test_phase2_panic_guards_and_input_validation() -> None:
    # cal jd2cal & jdcalf NaN/Inf must raise StatusError
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(StatusError) as exc_c1:
            cal.jd2cal(bad, 0.0)
        assert exc_c1.value.code == -1
        with pytest.raises(StatusError) as exc_c2:
            cal.jdcalf(2, 0.0, bad)
        assert exc_c2.value.code == -1

    # star fk52h & h2fk5 extreme parallax & NaN/Inf never panic
    for bad_px in (1e308, float("nan"), float("inf")):
        with pytest.raises(StatusError):
            star.fk52h(1.0, 0.2, 0.0, 0.0, bad_px, 0.0)
        with pytest.raises(StatusError):
            star.h2fk5(1.0, 0.2, 0.0, 0.0, bad_px, 0.0)

    # vm ndp bounds guard
    for bad_ndp in (-10, 10, 100):
        with pytest.raises(ValueError, match="ndp"):
            vm.a2af(bad_ndp, 1.0)
        with pytest.raises(ValueError, match="ndp"):
            vm.a2tf(bad_ndp, 1.0)
        with pytest.raises(ValueError, match="ndp"):
            vm.d2tf(bad_ndp, 0.5)

    # vm af2a & tf2a status errors and bad char
    with pytest.raises(StatusError) as exc_a1:
        vm.af2a("+", 360, 0, 0.0)
    assert exc_a1.value.code == 1
    with pytest.raises(StatusError) as exc_a2:
        vm.af2a("+", 10, 60, 0.0)
    assert exc_a2.value.code == 2
    with pytest.raises(StatusError) as exc_t3:
        vm.tf2a("+", 10, 0, 60.0)
    assert exc_t3.value.code == 3
    with pytest.raises((TypeError, ValueError)):
        vm.af2a("++", 10, 0, 0.0)

    # extract_mat3 validation
    with pytest.raises(ValueError, match="shape"):
        pnp.bpn2xy(np.zeros((2, 3), dtype=np.float64))
    with pytest.raises(TypeError, match="float64"):
        pnp.bpn2xy(np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        erst.gst06(2451545.0, 0.0, 2451545.0, 0.0, np.zeros((3, 2), dtype=np.float64))
