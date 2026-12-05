import json
from pathlib import Path

import numpy as np

from sofars import LdBody, astro, ts

REF_PATH = Path(__file__).parent / "rust_bit_exact_ref.json"


def u64_to_f64(bits_list: list[int]) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint64).view(np.float64)


def assert_bit_exact(got: np.ndarray, expected_bits: list[int], label: str) -> None:
    got_bits = np.ascontiguousarray(got, dtype=np.float64).view(np.uint64)
    exp_bits = np.array(expected_bits, dtype=np.uint64)
    if not np.array_equal(got_bits, exp_bits):
        diff_idx = int(np.flatnonzero(got_bits != exp_bits)[0])
        raise AssertionError(
            f"{label} differed at index {diff_idx}: "
            f"got bits={got_bits[diff_idx]:#018x} ({got[diff_idx]!r}) != "
            f"expected bits={exp_bits[diff_idx]:#018x} ({exp_bits.view(np.float64)[diff_idx]!r})"
        )


def test_bit_exact_against_rust_sofars() -> None:
    ref = json.loads(REF_PATH.read_text())
    n = ref["n"]
    inp = {k: u64_to_f64(v) for k, v in ref["inputs"].items()}
    rc, dc, pr, pd, px, rv = inp["rc"], inp["dc"], inp["pr"], inp["pd"], inp["px"], inp["rv"]
    utc1, utc2, dut1 = inp["utc1"], inp["utc2"], inp["dut1"]
    ep1a, ep1b, ep2a, ep2b = inp["ep1a"], inp["ep1b"], inp["ep2a"], inp["ep2b"]

    # 1. Time scale conversions (scalar, seq batch, par batch)
    tref = ref["ts"]
    for parallel in (False, True):
        a1, a2 = ts.utctai_batch(utc1, utc2, parallel=parallel)
        assert_bit_exact(a1, tref["utctai"][0], f"utctai_batch({parallel}).0")
        assert_bit_exact(a2, tref["utctai"][1], f"utctai_batch({parallel}).1")

        t1, t2 = ts.taitt_batch(a1, a2, parallel=parallel)
        assert_bit_exact(t1, tref["taitt"][0], f"taitt_batch({parallel}).0")
        assert_bit_exact(t2, tref["taitt"][1], f"taitt_batch({parallel}).1")

        u1, u2 = ts.utcut1_batch(utc1, utc2, dut1, parallel=parallel)
        assert_bit_exact(u1, tref["utcut1"][0], f"utcut1_batch({parallel}).0")
        assert_bit_exact(u2, tref["utcut1"][1], f"utcut1_batch({parallel}).1")

        dtr = ts.dtdb_batch(t1, t2, utc2, -0.5, 4000.0, 3000.0, parallel=parallel)
        assert_bit_exact(dtr, tref["dtdb"], f"dtdb_batch({parallel})")

        b1, b2 = ts.tttdb_batch(t1, t2, dtr, parallel=parallel)
        assert_bit_exact(b1, tref["tttdb"][0], f"tttdb_batch({parallel}).0")
        assert_bit_exact(b2, tref["tttdb"][1], f"tttdb_batch({parallel}).1")

    for i in range(n):
        sa1, sa2 = ts.utctai(float(utc1[i]), float(utc2[i]))
        assert np.float64(sa1).view(np.uint64) == tref["utctai"][0][i]
        assert np.float64(sa2).view(np.uint64) == tref["utctai"][1][i]

    # 2. Astrom prep + quick & hoisted *13 transforms
    f_utc1, f_utc2, f_dut1 = 2456384.5, 0.969254051, 0.1550675
    f_elong, f_phi, f_hm = -0.527800806, -1.2345856, 2738.0
    f_xp, f_yp = 2.47230737e-7, 1.82640464e-6
    f_phpa, f_tc, f_rh, f_wl = 731.0, 12.8, 0.59, 0.55
    f_date1, f_date2 = 2456165.5, 0.401182685

    astrom_co, eo_co = astro.apco13(
        f_utc1, f_utc2, f_dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl
    )
    astrom_ci, eo_ci = astro.apci13(f_date1, f_date2)

    aref = ref["astro"]
    assert np.float64(eo_co).view(np.uint64) == aref["apco13_eo"]
    assert np.float64(astrom_co.eral).view(np.uint64) == aref["apco13_eral"]
    assert np.float64(astrom_co.pmt).view(np.uint64) == aref["apco13_pmt"]
    assert np.float64(eo_ci).view(np.uint64) == aref["apci13_eo"]

    bodies = [
        LdBody(0.00028574, 3e-10, [[-7.81014427, -5.60956681, -1.98079819], [0.0030723249, -0.00406995477, -0.00181335842]]),
        LdBody(1.0, 6e-6, [[-0.000712174377, -0.00230478303, -0.00105865966], [6.29235213e-6, -3.30888387e-7, -2.96486623e-7]]),
    ]

    for parallel in (False, True):
        ri, di = astro.atciq_batch(rc, dc, pr, pd, px, rv, astrom_co, parallel=parallel)
        assert_bit_exact(ri, aref["atciq"][0], f"atciq({parallel}).ri")
        assert_bit_exact(di, aref["atciq"][1], f"atciq({parallel}).di")

        ri_n, di_n = astro.atciqn_batch(rc, dc, pr, pd, px, rv, astrom_ci, bodies, parallel=parallel)
        assert_bit_exact(ri_n, aref["atciqn"][0], f"atciqn({parallel}).ri")
        assert_bit_exact(di_n, aref["atciqn"][1], f"atciqn({parallel}).di")

        atio_out = astro.atioq_batch(ri, di, astrom_co, parallel=parallel)
        for k in range(5):
            assert_bit_exact(atio_out[k], aref["atioq"][k], f"atioq({parallel}).{k}")

        # Fixed-epoch hoisted atco13_batch
        co_fixed = astro.atco13_batch(
            rc, dc, pr, pd, px, rv,
            f_utc1, f_utc2, f_dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(6):
            assert_bit_exact(co_fixed[k], aref["atco13_fixed"][k], f"atco13_fixed({parallel}).{k}")

        # Varying-epoch non-hoisted atco13_batch
        co_var = astro.atco13_batch(
            rc, dc, pr, pd, px, rv,
            utc1, utc2, dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(6):
            assert_bit_exact(co_var[k], aref["atco13_var"][k], f"atco13_var({parallel}).{k}")

        ci_out = astro.atci13_batch(rc, dc, pr, pd, px, rv, f_date1, f_date2, parallel=parallel)
        for k in range(3):
            assert_bit_exact(ci_out[k], aref["atci13"][k], f"atci13({parallel}).{k}")

        cc_out = astro.atcc13_batch(rc, dc, pr, pd, px, rv, f_date1, f_date2, parallel=parallel)
        for k in range(2):
            assert_bit_exact(cc_out[k], aref["atcc13"][k], f"atcc13({parallel}).{k}")

        ic_out = astro.atic13_batch(ri, di, f_date1, f_date2, parallel=parallel)
        for k in range(3):
            assert_bit_exact(ic_out[k], aref["atic13"][k], f"atic13({parallel}).{k}")

        oc_out = astro.atoc13_batch(
            "A", co_fixed[0], co_fixed[1],
            f_utc1, f_utc2, f_dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(2):
            assert_bit_exact(oc_out[k], aref["atoc13"][k], f"atoc13({parallel}).{k}")

        oi_out = astro.atoi13_batch(
            "R", co_fixed[4], co_fixed[3],
            f_utc1, f_utc2, f_dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(2):
            assert_bit_exact(oi_out[k], aref["atoi13"][k], f"atoi13({parallel}).{k}")

        pm_out = astro.pmsafe_batch(rc, dc, pr, pd, px, rv, ep1a, ep1b, ep2a, ep2b, parallel=parallel)
        sp_out = astro.starpm_batch(rc, dc, pr, pd, px, rv, ep1a, ep1b, ep2a, ep2b, parallel=parallel)
        for k in range(6):
            assert_bit_exact(pm_out[k], aref["pmsafe"][k], f"pmsafe({parallel}).{k}")
            assert_bit_exact(sp_out[k], aref["starpm"][k], f"starpm({parallel}).{k}")


def test_large_scale_parallel_vs_sequential_bit_exact() -> None:
    rng = np.random.default_rng(42)
    n = 20_000
    rc = rng.uniform(0.0, 6.28, n)
    dc = rng.uniform(-1.45, 1.45, n)
    pr = rng.uniform(-1e-5, 1e-5, n)
    pd = rng.uniform(-1e-5, 1e-5, n)
    px = rng.uniform(0.001, 0.2, n)
    rv = rng.uniform(-50.0, 50.0, n)

    seq = astro.atco13_batch(
        rc, dc, pr, pd, px, rv,
        2456384.5, 0.969254051, 0.1550675, -0.527800806, -1.2345856, 2738.0,
        2.47230737e-7, 1.82640464e-6, 731.0, 12.8, 0.59, 0.55,
        parallel=False,
    )
    par = astro.atco13_batch(
        rc, dc, pr, pd, px, rv,
        2456384.5, 0.969254051, 0.1550675, -0.527800806, -1.2345856, 2738.0,
        2.47230737e-7, 1.82640464e-6, 731.0, 12.8, 0.59, 0.55,
        parallel=True,
    )
    for k in range(6):
        np.testing.assert_array_equal(seq[k].view(np.uint64), par[k].view(np.uint64))
