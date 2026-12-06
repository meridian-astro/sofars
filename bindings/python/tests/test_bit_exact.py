import json
from pathlib import Path
import platform
import sys

import numpy as np

from sofars import LdBody, astro, ts

REF_PATH = Path(__file__).parent / "rust_bit_exact_ref.json"
IS_LINUX_X86_64 = sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64")


def u64_to_f64(bits_list: list[int]) -> np.ndarray:
    return np.array(bits_list, dtype=np.uint64).view(np.float64)


def assert_bit_exact(got: np.ndarray, expected_bits: list[int], label: str) -> None:
    got_arr = np.ascontiguousarray(got, dtype=np.float64).reshape(-1)
    exp_bits = np.array(expected_bits, dtype=np.uint64).reshape(-1)
    if IS_LINUX_X86_64:
        got_bits = got_arr.view(np.uint64)
        if not np.array_equal(got_bits, exp_bits):
            diff_idx = int(np.flatnonzero(got_bits != exp_bits)[0])
            raise AssertionError(
                f"{label} differed at flat index {diff_idx}: "
                f"got bits={got_bits[diff_idx]:#018x} ({got_arr[diff_idx]!r}) != "
                f"expected bits={exp_bits[diff_idx]:#018x} ({exp_bits.view(np.float64)[diff_idx]!r})"
            )
    else:
        np.testing.assert_allclose(
            got_arr,
            exp_bits.view(np.float64),
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"{label} exceeded cross-libm tolerance",
        )


def assert_scalar_bits(val: float, exp_bit: int, label: str) -> None:
    if IS_LINUX_X86_64:
        got = int(np.float64(val).view(np.uint64))
        assert got == exp_bit, f"{label}: got {got:#018x} != {exp_bit:#018x}"
    else:
        exp_val = float(np.array([exp_bit], dtype=np.uint64).view(np.float64)[0])
        np.testing.assert_allclose(
            val,
            exp_val,
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"{label} exceeded cross-libm tolerance",
        )


def assert_same_bits(a: np.ndarray, b: np.ndarray, label: str) -> None:
    a_bits = np.ascontiguousarray(a, dtype=np.float64).reshape(-1).view(np.uint64)
    b_bits = np.ascontiguousarray(b, dtype=np.float64).reshape(-1).view(np.uint64)
    np.testing.assert_array_equal(a_bits, b_bits, err_msg=f"{label} bit mismatch")


def test_bit_exact_against_rust_sofars() -> None:
    ref = json.loads(REF_PATH.read_text())
    n = ref["n"]
    inp = {k: u64_to_f64(v) for k, v in ref["inputs"].items()}
    rc, dc, pr, pd, px, rv = inp["rc"], inp["dc"], inp["pr"], inp["pd"], inp["px"], inp["rv"]
    utc1, utc2, dut1 = inp["utc1"], inp["utc2"], inp["dut1"]
    ep1a, ep1b, ep2a, ep2b = inp["ep1a"], inp["ep1b"], inp["ep2a"], inp["ep2b"]

    seq_cache: dict[str, np.ndarray] = {}

    def check_batch(got: np.ndarray, expected_bits: list[int], key: str, parallel: bool) -> None:
        assert_bit_exact(got, expected_bits, f"{key}({parallel})")
        if not parallel:
            seq_cache[key] = got
        else:
            assert_same_bits(got, seq_cache[key], f"{key}(par vs seq)")

    # 1. Time scale conversions (scalar, seq batch, par batch)
    tref = ref["ts"]
    for parallel in (False, True):
        a1, a2 = ts.utctai_batch(utc1, utc2, parallel=parallel)
        check_batch(a1, tref["utctai"][0], "utctai.0", parallel)
        check_batch(a2, tref["utctai"][1], "utctai.1", parallel)

        t1, t2 = ts.taitt_batch(a1, a2, parallel=parallel)
        check_batch(t1, tref["taitt"][0], "taitt.0", parallel)
        check_batch(t2, tref["taitt"][1], "taitt.1", parallel)

        u1, u2 = ts.utcut1_batch(utc1, utc2, dut1, parallel=parallel)
        check_batch(u1, tref["utcut1"][0], "utcut1.0", parallel)
        check_batch(u2, tref["utcut1"][1], "utcut1.1", parallel)

        dtr = ts.dtdb_batch(t1, t2, utc2, -0.5, 4000.0, 3000.0, parallel=parallel)
        check_batch(dtr, tref["dtdb"], "dtdb", parallel)

        b1, b2 = ts.tttdb_batch(t1, t2, dtr, parallel=parallel)
        check_batch(b1, tref["tttdb"][0], "tttdb.0", parallel)
        check_batch(b2, tref["tttdb"][1], "tttdb.1", parallel)

    for i in range(n):
        sa1, sa2 = ts.utctai(float(utc1[i]), float(utc2[i]))
        assert_scalar_bits(sa1, tref["utctai"][0][i], f"utctai_scalar[{i}].0")
        assert_scalar_bits(sa2, tref["utctai"][1][i], f"utctai_scalar[{i}].1")
        assert_same_bits(
            np.array([sa1], dtype=np.float64),
            np.array([seq_cache["utctai.0"][i]], dtype=np.float64),
            f"utctai_scalar_vs_batch[{i}].0",
        )
        assert_same_bits(
            np.array([sa2], dtype=np.float64),
            np.array([seq_cache["utctai.1"][i]], dtype=np.float64),
            f"utctai_scalar_vs_batch[{i}].1",
        )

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
    assert_scalar_bits(eo_co, aref["apco13_eo"], "apco13_eo")
    assert_scalar_bits(astrom_co.eral, aref["apco13_eral"], "apco13_eral")
    assert_scalar_bits(astrom_co.pmt, aref["apco13_pmt"], "apco13_pmt")
    assert_scalar_bits(eo_ci, aref["apci13_eo"], "apci13_eo")

    bodies = [
        LdBody(0.00028574, 3e-10, [[-7.81014427, -5.60956681, -1.98079819], [0.0030723249, -0.00406995477, -0.00181335842]]),
        LdBody(1.0, 6e-6, [[-0.000712174377, -0.00230478303, -0.00105865966], [6.29235213e-6, -3.30888387e-7, -2.96486623e-7]]),
    ]

    for parallel in (False, True):
        ri, di = astro.atciq_batch(rc, dc, pr, pd, px, rv, astrom_co, parallel=parallel)
        check_batch(ri, aref["atciq"][0], "atciq.ri", parallel)
        check_batch(di, aref["atciq"][1], "atciq.di", parallel)

        ri_n, di_n = astro.atciqn_batch(rc, dc, pr, pd, px, rv, astrom_ci, bodies, parallel=parallel)
        check_batch(ri_n, aref["atciqn"][0], "atciqn.ri", parallel)
        check_batch(di_n, aref["atciqn"][1], "atciqn.di", parallel)

        atio_out = astro.atioq_batch(ri, di, astrom_co, parallel=parallel)
        for k in range(5):
            check_batch(atio_out[k], aref["atioq"][k], f"atioq.{k}", parallel)

        # Fixed-epoch hoisted atco13_batch
        co_fixed = astro.atco13_batch(
            rc, dc, pr, pd, px, rv,
            f_utc1, f_utc2, f_dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(6):
            check_batch(co_fixed[k], aref["atco13_fixed"][k], f"atco13_fixed.{k}", parallel)

        # Varying-epoch non-hoisted atco13_batch
        co_var = astro.atco13_batch(
            rc, dc, pr, pd, px, rv,
            utc1, utc2, dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(6):
            check_batch(co_var[k], aref["atco13_var"][k], f"atco13_var.{k}", parallel)

        ci_out = astro.atci13_batch(rc, dc, pr, pd, px, rv, f_date1, f_date2, parallel=parallel)
        for k in range(3):
            check_batch(ci_out[k], aref["atci13"][k], f"atci13.{k}", parallel)

        cc_out = astro.atcc13_batch(rc, dc, pr, pd, px, rv, f_date1, f_date2, parallel=parallel)
        for k in range(2):
            check_batch(cc_out[k], aref["atcc13"][k], f"atcc13.{k}", parallel)

        ic_out = astro.atic13_batch(ri, di, f_date1, f_date2, parallel=parallel)
        for k in range(3):
            check_batch(ic_out[k], aref["atic13"][k], f"atic13.{k}", parallel)

        oc_out = astro.atoc13_batch(
            "A", co_fixed[0], co_fixed[1],
            f_utc1, f_utc2, f_dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(2):
            check_batch(oc_out[k], aref["atoc13"][k], f"atoc13.{k}", parallel)

        oi_out = astro.atoi13_batch(
            "R", co_fixed[4], co_fixed[3],
            f_utc1, f_utc2, f_dut1, f_elong, f_phi, f_hm, f_xp, f_yp, f_phpa, f_tc, f_rh, f_wl,
            parallel=parallel,
        )
        for k in range(2):
            check_batch(oi_out[k], aref["atoi13"][k], f"atoi13.{k}", parallel)

        pm_out = astro.pmsafe_batch(rc, dc, pr, pd, px, rv, ep1a, ep1b, ep2a, ep2b, parallel=parallel)
        sp_out = astro.starpm_batch(rc, dc, pr, pd, px, rv, ep1a, ep1b, ep2a, ep2b, parallel=parallel)
        for k in range(6):
            check_batch(pm_out[k], aref["pmsafe"][k], f"pmsafe.{k}", parallel)
            check_batch(sp_out[k], aref["starpm"][k], f"starpm.{k}", parallel)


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
