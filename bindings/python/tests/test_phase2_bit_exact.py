import json
from pathlib import Path
import platform
import sys

import numpy as np

from sofars import cal, coords, eph, erst, fundargs, pnp, projection, star, vm

REF_PATH = Path(__file__).parent / "rust_bit_exact_phase2_ref.json"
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
                f"got bits={got_bits[diff_idx]:#018x} != expected bits={exp_bits[diff_idx]:#018x}"
            )
    else:
        np.testing.assert_allclose(
            got_arr,
            exp_bits.view(np.float64),
            rtol=1e-13,
            atol=1e-14,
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
            rtol=1e-13,
            atol=1e-14,
            err_msg=f"{label} exceeded cross-libm tolerance",
        )


def assert_same_bits(a: np.ndarray, b: np.ndarray, label: str) -> None:
    a_bits = np.ascontiguousarray(a, dtype=np.float64).reshape(-1).view(np.uint64)
    b_bits = np.ascontiguousarray(b, dtype=np.float64).reshape(-1).view(np.uint64)
    np.testing.assert_array_equal(a_bits, b_bits, err_msg=f"{label} bit mismatch")


def test_phase2_bit_exact_against_rust_sofars() -> None:
    ref = json.loads(REF_PATH.read_text())
    n = ref["n"]
    inp = {k: u64_to_f64(v) for k, v in ref["inputs"].items()}
    d1, d2 = inp["d1"], inp["d2"]
    ut1, ut2 = inp["ut1"], inp["ut2"]
    a1, b1, a2, b2 = inp["a1"], inp["b1"], inp["a2"], inp["b2"]
    pmr, pmd, px, rv = inp["pmr"], inp["pmd"], inp["px"], inp["rv"]
    epj, xp, yp, t_arr = inp["epj"], inp["xp"], inp["yp"], inp["t"]
    xi_arr, eta_arr = inp["xi"], inp["eta"]

    seq_cache: dict[str, np.ndarray] = {}

    def check_batch(got: np.ndarray, expected_bits: list[int], key: str, parallel: bool) -> None:
        assert_bit_exact(got, expected_bits, f"{key}({parallel})")
        if not parallel:
            seq_cache[key] = got
        else:
            assert_same_bits(got, seq_cache[key], f"{key}(par vs seq)")

    f_d1, f_d2, f_epj = 2456384.5, 0.969254051, 2016.25

    # 1. cal
    cref = ref["cal"]
    assert_bit_exact(np.array(cal.cal2jd(2024, 2, 29), dtype=np.float64), cref["cal2jd"], "cal2jd")
    j2c = cal.jd2cal(f_d1, f_d2)
    assert list(j2c[:3]) == cref["jd2cal_i"]
    assert_scalar_bits(j2c[3], cref["jd2cal_f"], "jd2cal.fd")
    assert list(cal.jdcalf(4, f_d1, f_d2)) == cref["jdcalf"]
    for parallel in (False, True):
        check_batch(cal.epb_batch(d1, d2, parallel=parallel), cref["epb"], "epb", parallel)
        b0, b1_o = cal.epb2jd_batch(epj, parallel=parallel)
        check_batch(b0, cref["epb2jd"][0], "epb2jd.0", parallel)
        check_batch(b1_o, cref["epb2jd"][1], "epb2jd.1", parallel)
        check_batch(cal.epj_batch(d1, d2, parallel=parallel), cref["epj"], "epj", parallel)
        j0, j1 = cal.epj2jd_batch(epj, parallel=parallel)
        check_batch(j0, cref["epj2jd"][0], "epj2jd.0", parallel)
        check_batch(j1, cref["epj2jd"][1], "epj2jd.1", parallel)

    # 2. coords
    coref = ref["coords"]
    assert_bit_exact(coords.ecm06(f_d1, f_d2), coref["ecm06"], "ecm06")
    assert_bit_exact(coords.ltecm(f_epj), coref["ltecm"], "ltecm")
    assert_bit_exact(np.array(coords.eform(1), dtype=np.float64), coref["eform"], "eform")
    gd = coords.gd2gc(1, -0.5, 0.7, 1250.0)
    assert_bit_exact(gd, coref["gd2gc"], "gd2gc")
    assert_bit_exact(np.array(coords.gc2gd(1, gd), dtype=np.float64), coref["gc2gd"], "gc2gd")
    gde = coords.gd2gce(6378137.0, 1.0 / 298.257223563, -0.5, 0.7, 1250.0)
    assert_bit_exact(gde, coref["gd2gce"], "gd2gce")
    assert_bit_exact(np.array(coords.gc2gde(6378137.0, 1.0 / 298.257223563, gde), dtype=np.float64), coref["gc2gde"], "gc2gde")
    for parallel in (False, True):
        ha_o, dec_o = coords.ae2hd_batch(a1, b1, 0.65, parallel=parallel)
        check_batch(ha_o, coref["ae2hd"][0], "ae2hd.0", parallel)
        check_batch(dec_o, coref["ae2hd"][1], "ae2hd.1", parallel)
        az_o, el_o = coords.hd2ae_batch(a2, b1, 0.65, parallel=parallel)
        check_batch(az_o, coref["hd2ae"][0], "hd2ae.0", parallel)
        check_batch(el_o, coref["hd2ae"][1], "hd2ae.1", parallel)
        check_batch(coords.hd2pa_batch(a2, b1, 0.65, parallel=parallel), coref["hd2pa"], "hd2pa", parallel)
        g0, g1 = coords.g2icrs_batch(a1, b1, parallel=parallel)
        check_batch(g0, coref["g2icrs"][0], "g2icrs.0", parallel)
        check_batch(g1, coref["g2icrs"][1], "g2icrs.1", parallel)
        i0, i1 = coords.icrs2g_batch(a1, b1, parallel=parallel)
        check_batch(i0, coref["icrs2g"][0], "icrs2g.0", parallel)
        check_batch(i1, coref["icrs2g"][1], "icrs2g.1", parallel)
        for tag, (fn, arg0, arg1) in (
            ("eqec06_fixed", (coords.eqec06_batch, f_d1, f_d2)),
            ("eqec06_var", (coords.eqec06_batch, d1, d2)),
            ("eceq06_fixed", (coords.eceq06_batch, f_d1, f_d2)),
            ("eceq06_var", (coords.eceq06_batch, d1, d2)),
        ):
            o0, o1 = fn(arg0, arg1, a1, b1, parallel=parallel)
            check_batch(o0, coref[tag][0], f"{tag}.0", parallel)
            check_batch(o1, coref[tag][1], f"{tag}.1", parallel)
        for tag, (fn, arg0) in (
            ("lteqec_fixed", (coords.lteqec_batch, f_epj)),
            ("lteqec_var", (coords.lteqec_batch, epj)),
            ("lteceq_fixed", (coords.lteceq_batch, f_epj)),
            ("lteceq_var", (coords.lteceq_batch, epj)),
        ):
            o0, o1 = fn(arg0, a1, b1, parallel=parallel)
            check_batch(o0, coref[tag][0], f"{tag}.0", parallel)
            check_batch(o1, coref[tag][1], f"{tag}.1", parallel)

    # 3. eph
    eref = ref["eph"]
    for parallel in (False, True):
        pvh_o, pvb_o = eph.epv00_batch(d1, d2, parallel=parallel)
        assert pvh_o.shape == (n, 2, 3) and pvb_o.shape == (n, 2, 3)
        check_batch(pvh_o, eref["epv00_h"], "epv00.h", parallel)
        check_batch(pvb_o, eref["epv00_b"], "epv00.b", parallel)
        moon_o = eph.moon98_batch(d1, d2, parallel=parallel)
        assert moon_o.shape == (n, 2, 3)
        check_batch(moon_o, eref["moon98"], "moon98", parallel)
        plan_o, st_o = eph.plan94_batch(d1, d2, 3, parallel=parallel)
        assert plan_o.shape == (n, 2, 3)
        check_batch(plan_o, eref["plan94_pv"], "plan94", parallel)
        assert st_o.tolist() == eref["plan94_st"]

    # 4. erst
    erref = ref["erst"]
    rnpb = pnp.pnm06a(f_d1, f_d2)
    assert_scalar_bits(erst.gst06(f_d1, f_d2, f_d1, f_d2, rnpb), erref["gst06"], "gst06")
    for parallel in (False, True):
        check_batch(erst.ee00_batch(d1, d2, 0.40909, 1e-5, parallel=parallel), erref["ee00"], "ee00", parallel)
        for name in ("ee00a", "ee00b", "ee06a", "eect00", "eqeq94"):
            check_batch(getattr(erst, f"{name}_batch")(d1, d2, parallel=parallel), erref[name], name, parallel)
        for name in ("era00", "gmst82", "gst00b", "gst94"):
            check_batch(getattr(erst, f"{name}_batch")(ut1, ut2, parallel=parallel), erref[name], name, parallel)
        for name in ("gmst00", "gmst06", "gst00a", "gst06a"):
            check_batch(getattr(erst, f"{name}_batch")(ut1, ut2, d1, d2, parallel=parallel), erref[name], name, parallel)

    # 5. fundargs
    faref = ref["fundargs"]
    for parallel in (False, True):
        for name, exp_bits in faref.items():
            check_batch(getattr(fundargs, f"{name}_batch")(t_arr, parallel=parallel), exp_bits, name, parallel)

    # 6. pnp
    pref = ref["pnp"]
    assert_bit_exact(np.array(pnp.bi00(), dtype=np.float64), pref["bi00"], "bi00")
    for k, m in enumerate(pnp.bp00(f_d1, f_d2)):
        assert_bit_exact(m, pref["bp00"][k], f"bp00.{k}")
    for k, m in enumerate(pnp.bp06(f_d1, f_d2)):
        assert_bit_exact(m, pref["bp06"][k], f"bp06.{k}")
    x0, y0 = pnp.bpn2xy(rnpb)
    assert_bit_exact(np.array([x0, y0], dtype=np.float64), pref["bpn2xy"], "bpn2xy")
    assert_bit_exact(pnp.c2ibpn(f_d1, f_d2, rnpb), pref["c2ibpn"], "c2ibpn")
    rpom = pnp.pom00(float(xp[0]), float(yp[0]), pnp.sp00(f_d1, f_d2))
    c2i = pnp.c2i06a(f_d1, f_d2)
    assert_bit_exact(pnp.c2tcio(c2i, erst.era00(f_d1, f_d2), rpom), pref["c2tcio"], "c2tcio")
    assert_bit_exact(pnp.c2teqx(rnpb, erst.gst06(f_d1, f_d2, f_d1, f_d2, rnpb), rpom), pref["c2teqx"], "c2teqx")
    assert_scalar_bits(pnp.eors(rnpb, pnp.s06(f_d1, f_d2, x0, y0)), pref["eors"], "eors")
    assert_bit_exact(pnp.ltpecl(f_epj), pref["ltpecl"], "ltpecl")
    assert_bit_exact(pnp.ltpequ(f_epj), pref["ltpequ"], "ltpequ")
    assert_bit_exact(np.array(pnp.p06e(f_d1, f_d2), dtype=np.float64), pref["p06e"], "p06e")
    pn00_o = pnp.pn00(f_d1, f_d2, 1e-5, -2e-5)
    assert_scalar_bits(pn00_o[0], pref["pn00_epsa"], "pn00.epsa")
    assert_bit_exact(pn00_o[5], pref["pn00_rbpn"], "pn00.rbpn")
    pn00a_o = pnp.pn00a(f_d1, f_d2)
    assert_bit_exact(np.array(pn00a_o[:3], dtype=np.float64), pref["pn00a_f"], "pn00a.f")
    assert_bit_exact(pn00a_o[7], pref["pn00a_rbpn"], "pn00a.rbpn")
    pn00b_o = pnp.pn00b(f_d1, f_d2)
    assert_bit_exact(np.array(pn00b_o[:3], dtype=np.float64), pref["pn00b_f"], "pn00b.f")
    assert_bit_exact(pn00b_o[7], pref["pn00b_rbpn"], "pn00b.rbpn")
    pn06_o = pnp.pn06(f_d1, f_d2, 1e-5, -2e-5)
    assert_scalar_bits(pn06_o[0], pref["pn06_epsa"], "pn06.epsa")
    assert_bit_exact(pn06_o[5], pref["pn06_rbpn"], "pn06.rbpn")
    pn06a_o = pnp.pn06a(f_d1, f_d2)
    assert_bit_exact(np.array(pn06a_o[:3], dtype=np.float64), pref["pn06a_f"], "pn06a.f")
    assert_bit_exact(pn06a_o[7], pref["pn06a_rbpn"], "pn06a.rbpn")

    for parallel in (False, True):
        check_batch(pnp.c2t06a_batch(d1, d2, ut1, ut2, xp, yp, parallel=parallel), pref["c2t06a"], "c2t06a", parallel)
        check_batch(pnp.c2i06a_batch(d1, d2, parallel=parallel), pref["c2i06a"], "c2i06a", parallel)
        check_batch(pnp.pnm06a_batch(d1, d2, parallel=parallel), pref["pnm06a"], "pnm06a", parallel)
        sp_o = pnp.sp00_batch(d1, d2, parallel=parallel)
        check_batch(sp_o, pref["sp00"], "sp00", parallel)
        check_batch(pnp.pom00_batch(xp, yp, sp_o, parallel=parallel), pref["pom00"], "pom00", parallel)
        check_batch(pnp.c2tpe_batch(d1, d2, ut1, ut2, 1e-5, -2e-5, xp, yp, parallel=parallel), pref["c2tpe"], "c2tpe", parallel)
        check_batch(pnp.c2txy_batch(d1, d2, ut1, ut2, 1e-3, -1e-3, xp, yp, parallel=parallel), pref["c2txy"], "c2txy", parallel)
        pfw_o = pnp.pfw06_batch(d1, d2, parallel=parallel)
        for k in range(4):
            check_batch(pfw_o[k], pref["pfw06"][k], f"pfw06.{k}", parallel)
        check_batch(pnp.fw2m_batch(*pfw_o, parallel=parallel), pref["fw2m"], "fw2m", parallel)
        check_batch(pnp.ltp_batch(epj, parallel=parallel), pref["ltp"], "ltp", parallel)
        nut_o = pnp.nut06a_batch(d1, d2, parallel=parallel)
        check_batch(nut_o[0], pref["nut06a"][0], "nut06a.0", parallel)
        check_batch(nut_o[1], pref["nut06a"][1], "nut06a.1", parallel)
        xys_o = pnp.xys06a_batch(d1, d2, parallel=parallel)
        for k in range(3):
            check_batch(xys_o[k], pref["xys06a"][k], f"xys06a.{k}", parallel)
        pr_o = pnp.prec76_batch(2400000.5, 45000.0, d1, d2, parallel=parallel)
        for k in range(3):
            check_batch(pr_o[k], pref["prec76"][k], f"prec76.{k}", parallel)
        check_batch(pnp.eo06a_batch(d1, d2, parallel=parallel), pref["eo06a"], "eo06a", parallel)
        check_batch(pnp.s06_batch(d1, d2, xys_o[0], xys_o[1], parallel=parallel), pref["s06"], "s06", parallel)

    # 7. projection
    pjref = ref["projection"]
    a_near = 1.1 + 0.05 * b2
    b_near = 0.4 + 0.05 * (b1 / 2.0)
    v0_ref = vm.s2c(1.1, 0.4)
    v_ref = vm.s2c(1.12, 0.43)
    xe = projection.tpxev(v_ref, v0_ref)
    assert_scalar_bits(xe[0], pjref["tpxev"][0], "tpxev.0")
    assert_scalar_bits(xe[1], pjref["tpxev"][1], "tpxev.1")
    assert xe[2] == pjref["tpxev"][2]
    assert_bit_exact(projection.tpstv(0.02, 0.03, v0_ref), pjref["tpstv"], "tpstv")
    orv = projection.tporv(0.02, 0.03, v_ref)
    assert_bit_exact(orv[0], pjref["tporv"][0], "tporv.0")
    assert_bit_exact(orv[1], pjref["tporv"][1], "tporv.1")
    assert orv[2] == pjref["tporv"][2]
    for parallel in (False, True):
        tx_0, tx_1, tx_st = projection.tpxes_batch(a_near, b_near, 1.1, 0.4, parallel=parallel)
        check_batch(tx_0, pjref["tpxes"][0], "tpxes.0", parallel)
        check_batch(tx_1, pjref["tpxes"][1], "tpxes.1", parallel)
        assert tx_st.tolist() == pjref["tpxes"][2]
        ts_0, ts_1 = projection.tpsts_batch(xi_arr, eta_arr, 1.1, 0.4, parallel=parallel)
        check_batch(ts_0, pjref["tpsts"][0], "tpsts.0", parallel)
        check_batch(ts_1, pjref["tpsts"][1], "tpsts.1", parallel)
        to = projection.tpors_batch(xi_arr, eta_arr, a_near, b_near, parallel=parallel)
        for k in range(4):
            check_batch(to[k], pjref["tpors"][k], f"tpors.{k}", parallel)
        assert to[4].tolist() == pjref["tpors"][4]

    # 8. star
    sref = ref["star"]
    hr, hs = star.fk5hip()
    assert_bit_exact(hr, sref["fk5hip"][0], "fk5hip.0")
    assert_bit_exact(hs, sref["fk5hip"][1], "fk5hip.1")
    for parallel in (False, True):
        for (name, res) in (
            ("fk425", star.fk425_batch(a1, b1, pmr, pmd, px, rv, parallel=parallel)),
            ("fk45z", star.fk45z_batch(a1, b1, epj, parallel=parallel)),
            ("fk524", star.fk524_batch(a1, b1, pmr, pmd, px, rv, parallel=parallel)),
            ("fk52h", star.fk52h_batch(a1, b1, pmr, pmd, px, rv, parallel=parallel)),
            ("fk54z", star.fk54z_batch(a1, b1, epj, parallel=parallel)),
            ("fk5hz_fixed", star.fk5hz_batch(a1, b1, f_d1, f_d2, parallel=parallel)),
            ("fk5hz_var", star.fk5hz_batch(a1, b1, d1, d2, parallel=parallel)),
            ("h2fk5", star.h2fk5_batch(a1, b1, pmr, pmd, px, rv, parallel=parallel)),
            ("hfk5z_fixed", star.hfk5z_batch(a1, b1, f_d1, f_d2, parallel=parallel)),
            ("hfk5z_var", star.hfk5z_batch(a1, b1, d1, d2, parallel=parallel)),
        ):
            for k, arr_out in enumerate(res):
                check_batch(arr_out, sref[name][k], f"{name}.{k}", parallel)

    # 9. vm
    vref = ref["vm"]
    for parallel in (False, True):
        check_batch(vm.anp_batch(a2 * 3.0, parallel=parallel), vref["anp"], "anp", parallel)
        check_batch(vm.anpm_batch(a2 * 3.0, parallel=parallel), vref["anpm"], "anpm", parallel)
        check_batch(vm.seps_batch(a1, b1, a2, b2, parallel=parallel), vref["seps"], "seps", parallel)

    af_v = vm.af2a("-", 12, 31, 10.3965)
    tf_v = vm.tf2a("+", 14, 34, 16.81183)
    assert_scalar_bits(af_v, vref["af2a"], "af2a")
    assert_scalar_bits(tf_v, vref["tf2a"], "tf2a")
    a2a = vm.a2af(6, af_v)
    a2t = vm.a2tf(7, tf_v)
    d2t = vm.d2tf(4, 0.61803398875)
    assert [a2a[0], list(a2a[1])] == vref["a2af"]
    assert [a2t[0], list(a2t[1])] == vref["a2tf"]
    assert [d2t[0], list(d2t[1])] == vref["d2tf"]

    va = [1.2, -0.4, 0.7]
    vb = [-0.3, 0.9, 1.5]
    pva = [[1.2, -0.4, 0.7], [0.01, -0.02, 0.03]]
    pvb = [[-0.3, 0.9, 1.5], [-0.02, 0.01, 0.04]]
    rm = vm.rz(0.5, vm.ry(-0.2, vm.rx(0.3, vm.ir())))
    assert_bit_exact(rm, vref["rm"], "vm.rm")
    assert_bit_exact(vm.tr(rm), vref["tr"], "vm.tr")
    assert_bit_exact(vm.rxr(rm, rnpb), vref["rxr"], "vm.rxr")
    assert_bit_exact(vm.rv2m([0.01, -0.02, 0.03]), vref["rv2m"], "vm.rv2m")
    assert_bit_exact(vm.rxp(rm, va), vref["rxp"], "vm.rxp")
    assert_bit_exact(vm.trxp(rm, va), vref["trxp"], "vm.trxp")
    assert_bit_exact(vm.rxpv(rm, pva), vref["rxpv"], "vm.rxpv")
    assert_bit_exact(vm.trxpv(rm, pva), vref["trxpv"], "vm.trxpv")
    assert_bit_exact(np.array(vm.c2s(va), dtype=np.float64), vref["c2s"], "vm.c2s")
    assert_bit_exact(vm.s2c(1.1, 0.4), vref["s2c"], "vm.s2c")
    assert_bit_exact(np.array(vm.pv2s(pva), dtype=np.float64), vref["pv2s"], "vm.pv2s")
    assert_bit_exact(vm.s2pv(1.1, 0.4, 2.5, 0.01, -0.02, 0.03), vref["s2pv"], "vm.s2pv")
    assert_scalar_bits(vm.pdp(va, vb), vref["pdp"], "vm.pdp")
    assert_scalar_bits(vm.pm(va), vref["pm"], "vm.pm")
    pn_r, pn_u = vm.pn(va)
    assert_scalar_bits(pn_r, vref["pn_r"], "vm.pn.r")
    assert_bit_exact(pn_u, vref["pn_u"], "vm.pn.u")
    assert_bit_exact(vm.ppp(va, vb), vref["ppp"], "vm.ppp")
    assert_bit_exact(vm.pmp(va, vb), vref["pmp"], "vm.pmp")
    assert_bit_exact(vm.ppsp(va, 2.5, vb), vref["ppsp"], "vm.ppsp")
    assert_bit_exact(vm.pxp(va, vb), vref["pxp"], "vm.pxp")
    assert_bit_exact(vm.sxp(2.5, va), vref["sxp"], "vm.sxp")
    assert_bit_exact(vm.pvppv(pva, pvb), vref["pvppv"], "vm.pvppv")
    assert_bit_exact(vm.pvmpv(pva, pvb), vref["pvmpv"], "vm.pvmpv")
    assert_bit_exact(vm.pvu(12.5, pva), vref["pvu"], "vm.pvu")
    assert_scalar_bits(vm.sepp(va, vb), vref["sepp"], "vm.sepp")
