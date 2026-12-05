import math
import numpy as np
import pytest

import sofars
from sofars import Astrom, LdBody, astro, consts, ts


def assert_close(val: float, expected: float, tol: float, label: str = "") -> None:
    diff = abs(val - expected)
    assert diff <= tol, f"{label}: got {val:.17g}, expected {expected:.17g}, diff {diff:.3e} > {tol:.3e}"


def test_consts() -> None:
    assert_close(consts.DPI, math.pi, 1e-16, "DPI")
    assert_close(consts.D2PI, 2.0 * math.pi, 1e-16, "D2PI")
    assert consts.DJ00 == 2451545.0
    assert consts.WGS84 == 1
    assert consts.GRS80 == 2
    assert consts.WGS72 == 3
    assert len(consts.MTAB) == 12
    assert consts.MTAB[1] == 28


def test_ts_canonical() -> None:
    iy, im, id_, ihmsf = ts.d2dtf("UTC", 5, 2400000.5, 49533.99999)
    assert (iy, im, id_, ihmsf) == (1994, 6, 30, (23, 59, 60, 13599))

    assert_close(ts.dat(2003, 6, 1, 0.0), 32.0, 1e-12, "dat 2003")
    assert_close(ts.dat(2008, 1, 17, 0.0), 33.0, 1e-12, "dat 2008")
    assert_close(ts.dat(2017, 9, 1, 0.0), 37.0, 1e-12, "dat 2017")

    assert_close(ts.dtdb(2448939.5, 0.123, 0.76543, 5.0123, 5525.242, 3190.0), -0.1280368005936998991e-2, 1e-15, "dtdb")

    u1, u2 = ts.dtf2d("UTC", 1994, 6, 30, 23, 59, 60.13599)
    assert_close(u1 + u2, 2449534.49999, 1e-6, "dtf2d")

    t1, t2 = ts.taitt(2453750.5, 0.892482639)
    assert_close(t1, 2453750.5, 1e-6, "taitt t1")
    assert_close(t2, 0.892855139, 1e-12, "taitt t2")

    u1, u2 = ts.utctai(2453750.5, 0.892100694)
    assert_close(u1, 2453750.5, 1e-6, "utctai u1")
    assert_close(u2, 0.8924826384444444444, 1e-12, "utctai u2")

    u1, u2 = ts.utcut1(2453750.5, 0.892100694, 0.3341)
    assert_close(u1, 2453750.5, 1e-6, "utcut1 u1")
    assert_close(u2, 0.8921045608981481481, 1e-12, "utcut1 u2")

    u1, u2 = ts.taiutc(2453750.5, 0.892482639)
    assert_close(u1, 2453750.5, 1e-6, "taiutc u1")
    assert_close(u2, 0.8921006945555555556, 1e-12, "taiutc u2")

    b1, b2 = ts.tcbtdb(2453750.5, 0.893019599)
    assert_close(b1, 2453750.5, 1e-6, "tcbtdb b1")
    assert_close(b2, 0.8928551362746343397, 1e-12, "tcbtdb b2")

    t1, t2 = ts.tcgtt(2453750.5, 0.892862531)
    assert_close(t1, 2453750.5, 1e-6, "tcgtt t1")
    assert_close(t2, 0.8928551387488816828, 1e-12, "tcgtt t2")

    b1, b2 = ts.tdbtcb(2453750.5, 0.892855137)
    assert_close(b1, 2453750.5, 1e-6, "tdbtcb b1")
    assert_close(b2, 0.8930195997253656716, 1e-12, "tdbtcb b2")

    t1, t2 = ts.tdbtt(2453750.5, 0.892855137, -0.000201)
    assert_close(t1, 2453750.5, 1e-6, "tdbtt t1")
    assert_close(t2, 0.8928551393263888889, 1e-12, "tdbtt t2")

    a1, a2 = ts.tttai(2453750.5, 0.892482639)
    assert_close(a1, 2453750.5, 1e-6, "tttai a1")
    assert_close(a2, 0.892110139, 1e-12, "tttai a2")

    g1, g2 = ts.tttcg(2453750.5, 0.892482639)
    assert_close(g1, 2453750.5, 1e-6, "tttcg g1")
    assert_close(g2, 0.8924900312508587113, 1e-12, "tttcg g2")

    b1, b2 = ts.tttdb(2453750.5, 0.892855139, -0.000201)
    assert_close(b1, 2453750.5, 1e-6, "tttdb b1")
    assert_close(b2, 0.8928551366736111111, 1e-12, "tttdb b2")

    u1, u2 = ts.ttut1(2453750.5, 0.892855139, 64.8499)
    assert_close(u1, 2453750.5, 1e-6, "ttut1 u1")
    assert_close(u2, 0.8921045614537037037, 1e-12, "ttut1 u2")

    a1, a2 = ts.ut1tai(2453750.5, 0.892104561, -32.6659)
    assert_close(a1, 2453750.5, 1e-6, "ut1tai a1")
    assert_close(a2, 0.8924826385462962963, 1e-12, "ut1tai a2")

    t1, t2 = ts.ut1tt(2453750.5, 0.892104561, 64.8499)
    assert_close(t1, 2453750.5, 1e-6, "ut1tt t1")
    assert_close(t2, 0.8928551385462962963, 1e-12, "ut1tt t2")

    u1, u2 = ts.ut1utc(2453750.5, 0.892104561, 0.3341)
    assert_close(u1, 2453750.5, 1e-6, "ut1utc u1")
    assert_close(u2, 0.8921006941018518519, 1e-12, "ut1utc u2")

    u1, u2 = ts.taiut1(2453750.5, 0.892482639, -32.6659)
    assert_close(u1, 2453750.5, 1e-6, "taiut1 u1")
    assert_close(u2, 0.8921045614537037037, 1e-12, "taiut1 u2")


def test_astro_prep_and_transforms() -> None:
    utc1, utc2 = 2456384.5, 0.969254051
    dut1 = 0.1550675
    elong = -0.527800806
    phi = -1.2345856
    hm = 2738.0
    xp, yp = 2.47230737e-7, 1.82640464e-6
    phpa, tc, rh, wl = 731.0, 12.8, 0.59, 0.55

    astrom, eo = astro.apco13(utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl)
    assert isinstance(astrom, Astrom)
    assert_close(astrom.pmt, 13.25248468622475727, 1e-11, "apco13 pmt")
    assert_close(astrom.eral, 2.617608909189664000, 1e-12, "apco13 eral")
    assert_close(eo, -0.003020548354802412839, 1e-14, "apco13 eo")
    assert astrom.eb.shape == (3,)
    assert astrom.bpn.shape == (3, 3)

    aob, zob, hob, dob, rob, eo2 = astro.atco13(
        2.71, 0.174, 1e-5, 5e-6, 0.1, 55.0,
        utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    assert_close(aob, 0.9251774485485515207e-1, 1e-12, "atco13 aob")
    assert_close(zob, 1.407661405256499357, 1e-12, "atco13 zob")
    assert_close(hob, -0.9265154431529724692e-1, 1e-12, "atco13 hob")
    assert_close(dob, 0.1716626560072526200, 1e-12, "atco13 dob")
    assert_close(rob, 2.710260453504961012, 1e-12, "atco13 rob")
    assert_close(eo2, -0.003020548354802412839, 1e-14, "atco13 eo")

    ri, di, eo_i = astro.atci13(2.71, 0.174, 1e-5, 5e-6, 0.1, 55.0, 2456165.5, 0.401182685)
    assert_close(ri, 2.710121572968696744, 1e-12, "atci13 ri")
    assert_close(di, 0.1729371367219539137, 1e-12, "atci13 di")
    assert_close(eo_i, -0.002900618712657375647, 1e-14, "atci13 eo")

    astrom_ci, _ = astro.apci13(2456165.5, 0.401182685)
    ri_q, di_q = astro.atciq(2.71, 0.174, 1e-5, 5e-6, 0.1, 55.0, astrom_ci)
    assert_close(ri_q, 2.710121572968696744, 1e-12, "atciq ri")
    assert_close(di_q, 0.1729371367219539137, 1e-12, "atciq di")

    ri_qz, di_qz = astro.atciqz(2.71, 0.174, astrom_ci)
    assert_close(ri_qz, 2.709994899247256984, 1e-12, "atciqz ri")
    assert_close(di_qz, 0.1728740720984931891, 1e-12, "atciqz di")

    bodies = [
        LdBody(0.00028574, 3e-10, [[-7.81014427, -5.60956681, -1.98079819], [0.0030723249, -0.00406995477, -0.00181335842]]),
        LdBody(0.00095435, 3e-9, np.array([[0.738098796, 4.63658692, 1.9693136], [-0.00755816922, 0.00126913722, 0.000727999001]])),
        LdBody(1.0, 6e-6, [[-0.000712174377, -0.00230478303, -0.00105865966], [6.29235213e-6, -3.30888387e-7, -2.96486623e-7]]),
    ]
    ri_qn, di_qn = astro.atciqn(2.71, 0.174, 1e-5, 5e-6, 0.1, 55.0, astrom_ci, bodies)
    assert_close(ri_qn, 2.710122008104983335, 1e-12, "atciqn ri")
    assert_close(di_qn, 0.1729371916492767821, 1e-12, "atciqn di")

    rc_qn, dc_qn = astro.aticqn(2.709994899247599271, 0.1728740720983623469, astrom_ci, bodies)
    assert_close(rc_qn, 2.709999575033027333, 1e-12, "aticqn rc")
    assert_close(dc_qn, 0.1739999656316469990, 1e-12, "aticqn dc")

    rc_c, dc_c, eo_c = astro.atic13(2.710121572969038991, 0.1729371367218230438, 2456165.5, 0.401182685)
    assert_close(rc_c, 2.710126504531716819, 1e-12, "atic13 rc")
    assert_close(dc_c, 0.1740632537627034482, 1e-12, "atic13 dc")
    assert_close(eo_c, -0.002900618712657375647, 1e-14, "atic13 eo")

    aob_o, zob_o, hob_o, dob_o, rob_o = astro.atio13(
        2.710121572969038991, 0.1729371367218230438,
        utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    assert_close(aob_o, 0.9233952224895122499e-1, 1e-12, "atio13 aob")
    assert_close(zob_o, 1.407758704513549991, 1e-12, "atio13 zob")
    assert_close(hob_o, -0.9247619879881698140e-1, 1e-12, "atio13 hob")
    assert_close(dob_o, 0.1717653435756234676, 1e-12, "atio13 dob")
    assert_close(rob_o, 2.710085107988480746, 1e-12, "atio13 rob")

    ri_i, di_i = astro.atoi13(
        "R", 2.710085107986886201, 0.1717653435758265198,
        utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    assert_close(ri_i, 2.710121574447540810, 1e-12, "atoi13 ri")
    assert_close(di_i, 0.1729371839116608778, 1e-12, "atoi13 di")

    rc_oc, dc_oc = astro.atoc13(
        "A", 0.09233952224794989993, 1.407758704513722461,
        utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    assert_close(rc_oc, 2.709956744659734086, 1e-12, "atoc13 rc")
    assert_close(dc_oc, 0.1741696500898471366, 1e-12, "atoc13 dc")


def test_astro_helpers_and_space_motion() -> None:
    ppr = astro.ab(
        [-0.76321968546737951, -0.60869453983060384, -0.21676408580639883],
        [2.1044018893653786e-5, -8.9108923304429319e-5, -3.8633714797716569e-5],
        0.99980921395708788,
        0.99999999506209258,
    )
    assert_close(float(ppr[0]), -0.7631631094219556269, 1e-12, "ab[0]")
    assert_close(float(ppr[1]), -0.6087553082505590832, 1e-12, "ab[1]")
    assert_close(float(ppr[2]), -0.2167926269368471279, 1e-12, "ab[2]")

    ra2, dec2, pmr2, pmd2, px2, rv2, status = astro.pmsafe(
        1.234, 0.789, 1e-5, -2e-5, 1e-2, 10.0, 2400000.5, 48348.5625, 2400000.5, 51544.5
    )
    assert status == 0
    assert_close(ra2, 1.234087484501017061, 1e-12, "pmsafe ra2")
    assert_close(dec2, 0.7888249982450468567, 1e-12, "pmsafe dec2")
    assert_close(rv2, 10.38468380293920069, 1e-10, "pmsafe rv2")

    pv = astro.pvtob(2.0, 0.5, 3000.0, 1e-6, -0.5e-6, 1e-8, 5.0)
    assert pv.shape == (2, 3)
    assert_close(float(pv[0, 0]), 4225081.367071159207, 1e-5, "pvtob[0,0]")

    ra_p, dec_p, pmr_p, pmd_p, px_p, rv_p = astro.pvstar(
        [
            [126668.5912743160601, 2136.792716839935195, -245251.2339876830091],
            [-0.4051854035740712739e-2, -0.6253919754866173866e-2, 0.1189353719774107189e-1],
        ]
    )
    assert_close(ra_p, 0.01686756, 1e-12, "pvstar ra")
    assert_close(rv_p, -21.60000010107306010, 1e-11, "pvstar rv")

    pv_out, j_sp = astro.starpv(0.01686756, -1.093989828, -1.78323516e-5, 2.336024047e-6, 0.74723, -21.6)
    assert j_sp == 0
    assert pv_out.shape == (2, 3)
    assert_close(float(pv_out[0, 1]), 2136.792716839935195, 1e-12, "starpv pv[0,1]")

    assert sofars.__version__ == "0.1.0"


def test_remaining_astro_and_ts_batch() -> None:
    utc1, utc2 = 2456384.5, 0.969254051
    dut1 = 0.1550675
    elong, phi, hm = -0.527800806, -1.2345856, 2738.0
    xp, yp = 2.47230737e-7, 1.82640464e-6
    phpa, tc, rh, wl = 731.0, 12.8, 0.59, 0.55

    # apcs, apcs13, apio, apio13, refco
    ebpv = [
        [-0.974170438, -0.211520082, -0.0917583024],
        [0.00364365824, -0.0154287319, -0.00668922024],
    ]
    ehp = [-0.973458265, -0.209215307, -0.0906996477]
    pv_space = [
        [-1836024.09, 1056607.72, -5998795.26],
        [-77.0361767, -133.310856, 0.0971855934],
    ]
    a_cs = astro.apcs(2456384.5, 0.970031644, pv_space, ebpv, ehp)
    assert_close(a_cs.em, 0.9998233241709796859, 1e-12, "apcs em")
    a_cs13 = astro.apcs13(
        2456165.5, 0.401182685,
        [[-6241497.16, 401346.896, -1251136.04], [-29.264597, -455.021831, 0.0266151194]],
    )
    assert_close(a_cs13.em, 1.010428384373491095, 1e-12, "apcs13 em")

    refa, refb = astro.refco(phpa, tc, rh, wl)
    a_io = astro.apio(-3.01974337e-11, 3.14540971, elong, phi, hm, xp, yp, refa, refb)
    a_io13 = astro.apio13(utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl)
    assert_close(a_io.sphi, a_io13.sphi, 1e-15, "apio sphi")

    # atccq, aticq, atoiq and their _batch forms
    astrom_ci, _ = astro.apci13(2456165.5, 0.401182685)
    ra_q, da_q = astro.atccq(2.71, 0.174, 1e-5, 5e-6, 0.1, 55.0, astrom_ci)
    assert_close(ra_q, 2.710126504531372384, 1e-12, "atccq ra")

    rc_arr = np.array([2.71, 2.71], dtype=np.float64)
    dc_arr = np.array([0.174, 0.174], dtype=np.float64)
    ra_qb, da_qb = astro.atccq_batch(rc_arr, dc_arr, 1e-5, 5e-6, 0.1, 55.0, astrom_ci)
    assert ra_qb[0] == ra_q and da_qb[0] == da_q

    ri_qzb, di_qzb = astro.atciqz_batch(rc_arr, dc_arr, astrom_ci)
    ri_qz, di_qz = astro.atciqz(2.71, 0.174, astrom_ci)
    assert ri_qzb[0] == ri_qz and di_qzb[0] == di_qz

    ri_in = 2.710121572969038991
    di_in = 0.1729371367218230438
    rc_q, dc_q = astro.aticq(ri_in, di_in, astrom_ci)
    assert_close(rc_q, 2.710126504531716819, 1e-12, "aticq rc")
    rc_qb, dc_qb = astro.aticq_batch(np.array([ri_in]), np.array([di_in]), astrom_ci)
    assert rc_qb[0] == rc_q and dc_qb[0] == dc_q

    bodies = [
        LdBody(0.00028574, 3e-10, [[-7.81014427, -5.60956681, -1.98079819], [0.0030723249, -0.00406995477, -0.00181335842]]),
        LdBody(1.0, 6e-6, [[-0.000712174377, -0.00230478303, -0.00105865966], [6.29235213e-6, -3.30888387e-7, -2.96486623e-7]]),
    ]
    rc_qnb, dc_qnb = astro.aticqn_batch(
        np.array([2.709994899247599271]), np.array([0.1728740720983623469]), astrom_ci, bodies
    )
    rc_qn, dc_qn = astro.aticqn(2.709994899247599271, 0.1728740720983623469, astrom_ci, bodies)
    assert rc_qnb[0] == rc_qn and dc_qnb[0] == dc_qn

    atio_b = astro.atio13_batch(
        np.array([ri_in]), np.array([di_in]),
        utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
    )
    atio_s = astro.atio13(ri_in, di_in, utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl)
    for k in range(5):
        assert atio_b[k][0] == atio_s[k]

    ri_oi, di_oi = astro.atoiq("R", 2.710085107986886201, 0.1717653435758265198, a_io13)
    ri_oib, di_oib = astro.atoiq_batch(
        "R", np.array([2.710085107986886201]), np.array([0.1717653435758265198]), a_io13
    )
    assert ri_oib[0] == ri_oi and di_oib[0] == di_oi

    # ldn, ldsun, pmpx, ld
    ld_out = astro.ld(
        0.00028574,
        [-0.763276255, -0.608633767, -0.216735543],
        [-0.763276255, -0.608633767, -0.216735543],
        [0.76700421, 0.605629598, 0.211937094],
        8.91276983,
        3e-10,
    )
    assert_close(float(ld_out[0]), -0.7632762548968159627, 1e-12, "ld[0]")

    ldn_out = astro.ldn(
        bodies,
        [-0.974170437, -0.2115201, -0.0917583114],
        [-0.763276255, -0.608633767, -0.216735543],
    )
    assert ldn_out.shape == (3,)

    ldsun_out = astro.ldsun(
        [-0.763276255, -0.608633767, -0.216735543],
        [-0.973644023, -0.20925523, -0.0907169552],
        0.999809214,
    )
    assert_close(float(ldsun_out[0]), -0.7632762580731413169, 1e-12, "ldsun[0]")

    pmpx_out = astro.pmpx(2.71, 0.174, 1e-5, 5e-6, 0.1, 55.0, astrom_ci.pmt, astrom_ci.eb)
    assert pmpx_out.shape == (3,)

    # All remaining ts_*_batch functions
    d1 = np.array([2453750.5, 2453751.5], dtype=np.float64)
    d2 = np.array([0.892482639, 0.5], dtype=np.float64)
    for fn in (
        ts.taiutc_batch, ts.tcbtdb_batch, ts.tcgtt_batch, ts.tdbtcb_batch,
        ts.tttai_batch, ts.tttcg_batch,
    ):
        o1, o2 = fn(d1, d2)
        assert o1.shape == (2,) and o2.shape == (2,)
    for fn3 in (
        ts.taiut1_batch, ts.tdbtt_batch, ts.ttut1_batch,
        ts.ut1tai_batch, ts.ut1tt_batch, ts.ut1utc_batch,
    ):
        o1, o2 = fn3(d1, d2, 0.3341)
        assert o1.shape == (2,) and o2.shape == (2,)

