import importlib
import ast
from pathlib import Path
import numpy as np

import sofars
from sofars import (
    astro,
    cal,
    consts,
    coords,
    eph,
    erst,
    fundargs,
    pnp,
    projection,
    star,
    ts,
    vm,
)


def _read_py_all(mod_name: str) -> list[str]:
    py_path = Path(__file__).resolve().parents[1] / "python" / "sofars" / f"{mod_name}.py"
    tree = ast.parse(py_path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__all__":
                    val = ast.literal_eval(node.value)
                    assert isinstance(val, list)
                    return [str(x) for x in val]
    raise AssertionError(f"Missing __all__ in {py_path}")


def _read_pyi_all(mod_name: str) -> list[str]:
    pyi_path = Path(__file__).resolve().parents[1] / "python" / "sofars" / f"{mod_name}.pyi"
    tree = ast.parse(pyi_path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__all__":
                    val = ast.literal_eval(node.value)
                    assert isinstance(val, list)
                    return [str(x) for x in val]
    raise AssertionError(f"Missing __all__ in {pyi_path}")


def test_all_twelve_modules_exports_and_sofa_naming() -> None:
    expected_counts = {
        "__init__": 16,
        "consts": 33,
        "ts": 37,
        "astro": 55,
        "cal": 11,
        "coords": 25,
        "eph": 6,
        "erst": 29,
        "fundargs": 28,
        "pnp": 112,
        "projection": 9,
        "star": 17,
        "vm": 41,
    }
    assert set(sofars.__all__) == set(_read_pyi_all("__init__"))
    assert len(sofars.__all__) == expected_counts["__init__"]

    submods = {
        "consts": consts,
        "ts": ts,
        "astro": astro,
        "cal": cal,
        "coords": coords,
        "eph": eph,
        "erst": erst,
        "fundargs": fundargs,
        "pnp": pnp,
        "projection": projection,
        "star": star,
        "vm": vm,
    }
    for name, mod in submods.items():
        py_all = _read_py_all(name)
        pyi_all = _read_pyi_all(name)
        assert mod.__all__ == py_all == pyi_all
        assert len(mod.__all__) == expected_counts[name], f"Unexpected count for {name}"
        for sym in mod.__all__:
            assert hasattr(mod, sym), f"{name}.{sym} missing"
            low = sym.lower()
            assert not low.startswith("iau"), f"SOFA prefix leaked: {name}.{sym}"
            assert not low.startswith("sofa"), f"SOFA prefix leaked: {name}.{sym}"
        # Ensure dynamic import matches
        imported = importlib.import_module(f"sofars.{name}")
        assert imported is mod


def test_cal_canonical_all_exports() -> None:
    called: set[str] = set()
    dj1, dj2 = 2456384.5, 0.969254051
    arr1 = np.array([dj1, dj1 + 1.0], dtype=np.float64)
    arr2 = np.array([dj2, 0.25], dtype=np.float64)
    earr = np.array([2000.0, 2024.5], dtype=np.float64)

    y1, m1 = cal.cal2jd(2013, 4, 2)
    called.add("cal2jd")
    assert y1 == 2400000.5 and abs(m1 - 56384.0) < 1e-12

    iy, im, id_, fd = cal.jd2cal(dj1, dj2)
    called.add("jd2cal")
    assert (iy, im, id_) == (2013, 4, 2) and 0.0 <= fd < 1.0

    iy2, im2, id2, frac, st = cal.jdcalf(4, dj1, dj2)
    called.add("jdcalf")
    assert (iy2, im2, id2, st) == (2013, 4, 2, 0) and 0 <= frac < 10000

    b_s = cal.epb(dj1, dj2)
    called.add("epb")
    b_arr = cal.epb_batch(arr1, arr2)
    called.add("epb_batch")
    assert b_arr.shape == (2,) and b_arr[0] == b_s

    bd1, bd2 = cal.epb2jd(2000.0)
    called.add("epb2jd")
    bd1_a, bd2_a = cal.epb2jd_batch(earr)
    called.add("epb2jd_batch")
    assert bd1_a.shape == (2,) and bd2_a.shape == (2,)
    assert bd1_a[0] == bd1 and bd2_a[0] == bd2
    assert bd1 == 2400000.5 and abs(bd2 - 51544.0333981) < 1e-6

    j_s = cal.epj(dj1, dj2)
    called.add("epj")
    j_arr = cal.epj_batch(arr1, arr2)
    called.add("epj_batch")
    assert j_arr.shape == (2,) and j_arr[0] == j_s

    jd_a, jd_b = cal.epj2jd(2000.0)
    called.add("epj2jd")
    assert (jd_a, jd_b) == (2400000.5, 51544.5)
    jd_a_a, jd_b_a = cal.epj2jd_batch(earr)
    called.add("epj2jd_batch")
    assert jd_a_a[0] == jd_a and jd_b_a[0] == jd_b

    assert called == set(cal.__all__)


def test_coords_canonical_all_exports() -> None:
    called: set[str] = set()
    d1, d2 = 2456384.5, 0.5
    d1a = np.array([d1, d1], dtype=np.float64)
    d2a = np.array([d2, 0.75], dtype=np.float64)
    epja = np.array([2000.0, 2020.0], dtype=np.float64)
    a1 = np.array([1.1, 2.2], dtype=np.float64)
    a2 = np.array([-0.3, 0.4], dtype=np.float64)

    ha, dec = coords.ae2hd(1.1, 0.5, 0.7)
    called.add("ae2hd")
    ha_a, dec_a = coords.ae2hd_batch(a1, 0.5, 0.7)
    called.add("ae2hd_batch")
    assert ha_a[0] == ha and dec_a[0] == dec

    az, el = coords.hd2ae(ha, dec, 0.7)
    called.add("hd2ae")
    az_a, el_a = coords.hd2ae_batch(np.array([ha, -0.5]), np.array([dec, 0.2]), 0.7)
    called.add("hd2ae_batch")
    assert abs(az - 1.1) < 1e-12 and abs(el - 0.5) < 1e-12 and az_a.shape == (2,)

    pa = coords.hd2pa(0.3, 0.4, 0.7)
    called.add("hd2pa")
    pa_a = coords.hd2pa_batch(np.array([0.3, -0.3]), 0.4, 0.7)
    called.add("hd2pa_batch")
    assert pa_a[0] == pa

    rm = coords.ecm06(d1, d2)
    called.add("ecm06")
    assert rm.shape == (3, 3)

    dl, db = coords.eqec06(d1, d2, 1.1, -0.3)
    called.add("eqec06")
    dl_f, db_f = coords.eqec06_batch(d1, d2, a1, a2)
    called.add("eqec06_batch")
    dl_v, _ = coords.eqec06_batch(d1a, d2a, a1, a2)
    assert dl_f[0] == dl and db_f[0] == db and dl_v[0] == dl

    ra_r, dec_r = coords.eceq06(d1, d2, dl, db)
    called.add("eceq06")
    assert abs(ra_r - 1.1) < 1e-12 and abs(dec_r - (-0.3)) < 1e-12
    r_a, _ = coords.eceq06_batch(d1, d2, a1, a2)
    called.add("eceq06_batch")
    assert r_a.shape == (2,)

    gl, gb = coords.icrs2g(1.1, -0.3)
    called.add("icrs2g")
    gl_a, gb_a = coords.icrs2g_batch(a1, a2)
    called.add("icrs2g_batch")
    assert gl_a[0] == gl and gb_a[0] == gb

    ir_a, ir_d = coords.g2icrs(gl, gb)
    called.add("g2icrs")
    assert abs(ir_a - 1.1) < 1e-12 and abs(ir_d - (-0.3)) < 1e-12
    ir_aa, _ = coords.g2icrs_batch(a1, a2)
    called.add("g2icrs_batch")
    assert ir_aa.shape == (2,)

    lm = coords.ltecm(2000.0)
    called.add("ltecm")
    assert lm.shape == (3, 3)

    ldl, ldb = coords.lteqec(2000.0, 1.1, -0.3)
    called.add("lteqec")
    ldl_f, ldb_f = coords.lteqec_batch(2000.0, a1, a2)
    called.add("lteqec_batch")
    assert ldl_f[0] == ldl and ldb_f[0] == ldb

    lra, ldec = coords.lteceq(2000.0, ldl, ldb)
    called.add("lteceq")
    assert abs(lra - 1.1) < 1e-12 and abs(ldec - (-0.3)) < 1e-12
    lra_a, _ = coords.lteceq_batch(epja, a1, a2)
    called.add("lteceq_batch")
    assert lra_a.shape == (2,)

    a_ell, f_ell = coords.eform(consts.WGS84)
    called.add("eform")
    xyz = coords.gd2gc(consts.WGS84, -0.5, 0.7, 1000.0)
    called.add("gd2gc")
    xyz_e = coords.gd2gce(a_ell, f_ell, -0.5, 0.7, 1000.0)
    called.add("gd2gce")
    np.testing.assert_array_equal(xyz, xyz_e)
    lon, lat, h = coords.gc2gd(consts.WGS84, xyz)
    called.add("gc2gd")
    lon_e, lat_e, h_e = coords.gc2gde(a_ell, f_ell, xyz)
    called.add("gc2gde")
    assert (lon, lat, h) == (lon_e, lat_e, h_e)
    assert abs(lon - (-0.5)) < 1e-12 and abs(lat - 0.7) < 1e-12 and abs(h - 1000.0) < 1e-8

    assert called == set(coords.__all__)


def test_eph_erst_fundargs_canonical_all_exports() -> None:
    d1, d2 = 2456384.5, 0.5
    d1a = np.array([d1, d1 + 10.0], dtype=np.float64)
    d2a = np.array([d2, 0.25], dtype=np.float64)

    # eph
    eph_called: set[str] = set()
    pvh, pvb = eph.epv00(d1, d2)
    eph_called.add("epv00")
    assert pvh.shape == (2, 3) and pvb.shape == (2, 3)
    pvh_b, pvb_b = eph.epv00_batch(d1a, d2a)
    eph_called.add("epv00_batch")
    assert pvh_b.shape == (2, 2, 3) and pvb_b.shape == (2, 2, 3)

    mpv = eph.moon98(d1, d2)
    eph_called.add("moon98")
    mpv_b = eph.moon98_batch(d1a, d2a)
    eph_called.add("moon98_batch")
    assert mpv.shape == (2, 3) and mpv_b.shape == (2, 2, 3)

    ppv, pst = eph.plan94(d1, d2, 3)
    eph_called.add("plan94")
    ppv_b, pst_b = eph.plan94_batch(d1a, d2a, 3)
    eph_called.add("plan94_batch")
    assert ppv.shape == (2, 3) and pst == 0 and ppv_b.shape == (2, 2, 3) and pst_b.dtype == np.int32
    assert eph_called == set(eph.__all__)

    # erst
    erst_called: set[str] = set()
    for name in ("ee00a", "ee00b", "ee06a", "eect00", "eqeq94", "era00", "gmst82", "gst00b", "gst94"):
        s_fn = getattr(erst, name)
        b_fn = getattr(erst, f"{name}_batch")
        v = s_fn(d1, d2)
        bv = b_fn(d1a, d2a)
        assert isinstance(v, float) and bv.shape == (2,) and bv[0] == v
        erst_called.update((name, f"{name}_batch"))

    v0 = erst.ee00(d1, d2, 0.40909, 1e-5)
    b0 = erst.ee00_batch(d1a, d2a, 0.40909, 1e-5)
    assert b0[0] == v0
    erst_called.update(("ee00", "ee00_batch"))

    for name in ("gmst00", "gmst06", "gst00a", "gst06a"):
        s_fn = getattr(erst, name)
        b_fn = getattr(erst, f"{name}_batch")
        v = s_fn(d1, d2, d1, d2)
        bv = b_fn(d1a, d2a, d1a, d2a)
        assert bv.shape == (2,) and bv[0] == v
        erst_called.update((name, f"{name}_batch"))

    rnpb = pnp.pnm06a(d1, d2)
    assert isinstance(erst.gst06(d1, d2, d1, d2, rnpb), float)
    erst_called.add("gst06")
    assert erst_called == set(erst.__all__)

    # fundargs
    fa_called: set[str] = set()
    t_arr = np.array([0.1, -0.2], dtype=np.float64)
    for name in (
        "fad03", "fae03", "faf03", "faju03", "fal03", "falp03", "fama03",
        "fame03", "fane03", "faom03", "fapa03", "fasa03", "faur03", "fave03",
    ):
        s_fn = getattr(fundargs, name)
        b_fn = getattr(fundargs, f"{name}_batch")
        sv = s_fn(0.1)
        bv = b_fn(t_arr)
        assert bv.shape == (2,) and bv[0] == sv
        fa_called.update((name, f"{name}_batch"))
    assert fa_called == set(fundargs.__all__)


def test_pnp_projection_star_vm_canonical_all_exports() -> None:
    d1, d2 = 2456384.5, 0.5
    d1a = np.array([d1, d1 + 10.0], dtype=np.float64)
    d2a = np.array([d2, 0.25], dtype=np.float64)
    x_a = np.array([1e-3, -1e-3], dtype=np.float64)

    # pnp
    pnp_called: set[str] = set()
    assert len(pnp.bi00()) == 3
    pnp_called.add("bi00")
    assert len(pnp.bp00(d1, d2)) == 3 and pnp.bp06(d1, d2)[0].shape == (3, 3)
    pnp_called.update(("bp00", "bp06"))
    rnpb = pnp.pnm06a(d1, d2)
    x0, y0 = pnp.bpn2xy(rnpb)
    assert pnp.c2ibpn(d1, d2, rnpb).shape == (3, 3)
    rpom = pnp.pom00(1e-7, 2e-7, pnp.sp00(d1, d2))
    rc2i = pnp.c2i06a(d1, d2)
    assert pnp.c2tcio(rc2i, erst.era00(d1, d2), rpom).shape == (3, 3)
    assert pnp.c2teqx(rnpb, erst.gst06a(d1, d2, d1, d2), rpom).shape == (3, 3)
    assert isinstance(pnp.eors(rnpb, pnp.s06(d1, d2, x0, y0)), float)
    assert pnp.ltpecl(2000.0).shape == (3,) and pnp.ltpequ(2000.0).shape == (3,)
    assert len(pnp.p06e(d1, d2)) == 16
    assert len(pnp.pn00(d1, d2, 1e-5, -2e-5)) == 6
    assert len(pnp.pn00a(d1, d2)) == 8 and len(pnp.pn00b(d1, d2)) == 8
    assert len(pnp.pn06(d1, d2, 1e-5, -2e-5)) == 6 and len(pnp.pn06a(d1, d2)) == 8
    pnp_called.update((
        "bpn2xy", "c2ibpn", "c2tcio", "c2teqx", "eors",
        "ltpecl", "ltpequ", "p06e", "pn00", "pn00a", "pn00b", "pn06", "pn06a",
    ))

    for name in (
        "eo06a", "s00a", "s06a", "s00b", "obl06", "obl80", "sp00",
        "nut00a", "nut06a", "xy06", "nut00b", "nut80", "pr00",
        "xys00a", "xys06a", "xys00b", "pb06", "pfw06",
    ):
        assert hasattr(pnp, name) and hasattr(pnp, f"{name}_batch")
        _ = getattr(pnp, name)(d1, d2)
        _ = getattr(pnp, f"{name}_batch")(d1a, d2a)
        pnp_called.update((name, f"{name}_batch"))

    for name in ("s00", "s06", "c2ixy"):
        _ = getattr(pnp, name)(d1, d2, 1e-3, -1e-3)
        _ = getattr(pnp, f"{name}_batch")(d1a, d2a, x_a, 0.0)
        pnp_called.update((name, f"{name}_batch"))

    _ = pnp.fw2xy(0.1, 0.2, 0.3, 0.4)
    _ = pnp.fw2xy_batch(np.array([0.1, 0.2]), 0.2, 0.3, 0.4)
    _ = pnp.fw2m(0.1, 0.2, 0.3, 0.4)
    assert pnp.fw2m_batch(np.array([0.1, 0.2]), 0.2, 0.3, 0.4).shape == (2, 3, 3)
    _ = pnp.prec76(2400000.5, 45000.0, d1, d2)
    _ = pnp.prec76_batch(2400000.5, 45000.0, d1a, d2a)
    pnp_called.update(("fw2xy", "fw2xy_batch", "fw2m", "fw2m_batch", "prec76", "prec76_batch"))

    for name in (
        "c2i00a", "c2i00b", "c2i06a", "num00a", "num00b", "num06a",
        "nutm80", "pmat00", "pmat06", "pmat76", "pnm00a", "pnm00b", "pnm06a", "pnm80",
    ):
        m = getattr(pnp, name)(d1, d2)
        mb = getattr(pnp, f"{name}_batch")(d1a, d2a)
        assert m.shape == (3, 3) and mb.shape == (2, 3, 3)
        np.testing.assert_array_equal(m, mb[0])
        pnp_called.update((name, f"{name}_batch"))

    for name in ("ltp", "ltpb"):
        m = getattr(pnp, name)(2000.0)
        mb = getattr(pnp, f"{name}_batch")(np.array([2000.0, 2020.0]))
        assert m.shape == (3, 3) and mb.shape == (2, 3, 3)
        pnp_called.update((name, f"{name}_batch"))

    for (fn_name, args, b_args) in (
        ("c2ixys", (1e-3, -1e-3, 1e-6), (x_a, -1e-3, 1e-6)),
        ("numat", (0.4, 1e-5, -2e-5), (0.4, np.array([1e-5, 2e-5]), -2e-5)),
        ("pom00", (1e-7, 2e-7, 1e-9), (x_a, 2e-7, 1e-9)),
        ("c2t00a", (d1, d2, d1, d2, 1e-7, 2e-7), (d1a, d2a, d1, d2, 1e-7, 2e-7)),
        ("c2t00b", (d1, d2, d1, d2, 1e-7, 2e-7), (d1a, d2a, d1, d2, 1e-7, 2e-7)),
        ("c2t06a", (d1, d2, d1, d2, 1e-7, 2e-7), (d1a, d2a, d1, d2, 1e-7, 2e-7)),
        ("c2tpe", (d1, d2, d1, d2, 1e-5, -2e-5, 1e-7, 2e-7), (d1a, d2a, d1, d2, 1e-5, -2e-5, 1e-7, 2e-7)),
        ("c2txy", (d1, d2, d1, d2, 1e-3, -1e-3, 1e-7, 2e-7), (d1a, d2a, d1, d2, 1e-3, -1e-3, 1e-7, 2e-7)),
    ):
        assert getattr(pnp, fn_name)(*args).shape == (3, 3)
        assert getattr(pnp, f"{fn_name}_batch")(*b_args).shape == (2, 3, 3)
        pnp_called.update((fn_name, f"{fn_name}_batch"))

    assert pnp_called == set(pnp.__all__)

    # projection
    proj_called: set[str] = set()
    xi, eta, st = projection.tpxes(1.11, 0.42, 1.1, 0.4)
    assert st == 0
    xi_b, eta_b, st_b = projection.tpxes_batch(np.array([1.11, 1.12]), 0.42, 1.1, 0.4)
    assert st_b.dtype == np.int32 and xi_b[0] == xi and eta_b[0] == eta
    a_r, b_r = projection.tpsts(xi, eta, 1.1, 0.4)
    assert abs(a_r - 1.11) < 1e-12 and abs(b_r - 0.42) < 1e-12
    _, _ = projection.tpsts_batch(xi_b, eta_b, 1.1, 0.4)
    _ = projection.tpors(xi, eta, 1.11, 0.42)
    _ = projection.tpors_batch(xi_b, eta_b, 1.11, 0.42)
    v = vm.s2c(1.11, 0.42)
    v0 = vm.s2c(1.1, 0.4)
    assert projection.tpxev(v, v0)[2] == 0
    assert projection.tpstv(xi, eta, v0).shape == (3,)
    assert projection.tporv(xi, eta, v)[2] in (0, 1, 2)
    proj_called.update((
        "tpxes", "tpxes_batch", "tpsts", "tpsts_batch", "tpors", "tpors_batch",
        "tpxev", "tpstv", "tporv",
    ))
    assert proj_called == set(projection.__all__)

    # star
    star_called: set[str] = set()
    r5h, s5h = star.fk5hip()
    assert r5h.shape == (3, 3) and s5h.shape == (3,)
    star_called.add("fk5hip")
    ra = np.array([1.2, 3.4], dtype=np.float64)
    dec = np.array([0.3, -0.4], dtype=np.float64)
    _ = star.fk425(1.2, 0.3, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.fk425_batch(ra, dec, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.fk524(1.2, 0.3, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.fk524_batch(ra, dec, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.fk52h(1.2, 0.3, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.fk52h_batch(ra, dec, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.h2fk5(1.2, 0.3, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.h2fk5_batch(ra, dec, 1e-5, -1e-5, 0.05, 10.0)
    _ = star.fk45z(1.2, 0.3, 2000.0)
    _ = star.fk45z_batch(ra, dec, 2000.0)
    _ = star.fk54z(1.2, 0.3, 1980.0)
    _ = star.fk54z_batch(ra, dec, 1980.0)
    _ = star.fk5hz(1.2, 0.3, d1, d2)
    _ = star.fk5hz_batch(ra, dec, d1, d2)
    _ = star.hfk5z(1.2, 0.3, d1, d2)
    _ = star.hfk5z_batch(ra, dec, d1, d2)
    star_called.update((
        "fk425", "fk425_batch", "fk524", "fk524_batch", "fk52h", "fk52h_batch",
        "h2fk5", "h2fk5_batch", "fk45z", "fk45z_batch", "fk54z", "fk54z_batch",
        "fk5hz", "fk5hz_batch", "hfk5z", "hfk5z_batch",
    ))
    assert star_called == set(star.__all__)

    # vm (including non-mutating functional guarantees)
    vm_called: set[str] = set()
    va = np.array([1.2, -0.4, 0.7], dtype=np.float64)
    vb = np.array([-0.3, 0.9, 1.5], dtype=np.float64)
    pva = np.array([[1.2, -0.4, 0.7], [0.01, -0.02, 0.03]], dtype=np.float64)
    pvb = np.array([[-0.3, 0.9, 1.5], [-0.02, 0.01, 0.04]], dtype=np.float64)

    rm_init = vm.ir()
    rm_copy = rm_init.copy()
    rx_out = vm.rx(0.3, rm_init)
    ry_out = vm.ry(-0.2, rm_init)
    rz_out = vm.rz(0.5, rm_init)
    np.testing.assert_array_equal(rm_init, rm_copy)
    assert rx_out.shape == (3, 3) and ry_out.shape == (3, 3) and rz_out.shape == (3, 3)

    va_cp = vm.cp(va)
    np.testing.assert_array_equal(va, va_cp)
    rm_cr = vm.cr(rx_out)
    np.testing.assert_array_equal(rx_out, rm_cr)
    assert vm.tr(rx_out).shape == (3, 3)
    assert vm.zp().tolist() == [0.0, 0.0, 0.0]

    assert vm.a2af(4, 2.345)[0] == "+"
    assert vm.a2tf(4, -3.01234)[0] == "-"
    assert vm.d2tf(4, 0.5)[0] == "+"
    _ = vm.af2a("-", 12, 31, 10.3965)
    _ = vm.tf2a("+", 14, 34, 16.81183)
    _ = vm.anp(10.0)
    _ = vm.anp_batch(np.array([10.0, -1.0]))
    _ = vm.anpm(10.0)
    _ = vm.anpm_batch(np.array([10.0, -1.0]))
    _ = vm.c2s(va)
    _ = vm.pdp(va, vb)
    _ = vm.pm(va)
    _ = vm.pmp(va, vb)
    _ = vm.pn(va)
    _ = vm.ppp(va, vb)
    _ = vm.ppsp(va, 2.0, vb)
    _ = vm.pv2s(pva)
    _ = vm.pvmpv(pva, pvb)
    _ = vm.pvppv(pva, pvb)
    _ = vm.pvu(10.0, pva)
    _ = vm.pxp(va, vb)
    _ = vm.rv2m([0.01, -0.02, 0.03])
    _ = vm.rxp(rx_out, va)
    _ = vm.rxpv(rx_out, pva)
    _ = vm.rxr(rx_out, ry_out)
    _ = vm.s2c(1.1, 0.4)
    _ = vm.s2pv(1.1, 0.4, 2.5, 0.01, -0.02, 0.03)
    _ = vm.sepp(va, vb)
    _ = vm.seps(1.1, 0.4, 1.2, 0.5)
    _ = vm.seps_batch(np.array([1.1, 1.2]), 0.4, 1.2, 0.5)
    _ = vm.sxp(2.0, va)
    _ = vm.trxp(rx_out, va)
    _ = vm.trxpv(rx_out, pva)
    vm_called.update(vm.__all__)
    assert vm_called == set(vm.__all__)
