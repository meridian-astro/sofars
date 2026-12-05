import os
import statistics
import time
from collections.abc import Callable

import erfa
import numpy as np

from sofars import astro, ts


def bench(fn: Callable[[], object], warmup: int = 2, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def main() -> None:
    print(f"CPU count: {os.cpu_count()}", flush=True)
    rng = np.random.default_rng(12345)

    utc1 = 2456384.5
    utc2 = 0.969254051
    dut1 = 0.1550675
    elong = -0.527800806
    phi = -1.2345856
    hm = 2738.0
    xp, yp = 2.47230737e-7, 1.82640464e-6
    phpa, tc, rh, wl = 731.0, 12.8, 0.59, 0.55

    s_astrom, _ = astro.apco13(utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl)
    e_astrom, _ = erfa.apco13(utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl)

    sizes = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
    for n in sizes:
        rc = rng.uniform(0.0, 6.28, n)
        dc = rng.uniform(-1.45, 1.45, n)
        pr = rng.uniform(-1e-5, 1e-5, n)
        pd = rng.uniform(-1e-5, 1e-5, n)
        px = rng.uniform(0.001, 0.2, n)
        rv = rng.uniform(-50.0, 50.0, n)
        ri = rng.uniform(0.0, 6.28, n)
        di = rng.uniform(-1.45, 1.45, n)
        u1 = np.full(n, utc1, dtype=np.float64)
        u2 = rng.uniform(0.0, 0.99, n)

        repeats = 3 if n >= 1_000_000 else 5
        warmup = 1 if n >= 1_000_000 else 2

        print(f"\n=== N = {n:,} ===", flush=True)
        cases: list[
            tuple[
                str,
                Callable[[], object] | None,
                Callable[[], object] | None,
                Callable[[], object] | None,
            ]
        ] = [
            (
                "atciq",
                lambda: erfa.atciq(rc, dc, pr, pd, px, rv, e_astrom),
                lambda: astro.atciq_batch(rc, dc, pr, pd, px, rv, s_astrom, parallel=False),
                lambda: astro.atciq_batch(rc, dc, pr, pd, px, rv, s_astrom, parallel=True),
            ),
            (
                "atioq",
                lambda: erfa.atioq(ri, di, e_astrom),
                lambda: astro.atioq_batch(ri, di, s_astrom, parallel=False),
                lambda: astro.atioq_batch(ri, di, s_astrom, parallel=True),
            ),
            (
                "atco13 (fixed-epoch)",
                (
                    lambda: erfa.atco13(
                        rc, dc, pr, pd, px, rv,
                        utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
                    )
                )
                if n <= 10_000
                else None,
                lambda: astro.atco13_batch(
                    rc, dc, pr, pd, px, rv,
                    utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
                    parallel=False,
                ),
                lambda: astro.atco13_batch(
                    rc, dc, pr, pd, px, rv,
                    utc1, utc2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
                    parallel=True,
                ),
            ),
            (
                "atco13 (var-epoch)",
                (
                    lambda: erfa.atco13(
                        rc, dc, pr, pd, px, rv,
                        u1, u2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
                    )
                )
                if n <= 10_000
                else None,
                (
                    lambda: astro.atco13_batch(
                        rc, dc, pr, pd, px, rv,
                        u1, u2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
                        parallel=False,
                    )
                )
                if n <= 10_000
                else None,
                (
                    lambda: astro.atco13_batch(
                        rc, dc, pr, pd, px, rv,
                        u1, u2, dut1, elong, phi, hm, xp, yp, phpa, tc, rh, wl,
                        parallel=True,
                    )
                )
                if n <= 10_000
                else None,
            ),
            (
                "utctai",
                lambda: erfa.utctai(u1, u2),
                lambda: ts.utctai_batch(u1, u2, parallel=False),
                lambda: ts.utctai_batch(u1, u2, parallel=True),
            ),
            (
                "taitt",
                lambda: erfa.taitt(u1, u2),
                lambda: ts.taitt_batch(u1, u2, parallel=False),
                lambda: ts.taitt_batch(u1, u2, parallel=True),
            ),
        ]

        for name, fn_erfa, fn_seq, fn_par in cases:
            if fn_erfa is None and fn_seq is None and fn_par is None:
                continue
            t_erfa = bench(fn_erfa, warmup, repeats) if fn_erfa is not None else float("nan")
            t_seq = bench(fn_seq, warmup, repeats) if fn_seq is not None else float("nan")
            t_par = bench(fn_par, warmup, repeats) if fn_par is not None else float("nan")
            sp_seq = t_erfa / t_seq if (t_erfa == t_erfa and t_seq > 0) else float("nan")
            sp_par = t_erfa / t_par if (t_erfa == t_erfa and t_par > 0) else float("nan")
            mt_gain = t_seq / t_par if (t_seq == t_seq and t_par > 0) else float("nan")
            print(
                f"  {name:22s} | pyerfa: {t_erfa*1e3:9.3f} ms | "
                f"sofars(seq): {t_seq*1e3:9.3f} ms ({sp_seq:6.2f}x) | "
                f"sofars(par): {t_par*1e3:9.3f} ms ({sp_par:6.2f}x vs erfa, {mt_gain:4.2f}x vs seq)",
                flush=True,
            )

    print("\n=== Threshold Crossover Sweep (atciq / atioq / taitt) ===", flush=True)
    for n in [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        rc = rng.uniform(0.0, 6.28, n)
        dc = rng.uniform(-1.45, 1.45, n)
        pr = rng.uniform(-1e-5, 1e-5, n)
        pd = rng.uniform(-1e-5, 1e-5, n)
        px = rng.uniform(0.001, 0.2, n)
        rv = rng.uniform(-50.0, 50.0, n)
        u1 = np.full(n, utc1, dtype=np.float64)
        u2 = rng.uniform(0.0, 0.99, n)
        t_ciq_s = bench(lambda: astro.atciq_batch(rc, dc, pr, pd, px, rv, s_astrom, parallel=False), 3, 25)
        t_ciq_p = bench(lambda: astro.atciq_batch(rc, dc, pr, pd, px, rv, s_astrom, parallel=True), 3, 25)
        t_ioq_s = bench(lambda: astro.atioq_batch(rc, dc, s_astrom, parallel=False), 3, 25)
        t_ioq_p = bench(lambda: astro.atioq_batch(rc, dc, s_astrom, parallel=True), 3, 25)
        t_tai_s = bench(lambda: ts.taitt_batch(u1, u2, parallel=False), 3, 25)
        t_tai_p = bench(lambda: ts.taitt_batch(u1, u2, parallel=True), 3, 25)
        print(
            f"  N={n:6d} | atciq seq/par={t_ciq_s*1e6:7.1f}/{t_ciq_p*1e6:7.1f} us ({t_ciq_s/t_ciq_p:4.2f}x) | "
            f"atioq seq/par={t_ioq_s*1e6:7.1f}/{t_ioq_p*1e6:7.1f} us ({t_ioq_s/t_ioq_p:4.2f}x) | "
            f"taitt seq/par={t_tai_s*1e6:7.1f}/{t_tai_p*1e6:7.1f} us ({t_tai_s/t_tai_p:4.2f}x)",
            flush=True,
        )


if __name__ == "__main__":
    main()
