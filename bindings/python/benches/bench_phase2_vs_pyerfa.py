import os
import statistics
import time
from collections.abc import Callable

import erfa
import numpy as np

from sofars import coords, eph, pnp, projection, star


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
    rng = np.random.default_rng(54321)
    f_d1, f_d2 = 2456384.5, 0.5

    for n in (1_000, 10_000, 100_000):
        d1 = np.full(n, 2451545.0, dtype=np.float64)
        d2 = rng.uniform(-3000.0, 5000.0, n)
        ut1 = np.full(n, 2451545.0, dtype=np.float64)
        ut2 = d2.copy()
        xp = rng.uniform(-1e-6, 1e-6, n)
        yp = rng.uniform(-1e-6, 1e-6, n)
        ra = rng.uniform(0.0, 6.28, n)
        dec = rng.uniform(-1.45, 1.45, n)
        pr = rng.uniform(-1e-5, 1e-5, n)
        pd = rng.uniform(-1e-5, 1e-5, n)
        px = rng.uniform(0.01, 0.2, n)
        rv = rng.uniform(-50.0, 50.0, n)
        a_near = rng.uniform(0.9, 1.3, n)
        b_near = rng.uniform(0.2, 0.6, n)

        warmup = 1 if n >= 100_000 else 2
        repeats = 3 if n >= 100_000 else 5
        print(f"\n=== Phase 2 N = {n:,} ===", flush=True)

        cases: list[
            tuple[
                str,
                Callable[[], object] | None,
                Callable[[], object],
                Callable[[], object],
            ]
        ] = [
            (
                "c2t06a",
                (lambda: erfa.c2t06a(d1, d2, ut1, ut2, xp, yp)) if n <= 10_000 else None,
                lambda: pnp.c2t06a_batch(d1, d2, ut1, ut2, xp, yp, parallel=False),
                lambda: pnp.c2t06a_batch(d1, d2, ut1, ut2, xp, yp, parallel=True),
            ),
            (
                "nut06a",
                (lambda: erfa.nut06a(d1, d2)) if n <= 10_000 else None,
                lambda: pnp.nut06a_batch(d1, d2, parallel=False),
                lambda: pnp.nut06a_batch(d1, d2, parallel=True),
            ),
            (
                "epv00",
                (lambda: erfa.epv00(d1, d2)) if n <= 10_000 else None,
                lambda: eph.epv00_batch(d1, d2, parallel=False),
                lambda: eph.epv00_batch(d1, d2, parallel=True),
            ),
            (
                "eqec06 (fixed-epoch)",
                lambda: erfa.eqec06(f_d1, f_d2, ra, dec),
                lambda: coords.eqec06_batch(f_d1, f_d2, ra, dec, parallel=False),
                lambda: coords.eqec06_batch(f_d1, f_d2, ra, dec, parallel=True),
            ),
            (
                "eqec06 (var-epoch)",
                (lambda: erfa.eqec06(d1, d2, ra, dec)) if n <= 10_000 else None,
                lambda: coords.eqec06_batch(d1, d2, ra, dec, parallel=False),
                lambda: coords.eqec06_batch(d1, d2, ra, dec, parallel=True),
            ),
            (
                "fk52h",
                lambda: erfa.fk52h(ra, dec, pr, pd, px, rv),
                lambda: star.fk52h_batch(ra, dec, pr, pd, px, rv, parallel=False),
                lambda: star.fk52h_batch(ra, dec, pr, pd, px, rv, parallel=True),
            ),
            (
                "tpxes",
                lambda: erfa.tpxes(a_near, b_near, 1.1, 0.4),
                lambda: projection.tpxes_batch(a_near, b_near, 1.1, 0.4, parallel=False),
                lambda: projection.tpxes_batch(a_near, b_near, 1.1, 0.4, parallel=True),
            ),
        ]

        for name, fn_erfa, fn_seq, fn_par in cases:
            t_erfa = bench(fn_erfa, warmup, repeats) if fn_erfa is not None else float("nan")
            t_seq = bench(fn_seq, warmup, repeats)
            t_par = bench(fn_par, warmup, repeats)
            sp_seq = t_erfa / t_seq if t_erfa == t_erfa else float("nan")
            sp_par = t_erfa / t_par if t_erfa == t_erfa else float("nan")
            mt = t_seq / t_par
            print(
                f"  {name:22s} | pyerfa: {t_erfa*1e3:9.3f} ms | "
                f"sofars(seq): {t_seq*1e3:9.3f} ms ({sp_seq:6.2f}x) | "
                f"sofars(par): {t_par*1e3:9.3f} ms ({sp_par:6.2f}x vs erfa, {mt:4.2f}x vs seq)",
                flush=True,
            )


if __name__ == "__main__":
    main()
