from typing import Self, final
import numpy as np
from numpy.typing import NDArray

from . import (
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

__version__: str

class StatusError(ValueError):
    code: int
    index: int | None

@final
class Astrom:
    @property
    def pmt(self) -> float: ...
    @property
    def eb(self) -> NDArray[np.float64]: ...
    @property
    def eh(self) -> NDArray[np.float64]: ...
    @property
    def em(self) -> float: ...
    @property
    def v(self) -> NDArray[np.float64]: ...
    @property
    def bm1(self) -> float: ...
    @property
    def bpn(self) -> NDArray[np.float64]: ...
    @property
    def along(self) -> float: ...
    @property
    def phi(self) -> float: ...
    @property
    def xpl(self) -> float: ...
    @property
    def ypl(self) -> float: ...
    @property
    def sphi(self) -> float: ...
    @property
    def cphi(self) -> float: ...
    @property
    def diurab(self) -> float: ...
    @property
    def eral(self) -> float: ...
    @property
    def refa(self) -> float: ...
    @property
    def refb(self) -> float: ...

@final
class LdBody:
    def __new__(
        cls,
        bm: float,
        dl: float,
        pv: list[list[float]] | tuple[tuple[float, float, float], tuple[float, float, float]] | NDArray[np.float64],
    ) -> Self: ...
    @property
    def bm(self) -> float: ...
    @property
    def dl(self) -> float: ...
    @property
    def pv(self) -> NDArray[np.float64]: ...

__all__ = [
    "__version__",
    "Astrom",
    "LdBody",
    "StatusError",
    "astro",
    "cal",
    "consts",
    "coords",
    "eph",
    "erst",
    "fundargs",
    "pnp",
    "projection",
    "star",
    "ts",
    "vm",
]
