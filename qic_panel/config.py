"""Official configuration for the QIC-2026 Clinical Gene Panel Design track.

Coefficients
------------
The template fixes the weights as

    P_B = 1000, xi = 100, rho = gamma = tau = 10, alpha = 1,

following the hierarchy ``P_B >> xi >> (rho, gamma, tau) >> alpha``.

Budget
------
``B = 100`` (cost units).  This was inferred from the template's random panel
(cost 99, budget term 0.0, budget usage 99.000%) and is kept configurable.

Standardisation (verified against the template benchmark)
---------------------------------------------------------
All reference statistics are computed over **all candidate probes** with the
**sample** standard deviation (``ddof=1``, i.e. pandas ``.std()``):

* GC:  ``z = (GC - mean_GC) / std_GC`` and the term is ``gamma * z**2``.
* Tm:  ``z = (Tm - mean_Tm) / std_Tm`` and the term is ``tau * z**2``.
* off: ``s = off / std_off`` (scale only, **not** centred) and the term is
  ``rho * s`` (linear).

These conventions reproduce the published random-panel benchmark
``Q = 7529.5887`` (published: ``7529.6``) exactly; see
``tests/test_objective.py``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class OfficialConfig:
    """Immutable official objective configuration."""

    P_B: float = 1000.0
    xi: float = 100.0
    rho: float = 10.0
    gamma: float = 10.0
    tau: float = 10.0
    alpha: float = 1.0
    budget: float = 100.0
    std_ddof: int = 1

    def validate(self) -> None:
        """Check that the coefficients respect the documented hierarchy."""
        if self.P_B <= 0:
            raise ValueError("P_B must be positive")
        if self.xi <= 0:
            raise ValueError("xi must be positive")
        if min(self.rho, self.gamma, self.tau) < 0:
            raise ValueError("rho, gamma and tau must be non-negative")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        if self.budget <= 0:
            raise ValueError("budget must be positive")
        if not (self.P_B > self.xi > max(self.rho, self.gamma, self.tau) >= self.alpha):
            raise ValueError(
                "coefficients must follow P_B >> xi >> (rho, gamma, tau) >> alpha"
            )
        if self.std_ddof not in (0, 1):
            raise ValueError("std_ddof must be 0 (population) or 1 (sample)")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "OfficialConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        cfg = cls(**{k: v for k, v in payload.items() if k in known})
        cfg.validate()
        return cfg

    @classmethod
    def from_json(cls, path: str | Path) -> "OfficialConfig":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def with_budget(self, budget: float) -> "OfficialConfig":
        return OfficialConfig(
            P_B=self.P_B,
            xi=self.xi,
            rho=self.rho,
            gamma=self.gamma,
            tau=self.tau,
            alpha=self.alpha,
            budget=float(budget),
            std_ddof=self.std_ddof,
        )
