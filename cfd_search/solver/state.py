"""Mutable simulation state (M1 subset of the S7.5 checkpoint model)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class SimState:
    """Velocity, pressure potential, clock, and AB2 history.

    RNG lineage and run/checkpoint lineage arrive with M2 serialization;
    M1 carries only what stepping and the runner need.
    """

    u: NDArray[np.float64]
    v: NDArray[np.float64]
    w: NDArray[np.float64]
    phi: NDArray[np.float64] | None = None
    t: float = 0.0
    step: int = 0
    dt: float = 0.0
    conv_prev: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None = None
    history_valid: bool = False
    segment_id: int = 0
    halving_count: int = 0
    rng: np.random.Generator | None = None

    def __post_init__(self) -> None:
        # Array layout is (z, y, x): u has nx+1 x-faces, v ny+1, w nz+1.
        nz, ny, nx = self.u.shape[0], self.u.shape[1], self.u.shape[2] - 1
        if (self.v.shape[0], self.w.shape[0] - 1) != (nz, nz):
            raise ValueError("inconsistent velocity face shapes")
        if (self.v.shape[1] - 1, self.w.shape[1]) != (ny, ny):
            raise ValueError("inconsistent velocity face shapes")
        if (self.v.shape[2], self.w.shape[2]) != (nx, nx):
            raise ValueError("inconsistent velocity face shapes")
        if self.phi is not None and self.phi.shape != (nz, ny, nx):
            raise ValueError("phi shape does not match velocity faces")
        if self.conv_prev is not None:
            for prev, cur in zip(self.conv_prev, (self.u, self.v, self.w), strict=True):
                if prev.shape != cur.shape:
                    raise ValueError("AB2 history shape does not match velocity faces")

    def copy(self) -> SimState:
        """Deep copy used for segment restore (S5.5/S5.6)."""
        rng_copy: np.random.Generator | None = None
        if self.rng is not None:
            saved = copy.deepcopy(self.rng.bit_generator.state)
            fresh = np.random.PCG64()
            # JSON round-trip preserves the PCG64 state shape exactly.
            fresh.state = saved  # type: ignore[assignment]
            rng_copy = np.random.Generator(fresh)
        return SimState(
            u=self.u.copy(),
            v=self.v.copy(),
            w=self.w.copy(),
            phi=None if self.phi is None else self.phi.copy(),
            t=self.t,
            step=self.step,
            dt=self.dt,
            conv_prev=None
            if self.conv_prev is None
            else tuple(entry.copy() for entry in self.conv_prev),  # type: ignore[arg-type]
            history_valid=self.history_valid,
            segment_id=self.segment_id,
            halving_count=self.halving_count,
            rng=rng_copy,
        )
