"""Solver exceptions (SPEC-CFD-2.5 S3.2, S4.4, S4.5)."""

from __future__ import annotations


class ConfigurationError(ValueError):
    """Explicit rejection of an unsupported or inconsistent configuration."""


class CompatibilityError(ValueError):
    """Pressure right-hand side fails the S4.5 compatibility test."""


class SolverNonConvergenceError(RuntimeError):
    """Iterative solver did not reach its frozen tolerance contract."""

    def __init__(self, message: str, *, residual: float, tolerance: float, iterations: int) -> None:
        super().__init__(message)
        self.residual = residual
        self.tolerance = tolerance
        self.iterations = iterations


class HelmholtzNonConvergenceError(SolverNonConvergenceError):
    """Helmholtz component solve failed (maps to failed_pressure, S5.4)."""


class CheckpointError(ConfigurationError):
    """Checkpoint load/restart rejection: absent, corrupt (S1), or S7.5 mismatch."""


class MutationError(ConfigurationError):
    """Mutation application failure: accepted mutation produced no valid config."""


class BaselineError(ConfigurationError):
    """Immutable baseline missing/corrupt/mismatched: fail closed (MUT-05)."""
