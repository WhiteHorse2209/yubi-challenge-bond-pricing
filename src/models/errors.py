"""Explicit domain exceptions for deterministic error reporting."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class ValidationError(BondEngineError):
    """Raised when term-sheet or input parameters fail validation."""


class DayCountError(BondEngineError):
    """Raised on invalid dates or unsupported day-count conventions."""


class ScheduleError(BondEngineError):
    """Raised when a cash-flow schedule cannot be validly constructed."""


class PricingError(BondEngineError):
    """Raised when bond valuation or risk calculation fails."""


class SolverConvergenceError(PricingError):
    """Raised when YTM or Z-spread root-finding fails to converge."""


class CurveError(BondEngineError):
    """Raised on malformed yield-curve inputs or bootstrapping failure."""


class ElasticityError(BondEngineError):
    """Raised when demand regression or quote optimization fails."""
