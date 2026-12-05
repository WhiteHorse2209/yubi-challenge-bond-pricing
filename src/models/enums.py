"""Domain enumerations for bond term sheets, conventions, and curve interpolation."""

from enum import IntEnum, StrEnum


class Frequency(IntEnum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class DayCountConvention(StrEnum):
    """Supported market day-count conventions."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(StrEnum):
    """Business-day date adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class StubType(StrEnum):
    """Coupon schedule stub period placement and length."""

    NONE = "NONE"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class AmortizationType(StrEnum):
    """Principal repayment structure."""

    BULLET = "BULLET"
    LINEAR = "LINEAR"
    CUSTOM = "CUSTOM"


class BondStructure(StrEnum):
    """Coupon rate structure."""

    FIXED = "FIXED"
    FLOATING = "FLOATING"


class InterpolationMethod(StrEnum):
    """Yield-curve interpolation methodology."""

    LINEAR = "LINEAR"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    CUBIC_SPLINE = "CUBIC_SPLINE"
