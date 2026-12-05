"""Fixed-point Decimal arithmetic and documented rounding rules.

Numerics Policy
---------------
- All cash flows, accrual fractions, discount factors, and bond prices are
  computed using ``decimal.Decimal`` with 28 digits of precision and
  ``ROUND_HALF_EVEN`` (banker's rounding). Binary ``float`` is never used for
  monetary amounts.
- Float arithmetic is permitted strictly inside root-finding solvers (YTM,
  Z-spread) for convergence speed, and solver outputs are quantized to
  ``RATE_QUANT`` (1e-12) at the boundary before final Decimal valuation.
- Settlement currency cash amounts are quantized via ``quantize_money`` to
  ``MONEY_QUANT`` (0.01) using ``ROUND_HALF_EVEN``.
"""

from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation

DECIMAL_CONTEXT: Context = Context(prec=28, rounding=ROUND_HALF_EVEN)
MONEY_QUANT: Decimal = Decimal("0.01")
PRICE_QUANT: Decimal = Decimal("0.00000001")
RATE_QUANT: Decimal = Decimal("0.000000000001")

ZERO: Decimal = Decimal("0")
ONE: Decimal = Decimal("1")
HUNDRED: Decimal = Decimal("100")


def to_decimal(value: Decimal | int | str | float, *, allow_float: bool = False) -> Decimal:
    """Convert an input value to a finite ``Decimal``.

    Args:
        value: Input number. Binary ``float`` is rejected unless ``allow_float=True``
            (reserved for solver boundary conversions).
        allow_float: Whether to permit ``float`` conversion via ``str(value)``.

    Returns:
        Finite ``Decimal`` instance.

    Raises:
        ValueError: If a float is passed unexpectedly or value is non-finite.
    """
    if isinstance(value, float):
        if not allow_float:
            raise ValueError(
                "Binary float is disallowed for monetary/rate inputs; pass Decimal or str."
            )
        d = Decimal(str(value))
    elif isinstance(value, Decimal):
        d = value
    elif isinstance(value, (int, str)):
        try:
            d = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal value: {value!r}") from exc
    else:
        raise ValueError(f"Unsupported numeric type: {type(value).__name__}")

    if not d.is_finite():
        raise ValueError(f"Non-finite decimal value is not permitted: {value!r}")
    return d


def quantize_money(amount: Decimal) -> Decimal:
    """Quantize a monetary settlement amount to 2 decimal places (ROUND_HALF_EVEN)."""
    return amount.quantize(MONEY_QUANT, rounding=ROUND_HALF_EVEN)


def quantize_price(price: Decimal) -> Decimal:
    """Quantize a bond price to 8 decimal places (ROUND_HALF_EVEN)."""
    return price.quantize(PRICE_QUANT, rounding=ROUND_HALF_EVEN)


def quantize_rate(rate: Decimal) -> Decimal:
    """Quantize a yield or spread rate to 12 decimal places (ROUND_HALF_EVEN)."""
    return rate.quantize(RATE_QUANT, rounding=ROUND_HALF_EVEN)


def d_exp(x: Decimal) -> Decimal:
    """Compute ``exp(x)`` under ``DECIMAL_CONTEXT``."""
    return DECIMAL_CONTEXT.exp(x)


def d_pow(base: Decimal, exponent: Decimal) -> Decimal:
    """Compute ``base ** exponent`` under ``DECIMAL_CONTEXT``."""
    return DECIMAL_CONTEXT.power(base, exponent)


def d_ln(x: Decimal) -> Decimal:
    """Compute ``ln(x)`` under ``DECIMAL_CONTEXT``."""
    return DECIMAL_CONTEXT.ln(x)
