"""Price formatting that keeps very small prices readable."""


def display_price(value: float) -> float:
    """2 decimals, or 4 significant digits below 1."""
    return round(value, 2) if abs(value) >= 1 else float(f"{value:.4g}")


def range_text(low: float, high: float) -> str:
    """"$95 to $105", with cents only where they matter."""
    if low >= 100:
        return f"${low:,.0f} to ${high:,.0f}"
    return f"{price_text(low)} to {price_text(high)}"


def price_text(value: float) -> str:
    return f"${value:.2f}" if abs(value) >= 1 else f"${value:.4g}"


def trend_and_probability(chance_up: float | None) -> tuple[str, str]:
    """The likelier direction and how likely it is, e.g. ("DOWN", "56%")."""
    if chance_up is None:
        return "—", "—"
    return ("UP", f"{chance_up:.0%}") if chance_up >= 0.5 else ("DOWN", f"{1 - chance_up:.0%}")
