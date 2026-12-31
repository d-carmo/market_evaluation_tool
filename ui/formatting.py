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


def call_text(chance_up: float | None) -> str:
    """The likelier direction and its chance, e.g. "Up 55%"."""
    if chance_up is None:
        return "—"
    up = round(chance_up * 100)
    if up == 50:
        return "Even 50%"
    return f"Up {up}%" if up > 50 else f"Down {100 - up}%"
