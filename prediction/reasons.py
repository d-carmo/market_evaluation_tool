"""Why the ranking model placed a stock where it did, in plain words.

The model's score is a sum of effects, one per input, so each stock's reasons are exact: they are
what pushed this stock above or below the average stock in this ranking. They explain the
model's choice; they are not proof that the stock will rise.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

_MIN_SHARE = 0.08          # effects smaller than this part of the total are left out
_MOST = 4


def _down_up(value: float, what: str) -> str:
    return f"{'Down' if value < 0 else 'Up'} {abs(value) * 100:.0f}% {what}"


def _swings(r) -> str:
    return (f"Moves {r.vol * 100:.1f}% on a typical day, more than {r.rank_vol * 100:.0f}% of stocks"
            if r.rank_vol >= 0.5 else
            f"Calm: moves {r.vol * 100:.1f}% on a typical day, less than {(1 - r.rank_vol) * 100:.0f}% of stocks")


def _earnings(r) -> str:
    parts = []
    if np.isfinite(r.earn_surprise):
        parts.append(f"last earnings {abs(r.earn_surprise):.0f}% {'above' if r.earn_surprise >= 0 else 'below'} forecasts")
    if np.isfinite(r.earn_reaction):
        parts.append(f"price {r.earn_reaction * 100:+.0f}% against the market on that report")
    if np.isfinite(r.earn_next):
        parts.append(f"next report in {r.earn_next:.0f} days")
    text = ", ".join(parts) or "no recent earnings data"
    return text[0].upper() + text[1:]


# Inputs that say nearly the same thing form one reason
_FACTORS: dict[str, tuple[tuple[str, ...], Callable]] = {
    "high": (("from_high", "dist_200"), lambda r: f"{abs(r.from_high) * 100:.0f}% below its one-year high"),
    "year": (("mom_250", "rank_mom_250"), lambda r: _down_up(r.mom_250, "in the year to last month")),
    "half_year": (("mom_120", "rank_mom_120"), lambda r: _down_up(r.mom_120, "in 6 months")),
    "quarter": (("n60",), lambda r: _down_up(r.n60 * r.vol * np.sqrt(60), "in 3 months")),
    "month": (("r20", "n20", "rel_r20", "rank_r20", "macd_norm"), lambda r: _down_up(r.r20, "in the past month")),
    "week": (("r1", "r5", "n1", "n5", "rel_r5", "rank_r5", "rsi_14", "stoch_k", "stoch_d", "williams_r",
              "z_score_20", "bb_pct"), lambda r: _down_up(r.r5, "in the past week")),
    "swings": (("vol", "rank_vol", "atr_pct", "realized_vol_20", "vol_ratio"), _swings),
    "earnings": (("earn_since", "earn_next", "earn_surprise", "earn_surprise_4", "earn_reaction"), _earnings),
}


def explain(rows: pd.DataFrame, effects: pd.DataFrame) -> list[dict]:
    """Reasons for and against each row, strongest first.

    `effects` has one column per input: how much it moved each row's score. `share` is the
    part of all upward (or downward) effects that one reason accounts for.
    """
    relative = effects - effects.mean()          # what sets a stock apart from the others
    grouped = pd.DataFrame({name: relative[[c for c in columns if c in relative]].sum(axis=1)
                            for name, (columns, _) in _FACTORS.items()})
    grouped["other"] = relative.sum(axis=1) - grouped.sum(axis=1)
    out = []
    for row, (_, mine) in zip(rows.itertuples(), grouped.iterrows()):
        out.append({side: _side(row, mine * sign) for side, sign in (("for", 1), ("against", -1))})
    return out


def describe(rows: pd.DataFrame) -> list[list[str]]:
    """Everything known about each row in the same words, without saying what it did to the rank."""
    return [[text for _, words in _FACTORS.values() if "nan" not in (text := words(row))]
            for row in rows.itertuples()]


def _side(row, pushes: pd.Series) -> list[dict]:
    pushes = pushes[pushes > 0].sort_values(ascending=False)
    found = []
    for name, push in pushes.items():
        share = float(push / pushes.sum())
        if name == "other" or share < _MIN_SHARE or len(found) == _MOST:
            continue
        text = _FACTORS[name][1](row)
        if "nan" not in text:
            found.append({"factor": name, "text": text, "share": round(share, 3)})
    return found
