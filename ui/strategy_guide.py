"""Turns the strategy report into plain suggestions: what to do now, how much, when to stop.

These are rules of thumb on top of the tests, not tested advice. A strategy gets money only if
it finished ahead of the index fund; one that needs weekly trading must have done so reliably.
"""
from __future__ import annotations

from dataclasses import dataclass

NOT_AHEAD, MAYBE, RELIABLE = "Did not beat the index", "Ahead, not proven", "✅ Proven to beat the index"
CORE, SMALL, WAIT, SWAP, SKIP = ("✅ Core", "🟡 Small part", "⏳ Wait in cash",
                                 "🔁 Only instead of the index", "⛔ Skip for now")

# Parts in percent. What a strategy has not earned goes to the index fund.
MIXES = {
    "Cautious": {"index": 40, "trend": 20, "cash": 40},
    "Balanced": {"index": 75, "momentum": 10, "cash": 15},
    "Bold": {"index": 80, "momentum": 15, "bitcoin_trend": 5},
}
_CLOSE_CALL = 0.02      # this near its 200-day average, a trend can flip within days


@dataclass(frozen=True)
class Suggestion:
    strategy: str
    stance: str
    now: str            # what to do today
    how: str
    leave: str          # when to sell or review
    rethink: str        # what would change this suggestion
    confidence: str     # how sure the suggestion is, and why


def verdict(result: dict, index: dict) -> str:
    """How a strategy tested against the index fund."""
    lead, low, _ = result["lead_index"]
    # Wild swings can give a higher average month but still less money in the end
    if result["months"] == index["months"] and result["growth"] <= index["growth"]:
        return NOT_AHEAD
    if low > 0:
        return RELIABLE
    return MAYBE if lead > 0 else NOT_AHEAD


def _pct(value: float, digits: int = 0) -> str:
    return f"{value * 100:.{digits}f}%"


def mix_for(comfort: str, suggestions: list[Suggestion]) -> dict[str, int]:
    """The starting mix, with the parts of skipped strategies moved to the index fund."""
    skipped = {s.strategy for s in suggestions if s.stance == SKIP}
    known = {s.strategy for s in suggestions} | {"cash"}
    mix = dict(MIXES[comfort])
    for name in [n for n in mix if n in skipped or n not in known]:
        mix["index"] += mix.pop(name)
    return mix


def suggest(report: dict) -> list[Suggestion]:
    """One suggestion per strategy, for the market as it is in the report."""
    tested = {s["name"]: s["longest"] for s in report["strategies"]}
    out = [_index(report), _stocks("momentum", report, tested), _stocks("quality_value", report, tested),
           _trend(report, tested), _rebound(tested)]
    return out + (_crypto(report["crypto"]) if report.get("crypto") else [])


def _index(report: dict) -> Suggestion:
    light = report["light"]
    state = next(s for s in light["states"] if s["light"] == light["now"])
    if light["now"] == "green":
        now = "Buy, or keep what you have. The market is rising and calm."
    else:
        why = ("below its 200-day average" if light["now"] == "red" else "rising but nervous")
        now = (f"Keep what you have. Put new money in as equal monthly parts over 3 to 6 months, because "
               f"the market is {why} and swings are larger.")
    return Suggestion(
        "index", CORE, now,
        "One low-cost S&P 500 fund. Only use money you will not need for at least 5 years.",
        "Hold for years. A fall is not a reason to sell: in the past, months that started like now "
        f"still ended higher {_pct(state['chance_up'])} of the time.",
        "If you need the money sooner, or if one of the others beats the index reliably.",
        "High as a long-term core, low for any single month.")


def _stocks(name: str, report: dict, tested: dict) -> Suggestion:
    outcome = verdict(tested[name], tested["index"])
    funds = " or ".join(f["ticker"] for f in report["funds"] if f["strategy"] == name)
    how = f"Easiest: one fund of this type, such as {funds}."
    if name in report.get("shortlists", {}):
        how += " By hand: buy the ten stocks below in equal parts."
    leave = ("With single stocks, look again on the last trading day of each month: sell what is no longer on "
             "the list and buy what is new. With a fund there is nothing to do.")
    if outcome == NOT_AHEAD:
        return Suggestion(
            name, SKIP, "Do not put separate money in. If you already own such a fund, there is no hurry to sell.",
            how, leave, "If it moves ahead of the index fund under Compare.",
            "Medium: it trailed the index fund, but such strategies can lag for years and recover.")
    sectors = [c["sector"] for c in report["companies"] if c["ticker"] in set(report["holdings"][name])]
    top = max(set(sectors), key=sectors.count) if sectors else None
    crowd = (f" Its largest sector is {top} ({sectors.count(top)} of {len(sectors)} stocks), so expect "
             "it to swing with that sector.") if top else ""
    return Suggestion(
        name, SMALL, f"Start small, next to the index fund.{crowd}", how, leave,
        "If it falls behind the index fund under Compare, or in a year of Paper results.",
        "Medium: it beat the index fund reliably." if outcome == RELIABLE else
        "Low to medium: it finished ahead of the index fund, but that could be luck.")


def _trend(report: dict, tested: dict) -> Suggestion:
    gap = report["light"]["index_vs_average"]
    out = report["holdings"]["trend"] == ["CASH"]
    now = ("The rule says cash: the S&P 500 is " if out else "The rule says stay invested: the S&P 500 is ")
    now += f"{_pct(abs(gap), 1)} {'below' if gap < 0 else 'above'} its 200-day average."
    if abs(gap) < _CLOSE_CALL:
        now += " That is a close call and can flip within days, so wait for the month-end check."
    return Suggestion(
        "trend", WAIT if out else SWAP, now,
        "Use it for part of your index money, not on top of it. On the last trading day of each month, hold "
        "the index fund if the S&P 500 is above its 200-day average, otherwise a savings or money market fund.",
        "Only at a month-end check, never in between.",
        "If a large fall would not make you sell, plain index investing is simpler and grew more.",
        f"Medium that it softens a crash (worst drop {_pct(tested['trend']['worst_drop'])}, index fund "
        f"{_pct(tested['index']['worst_drop'])}, both since 1993). Low that it earns more.")


def _rebound(tested: dict) -> Suggestion:
    proven = verdict(tested["rebound"], tested["index"]) == RELIABLE
    return Suggestion(
        "rebound", SMALL if proven else SKIP,
        "Try it with a small amount." if proven else
        "Do not use real money. Follow it under Paper results instead.",
        "Buy the 7-day spread block from Top picks at the market open, in the amounts shown there.",
        "Sell after 7 days, whether it is up or down, and renew with the new list.",
        "If Paper results are worse than the index fund after six months." if proven else
        "If it beats the index fund reliably under Compare, and is also ahead after six months of Paper results.",
        "Medium: the lead is small and costs are high." if proven else
        "Fairly high: weekly trading costs and taxes eat a lead this small.")


def _crypto(data: dict) -> list[Suggestion]:
    tested = {s["name"]: s["recent"] for s in data["strategies"]}
    coins = {c["ticker"]: c for c in data["coins"]}
    out = []
    for name, coin, ticker in (("bitcoin", "Bitcoin", "BTC-USD"), ("ethereum", "Ethereum", "ETH-USD")):
        held, trend = tested[name], tested[f"{name}_trend"]
        out.append(Suggestion(
            name, SKIP,
            "Do not start a buy-and-hold position. If you already own some, keep it to a part you could lose.",
            f"If you want {coin}, use the trend version below.",
            "If it has grown to more than 5% of your money, sell back to 5%.",
            "If you can accept falls this deep and want no monthly checks.",
            f"Medium: simply holding it once lost {_pct(-held['worst_drop'])}; following the trend lost "
            f"{_pct(-trend['worst_drop'])}."))
        outcome = verdict(trend, tested["index"])
        beaten = name == "ethereum" and trend["growth"] <= tested["bitcoin_trend"]["growth"]
        waiting = data["holdings"][f"{name}_trend"] == ["CASH"]
        average = coins.get(ticker, {}).get("vs_average")
        level = (f"about ${float(f'{coins[ticker]['price'] / (1 + average):.3g}'):,.0f}" if average is not None
                 else "its 200-day average")
        if outcome == NOT_AHEAD or beaten:
            stance = SKIP
            now = ("Leave it out. The Bitcoin version grew more in testing." if beaten else
                   "Leave it out. It did not beat the index fund.")
        elif waiting:
            stance = WAIT
            now = f"Buy nothing yet. Buy if {coin} ends a month above its 200-day average, now {level}."
        else:
            stance = SMALL
            now = f"A small part is fine while {coin} stays above its 200-day average, now {level}."
        out.append(Suggestion(
            f"{name}_trend", stance, now,
            "Never more than 5% of your money. Keep that part in savings while the rule says wait.",
            f"Sell if {coin} ends a month below its 200-day average.",
            "If it grows more than the Bitcoin version." if beaten else
            "If it falls behind the index fund under Crypto.",
            "Low: these are the coins that survived, so past results look better than they should."))
    return out


def ranked_odds(report: dict, days: int) -> list[dict]:
    """Everything one could buy for a period: proven first, then the best chance of a gain."""
    return sorted((o for o in report.get("odds", []) if o["days"] == days),
                  key=lambda o: (not o["proven"], o["in_cash"], -o["recent"]["gain"]))


def best_odds(report: dict, days: int) -> tuple[dict, dict] | None:
    """The option likeliest to gain, and the one likeliest to beat the index fund, if bought today."""
    options = [o for o in ranked_odds(report, days) if not o["in_cash"]]
    others = [o for o in options if o["name"] != "index"]
    if not others:
        return None
    return (max(options, key=lambda o: o["recent"]["gain"]), max(others, key=lambda o: o["recent"]["beat"]))


def by_time(report: dict) -> list[tuple[str, str]]:
    """Best guess for money that is needed at a certain time."""
    light = report["light"]
    state = next(s for s in light["states"] if s["light"] == light["now"])
    return [
        ("3 to 7 days", "Savings if you cannot accept a loss. Otherwise pick from the odds above: nearly a coin toss "
                        "over so few days, so keep the amount small."),
        ("30 days", f"Savings, unless you can accept a loss. An index fund is the best guess for a gain: from a "
                    f"market like today's it rose {_pct(state['chance_up'])} of the time, but 1 month in 20 lost "
                    f"{_pct(-state['bad_month'])} or more."),
        ("1 to 5 years", "Mostly savings, with a smaller part in the index fund. The Cautious mix is a start."),
        ("More than 5 years", "Mostly the index fund. The Balanced and Bold mixes add small extras."),
    ]
