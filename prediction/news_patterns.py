"""Patterns between news, Fed decisions and later prices, tested by the rules used live.

Each case has a date, a direction and a holding period. Its lead is what the ticker did minus
what was usual, in the expected direction. See "Only the last five years" in ACCURACY_PLAN.md.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

MOVE, STRONG_MOVE = 2.0, 3.0     # daily move against the market, in usual days
MIN_HEADLINES = 3                # about the company, on the day of the move
MIN_COVERAGE = 3                 # headlines in the 90 days before, or a silent day means little
COMPANY_DAYS, LAUNCH_DAYS = (3, 7, 30), (7, 30)
CLEAR_TALK = 0.4                 # balance of rate-cut (+) and rate-rise (-) talk, -1 to 1
CASE_COLUMNS = ["pattern", "ticker", "event_on", "days", "direction", "detail", "result", "usual"]

_FED = re.compile(r"\b(?:fed(?! up\b)|powell|yellen|warsh|fomc|federal reserve)\b")
_RISE = re.compile(r"\b(?:hikes?|hiking|raises?|hawkish|higher rates?|tighten\w*|rate increases?|hawks?)\b")
_CUT = re.compile(r"\b(?:cuts?|cutting|dovish|lower rates?|easing|ease|lowers?|doves?|pivot)\b")


# ── Company news ──────────────────────────────────────────────────────────────

def company_moves(closes: pd.DataFrame, counts: pd.DataFrame, members: dict[str, pd.Timestamp],
                  since: pd.Timestamp) -> pd.DataFrame:
    """Big one-day moves of index members on heavy news.

    `closes` and `counts` (headlines) are days by tickers; `counts` has every calendar day.
    """
    daily = closes.pct_change(fill_method=None)
    against = daily.sub(daily.mean(axis=1), axis=0)
    size = against / daily.rolling(20).std()
    counts = counts.reindex(columns=closes.columns, fill_value=0)
    covered = counts.rolling(90, min_periods=1).sum().shift(1).reindex(closes.index)
    today = counts.reindex(closes.index)
    found = ((size.abs() > MOVE) & (today >= MIN_HEADLINES) & (covered >= MIN_COVERAGE)).stack()
    found = found[found].index
    out = pd.DataFrame({"event_on": found.get_level_values(0), "ticker": found.get_level_values(1)})
    out["move"] = [daily.at[k] for k in found]
    out["size"] = [size.at[k] for k in found]
    out["headlines"] = [int(today.at[k]) for k in found]
    joined = out["ticker"].map(members)
    return out[(out["event_on"] >= since) & (joined <= out["event_on"])].reset_index(drop=True)


def company_cases(moves: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame,
                  members: dict[str, pd.Timestamp]) -> pd.DataFrame:
    """Buying (or avoiding) at the next open, against the average member over the same days."""
    joined = pd.Series(members).reindex(closes.columns)
    is_member = np.less_equal.outer(joined.to_numpy(), closes.index.to_numpy()).T
    rows = []
    for days in COMPANY_DAYS:
        after = open_to_close(opens, closes, days)
        average = after.where(is_member).mean(axis=1)
        for m in moves.itertuples():
            rows.append(("company" if abs(m.size) > STRONG_MOVE else "company_moderate",
                         m.ticker, m.event_on, days, int(np.sign(m.size)),
                         f"{m.move * 100:+.1f}% that day, {abs(m.size):.1f}x its usual move, {m.headlines} headlines",
                         after.at[m.event_on, m.ticker], average[m.event_on]))
    return pd.DataFrame(rows, columns=CASE_COLUMNS)


def open_to_close(opens: pd.DataFrame, closes: pd.DataFrame, days: int) -> pd.DataFrame:
    """Return from the next open to the close `days` calendar days after each day."""
    index = closes.index
    target = index.searchsorted(index + pd.Timedelta(days=days))
    known = target < len(index)
    out = np.full(closes.shape, np.nan)
    start = np.flatnonzero(known)
    out[start] = closes.to_numpy()[target[start]] / opens.to_numpy()[start + 1] - 1
    return pd.DataFrame(out, index=index, columns=closes.columns)


# ── Launches and the Fed ──────────────────────────────────────────────────────

def _past_average(returns: pd.Series, day: pd.Timestamp) -> float:
    """Average of a series of returns known by `day`, over the year before."""
    return returns[(returns.index < day) & (returns.index >= day - pd.Timedelta(days=365))].mean()


def launch_cases(events: pd.DataFrame, closes: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Coins after a futures contract, fund or listing starts trading; a fall is expected."""
    rows = []
    for e in events[events["kind"].eq("launch") & (events["date"] <= today)].itertuples():
        if e.ticker not in closes or closes[e.ticker].isna().all():
            continue                                         # counted once prices are available
        close = closes[e.ticker].dropna()
        for days in LAUNCH_DAYS:
            past = close.pct_change(days)                    # coins trade every day
            rows.append(("launch", e.ticker, e.date, days, -1, e.name,
                         past.get(e.date + pd.Timedelta(days=days), np.nan), _past_average(past, e.date)))
    return pd.DataFrame(rows, columns=CASE_COLUMNS)


def bank_cases(events: pd.DataFrame, close: pd.Series, ticker: str) -> pd.DataFrame:
    """Banks on the day after a rate rise, from the close on decision day."""
    daily = close.dropna().pct_change()
    rows = []
    for e in events[events["kind"].eq("fed") & (events["change"] > 0)].itertuples():
        if e.date not in daily.index:
            continue
        after = daily[daily.index > e.date]
        rows.append(("banks_after_rise", ticker, e.date, 1, -1, f"Fed +{e.change / 100:.2f} points",
                     after.iloc[0] if len(after) else np.nan, _past_average(daily, e.date)))
    return pd.DataFrame(rows, columns=CASE_COLUMNS)


def fed_talk(headlines: pd.DataFrame, until: pd.Timestamp) -> pd.Series:
    """Daily balance of rate-cut (+) and rate-rise (-) headlines over the last 7 days, -1 to 1."""
    text = headlines["headline"]
    fed = headlines[text.str.contains(_FED)]
    rise, cut = fed["headline"].str.contains(_RISE), fed["headline"].str.contains(_CUT)
    days = pd.date_range(headlines["day"].min(), until)
    count = [fed[a & ~b].groupby("day").size().reindex(days, fill_value=0).rolling(7).sum()
             for a, b in ((cut, rise), (rise, cut))]
    return (count[0] - count[1]) / (count[0] + count[1] + 5)       # +5 keeps quiet weeks near 0


def rise_talk_cases(events: pd.DataFrame, talk: pd.Series, opens: pd.Series, closes: pd.Series,
                    ticker: str) -> pd.DataFrame:
    """From the first clear rate-rise talk since the last meeting to the day before the next one."""
    meetings = events.loc[events["kind"].eq("fed"), "date"]
    opens, closes = opens.dropna(), closes.dropna()
    rows = []
    for last, meeting in zip(meetings, meetings.iloc[1:]):
        window = talk[last + pd.Timedelta(days=7):meeting - pd.Timedelta(days=4)]
        clear = window[window.abs() > CLEAR_TALK]
        if clear.empty or clear.iloc[0] > 0:
            continue
        start = clear.index[0]
        i, j = opens.index.searchsorted(start, side="right"), closes.index.searchsorted(meeting) - 1
        finished = meeting <= closes.index[-1]
        days = (meeting - start).days - 1
        bars = max(1, j - i)
        rows.append(("rise_talk", ticker, start, days, -1, f"Until the meeting of {meeting.date()}",
                     closes.iloc[j] / opens.iloc[i] - 1 if finished and i <= j else np.nan,
                     _past_average(closes.pct_change(bars), start)))
    return pd.DataFrame(rows, columns=CASE_COLUMNS)


# ── Records ───────────────────────────────────────────────────────────────────

def record(cases: pd.DataFrame) -> dict:
    """Average lead of finished cases, its 95% range and how often the direction was right."""
    done = cases.dropna(subset=["result", "usual"])
    if done.empty:
        return {"n": 0}
    lead = (done["result"] - done["usual"]) * done["direction"]
    months = lead.groupby(done["event_on"].dt.to_period("M")).agg(["sum", "size"]).to_numpy()
    low = high = None
    if len(months) >= 5:                     # cases of one month move together
        draw = months[np.random.default_rng(0).integers(0, len(months), (4000, len(months)))].sum(axis=1)
        low, high = (float(v) for v in np.percentile(draw[:, 0] / draw[:, 1], [2.5, 97.5]))
    return {"n": len(done), "lead": float(lead.mean()), "low": low, "high": high,
            "right": float((np.sign(done["result"]) == done["direction"]).mean()),
            "result": float(done["result"].mean())}


def day_sizes(events: pd.DataFrame, daily: dict[str, pd.Series], since: pd.Timestamp) -> dict:
    """How much bigger than on other days each market's moves are, by kind of event."""
    out: dict[str, dict] = {}
    for name, returns in daily.items():
        size = (returns.abs() / returns.rolling(60).std().shift(1)).dropna()
        size = size[size.index >= since]
        special = {k: size.index.isin(events.loc[events["kind"] == k, "date"])
                   for k in ("fed", "jobs", "inflation")}
        other = size[~np.logical_or.reduce(list(special.values()))].mean()
        for kind, mask in special.items():
            if mask.sum() >= 10:
                out.setdefault(kind, {})[name] = {"n": int(mask.sum()), "ratio": float(size[mask].mean() / other)}
    return out


# ── Rate outlook ──────────────────────────────────────────────────────────────

_CALLS = ("cut", "hold", "rise")


def rate_outlook(events: pd.DataFrame, bills: pd.Series, level: pd.Series, today: pd.Timestamp,
                 tested_from: pd.Timestamp) -> dict | None:
    """What 3-month Treasury bills say about the next decision, and how often that was right.

    Every past call uses a model trained on earlier meetings only, made as many days
    before the meeting as there are left now.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ahead = events[events["kind"].eq("fed") & (events["date"] >= today)]
    past = events[events["kind"].eq("fed") & (events["date"] < today)].dropna(subset=["change"])
    if ahead.empty or len(past) < 100:
        return None
    meeting = ahead["date"].iloc[0]
    lead = int(np.clip((meeting - today).days, 1, 45))

    def known(days: pd.DatetimeIndex) -> np.ndarray:
        # A decision counts from the day after; both series are as of the evening of `days`
        rate = level.shift(1, freq="D").reindex(days, method="ffill").fillna(level.iloc[0]).to_numpy()
        return np.column_stack([bills.reindex(days, method="ffill").to_numpy() - rate, rate])

    x = known(pd.DatetimeIndex(past["date"] - pd.Timedelta(days=lead)))
    y = np.sign(past["change"]).astype(int).to_numpy()
    usable = np.isfinite(x).all(axis=1)
    x, y, dates = x[usable], y[usable], past["date"].to_numpy()[usable]

    def fit(rows: int):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)).fit(x[:rows], y[:rows])

    first = max(80, int(np.searchsorted(dates, tested_from.to_datetime64())))
    calls = np.array([fit(i).predict(x[i:i + 1])[0] for i in range(first, len(y))])
    truth = y[first:]
    now = known(pd.DatetimeIndex([today]))
    if not np.isfinite(now).all():
        return None
    model = fit(len(y))
    chance = dict(zip(model.classes_, model.predict_proba(now)[0]))
    call = max(chance, key=chance.get)
    same = calls == call
    return {"meeting": str(meeting.date()), "days_left": int((meeting - today).days), "call": _CALLS[call + 1],
            "rate": float(now[0, 1]), "bills": float(now[0].sum()),
            "n": len(truth), "right": float((calls == truth).mean()), "hold_share": float((truth == 0).mean()),
            "call_n": int(same.sum()), "call_right": float((truth[same] == call).mean()) if same.any() else None}
