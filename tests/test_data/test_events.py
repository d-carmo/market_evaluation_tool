"""The events file and the Fed's own list of changes."""
import httpx
import pandas as pd
import pytest

from data import events as ev

_PAGE = """<h4>2027</h4><table><tr><th>Date</th><th>Increase</th><th>Decrease</th><th>Level (%)</th></tr>
<tr><td>March 18</td><td>25</td><td>0</td><td>4.25-4.50</td></tr></table>
<h4>2020</h4><table><tr><td>March 16*</td><td>0</td><td>100</td><td>0-0.25</td></tr></table>"""


def _meetings():
    return pd.DataFrame({"date": pd.to_datetime(["2027-01-27", "2027-03-17", "2027-04-28"]), "kind": "fed",
                         "name": None, "ticker": None, "change": float("nan")})


def test_shipped_file():
    events = ev.load_events()
    assert events["date"].is_monotonic_increasing
    assert ev.rate_level(events)[:"2026-12-31"].iloc[-1] == 4.125      # 4.00-4.25%
    assert events.loc[events["kind"] == "launch", ["name", "ticker"]].notna().all(axis=None)


def test_unknown_kind_is_refused(tmp_path):
    path = tmp_path / "e.csv"
    path.write_text("# note\ndate,kind,name,ticker,change\n2027-01-01,lanch,x,BTC-USD,\n")
    with pytest.raises(ValueError, match="lanch"):
        ev.load_events(path)


def test_parse_rate_changes():
    assert ev.parse_rate_changes(_PAGE) == {pd.Timestamp("2027-03-18"): 25, pd.Timestamp("2020-03-16"): -100}


def test_past_meetings_are_filled_in(monkeypatch):
    monkeypatch.setattr(ev.httpx, "get", lambda url, **k: httpx.Response(
        200, text=_PAGE, request=httpx.Request("GET", url)))
    got = ev.fill_decisions(_meetings(), pd.Timestamp("2027-03-20"))["change"]
    assert list(got[:2]) == [0, 25] and pd.isna(got[2])


@pytest.mark.parametrize("status, text", [(500, ""), (200, "<html>new layout</html>")])
def test_unreadable_page_leaves_them_unknown(monkeypatch, status, text):
    monkeypatch.setattr(ev.httpx, "get", lambda url, **k: httpx.Response(
        status, text=text, request=httpx.Request("GET", url)))
    assert ev.fill_decisions(_meetings(), pd.Timestamp("2027-03-20"))["change"].isna().all()
