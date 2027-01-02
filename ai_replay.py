#!/usr/bin/env python3
"""Test the AI analyst on the past five years with a sliding window, and collect its lessons.

    python ai_replay.py            # the first run takes a while; later runs only add new windows
    python ai_replay.py --restart  # forget earlier calls and lessons, e.g. after changing AI_MODEL
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ai import replay
from config import AppConfig, load_config
from data import fetch_all
from data.cache import DataCache
from data.earnings import load_earnings
from features import build_features_all
from prediction.pooled import add_forward_returns
from prediction.ranking import build_ranking_panel
from suggestions import INDEX_FUND, load_companies, load_universe


def past_windows(config: AppConfig) -> list[dict]:
    """Past situations with their outcomes; ranks them with models trained only on earlier years."""
    members = load_universe()
    cache = DataCache(Path(".cache"), config.cache_ttl_hours)
    symbols = dict.fromkeys(sorted(set(members) | {INDEX_FUND}), "stock")
    market = fetch_all(symbols, config.suggestion_history_days, cache, config.max_fetch_workers)
    fund = market.pop(INDEX_FUND)
    enriched = build_features_all(market, max_workers=config.max_compute_workers)
    panel = build_ranking_panel(enriched, load_earnings(sorted(enriched), Path(".cache")), members)
    sectors = {t: c["sector"] for t, c in load_companies().items()}
    return replay.build_windows(panel, fund.df, sectors,
                                {h: add_forward_returns(panel, h) for h in config.horizons})


def main() -> None:
    parser = argparse.ArgumentParser(description="Practise the AI analyst on past windows")
    parser.add_argument("--restart", action="store_true", help="forget earlier calls and lessons")
    parser.add_argument("--same-windows", action="store_true", help="reuse the windows prepared last time")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    folder = Path(config.model_dir)
    prepared, results = folder / replay.WINDOWS_FILE, folder / replay.REPLAY_FILE
    if args.same_windows and prepared.exists():
        windows = json.loads(prepared.read_text())
    else:
        print("Preparing past windows; this retrains the ranking for every past year (about 10 minutes)")
        windows = past_windows(config)
        prepared.write_text(json.dumps(windows))
    if args.restart:
        results.unlink(missing_ok=True)
    replay.run(config, windows, results, say=lambda text: print(text, flush=True))
    for s in replay.load(config)["scores"]:
        print(f"{s['days']:>2} days: AI choices beat the index fund in {s['beat']:.0%} of {s['windows']} windows, "
              f"lead {s['lead'] * 100:+.2f} points ({s['lead_low'] * 100:+.2f} to {s['lead_high'] * 100:+.2f}); "
              f"over all ranked stocks {s['over_ranking'] * 100:+.2f} "
              f"({s['over_ranking_low'] * 100:+.2f} to {s['over_ranking_high'] * 100:+.2f})")


if __name__ == "__main__":
    main()
