#!/usr/bin/env python3
"""Collect insiders' open-market trades from the SEC into insiders.parquet, for testing.

The SEC asks automated tools for a contact address, so set SEC_CONTACT in .env first:
    python scripts/collect_insiders.py                # 2010 to today
    python scripts/collect_insiders.py --from 2020

Only purchases and sales on the open market are kept, not grants or options, for S&P 500
companies. Quarters already saved are not downloaded again, except the last two.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
import zipfile
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

URL = ("https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
       "{quarter}_form345.zip")
PAUSE_SECONDS = 0.5
_KINDS = {"P": "buy", "S": "sell"}


def quarters(first_year: int, today: date) -> list[str]:
    """Finished quarters, oldest first, such as "2024q1"."""
    return [f"{y}q{q}" for y in range(first_year, today.year + 1) for q in range(1, 5)
            if (y, q) < (today.year, (today.month + 2) // 3)]


def parse(content: bytes, tickers: set[str]) -> pd.DataFrame:
    """One row per open-market trade and insider. `filed` is the day it became public."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        def table(name: str, columns: list[str]) -> pd.DataFrame:
            path = next(n for n in archive.namelist() if n.upper().endswith(f"{name}.TSV"))
            with archive.open(path) as file:
                return pd.read_csv(file, sep="\t", dtype=str, usecols=columns)
        filings = table("SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERTRADINGSYMBOL"])
        trades = table("NONDERIV_TRANS", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE",
                                          "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
        owners = table("REPORTINGOWNER", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
    symbol = filings["ISSUERTRADINGSYMBOL"].fillna("").str.upper().str.strip()
    filings["ticker"] = symbol.str.replace(r"[./ ]", "-", regex=True)
    rows = (trades[trades["TRANS_CODE"].isin(_KINDS)]
            .merge(filings[filings["ticker"].isin(tickers)], on="ACCESSION_NUMBER")
            # A trade reported by several related owners is one trade
            .merge(owners.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER"))
    return pd.DataFrame({
        "ticker": rows["ticker"],
        "filed": pd.to_datetime(rows["FILING_DATE"], format="mixed"),
        "traded": pd.to_datetime(rows["TRANS_DATE"], format="mixed", errors="coerce"),
        "kind": rows["TRANS_CODE"].map(_KINDS),
        "shares": pd.to_numeric(rows["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(rows["TRANS_PRICEPERSHARE"], errors="coerce"),
        "insider": rows["RPTOWNERCIK"],
        "role": rows["RPTOWNER_RELATIONSHIP"],
    })


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
    from data.accounts import sec_headers
    from suggestions import load_universe

    parser = argparse.ArgumentParser(description="Collect insider trades from the SEC")
    parser.add_argument("--from", dest="first", type=int, default=2010, help="first year")
    parser.add_argument("--output", type=Path, default=_ROOT / "insiders.parquet")
    args = parser.parse_args()
    if not os.getenv("SEC_CONTACT", "").strip():
        sys.exit("Add SEC_CONTACT=<your email address> to .env first. The SEC refuses tools without one.")

    saved = pd.read_parquet(args.output) if args.output.exists() else pd.DataFrame(columns=["quarter"])
    wanted = quarters(args.first, date.today())
    wanted = [q for q in wanted if q not in set(saved["quarter"]) or q in wanted[-2:]]
    tickers, parts = set(load_universe()), []
    with httpx.Client(headers=sec_headers(), timeout=120) as client:
        for quarter in wanted:
            response = client.get(URL.format(quarter=quarter))
            time.sleep(PAUSE_SECONDS)
            if response.status_code != 200:
                print(f"{quarter}: not available ({response.status_code})")
                if response.status_code == 403:
                    break            # refused; asking again would not help
                continue
            parts.append(parse(response.content, tickers).assign(quarter=quarter))
            print(f"{quarter}: {len(parts[-1])} trades")
    if parts:
        new = pd.concat(parts)
        kept = saved[~saved["quarter"].isin(set(new["quarter"]))]
        pd.concat([kept, new] if len(kept) else [new], ignore_index=True).to_parquet(args.output)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
