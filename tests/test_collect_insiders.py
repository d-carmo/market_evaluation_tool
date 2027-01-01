"""Reading the SEC's insider-trading files."""
import io
import zipfile
from datetime import date

from scripts.collect_insiders import parse, quarters


def test_only_finished_quarters():
    assert quarters(2025, date(2026, 5, 1)) == ["2025q1", "2025q2", "2025q3", "2025q4", "2026q1"]


def test_keeps_open_market_trades_of_known_companies():
    tables = {
        "SUBMISSION": "ACCESSION_NUMBER\tFILING_DATE\tISSUERTRADINGSYMBOL\n"
                      "1\t05-JAN-2024\tbrk.b\n2\t06-JAN-2024\tOTHER\n",
        "NONDERIV_TRANS": "ACCESSION_NUMBER\tTRANS_DATE\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n"
                          "1\t03-JAN-2024\tP\t100\t350.5\n1\t03-JAN-2024\tA\t5\t0\n2\t03-JAN-2024\tP\t1\t1\n",
        "REPORTINGOWNER": "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_RELATIONSHIP\n"
                          "1\t77\tDirector\n1\t78\tTenPercentOwner\n2\t79\tOfficer\n",
    }
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as archive:
        for name, text in tables.items():
            archive.writestr(f"{name}.tsv", text)
    rows = parse(file.getvalue(), {"BRK-B"})
    assert len(rows) == 1                       # the grant, the stranger and the co-owner are gone
    trade = rows.iloc[0]
    assert (trade.ticker, trade.kind, trade.shares, trade.price) == ("BRK-B", "buy", 100, 350.5)
    assert str(trade.filed.date()) == "2024-01-05"
