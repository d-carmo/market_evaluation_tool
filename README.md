# Market Evaluation Tool

A Python-based market analysis and price-direction forecasting service for stocks,
cryptocurrencies, and commodity futures. Combines seven weighted signals (including Reddit
social-media sentiment), an XGBoost classifier, an LSTM deep-learning model, and an
accuracy-driven ensemble that self-adapts per ticker over time.

> **Disclaimer:** This project is a personal study and research exercise. It is not intended
> for use as serious investment advice or as the basis for any financial decisions. Forecasts
> produced by this tool are experimental and may be inaccurate. Always consult a qualified
> financial professional before making investment decisions.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Configuration Reference](#configuration-reference)
3. [User Guide](#user-guide)
4. [API Reference](#api-reference)
5. [Running in Production](#running-in-production)
6. [Architecture](ARCHITECTURE.md)

---

## Quick Start

### Prerequisites

- Python 3.11+
- `python3-venv` (`sudo apt install python3.12-venv` on Ubuntu)
- ~3 GB disk space (PyTorch model download on first use)

### Setup

```bash
# 1. Enter the project
cd market_evaluation_tool

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies  (~2–5 min for PyTorch)
pip install -r requirements.txt

# 4. Copy and edit configuration
cp .env.example .env   # or create .env directly
```

### Run the API server

```bash
source .venv/bin/activate
python serve.py
# API at http://localhost:8000   Swagger at http://localhost:8000/docs
```

### Run the Streamlit UI

```bash
# Second terminal
source .venv/bin/activate
streamlit run ui/app.py
# UI at http://localhost:8501
```

### CLI mode (no API needed)

```bash
source .venv/bin/activate
python main.py
```

### Populate training data

```bash
# Simulate historical predictions + accuracy (recommended before first use)
python training.py --save-to-db

# The same for one ticker (done automatically when a ticker is added)
python training.py --only MRNA --save-to-db
```

---

## Configuration Reference

All configuration lives in `.env`. Copy `.env.example` and remove sensitive values before
committing.

### Tickers

Tickers are managed via the Streamlit UI or directly in the database. Adding one starts a
background setup: price download, model training, a first forecast and a test on past prices
(about five minutes for a stock). Overview shows the progress. Interrupted setups resume when
the API starts.
`ticker.cfg` is used to seed the database on first run.

### Data

| Variable | Default | Description |
|----------|---------|-------------|
| `HISTORICAL_DAYS` | `365` | Calendar days of OHLCV history to fetch |
| `SUGGESTION_HISTORY_DAYS` | `4000` | Price bars used to train the stock ranking |
| `SUGGESTION_RETRAIN_DAYS` | `30` | Retrain and retest the stock ranking when older than this |
| `HISTORICAL_DAYS_CRYPTO` | `4000` | History for crypto, long enough for several Bitcoin halving cycles |
| `CACHE_TTL_HOURS` | `3` | How long fetched data is reused before re-fetching |

### Signal Weights

| Variable | Default | Indicator |
|----------|---------|-----------|
| `SIGNAL_WEIGHTS_RSI` | `1.0` | RSI overbought/oversold |
| `SIGNAL_WEIGHTS_MACD` | `1.5` | MACD histogram crossover |
| `SIGNAL_WEIGHTS_TREND` | `2.0` | SMA/EMA trend direction |
| `SIGNAL_WEIGHTS_VOLUME` | `0.8` | OBV volume flow |
| `SIGNAL_WEIGHTS_BB` | `1.0` | Bollinger Band position |
| `SIGNAL_WEIGHTS_STOCH` | `0.8` | Stochastic oscillator |
| `SIGNAL_WEIGHTS_SENTIMENT` | `0.5` | Reddit social sentiment (Phase 1) |

Per-ticker weights are learned automatically and stored in `ticker_weights`.
These values are the global defaults used before enough accuracy data accumulates.

### Reddit Sentiment (Phase 1)

| Variable | Default | Description |
|----------|---------|-------------|
| `REDDIT_CLIENT_ID` | *(empty)* | PRAW application client ID — sentiment disabled when empty |
| `REDDIT_CLIENT_SECRET` | *(empty)* | PRAW application client secret |
| `REDDIT_USER_AGENT` | `market_eval/2.0` | HTTP user-agent string |
| `SENTIMENT_TTL_HOURS` | `1` | How long Reddit post lists are cached |

Obtain credentials at [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) —
create a "script" type application.

### AI analyst

By default the brief is written by [Claude Code](https://claude.com/claude-code) on this machine in headless mode,
using your own sign-in and plan. It gets no tools, and the prompt holds market data and headlines only. Set an
address or a key to use another service with a Claude-compatible Messages API instead.

| Variable | Default | Description |
|----------|---------|-------------|
| `AI_ENABLED` | `true` | Write briefs automatically when the picks or the news change |
| `AI_BASE_URL` | *(empty)* | Address of a Claude-compatible service; setting this or a key stops using Claude Code |
| `AI_API_KEY` | *(empty)* | Key for that service, or for Anthropic's API when no address is set |
| `AI_MODEL` | *(empty)* | Model name; empty means the newest Opus (`opus`, or `claude-opus-5-6` for the API) |
| `AI_COMMAND` | `claude` | Where to find Claude Code if it is not on the `PATH` |
| `AI_TIMEOUT_SECONDS` | `600` | How long to wait for one answer |

`python ai_replay.py` tests the analyst on the past five years with a sliding window: it sees only what was known at
the end of each window, makes its calls, and is compared with what happened right after. After every 12 windows
it writes lessons for later windows. Each of those is also analysed without lessons, and the live brief only
uses them if they made the calls better. Names and dates are hidden so that
it cannot just remember. The first run makes about 110 AI calls; later runs only add new windows. Use `--restart`
after changing the model.

### Prediction

| Variable | Default | Description |
|----------|---------|-------------|
| `FORECAST_SHORT` | `3` | Short-horizon forecast in calendar days |
| `FORECAST_LONG` | `7` | Long-horizon forecast in calendar days |
| `FORECAST_EXTENDED` | `30` | Third forecast horizon in calendar days; `0` turns it off |
| `PREDICTOR_METHOD` | `ensemble` | `pooled` (recommended) \| `statistical` \| `ml` \| `lstm` \| `rf` \| `ensemble` \| `rf_ensemble` |
| `PREDICTOR_METHOD_CRYPTO` | *(empty)* | Method for crypto only; empty = same as `PREDICTOR_METHOD` |
| `POOLED_RETRAIN_DAYS` | `7` | Retrain the shared `pooled` model when it is older than this |
| `ML_LABEL_THRESHOLD` | `0.005` | Min move (0.5%) to classify as UP/DOWN; below = FLAT |
| `RETRAIN_MIN_RECORDS` | `30` | New accuracy records needed before auto-retraining |
| `ACCURACY_CHECK_INTERVAL_HOURS` | `1` | Background accuracy evaluation frequency |

### LSTM (Phase 3)

| Variable | Default | Description |
|----------|---------|-------------|
| `LSTM_SEQUENCE_LEN` | `60` | Look-back bars per training sequence |
| `LSTM_HIDDEN_UNITS` | `128` | LSTM hidden layer size |
| `LSTM_EPOCHS` | `50` | Training epochs per (ticker, horizon) pair |
| `LSTM_BATCH_SIZE` | `32` | Mini-batch size |
| `LSTM_DEVICE` | *(empty)* | `cpu`, `cuda` or `xpu`; empty = CUDA if present, else CPU |

### Storage

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_PATH` | `market_eval.db` | SQLite file path (relative, no `..`) |
| `MODEL_DIR` | `.models` | Directory for XGBoost `.json` and LSTM `.pt` model files |

### API Server

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `127.0.0.1` | Bind address. Use `0.0.0.0` only behind a proxy |
| `API_PORT` | `8000` | TCP port |
| `API_TOKEN` | *(empty)* | `X-API-Key` bearer token. Empty = open/dev mode |

### Database Backend (MySQL)

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_TYPE` | `sqlite` | `sqlite` or `mysql` |
| `DATABASE_URL` | *(empty)* | Full SQLAlchemy URL — overrides all other `db_*` settings |
| `MYSQL_HOST` | `localhost` | MySQL host |
| `MYSQL_PORT` | `3306` | MySQL port |
| `MYSQL_USER` | `market_eval` | MySQL user |
| `MYSQL_PASSWORD` | *(empty)* | MySQL password |
| `MYSQL_DATABASE` | `market_eval` | MySQL database name |

### Concurrency

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_FETCH_WORKERS` | `8` | Thread pool size for parallel yfinance fetching |
| `MAX_COMPUTE_WORKERS` | `4` | Process pool size for feature engineering |

---

## User Guide

### Overview Page

Displays the most recent prediction for every configured ticker. The **7-day ranking**
column marks stocks among the 20 best of the S&P 500 ranking. **Indicator signal** (BUY / HOLD /
SELL) is background only: past signals did no better than the ticker's average. The **3d / 7d / 30d Acc %**
columns show historical direction accuracy for that ticker once enough evaluations
have accumulated.

The page has five tabs. **AI brief** is the place to start: an AI analyst reads the rankings, tests, company
accounts, calendar and headlines, and writes one page with its conclusion, 3 to 5 ideas per period with reasons
and risks, what connects them, and what to watch. It may only choose from the ranked picks and only quote
figures it was given; anything else is rejected. Its ideas are scored later against an S&P 500 fund. See
[AI analyst](#ai-analyst). **My tickers** is the table above. **Top picks** ranks your stocks
against the S&P 500 (`universe.csv`) for each horizon and shows:

- a **suggested trade block**: which companies to buy together, when to buy and sell, and the
  average outcome, likely range and chance of a profit measured in testing. Choose the period,
  a focused or a sector-spread set, and the amount. The block furthest ahead of an S&P 500 fund is
  suggested for each period, unless none was ahead after costs.
- **why each stock was picked**: what moved it up and held it back, read from the ranking model itself, and
  how its rank changed since the previous ranking
- the 20 best-ranked members, with normal price swing, 6-month trend and earnings information
- what such picks earned in a walk-forward test, compared with an S&P 500 index fund over the same days
- recent headlines about the picks, from `news.db` (background only, not used for ranking)
- where your own stocks rank, live results of past picks, and the crypto outlook

**Strategies** compares ways of investing against simply owning an S&P 500 fund:

- **Best odds** (top of the Guide) — every option for 3, 7 and 30 days with its chance of a gain and of
  beating an S&P 500 fund over the last five years (crypto: 12 months); anything proven is marked ✅
- **Guide** — a best guess for each strategy today: what to do, how much, when to sell and how
  sure it is, plus a starting mix for a cautious, balanced or bold investor
- **Summary** — market light, how each strategy tested, and how it works
- **Compare** — growth, losses and lead over the index, plus real funds of the same type
- **What to hold** — each strategy's current list
- **Valuation** — whether a company looks under- or overvalued against its sector and its own past
- **Crypto** — Bitcoin and Ethereum, held or trend-followed, a small Bitcoin part next to an
  index fund, and the state of each of your coins
- **Build a mix** — split an amount over the strategies and see how it would have done
- **Paper results** — every strategy followed with pretend money from its first update

Company accounts come from SEC filings and refresh weekly (the first download takes about
5 minutes). To run it by hand: `python strategies.py`, after `python suggestions.py`.

**News & events** shows where news has been worth something in testing:

- **Companies in the news** — S&P 500 stocks that moved over 3 times their usual day with 3 or more
  headlines, which tended to keep going the same way for a week
- **Coming up** — Fed decisions, US jobs and inflation reports, with how much bigger moves usually are
- **Next Fed decision** — what Treasury bills point to, and how often that was right
- **Crypto launches** — a warning around new funds, futures and listings
- **How the patterns have done** — five-year record, and a log of every new case with its result

Headlines are not downloaded automatically. Run this daily, then reload the page:
`python scripts/collect_news.py && python news_signals.py`. Dates live in `market_events.csv`,
which you can edit; add crypto launches there. Fed outcomes are filled in from the Fed's website. Add the
next year's report and meeting dates each December. By hand: `python news_signals.py`.

These tabs update with every price refresh while the API runs (`ANALYSIS_REFRESH_HOURS`, 3 by default), with **Update now**, or with `python suggestions.py`.
Rankings are for research, not financial advice.

Use **Manage Tickers** to add or remove symbols. Use **Analyze All** to refresh every
ticker at once.

### Forecasts Page

Deep-dive into a single ticker:

- **Chart** tab — candlestick with Bollinger Bands and RSI sub-panel
- **Forecast** tab — current price vs short/long midpoint with low/high range
- **Signals** tab — all 7 individual signal directions and raw values
- **History** tab — last 30 stored predictions

### Accuracy Page

- **Run Evaluation** — compares past-horizon predictions to actual closing prices.
  Also runs automatically every hour.
- Summary cards show **direction accuracy** and **mean price error %** per horizon.
- **Retrain** / **Train All** — retrains the models on the latest data. Signal weights and
  ensemble blend weights are adjusted separately, whenever predictions are scored.

### Models

Model files are stored in `.models/`:

```
.models/<TICKER>_<horizon>d.json          # XGBoost weights
.models/<TICKER>_<horizon>d.json.sha256   # XGBoost integrity sidecar
.models/<TICKER>_<horizon>d_lstm.pt       # LSTM checkpoint (state_dict + scaler)
.models/<TICKER>_<horizon>d_lstm.pt.sha256
```

XGBoost models are trained at startup for any ticker without a model file.
LSTM models are trained when the accuracy evaluator triggers retraining.

### Shared model (`PREDICTOR_METHOD=pooled`)

One XGBoost model per horizon for stocks and commodities, and a separate one for crypto
that adds Bitcoin features. Each is trained on all its tickers together. It trains at startup and again every `POOLED_RETRAIN_DAYS`; `POST /ml/train`
forces it. Confidence is calibrated on held-out data, and BUY / SELL only appears when
a forecast is in the model's most confident 20% *and* that group clearly beat always
guessing UP on the holdout. Everything else is HOLD.

Check it on your own history, without changing any settings:

```bash
python training.py --method pooled --test-days 900
```

See [ACCURACY_PLAN.md](ACCURACY_PLAN.md) for the reasoning and measured results.

### Collecting news headlines

```bash
python scripts/collect_news.py                  # the last 7 days
python scripts/collect_news.py --from 2017-01   # backfill to today
```

Headlines go to `news.db`. They appear on the Top picks tab and drive the company signals on the
News & events tab. They did not improve the ranking in testing, so no model uses them. The script obeys each site's
robots.txt and skips what is not allowed. Check each site's terms of use first.

Insiders' trades (for testing only) need a contact address, which the SEC asks of automated tools:
add `SEC_CONTACT=<your email>` to `.env`, then run `python scripts/collect_insiders.py`. The same
setting lets the app refresh company accounts for the valuations.

The API also saves analysts' profit forecasts and rating changes for the S&P 500 to `analysts.db`
once a day, for later testing; no model uses them yet. To save them by hand:

```bash
python -m data.analysts
```

### API Authentication

When `API_TOKEN` is set, every request requires:

```
X-API-Key: <your-token>
```

Generate a token: `python -c "import secrets; print(secrets.token_hex(32))"`

---

## API Reference

Full interactive docs at `http://localhost:8000/docs`.

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/analyze/` | Run full pipeline for a ticker; persist and return result |
| `GET`  | `/analyze/{ticker}/latest` | Most recent stored prediction |
| `GET`  | `/analyze/{ticker}/chart` | OHLCV + indicators for charting |
| `GET`  | `/suggestions/` | Ranked stocks per horizon with tested and live results |
| `GET`  | `/strategies/` | Strategy tests, holdings, valuations, market light, paper portfolios |
| `GET`  | `/suggestions/blocks` | Trade blocks with expected outcomes |
| `POST` | `/suggestions/refresh` | Update the ranking in the background |
| `GET`  | `/brief/` | AI brief with its live record and its test on past windows |
| `POST` | `/brief/refresh` | Write a new AI brief in the background |
| `GET`  | `/predictions/` | One latest prediction per ticker |
| `GET`  | `/predictions/{ticker}/history` | Prediction history (default 50, max 500) |
| `GET`  | `/accuracy/{ticker}/summary` | Direction accuracy + mean price error |
| `GET`  | `/accuracy/{ticker}/records` | Raw accuracy evaluation records |
| `GET`  | `/accuracy/{ticker}/weights` | Per-ticker learned signal weights |
| `POST` | `/accuracy/{ticker}/weights/reset` | Reset per-ticker weights to global defaults |
| `POST` | `/accuracy/evaluate` | Manually trigger accuracy evaluation |
| `POST` | `/ml/retrain/{ticker}` | Retrain XGBoost + LSTM for one ticker |
| `POST` | `/ml/train` | Train all tickers |
| `POST` | `/tickers/` | Add a ticker and start its background setup |
| `GET`  | `/tickers/setup` | Progress of those setups since the API started |
| `GET`  | `/health` | Health check (no auth required) |

All endpoints except `/health` require `X-API-Key` when `API_TOKEN` is configured.

---

## Running in Production

1. **Set a strong API token:**
   ```bash
   python -c "import secrets; print(secrets.token_hex(32))"
   ```

2. **Set Reddit credentials** (optional — enables sentiment signal):
   ```
   REDDIT_CLIENT_ID=your_id
   REDDIT_CLIENT_SECRET=your_secret
   ```

3. **Restrict CORS** to your Streamlit domain:
   ```
   CORS_ORIGINS=https://yourdomain.com
   ```

4. **Use a reverse proxy** (nginx, Caddy) and bind uvicorn to `127.0.0.1`:
   ```
   API_HOST=127.0.0.1
   ```

5. **Pre-populate training data:**
   ```bash
   python training.py --save-to-db
   ```

6. **Run with a process manager** (systemd, supervisor):
   ```bash
   /path/to/.venv/bin/python serve.py
   /path/to/.venv/bin/streamlit run ui/app.py --server.port 8501
   ```

7. **SQLite vs MySQL:** SQLite with WAL mode is suitable for single-server deployments.
   For high concurrency set `DB_TYPE=mysql` (or `DATABASE_URL=mysql+pymysql://...`).

---

## Architecture

For a detailed breakdown of the system layers, module structure, data flow, design
principles, and dependency rules, see [ARCHITECTURE.md](ARCHITECTURE.md).
