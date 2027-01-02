# Accuracy Improvement Plan

Living document: status and results are updated as each step lands.

| # | Step | Status |
|---|------|--------|
| 1 | Shared (pooled) models with market-relative features | Done. Crypto: on. Stocks: opt-in with `PREDICTOR_METHOD=pooled` |
| 2 | Align training horizon with scoring horizon | Done |
| 3 | Fix the LSTM one-bar offset | Done; all models retrained 2026-12-30 |
| 4 | Validate, calibrate, and gate on confidence | Done |
| + | Third forecast horizon: 30 days | Done |
| + | Separate crypto model and per-type config | Done, live |
| + | News headline collector | Done; used by the News & events tab, not for ranking |
| + | Stocks: rank against each other, Top picks tab | Done, live |
| 5 | Repair the feedback loop | Done 2026-12-31; effect on accuracy not yet measured |
| 6 | Fix the inputs (sentiment, SHIB) | SHIB prices fixed; sentiment history still missing |

## Starting point (2026-12-30)

About 100k scored predictions in `market_eval.db`, mostly simulated:

| | 3 days | 7 days |
|---|---|---|
| Recorded accuracy (UP/DOWN/FLAT) | 42.5% | 45.6% |
| Always guessing UP | 45.2% | 48.2% |
| UP vs DOWN only (FLAT excluded) | 50.6% | 51.4% |

Offline walk-forward on cached prices (last ~2.5 years, purged training windows):

| Model | 3 days | 7 days |
|---|---|---|
| Always UP | 47.0% | 48.9% |
| Current XGBoost, one per ticker | 45.7% | 47.4% |
| Pooled, same features | 48.0% | 49.4% |
| Pooled + market-relative features | 48.1% | 49.9% |
| Its most confident 20% | 52.3% | 56.6% |

The pooled model's gain over the current XGBoost is about 2.5 points and
statistically significant. Its ~1 point lead over always-UP is not. The ticker
list was chosen with hindsight, so live results should be expected to be lower.

## Steps

### 1. One shared model
**Problem:** each ticker has only 1,000-2,000 overlapping rows, too few for its own model.
**Change:** train one XGBoost per horizon on all tickers, adding volatility-scaled
returns, market trend and rank against other tickers.
**Done:** `prediction/pooled.py`, `pooled_features.py`, `pooled_predictor.py`. Retrains
weekly (`POOLED_RETRAIN_DAYS`). Per-ticker models still exist for the other methods.

### 2. Horizon alignment
**Problem:** labels look 3/7 *trading bars* ahead, scoring looks 3/7 *calendar days*
ahead. Friday stock forecasts are scored on Monday and did worst (38% at 3 days).
**Change:** build labels from the first bar on or after date + horizon calendar days,
and score live predictions with the same rule.
**Done:** `prediction/labels.py` is used by every trainer and the simulator. Predictions
now store the bar they were based on (`predictions.bar_at`, added automatically at
startup), and the evaluator waits for the first *finished* bar on or after the target.
Already-scored records keep their old scores.

### 3. LSTM offset
**Problem:** training windows end one bar before the labelled bar; live windows
include the current bar.
**Change:** include the labelled bar in the training window.
**Done:** `prediction/lstm_trainer.py`. The accuracy effect has not been measured.

### 4. Validation, calibration, confidence gate
**Problem:** no holdout or early stopping; >90% confidence was right only 43-47% of the time.
**Change:** purged time-based holdout, early stopping, calibrated probabilities,
always-UP baseline shown next to accuracy, and signals only when confidence is high.
**Done:**
- Shared model, XGBoost and LSTM: purged holdout, early stopping, calibration, refit.
  Random forest: holdout and calibration.
- Always-UP baseline in the API summary, both UI pages and the simulator.
- Shared model only: BUY/SELL now comes from high-confidence forecasts instead of the
  indicator score. "High" means the most confident 20%, and only if that group beat
  always-UP on the holdout by more than one week-clustered standard error.

### Added: 30-day horizon
- `FORECAST_EXTENDED=30` (default; `0` turns it off). Forecast, stored, scored and shown
  on the Overview, Forecasts and Accuracy pages next to 3 and 7 days.
- Older predictions have no 30-day forecast, so live 30-day accuracy starts 30 days
  after the first new ones. Until then only the simulator can measure it.
- BUY/SELL is still based on 3 and 7 days only.
- Price targets project the recent trend at most 7 days ahead. Projecting it a full
  month gave a 35.7% average miss, capped 21.9%, assuming no change 15.4%.
- The evaluator now undoes later stock splits and ignores dividends, so predictions
  scored late are judged fairly, and downloads each ticker once.

### 5. Feedback loop
**Problem:** live blend updates looked for `ml` / `lstm` / `rf` results, but the ensemble
stores `rf_ensemble` and never recorded what each model said, so all 51 tickers still had
the 0.50/0.25/0.25 defaults. The old formula also drifted towards equal shares when models
were equally good, and counted the same results again on every run. Up-weighting wrong
predictions 1.5x mostly taught the models noise.
**Done:**
- Forecasts store each model's own direction; scoring copies it to the accuracy records.
- Blend weights are recomputed from up to 200 scored forecasts, one per price bar and
  horizon, and stay near the defaults until there is enough evidence.
- The 1.5x weighting is gone, in live retraining and the simulator.
- Forecasts stored before this fix have no per-model record, so weights start moving only
  after a ticker has 10 newly scored forecasts.

- The per-ticker *signal* weights (RSI, MACD, trend...) had the same double counting, and some
  had reached the 5.0 limit. They are now recomputed too: the default, raised or lowered by how
  often the signal was right. All 51 tickers were reset this way; RSI now spans 0.85 to 1.22.

**Why almost everything says HOLD:** each indicator fires only on rare events, so scores seldom
reach the 0.25 needed (93% HOLD in all scored forecasts). Crypto needs a high-confidence
forecast from its shared model, which none has now. Loosening the rule is not justified: over
2019-2026, returns after BUY and SELL calls did not differ reliably from the same ticker's
average (stocks at 7 days: BUY -0.31 points, -0.92 to +0.30; SELL +0.05, -0.58 to +0.70).

### 6. Inputs (partly done)
- Sentiment is always 0 in training rows, so models cannot learn from it. Store its
  history or drop it.
- Fixed: prices below 1 keep 6 significant digits, so SHIB-USD no longer rounds to zero.
  Zero prices already stored for it remain.

## Results after steps 1-4

`python training.py --method pooled --test-days 900`, 51 tickers, prices to 2026-04-19:

| | 3 days | 7 days |
|---|---|---|
| Shared model | 47.9% | 50.3% |
| Always UP, same outcomes | 47.0% | 49.0% |
| Average stated confidence | 47.7% | 50.5% |

- **Confidence is now honest** on average: stated and actual accuracy match.
- **The lead over always-UP is not statistically significant** (95% range of the
  difference: -1.1 to +2.8 points at 3 days, -1.6 to +4.1 at 7 days).

Confidence gate, two versions tried on the same period:

| Gate opens when confident forecasts... | 3 days | 7 days |
|---|---|---|
| beat always-UP at all (first version) | 53.5% vs 47.2% (n=1637) | 54.8% vs 52.8% (n=1264) |
| beat it by over one standard error (current) | 47.3% vs 45.6% (n=423) | 62.4% vs 58.7% (n=242) |

The first version looked better at 3 days here, but on current data it opened on a
0.4 point holdout edge and marked 33 of 51 tickers BUY. The strict one opened in only
one of five refits per horizon, too few to judge. On the latest cached data it is
closed for both horizons, so every action is HOLD.

## Refresh with data to 2026-12-30

Same command, shared model, 900 days ending 2026-12-30:

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Shared model | 45.6% | 48.9% | 51.8% |
| Always UP, same outcomes | 44.0% | 46.1% | 49.4% |
| 95% range of the difference (points) | -0.6 to +3.9 | +0.2 to +5.4 | -1.4 to +6.2 |
| Average stated confidence | 49.0% | 52.5% | 53.2% |
| High-confidence forecasts | 51.8% vs 40.3% (n=139) | none | none |

- The lead at 7 days is just statistically significant here, but **it does not hold over
  10 years** (next section).
- 30-day outcomes overlap heavily: 900 days holds only about 30 independent months.
- **Confidence is 1-4 points too high** on this newer data, so the earlier "honest
  confidence" result only partly held up.
- The most recent refit period (from 2026-07-03) was the weakest: 39%, 44% and 38%.

Scoring the April 2026 backlog (2,223 outcomes, old models, one rising market week):
51.9% vs 62.5% always-UP at 3 days, 45.0% vs 74.8% at 7 days.

## Ten-year test (2017-2026)

Same 51 tickers, prices from 2010, shared model refit every January, about 24,500
predictions per horizon. Ranges are 95%, resampled in 60-day blocks.

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Shared model | 45.4% | 47.3% | 50.5% |
| Always UP | 44.7% | 47.7% | 51.6% |
| Difference (points) | +0.7 (-0.5 to +1.9) | -0.4 (-1.7 to +0.8) | -1.2 (-3.5 to +1.1) |

**The shared model has no proven edge over always-UP at any horizon.** High-confidence
forecasts did not beat it reliably either.

### Extra inputs tried (offline only, not in the app)

Change in accuracy when added to the shared model, in points:

| Added features | 3 days | 7 days | 30 days |
|---|---|---|---|
| Bitcoin trend + halving clock, crypto only | -0.1 (-1.8 to +1.6) | +0.9 (-2.1 to +3.9) | **+8.8 (+3.3 to +15.2)** |
| VIX, rates, dollar, S&P, credit, all tickers | -0.4 (-1.3 to +0.7) | -0.8 (-2.1 to +0.4) | +1.3 (-0.5 to +3.2) |
| News tone, crypto only | **+1.9 (+0.3 to +3.6)** | **+2.3 (+0.7 to +4.0)** | +2.4 (-1.6 to +6.8) |
| News tone, stocks and commodities | -0.8 (-1.7 to 0.0) | -0.7 (-1.5 to +0.1) | +0.1 (-1.1 to +1.4) |

- **Bitcoin cycle:** at 30 days crypto reached 52.7% vs 46.2% always-UP (+0.4 to +13.2).
  Bitcoin price features alone gave no gain (-3.1 vs always-UP); it depends on "days
  since halving", i.e. on about three cycles. Promising, not proven.
- **Altcoins follow Bitcoin within the same week** (rank correlation 0.67), but
  Bitcoin's last 5 days say almost nothing about their next 7 (0.01).
- **News tone** (GDELT, English "stock market" coverage, used with a one-day lag) tracks
  the past week's stock moves (0.19 to 0.27) far more than the future (-0.08 to 0.00).
  The crypto gain is over the shared model, not significant against always-UP.
- About a dozen comparisons were made, so one or two would look significant by luck.

### News sources

| Source | Status |
|---|---|
| CNN, Bloomberg websites | robots.txt blocks Claude's crawlers but allows general ones; `scripts/collect_news.py` is for the user to run |
| Yahoo Finance RSS | robots.txt blocks all bots; only about 20 current items anyway |
| GDELT | Market-wide tone 2017-2026 obtained; per-outlet requests were rate-limited |
| Reddit | Supported by the app, but no credentials set and no data ever stored |
| Twitter/X | Not checked |

## Separate crypto model

`PREDICTOR_METHOD_CRYPTO=pooled` gives crypto its own model: trained on crypto only, with
Bitcoin trend, shock and halving features, and about 11 years of history
(`HISTORICAL_DAYS_CRYPTO=4000`). Stocks and commodities follow `PREDICTOR_METHOD`.

App simulator, refit yearly, percentage-point lead over always-UP with 95% ranges:

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Crypto (from 2018-11, about 7,400 each) | +3.0 (-0.1 to +6.0) | +0.9 (-2.4 to +4.5) | +3.7 (-5.1 to +12.8) |
| Stocks (from 2021-12, about 8,900 each) | -1.3 (-3.0 to +0.1) | -0.6 (-1.3 to 0.0) | +0.1 (-0.8 to +1.0) |

An earlier offline run (2017-2026, history from 2014, January refits) showed +9.5 points
for crypto at 30 days (+0.5 to +19.0). It did **not** hold up with other refit dates and
start, so the 30-day crypto edge is unproven and sensitive to the setup.

### Re-check on 2026-12-31: no proven skill
The outlook said DOWN for nearly every coin with about 50% confidence. Refit every six months,
2019-2026, about 35,000 forecasts per horizon, lead in points with 95% ranges:

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Against always UP | +1.7 (-1.8 to +5.2) | +0.9 (-4.4 to +6.7) | +1.7 (-7.4 to +11.3) |
| Against always DOWN | +1.4 (-1.2 to +4.0) | -0.7 (-4.0 to +2.4) | +0.2 (-9.5 to +9.6) |

- The confidence gate compared only with always UP, which any model that says DOWN beats in a
  falling market. Forecasts it let through at 3 days were right 42% of the time against 51% for
  always UP. It must now beat both.
- The outlook shows each coin's trend and usual range instead of a direction. Predicted from
  earlier years only, the range held 81%, 81% and 80% of moves at 3, 7 and 30 days.

### Month-of-year patterns (2014-2026, offline only, not in the app)
- Differences between months are what luck gives: 56% of random shuffles were as strong for
  Bitcoin, 75% for the median altcoin.
- They do not persist: the ranking of months until 2020 and since 2021 correlates -0.36 and -0.16.
- Forecasting each month from the same month in earlier years was right 48% of the time for
  Bitcoin (always UP 54%) and 51% for altcoins (always DOWN 59%).
- The one oddity: the median altcoin fell in all 9 Junes. Bitcoin rose in 5 of 11.

### Wider calendar and link scan (2026-12-31, offline only)
- Month, week of year, weekday and day of month, for Bitcoin, the median altcoin and altcoins
  minus Bitcoin: 11 of 12 scans were within luck (p 0.07 to 0.94). The exception is altcoins minus
  Bitcoin by weekday (p < 0.01), strongest on Saturdays.
- Links at lags of 1-12 months: 0 of 48 stood out. At 1-52 weeks: 6 of 208, about 10 expected by luck.
- Calendar inputs plus each coin's own same-month history in the crypto model changed accuracy by
  -0.7 (-2.1 to +0.9), +0.3 (-1.6 to +2.3) and -0.5 (-5.3 to +4.0) points at 3, 7 and 30 days.

### Futures funding rates (Binance, 2019-2026, offline only)
About 93,000 payments for 13 coins; GRAM left out. Not in the app.
- Added to the crypto model (mid-2021 on), accuracy changed by -1.8 (-3.8 to -0.3), -1.9 (-6.8 to
  +1.6) and +0.4 (-6.8 to +7.6) points at 3, 7 and 30 days.
- Coins with lower funding did slightly better than the others (rank correlation -0.03, -0.05 and
  -0.06, ranges clear of zero). As a trade it is unproven: the 4 lowest beat the average coin by
  +0.15 (-0.07 to +0.46), +0.17 (-0.21 to +0.60) and +0.29 (-1.70 to +2.50) points before costs.

### Altcoins after a big Bitcoin move (2017-2026)
- Same day: Bitcoin +5% or more, median altcoin +6.4%; Bitcoin -5% or more, -9.2%.
- After big rises: no reliable follow-through at 1, 3, 7 or 30 days.
- After drops of 8% or more (49 events): median altcoin -5.7% over the next 7 days
  against -1.1% normally, and 2.4 points worse than Bitcoin (0.5 to 4.5).
- Coins that lagged Bitcoin's move did not catch up reliably.

## What was tried for stocks (2017-2026, about 16,500 predictions per horizon)

| Variant | 3 days | 7 days | 30 days |
|---|---|---|---|
| Up/down, own stocks only, vs always-UP | +0.3 | +0.2 | +0.3 |
| Up/down, plus 151 other large caps, vs always-UP | -0.7 | -0.2 | 0.0 |
| **Beats the median stock, 188 tickers, vs 50%** | **+1.4 (+0.5 to +2.3)** | **+1.1 (+0.1 to +2.0)** | +1.0 (-0.4 to +2.4) |

The "beats the median" edge is real but small, and buying the top fifth against the bottom
fifth earned nothing (-0.1% to -0.9%), so it is not a trading edge as it stands.

## Top picks on the S&P 500 (current version)

Ranks the S&P 500 (`universe.csv`, one share class each) plus your own stocks; the 20 best
index members are the picks. A company counts only **from the day it joined the index**, in
training and in testing.

Walk-forward 2017-2026, **buying at the next market open**, returns per holding period
before costs of about 0.1%:

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Average gain of the 20 picks | +0.12% | +0.59% | +1.64% |
| Average member | +0.06% | +0.26% | +1.23% |
| Difference (points, 95% range) | +0.06 (-0.06 to +0.19) | **+0.32 (+0.14 to +0.55)** | +0.41 (-0.22 to +1.05) |
| Picks that gained / all members | 53% / 52% | 55% / 54% | 56% / 57% |
| Worst 1 in 20 periods | -3.3% | -4.5% | -8.8% |
| Years ahead | 7 of 10 | **9 of 10** | 8 of 10 |

**Buying price matters.** Earlier tests bought at the same close the ranking was computed
from, which is impossible in practice and showed +0.37 at 7 days. In an offline check the
7-day lead fell from +0.37 at that close to +0.31 at the next open and +0.25 at the next
close, so buy promptly.

### Is the lead skill, or just jumpier stocks? (2026-12-31)
The picks move more than the average stock, and companies that crashed out of the index are missing,
which flatters jumpy stocks most. Leads are therefore also measured against the equally volatile
tenth of stocks, and the verdict now uses that (`fair_edge`). Points per period, before costs of 0.10:

| Picks | Lead over average | Lead over equally volatile stocks |
|---|---|---|
| 3 days, top 20 | +0.06 | +0.03 (-0.06 to +0.12) |
| 7 days, top 20 | +0.35 | +0.21 (+0.07 to +0.36) |
| 7 days, spread block | +0.31 | +0.20 (+0.05 to +0.36) |
| 7 days, focused block | +0.26 | +0.13 (-0.09 to +0.33) |
| 30 days, top 20 | +0.42 | +0.09 (-0.37 to +0.54) |

So no block counts as proven after costs any more; the 7-day ones are "weak". Two ways to build on
it did not help: training against equally volatile stocks (top 20: -0.01, -0.07 to +0.06) and
keeping stocks while they rank in the best 40 to 150 (fair lead after costs +0.05 to +0.11, against
+0.12 now).

### Short selling (FINRA, offline only)
Short positions twice a month since June 2021 (used 10 business days after settlement) and daily
short-sale volume since August 2018. Tested on 2020-2026, change in the top 20's 7-day lead:
positions +0.02 (-0.07 to +0.10), volume +0.05 (-0.03 to +0.13); spread block -0.07 and -0.03.
At 30 days -0.10 and +0.06, also within luck. Not added.

### Rankings for 3, 6 and 12 months (offline only)
| Period | Top 20 minus average | Minus equally volatile stocks | 20 most volatile minus average |
|---|---|---|---|
| 91 days | +2.3 (+0.4 to +4.3) | +0.6 (-0.4 to +1.7) | +2.9 |
| 182 days | +6.1 (+2.7 to +9.7) | +3.0 (+1.2 to +4.6) | +6.5 |
| 365 days | +12.6 (+2.7 to +23.1) | +6.1 (+0.8 to +11.4) | +12.9 |

Not added: simply holding the 20 most volatile survivors "earns" as much. In 2017 only about 357
of 500 companies are in the data, and the average stock here beats the real equal-weight index
fund (RSP) by 2.6 points a year. From 2023 the lead over equally volatile stocks is within luck.
Company accounts as extra inputs changed the lead by +0.2, -2.7 and -5.2 points. Judging these
periods needs prices of companies that left the index.

### Insider trades (SEC, offline only)
335,161 open-market trades from 2010 to March 2026 (`scripts/collect_insiders.py`), used from the
day they were filed, bought at the next open. 2013-2026, officers and directors, $10,000 or more:

| Signal | Stock-days | 7 days: lead over equally volatile | 30 days |
|---|---|---|---|
| 1+ bought in 30 days | 4.7% | -0.01 (-0.07 to +0.06) | -0.07 (-0.27 to +0.13) |
| 2+ bought in 30 days | 1.1% | -0.11 (-0.26 to +0.06) | -0.13 (-0.57 to +0.31) |
| Bought after a fall of 20% | 0.7% | -0.28 (-0.77 to +0.13) | -0.28 (-1.20 to +0.61) |

As inputs to the ranking: +0.03 (-0.02 to +0.09) at 7 days, +0.05 (-0.11 to +0.20) at 30. Not added.

### Analyst changes and quarterly profits, sliding over 2013-2026
Forecasting at each past date from what was known, then checking the outcome. Highest or lowest
fifth by price-target changes, rating changes, expected profit growth, its change, and profit
beats: no lead over equally volatile stocks beyond luck at 7 or 30 days, and at most 1 point
more or less often up. True past profit forecasts exist only for the last 90 days.

In the 7-day ranking, analyst changes first gave +0.06 (+0.02 to +0.09), 9 of 10 years. That was
luck. With six other seeds: -0.01 (-0.05 to +0.03); on other dates +0.03 (-0.01 to +0.07); with
another company's analyst history instead, 0.00 and +0.01. **Any new input must pass this check.**

The same check lowers the ranking's own lead over equally volatile stocks: top 20 +0.17 (+0.02 to
+0.32) and +0.11 (-0.03 to +0.25) on other dates; spread block +0.10 and +0.06. The reported +0.21
and +0.20 come from one seed and one set of dates.

### Averaged ranking (2026-12-31, live from the next retest)
Each ranking is now the average of five models that differ only in their seed, and results cover
every possible start day (2,508 instead of 502). Two single models shared 76% of their picks; two
averages of three shared 86%. This gives steadier picks and an honest record, not a higher lead.
Points per period before costs of 0.10, against equally volatile stocks:

| | Top 20 | Focused | Spread |
|---|---|---|---|
| 3 days | +0.06 (0.00 to +0.12) | +0.05 (-0.02 to +0.13) | +0.02 (-0.04 to +0.08) |
| 7 days | +0.12 (+0.01 to +0.23) | +0.09 (-0.04 to +0.22) | +0.06 (-0.04 to +0.16) |
| 30 days | +0.10 (-0.35 to +0.54) | +0.03 (-0.54 to +0.60) | -0.04 (-0.46 to +0.38) |

The short-term rebound strategy, now averaged over its five start days, grew 10.0% a year after
costs, not 20.3%, against 14.4% for the index fund. The old figure was one model on one start day.
Tables elsewhere in this file that predate this used one model and one set of start days. A full
retest takes about 10 minutes and runs every 30 days.

### Trade blocks
Two fixed sets per horizon, sized by risk since 2026-12-31 (see below): **focused** (10 best ranked) and
**spread** (15 best with at most 3 per sector). Same test, before costs; the last three
columns are after costs.

| Block | Lead over average member (points) | Years ahead | Chance of profit | All members | Beats average |
|---|---|---|---|---|---|
| 3 days focused | +0.07 (-0.10 to +0.23) | 6 of 10 | 51% | 49% | 53% |
| 3 days spread | +0.05 (-0.07 to +0.16) | 7 of 10 | 50% | 49% | 54% |
| 7 days focused | +0.34 (+0.10 to +0.59) | 8 of 10 | 55% | 58% | 54% |
| **7 days spread** | **+0.32 (+0.13 to +0.55)** | **10 of 10** | 57% | 58% | 56% |
| 30 days focused | +0.32 (-0.44 to +1.13) | 7 of 10 | 60% | 67% | 50% |
| 30 days spread | +0.33 (-0.25 to +0.92) | 8 of 10 | 60% | 67% | 53% |

- The suggested block is the "proven" one with the highest low end of its range, if any.
- Blocks do **not** make a profit more often than buying everything; they earn more on average.
- The 7-day pass is narrow: the low end must exceed 0.10 and is 0.13 (spread) and 0.10 (focused).
- Another offline run of the same spread rule, trained on slightly different data, gave only
  +0.20 (+0.03 to +0.38), so the size of the lead is uncertain.
- The likely range scales with current volatility. On 2022-2026 data it held 82-87% of
  outcomes (target 80%); a fixed range held only 66-72%.
- Sectors are today's, applied to all years.

**Sizes by risk (2026-12-31).** Equal parts gave a very jumpy stock the same money as a calm one.
Amounts are now proportional to 1 / recent volatility. The 7-day spread block, same data, before
costs:

| Sizes | Gain | Lead (points) | Worst 1 in 20 | Chance of profit |
|---|---|---|---|---|
| Equal parts | +0.57% | +0.31 (+0.12 to +0.53) | -5.2% | 57% |
| By risk | +0.55% | +0.28 (+0.10 to +0.49) | -4.6% | 58% |

The difference in gain is within luck; the point is smaller bad weeks. The pass is now even
narrower (low end 0.104 against 0.10 needed). The table above is from the equal-parts version.
The paper portfolio of the short-term rebound strategy still uses equal parts.

**Hindsight matters.** Testing today's 500 companies over the whole period gave +0.11, +0.33
and +0.89 points for the top 10%. Counting them only from their joining date gave 0.00,
+0.21 and +0.47. The first Top picks version (below) had this flaw. Companies that have
since left the index are still missing, so some flattery remains.

### Analyst data (2026-12-31)
- Profit forecasts: Yahoo gives only today's and those of 7, 30, 60 and 90 days ago. That was saved
  for 499 companies; the app now adds each day (`data/analysts.py`, `analysts.db`). Not testable yet.
- Rating and price-target changes: 175,527 saved, usable from 2012. Companies that left the index
  are missing, and Yahoo may have edited old rows.
- Seven inputs from those changes, added to the stock ranking (2017-2026), changed the gain over the
  average stock by, for the top 20 and the spread block: 3 days -0.03 (-0.07 to +0.01) and +0.01
  (-0.03 to +0.06); 7 days +0.04 (-0.03 to +0.13) and -0.01 (-0.09 to +0.07); 30 days +0.06 (-0.14 to
  +0.28) and -0.04 (-0.25 to +0.16). Not added.

A first look at profit-forecast changes, three periods only: rank correlation with the following
weeks' returns -0.21, -0.01 and +0.18. No conclusion possible.

### News headlines tested as an input
About 91,000 of 860,000 collected headlines matched a company; tone scored with FinBERT and
used from the next day. Change in the picks' edge when added, 2022-2026, in points:
+0.02 at 3 days (-0.03 to +0.08), -0.05 at 7 days (-0.11 to +0.02), +0.01 at 30 days
(-0.14 to +0.16). No gain for heavily covered companies or with recent-only training either,
so headlines are shown for background and do not affect the ranking.

### What the news is about: wars, oil, tariffs, crypto (2026-12-31, offline only)
866,000 headlines (Bloomberg, CNN, 2017-2026) sorted into topics by keywords fixed beforehand. A
burst is a day far above the topic's previous 60 days. "After" means bought at the next session's open.

| Burst | Same day | After |
|---|---|---|
| Iran, Hormuz, tankers (15) | Oil +2.2%, up 80% of the time | Nothing reliable at 3, 7 or 30 days |
| All conflict news (29) | Oil +1.1% | +1.5% in 3 days, but only 3 of 36 other settings agreed |
| Bad crypto news (11) | Median altcoin -4.9%, Bitcoin -1.8% | Nothing reliable |

- **The move is real but immediate.** For the 15 oil bursts, +2.6% came before the market opened and
  -0.3% between open and close. Of 114 topic, market and period checks afterwards, 7 stood out; about 6 would by luck.
- **Topics as model inputs** (2019-2026) did not improve UP/DOWN: 11 of 12 comparisons were level or
  worse; gold at 3 days gained +3.7 points (0.0 to +7.3) but only matched always UP.
- **Usual ranges** held slightly less often after bursts: 76 to 79% of outcomes for markets against
  79 to 83% on other days. After bursts of crypto news, about 69% for coins (21 bursts).
- **Promising: large company moves with heavy coverage continue.** S&P 500 stocks that moved more than
  twice their usual day against the market, with 3 or more headlines that day (663 cases), went on by
  +0.44 points in 7 days against the average stock (+0.10 to +0.80). Without headlines: -0.04 (-0.16 to
  +0.08). Above three times the usual day (about 22 a year): +1.18 (+0.62 to +1.76), positive in 9 of 10 years.
  Mostly after earnings reports; before 0.10 cost. The three-times cut was chosen after seeing results
  and many checks were made, so it needs new data before it counts as proven.

### Every common headline word, and "buy the rumor, sell the news" (2026-12-31, offline only)
- **Word scan:** 796 Bloomberg and 204 CNN words and phrases against 18 stock, sector, oil, gold and
  bond funds, Bitcoin, Ether and the median altcoin. Links found in 2017-2021 had to return in 2022-2026.
  Same day: 23 of 42 source-market pairs did. At 1, 3, 7 and 30 days: 3 of 168 (about 8 expected by luck).
- **All words together**, refit yearly, 2020-2026: 0 of 56 later UP/DOWN tests reliably beat always
  giving the more common answer.
- **Company news** (S&P 500, against the average stock): good news +0.46% and bad news -0.81% the same
  day; within 0.03 points of zero over the 7 days after the next open.
- **Rumor and news, stocks:** no pattern. Deal rumors -0.05 (-0.27 to +0.18) and confirmed deals -0.02
  (-0.25 to +0.22) at 7 days. Earnings beats after a strong run-up: -0.08 (-0.29 to +0.13).
- **Rumor and news, crypto:** 21 known events, listed from memory. Prices rose 21% in the 30 days
  before (usual 5%) and were lower 30 days after in 15 of 21 (usual about half; p 0.05 on falls, 0.13 on size).
  The falls come from 9 market launches (futures, ETFs, the Coinbase listing): 8 of 9 lower after 7 days,
  average -9.7%, and 8 of 9 after 30, -18.3%. The 8 upgrades and halvings: +5.9% and +6.6%.
  Launches were split off after seeing results and some are weeks apart, so this is a lead, not proof.
- Heavy Bitcoin coverage after a strong rise looked bullish, but the effect came mostly from 2017.

### Fed decisions and Fed headlines (2026-12-31, offline only)
264 scheduled meetings since 1994 (52 hikes, 32 cuts, 180 holds), 79 of them since 2017. Dates and changes from
the Fed's website; changes before June 2003 from memory. Figures are points against a usual day or period of that
year. "Later" is bought at the next open. Surprise = that day's move in 2-year Treasury futures.
- **Surprise counts on the day, not after.** Since 2017 a softer Fed than expected went with higher gold (rank
  correlation 0.67), long bonds (0.49), S&P 500 (0.31) and altcoins (0.29); Bitcoin 0.19 (-0.04 to +0.41).
  None of the links with the next 3, 7 or 30 days stood out.
- **The Fed-day rise faded:** S&P 500 +0.19 (+0.05 to +0.33) since 1994 but -0.01 (-0.25 to +0.24) since 2017.
- **Cuts, "buy the rumor, sell the news":** 9 cuts since 2017: Nasdaq 100 +2.1 in the 10 days before, -1.4 (-2.6 to
  -0.1) in the 7 days after; S&P 500 +1.1 and -0.9 (-1.7 to 0.0). All 32 cuts since 1994: S&P 500 +0.7 and -0.4 (-1.3 to
  +0.4), same shape but within luck.
- **Banks after hikes:** XLF the day after -1.0 (-1.6 to -0.5), down in 16 of 20 since 2017. In 1998-2016: -0.25 (-0.7 to
  +0.1), down in 52% of 25. A lead, found among many checks.
- **First hike or cut of a cycle** (13): no consistent direction over the next 30, 90 or 180 days.
- **Headlines signal the decision:** the balance of rate-cut and rate-rise talk in the 7 days before has rank correlation 0.75
  with the change. All 9 cuts followed mostly cut talk and 18 of 20 hikes strong rise talk; strong cut talk also came before 15 holds.
  That talk had no reliable link with stocks or crypto afterwards.
- Gold rose more in the 30 days after cut talk, but not once each year's average was removed (+0.06, p 0.33).

### Economic data, rate rumors and the decision (2026-12-31, offline only)
Inflation, unemployment and payrolls from the BLS (payrolls and unemployment as later revised), 3-month Treasury bill
against the Fed's rate, and Fed headlines. Calls trained on earlier meetings only, tested on 183 meetings, 2004-2026.

| Cut, hold or hike called right | 30 days before | 7 days before | 1 day before |
|---|---|---|---|
| Always "hold" | 69% | 69% | 69% |
| Same as the last decision | 80% | 80% | 80% |
| Inflation and jobs data | 61% | 57% | 57% |
| Treasury bill market | 74% | 81% | 84% |

- **The data matters but the market reads it better.** Before hikes, core inflation averaged 3.0% (cuts 2.6%), unemployment was
  falling and payrolls grew 2.2% a year (cuts 0.0%). Where the simple data model and the bill market disagreed, the market was right
  42 times and the model 18; trading the disagreement earned nothing reliable.
- **Rate expectations move most on report days:** 2-year futures moved 1.2 usual days on jobs and inflation days (2017-2026, dates
  found from headlines), 1.05 on Fed days, 0.8 otherwise. Bitcoin moved about 45% more than usual on inflation days, the S&P 500 18%.
- Softer data lifted bonds and gold the same day (rank correlation 0.55 to 0.64). Stocks rose on softer inflation in 2021-2023 (0.49), weakly since
  (0.20). Later moves at 3, 7 and 30 days: only 1 of 36 stood out, about 2 expected by luck.
- **Buying the rumor:** from the day headlines leaned clearly one way (median 35 days early) to the day before the decision, against a
  usual period: S&P 500 -0.5 (-2.4 to +1.1) on cut talk (29 meetings) and -0.4 (-1.5 to +0.7) on hike talk (39). Bonds, gold, banks and Bitcoin alike.
- So the rise before cuts noted above cannot be picked in advance: only 9 of the 29 cut rumors ended in a cut.

### Only the last five years, 2022-2026 (2026-12-31, offline only)
**How much history to learn from.** Tested on 2022-2026, retrained yearly (stocks) or every six months (crypto). Share of UP/DOWN
calls right, by years of history used:

| | 2 years | 3 years | 5 years | All | Always the more common side |
|---|---|---|---|---|---|
| Stocks 3 / 7 / 30 days | 47.6 / 49.2 / 49.9 | 50.2 / 49.8 / 49.9 | 50.8 / 51.3 / 53.1 | 49.9 / 51.1 / 53.3 | 52.2 / 52.8 / 53.9 |
| Crypto 3 / 7 / 30 days | 49.4 / 50.0 / 52.3 | 51.0 / 50.3 / 50.4 | 51.2 / 52.2 / 55.5 | 51.2 / 52.0 / 54.4 | 51.5 / 53.2 / 55.3 |

- Five years did as well as all history (differences -0.2 to +1.1 points, all within luck). Two and three years were level or worse,
  reliably so for stocks at 30 days (-3.4 and -3.3).
- Using only the past share of rises, five years gave the best or equal-best probabilities of 3, 5 and all years in all six cases. At 30 days
  for coins the likelier side was right 52.2% with five years and 49.7% with all. See the correction below for the app's own formula.

**News results on 2022-2026 only**
- Company moves above 3 times the usual day with 3+ headlines (108): +1.54 points in 7 days (+0.61 to +2.47), against +0.71 (+0.02 to +1.41) in
  2017-2021 and -0.08 without headlines. The direction was right 62% of the time at 3 days, 55% at 7 and 56% at 30.
- Crypto market launches: 4 of 4 lower after 3 and 7 days (average -12.1% at 7). The run-up before all 13 events has gone (median +0.6%).
- Fed surprises: stronger same-day links (S&P 500 0.43, Bitcoin 0.41, gold 0.69), still nothing later. Banks the day after hikes (13): -1.1 (-1.7 to -0.4).
- Hike talk: Nasdaq 100 -2.6 (-4.7 to -0.4) against usual from the first clear signal to the day before the meeting (19). New, one of 8 checks.
- Word scan, found by mid-2024 and checked after: 8 of 168 later links, about 8 expected by luck. All-words models trained on 1.5 to 5 recent
  years were no better than always giving the more common answer.

## Strategies compared with an index fund

`strategies.py`, all by the same rules: chosen at month end from members and accounts known
that day, bought at the next open, after costs. February 2017 to November 2026:

| | Growth per year | Lead over SPY per year (95% range) | Worst drop | Full years ahead |
|---|---|---|---|---|
| Index fund (SPY) | +14.4% | | -23% | |
| Momentum, 30 stocks | +17.0% | +3.5 (-5.8 to +14.8) | -23% | 3 of 8 |
| Quality and value, 30 stocks | +12.3% | -1.3 (-5.4 to +3.0) | -34% | 3 of 8 |
| Trend following | +7.9% | -6.5 (-10.6 to -2.8) | -23% | 0 of 8 |
| 7-day spread block, weekly | +21.1% | +7.7 (-1.0 to +18.7) | -26% | 3 of 8 |

- **None reliably beats the index.** Longer tests agree: momentum since 2012 +3.7 (-2.5 to
  +11.1), quality and value -0.7 (-4.0 to +2.7).
- Trend following since 1993: 9.9% a year against 10.6%, but a worst drop of -23% against -51%.
- Real funds since 2013 agree: MTUM +0.6, QUAL -0.2, VLUE -0.4 points a year, all within luck.
- The 7-day block reliably beats the average *stock* (+9.5 points a year, +2.0 to +19.2), which
  is an easier target than the index.
- Lists of 20 or 50 stocks instead of 30, and ranks combining momentum with quality and value,
  were checked too and did not reliably beat the index either.
- **Valuation labels do not predict returns:** undervalued +1.4 points a year against the
  average stock (-1.7 to +4.7), overvalued +0.9 (-3.9 to +5.4), since 2015.
- **No "avoid" signal:** the 20 lowest-ranked stocks matched the average at 7 days (+0.02,
  -0.10 to +0.15).
- **Market light:** red (index below its 200-day average, 23% of days since 1993) had a worst
  1-in-20 month of -10.8% against -5.3% in green; the average month was still positive.
- Limits: companies that left the index are missing; balances use today's sectors; tax ignored.

### Guide view (2026-12-31)

`ui/strategy_guide.py` turns the report into suggestions. The rules are judgement, not tested advice:
a strategy gets money only if it finished ahead of the index fund, and rebounds (weekly trading)
only if they did so reliably. The three mixes are fixed starting points and were not tuned to past
results; the part of a strategy that is skipped goes to the index fund.

Shortlists of ten, renewed monthly since 2012, after costs (index members of today only):

| List | Momentum, per year | Worst drop | Quality and value, per year | Worst drop |
|---|---|---|---|---|
| All 30 | 17.2% | -23% | 12.9% | -34% |
| Best 10 | 19.1% | -35% | 11.0% | -29% |
| **Best 10, at most 3 per sector (used)** | 17.3% | -30% | 11.1% | -29% |
| Same, without overvalued or falling stocks | 15.8% | -33% | 10.9% | -24% |

Leaving out overvalued and falling stocks was the rule planned beforehand; it did not help, so it
is not used. No list beat the index fund reliably.

### Bitcoin and Ethereum
Same rules, 0.2% cost, June 2018 to November 2026 (the first month all four can be tested):

| | Growth per year | Worst drop | Worst year | Full years ahead of index |
|---|---|---|---|---|
| Index fund (SPY) | +14.1% | -23% | -18% | |
| Bitcoin | +27.6% | -73% | -64% | 5 of 7 |
| Bitcoin, trend following | +23.5% | -59% | -16% | 4 of 7 |
| Ethereum | +13.2% | -81% | -67% | 4 of 7 |
| Ethereum, trend following | +21.9% | -76% | -44% | 3 of 7 |

- Every lead over the index is within luck (Bitcoin: -13 to +72 points a year).
- 5% Bitcoin beside the index fund: +15.7% a year, worst drop -25%. With trend following:
  +15.2% and -22%. 20%: +20.1% and -32%.
- 30 days after Bitcoin was above its 200-day average: typically +3.7%; below: +1.4%.
- An equal basket of the watchlist coins showed +67% a year. It is **not** shown in the app: the
  list was made from coins that survived, so the figure is mostly hindsight.
- Coins have no earnings, so no valuation label. Halving stages are shown, but with two earlier
  cycles they are not evidence.

## First version: about 185 stocks (superseded)

`prediction/ranking.py` ranked about 185 stocks (yours plus 151 large companies) by expected
return relative to risk, using the shared features, 6- and 12-month momentum, and earnings
dates, surprises and price reactions. The top 10% (18 stocks) are the picks.

Walk-forward 2017-2026, model refit yearly, returns per holding period before costs:

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Average gain of picks | +0.23% | +0.56% | +2.05% |
| Average stock | +0.13% | +0.35% | +1.55% |
| Difference (points, 95% range) | +0.10 (-0.04 to +0.22) | **+0.21 (+0.06 to +0.37)** | +0.50 (-0.02 to +1.04) |
| Picks that gained / all stocks | 54% / 53% | 55% / 55% | 56% / 57% |
| Worst 1 in 20 periods | -3.1% | -4.2% | -8.9% |
| Years ahead | 7 of 10 | 9 of 10 | 8 of 10 |

- Buying and selling costs about 0.1%, which uses up the whole 3-day edge.
- Picks do not gain more *often* than other stocks; their gains are larger on average.
- It needs a wide market: picking 5 of the 34 watchlist stocks had no edge at 7 or 30 days.
- Six ranking variants were compared on this same period, so expect less live.
- Today's large companies were used throughout, which flatters picks and average alike.
- Ranking coins against each other did not work, so crypto has an outlook but no picks.
- Live results are recorded and shown on the tab as each horizon passes.

## Bugs found on 2026-12-30
- **XGBoost and random forest were silently skipped** in scheduled refreshes and in the
  simulator: they required 80% of 19 inputs (15.2) and got 15 without sentiment. Most
  older ensemble results are therefore LSTM-only. Fixed; the effect is not yet measured.
- The price cache ignored how much history was requested. Fixed.

## What the dashboard shows (2026-12-31)
- A trend (UP/DOWN) with its probability in a separate column (`prediction/odds.py`): how often the ticker rose over
  as many days before, pulled strongly towards its market's share. It replaced the models' calls,
  whose confidence meant little: said 94%, right 51%. On the same past forecasts (95% range):

| | Models right | New call right | Gain in points |
|---|---|---|---|
| Stocks, 3 days | 50.3% | 54.0% | +3.7 (+1.6 to +5.6) |
| Stocks, 7 days | 51.3% | 55.2% | +3.9 (+1.5 to +6.4) |
| Commodities, 3 days | 50.4% | 53.8% | +3.4 (+0.5 to +6.5) |
| Commodities, 7 days | 51.3% | 56.8% | +5.5 (+2.6 to +8.6) |
| Coins, 3 days | 51.8% | 52.2% | +0.5 (-1.4 to +2.3) |
| Coins, 7 days | 51.4% | 52.0% | +0.6 (-1.6 to +2.8) |

  Unchanged prices are left out: Yahoo rounds SHIB so much that half its 3-day moves look flat.
  The market shares are averages of the tested years, which flatters the new call slightly. For
  stocks it says "up" practically always. Moving the chance with the models' calls gave 0.0 points
  (coins -1.1 and -0.8). Neither did trend, 5-, 20- and 120-day moves, volatility and the market's
  own trend, trained year by year on S&P 500 stocks since 2017 (-0.1 to 0.0 points).
- Price ranges from `prediction/ranges.py`: 79 to 81% of outcomes inside for stocks, coins and
  commodities. The former bands held 59 to 80%, and the 3- and 7-day chart drew a fixed 3%.

### Trend and probability rechecked (2026-12-31)

All 52 stored values match an independent count from the prices. Replayed with only earlier data,
for S&P 500 stocks since 2019 and the 13 listed coins with enough history since 2020, the trend was right:

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Stocks | 53.7% | 54.4% | 57.1% |
| Crypto | 50.3% | 49.7% | 48.8% |

For stocks this equals always saying "up", so it does not help to choose between them. For crypto it
is a coin toss. Adding today's trend and the past week's move made no measurable difference.

### News & events tab and five-year probabilities (2026-12-31, live)
**Probabilities.** Coins now use five years of their own past instead of eleven, and both stocks and coins use the
market's share of rises in 2022-2026 (stocks used 2017-2026). Replay of the app's own formula, 2022-2026, always from
earlier data:

| | Right, before / after | Average error (Brier), before / after |
|---|---|---|
| Coins 3 / 7 / 30 days | 50.2, 49.9, 50.8% / 50.4, 50.2, 50.7% | 0.2501, 0.2504, 0.2515 / 0.2500, 0.2501, 0.2504 |
| Stocks 3 / 7 / 30 days | 52.8, 52.8, 54.0% / the same | 0.2494, 0.2498, 0.2509 / 0.2495, 0.2498, 0.2504 |

So the percentages are more realistic at 30 days, but the direction is right no more often. The gain of 2.5 points
at 30 days reported above came from a simpler formula and does not carry over.

**The tab** (`news_signals.py`, `prediction/news_patterns.py`) recomputes each pattern's five-year record daily with
the same code that finds new cases, and logs cases from 2026-12-31 on in `news_cases`. Corrections found while building it:
- **Company news:** the whole effect comes from moves above 3 times the usual day (109 cases: +0.9 points at 3 days, +1.5
  at 7, both ranges above zero; +1.8 at 30, -0.1 to +3.8). Moves of 2 to 3 times (235): 0.0 at 7 days (-0.5 to +0.7).
  Only the larger ones are shown as signals.
- **Hike talk and the Nasdaq 100** is not reliable: +1.7 points of lag (-1.2 to +4.7) against the year before each case.
- **Treasury bills a month ahead** called 52% of the last 40 decisions right, no better than always "no change". Their
  84% the day before a meeting is for 2004-2026.

### Everything against an S&P 500 fund, as odds (2027-01-01, live)
Picks, blocks and strategies are now measured against holding SPY over the same days, dividends included.
Before, picks were judged against equally volatile stocks. "Proven" needs a lead after costs beyond luck; for picks also
a lead over equally volatile stocks, because crashed companies are missing from the data; and in the odds
table also over the last five years alone (Bitcoin's early years would otherwise pass it).

Lead over SPY since 2017, points per period before costs of 0.10:

| | 3 days | 7 days | 30 days |
|---|---|---|---|
| Top 20 | +0.03 (-0.03 to +0.09) | +0.22 (+0.07 to +0.39) | +0.51 (-0.18 to +1.23) |
| Focused | +0.03 (-0.05 to +0.11) | +0.19 (+0.02 to +0.38) | +0.44 (-0.31 to +1.23) |
| Spread | +0.02 (-0.04 to +0.08) | +0.12 (-0.01 to +0.26) | +0.21 (-0.38 to +0.82) |

Last five years after costs, chance of a gain / of beating SPY: SPY itself 57%, 57% and 64% at 3, 7 and 30 days.
7 days: top 20 54% / 52%. 30 days: momentum 62% / 55%, Bitcoin 53% / 53%, top 20 55% / 47%. Nothing is proven.

### How much history for crypto? (2027-01-01)
The app's formula replayed for 14 coins, 2022-2026, always from earlier data, unchanged prices left out:

| History | Right at 3 / 7 / 30 days | Average error (Brier) |
|---|---|---|
| 6 months | 49.5 / 49.8 / 42.9% | 0.2519 / 0.2530 / 0.2777 |
| 1 year | 51.2 / 52.1 / 50.6% | 0.2501 / 0.2498 / 0.2555 |
| 2 years | 48.8 / 48.1 / 46.8% | 0.2506 / 0.2512 / 0.2602 |
| 3 years | 49.5 / 50.8 / 44.9% | 0.2503 / 0.2505 / 0.2550 |
| 5 years | 51.1 / 51.7 / 51.8% | 0.2498 / 0.2494 / 0.2499 |

Short windows follow the last boom or crash into its reversal, so the forecast keeps five years. The odds
table describes the recent record instead and counts crypto's last 12 months, with five years alongside.

### Why a stock is picked (2027-01-01, live)
Each ranking now stores what moved a stock's score, as exact additive effects of the model's inputs relative to
the average stock. On 2026-12-31 most picks shared two reasons: large daily swings and a price
far below the one-year high. The list is then largely one bet on a rebound, which the tab says.

### AI analyst on past windows (2027-01-02, live)
`python ai_replay.py`: 57 windows from December 2021 to November 2026, 22 trading days apart so results never
overlap. At each one the AI (Opus through Claude Code) saw the top 20 per period as known then, from a ranking
trained on earlier years only, without names, dates or headlines. It chose 5, and was compared with what
happened right after. After costs, in points per period:

| | AI beat the fund | Top 20 beat the fund | AI's lead over the fund | AI's lead over the top 20 |
|---|---|---|---|---|
| 3 days | 49% | 49% | -0.04 (-0.57 to +0.51) | -0.09 (-0.44 to +0.26) |
| 7 days | 51% | 49% | +0.35 (-0.44 to +1.12) | +0.18 (-0.40 to +0.76) |
| 30 days | 46% | 42% | +0.08 (-1.62 to +1.75) | -0.02 (-1.41 to +1.36) |

- **The AI is not a better stock picker than the ranking**, as far as 57 windows can show. Its stated chances
  (51% on average) were no better than always saying the average. It is used to explain, not to forecast.
- **Lessons did not help.** After every 12 windows it wrote lessons for the later ones. In the 45 windows done
  both ways the lead was +0.03 / +0.31 / -0.16 with lessons and +0.16 / +0.67 / +0.39 without (3 / 7 / 30 days),
  a difference within luck. The live brief only gets lessons if they improve both the picks and the
  chances in this test; now they do not. The table is therefore the version without lessons.
- Hidden names make it hard to remember the outcome, not impossible. News cannot be tested this way, because a
  headline gives the date away; only the live record will show whether it helps.

### Six months instead of a year, and news (2027-01-02, offline only, not in the app)
The same test on the 36 windows all versions finished (December 2021 to January 2025). The AI's average lead
over the fund after costs, in points:

| Version | 3 days | 7 days | 30 days |
|---|---|---|---|
| One year, no news (live settings) | -0.45 | +0.17 | +0.01 |
| Six months, no news | -0.51 | +0.03 | +0.34 |
| Six months and headlines | +0.85 | +1.17 | +3.63 |
| The same, plus how earlier picks turned out | +0.62 | +1.39 | +3.28 |

- Six months is no better than a year: the differences are within luck.
- **The gain from headlines is memory, not forecasting.** Company names were hidden and years removed, yet from the
  headlines alone the AI named the right month in 36 of 36 windows and about 97% of the companies. For 232
  stocks it said it remembered the next 30 days, and was right for 96%. Chosen stocks it remembered as winners
  led by 12.8 points; those it named but did not remember led by 0.4.
- So past headlines cannot test a model that was trained on that period. Only live briefs, or dates after a
  model's training ended, can show whether news helps.

## Known limits

- The ticker list was chosen with hindsight, which flatters every backtest here.
- 3 older tests in `test_fetchers.py` still fail, as they did before this work. Several
  fetcher tests really contact Yahoo (they mock a function the code no longer uses), so
  others there can fail too when Yahoo returns nothing.

## Progress log

- 2026-12-30: plan written.
- 2026-12-30: step 2 done (shared label rule, bar date stored, evaluator aligned).
- 2026-12-30: step 3 done (LSTM window ends on the labelled bar).
- 2026-12-30: step 1 done (shared model, live path, `training.py --method pooled`).
- 2026-12-30: step 4 done; gate tightened after the first version opened on a trivial edge.
- 2026-12-30: ten-year test; Bitcoin-cycle, macro and news inputs evaluated offline.
- 2026-12-30: 30-day horizon added; prices refreshed, backlog scored, backtest re-run.
- 2026-12-30: crypto model live, ensemble bug fixed, all forecasts refreshed, news collector added.
- 2026-12-30: stock ranking and Top picks tab live; earnings data added.
- 2026-12-30: ranking widened to the S&P 500 with joining dates; news tested and shown as context.
- 2026-12-30: all ranking tests and live scoring now buy at the next open; trade blocks added.
- 2026-12-30: Strategies tab: five strategies, valuation, market light, mix builder, paper portfolios.
- 2026-12-30: crypto added to the Strategies tab.
- 2026-12-30: `TON-USD` (an unrelated token) replaced by `GRAM-USD`, Yahoo's current symbol for
  Toncoin; prices from before a symbol was given to another coin are now ignored.
- 2026-12-31: step 5 done (per-model votes recorded, blend weights recomputed, 1.5x weighting removed).
- 2026-12-31: trade blocks sized by risk instead of equal parts; tests, live record and dashboard use the same sizes.
- 2026-12-31: indicator weights recomputed instead of nudged; past BUY/SELL calls checked, no edge found.
- 2026-12-31: "Action" renamed "Indicator signal" and the 7-day ranking moved forward. Fixed: the scheduled
  refresh ignored per-ticker indicator weights and did not save the indicator votes, and restarts
  postponed it. All forecasts refreshed.
- 2026-12-31: crypto outlook shows trend and usual range instead of unproven directions; gate fixed.
- 2026-12-31: news, rumors, Fed decisions and economic data tested against stocks and crypto; News & events tab
  added with a live log; probabilities moved to five years.
- 2027-01-02: AI brief added (Claude Code or a compatible API), tested with a sliding window on the past.
