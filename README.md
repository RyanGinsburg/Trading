# Daily Stock Signals from Ensemble Price Forecasts

I train Random Forest and XGBoost models every day to forecast the next 8 closing prices
of 8 US tickers. An evaluator then searches 85,680 rule combinations that turn those
forecasts into buy, sell or hold signals. Each day it picks the combination that would have
made the most money over the previous 10 trading days and trades its signal at the next
open. The question is whether short-horizon price forecasts carry a signal that survives
this kind of walk-forward test.

**In the latest backtest (8 tickers, June 2025) the strategy returned 4.26% against 9.10%
for buy-and-hold, and beat buy-and-hold on 2 of the 8 tickers.**

## Results

Setup: AAPL, AMD, GOOGL, META, MSFT, NVDA, SPY, TSLA. Forecasts cover 2025-06-02 to 2025-06-30
(20 trading days). The strategy is re-chosen each day from 2025-06-13 to 2025-06-27 on the
previous 10 trading days, trades at the next open, and closes any open position at the
2025-06-30 close. Each ticker gets $100 at the 2025-06-02 open. Slippage is 0. This is a
single run, from [strategy_results_20250701_163648.html](xg/eval/results/strategy_results_20250701_163648.html).

| Ticker | Strategy | Buy & hold | Perfect foresight | Buys | Win rate |
|---|---|---|---|---|---|
| AAPL | **3.57%** | 2.44% | 7.68% | 4 | 75.00% |
| AMD | 20.78% | 27.77% | 40.12% | 2 | 100.00% |
| GOOGL | 3.35% | 5.00% | 18.58% | 3 | 66.67% |
| META | 3.57% | 14.54% | 21.56% | 3 | 66.67% |
| MSFT | 0.82% | 8.81% | 10.32% | 3 | 66.67% |
| NVDA | 5.59% | 16.61% | 21.77% | 4 | 50.00% |
| SPY | 1.76% | 5.12% | 6.92% | 3 | 66.67% |
| TSLA | **-5.38%** | -7.52% | 31.48% | 3 | 0.00% |
| **All 8** | **4.26%** | **9.10%** | | 25 | 60.00% |

Strategy and buy & hold are profit as a percent of the $100 per ticker. Perfect foresight
adds up every rise between consecutive opens, which is the most any long-only strategy could
make in the window. Win rate is profitable round trips divided by buys.

**The forecasts did not beat buy-and-hold in a rising month.** Seven of the 8 tickers rose
over the window. The rolling strategy cannot buy before 2025-06-16, while buy-and-hold is
invested from 2025-06-02, so part of the gap comes from time out of the market. The
comparison is not over identical periods.

**Where it won, it mostly lost less.** The two tickers that beat buy-and-hold were AAPL
(3.57% vs 2.44%) and TSLA (-5.38% vs -7.52%). TSLA had 3 trades and none of them was
profitable.

**Caveats.** One run, one month, 25 trades. A position still open at the end is booked at
1.5 times its profit or loss ([trading_strategy.py:1033](xg/eval/trading_strategy.py#L1033)).
The blended forecasts (`pred_*_3`) and the two error-based L1 methods use weights fit on
the whole 20-day window. That includes days after the signal day, so they can see ahead
([trading_strategy.py:683-704](xg/eval/trading_strategy.py#L683-L704)). The report's "portfolio"
section picks tickers after the fact, so I quote the all-tickers line instead. The other
21 reports in [xg/eval/results/](xg/eval/results/) came from earlier versions of the
evaluator and are not comparable. The LSTM-era reports in [single/eval/results/](single/eval/results/)
score the best rule on the same window it was chosen on, so they are in-sample.

## How it works

1. **Data.** For each ticker, fetch daily open, close and volume, plus five technical
   indicators (EMA, SMA, Williams %R, RSI, ADX). These are moving averages and momentum
   scores computed from price. The source is the Financial Modeling Prep API, covering the
   3,000 calendar days before the run.
2. **Features and targets.** 11 features (the above plus one-day lags of close, volume,
   RSI and ADX). The targets are the closes 1 to 8 trading days ahead.
3. **Models.** 12 multi-output regressors per ticker per day: Random Forest or XGBoost, each
   tuned by Optuna (an automatic hyperparameter search, 150 trials in daily mode). Each is
   trained for one of three objectives: directional accuracy, a profit score, or a 50/50
   mix. Each pair is trained twice. Optuna starts its search near the parameters stored in
   `optimization_history.db`.
4. **Storage.** Each forecast is shifted to start at the last close and written to SQLite
   (`trading_algo.db`). [export_data.py](xg/export_data.py) dumps it to JSON.
5. **Rule search.** The evaluator builds 18 forecast sources (the 12 models plus 6
   blended pairs) and crosses them with five rule layers:
   - L1: smoothing (5 methods)
   - L2: signal from the forecast shape (6)
   - L3: indicator adjustment (7)
   - L4: decision threshold (4)
   - L5: news sentiment override (5)

   L5 scores Alpaca news headlines with TextBlob. Together with two extra L1 methods,
   this gives 85,680 combinations.
6. **Walk-forward selection.** For each day, backtest every combination on the previous
   10 trading days, keep the most profitable, and trade its signal at the next open.
7. **Report.** Compare against buy-and-hold and perfect foresight. Write an HTML report
   with charts to `xg/eval/results/`.

Stack: Python, pandas, scikit-learn, XGBoost, Optuna, SQLite, matplotlib, TextBlob,
`multiprocessing`.

## Repo layout

| Path | What it holds |
|---|---|
| [xg/data.py](xg/data.py) | Current forecasting pipeline (Random Forest and XGBoost) |
| [xg/eval/trading_strategy.py](xg/eval/trading_strategy.py) | Rule layers, rolling-window backtester, HTML report |
| [xg/run_evaluation.py](xg/run_evaluation.py) | Runs the evaluator on the exported JSON |
| [xg/export_data.py](xg/export_data.py) | Exports both SQLite databases to [xg/json/](xg/json/) |
| [xg/realtime_info.py](xg/realtime_info.py) | Prints the last forecast date per ticker |
| [xg/json/trading_database_export.json](xg/json/trading_database_export.json) | Forecasts used for the results above |
| [xg/eval/results/](xg/eval/results/) | HTML reports, one per evaluator run |
| [single/](single/) | Previous generation: LSTM forecasts (TensorFlow) and the first evaluator |
| [current/](current/), [full/](full/) | Earlier LSTM pipelines with Optuna and SQLite |
| [past/](past/) | First prototypes (yfinance, LSTM, ARIMA, RSI rules) |
| [gpu.py](gpu.py) | Checks that TensorFlow sees the GPU by training a tiny LSTM on random data |

## Quick start

Prerequisites: Python 3.12 (the version the evaluator was last run with). A Financial
Modeling Prep API key is needed for new forecasts. An Alpaca API key pair is optional and
only used for news. Keys are read from environment variables. There is no requirements
file, and no versions are pinned.

```bash
cd xg
pip install pandas numpy scikit-learn xgboost optuna pandas_market_calendars \
    requests matplotlib textblob tensorflow   # data.py imports TensorFlow/Keras but does not use them
python realtime_info.py                      # offline check: prints 2025-06-30 for each ticker
```

Re-run the evaluation on the committed forecasts. You don't need an FMP key. Without valid
Alpaca keys, the news requests return nothing and the L5 layers have no effect.

```bash
export ALPACA_API_KEY_ID=...    # optional, for the news layers
export ALPACA_API_SECRET=...
python run_evaluation.py        # writes eval/results/strategy_results_<timestamp>.html; open it by hand
```

Make new forecasts (needs an FMP key). This trains 12 models with 150 Optuna trials each,
per ticker per day, on CPU.

```bash
export FMP_API_KEY=...
python data.py          # forecasts for any missing market days; see the realtime/mannuel flags at the bottom
python export_data.py   # refresh json/ from the databases
python run_evaluation.py
```

The LSTM-era scripts used TensorFlow on a GPU, with this conda environment:

```bash
conda create --name my_env python=3.9 && conda activate my_env
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0 openblas blas libgcc
pip install "numpy<2" "tensorflow<2.11"
python gpu.py   # prints the device and trains for 5 epochs
```

## Status and limits

Done: a daily forecasting pipeline for 8 tickers, the rolling-window evaluator, and HTML reports.
The headline result is negative. The strategy trailed buy-and-hold overall.

Known issues, found by reading the code. Their effect on results has not been measured.

- **Indicator lookback.** Indicators are requested with `period=1300`
  ([data.py:54](xg/data.py#L54)). In the FMP API, `period` is the indicator lookback length,
  not the number of rows. The stored values match a very long lookback: AAPL's RSI only
  ranges from 57.22 to 57.62 over 25 days, and its ADX from 3.61 to 3.65. The indicator
  features and the L3 adjustments are close to constant.
- **Unscaled inputs.** Models are trained on standardized features
  ([data.py:319](xg/data.py#L319)), but at prediction time they receive raw features
  ([data.py:483-485](xg/data.py#L483-L485)).
- **Stale training data.** The final models are fit on the first 80% of rows, so the most
  recent 20% of history is not used for the forecast.
- **Scaler leak when backfilling.** When filling in past dates, data is fetched up to
  16 days past the prediction date, and the feature scaler is fit on it.
- **Unused output.** The up/down classifier output (`class_pred`) is stored but the evaluator
  never reads it.
- **Dead rule.** `level4_adaptive` returns ±2, which the backtester never acts on, so that
  rule only ever holds.
- No tests. Duplicate older scripts (`single/*_data.py`, `old_trading_strategy.py`) and
  `.db` files are committed.

## References and credits

- Price and indicator data: [Financial Modeling Prep](https://site.financialmodelingprep.com/) API.
  Use is subject to its terms.
- News: [Alpaca Market Data](https://docs.alpaca.markets/) news endpoint.
- Libraries: [XGBoost](https://github.com/dmlc/xgboost), [scikit-learn](https://scikit-learn.org/),
  [Optuna](https://optuna.org/), [TextBlob](https://textblob.readthedocs.io/),
  [pandas_market_calendars](https://github.com/rsheftel/pandas_market_calendars).
