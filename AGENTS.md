# Agent Guide

## Project

This is a Python and Streamlit dashboard for OSRS Grand Exchange prices, reports, and item forecasts.

- `server.py` is the Streamlit UI; `app.py` launches it as a subprocess.
- `modules/report_logic.py` builds reports, makes API data caches, and calculates profit.
- `modules/trade_journal.py` persists buy positions and partial sale fills in the local SQLite database.
- `modules/utils.py` parses OSRS Wiki API responses and derives price metrics.
- `config.py` is the shared source of application settings, including data paths, request headers, report weights, and Grand Exchange tax settings.
- `models/` contains the RuneScape price forecasting model and trainer.
- `notebooks/` contains exploratory notebooks. `.ipynb_checkpoints/` contains notebook checkpoints.
- `data/` and `models/checkpoints/` contain runtime data or model artifacts; avoid changing or regenerating them unless requested.

## Working with the code

- Keep shared settings in `config.py`; import and use them rather than copying their values into modules, scripts, or notebooks.
- Send OSRS Wiki requests through `modules.utils.get_API_request` so the shared request interval is respected.
- Preserve the trade journal's rule that cumulative sale quantity cannot exceed the original buy quantity.
- Preserve existing report calculations and output columns when changing data-processing code.
- Avoid unrelated cleanup and preserve any pre-existing work in the working tree.
- Do not run `test.py` as a test suite: it makes a live OSRS Wiki API request and writes to `data/`.
- Updating the cache from the dashboard also makes live API requests and writes CSV files under `data/`.
- The shock report follows the original model: buy at the latest low, estimate exit at the 24-hour average low after tax, compare the latest low with the current hourly average low using a 2% confirmation margin, and size potential profit with `min(GE limit, 24-hour minVol)`. It keeps every item in the report, marks qualifying rows as `good`, and shows potential profit in thousands of GP; `SHOCK_MIN_ESTIMATED_PROFIT_GP` is the absolute-profit threshold.
- Shock report scans use cached daily/hourly files and require those files to be no older than `SHOCK_MAX_BULK_CACHE_AGE_MINUTES`. A latest trade older than `SHOCK_MAX_TRADE_AGE_MINUTES` cannot qualify as `good`. Route OSRS Wiki requests through the rate-limited helper for cache updates and single-item reports.
- Do not train models or overwrite checkpoints unless explicitly requested.

## Running and validation

- Start the dashboard with `.venv/bin/python app.py` from the repository root.
- Run the focused unit tests with `.venv/bin/python -B -m unittest discover -s tests`.
- Prefer isolated validation over running network-backed scripts.
- Python package/dependency manifests are not currently present; do not add or install dependencies for unrelated changes.
