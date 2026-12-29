# Wildfire hotspot forecaster

[![Run](https://github.com/Rakibul475/Wildfire-Forecaster/actions/workflows/run.yml/badge.svg)](https://github.com/Rakibul475/Wildfire-Forecaster/actions/workflows/run.yml)

Forecasts which parts of California will have active fire **next week**, from 12 years of real NASA satellite fire detections, and checks whether machine learning beats the two free baselines a fire agency already has: "what's burning now" and "what usually burns this time of year".

## Data

[NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) MODIS fire detections (1 km pixels, Terra and Aqua satellites), California bounding box, January 2014 to December 2025: **224,521 detections**. Low-confidence detections (below 30) and non-vegetation hotspots (volcanoes, industrial sites) are dropped. The rest are aggregated into 0.5° grid cells (about 50 × 55 km) by week: 306 cells that ever burned × 626 weeks (`weekly_grid.csv`, included so the model runs without a NASA key).

## Results (2023–2025 held out; trained on 2015–2022)

8.4% of cell-weeks have fire, so this is a rare-event problem.

| Model | ROC-AUC | PR-AUC | PR-AUC on new fires | Fires caught by a 20-cell watch list |
|---|---|---|---|---|
| Persistence (burning now → burning next week) | 0.67 | 0.21 | 0.06 | 29% |
| Climatology (how often this cell burns this time of year) | 0.84 | 0.37 | 0.22 | 33% |
| **Gradient boosting** | **0.85** | **0.44** | **0.24** | **37%** |

- **PR-AUC up 19%** over the best baseline (0.44 vs 0.37). Lower Brier score too (0.060 vs 0.064), so the probabilities are better calibrated.
- **Watch list:** if crews can only watch the 20 riskiest of 306 cells each week (6.5% of the map), the model's list holds 37% of next week's burning cells.
- **New fires** (cells not burning this week) are the hard part: every model does much worse there. Satellites see fires, not the dry fuel, wind and lightning that start them, so weather data is the obvious next step.
- Seasonal history alone is a strong baseline. The model's gain comes from combining it with recent activity in the cell and its neighbours.

![forecast](forecast.png)

## How it works

- **Features** per cell and week: detections and fire power (FRP) this week and the last 3 weeks, weeks with fire in the last 4 and 12, the same week last year, weeks since the cell last burned, fire in the 8 neighbouring cells this week and last week (fires spread), week of year (as sine and cosine), the cell's historical fire rate for this time of year (from training years only), and latitude and longitude.
- **Model:** scikit-learn `HistGradientBoostingClassifier`, predicting "any fire in this cell next week".
- **Split by time:** train on 2015–2022, test on 2023–2025, so the model never sees the future. The climatology feature is also computed from training years only.

## Run it

```bash
pip install -r requirements.txt
python forecast.py                       # uses the included weekly_grid.csv (~5 s)
python forecast.py --test-from 2024-01-01

# To re-download the raw data (needs a free key from NASA FIRMS):
export FIRMS_MAP_KEY=your_key
python fetch_firms.py                    # about 20 minutes because of NASA's rate limit
rm weekly_grid.csv && python forecast.py # rebuild the grid from firms_raw.csv
python fetch_firms.py --bbox -124,41,-116,49   # another region (west,south,east,north)
```

Outputs: `metrics.csv`, `test_predictions.csv` (weekly risk for every cell) and `forecast.png`.

## Ask the results questions (AI assistant)

`ask.py` answers plain-English questions about the forecast with the Claude API and tool use: the model calls Python functions that read `metrics.csv` and `test_predictions.csv`, so every number comes from the real results. See [ASSISTANT.md](ASSISTANT.md) for how it works.

```bash
pytest                                  # tests run without an API key
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python ask.py "What did the model expect for the week of 2024-07-22, and what happened?"
```

## Limits

MODIS detects fires, including prescribed burns and agricultural burning, not just wildfires. It sees nothing under thick smoke or cloud, and it can't see the conditions that cause new fires. Adding weather (temperature, humidity, wind), vegetation dryness and lightning data would be the biggest improvement.
