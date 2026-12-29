"""Tools the AI assistant can call to look up the forecaster's results.

Every tool is a plain Python function that reads the CSV files forecast.py writes
(metrics.csv and test_predictions.csv) and returns a small dict. The language model
never sees the raw CSVs: it asks for one of these tools by name, our code runs the
function, and only the answer goes back. That keeps the numbers exact, because the
model quotes what pandas computed instead of guessing.

You can run these without an API key:

    python -m assistant.tools
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=None)
def load_predictions(path=None):
    p = Path(path) if path else ROOT / "test_predictions.csv"
    df = pd.read_csv(p, parse_dates=["week"])
    # Each row is "this week"; the probability and target are about the NEXT week.
    df["forecast_week"] = df.week + pd.Timedelta(weeks=1)
    return df


@lru_cache(maxsize=None)
def load_metrics(path=None):
    p = Path(path) if path else ROOT / "metrics.csv"
    return pd.read_csv(p)


def _pick_week(df, week):
    """Accept any date and snap it to the forecast week (Monday) that contains it."""
    try:
        when = pd.Timestamp(week)
    except (ValueError, TypeError):
        raise ValueError(f"'{week}' is not a date. Use YYYY-MM-DD.")
    weeks = df.forecast_week.drop_duplicates().sort_values()
    start = when - pd.Timedelta(days=when.weekday())
    if start < weeks.iloc[0] or start > weeks.iloc[-1]:
        raise ValueError(f"No forecast for {when.date()}. Forecasts cover "
                         f"{weeks.iloc[0].date()} to {(weeks.iloc[-1] + pd.Timedelta(days=6)).date()}.")
    return start


# ---------------------------------------------------------------- the tools

def get_model_metrics():
    """How the model compares with the two baselines on the 2023-2025 test years."""
    m = load_metrics()
    return {
        "test_period": "2023 to 2025 (model trained on 2015 to 2022)",
        "metric_notes": {
            "pr_auc": "main score for rare events, higher is better",
            "roc_auc": "higher is better",
            "brier": "probability error, lower is better",
            "pr_auc_new_fires": "PR-AUC only on cells not burning this week",
            "share_of_fires_in_top20_watchlist": "share of next week's burning cells that were "
                                                 "in the model's 20 riskiest cells",
        },
        "models": m.to_dict(orient="records"),
    }


def get_forecast_coverage():
    """Which weeks and how many grid cells the saved forecasts cover."""
    df = load_predictions()
    return {
        "first_forecast_week": str(df.forecast_week.min().date()),
        "last_forecast_week": str(df.forecast_week.max().date()),
        "weeks": int(df.forecast_week.nunique()),
        "grid_cells": int(df[["lat", "lon"]].drop_duplicates().shape[0]),
        "cell_size": "0.5 degrees, about 50 x 55 km",
    }


def top_risk_cells(week, n=10):
    """The n grid cells with the highest predicted fire risk for a week, and whether they burned."""
    if not 1 <= int(n) <= 50:
        raise ValueError("n must be between 1 and 50.")
    df = load_predictions()
    start = _pick_week(df, week)
    wk = df[df.forecast_week == start].nlargest(int(n), "fire_probability_next_week")
    return {
        "forecast_week": str(start.date()),
        "cells": [
            {"lat": r.lat, "lon": r.lon,
             "fire_probability": round(float(r.fire_probability_next_week), 3),
             "burning_week_before": bool(r.detections > 0),
             "actually_burned": bool(r.target == 1)}
            for r in wk.itertuples()
        ],
    }


def week_summary(week):
    """For one week: how many cells the model expected to burn vs how many did."""
    df = load_predictions()
    start = _pick_week(df, week)
    wk = df[df.forecast_week == start]
    return {
        "forecast_week": str(start.date()),
        "cells_that_burned": int(wk.target.sum()),
        "model_expected_cells": round(float(wk.fire_probability_next_week.sum()), 1),
        "cells_above_50_percent_risk": int((wk.fire_probability_next_week >= 0.5).sum()),
        "grid_cells": int(len(wk)),
    }


def cell_history(lat, lon):
    """Forecast record for the grid cell nearest to a latitude and longitude."""
    df = load_predictions()
    cells = df[["lat", "lon"]].drop_duplicates()
    dist = (cells.lat - float(lat)) ** 2 + (cells.lon - float(lon)) ** 2
    best = cells.loc[dist.idxmin()]
    if dist.min() > 1.0:   # more than about 1 degree away: not a modelled cell
        raise ValueError(f"No modelled cell near ({lat}, {lon}). Only California cells that "
                         "have burned at least once since 2014 are modelled.")
    c = df[(df.lat == best.lat) & (df.lon == best.lon)]
    riskiest = c.nlargest(3, "fire_probability_next_week")
    return {
        "cell_center": {"lat": float(best.lat), "lon": float(best.lon)},
        "weeks_in_test": int(len(c)),
        "weeks_that_burned": int(c.target.sum()),
        "average_fire_probability": round(float(c.fire_probability_next_week.mean()), 3),
        "riskiest_weeks": [
            {"forecast_week": str(r.forecast_week.date()),
             "fire_probability": round(float(r.fire_probability_next_week), 3),
             "actually_burned": bool(r.target == 1)}
            for r in riskiest.itertuples()
        ],
    }


# ------------------------------------------------------- Raki's part (TODO)

def watch_list_check(week, n=20):
    """TODO(Raki): of the n riskiest cells for a week, how many actually burned?

    This is the "watch list" idea from the README, for a single week. Suggested return:
        {"forecast_week": "2024-07-22", "watch_list_size": 20,
         "hits": 9, "cells_that_burned": 25, "share_of_fires_caught": 0.36}

    Hints: top_risk_cells() and week_summary() above already do most of the work.
    When it works: add it to TOOLS below with a JSON schema, write a test in
    tests/test_assistant.py, and ask the assistant "How good was the watch list in
    the week of 2024-07-22?" to see the model pick your tool.
    """
    raise NotImplementedError("Raki's part: see the docstring")


# ------------------------------------------------- what the model is told about

def _schema(props, required):
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}


WEEK = {"type": "string", "description": "Any date in the week, as YYYY-MM-DD, between 2023-01-09 and 2025-12-29."}

TOOLS = {
    "get_model_metrics": (get_model_metrics, {
        "description": "Test-set scores (ROC-AUC, PR-AUC, Brier, new-fire PR-AUC, 20-cell watch "
                       "list) of the gradient boosting model and the persistence and climatology "
                       "baselines. Use for any question about how accurate or useful the model is.",
        "input_schema": _schema({}, []),
    }),
    "get_forecast_coverage": (get_forecast_coverage, {
        "description": "The first and last forecast week and the number of grid cells. Use when "
                       "unsure which dates have forecasts.",
        "input_schema": _schema({}, []),
    }),
    "top_risk_cells": (top_risk_cells, {
        "description": "The highest-risk grid cells for one forecast week, with predicted "
                       "probability and whether each actually burned.",
        "input_schema": _schema({"week": WEEK,
                                 "n": {"type": "integer", "description": "How many cells, 1 to 50."}},
                                ["week", "n"]),
    }),
    "week_summary": (week_summary, {
        "description": "For one forecast week: cells that burned vs the number the model expected.",
        "input_schema": _schema({"week": WEEK}, ["week"]),
    }),
    "cell_history": (cell_history, {
        "description": "Forecast record over 2023-2025 for the grid cell nearest a point in "
                       "California (cells are 0.5 degrees).",
        "input_schema": _schema({"lat": {"type": "number"}, "lon": {"type": "number"}},
                                ["lat", "lon"]),
    }),
}


def tool_definitions():
    """The list sent to the API: name, description and input schema for each tool."""
    return [{"name": name, "strict": True, **spec} for name, (_, spec) in TOOLS.items()]


def run_tool(name, args):
    """Run a tool by name. Errors come back as text so the model can correct itself."""
    if name not in TOOLS:
        return {"error": f"Unknown tool {name}"}, True
    fn, spec = TOOLS[name]
    allowed = set(spec["input_schema"]["properties"])
    missing = set(spec["input_schema"]["required"]) - set(args)
    extra = set(args) - allowed
    if missing or extra:
        return {"error": f"Bad arguments: missing {sorted(missing)}, unexpected {sorted(extra)}"}, True
    try:
        return fn(**args), False
    except (ValueError, TypeError) as e:
        return {"error": str(e)}, True


if __name__ == "__main__":
    import json
    print(json.dumps(get_model_metrics(), indent=2))
    print(json.dumps(week_summary("2024-07-22"), indent=2))
    print(json.dumps(top_risk_cells("2024-07-22", 5), indent=2))
