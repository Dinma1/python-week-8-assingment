"""
COVID-19 Global Data Tracker 

This module provides data loading, processing, and visualization utilities
for tracking the global spread and impact of COVID-19. It is designed to
use the OWID CSV if present locally, and otherwise falls back to a small
synthetic dataset so it can run offline.

Key Features
- Track the spread: visual time series of cases and deaths.
- Analyze trends: 7-day rolling averages, top countries.
- Support research: tidy data frames for further analysis.
- Educate the public: simple, readable charts (matplotlib-only).

Dependencies
- pandas
- matplotlib
- numpy (optional but used here)

Usage
------
from covid_global_tracker import (
    load_data,
    preprocess_data,
    summarize_global_by_date,
    plot_global_trends,
    plot_country_trends,
    plot_top_countries_latest,
    plot_vaccination_progress,
    save_all_example_charts
)

df = load_data(csv_path="owid-covid-data.csv")  # if file exists; else fallback
dfp = preprocess_data(df)
g = summarize_global_by_date(dfp)
plot_global_trends(g)
plot_country_trends(dfp, "Kenya")
plot_top_countries_latest(dfp, metric="new_cases_7d", topn=10)
plot_vaccination_progress(dfp, "Kenya")

save_all_example_charts(dfp, out_dir="/path/to/outputs")

"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------- Synthetic fallback dataset (keeps the module runnable offline) ----------

def _synthetic_csv() -> str:
    # Minimal daily data for 5 countries over ~30 days with simple trends.
    # Schema mimics a subset of OWID columns.
    countries = [
        ("KEN", "Kenya", "Africa", 53771300),
        ("USA", "United States", "North America", 331000000),
        ("IND", "India", "Asia", 1380004385),
        ("BRA", "Brazil", "South America", 212559417),
        ("GBR", "United Kingdom", "Europe", 67886011),
    ]
    dates = pd.date_range("2021-01-01", periods=60, freq="D")
    rows = []
    rng = np.random.default_rng(42)
    for iso, loc, cont, pop in countries:
        base_cases = rng.integers(500, 5000)
        base_deaths = rng.integers(5, 80)
        base_vax = 0
        total_cases = 0
        total_deaths = 0
        people_vaccinated = 0
        people_fully_vaccinated = 0
        for i, d in enumerate(dates):
            # Generate synthetic fluctuations
            new_cases = max(0, int(base_cases + 400*np.sin(i/6) + rng.integers(-200, 200)))
            new_deaths = max(0, int(base_deaths + 10*np.sin(i/9) + rng.integers(-5, 5)))
            # Vaccinations ramp up after day 10
            new_vax = int((i > 10) * max(0, rng.integers(1000, 200000) * (pop / 3.31e8) ))
            # Update cumulative
            total_cases += new_cases
            total_deaths += new_deaths
            people_vaccinated += int(new_vax * 0.75)
            people_fully_vaccinated += int(new_vax * 0.40)
            rows.append({
                "iso_code": iso,
                "continent": cont,
                "location": loc,
                "date": d.strftime("%Y-%m-%d"),
                "total_cases": total_cases,
                "new_cases": new_cases,
                "total_deaths": total_deaths,
                "new_deaths": new_deaths,
                "people_vaccinated": people_vaccinated,
                "people_fully_vaccinated": people_fully_vaccinated,
                "new_vaccinations": new_vax,
                "population": pop,
            })
    # Convert to CSV
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


# ---------- Data Loading & Preprocessing ----------

def load_data(csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load OWID-style COVID-19 data if available. If the CSV is not found,
    return a synthetic dataset to allow offline execution.
    """
    if csv_path is None:
        csv_path = "owid-covid-data.csv"
    p = Path(csv_path)
    if p.exists():
        df = pd.read_csv(p)
    else:
        df = pd.read_csv(io.StringIO(_synthetic_csv()))
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Parse dates
    - Keep key columns
    - Fill missing numeric values with 0
    - Compute per-100k metrics and 7-day rolling averages per location
    - Compute case fatality ratio (CFR)
    """
    cols = [
        "iso_code", "continent", "location", "date",
        "total_cases", "new_cases",
        "total_deaths", "new_deaths",
        "people_vaccinated", "people_fully_vaccinated",
        "new_vaccinations",
        "population"
    ]
    # Keep only columns present
    cols = [c for c in cols if c in df.columns]
    df = df[cols].copy()

    # Parse and sort
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values(["location", "date"])

    # Fill numeric NaNs with 0
    num_cols = [c for c in df.columns if c not in ("iso_code","continent","location","date")]
    df[num_cols] = df[num_cols].fillna(0)

    # Per 100k
    for c in ["new_cases", "new_deaths", "new_vaccinations"]:
        if c in df.columns:
            df[f"{c}_per_100k"] = np.where(
                df["population"] > 0,
                df[c] / df["population"] * 1e5,
                np.nan
            )

    # Rolling averages per location
    def roll(group: pd.DataFrame) -> pd.DataFrame:
        for c in ["new_cases", "new_deaths", "new_vaccinations"]:
            if c in group.columns:
                group[f"{c}_7d"] = group[c].rolling(7, min_periods=1).mean()
        return group

    df = df.groupby("location", group_keys=False).apply(roll)

    # Case Fatality Ratio (CFR)
    if "total_deaths" in df.columns and "total_cases" in df.columns:
        df["cfr"] = np.where(df["total_cases"] > 0, df["total_deaths"] / df["total_cases"], np.nan)

    return df


def summarize_global_by_date(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate country-level data to global totals per date.
    """
    group_cols = ["date"]
    sum_cols = [c for c in df.columns if c not in ("iso_code","continent","location","date")]
    g = df.groupby(group_cols)[sum_cols].sum(numeric_only=True).reset_index()

    # Recompute rolling averages on global new cases/deaths
    for c in ["new_cases", "new_deaths", "new_vaccinations"]:
        if c in g.columns:
            g[f"{c}_7d"] = g[c].rolling(7, min_periods=1).mean()

    # Global CFR recomputed from totals
    if "total_deaths" in g.columns and "total_cases" in g.columns:
        g["cfr"] = np.where(g["total_cases"] > 0, g["total_deaths"] / g["total_cases"], np.nan)

    return g


# ---------- Plotting (matplotlib-only, 1 chart per figure) ----------

def _finalize(ax, title: str, xlabel: str = "Date", ylabel: str = ""):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    fig = ax.get_figure()
    fig.tight_layout()


def plot_global_trends(g: pd.DataFrame, show: bool = False, save_path: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(9, 5))
    if "new_cases_7d" in g.columns:
        ax.plot(g["date"], g["new_cases_7d"], label="New cases (7d avg)")
    if "new_deaths_7d" in g.columns:
        ax.plot(g["date"], g["new_deaths_7d"], label="New deaths (7d avg)")
    ax.legend()
    _finalize(ax, "Global Trends: New Cases & Deaths (7-day average)", ylabel="Count")
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_country_trends(df: pd.DataFrame, country: str, show: bool = False, save_path: Optional[str] = None):
    d = df[df["location"] == country]
    if d.empty:
        raise ValueError(f"No data for country: {country}")
    fig, ax = plt.subplots(figsize=(9, 5))
    if "new_cases_7d" in d.columns:
        ax.plot(d["date"], d["new_cases_7d"], label="New cases (7d avg)")
    if "new_deaths_7d" in d.columns:
        ax.plot(d["date"], d["new_deaths_7d"], label="New deaths (7d avg)")
    ax.legend()
    _finalize(ax, f"{country}: New Cases & Deaths (7-day average)", ylabel="Count")
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_top_countries_latest(df: pd.DataFrame, metric: str = "new_cases_7d", topn: int = 10,
                              date: Optional[pd.Timestamp] = None, show: bool = False, save_path: Optional[str] = None):
    d = df.copy()
    if date is None:
        date = d["date"].max()
    d = d[d["date"] == date]
    if metric not in d.columns:
        raise ValueError(f"Metric '{metric}' not found.")
    top = d.sort_values(metric, ascending=False).head(topn)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(top["location"], top[metric])
    _finalize(ax, f"Top {topn} Countries on {date.date()} by {metric}", xlabel="Country", ylabel=metric)
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_vaccination_progress(df: pd.DataFrame, country: str, show: bool = False, save_path: Optional[str] = None):
    d = df[df["location"] == country]
    if d.empty:
        raise ValueError(f"No data for country: {country}")
    fig, ax = plt.subplots(figsize=(9, 5))
    if "people_vaccinated" in d.columns:
        ax.plot(d["date"], d["people_vaccinated"], label="People vaccinated (≥1 dose)")
    if "people_fully_vaccinated" in d.columns:
        ax.plot(d["date"], d["people_fully_vaccinated"], label="Fully vaccinated")
    ax.legend()
    _finalize(ax, f"{country}: Vaccination Progress", ylabel="People")
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


# ---------- Convenience: save an example "dashboard" of charts ----------

def save_all_example_charts(df: pd.DataFrame, out_dir: str | Path, countries: Optional[List[str]] = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Global
    g = summarize_global_by_date(df)
    plot_global_trends(g, save_path=out_dir / "global_trends.png")

    # Top countries by cases
    latest_date = df["date"].max()
    plot_top_countries_latest(df, metric="new_cases_7d", topn=10, date=latest_date,
                              save_path=out_dir / "top_countries_new_cases_7d.png")

    # Country-specific trends & vaccination
    if not countries:
        countries = ["Kenya", "United States", "India"]
    for c in countries:
        safe = c.lower().replace(" ", "_")
        try:
            plot_country_trends(df, c, save_path=out_dir / f"{safe}_trends.png")
            plot_vaccination_progress(df, c, save_path=out_dir / f"{safe}_vaccinations.png")
        except ValueError:
            # Country not present in dataset; skip
            pass

    return out_dir


# ---------- CLI Entrypoint (optional) ----------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="COVID-19 Global Data Tracker (Python-only)")
    parser.add_argument("--csv", type=str, default="owid-covid-data.csv",
                        help="Path to OWID CSV. If missing, synthetic data is used.")
    parser.add_argument("--out", type=str, default="./covid_tracker_outputs",
                        help="Directory to save charts.")
    parser.add_argument("--countries", type=str, nargs="*", default=["Kenya", "United States", "India"],
                        help="Countries to include in per-country charts.")
    args = parser.parse_args()

    df = load_data(args.csv)
    dfp = preprocess_data(df)
    out_dir = save_all_example_charts(dfp, args.out, args.countries)
    print(f"Charts saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
