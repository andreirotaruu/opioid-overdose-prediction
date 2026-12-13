"""Build lagged geographic features for the ZIP-quarter forecast."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd


FIRST_QUARTER = pd.Period("2015Q1")
LAST_QUARTER = pd.Period("2025Q4")
ZCTA_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip"
ZCTA_CACHE = Path(__file__).resolve().parents[1] / ".cache" / "census" / Path(ZCTA_URL).name


def select_zips(archive, through):
    """Apply the notebook's Cook County and minimum-count filters on past data."""
    history = archive.loc[archive["quarter"].between(FIRST_QUARTER, through)]
    share_in_cook = history["Commissioner District"].notna().groupby(history["zip"]).mean()
    cook_zips = share_in_cook[share_in_cook >= 0.5].index
    opioid_counts = history.loc[history["Opioid Related"], "zip"].value_counts()
    return cook_zips, cook_zips.intersection(opioid_counts[opioid_counts >= 5].index)


def add_lag_features(panel):
    panel = panel.sort_values(["zip", "quarter"]).copy()
    history = panel.groupby("zip")["deaths"]
    lags = [f"lag{lag}" for lag in range(1, 5)]
    for lag, column in enumerate(lags, start=1):
        panel[column] = history.shift(lag)
    panel["avg_last4"] = panel[lags].mean(axis=1, skipna=False)
    panel["qtr_of_year"] = panel["quarter"].dt.quarter
    return pd.get_dummies(panel, columns=["qtr_of_year"], prefix="Q", dtype=int)


def zcta_boundaries(zip_codes):
    import geopandas as gpd

    if not ZCTA_CACHE.is_file():
        ZCTA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ZCTA_CACHE.parent) as directory:
            download = Path(directory) / ZCTA_CACHE.name
            with urlopen(ZCTA_URL, timeout=60) as response, download.open("wb") as target:
                copyfileobj(response, target)
            download.replace(ZCTA_CACHE)

    boundaries = gpd.read_file(
        ZCTA_CACHE, columns=["ZCTA5CE20"], bbox=(-89, 41, -87, 43),
    ).set_index("ZCTA5CE20")
    return boundaries.loc[boundaries.index.isin(zip_codes)]


def neighbor_weights(zip_codes, boundaries):
    """Use 2020 Census ZCTAs sharing an edge or vertex with another modeled ZIP."""
    origin, neighbor = boundaries.sindex.query(boundaries.geometry, predicate="touches")
    positions = zip_codes.get_indexer(boundaries.index)
    weights = np.zeros((len(zip_codes), len(zip_codes)), dtype=int)
    weights[positions[origin], positions[neighbor]] = 1
    return weights


def build_feature_panel(archive, eligible_zips):
    quarters = pd.period_range(FIRST_QUARTER, LAST_QUARTER, freq="Q", name="quarter")
    rows = archive.loc[archive["Opioid Related"] & archive["quarter"].isin(quarters)
                       & archive["zip"].isin(eligible_zips)]
    counts = rows.groupby(["quarter", "zip"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=quarters, columns=eligible_zips.sort_values(), fill_value=0)
    counts.columns.name = "zip"
    panel = add_lag_features(counts.stack().rename("deaths").reset_index())

    county_deaths = counts.sum(axis=1)
    panel["county_last_quarter"] = panel["quarter"].map(county_deaths.shift(1))
    panel["county_yoy_change"] = panel["quarter"].map(county_deaths.shift(1) - county_deaths.shift(5))
    panel["zip_historical_mean"] = panel.groupby("zip")["deaths"].transform(
        lambda deaths: deaths.shift(1).expanding().mean()
    )

    zip_codes = pd.Index([f"{int(code):05d}" for code in counts.columns])
    boundaries = zcta_boundaries(zip_codes)
    weights = neighbor_weights(zip_codes, boundaries)
    neighbors = pd.DataFrame(counts.to_numpy() @ weights.T, index=counts.index, columns=counts.columns)
    panel = panel.join(neighbors.shift(1).stack().rename("neighbor_last_quarter"), on=["quarter", "zip"])
    panel["has_modeled_neighbor"] = panel["zip"].map(pd.Series(weights.any(axis=1), index=counts.columns))
    return panel, len(boundaries)
