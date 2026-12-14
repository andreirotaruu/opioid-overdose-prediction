"""Rolling ZIP-quarter forecasts from clustering and hotspot association rules."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


CLUSTER_FEATURES = [
    "lag1", "lag2", "lag3", "lag4", "zip_historical_mean", "neighbor_last_quarter",
]
CLUSTER_MEAN = "K-means cluster average"
CLUSTER_BLEND = "Four-quarter average + K-means"
APRIORI = "Apriori hotspot score"


def cluster_forecast(past, current):
    """Use each cluster's historical mean death count as a forecast."""
    history = np.log1p(past[CLUSTER_FEATURES])
    scaler = StandardScaler().fit(history)
    # Small panels benefit from avoiding OpenMP threads on every rolling fit.
    with threadpool_limits(limits=1):
        clusters = KMeans(n_clusters=12, n_init=20, random_state=42)
        clusters.fit(scaler.transform(history))
        assignments = clusters.predict(scaler.transform(np.log1p(current[CLUSTER_FEATURES])))
    means = past.groupby(clusters.labels_)["deaths"].mean()
    return means.loc[assignments].to_numpy()


def rule_items(panel):
    """Turn available lagged counts into binary items for each ZIP-quarter."""
    return pd.DataFrame({
        "Last quarter ≥ 3 deaths": panel["lag1"].ge(3),
        "Two quarters ago ≥ 3 deaths": panel["lag2"].ge(3),
        "Same quarter last year ≥ 3 deaths": panel["lag4"].ge(3),
        "Four-quarter mean ≥ 2 deaths": panel["avg_last4"].ge(2),
        "ZIP historical mean ≥ 2 deaths": panel["zip_historical_mean"].ge(2),
        "Neighbors last quarter ≥ 10 deaths": panel["neighbor_last_quarter"].ge(10),
        "At least one death in the last four quarters": panel["avg_last4"].gt(0),
        "Last quarter above same quarter last year": panel["lag1"].gt(panel["lag4"]),
    }, index=panel.index)


def label_hotspots(panel, n_top):
    """Label the highest-death ZIPs in each complete quarter, breaking ties by ZIP."""
    ordered = panel.sort_values(["quarter", "deaths", "zip"], ascending=[True, False, True])
    hotspots = ordered.groupby("quarter", sort=False).head(n_top)
    return pd.Series(panel.index.isin(hotspots.index), index=panel.index, name="actual_hotspot")


def mine_hotspot_rules(items, hotspots):
    """Mine Apriori rules with one or two antecedents and a hotspot consequent."""
    base_rate = hotspots.mean()
    # If a single item is infrequent, every pair containing that item is infrequent.
    frequent_items = items.columns[items.mean().ge(0.05)]
    for length in (1, 2):
        for antecedents in combinations(frequent_items, length):
            matches = items[list(antecedents)].all(axis=1)
            matched_hotspots = (matches & hotspots).sum()
            support = matched_hotspots / len(items)
            if matches.mean() < 0.05 or support < 0.01:
                continue
            confidence = matched_hotspots / matches.sum()
            if confidence <= base_rate:
                continue
            yield {
                "antecedents": antecedents,
                "support": support,
                "confidence": confidence,
                "lift": confidence / base_rate,
                "ranking_score": (matched_hotspots + 20 * base_rate) / (matches.sum() + 20),
            }


def rolling_pattern_predictions(panel, evaluation, n_top):
    """Refit each method on quarters strictly before each evaluation quarter."""
    labels = label_hotspots(panel, n_top)
    items = rule_items(panel)
    results, rule_history = [], []
    for quarter, current in evaluation.groupby("quarter", sort=True):
        past = panel.loc[panel["quarter"].lt(quarter)]
        current_items = items.loc[current.index]
        rules = list(mine_hotspot_rules(items.loc[past.index], labels.loc[past.index]))
        hotspot_scores = np.full(len(current), labels.loc[past.index].mean())
        for rule in rules:
            applies = current_items[list(rule["antecedents"])].all(axis=1).to_numpy()
            hotspot_scores[applies] = np.maximum(hotspot_scores[applies], rule["ranking_score"])
            rule_history.append({
                "Forecast quarter": quarter,
                "If": " and ".join(rule["antecedents"]),
                "Support": rule["support"],
                "Confidence": rule["confidence"],
                "Lift": rule["lift"],
            })

        forecasts = current[["quarter", "zip", "deaths"]].copy()
        forecasts["actual_hotspot"] = labels.loc[current.index]
        forecasts["Four-quarter average"] = current["avg_last4"]
        forecasts[CLUSTER_MEAN] = cluster_forecast(past, current)
        forecasts[CLUSTER_BLEND] = 0.75 * forecasts["Four-quarter average"] + 0.25 * forecasts[CLUSTER_MEAN]
        forecasts[APRIORI] = hotspot_scores
        results.append(forecasts)

    rule_columns = ["Forecast quarter", "If", "Support", "Confidence", "Lift"]
    return pd.concat(results).reindex(evaluation.index), pd.DataFrame(rule_history, columns=rule_columns)
