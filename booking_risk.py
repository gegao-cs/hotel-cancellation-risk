"""Synthetic, booking-time-only cancellation classification demo."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC = ["lead_days", "nightly_rate", "nights", "guests", "prior_cancellations"]
CATEGORICAL = ["hotel_type", "channel", "deposit_required"]
TARGET = "cancelled"
FEATURES = NUMERIC + CATEGORICAL
CUTOFF = pd.Timestamp("2025-01-01")


def make_bookings(seed=42, n=6000):
    rng = np.random.default_rng(seed)
    booked = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 546, n), unit="D")
    lead = np.clip(rng.gamma(1.7, 27, n).astype(int), 0, 150)
    channel = rng.choice(["direct", "online_agent", "corporate"], n, p=[.36, .49, .15])
    hotel = rng.choice(["city", "resort"], n)
    deposit = rng.random(n) < np.where(channel == "direct", .34, .22)
    rate = np.round(rng.normal(130 + 32 * (hotel == "resort"), 28, n).clip(45))
    nights = rng.integers(1, 9, n)
    guests = rng.integers(1, 5, n)
    prior = rng.poisson(.34, n)
    log_odds = (
        -2.55 + .014 * lead + .74 * (channel == "online_agent")
        + .60 * prior - 1.13 * deposit + .45 * ((lead > 60) & (nights > 4))
        + .006 * (rate - 130) + .22 * (booked >= CUTOFF)
        + rng.normal(0, .6, n)
    )
    cancelled = (rng.random(n) < 1 / (1 + np.exp(-log_odds))).astype(int)
    stay = booked + pd.to_timedelta(lead, unit="D")
    # Simulated cancellations resolve during lead time; completed stays resolve at arrival.
    early = rng.integers(0, lead + 1)
    resolved = booked + pd.to_timedelta(np.where(cancelled, early, lead), unit="D")
    rows = pd.DataFrame({
        "booked_at": booked, "arrival_at": stay, "label_known_at": resolved,
        "lead_days": lead, "nightly_rate": rate.astype(float), "nights": nights,
        "guests": guests, "prior_cancellations": prior, "hotel_type": hotel,
        "channel": channel, "deposit_required": np.where(deposit, "yes", "no"),
        # This deliberately leaky field is present, but must never be used as input.
        "final_status": np.where(cancelled, "cancelled", "completed"),
        TARGET: cancelled,
    })
    rows.loc[rng.random(n) < .045, "nightly_rate"] = np.nan
    return rows


def split_bookings(rows, cutoff=CUTOFF):
    train = rows[(rows.booked_at < cutoff) & (rows.label_known_at < cutoff)].copy()
    test = rows[rows.booked_at >= cutoff].copy()
    return train, test


def booking_features(rows):
    return rows.loc[:, FEATURES].copy()


def model_pipeline(estimator):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return Pipeline([
        ("features", ColumnTransformer([
            ("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)
        ])),
        ("model", estimator),
    ])


def evaluate(rows, output, seed=42):
    output.mkdir(parents=True, exist_ok=True)
    train, test = split_bookings(rows)
    x_train, x_test = booking_features(train), booking_features(test)
    y_train, y_test = train[TARGET], test[TARGET]
    models = {
        "Prevalence baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed),
        "Decision tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight="balanced", random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=12, class_weight="balanced", random_state=seed),
    }
    stats = []
    prevalence = float(y_test.mean())
    fig, ax = plt.subplots(figsize=(7.3, 4.3), layout="constrained")
    ax.axhline(prevalence, color="#64748b", linestyle="--", label=f"Test prevalence ({prevalence:.1%})")
    for (name, estimator), color in zip(models.items(), ["#64748b", "#2563eb", "#b45309", "#047857"]):
        model = model_pipeline(estimator)
        model.fit(x_train, y_train)
        prob = model.predict_proba(x_test)[:, 1]
        flags = prob >= .5
        ap = average_precision_score(y_test, prob)
        stats.append({
            "model": name, "average_precision": ap,
            "roc_auc": roc_auc_score(y_test, prob),
            "precision_at_0_5": precision_score(y_test, flags, zero_division=0),
            "recall_at_0_5": recall_score(y_test, flags),
            "flagged": int(flags.sum()),
        })
        if name != "Prevalence baseline":
            precision, recall, _ = precision_recall_curve(y_test, prob)
            ax.step(recall, precision, where="post", color=color, linewidth=1.65,
                    label=f"{name} (AP {ap:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.025), xlabel="Recall", ylabel="Precision")
    ax.set_title("Hotel cancellation risk | chronological holdout", loc="left", fontweight="bold")
    ax.grid(alpha=.20)
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    fig.savefig(output / "precision-recall.png", dpi=145)
    plt.close(fig)
    results = pd.DataFrame(stats)
    results.to_csv(output / "metrics.csv", index=False, float_format="%.6f")
    print(f"Train: {len(train):,} | Test: {len(test):,} | Test cancellation rate: {prevalence:.1%}")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    evaluate(make_bookings(seed=args.seed), args.out, seed=args.seed)


if __name__ == "__main__":
    main()
