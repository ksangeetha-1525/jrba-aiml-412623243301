# AI-assisted (Gemini), checked by me
import json
import os
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", num_pipe, numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def group_report(y_true, y_pred, groups):
    df_g = pd.DataFrame(
        {
            "y_true": list(y_true),
            "y_pred": list(y_pred),
            "group": list(groups),
        }
    )
    rows = []
    for grp in sorted(df_g["group"].unique()):
        sub = df_g[df_g["group"] == grp]
        rec = recall_score(sub["y_true"], sub["y_pred"], zero_division=0)
        rows.append(
            {
                "group": grp,
                "customers": int(len(sub)),
                "actual_churn_pct": round(float(sub["y_true"].mean() * 100), 1),
                "predicted_churn_pct": round(float(sub["y_pred"].mean() * 100), 1),
                "recall": round(float(rec), 3),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def main():
    df = prep.clean_customers(prep.load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    results = {}
    fitted_pipes = {}
    for name, mdl in models.items():
        pipe = build_pipeline(mdl).fit(X_train, y_train)
        fitted_pipes[name] = pipe
        res = evaluate(pipe, X_test, y_test)
        results[name] = res
        print(f"{name}: {res}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1")
    print(f"5-fold CV F1 (logistic_balanced): {scores.mean():.3f} +/- {scores.std():.3f}")

    # Leakage experiment
    leak_features = FEATURES + ["final_bill_raised"]
    Xl_train, Xl_test, yl_train, yl_test = split_data(df, features=leak_features)
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"],
    ).fit(Xl_train, yl_train)
    leak_res = evaluate(leak_pipe, Xl_test, yl_test)
    results["leakage"] = leak_res
    print(f"leakage: {leak_res}")

    # Fairness check on test set
    bal_pred = fitted_pipes["logistic_balanced"].predict(X_test)
    report_df = group_report(y_test, bal_pred, df.loc[X_test.index, "area_type"])
    print("\nGroup Report (logistic_balanced):")
    print(report_df)

    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())