import pandas as pd
import matplotlib.pyplot as plt
import os
import sys


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    df = raw.copy()

    # R1: Remove extra spaces
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Convert plan and area_type to title case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly fee into numbers
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", case=False)
        .str.replace(",", "")
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(
        df["monthly_fee"], errors="coerce"
    )

    # R4: Convert churned into 1 and 0
    df["churned"] = df["churned"].str.lower().map(
        {"yes": 1, "no": 0}
    )
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customer IDs
    df = df.drop_duplicates(
        subset=["customer_id"], keep="first"
    )

    # R6: Remove invalid tenure
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[df["tenure_months"] >= 1]
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert speed into numbers
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert count columns into integers
    count_cols = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in count_cols:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=count_cols)

    for col in count_cols:
        df[col] = df[col].astype(int)

    return df[raw.columns].reset_index(drop=True)


def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    os.makedirs("out", exist_ok=True)

    clean.to_csv("out/customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar",
        ax=axes[0],
        title="Churn by Payment Mode"
    )

    churn_rate_by(clean, "support_calls_last_3m").plot(
        kind="bar",
        ax=axes[1],
        title="Churn by Support Calls"
    )

    axes[0].set_ylabel("Churn Rate (%)")
    axes[1].set_ylabel("Churn Rate (%)")

    plt.tight_layout()
    plt.savefig("out/eda.png")
    plt.close()

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(
        f"Missing avg_speed_mbps: "
        f"{clean['avg_speed_mbps'].isna().sum()}"
    )

    return 0




if __name__ == "__main__":
    sys.exit(main())