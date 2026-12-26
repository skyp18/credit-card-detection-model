from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "creditcard.csv"


def fetch_real():
    from sklearn.datasets import fetch_openml

    ds = fetch_openml("creditcard", version=1, as_frame=True)
    df = ds.frame
    df = df.rename(columns={"class": "Class"})
    df["Class"] = df["Class"].astype(int)
    return df


def make_synthetic(n=60000, fraud_ratio=0.002):
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n,
        n_features=30,
        n_informative=12,
        weights=[1 - fraud_ratio],
        flip_y=0.01,
        random_state=42,
    )
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    df = pd.DataFrame(X, columns=cols)
    df["Class"] = y
    return df


def main():
    if OUT.exists():
        print(f"already exists: {OUT}")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        print("downloading creditcard dataset from OpenML (~150 MB)...")
        df = fetch_real()
        source = "openml/creditcard"
    except Exception as e:
        print(f"download failed ({e}); generating synthetic fallback")
        df = make_synthetic()
        source = "synthetic"
    df.to_csv(OUT, index=False)
    print(f"source: {source}")
    print(f"shape: {df.shape}")
    print(df["Class"].value_counts())


if __name__ == "__main__":
    main()
