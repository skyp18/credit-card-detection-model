import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
REPORTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


def make_preprocessor(cols):
    return ColumnTransformer(
        [("scale", StandardScaler(), list(cols))],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def load_data():
    df = pd.read_csv(ROOT / "data" / "raw" / "creditcard.csv")
    df["Class"] = df["Class"].astype(int)
    return df


def supervised_models(scale_cols):
    lr = LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE)
    rf = RandomForestClassifier(
        n_estimators=150,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    smote = SMOTE(random_state=RANDOM_STATE)
    return {
        "LogReg baseline": Pipeline(
            [("prep", make_preprocessor(scale_cols)), ("clf", lr)]
        ),
        "SMOTE + LogReg": ImbPipeline(
            [("prep", make_preprocessor(scale_cols)), ("smote", smote), ("clf", lr)]
        ),
        "SMOTE + RandomForest": ImbPipeline(
            [("prep", make_preprocessor(scale_cols)), ("smote", smote), ("clf", rf)]
        ),
    }


def classification_metrics(y_true, y_pred, y_score):
    return {
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "pr_auc": round(average_precision_score(y_true, y_score), 4),
        "roc_auc": round(roc_auc_score(y_true, y_score), 4),
    }


def plot_class_distribution(y):
    counts = y.value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["legit (0)", "fraud (1)"], counts.values, color=["#4c72b0", "#c44e52"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_ylabel("transactions")
    ax.set_title(f"Class imbalance: {counts[0] / counts[1]:.0f} : 1")
    fig.tight_layout()
    fig.savefig(REPORTS / "class_distribution.png", dpi=150)
    plt.close(fig)


def plot_pr_curves(curves):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (prec, rec) in curves.items():
        label = name if name != "IsolationForest" else "IsolationForest (anomaly)"
        ax.plot(rec, prec, label=label)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "pr_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(name, cm):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred legit", "pred fraud"])
    ax.set_yticks([0, 1], ["actual legit", "actual fraud"])
    ax.set_title(f"Confusion matrix\n{name}")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)


def main():
    df = load_data()
    X = df.drop(columns=["Class"])
    y = df["Class"]
    scale_cols = [c for c in ("Time", "Amount") if c in X.columns]
    print(f"data: {X.shape}, fraud ratio: {y.mean():.4%}, scaling: {scale_cols}")
    plot_class_distribution(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    results = {}
    curves = {}
    fitted = {}

    for name, model in supervised_models(scale_cols).items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]
        results[name] = classification_metrics(y_test, y_pred, y_score)
        curves[name] = precision_recall_curve(y_test, y_score)[:2]
        fitted[name] = model
        print(f"trained: {name}")

    prep = make_preprocessor(scale_cols)
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)

    iforest = IsolationForest(
        n_estimators=200,
        contamination=float(y_train.mean()),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iforest.fit(X_train_t)
    if_pred = np.where(iforest.predict(X_test_t) == -1, 1, 0)
    if_score = -iforest.decision_function(X_test_t)
    results["IsolationForest"] = classification_metrics(y_test, if_pred, if_score)
    curves["IsolationForest"] = precision_recall_curve(y_test, if_score)[:2]
    print("trained: IsolationForest")

    table = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
    print("\n=== Test set results ===")
    print(table.to_string())

    best_name = table.index[0]
    best_model = fitted.get(best_name)
    if best_model is not None:
        joblib.dump(best_model, MODELS / "fraud_pipeline.joblib")
    cm = confusion_matrix(y_test, best_model.predict(X_test)) if best_model is not None \
        else confusion_matrix(y_test, if_pred)
    plot_confusion_matrix(best_name, cm)
    plot_pr_curves(curves)

    with open(REPORTS / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    print(f"\nbest model: {best_name}")
    print(f"artifacts saved to {MODELS} and {REPORTS}")


if __name__ == "__main__":
    main()
