"""Train, compare, tune and explain churn models.

    python train.py            full run (about 5-10 minutes on a laptop CPU)
    python train.py --no-ann   skip the neural network (if TensorFlow is not installed)

Writes figures to reports/figures, numbers to reports/metrics.json and
reports/model_comparison.md, and the final model to models/.
"""

import argparse
import json
import os
import warnings
from datetime import date

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from churn.data import CATEGORICAL, INPUT_COLUMNS, ROOT, TARGET, clean_inputs, load_clean, load_raw
from churn.model import build_pipeline, build_preprocessor, feature_names, readable

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning,ignore::UserWarning")  # joblib workers
SEED = 42
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
sns.set_theme(style="whitegrid", palette="deep")
CHURN_COLORS = {"No": "#4C72B0", "Yes": "#DD8452"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=130)
    plt.close(fig)


def scores(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
    }


# ------------------------------------------------------------------ 1. explore

def explore():
    df = clean_inputs(load_raw())
    facts = {"rows": len(df), "churn_rate": (df[TARGET] == "Yes").mean()}

    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts()
    ax.bar(counts.index, counts.values, color=[CHURN_COLORS[k] for k in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / len(df):.0%})", ha="center", va="bottom")
    ax.set(title="Churn is the minority class", xlabel="Churned", ylabel="Customers")
    ax.set_ylim(0, counts.max() * 1.2)
    save(fig, "01_churn_balance.png")

    def rate_plot(col, name, title, rotate=0):
        rates = df.groupby(col)[TARGET].apply(lambda s: (s == "Yes").mean()).sort_values(ascending=False)
        facts[f"churn_rate_by_{col}"] = rates.round(4).to_dict()
        fig, ax = plt.subplots(figsize=(6.5, 4))
        sns.barplot(x=rates.index, y=rates.values, ax=ax, color="#DD8452")
        for i, v in enumerate(rates.values):
            ax.text(i, v, f"{v:.0%}", ha="center", va="bottom")
        ax.axhline(facts["churn_rate"], ls="--", c="grey", label=f"average {facts['churn_rate']:.0%}")
        ax.set(title=title, xlabel="", ylabel="Churn rate")
        ax.legend()
        ax.tick_params(axis="x", rotation=rotate)
        save(fig, name)

    rate_plot("Contract", "02_churn_by_contract.png", "Month-to-month customers churn the most")
    rate_plot("InternetService", "05_churn_by_internet.png", "Churn rate by internet service")
    rate_plot("PaymentMethod", "06_churn_by_payment.png", "Churn rate by payment method", rotate=15)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.histplot(df, x="tenure", hue=TARGET, bins=36, multiple="stack", palette=CHURN_COLORS, ax=ax)
    ax.set(title="Most churn happens in the first months", xlabel="Tenure (months)")
    save(fig, "03_tenure_by_churn.png")
    first_year = df[df["tenure"] <= 12]
    facts["churn_rate_first_12_months"] = (first_year[TARGET] == "Yes").mean()
    facts["churn_rate_after_12_months"] = (df[df["tenure"] > 12][TARGET] == "Yes").mean()

    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.boxplot(df, x=TARGET, y="MonthlyCharges", hue=TARGET, palette=CHURN_COLORS, legend=False, ax=ax)
    ax.set(title="Churners pay more per month", xlabel="Churned", ylabel="Monthly charges ($)")
    save(fig, "04_monthly_charges_by_churn.png")
    facts["median_monthly_charges"] = df.groupby(TARGET)["MonthlyCharges"].median().to_dict()
    return facts


# ------------------------------------------------------------------ 2-4. baseline and comparison

def candidates():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "K-NN": KNeighborsClassifier(n_neighbors=25),
        "Kernel SVM": SVC(kernel="rbf", probability=True, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
            eval_metric="logloss", n_jobs=-1, random_state=SEED,
        ),
    }


GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "K-NN": {"model__n_neighbors": [15, 25, 41, 61], "model__weights": ["uniform", "distance"]},
    "Kernel SVM": {"model__C": [0.3, 1, 3], "model__gamma": ["scale", 0.01, 0.03]},
    "Random Forest": {
        "model__max_depth": [None, 8, 12],
        "model__min_samples_leaf": [1, 5, 10],
        "model__max_features": ["sqrt", 0.3],
    },
    "XGBoost": {
        "model__n_estimators": [200, 400, 700],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
    },
}


def compare(X_train, X_test, y_train, y_test):
    rows, fitted = [], {}
    for name, model in candidates().items():
        pipe = build_pipeline(model)
        cv = cross_validate(pipe, X_train, y_train, cv=CV, scoring=["roc_auc", "f1"], n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        test = scores(y_test, pipe.predict_proba(X_test)[:, 1])
        rows.append({"model": name, "cv_roc_auc": cv["test_roc_auc"].mean(),
                     "cv_roc_auc_std": cv["test_roc_auc"].std(), "cv_f1": cv["test_f1"].mean(),
                     **{f"test_{k}": v for k, v in test.items()}})
        print(f"  {name:<20} CV AUC {rows[-1]['cv_roc_auc']:.3f}  test F1 {test['f1']:.3f}")
    return pd.DataFrame(rows), fitted


# ------------------------------------------------------------------ 5. neural network

def train_ann(X_train, X_test, y_train, y_test):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    prep = build_preprocessor().fit(X_train)
    Xtr, Xte = prep.transform(X_train).astype("float32"), prep.transform(X_test).astype("float32")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xtr.shape[1],)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=15, restore_best_weights=True)
    hist = model.fit(Xtr, y_train.values, validation_split=0.2, epochs=200, batch_size=32,
                     callbacks=[stop], verbose=0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, label in [(axes[0], "loss", "Loss"), (axes[1], "auc", "ROC-AUC")]:
        ax.plot(hist.history[key], label="train")
        ax.plot(hist.history[f"val_{key}"], label="validation")
        ax.set(title=f"ANN {label}", xlabel="Epoch")
        ax.legend()
    save(fig, "08_ann_training.png")

    proba = model.predict(Xte, verbose=0).ravel()
    return scores(y_test, proba), len(hist.history["loss"])


# ------------------------------------------------------------------ 6. tuning and threshold

def tune(name, X_train, y_train):
    search = GridSearchCV(build_pipeline(candidates()[name]), GRIDS[name], scoring="roc_auc", cv=CV, n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"  {name:<20} tuned CV AUC {search.best_score_:.3f}  {search.best_params_}")
    return search


def best_threshold(pipe, X_train, y_train):
    """Pick the cut-off that maximises F1 on out-of-fold predictions (never on the test set)."""
    oof = cross_val_predict(clone(pipe), X_train, y_train, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.arange(0.10, 0.91, 0.01)
    f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in grid]
    return float(round(grid[int(np.argmax(f1s))], 2))


def capture_rates(y_test, proba):
    """Share of all churners found if you contact only the riskiest X% of customers."""
    order = np.argsort(-proba)
    y_sorted = y_test.values[order]
    out = {}
    for pct in (10, 20, 30, 40):
        k = int(len(y_sorted) * pct / 100)
        out[f"top_{pct}pct"] = float(y_sorted[:k].sum() / y_sorted.sum())
    return out


# ------------------------------------------------------------------ 7. explain

def explain(pipe, X_train, X_test):
    import shap

    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]
    names = [readable(n) for n in feature_names(pipe)]
    Xtr = pd.DataFrame(prep.transform(X_train), columns=names)
    Xte = pd.DataFrame(prep.transform(X_test), columns=names)
    if hasattr(model, "get_booster") or hasattr(model, "estimators_"):
        explainer = shap.TreeExplainer(model)
    elif hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, Xtr)
    else:
        return None
    values = explainer(Xte)
    if values.values.ndim == 3:  # random forest returns one set per class
        values = values[:, :, 1]

    shap.plots.beeswarm(values, max_display=15, show=False)
    plt.title("What drives churn (SHAP, test set)")
    save(plt.gcf(), "09_shap_summary.png")
    shap.plots.bar(values, max_display=15, show=False)
    plt.title("Average impact on churn prediction")
    save(plt.gcf(), "10_shap_importance.png")

    mean_abs = pd.Series(np.abs(values.values).mean(axis=0), index=names).sort_values(ascending=False)
    return mean_abs.head(10).round(4).to_dict()


# ------------------------------------------------------------------ main

def main(run_ann=True):
    for d in (FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Exploring data")
    facts = explore()

    X, y = load_clean()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    print("2-4. Comparing models (5-fold CV on train, then the held-out test set)")
    table, fitted = compare(X_train, X_test, y_train, y_test)

    ann_info = None
    if run_ann:
        print("5. Training the neural network")
        try:
            ann_scores, epochs = train_ann(X_train, X_test, y_train, y_test)
            table = pd.concat([table, pd.DataFrame([{"model": "ANN (2 hidden layers)",
                                                     **{f"test_{k}": v for k, v in ann_scores.items()}}])],
                              ignore_index=True)
            ann_info = {"epochs": epochs, **ann_scores}
            print(f"  ANN                  test AUC {ann_scores['roc_auc']:.3f}  test F1 {ann_scores['f1']:.3f}")
        except ImportError:
            print("  TensorFlow not installed, skipping the ANN")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(title="ROC curves on the test set")
    save(fig, "07_roc_curves.png")

    print("6. Tuning the two strongest models with Grid Search")
    top2 = table.dropna(subset=["cv_roc_auc"]).nlargest(2, "cv_roc_auc")["model"].tolist()
    searches = {name: tune(name, X_train, y_train) for name in top2}
    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best = searches[best_name].best_estimator_

    threshold = best_threshold(best, X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    final = {"model": best_name, "best_params": {k.replace("model__", ""): v for k, v in searches[best_name].best_params_.items()},
             "cv_roc_auc": searches[best_name].best_score_, "threshold": threshold,
             "test_at_0.5": scores(y_test, proba), "test_at_threshold": scores(y_test, proba, threshold),
             "capture_rates": capture_rates(y_test, proba)}
    pred = (proba >= threshold).astype(int)
    final["confusion"] = {"caught_churners": int(((pred == 1) & (y_test == 1)).sum()),
                          "missed_churners": int(((pred == 0) & (y_test == 1)).sum()),
                          "false_alarms": int(((pred == 1) & (y_test == 0)).sum()),
                          "correct_stays": int(((pred == 0) & (y_test == 0)).sum())}

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Stayed", "Churned"], cmap="Blues", ax=ax, colorbar=False)
    ax.set(title=f"{best_name}, threshold {threshold}")
    save(fig, "11_confusion_matrix.png")

    print("7. Explaining the final model")
    top_drivers = None
    try:
        top_drivers = explain(best, X_train, X_test)
    except ImportError:
        print("  shap not installed, skipping explanations")

    # Refit on all data for the deployed model; reported scores stay the held-out ones above.
    deployed = clone(best).fit(X, y)
    joblib.dump(deployed, MODEL_DIR / "churn_pipeline.joblib")
    raw = clean_inputs(load_raw())
    metadata = {
        "model": best_name, "threshold": threshold, "trained_on": str(date.today()),
        "rows": len(X), "input_columns": INPUT_COLUMNS,
        "options": {c: sorted(raw[c].unique().tolist()) for c in CATEGORICAL},
        "test_metrics": final["test_at_threshold"],
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    report = {"data": facts, "comparison": table.to_dict(orient="records"), "ann": ann_info,
              "final": final, "top_drivers": top_drivers}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2, default=float))

    shown = table.copy()
    cols = ["model", "cv_roc_auc", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
    md = shown[cols].rename(columns={"cv_roc_auc": "CV ROC-AUC", "test_accuracy": "Accuracy",
                                     "test_precision": "Precision", "test_recall": "Recall",
                                     "test_f1": "F1", "test_roc_auc": "Test ROC-AUC", "model": "Model"})
    (REPORT_DIR / "model_comparison.md").write_text(md.to_markdown(index=False, floatfmt=".3f"))

    t = final["test_at_threshold"]
    print(f"\nFinal: {best_name}  threshold {threshold}  test AUC {t['roc_auc']:.3f}  "
          f"recall {t['recall']:.3f}  precision {t['precision']:.3f}  F1 {t['f1']:.3f}")
    print(f"Top 20% riskiest customers contain {final['capture_rates']['top_20pct']:.0%} of churners")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ann", action="store_true")
    main(run_ann=not parser.parse_args().no_ann)
