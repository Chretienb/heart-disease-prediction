"""Runs every experiment for the project and writes results/results.json + figures/*.png.

Usage (from the project folder):  python3 src/run_experiments.py
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(__file__))
from mlp import MLPFromScratch, gradient_check  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

SEED = 42
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
NOMINAL = ["cp", "restecg", "thal"]
ORDINAL = ["slope", "ca"]
BINARY = ["sex", "fbs", "exang"]
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}


def load(drop_missing=False):
    df = pd.read_csv(os.path.join(ROOT, "data", "processed.cleveland.data"),
                     header=None, names=COLS, na_values="?")
    if drop_missing:
        df = df.dropna()
    X = df.drop(columns="num")
    y = (df["num"] > 0).astype(int)  # 0 = no disease, 1-4 = disease
    return X, y, df


def preprocessor():
    """Imputation, encoding and scaling. Fitted on training folds only (inside the Pipeline)."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("nom", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), NOMINAL),
        ("ord", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("scale", StandardScaler())]), ORDINAL),
        ("bin", "passthrough", BINARY),
    ])


def models_and_grids():
    return {
        "Neural Network (scratch)": (
            MLPFromScratch(epochs=200, random_state=SEED),
            {"hidden_sizes": [(4,), (8,), (16,), (32,), (16, 8)],
             "learning_rate": [0.01, 0.05, 0.1],
             "l2": [0.0, 1.0, 5.0, 20.0]}),
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED),
            {"max_depth": [3, 5, None], "min_samples_leaf": [1, 3, 5],
             "max_features": ["sqrt", 0.5]}),
        "SVM (RBF)": (
            SVC(kernel="rbf", probability=True, random_state=SEED),
            {"C": [0.1, 0.3, 1, 3, 10], "gamma": ["scale", 0.01, 0.03, 0.1]}),
        "k-Nearest Neighbors": (
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31], "weights": ["uniform", "distance"]}),
    }


def pipe(model):
    return Pipeline([("prep", preprocessor()), ("model", model)])


def test_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, prob),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def main():
    t0 = time.time()
    out = {}
    X, y, df = load()

    # ---------- dataset facts ----------
    out["dataset"] = {
        "rows": int(len(df)), "missing": {c: int(v) for c, v in df.isna().sum().items() if v},
        "rows_with_missing": int(df.isna().any(axis=1).sum()),
        "num_counts": {int(k): int(v) for k, v in df["num"].value_counts().sort_index().items()},
        "binary_counts": {int(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "n_features_after_encoding": int(pipe(LogisticRegression()).fit(X, y)
                                         .named_steps["prep"].transform(X).shape[1]),
    }

    # ---------- backprop correctness ----------
    out["gradient_check_max_rel_error"] = float(gradient_check())
    print("gradient check max relative error:", out["gradient_check_max_rel_error"])

    # ---------- split ----------
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    out["split"] = {"train": int(len(y_tr)), "test": int(len(y_te)),
                    "test_disease": int(y_te.sum())}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ---------- tune + cross-validate + test every model ----------
    out["models"] = {}
    fitted = {}
    for name, (model, grid) in models_and_grids().items():
        gs = GridSearchCV(pipe(model), {f"model__{k}": v for k, v in grid.items()},
                          cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        cvres = cross_validate(best, X_tr, y_tr, cv=cv, scoring=SCORING)
        prob = best.predict_proba(X_te)[:, 1]
        fitted[name] = (best, prob)
        params = {k.replace("model__", ""): (list(v) if isinstance(v, tuple) else v)
                  for k, v in gs.best_params_.items()}
        out["models"][name] = {
            "best_params": params,
            "cv": {m: {"mean": float(cvres[f"test_{m}"].mean()),
                       "std": float(cvres[f"test_{m}"].std())} for m in SCORING},
            "test": test_metrics(y_te.values, prob),
        }
        print(f"{name:26s} cv_auc={out['models'][name]['cv']['roc_auc']['mean']:.3f} "
              f"test_acc={out['models'][name]['test']['accuracy']:.3f} "
              f"test_auc={out['models'][name]['test']['roc_auc']:.3f}  {params}")

    # ROC curve points for every model
    out["roc"] = {}
    for name, (_, prob) in fitted.items():
        fpr, tpr, _ = roc_curve(y_te, prob)
        out["roc"][name] = {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}

    # ---------- network with no hidden layer == logistic regression ----------
    nn_best = out["models"]["Neural Network (scratch)"]["best_params"]
    no_hidden = pipe(MLPFromScratch(hidden_sizes=(), learning_rate=nn_best["learning_rate"],
                                    l2=nn_best["l2"], epochs=200, random_state=SEED))
    r = cross_validate(no_hidden, X_tr, y_tr, cv=cv, scoring=SCORING)
    no_hidden.fit(X_tr, y_tr)
    lr_pred = fitted["Logistic Regression"][0].predict(X_te)
    out["no_hidden_layer"] = {
        "cv_auc": float(r["test_roc_auc"].mean()), "cv_acc": float(r["test_accuracy"].mean()),
        "test": test_metrics(y_te.values, no_hidden.predict_proba(X_te)[:, 1]),
        "agreement_with_logreg_on_test": float(np.mean(no_hidden.predict(X_te) == lr_pred)),
    }

    # ---------- network hyperparameter sweeps (5-fold CV on training data) ----------
    def sweep(param, values):
        rows = []
        for v in values:
            kw = {"hidden_sizes": tuple(nn_best["hidden_sizes"]),
                  "learning_rate": nn_best["learning_rate"], "l2": nn_best["l2"]}
            kw[param] = v
            res = cross_validate(pipe(MLPFromScratch(epochs=200, random_state=SEED, **kw)),
                                 X_tr, y_tr, cv=cv, scoring=["accuracy", "roc_auc"],
                                 return_train_score=True, n_jobs=-1)
            rows.append({"value": list(v) if isinstance(v, tuple) else v,
                         "train_acc": float(res["train_accuracy"].mean()),
                         "val_acc": float(res["test_accuracy"].mean()),
                         "val_acc_std": float(res["test_accuracy"].std()),
                         "val_auc": float(res["test_roc_auc"].mean())})
        return rows

    out["sweeps"] = {
        "hidden_size": sweep("hidden_sizes", [(1,), (2,), (4,), (8,), (16,), (32,), (64,), (128,)]),
        "learning_rate": sweep("learning_rate", [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]),
        "l2": sweep("l2", [0.0, 0.5, 1.0, 5.0, 20.0, 50.0, 100.0]),
    }

    # ---------- training curves: overfitting vs regularised ----------
    prep = preprocessor().fit(X_tr)
    Xs_tr, Xs_te = prep.transform(X_tr), prep.transform(X_te)
    Xa, Xv, ya, yv = train_test_split(Xs_tr, y_tr.values, test_size=0.25,
                                      stratify=y_tr, random_state=SEED)
    curves = {}
    for label, kw in {"Large, no L2": dict(hidden_sizes=(64, 64), learning_rate=0.05, l2=0.0),
                      "Tuned": dict(hidden_sizes=tuple(nn_best["hidden_sizes"]),
                                    learning_rate=nn_best["learning_rate"], l2=nn_best["l2"])}.items():
        net = MLPFromScratch(epochs=400, random_state=SEED, **kw).fit(Xa, ya, Xv, yv)
        curves[label] = {k: [round(float(x), 4) for x in v] for k, v in net.history_.items()}
    out["curves"] = curves

    # ---------- interpretation ----------
    feat_names = list(fitted["Logistic Regression"][0].named_steps["prep"].get_feature_names_out())
    feat_names = [f.split("__", 1)[1] for f in feat_names]
    rf = fitted["Random Forest"][0].named_steps["model"]
    lr = fitted["Logistic Regression"][0].named_steps["model"]
    out["rf_importance"] = sorted(zip(feat_names, rf.feature_importances_.round(4).tolist()),
                                  key=lambda t: -t[1])
    out["lr_coef"] = sorted(zip(feat_names, lr.coef_[0].round(3).tolist()),
                            key=lambda t: -abs(t[1]))

    # ---------- error analysis on the test set ----------
    preds = {n: (p >= 0.5).astype(int) for n, (_, p) in fitted.items()}
    wrong = np.column_stack([preds[n] != y_te.values for n in preds])
    n_wrong = wrong.sum(axis=1)
    hard = X_te[n_wrong == len(preds)].assign(true=y_te[n_wrong == len(preds)])
    out["errors"] = {
        "wrong_by_all": int((n_wrong == len(preds)).sum()),
        "wrong_by_none": int((n_wrong == 0).sum()),
        "hard_cases": json.loads(hard.to_json(orient="records")),
    }

    # ---------- robustness: drop the 6 incomplete rows instead of imputing ----------
    Xd, yd, _ = load(drop_missing=True)
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.2, stratify=yd,
                                                  random_state=SEED)
    out["drop_missing"] = {}
    for name, (model, _) in models_and_grids().items():
        best_params = {k: (tuple(v) if k == "hidden_sizes" else v)
                       for k, v in out["models"][name]["best_params"].items()}
        p = pipe(model.set_params(**best_params))
        r = cross_validate(p, Xd_tr, yd_tr, cv=cv, scoring=["accuracy", "roc_auc"])
        p.fit(Xd_tr, yd_tr)
        prob = p.predict_proba(Xd_te)[:, 1]
        out["drop_missing"][name] = {"cv_acc": float(r["test_accuracy"].mean()),
                                     "cv_auc": float(r["test_roc_auc"].mean()),
                                     "test_acc": float(accuracy_score(yd_te, prob >= 0.5)),
                                     "test_auc": float(roc_auc_score(yd_te, prob))}

    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    make_figures(out)
    print(f"done in {time.time() - t0:.1f}s")


def make_figures(out):
    names = list(out["models"])
    short = ["Neural Net", "Logistic Reg.", "Random Forest", "SVM (RBF)", "k-NN"]

    # model comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    w = 0.16
    for i, m in enumerate(metrics):
        ax.bar(np.arange(len(names)) + (i - 2) * w,
               [out["models"][n]["test"][m] for n in names], w, label=m)
    ax.set_xticks(range(len(names)), short)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Test-set metrics by model")
    ax.legend(ncol=5, fontsize=8, loc="lower center")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "model_comparison.png"), dpi=150); plt.close(fig)

    # ROC
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n, s in zip(names, short):
        r = out["roc"][n]
        ax.plot(r["fpr"], r["tpr"], label=f"{s} (AUC {out['models'][n]['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "roc_curves.png"), dpi=150); plt.close(fig)

    # confusion matrices
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, n, s in zip(axes, names, short):
        c = out["models"][n]["test"]["confusion"]
        m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(m, cmap="Blues")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, v, ha="center", va="center", fontsize=14)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(s)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "confusion_matrices.png"), dpi=150); plt.close(fig)

    # sweeps
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, label) in zip(axes, [("hidden_size", "Hidden units"),
                                       ("learning_rate", "Learning rate"), ("l2", "L2 strength")]):
        rows = out["sweeps"][key]
        xs = [r["value"][0] if isinstance(r["value"], list) else r["value"] for r in rows]
        ax.plot(range(len(xs)), [r["train_acc"] for r in rows], "o-", label="train")
        ax.plot(range(len(xs)), [r["val_acc"] for r in rows], "o-", label="validation (5-fold)")
        ax.set_xticks(range(len(xs)), xs); ax.set_xlabel(label); ax.set_ylabel("accuracy")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "nn_sweeps.png"), dpi=150); plt.close(fig)

    # training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (label, h) in zip(axes, out["curves"].items()):
        ax.plot(h["train_loss"], label="train loss"); ax.plot(h["val_loss"], label="validation loss")
        ax.set_title(label); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "training_curves.png"), dpi=150); plt.close(fig)

    # importances
    fig, ax = plt.subplots(figsize=(6, 5))
    top = out["rf_importance"][:12][::-1]
    ax.barh([t[0] for t in top], [t[1] for t in top])
    ax.set_title("Random Forest feature importance")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "rf_importance.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
