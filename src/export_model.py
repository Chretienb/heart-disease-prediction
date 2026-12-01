"""Exports the tuned from-scratch network (and logistic regression, for comparison) to web/model.json.

Trains on the same 242-patient training split with the hyperparameters chosen in
run_experiments.py, then writes everything the browser needs to reproduce predictions:
imputation values, one-hot categories, scaling constants, weights, and the 61 test patients
with the probabilities Python computed (used to check the JavaScript matches).

Usage:  python3 src/export_model.py   (after run_experiments.py)
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from mlp import MLPFromScratch  # noqa: E402
from run_experiments import (BINARY, NOMINAL, NUMERIC, ORDINAL, RES, ROOT, SEED,  # noqa: E402
                             load, pipe)


def main():
    results = json.load(open(os.path.join(RES, "results.json")))
    X, y, _ = load()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    bp = results["models"]["Neural Network (scratch)"]["best_params"]
    nn = pipe(MLPFromScratch(hidden_sizes=tuple(bp["hidden_sizes"]), learning_rate=bp["learning_rate"],
                             l2=bp["l2"], epochs=200, random_state=SEED)).fit(X_tr, y_tr)
    lr = pipe(LogisticRegression(max_iter=5000, C=results["models"]["Logistic Regression"]["best_params"]["C"])).fit(X_tr, y_tr)

    def prep_spec(p):
        ct = p.named_steps["prep"]
        num, nom, ordn = ct.named_transformers_["num"], ct.named_transformers_["nom"], ct.named_transformers_["ord"]
        return {
            "numeric": {"cols": NUMERIC, "mean": num.mean_.tolist(), "scale": num.scale_.tolist()},
            "nominal": {"cols": NOMINAL, "fill": nom.named_steps["impute"].statistics_.tolist(),
                        "categories": [c.tolist() for c in nom.named_steps["onehot"].categories_]},
            "ordinal": {"cols": ORDINAL, "fill": ordn.named_steps["impute"].statistics_.tolist(),
                        "mean": ordn.named_steps["scale"].mean_.tolist(), "scale": ordn.named_steps["scale"].scale_.tolist()},
            "binary": {"cols": BINARY},
        }

    net = nn.named_steps["model"]
    logreg = lr.named_steps["model"]
    nn_prob = nn.predict_proba(X_te)[:, 1]
    lr_prob = lr.predict_proba(X_te)[:, 1]
    patients = []
    for i, (idx, row) in enumerate(X_te.iterrows()):
        patients.append({"id": int(idx) + 1,
                         "values": {k: (None if np.isnan(v) else float(v)) for k, v in row.items()},
                         "actual": int(y_te.loc[idx]),
                         "nn_prob": round(float(nn_prob[i]), 6), "lr_prob": round(float(lr_prob[i]), 6)})

    out = {
        "prep": prep_spec(nn),  # identical fitted values for both pipelines (same training data)
        "nn": {"W": [w.tolist() for w in net.W_], "b": [b.tolist() for b in net.b_],
               "hidden_sizes": bp["hidden_sizes"], "learning_rate": bp["learning_rate"], "l2": bp["l2"]},
        "logreg": {"coef": logreg.coef_[0].tolist(), "intercept": float(logreg.intercept_[0])},
        "test_metrics": {"nn": results["models"]["Neural Network (scratch)"]["test"],
                         "lr": results["models"]["Logistic Regression"]["test"]},
        "patients": sorted(patients, key=lambda p: p["id"]),
        "all_models": {n: {"test": {k: v for k, v in m["test"].items() if k != "confusion"},
                           "cv_accuracy": m["cv"]["accuracy"]["mean"]} for n, m in results["models"].items()},
        "split": results["split"],
    }
    os.makedirs(os.path.join(ROOT, "web"), exist_ok=True)
    with open(os.path.join(ROOT, "web", "model.json"), "w") as f:
        json.dump(out, f)
    # model.js lets index.html load the model with a plain <script> tag, so it works from file://
    with open(os.path.join(ROOT, "web", "model.js"), "w") as f:
        f.write("window.MODEL = " + json.dumps(out) + ";\n")
    acc = np.mean((nn_prob >= 0.5) == y_te.values)
    print(f"exported {len(patients)} test patients; NN test accuracy {acc:.3f}")


if __name__ == "__main__":
    main()
