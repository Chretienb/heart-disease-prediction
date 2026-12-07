# Predicting Heart Disease from Clinical Measurements

A multilayer neural network written **from scratch in NumPy** (forward pass, backpropagation and
mini-batch gradient descent, no ML library), compared with logistic regression, random forest,
SVM and k-nearest neighbors on the UCI Cleveland heart disease data, plus **Heart Check**, a small
web app that runs the trained network in the browser.

**▶ Try it live: https://chretienb.github.io/heart-disease-prediction/**

![Heart Check app](docs/heart-check-app.png)

## Results (61 held-out test patients)

| Model | CV accuracy | CV ROC-AUC | Test accuracy | Test recall | Test ROC-AUC |
|---|---|---|---|---|---|
| **Neural net (from scratch)** | 83.1% ± 1.6 | 0.903 | 88.5% | 92.9% | 0.951 |
| Logistic regression | 82.6% ± 1.1 | 0.905 | 90.2% | 92.9% | 0.961 |
| Random forest | 82.6% ± 3.7 | 0.900 | 90.2% | 89.3% | 0.952 |
| SVM (RBF) | 85.5% ± 1.9 | 0.903 | 88.5% | 92.9% | 0.953 |
| k-NN | 79.7% ± 2.9 | 0.893 | 88.5% | 92.9% | 0.957 |

**Findings**
1. The hand-built network performs on par with the standard models. On 61 test patients, one patient is worth 1.6 points, so the five models are effectively tied.
2. **Bigger isn't better.** A 64+64-unit network with no regularization reaches 100% training accuracy but only 75% on validation patients; a 4-unit network with L2 keeps the two together (87% / 85%).
3. With the hidden layer removed, the network makes the same test predictions as logistic regression on all 61 patients: the decision boundary is close to linear.
4. All five models misclassify the same 4 patients. With 303 patients, the limit is the data, not the algorithm.
5. Stress-test and imaging results (thallium scan, silent chest pain, vessels seen on fluoroscopy) drive predictions; cholesterol and resting blood pressure add little.

## Run it

The whole project, with outputs, is in **[heart_disease_prediction.ipynb](heart_disease_prediction.ipynb)** (opens on GitHub without installing anything). To run it from the command line instead:

```bash
pip install -r requirements.txt
python3 src/run_experiments.py   # all experiments, ~75 s; writes results/ and figures/
python3 src/export_model.py      # exports the trained network to web/model.js
```

Then open `web/index.html` in a browser. It runs offline, with no server.

## Heart Check (web app)

- **Check:** enter or edit 13 measurements; a ring shows the network's probability of heart disease, with logistic regression's answer alongside.
- **Patients:** load any of the 61 held-out test patients (with their real diagnosis) or import a CSV in the UCI format.
- **Model:** the architecture, accuracy and comparison with the other models.

`web/predict.js` repeats the network's math in JavaScript; its predictions match Python to 6 decimal places.

## How it works

- **Target:** `num` 0 → no disease (164 patients), 1–4 → disease (139).
- **Preprocessing** (inside a scikit-learn `Pipeline`, fitted on training folds only): most-frequent imputation for `ca` (4 missing) and `thal` (2 missing); one-hot encoding of `cp`, `restecg`, `thal`; standardization of numeric and ordinal features. 13 measurements → 20 inputs.
- **Split:** stratified 80/20 (242 train / 61 test). Each model is tuned by grid search with 5-fold stratified cross-validation (ROC-AUC), then evaluated once on the test set.
- **Network** (`src/mlp.py`): ReLU hidden layers, sigmoid output, binary cross-entropy + L2, He initialization, batches of 32, 200 epochs. Chosen settings: 4 hidden units, learning rate 0.05, L2 = 5. A finite-difference gradient check agrees with backprop to about 1e-8 relative error.
- **Robustness:** dropping the 6 incomplete rows instead of imputing changes cross-validated ROC-AUC by at most 0.023.

## Project layout

| Path | Contents |
|---|---|
| `heart_disease_prediction.ipynb` | The full project as a Jupyter notebook, with outputs |
| `src/mlp.py` | The from-scratch network and gradient check |
| `src/run_experiments.py` | Preprocessing, tuning, evaluation, experiments, figures |
| `src/export_model.py` | Exports the trained network for the web app |
| `results/results.json` | Every reported number |
| `figures/` | Comparison, ROC curves, confusion matrices, training curves, sweeps, feature importance |
| `web/` | Heart Check app (`index.html`, `predict.js`, `model.js`) |
| `data/processed.cleveland.data` | The dataset |

## Data

Heart Disease (Cleveland subset), UCI Machine Learning Repository: Janosi, Steinbrunn, Pfisterer & Detrano (1988),
<https://archive.ics.uci.edu/dataset/45/heart+disease>, licensed CC BY 4.0. 303 anonymized patients; diagnosis confirmed by coronary angiography.

*Class project for learning purposes; not a medical tool.*

Chretien Banza
