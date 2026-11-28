# Credit Card Fraud Detection on Highly Imbalanced Data

Compares a class-weighted neural network (MLP) and an autoencoder anomaly detector against a logistic regression baseline, evaluated with metrics that make sense when fraud is well under 1% of transactions.

**Why this matters:** in fintech, accuracy is meaningless (99.8% by predicting "not fraud"). This project uses PR-AUC and F1, the metrics a risk team would care about.

## Approach
- Stratified train/val/test split; `StandardScaler` fit on training data only.
- **Logistic regression** (balanced class weights) as baseline.
- **Weighted MLP**: `BCEWithLogitsLoss` with `pos_weight` set from the class ratio.
- **Autoencoder**: trained on legitimate transactions only; reconstruction error is the fraud score.
- Metrics: PR-AUC (average precision), ROC-AUC, best F1, plus a precision-recall curve plot.

## Data
Kaggle: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`creditcard.csv`, 284,807 transactions, about 0.17% fraud). Put it at `data/creditcard.csv`.

## Run
```bash
pip install -r requirements.txt
python train.py --data data/creditcard.csv --epochs 20
python train.py --demo      # synthetic smoke test (not a benchmark)
```
Outputs `reports/results.json` and `reports/pr_curve.png`.

## Results
> Fill in after running on the real dataset (from `reports/results.json`).

| Model | PR-AUC | ROC-AUC | Best F1 |
|---|---|---|---|
| Logistic regression | | | |
| Weighted MLP | | | |
| Autoencoder (anomaly) | | | |

## Ideas to extend
Threshold selection from a cost matrix, SMOTE vs class weights, focal loss, probability calibration, SHAP explanations.

## Tech
Python, PyTorch, scikit-learn, pandas.
