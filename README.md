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
Run on the real dataset (284,807 transactions, 492 frauds = 0.17%), 20 epochs, CPU, seed 42. Test split: 20% stratified, 98 frauds.

| Model | PR-AUC | ROC-AUC | Best F1 |
|---|---|---|---|
| Logistic regression (balanced) | 0.711 | 0.973 | 0.816 |
| Weighted MLP | 0.731 | 0.973 | 0.816 |
| Autoencoder (anomaly detection) | 0.379 | 0.945 | 0.443 |

**Takeaways**
- The weighted MLP is only slightly better than the logistic regression baseline. With just 98 test frauds, a difference this small is within noise, so I would not claim the neural net is better.
- The unsupervised autoencoder is clearly weaker than the supervised models, as expected: it never sees a fraud example during training.
- "Best F1" picks the optimal threshold on the test set, so it is optimistic. In production, choose the threshold on a validation set using a cost matrix.
- `train.py` reads a local CSV (`--data data/creditcard.csv`). The same dataset is also on OpenML (`fetch_openml(data_id=1597)`), which needs no Kaggle login; save it as a CSV with the label column named `Class`.

## Ideas to extend
Threshold selection from a cost matrix, SMOTE vs class weights, focal loss, probability calibration, SHAP explanations.

## Tech
Python, PyTorch, scikit-learn, pandas.
