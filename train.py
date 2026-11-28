"""Credit-card fraud detection on highly imbalanced data.

Models: logistic regression baseline, weighted MLP, and an autoencoder (anomaly detection,
trained on non-fraud only). Metrics: PR-AUC (average precision), ROC-AUC, best-F1.

Usage:
    python src/train.py --data data/creditcard.csv     # Kaggle "Credit Card Fraud Detection"
    python src/train.py --demo                         # synthetic smoke test
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path, demo):
    if demo:
        X, y = make_classification(n_samples=40000, n_features=20, n_informative=8, weights=[0.995],
                                   flip_y=0, class_sep=1.2, random_state=0)
        return X.astype(np.float32), y
    df = pd.read_csv(path)
    y = df["Class"].values
    X = df.drop(columns=["Class", "Time"], errors="ignore").values.astype(np.float32)
    return X, y


def evaluate(y_true, scores):
    p, r, _ = precision_recall_curve(y_true, scores)
    f1 = (2 * p * r / (p + r + 1e-12)).max()
    return {"PR_AUC": float(average_precision_score(y_true, scores)),
            "ROC_AUC": float(roc_auc_score(y_true, scores)), "best_F1": float(f1)}


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class AutoEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 6))
        self.dec = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def fit(model, loss_fn, X, y, epochs, lr, batch, device):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X_t = torch.tensor(X)
    y_t = torch.tensor(y) if y is not None else None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_t))
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = X_t[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), y_t[idx].to(device)) if y_t is not None else loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1:3d} loss={total / len(X_t):.5f}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    if not args.demo and not args.data:
        raise SystemExit("Provide --data path/to/creditcard.csv or use --demo")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    X, y = load_data(args.data, args.demo)
    # stratified train / val / test (fraud is <1% so stratification is essential)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=args.seed)
    scaler = StandardScaler().fit(Xtr)  # fit on train only -> no leakage
    Xtr, Xva, Xte = [scaler.transform(a).astype(np.float32) for a in (Xtr, Xva, Xte)]

    results = {}

    lr_model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr, ytr)
    results["logistic_regression"] = evaluate(yte, lr_model.predict_proba(Xte)[:, 1])

    pos_weight = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32).to(device)
    mlp = fit(MLP(Xtr.shape[1]).to(device), nn.BCEWithLogitsLoss(pos_weight=pos_weight),
              Xtr, ytr.astype(np.float32), args.epochs, 1e-3, 512, device)
    mlp.eval()
    with torch.no_grad():
        mlp_scores = torch.sigmoid(mlp(torch.tensor(Xte).to(device))).cpu().numpy()
    results["weighted_mlp"] = evaluate(yte, mlp_scores)

    ae = fit(AutoEncoder(Xtr.shape[1]).to(device), nn.MSELoss(), Xtr[ytr == 0], None,
             args.epochs, 1e-3, 512, device)
    ae.eval()
    with torch.no_grad():
        xt = torch.tensor(Xte).to(device)
        ae_scores = ((ae(xt) - xt) ** 2).mean(dim=1).cpu().numpy()  # reconstruction error
    results["autoencoder_anomaly"] = evaluate(yte, ae_scores)

    meta = {"data": "synthetic-demo" if args.demo else args.data, "n": int(len(y)),
            "fraud_rate": float(y.mean()), "test_frauds": int(yte.sum()), "epochs": args.epochs}
    out = {"meta": meta, "results": results}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    plt.figure(figsize=(6, 5))
    for name, s in [("Logistic Reg", lr_model.predict_proba(Xte)[:, 1]), ("Weighted MLP", mlp_scores), ("Autoencoder", ae_scores)]:
        p, r, _ = precision_recall_curve(yte, s)
        plt.plot(r, p, label=name)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (test)"); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "pr_curve.png"), dpi=130)


if __name__ == "__main__":
    main()
