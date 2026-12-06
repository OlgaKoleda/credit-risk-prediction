"""Train the final credit risk model on all borrowers and save it for the app.

    python train.py              # train and save to models/credit_model.joblib
    python train.py --check      # first measure ROC AUC with 5-fold cross-validation (about a minute)
"""

import argparse
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.features import TARGET, load
from src.model import CreditRiskModel, build_model

MODEL_PATH = Path("models/credit_model.joblib")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--check", action="store_true", help="cross-validate before training")
args = parser.parse_args()

df = load("data/cs-training.csv")
y = df[TARGET].to_numpy()

if args.check:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(build_model(), df, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"Cross-validated ROC AUC: {scores.mean():.4f} (folds: {', '.join(f'{s:.4f}' for s in scores)})")

model = CreditRiskModel.train(df, y)
MODEL_PATH.parent.mkdir(exist_ok=True)
model.save(MODEL_PATH)
print(f"Trained on {len(df):,} borrowers, saved to {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
