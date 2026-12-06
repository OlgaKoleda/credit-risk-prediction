"""The final credit risk model as one object: build it, train it, save it, load it, and assess an applicant."""

from dataclasses import dataclass
from datetime import date

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from src.features import CreditFeatures

THRESHOLD = 0.17   # reject above this risk (notebook 02: cheapest with illustrative costs)

# The columns of the Kaggle file, in order, with plain-language names and allowed values
INPUTS = {
    "RevolvingUtilizationOfUnsecuredLines": dict(label="Credit utilisation (1 = 100% of the limit)", min=0.0, max=None),
    "age": dict(label="Age", min=18, max=120),
    "NumberOfTime30-59DaysPastDueNotWorse": dict(label="Times 30-59 days late (last 2 years)", min=0, max=None),
    "DebtRatio": dict(label="Debt ratio (monthly debt / income)", min=0.0, max=None),
    "MonthlyIncome": dict(label="Monthly income", min=0.0, max=None, optional=True),
    "NumberOfOpenCreditLinesAndLoans": dict(label="Open credit lines and loans", min=0, max=None),
    "NumberOfTimes90DaysLate": dict(label="Times 90+ days late", min=0, max=None),
    "NumberRealEstateLoansOrLines": dict(label="Real estate loans", min=0, max=None),
    "NumberOfTime60-89DaysPastDueNotWorse": dict(label="Times 60-89 days late (last 2 years)", min=0, max=None),
    "NumberOfDependents": dict(label="Dependents", min=0, max=None, optional=True),
}

READABLE = {
    "RevolvingUtilizationOfUnsecuredLines": "high use of available credit",
    "TimesLate": "late payments in the last two years",
    "NumberOfTimes90DaysLate": "payments 90 days or more late",
    "NumberOfTime60-89DaysPastDueNotWorse": "payments 60-89 days late",
    "NumberOfTime30-59DaysPastDueNotWorse": "payments 30-59 days late",
    "age": "age",
    "NumberOfOpenCreditLinesAndLoans": "number of open credit lines",
    "DebtRatio": "high debt compared with income",
    "MonthlyIncome": "income",
    "NumberRealEstateLoansOrLines": "number of real estate loans",
    "NumberOfDependents": "number of dependents",
    "MonthlyDebtWhenIncomeUnknown": "monthly debt (income unknown)",
    "NoCreditHistoryCode": "no credit history on file",
    "IncomeMissing": "income not provided",
}


def build_model():
    """The blend from notebook 03: tuned gradient boosting and XGBoost, each after the cleaning, averaged.

    VotingClassifier with voting="soft" averages the two models' probabilities, exactly like the notebook blend,
    but as one scikit-learn object that can be fitted, saved and loaded in one piece.
    """
    hgb = HistGradientBoostingClassifier(learning_rate=0.02, max_iter=800, max_leaf_nodes=31, min_samples_leaf=20,
                                         l2_regularization=1, random_state=42)
    xgb = XGBClassifier(learning_rate=0.05, n_estimators=300, max_depth=4, min_child_weight=1, subsample=0.8,
                        colsample_bytree=0.8, eval_metric="auc", tree_method="hist", n_jobs=1, random_state=42)
    return VotingClassifier([("hgb", make_pipeline(CreditFeatures(), hgb)),
                             ("xgb", make_pipeline(CreditFeatures(), xgb))], voting="soft")


def validate(applicant):
    """Check one applicant (a dict) and return it as a one-row DataFrame in the order the model expects.

    Raises ValueError listing every problem, so a form or an API can show them all at once.
    """
    problems = []
    unknown = set(applicant) - set(INPUTS)
    if unknown:
        problems.append(f"unknown fields: {', '.join(sorted(unknown))}")
    row = {}
    for name, rule in INPUTS.items():
        value = applicant.get(name)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            if rule.get("optional"):
                row[name] = np.nan
                continue
            problems.append(f"{name} is required")
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            problems.append(f"{name} must be a number, got {value!r}")
            continue
        if rule["min"] is not None and value < rule["min"]:
            problems.append(f"{name} must be at least {rule['min']}, got {value:g}")
        if rule["max"] is not None and value > rule["max"]:
            problems.append(f"{name} must be at most {rule['max']}, got {value:g}")
        row[name] = value
    if problems:
        raise ValueError("; ".join(problems))
    return pd.DataFrame([row], columns=list(INPUTS))


@dataclass
class Assessment:
    probability: float          # predicted chance of serious trouble within two years
    approved: bool
    reasons: list               # plain-language reasons pushing the risk up, strongest first
    pushes: pd.Series           # SHAP value of every feature (log-odds; positive = riskier)


class CreditRiskModel:
    """A trained model plus everything needed to use it: threshold, explainer and training information."""

    def __init__(self, model, info=None, threshold=THRESHOLD):
        self.model = model
        self.info = info or {}
        self.threshold = threshold
        xgb_pipeline = model.named_estimators_["xgb"]
        self._clean = xgb_pipeline[0]
        # Reasons come from SHAP on the XGBoost half of the blend, as in notebook 05
        self._explainer = shap.TreeExplainer(xgb_pipeline[-1])

    @classmethod
    def train(cls, data, target):
        model = build_model().fit(data, target)
        info = {"trained_on": date.today().isoformat(), "rows": len(data), "default_rate": float(np.mean(target))}
        return cls(model, info)

    def save(self, path):
        joblib.dump({"model": self.model, "info": self.info, "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path):
        saved = joblib.load(path)
        return cls(saved["model"], saved["info"], saved["threshold"])

    def predict_proba(self, data):
        return self.model.predict_proba(data)[:, 1]

    def assess(self, applicant, n_reasons=3, min_push=0.1):
        """Risk, decision and reasons for one applicant. Only clear upward pushes (above `min_push`
        on the log-odds scale) count as reasons, so a safe applicant is not given trivial ones."""
        row = validate(applicant)
        probability = float(self.predict_proba(row)[0])
        cleaned = self._clean.transform(row)
        pushes = pd.Series(self._explainer(cleaned)[0].values, index=cleaned.columns).sort_values(ascending=False)
        reasons = [READABLE[f] for f in pushes.index[:n_reasons] if pushes[f] > min_push]
        return Assessment(probability, probability < self.threshold, reasons, pushes)
