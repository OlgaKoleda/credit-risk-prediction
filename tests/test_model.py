"""Tests for the saved model and its use for one applicant (src/model.py).

Training on all 150,000 borrowers takes about 10 seconds; here a sample of 30,000 is enough to check behaviour.
The tests are skipped if the Kaggle data has not been downloaded.
"""

from pathlib import Path

import numpy as np
import pytest

from src.features import TARGET, load
from src.model import INPUTS, THRESHOLD, CreditRiskModel, validate

DATA = Path(__file__).parents[1] / "data" / "cs-training.csv"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="Kaggle data not downloaded")

SAFE = {"RevolvingUtilizationOfUnsecuredLines": 0.1, "age": 55, "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.3, "MonthlyIncome": 6000, "NumberOfOpenCreditLinesAndLoans": 8, "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1, "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1}
RISKY = {**SAFE, "RevolvingUtilizationOfUnsecuredLines": 0.95, "age": 28, "NumberOfTime30-59DaysPastDueNotWorse": 2,
         "NumberOfTime60-89DaysPastDueNotWorse": 1, "NumberOfTimes90DaysLate": 1}


@pytest.fixture(scope="module")
def model():
    sample = load(DATA).sample(30_000, random_state=0)
    return CreditRiskModel.train(sample, sample[TARGET].to_numpy())


@pytest.fixture(scope="module")
def saved_and_loaded(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    model.save(path)
    return CreditRiskModel.load(path)


def test_probability_is_between_0_and_1(model):
    assert 0 <= model.assess(SAFE).probability <= 1


def test_risky_applicant_scores_higher_than_safe_one(model):
    assert model.assess(RISKY).probability > model.assess(SAFE).probability


def test_decision_follows_the_threshold(model):
    for applicant in (SAFE, RISKY):
        result = model.assess(applicant)
        assert result.approved == (result.probability < THRESHOLD)


def test_safe_applicant_is_approved_and_risky_one_rejected(model):
    assert model.assess(SAFE).approved
    assert not model.assess(RISKY).approved


def test_rejection_comes_with_reasons_about_late_payments_or_credit_use(model):
    reasons = model.assess(RISKY).reasons
    assert 1 <= len(reasons) <= 3
    assert any("late" in r or "credit" in r for r in reasons)


def test_more_late_payments_never_lower_the_risk(model):
    risks = [model.assess({**SAFE, "NumberOfTimes90DaysLate": n}).probability for n in range(4)]
    assert risks == sorted(risks)


def test_missing_income_and_dependents_are_allowed(model):
    result = model.assess({**SAFE, "MonthlyIncome": None, "NumberOfDependents": None})
    assert 0 <= result.probability <= 1


def test_saved_model_gives_the_same_answer(model, saved_and_loaded):
    assert saved_and_loaded.assess(RISKY).probability == pytest.approx(model.assess(RISKY).probability)
    assert saved_and_loaded.threshold == model.threshold


def test_valid_applicant_keeps_the_column_order():
    assert list(validate(SAFE).columns) == list(INPUTS)


@pytest.mark.parametrize("change, message", [
    ({"age": 12}, "age must be at least 18"),
    ({"RevolvingUtilizationOfUnsecuredLines": -1}, "at least 0"),
    ({"DebtRatio": "a lot"}, "must be a number"),
    ({"favourite_colour": "blue"}, "unknown fields"),
])
def test_invalid_input_is_rejected_with_a_clear_message(change, message):
    with pytest.raises(ValueError, match=message):
        validate({**SAFE, **change})


def test_every_missing_required_field_is_listed():
    with pytest.raises(ValueError) as error:
        validate({"age": 40})
    text = str(error.value)
    assert "DebtRatio is required" in text and "NumberOfTimes90DaysLate is required" in text
    assert "MonthlyIncome" not in text   # optional


def test_nan_counts_as_missing_for_optional_fields():
    assert np.isnan(validate({**SAFE, "MonthlyIncome": float("nan")}).loc[0, "MonthlyIncome"])
