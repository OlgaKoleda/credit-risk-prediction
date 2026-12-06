"""Tests for the cleaning decisions from notebook 01 (src/features.py)."""

import numpy as np
import pandas as pd
import pytest

from src.features import CreditFeatures, LATE_COLUMNS


def applicant(**changes):
    row = {"Id": 1, "SeriousDlqin2yrs": 0, "RevolvingUtilizationOfUnsecuredLines": 0.3, "age": 45,
           "NumberOfTime30-59DaysPastDueNotWorse": 1, "DebtRatio": 0.4, "MonthlyIncome": 5000.0,
           "NumberOfOpenCreditLinesAndLoans": 6, "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1,
           "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 2.0}
    row.update(changes)
    return pd.DataFrame([row])


def clean(**changes):
    return CreditFeatures().fit_transform(applicant(**changes)).iloc[0]


def test_id_and_target_are_dropped():
    assert {"Id", "SeriousDlqin2yrs"}.isdisjoint(CreditFeatures().fit_transform(applicant()).columns)


@pytest.mark.parametrize("code", [96, 98])
def test_special_codes_become_a_flag_not_a_count(code):
    row = clean(**{column: code for column in LATE_COLUMNS})
    assert row["NoCreditHistoryCode"] == 1
    assert (row[LATE_COLUMNS] == 0).all()
    assert row["TimesLate"] == 0


def test_times_late_adds_up_the_three_columns():
    row = clean(**{"NumberOfTime30-59DaysPastDueNotWorse": 2, "NumberOfTime60-89DaysPastDueNotWorse": 1,
                   "NumberOfTimes90DaysLate": 3})
    assert row["TimesLate"] == 6
    assert row["NoCreditHistoryCode"] == 0


def test_debt_ratio_is_a_ratio_when_income_is_known():
    row = clean(DebtRatio=0.4, MonthlyIncome=5000.0)
    assert row["DebtRatio"] == 0.4
    assert row["MonthlyDebtWhenIncomeUnknown"] == 0
    assert row["IncomeMissing"] == 0


def test_debt_ratio_is_a_dollar_amount_when_income_is_missing():
    row = clean(DebtRatio=1850.0, MonthlyIncome=np.nan)
    assert np.isnan(row["DebtRatio"])
    assert row["MonthlyDebtWhenIncomeUnknown"] == 1850.0
    assert row["IncomeMissing"] == 1


def test_extreme_utilisation_is_capped_at_10():
    assert clean(RevolvingUtilizationOfUnsecuredLines=50708.0)["RevolvingUtilizationOfUnsecuredLines"] == 10


def test_impossible_age_is_raised_to_18():
    assert clean(age=0)["age"] == 18


def test_input_is_not_changed():
    data = applicant(NumberOfTimes90DaysLate=98)
    CreditFeatures().fit_transform(data)
    assert data.loc[0, "NumberOfTimes90DaysLate"] == 98
