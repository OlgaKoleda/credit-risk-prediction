"""Run the Streamlit app without a browser (Streamlit's AppTest) and click through the examples."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "credit_model.joblib").exists(),
                                reason="no trained model; run python train.py")


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def risk(app):
    return float(app.metric[0].value.rstrip("%"))


def test_app_starts_without_errors(app):
    assert not app.exception
    assert app.metric[0].label == "Risk"


def test_examples_go_from_approved_to_rejected(app):
    results = {}
    for button in app.button:
        button.click().run()
        results[button.label] = (risk(app), bool(app.success), bool(app.error))
    assert results["Safe"][0] < results["Borderline"][0] < results["Risky"][0]
    assert results["Safe"][1] and results["Risky"][2]


def test_missing_income_still_gives_an_assessment(app):
    app.checkbox(key="income_known").uncheck().run()
    assert not app.exception
    assert 0 <= risk(app) <= 100
