"""Credit risk check: enter an applicant, get the risk, the decision and the reasons.

    python train.py             # once, to create models/credit_model.joblib
    streamlit run app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from src.model import READABLE, CreditRiskModel

MODEL_PATH = Path(__file__).parent / "models" / "credit_model.joblib"

EXAMPLES = {
    "Safe": dict(age=58, income=7500, income_known=True, debt=2200, utilisation=12, late_30=0, late_60=0,
                          late_90=0, open_lines=9, real_estate=1, dependents=1, dependents_known=True),
    "Borderline": dict(age=38, income=4200, income_known=True, debt=1900, utilisation=72, late_30=1, late_60=0,
                       late_90=0, open_lines=6, real_estate=0, dependents=2, dependents_known=True),
    "Risky": dict(age=27, income=2600, income_known=True, debt=1500, utilisation=97, late_30=2, late_60=1,
                           late_90=1, open_lines=3, real_estate=0, dependents=0, dependents_known=True),
}

st.set_page_config(page_title="Credit Risk Check", page_icon="📊", layout="wide")


@st.cache_resource
def load_model():
    return CreditRiskModel.load(MODEL_PATH)


def use_example(name):
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value


if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python train.py` in the project folder first, then reload this page.")
    st.stop()

model = load_model()
if "age" not in st.session_state:
    use_example("Borderline")

st.title("Credit risk check")
st.caption("A learning project on the Kaggle *Give Me Some Credit* data. Not a real lending decision.")

form, result = st.columns([1, 1.3], gap="large")

with form:
    st.subheader("Applicant")
    buttons = st.columns(len(EXAMPLES))
    for column, name in zip(buttons, EXAMPLES):
        column.button(name, on_click=use_example, args=(name,), use_container_width=True)

    st.number_input("Age", min_value=18, max_value=110, step=1, key="age")

    st.markdown("**Income and debt**")
    st.checkbox("Income provided", key="income_known")
    st.number_input("Monthly income ($)", min_value=0, step=100, key="income",
                    disabled=not st.session_state.income_known)
    st.number_input("Monthly debt payments ($)", min_value=0, step=50, key="debt",
                    help="Loan, card and mortgage payments per month. The model uses debt divided by income.")
    st.slider("Credit card use (% of the limit)", 0, 150, key="utilisation",
              help="Balance on credit cards and personal lines of credit, divided by their limits.")

    st.markdown("**Late payments in the last two years**")
    late = st.columns(3)
    late[0].number_input("30-59 days", min_value=0, max_value=20, step=1, key="late_30")
    late[1].number_input("60-89 days", min_value=0, max_value=20, step=1, key="late_60")
    late[2].number_input("90+ days", min_value=0, max_value=20, step=1, key="late_90")

    st.markdown("**Other**")
    other = st.columns(2)
    other[0].number_input("Open credit lines and loans", min_value=0, max_value=60, step=1, key="open_lines")
    other[1].number_input("Real estate loans", min_value=0, max_value=20, step=1, key="real_estate")
    st.checkbox("Number of dependents provided", key="dependents_known")
    st.number_input("Dependents", min_value=0, max_value=20, step=1, key="dependents",
                    disabled=not st.session_state.dependents_known)

s = st.session_state
income = s.income if s.income_known else None
applicant = {
    "RevolvingUtilizationOfUnsecuredLines": s.utilisation / 100,
    "age": s.age,
    "NumberOfTime30-59DaysPastDueNotWorse": s.late_30,
    # As in the original data: a ratio when the income is known, the monthly amount itself when it is not
    "DebtRatio": s.debt / income if income else s.debt,
    "MonthlyIncome": income,
    "NumberOfOpenCreditLinesAndLoans": s.open_lines,
    "NumberOfTimes90DaysLate": s.late_90,
    "NumberRealEstateLoansOrLines": s.real_estate,
    "NumberOfTime60-89DaysPastDueNotWorse": s.late_60,
    "NumberOfDependents": s.dependents if s.dependents_known else None,
}

with result:
    st.subheader("Assessment")
    try:
        assessment = model.assess(applicant)
    except ValueError as problem:
        st.error(f"Please check the input: {problem}")
        st.stop()

    risk, average = st.columns(2)
    risk.metric("Risk", f"{assessment.probability:.1%}",
                help="Chance of serious financial trouble within two years: out of 100 applicants like this one, "
                     "about this many got into trouble.")
    average.metric("Average applicant", f"{model.info.get('default_rate', 0.067):.1%}")

    if assessment.approved:
        st.success(f"**Approved.** The risk is below the {model.threshold:.0%} threshold.")
    else:
        st.error(f"**Rejected.** The risk is above the {model.threshold:.0%} threshold.")

    if assessment.reasons:
        label = "Main reasons for the rejection" if not assessment.approved else "What raised the risk most"
        st.markdown(f"**{label}:**")
        for reason in assessment.reasons:
            st.markdown(f"- {reason[0].upper() + reason[1:]}")
    else:
        st.markdown("Nothing in this application raises the risk noticeably.")

    st.markdown("**What pushed the risk up or down**")
    top = assessment.pushes.reindex(assessment.pushes.abs().sort_values(ascending=False).index)[:8][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    fig.patch.set_alpha(0)              # transparent, so the chart fits both light and dark mode
    ax.set_facecolor("none")
    ax.barh([READABLE[f] for f in top.index], top.values, color=["#d6604d" if v > 0 else "#4393c3" for v in top])
    ax.axvline(0, color="grey", linewidth=1)
    ax.set_xlabel("← lowers the risk          raises the risk →", color="grey")
    ax.tick_params(colors="grey")
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(side == "bottom")
    ax.spines["bottom"].set_color("grey")
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("SHAP values of the XGBoost half of the model, on the log-odds scale (notebook 05).")

    with st.expander("About the model"):
        st.markdown(f"""
- **Model:** average of tuned gradient boosting and XGBoost (notebook 03), cross-validated ROC AUC about 0.866.
- **Trained on:** {model.info.get('rows', 0):,} borrowers, {model.info.get('trained_on', 'unknown date')}.
- **Threshold:** {model.threshold:.0%}, the cheapest cut-off if a missed defaulter costs five times as much as a
  wrongly rejected good borrower (notebook 02).
- **Fairness:** the model uses age. Notebook 05 shows what that means for younger applicants.
""")
