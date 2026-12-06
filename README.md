# Credit Risk Prediction

Predicting which borrowers will get into serious financial trouble within two years, and turning the risk score into a lending decision, using the [Kaggle "Give Me Some Credit" competition](https://www.kaggle.com/c/GiveMeSomeCredit) (150,000 borrowers).

> A gradient boosting blend reaches **ROC AUC 0.866** (Kaggle private score 0.869, within about 0.001 of the competition's winners), with well-calibrated probabilities, plain-language reasons for every decision, and an analysis of how the model treats different age groups.

![Model comparison](images/model_comparison.png)

The final model also runs as a small [web app](#the-app) that explains every decision.

## Notebooks

| Notebook | What it covers |
|---|---|
| [01_exploration](notebooks/01_exploration.ipynb) | A rare target (6.7%), sanity checks for copies, special codes, outliers, a column with two meanings, what predicts trouble |
| [02_first_model](notebooks/02_first_model.ipynb) | Baselines, logistic regression vs. gradient boosting, the effect of cleaning, choosing a decision threshold from the costs of mistakes, first Kaggle submission |
| [03_tuning_and_blending](notebooks/03_tuning_and_blending.ipynb) | Tuning, XGBoost, blending, and a fold-by-fold check of whether tiny gains are real |
| [04_calibration](notebooks/04_calibration.ipynb) | Are the risk scores real probabilities? How class weights break them, how to repair them, planning for losses |
| [05_explanation_and_fairness](notebooks/05_explanation_and_fairness.ipynb) | SHAP, reasons for a rejection, how the model treats age groups, what happens without age |
| [06_scorecard](notebooks/06_scorecard.ipynb) | A classic bank scorecard: binning, Weight of Evidence, Information Value, points, score bands, and what simplicity costs |
| [07_stability_and_monitoring](notebooks/07_stability_and_monitoring.ipynb) | Population Stability Index, six simulated problems after launch (new applicant mix, broken data feeds, a recession), a monthly monitoring report |

## Key findings so far

- **Past behaviour predicts future behaviour.** Borrowers never late in the last two years default at 2.8%; those late at least once at 22%.
- **The data has traps.** Late-payment counts of 96 and 98 are codes, not counts. Credit utilisation reaches 50,708 times the limit. `DebtRatio` is a ratio when the income is known, but a dollar amount when it is missing.
- **Cleaning was worth 0.15 AUC for logistic regression** (0.70 → 0.855) and nothing for gradient boosting. Linear models need clean data; tree models mostly do not.

| Model (5-fold cross-validation) | ROC AUC |
|---|---|
| Rule: "late at least once" | 0.746 |
| Logistic regression, raw data | 0.698 |
| Logistic regression, cleaned + log | 0.855 |
| **Gradient boosting, cleaned** | **0.864** |

- **The threshold is a business decision.** With illustrative costs (a missed defaulter costs 5 times as much as a rejected good borrower), the cheapest rule is to reject applicants above 17% risk, not 50%. It catches 56% of defaulters instead of 18%, and cuts the cost of mistakes by about a quarter.

![Cost by threshold](images/threshold_cost.png)

| Kaggle submission | Model | CV ROC AUC | Public | Private |
|---|---|---|---|---|
| v1 | Gradient boosting, cleaned features | 0.8644 | 0.86024 | 0.86752 |
| v2 | Blend of tuned gradient boosting and XGBoost | 0.8664 | 0.86157 | **0.86896** |

## Tuning, calibration and fairness

**Tuning and blending add little.** Tuned XGBoost and a blend of two boosting models reach 0.8664 (from 0.8644). The gain is tiny but consistent: the blend is at least as good as the first model in all five folds. Adding logistic regression to the blend makes it worse.

**The probabilities are honest.** When the blend says 10% risk, about 10% default. A popular trick for rare events, `class_weight="balanced"`, leaves the AUC unchanged but makes the average predicted risk 32% instead of 6.7%. Used with the 17% rule, it would raise the cost of mistakes from $32 million to $82 million. Recalibration repairs it.

![Calibration](images/calibration_balanced.png)

**Every decision can be explained.** SHAP gives a rejected applicant the main reasons, for example: *late payments in the last two years; payments 90 days or more late; high use of available credit.*

**Age is a fairness trade-off.** The model's probabilities are accurate for every age group, but a good borrower aged 18–30 is about nine times as likely to be wrongly rejected as one over 70. Removing age costs little (AUC 0.866 → 0.863) but does not close the gap, and it makes the model overestimate older applicants' risk by up to about 30%. Choosing which kind of fairness matters is a decision for people, not for the model.

![Fairness by age](images/fairness_age.png)

## The classic scorecard

**A one-page model costs about 0.015 AUC.** Banks have long used scorecards: each applicant gets points per characteristic (for example *age 62–67: 79 points*), and the sum is the credit score. Built the standard way (monotonic bins, Weight of Evidence, Information Value, logistic regression, 600 points at odds of 50:1, 20 points to double the odds), a scorecard with 8 features and 37 point values reaches ROC AUC **0.852** (Gini 0.70), against 0.866 for the boosting blend. With the illustrative costs, that is about \$1.3–1.6 million more in mistakes per 150,000 applicants (about 5%).

- **Feature selection matters for the signs.** With all 12 columns, overlapping late-payment counts give one coefficient the wrong sign and another a huge weight. Dropping features with Information Value below 0.02 and the weaker of two overlapping columns costs only 0.0025 AUC.
- **Missing income is not a risk signal:** borrowers without reported income default at 5.6%, below the 6.7% average. A bin of its own shows it; filling in the median hides it.
- **Scores mean what they say:** 600+ points (42% of borrowers) default at 1%, below 480 at 60%. The 17% rule becomes "approve at 533 points or more".
- **Reasons come straight from the table** ("points below the maximum"), with no extra tool.

![Scorecard](images/scorecard_points.png)

## Stability and monitoring

**Each kind of check catches a different failure.** The data has no dates, so the model is built on 70% of the borrowers and six problems are simulated on the other 30%:

| Problem | Seen immediately? | Effect two years later |
|---|---|---|
| Younger applicants / more applicants near their limit | Feature shift flagged (CSI 0.16–0.17), score PSI stays green | None: the model's probabilities stay right |
| Bug: income in thousands | Feature CSI 6.6, but the blend's score PSI only 0.02 | Small: income is a weak feature |
| Bug: utilisation in percent | Everything red; rejections jump from 10% to 23% | Cost of mistakes ×3.3 for logistic regression, +32% for the blend |
| Bug: half of incomes missing | Feature CSI 0.72, scores barely move | None |
| Recession (more defaults, same data) | **Nothing**: every check green | Actual default rate 11.6% vs. 6.6% predicted; cost +56%; AUC unchanged |

- **Watch features, not just the score:** two of three data bugs were invisible in the blend's score PSI.
- **Trees break more gracefully:** they do not extrapolate impossible values; logistic regression does.
- **Concept drift is only visible in outcomes**, which take up to two years. Early lateness of new loans is the usual warning sign. Because the ranking stays right, recalibration fixes it.
- **The Kaggle test set is the same population** as the training data (PSI below 0.0005), which is why cross-validation predicted the Kaggle scores so well.

![Monitoring scenarios](images/stability_scenarios.png)

## The app

The final model also runs as a small web app: enter an applicant and get the risk, the decision at the 17% threshold, and the main reasons (from SHAP).

![Credit risk app: examples and what-if changes](images/app_demo.gif)

*From a borderline applicant to safe and risky examples, then a what-if: removing the late payments and lowering credit card use turns a rejection into an approval.*

Behind it, the notebooks' work is packaged as ordinary code:

- **One model object.** `src/model.py` builds the blend (tuned gradient boosting + XGBoost, each after the cleaning) as a single scikit-learn `VotingClassifier`, so it is trained, saved and loaded in one piece with `joblib`.
- **Input checks.** Every applicant is validated first (required fields, numbers, allowed ranges); income and dependents may be missing, as in the data.
- **Tests.** 27 `pytest` tests cover the cleaning rules from notebook 01 (the 96/98 codes, the two meanings of `DebtRatio`, the caps) and the model's behaviour: a riskier applicant always scores higher, more late payments never lower the risk, the decision follows the threshold, a saved and reloaded model gives the same answer, and bad input gets a clear message. Three more run the app itself without a browser (Streamlit's `AppTest`) and click through the examples.

## Project structure

```
├── app.py                 # Streamlit app
├── train.py               # trains the final model and saves it to models/
├── data/                  # Kaggle files (not committed – see below)
├── images/                # Charts saved by the notebooks
├── models/                # the trained model used by the app (re-create with train.py)
├── notebooks/             # Numbered notebooks, run in order
├── src/
│   ├── features.py        # CreditFeatures: the cleaning decisions from notebook 01
│   └── model.py           # the final model: build, train, save, load, assess one applicant
├── submissions/           # Kaggle prediction files
├── tests/                 # pytest tests, including the app
├── requirements.txt
└── README.md
```

## How to run

1. Download the competition files from [Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit/data) into the `data/` folder (`cs-training.csv`, `cs-test.csv`).
2. Create an environment and install the dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Notebooks: open `notebooks/` in VS Code or Jupyter and run them in order.
4. App: the trained model is included, so the app starts right away:
   ```bash
   streamlit run app.py
   ```
   To retrain it (about 15 seconds; add `--check` to cross-validate first), run `python train.py`. The model can only be loaded with the scikit-learn and XGBoost versions pinned in `requirements.txt`; retrain after changing them.
5. Tests:
   ```bash
   pytest
   ```

## Tools

Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · XGBoost · SHAP · Jupyter · Streamlit · pytest
