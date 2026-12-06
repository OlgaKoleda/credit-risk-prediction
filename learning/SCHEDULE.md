# Data Science Learning Schedule

Goal: learn new data science topics and do not forget old ones.
Rhythm: **max 1 hour per session**, mostly on weekends. The next date is set at the end of each session.

## One session = 60 minutes

| Minutes | Part | What |
|---|---|---|
| 0–10 | Review quiz | 5 questions from earlier sessions (answer without notes) |
| 10–45 | New topic | Short theory, then code on the credit risk data |
| 45–55 | Notes | Write 5–10 lines in your own words in `notes/session-XX.md` + 3 flashcards |
| 55–60 | Plan | Write the next learning date in the log below |

If the time is over, stop. Unfinished parts move to the next session.

## Sessions

Two data sets: **CR** = credit risk (Give Me Some Credit, this repo), **HC** = Home Credit Default Risk (repo `home-credit-default-risk`, 7 tables). Sessions on HC need the Kaggle data downloaded first (see that repo's `data/README.md`).

Every 4th session is a **review session**: no new topic, only quiz + small project with the last 3 topics.

| # | Topic | Practice |
|---|---|---|
| 1 | Confidence intervals and bootstrap | Bootstrap a 95% interval for the model AUC |
| 2 | Hypothesis tests (t-test, chi-square, p-value) | Is default rate different between two groups? |
| 3 | Metrics: AUC/Gini, KS, precision/recall | Compute all metrics by hand and with sklearn |
| 4 | **Review 1** | Quiz on 1–3, compare two models with bootstrap CI |
| 5 | Calibration and Brier score | Calibration plot; Platt vs. isotonic |
| 6 | Gradient boosting settings (LightGBM) | **HC:** first LightGBM on the main application table; learning rate, depth, early stopping |
| 7 | Hyperparameter tuning with Optuna | **HC:** tune LightGBM in 20 trials |
| 8 | **Review 2** | **HC:** tuned + calibrated model vs. the session 6 model |
| 9 | SHAP: global explanation | Top features, summary plot |
| 10 | SHAP: local explanation, PDP/ICE | Explain one rejected applicant |
| 11 | Imbalanced data and threshold choice | Choose a cutoff by profit / cost |
| 12 | **Review 3** | Short "model report" for a business reader |
| 13 | Data leakage and out-of-time validation | Split by time, compare with random split |
| 14 | Data drift: PSI, KS, feature drift | Drift check between two periods |
| 15 | Fairness in credit scoring | Approval rate by group, disparate impact |
| 16 | **Review 4** | Monitoring + fairness mini report |
| 17 | A/B tests and sample size | Plan a test for a new credit policy |
| 18 | Causal inference basics | Correlation vs. cause; simple uplift idea |
| 19 | SQL with DuckDB | **HC:** join the credit bureau table and build features per applicant in SQL |
| 20 | **Review 5** | Quiz on 17–19 + **HC:** features from previous applications in SQL; do they help the model? |
| 21 | Polars basics | **HC:** the same bureau features in Polars, compare speed with pandas and DuckDB |
| 22 | MLflow experiment tracking | **HC:** log 3 model runs (main table only, + bureau, + previous applications) |
| 23 | Docker basics for the Streamlit app | Build and run the app in a container |
| 24 | **Big review** | Quiz on all topics, choose next cycle topics |

## Log

Fill in after each session. "Next date" is the plan for the next session.

| # | Date | Done? | Notes / open points | Next date |
|---|---|---|---|---|
| 1 | 13.12.2026 | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| 6 | | | | |
| 7 | | | | |
| 8 | | | | |
| 9 | | | | |
| 10 | | | | |
| 11 | | | | |
| 12 | | | | |
| 13 | | | | |
| 14 | | | | |
| 15 | | | | |
| 16 | | | | |
| 17 | | | | |
| 18 | | | | |
| 19 | | | | |
| 20 | | | | |
| 21 | | | | |
| 22 | | | | |
| 23 | | | | |
| 24 | | | | |

## How to start a session with Claude

Write: **"Start session N"**. Claude will give the quiz, explain the topic, give the exercise, check your work, and update this log.
