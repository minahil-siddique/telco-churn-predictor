# Customer Churn Predictor

Predicts which telecom customers are about to cancel, explains why for each one, and ranks a whole customer list so a retention team knows who to call first.

**Live demo:** [https://minahil-siddique-telco-churn-predictor-app-ai5riu.streamlit.app](https://minahil-siddique-telco-churn-predictor-app-ai5riu.streamlit.app) · **Stack:** Python, pandas, scikit-learn, XGBoost, TensorFlow/Keras, SHAP, Streamlit

![App: churn probability, reasons and suggested actions for one customer](docs/app_prediction.jpg)

## The business problem

Winning a new customer costs far more than keeping one. In this dataset **26.5% of customers left**. If the company can spot them early, it can act: a contract offer, a support call, a better plan. The goal is a model that finds as many future churners as possible without flooding the team with false alarms, and that says *why* each customer is at risk.

**Data:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 19 features (contract, services, billing, tenure, demographics).

## Results in one table

| What | Result |
|---|---|
| Final model | XGBoost, tuned with 5-fold Grid Search |
| ROC-AUC on held-out test set | **0.847** |
| Churners caught (recall) | **73%** (274 of 374 in the test set) |
| Precision of a "high risk" flag | 57% |
| Calling only the riskiest 20% of customers reaches | **51% of all churners** |
| Calling the riskiest 40% reaches | 79% of all churners |

The decision threshold is 0.35, not the default 0.5. It was chosen on cross-validated training predictions (never the test set) to maximise F1. At 0.5 the same model only catches 53% of churners: for churn, missing a leaving customer usually costs more than one extra retention call.

## Key findings

| | |
|---|---|
| ![](reports/figures/02_churn_by_contract.png) | ![](reports/figures/03_tenure_by_churn.png) |
| **Contract is the biggest lever.** Month-to-month customers churn at 43%, one-year at 11%, two-year at 3%. | **The first year is the danger zone.** 47% churn in the first 12 months against 17% after. |
| ![](reports/figures/06_churn_by_payment.png) | ![](reports/figures/05_churn_by_internet.png) |
| **Electronic check payers churn at 45%**, three times the rate of automatic payers. | **Fiber optic customers churn at 42%** despite being the premium service: worth checking price and quality. |

Churners also pay more: a median of $79.65 a month against $64.43 for those who stay.

## What drives each prediction

![SHAP summary](reports/figures/09_shap_summary.png)

SHAP values show how much each feature pushes a customer towards leaving (right) or staying (left). Short tenure, month-to-month contracts, fiber internet, and no online security or tech support push hardest towards churn. A two-year contract is the strongest sign a customer will stay.

The app shows the same breakdown for every single customer, with a matching retention action (for example: month-to-month → offer a contract discount).

## Model comparison

All models use the same preprocessing pipeline (scaling, one-hot encoding, one engineered feature: number of services). CV = 5-fold cross-validation on the training set; the other columns are on the 20% held-out test set at a 0.5 threshold, before tuning.

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|:--|--:|--:|--:|--:|--:|--:|
| Logistic Regression (baseline) | 0.846 | 0.806 | 0.658 | 0.561 | 0.606 | 0.842 |
| K-NN | 0.831 | 0.784 | 0.596 | 0.583 | 0.589 | 0.826 |
| Kernel SVM | 0.799 | 0.794 | 0.669 | 0.444 | 0.534 | 0.795 |
| Random Forest | 0.844 | 0.798 | 0.661 | 0.489 | 0.562 | 0.841 |
| XGBoost | 0.846 | 0.807 | 0.673 | 0.529 | 0.593 | 0.845 |
| ANN, 2 hidden layers | n/a | 0.798 | 0.653 | 0.508 | 0.571 | 0.842 |

![ROC curves](reports/figures/07_roc_curves.png)

**Honest notes**

- **Accuracy is misleading here.** A model that predicts "stays" for everyone scores 73.5% accuracy and catches zero churners. That's why the comparison leads with ROC-AUC, recall and F1.
- **The neural network did not win.** It reached 0.842 ROC-AUC, in line with the others but below tuned XGBoost. On a small tabular dataset (7k rows) that's expected: gradient-boosted trees are usually the stronger choice. [Training curves](reports/figures/08_ann_training.png).
- **Logistic Regression is nearly as good.** Tuned XGBoost scores 0.851 CV ROC-AUC against 0.846 for Logistic Regression. XGBoost was kept for the small gain and because it captures interactions (like tenure × contract), but a simpler model would be a fair choice if a client needs one they can audit line by line.

## The app

`app.py` is a Streamlit app with three tabs:

1. **One customer:** enter details, get the churn probability, a risk level, the top reasons and suggested retention actions.
2. **Score a customer list:** upload a CSV, get every customer ranked by churn risk, download the result. A sample CSV is included.
3. **How the model works:** the key charts.

## Run it yourself

```bash
git clone https://github.com/minahil-siddique/telco-churn-predictor.git
cd telco-churn-predictor
python -m venv .venv
.venv\Scripts\activate          # on Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt  # just the app
streamlit run app.py

pip install -r requirements-train.txt  # to retrain everything
python train.py                  # downloads the data, writes figures, metrics and the model
```

## Project structure

```
app.py                    Streamlit app
train.py                  EDA, model comparison, ANN, tuning, threshold, SHAP, saving
churn/data.py             loading, cleaning, feature lists, engineered features
churn/model.py            the sklearn pipeline and per-customer explanations
models/                   final pipeline + metadata (threshold, options, test scores)
reports/figures/          all charts
reports/metrics.json      every number in this README
data/sample_customers.csv 50 customers to try the batch upload
notebooks/                my first version of this project
```

## What I'd do next with a real client

- Add the cost of a retention offer and the value of a saved customer, then pick the threshold that maximises money saved instead of F1.
- Retrain monthly and track whether accuracy drifts.
- Feed the ranked list straight into the CRM the team already uses.

---

Built by **Minahil Siddique**, machine learning engineer. Need a churn model, a forecast or a prediction tool on your own data? [Connect on LinkedIn](https://www.linkedin.com/in/minahil-siddique-a9529a24b).
