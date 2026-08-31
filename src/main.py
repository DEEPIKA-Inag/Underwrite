from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd
import joblib
import json
from pathlib import Path

from preprocessing import clean_input, MEDIAN_INCOME

app = FastAPI()

BASE_DIR = Path(__file__).parent
model = joblib.load(BASE_DIR / "model.joblib")
explainer = joblib.load(BASE_DIR / "explainer.joblib")

with open(BASE_DIR / "model_config.json") as f:
    config = json.load(f)

THRESHOLD = config["threshold"]

FEATURE_ORDER = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
    "income_missing",
]


class LoanApplication(BaseModel):
    revolving_utilization: float = Field(..., ge=0, description="Credit card/line balances divided by credit limits.")
    age: int = Field(..., ge=18)
    late_30_59_days_count: int = Field(..., ge=0, description="Times 30-59 days past due in the last 2 years.")
    debt_ratio: float = Field(..., ge=0)
    monthly_income: Optional[float] = Field(None, ge=0)
    open_credit_lines: int = Field(..., ge=0)
    late_90_days_count: int = Field(..., ge=0, description="Times 90+ days late.")
    real_estate_loans: int = Field(..., ge=0)
    late_60_89_days_count: int = Field(..., ge=0, description="Times 60-89 days past due.")
    dependents: Optional[int] = Field(None, ge=0)


@app.get("/health")
def health():
    return {"status": "underwrite backend is running"}


@app.post("/predict")
def predict(application: LoanApplication):
    raw = {
        "RevolvingUtilizationOfUnsecuredLines": application.revolving_utilization,
        "age": application.age,
        "NumberOfTime30-59DaysPastDueNotWorse": application.late_30_59_days_count,
        "DebtRatio": application.debt_ratio,
        "MonthlyIncome": application.monthly_income,
        "NumberOfOpenCreditLinesAndLoans": application.open_credit_lines,
        "NumberOfTimes90DaysLate": application.late_90_days_count,
        "NumberRealEstateLoansOrLines": application.real_estate_loans,
        "NumberOfTime60-89DaysPastDueNotWorse": application.late_60_89_days_count,
        "NumberOfDependents": application.dependents,
    }
    cleaned = clean_input(raw, median_income=MEDIAN_INCOME)

    row = pd.DataFrame([[cleaned[col] for col in FEATURE_ORDER]], columns=FEATURE_ORDER)

    probability = float(model.predict_proba(row)[0, 1])
    decision = "review" if probability >= THRESHOLD else "approve"

    shap_result = explainer(row)
    contributions = list(zip(FEATURE_ORDER, shap_result.values[0]))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    top_reasons = [
        {
            "feature": feat,
            "impact": "increased risk" if val > 0 else "decreased risk",
            "weight": round(float(val), 3),
        }
        for feat, val in contributions[:3]
    ]

    return {
        "probability_of_default": round(probability, 4),
        "threshold_used": THRESHOLD,
        "decision": decision,
        "top_reasons": top_reasons,
    }