MEDIAN_INCOME = 5400.0  # filled in below, from the notebook

UTILIZATION_CAP = 2
DEBT_RATIO_CAP = 5


def clean_input(record: dict, median_income: float) -> dict:
    """Apply the same cleaning rules used during training to one raw applicant record."""
    cleaned = dict(record)

    income = cleaned.get("MonthlyIncome")
    cleaned["income_missing"] = 1 if income is None else 0
    cleaned["MonthlyIncome"] = median_income if income is None else income

    if cleaned.get("NumberOfDependents") is None:
        cleaned["NumberOfDependents"] = 0

    cleaned["RevolvingUtilizationOfUnsecuredLines"] = min(
        cleaned["RevolvingUtilizationOfUnsecuredLines"], UTILIZATION_CAP
    )
    cleaned["DebtRatio"] = min(cleaned["DebtRatio"], DEBT_RATIO_CAP)

    return cleaned