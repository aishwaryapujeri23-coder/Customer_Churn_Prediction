"""Rule-based retention suggestions (decision support only - no outcome is guaranteed)."""
from __future__ import annotations

import pandas as pd

HIGH_MONTHLY_CHARGES = 80.0   # operational cut-off, adjustable
SHORT_TENURE_MONTHS = 12


def retention_suggestions(customer: dict | pd.Series) -> list[str]:
    """Return possible follow-up actions based on the customer's characteristics."""
    c = dict(customer)
    tips: list[str] = []
    if c.get("Contract") == "Month-to-month":
        tips.append("Month-to-month contract: consider reviewing suitable longer-term plan options with the customer.")
    if c.get("InternetService") != "No" and c.get("TechSupport") == "No":
        tips.append("No technical support subscribed: consider reviewing available technical support options.")
    if c.get("InternetService") != "No" and c.get("OnlineSecurity") == "No":
        tips.append("No online security add-on: consider explaining security options included in suitable plans.")
    if float(c.get("MonthlyCharges", 0)) >= HIGH_MONTHLY_CHARGES:
        tips.append("High monthly charges: consider evaluating whether a more suitable plan exists for the customer's usage.")
    if int(c.get("tenure", 0)) <= SHORT_TENURE_MONTHS:
        tips.append("Short tenure: consider an onboarding follow-up to check satisfaction early.")
    if c.get("PaymentMethod") == "Electronic check":
        tips.append("Pays by electronic check: consider offering convenient automatic payment options.")
    if not tips:
        tips.append("No specific rule triggered: continue standard customer care.")
    return tips
