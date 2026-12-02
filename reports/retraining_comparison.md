# Retraining comparison

All new thresholds were selected by maximizing F1 on repeated out-of-fold training probabilities. The old report used one 0.5 threshold. PR-AUC and ROC-AUC are threshold-independent; precision, recall, F1, and accuracy are not directly like-for-like when thresholds differ.

- Previous best test PR-AUC: XGBoost (0.6677).
- New best test PR-AUC: XGBoost (0.6556).
- Test labels were used only for this final comparison and reporting.

| Model | Old test PR-AUC | New test PR-AUC | Change | Old ROC-AUC | New ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6362 | 0.6358 | -0.0003 | 0.8421 | 0.8420 |
| Decision Tree | 0.6299 | 0.6299 | +0.0000 | 0.8265 | 0.8265 |
| Random Forest | 0.6512 | 0.6555 | +0.0043 | 0.8448 | 0.8440 |
| XGBoost | 0.6677 | 0.6556 | -0.0121 | 0.8478 | 0.8477 |
