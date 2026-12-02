# Customer Churn Prediction and Analysis System

End-to-end machine-learning project on the **IBM Telco Customer Churn** dataset (7,043 customers, 21 columns):
data validation, cleaning, EDA with statistical tests, feature engineering, **four** tuned classifiers
(Logistic Regression, Decision Tree, Random Forest, XGBoost), evaluation focused on recall and PR-AUC, SHAP
explainability, MySQL storage, a FastAPI backend and a six-page Streamlit dashboard. CPU-only; no paid services.

> **Scope.** This is *historical churn classification* on a snapshot dataset. The data has no timestamps, so the
> results are not validated forecasts of future churn, and SHAP/feature importance describe the model, not causes.

## Results

The fixed stratified split contains 5,634 training and 1,409 test rows (`random_state=42`).
Hyperparameter search uses 5-fold, 3-repeat stratified CV and average precision. Each deployment
threshold maximizes F1 on averaged repeated out-of-fold training probabilities. XGBoost early
stopping uses an inner validation subset of each training fold. Test labels are reserved for the
final metrics below and the historical comparison; they are not used for tuning, threshold choice,
or model selection.

| Model | OOF threshold | Train PR-AUC | CV PR-AUC (mean ± SD) | Test PR-AUC | Test ROC-AUC | Test precision | Test recall | Test F1 | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression *(selected)* | 0.3248 | 0.6719 | 0.6665 ± 0.0174 | 0.6358 | 0.8420 | 0.5437 | 0.7326 | 0.6241 | 0.7658 |
| Decision Tree | 0.2735 | 0.6922 | 0.6253 ± 0.0229 | 0.6299 | 0.8265 | 0.5335 | 0.7674 | 0.6294 | 0.7601 |
| Random Forest | 0.3349 | 0.7543 | 0.6658 ± 0.0219 | 0.6555 | 0.8440 | 0.5540 | 0.7406 | 0.6339 | 0.7729 |
| XGBoost | 0.3291 | 0.7066 | 0.6710 ± 0.0208 | 0.6556 | 0.8477 | 0.5516 | 0.7433 | 0.6333 | 0.7715 |

Logistic Regression was selected using training-only CV: it was within 0.005 of the top CV
PR-AUC and had the highest CV recall among those candidates. No model was flagged for
overfitting or underfitting by the configured train/CV PR-AUC-gap checks. Full train, OOF, CV,
and test metrics—including confusion matrices and classification reports—are in
`reports/metrics.json`; learning curves and plots are under `reports/`.

Compared with the saved baseline, test PR-AUC improved by 0.0043 for Random Forest, was effectively
unchanged for Decision Tree (+0.0000) and Logistic Regression (-0.0003), and regressed by 0.0121
for XGBoost. The old baseline used a 0.5 threshold, while new threshold-dependent metrics use
training-only OOF-selected thresholds, so those precision/recall/F1/accuracy deltas are not
like-for-like. Details are in `reports/metrics_before_retraining.json` and
`reports/retraining_comparison.md`. The held-out results are not forecasts of future churn.

## Project layout

```
data/raw/uploaded_dataset.csv      original CSV, never modified
data/processed/                    cleaned data + shared train/test split
notebooks/01..06_*.ipynb           executed notebooks (outputs included)
src/                               config, data_loader, preprocessing, feature_engineering, train, evaluate,
                                   explainability, predict, retention, stats_tests
models/                            4 trained pipelines (.joblib), thresholds.json, training_summary.json, selected_model.json
reports/                           metrics and comparisons, OOF predictions, learning curves, SHAP outputs, figures/
database/                          schema.sql, connection.py, initialize_db.py, models.py (ORM), crud.py
backend/                           FastAPI: main.py, routes.py, schemas.py
frontend/app.py                    Streamlit dashboard
tests/                             pytest suite (data, preprocessing, models, API, database, frontend)
scripts/build_notebooks.py         regenerates and executes the notebooks
```

## Windows setup (Python 3.11, VS Code, MySQL 8)

All commands are for **PowerShell or Command Prompt** opened in the project folder (`Customer_Churn_Prediction`).

### 1. Virtual environment and dependencies
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
(PowerShell may need `Set-ExecutionPolicy -Scope Process RemoteSigned` before activation. In VS Code choose the `.venv` interpreter.)

### 2. Dataset
The original file is already at `data\raw\uploaded_dataset.csv`. If you re-download it, save it under that exact name and path.
The cleaned data and train/test split are included in `data\processed\` and are re-created automatically if missing.

### 3. MySQL (needed for prediction history, `/customers`, and the database tests)
1. Install **MySQL Community Server 8.x** and **MySQL Workbench** (MySQL Installer for Windows). Remember the root password.
2. In Workbench (or `mysql -u root -p`), create an application user (replace the password):
```sql
CREATE DATABASE IF NOT EXISTS customer_churn_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE DATABASE IF NOT EXISTS customer_churn_test CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'churn_user'@'localhost' IDENTIFIED BY 'choose_a_strong_password';
GRANT ALL PRIVILEGES ON customer_churn_db.* TO 'churn_user'@'localhost';
GRANT ALL PRIVILEGES ON customer_churn_test.* TO 'churn_user'@'localhost';
FLUSH PRIVILEGES;
```
3. Configure credentials (never commit `.env`):
```
copy .env.example .env
notepad .env
```
Fill `DB_USER`, `DB_PASSWORD` (and `DB_HOST`, `DB_PORT`, `DB_NAME` if different).
4. Create the project tables, load the 7,043 customers and the model metrics:
```
python -m database.initialize_db
```
`database\schema.sql` can also be run manually in Workbench.

### 4. Reproduce the pipeline (optional - trained models and reports are included)
```
python -m src.train            # repeated-CV tuning, thresholds, OOF predictions and four pipelines (tens of minutes on CPU)
python -m src.evaluate         # train/CV/test metrics, learning curves and model selection (add --to-db to store metrics in MySQL)
python -m src.explainability   # SHAP plots and global importance for the selected model
python -m src.predict          # demo prediction on one test customer
python scripts/build_notebooks.py   # optional: re-execute all six notebooks
```
Re-training overwrites `models/` and `reports/`; it preserves the first previous evaluation as `reports/metrics_before_retraining.json` for comparison. Run `evaluate` and `explainability` afterwards, and `evaluate --to-db` to refresh stored metrics.
Training time depends on your CPU; 5x3 repeated CV expands the search workload substantially.

### 5. Run the application (two terminals, both with the venv activated)
```
uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
streamlit run frontend/app.py
```
- API docs: http://127.0.0.1:8001/docs - dashboard: http://localhost:8501
- Set `API_URL` in `.env` if the backend runs elsewhere. If the backend is down, the prediction page falls back to the local model and tells you the result is **not** saved.
- Without MySQL the API still serves `/predict` (response says `saved: false`) and `/metrics` (from `reports/metrics.json`); `/customers` and `/predictions` return 503.

### 6. Tests
```
pytest -v
```
MySQL integration tests use `customer_churn_test`, which an administrator must pre-create and grant to the configured test account (see the setup SQL above). The fixture requires that schema to be empty, creates only the three project tables, and drops only those tables during teardown; it never creates or drops a database. Tests are skipped if the schema does not exist or MySQL is unreachable, and refuse to run against a non-empty test schema.
See `reports/test_report.txt` for the recorded runs.

`python -m database.initialize_db` creates missing tables but does not drop or repair an existing table whose InnoDB tablespace is missing (MySQL error 1812). It stops with a specific recovery message instead; back up the database, verify the affected table is empty, check foreign-key dependencies, and repair only that table before rerunning initialization. Never delete `.ibd` files or restore a whole-database dump over live data as a shortcut.

## API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | application information |
| GET | `/health` | backend, model and database health |
| POST | `/predict` | validate input, score with the selected model, store history |
| GET | `/customers` | customer records (`skip`, `limit`, `customer_id`, `contract`, `churn`) |
| GET | `/predictions` | prediction history |
| GET | `/metrics` | model metrics (database, else `reports/metrics.json`) |

`/predict` uses the identical sklearn pipeline as training (feature engineering + encoding + model). The classifier
threshold is loaded per model from `models/thresholds.json` and was selected using training-only repeated out-of-fold
predictions; an explicit `ChurnPredictor(threshold=...)` override remains available. Risk bands (Low < 0.30, Medium
0.30 to < 0.70, High >= 0.70) remain operational defaults, not validated business categories. Retention suggestions
are simple rules that support a human decision; they do not guarantee that a customer will stay.

## Key design decisions

- **No leakage:** preserve the stratified 80/20 split (`random_state=42`); scaling/encoding are fitted within training folds only; `customerID` is never a feature. XGBoost early stopping uses an inner stratified holdout within each training fold, with preprocessing fitted on that inner fit portion only.
- **TotalCharges:** the 11 blank values all belong to customers with tenure 0 and are set to 0.0 (not yet billed); no row is dropped.
- **Tuning and selection:** `RandomizedSearchCV` uses `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)` and average precision (PR-AUC), on training data only. Each model threshold maximizes F1 on averaged repeated OOF training predictions. Model selection uses CV PR-AUC/recall only; the test set is for final reporting only.
- **Fit diagnostics:** in-sample, CV and final test metrics are reported together. Training-only learning curves and an explicit train/CV PR-AUC gap flag possible over/underfitting.
- **Database:** `predictions.customer_id` is a nullable foreign key; predictions for IDs not in `customers` are stored with `NULL`.

## Known limitations

- **Verified on Linux, not on Windows.** Development and all recorded test runs used a Linux sandbox with Python 3.11 and MySQL 8.0 using exactly the pinned `requirements.txt`. The code uses `pathlib`, no OS-specific calls and no machine-specific paths, but it has not been executed on Windows 10/11.
- Single random 80/20 split (about 370 churners in the test set), so metrics carry sampling uncertainty; no external or time-based validation is possible with this dataset.
- Cross-validation scores reported for each model reuse the folds that guided tuning and are mildly optimistic; the test metrics are the unbiased numbers.
- Notebooks 05 and 06 inspect artefacts produced by the scripts (`RETRAIN`/`RERUN` flags re-run them) instead of re-training on every execution.
- SHAP units differ by model (log-odds for Logistic Regression/XGBoost, probability for tree/forest models).
- The API has no authentication and is intended for local use.
