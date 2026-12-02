"""Streamlit analytics dashboard.  Run:  streamlit run frontend/app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src import config
from src.data_loader import load_clean, load_split
from src.feature_engineering import TENURE_BINS, TENURE_LABELS
from src.preprocessing import prepare_xy
from src.stats_tests import churn_rate_by

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📉", layout="wide")
st.markdown("""<style>
div[data-testid="stMetric"] {background:#F5F7FA; border:1px solid #E1E6EE; padding:14px 16px; border-radius:10px;}
@media (prefers-color-scheme: dark){div[data-testid="stMetric"]{background:#1E232B;border-color:#2F3744;}}
</style>""", unsafe_allow_html=True)
COLORS = {"Yes": "#E4572E", "No": "#4C78A8"}
CAVEAT = ("This system classifies **historical** telecom customers with machine learning on the IBM Telco dataset. "
          "It is not validated future-churn forecasting, and explanations show model associations, not causes.")


# --------------------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    df = load_clean().copy()
    df["tenure_group"] = pd.cut(df["tenure"], TENURE_BINS, labels=TENURE_LABELS).astype(str)
    return df


@st.cache_data(show_spinner=False)
def get_metrics() -> dict | None:
    return json.loads(config.METRICS_PATH.read_text()) if config.METRICS_PATH.exists() else None


@st.cache_data(show_spinner=False)
def get_curves() -> dict | None:
    return json.loads(config.CURVES_PATH.read_text()) if config.CURVES_PATH.exists() else None


@st.cache_data(show_spinner=False)
def get_learning_curves() -> dict | None:
    path = config.REPORTS_DIR / "learning_curves.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_resource(show_spinner="Loading model...")
def get_predictor():
    from src.predict import ChurnPredictor
    return ChurnPredictor()


def api_get(path: str, **params):
    url = f"{config.API_URL.rstrip('/')}/{path.lstrip('/')}"
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def need_metrics() -> dict | None:
    m = get_metrics()
    if m is None:
        st.warning("No evaluation results found. Run `python -m src.train` then `python -m src.evaluate`.")
    return m


# --------------------------------------------------------------------------- pages
def page_overview() -> None:
    df = get_data()
    st.title("Overview Dashboard")
    st.caption(CAVEAT)
    churned = int((df.Churn == "Yes").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{len(df):,}")
    c2.metric("Churned", f"{churned:,}")
    c3.metric("Retained", f"{len(df) - churned:,}")
    c4.metric("Churn rate", f"{100 * churned / len(df):.1f}%")

    a, b = st.columns(2)
    a.plotly_chart(px.pie(df, names="Churn", hole=0.5, color="Churn", color_discrete_map=COLORS,
                          title="Churn distribution"), use_container_width=True)
    contract = churn_rate_by(df, "Contract")
    b.plotly_chart(px.bar(contract, x="Contract", y="churn_rate_pct", text="churn_rate_pct",
                          title="Churn rate (%) by contract", color_discrete_sequence=["#E4572E"]),
                   use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x="Contract", color="Churn", barmode="group", color_discrete_map=COLORS,
                                title="Customers by contract"), use_container_width=True)
    b.plotly_chart(px.histogram(df, x="InternetService", color="Churn", barmode="group",
                                color_discrete_map=COLORS, title="Customers by internet service"),
                   use_container_width=True)
    services = config.ADDON_COLUMNS + ["PhoneService", "MultipleLines"]
    uptake = pd.DataFrame({"service": services, "subscribers": [int((df[s] == "Yes").sum()) for s in services]})
    st.plotly_chart(px.bar(uptake.sort_values("subscribers"), x="subscribers", y="service", orientation="h",
                           title="Subscribers per service", color_discrete_sequence=["#4C78A8"]),
                    use_container_width=True)


def page_customers() -> None:
    df = get_data()
    st.title("Customer Analysis")
    with st.sidebar.expander("Customer filters", expanded=True):
        search = st.text_input("Search customer ID")
        contract = st.multiselect("Contract", sorted(df.Contract.unique()))
        internet = st.multiselect("Internet service", sorted(df.InternetService.unique()))
        churn = st.multiselect("Churn", ["Yes", "No"])
        t_lo, t_hi = st.slider("Tenure (months)", 0, int(df.tenure.max()), (0, int(df.tenure.max())))
    f = df[df.tenure.between(t_lo, t_hi)]
    if search:
        f = f[f.customerID.str.contains(search, case=False, regex=False)]
    if contract:
        f = f[f.Contract.isin(contract)]
    if internet:
        f = f[f.InternetService.isin(internet)]
    if churn:
        f = f[f.Churn.isin(churn)]
    st.write(f"**{len(f):,}** customers match the filters" + (f" - churn rate {100 * (f.Churn == 'Yes').mean():.1f}%" if len(f) else ""))
    st.dataframe(f.drop(columns="tenure_group"), use_container_width=True, height=300)
    if f.empty:
        return
    t1, t2, t3, t4 = st.tabs(["Tenure", "Contract", "Billing", "Services"])
    with t1:
        st.plotly_chart(px.histogram(f, x="tenure", color="Churn", nbins=36, barmode="overlay", opacity=0.7,
                                     color_discrete_map=COLORS, title="Tenure distribution"), use_container_width=True)
        g = churn_rate_by(f, "tenure_group").set_index("tenure_group").reindex(TENURE_LABELS).dropna().reset_index()
        st.plotly_chart(px.bar(g, x="tenure_group", y="churn_rate_pct", text="churn_rate_pct",
                               title="Churn rate (%) by tenure group"), use_container_width=True)
    with t2:
        st.plotly_chart(px.bar(churn_rate_by(f, "Contract"), x="Contract", y="churn_rate_pct", text="churn_rate_pct",
                               title="Churn rate (%) by contract"), use_container_width=True)
    with t3:
        st.plotly_chart(px.box(f, x="Churn", y="MonthlyCharges", color="Churn", color_discrete_map=COLORS,
                               title="Monthly charges by churn"), use_container_width=True)
        st.plotly_chart(px.bar(churn_rate_by(f, "PaymentMethod"), x="PaymentMethod", y="churn_rate_pct",
                               text="churn_rate_pct", title="Churn rate (%) by payment method"), use_container_width=True)
    with t4:
        svc = st.selectbox("Service", ["InternetService", "TechSupport", "OnlineSecurity", "OnlineBackup",
                                       "DeviceProtection", "StreamingTV", "StreamingMovies", "MultipleLines"])
        st.plotly_chart(px.bar(churn_rate_by(f, svc), x=svc, y="churn_rate_pct", text="churn_rate_pct",
                               title=f"Churn rate (%) by {svc}"), use_container_width=True)


def _sel(label: str, options: list[str], key: str, disabled: bool = False, forced: str | None = None) -> str:
    if forced is not None:
        st.selectbox(label, [forced], key=f"{key}_forced", disabled=True)
        return forced
    return st.selectbox(label, options, key=key, disabled=disabled)


def page_predict() -> None:
    st.title("Churn Prediction")
    st.caption(CAVEAT)
    A = config.ALLOWED_VALUES
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Customer")
        customer_id = st.text_input("Customer ID (optional)", "")
        gender = st.selectbox("Gender", A["gender"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.number_input("Tenure (months)", 0, 120, 12)
    with c2:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = _sel("Multiple lines", ["No", "Yes"], "ml", forced="No phone service" if phone == "No" else None)
        internet = st.selectbox("Internet service", A["InternetService"])
        no_net = "No internet service" if internet == "No" else None
        addons = {c: _sel(lbl, ["No", "Yes"], c, forced=no_net) for c, lbl in [
            ("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
            ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
            ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies")]}
    with c3:
        st.subheader("Contract and billing")
        contract = st.selectbox("Contract", A["Contract"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", A["PaymentMethod"])
        monthly = st.number_input("Monthly charges", 0.0, 1000.0, 70.0, step=0.05)
        total = st.number_input("Total charges", 0.0, 100000.0, float(round(monthly * tenure, 2)), step=1.0)

    if not st.button("Predict churn", type="primary"):
        return
    payload = {"gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner, "Dependents": dependents,
               "tenure": int(tenure), "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
               **addons, "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
               "MonthlyCharges": float(monthly), "TotalCharges": float(total)}
    if customer_id.strip():
        payload["customerID"] = customer_id.strip()
    try:
        url = f"{config.API_URL.rstrip('/')}/predict"
        r = requests.post(url, json=payload, timeout=30)
        if r.status_code == 422:
            st.error("The backend rejected the input: " + "; ".join(e["msg"] for e in r.json()["detail"]))
            return
        r.raise_for_status()
        res = r.json()
        if res.get("warning"):
            st.warning(res["warning"])
        elif res.get("saved"):
            st.success(f"Prediction saved to history (ID {res['prediction_id']}).")
    except requests.RequestException:
        st.warning("Backend not reachable - using the local model. This prediction is **not** saved to history.")
        res = get_predictor().predict_one({**payload, "TotalCharges": float(total)})
    show_prediction(res)


def show_prediction(res: dict) -> None:
    p = res["churn_probability"]
    colour = {"Low": "#2E9E5B", "Medium": "#F0A202", "High": "#E4572E"}[res["risk_category"]]
    a, b = st.columns([1, 1])
    with a:
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=100 * p, number={"suffix": "%"},
                                       title={"text": "Churn probability"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour},
                                              "steps": [{"range": [0, 100 * config.RISK_LOW_THRESHOLD], "color": "#E3F4EA"},
                                                        {"range": [100 * config.RISK_LOW_THRESHOLD, 100 * config.RISK_HIGH_THRESHOLD], "color": "#FFF3D6"},
                                                        {"range": [100 * config.RISK_HIGH_THRESHOLD, 100], "color": "#FBE1DA"}]}))
        gauge.update_layout(height=280, margin=dict(t=60, b=10))
        st.plotly_chart(gauge, use_container_width=True)
    with b:
        st.metric("Predicted churn", res["predicted_churn"])
        st.metric("Risk category", res["risk_category"])
        st.metric("Retention probability", f"{100 * res['retention_probability']:.1f}%")
        st.caption(f"Model: {config.DISPLAY_NAMES.get(res['model_name'], res['model_name'])}. Risk bands "
                   f"(<{config.RISK_LOW_THRESHOLD:.0%}, <{config.RISK_HIGH_THRESHOLD:.0%}, above) are operational thresholds, not validated business categories.")
    factors = res.get("contributing_factors")
    if factors:
        rows = [{**f, "effect": "Raises predicted risk"} for f in factors["increase_risk"]] + \
               [{**f, "effect": "Lowers predicted risk"} for f in factors["decrease_risk"]]
        if rows:
            d = pd.DataFrame(rows).sort_values("shap_value")
            st.plotly_chart(px.bar(d, x="shap_value", y="feature", color="effect", orientation="h",
                                   color_discrete_map={"Raises predicted risk": "#E4572E", "Lowers predicted risk": "#4C78A8"},
                                   title=f"Main factors behind this prediction (SHAP, {res.get('explanation_unit', '')})"),
                            use_container_width=True)
            st.caption("These are the factors the model weighted for this customer - associations in historical data, not proof of cause.")
    st.subheader("Possible retention actions")
    for tip in res["retention_suggestions"]:
        st.write("- " + tip)
    st.caption("Suggestions are rule-based prompts for a human decision; they do not guarantee that the customer will stay.")


def page_performance() -> None:
    st.title("Model Performance")
    m, curves, learning = need_metrics(), get_curves(), get_learning_curves()
    if m is None:
        return
    st.info(f"Selected model: **{config.DISPLAY_NAMES[m['selected_model']]}**. {m['selection_reason']}")
    rows = [{
        "Model": v["display_name"],
        "Threshold (training OOF)": round(v["threshold"], 4),
        "Train PR-AUC": round(v["train"]["pr_auc"], 4),
        "OOF PR-AUC": round(v["oof_training"]["pr_auc"], 4),
        "OOF F1": round(v["oof_training"]["f1"], 4),
        "CV PR-AUC": round(v["cv"]["pr_auc"]["mean"], 4),
        "Test PR-AUC": round(v["test"]["pr_auc"], 4),
        "Test ROC-AUC": round(v["test"]["roc_auc"], 4),
        "Test precision": round(v["test"]["precision"], 4),
        "Test recall": round(v["test"]["recall"], 4),
        "Test F1": round(v["test"]["f1"], 4),
        "Test accuracy": round(v["test"]["accuracy"], 4),
        "Fit flags": ", ".join(v["fit_diagnostics"]["flags"]),
        "Training time (s)": round(v["training_time_seconds"], 1),
    } for v in m["models"].values()]
    st.subheader(f"Train/CV/test comparison (test n={m['n_test']:,})")
    st.caption("Thresholds were selected separately per model using repeated out-of-fold training predictions only.")
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
    a, b = st.columns(2)
    if curves:
        roc, pr = go.Figure(), go.Figure()
        for n, v in m["models"].items():
            roc.add_scatter(x=curves[n]["fpr"], y=curves[n]["tpr"], name=f"{v['display_name']} ({v['test']['roc_auc']:.3f})")
            pr.add_scatter(x=curves[n]["recall"], y=curves[n]["precision"], name=f"{v['display_name']} ({v['test']['pr_auc']:.3f})")
        roc.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), name="Chance")
        pr.add_hline(y=m["test_churn_rate"], line_dash="dash", line_color="grey", annotation_text="Churn rate")
        roc.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
        pr.update_layout(title="Precision-Recall curves", xaxis_title="Recall", yaxis_title="Precision")
        a.plotly_chart(roc, use_container_width=True)
        b.plotly_chart(pr, use_container_width=True)
    st.subheader("Confusion matrices")
    cols = st.columns(len(m["models"]))
    for col, (n, v) in zip(cols, m["models"].items()):
        fig = px.imshow(v["confusion_matrix"], text_auto=True, color_continuous_scale="Blues",
                        x=["Retained", "Churned"], y=["Retained", "Churned"], title=v["display_name"])
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Predicted", yaxis_title="Actual", margin=dict(t=50))
        col.plotly_chart(fig, use_container_width=True)
    a, b = st.columns(2)
    cv = pd.DataFrame([{"Model": v["display_name"], "metric": k, "mean": v["cv"][k]["mean"], "std": v["cv"][k]["std"]}
                       for v in m["models"].values() for k in ("pr_auc", "recall", "roc_auc", "f1")])
    a.plotly_chart(px.bar(cv, x="Model", y="mean", color="metric", barmode="group", error_y="std",
                          title="Cross-validation (training folds)"), use_container_width=True)
    b.plotly_chart(px.bar(pd.DataFrame(rows), x="Model", y="Training time (s)", title="Training time (CPU)"),
                   use_container_width=True)
    if learning:
        lc_rows = [{"Model": config.DISPLAY_NAMES[name], "Training rows": size,
                    "Training PR-AUC": curve["train_pr_auc_mean"][i],
                    "CV PR-AUC": curve["cv_pr_auc_mean"][i]}
                   for name, curve in learning.items()
                   for i, size in enumerate(curve["train_sizes"])]
        st.plotly_chart(px.line(pd.DataFrame(lc_rows), x="Training rows", y="CV PR-AUC", color="Model",
                                markers=True, title="Learning curves (training split only)"),
                        use_container_width=True)
    st.caption("Hyper-parameters were tuned with 5x3 repeated stratified CV on training data; test labels are used only for final evaluation.")


def page_explain() -> None:
    st.title("Explainable AI (SHAP)")
    st.caption("SHAP shows which features moved the model's prediction. It describes the model, not causal effects.")
    info_path, imp_path = config.REPORTS_DIR / "shap_info.json", config.REPORTS_DIR / "shap_global_importance.csv"
    if not imp_path.exists():
        st.warning("SHAP outputs not found. Run `python -m src.explainability`.")
        return
    info = json.loads(info_path.read_text())
    st.write(f"Model explained: **{config.DISPLAY_NAMES[info['model']]}** - values in {info['unit']} - {info['n_samples']:,} test customers.")
    imp = pd.read_csv(imp_path).head(20).sort_values("mean_abs_shap")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(imp, x="mean_abs_shap", y="feature", orientation="h", title="Global feature importance (mean |SHAP|)"),
                   use_container_width=True)
    summary = config.FIGURES_DIR / "shap_summary.png"
    if summary.exists():
        b.image(str(summary), caption="SHAP summary plot")
    st.subheader("Individual customer explanation")
    _, test_df = load_split()
    cid = st.selectbox("Customer from the held-out test set", test_df[config.ID_COL].tolist())
    row = test_df[test_df[config.ID_COL] == cid].iloc[0]
    X, _ = prepare_xy(test_df[test_df[config.ID_COL] == cid])
    predictor = get_predictor()
    exp = predictor.explainer.explain_customer(X, top_n=12)
    p = float(predictor.predict_proba(X).iloc[0])
    st.write(f"Predicted churn probability **{p:.1%}** - actual label in data: **{row[config.TARGET]}**")
    exp = exp.sort_values("shap_value")
    st.plotly_chart(px.bar(exp, x="shap_value", y="feature", color="direction", orientation="h",
                           color_discrete_map={"increases churn risk": "#E4572E", "decreases churn risk": "#4C78A8"},
                           title=f"Top contributions ({predictor.explainer.unit})"), use_container_width=True)


def page_history() -> None:
    st.title("Prediction History")
    try:
        data = api_get("/predictions", limit=500)
    except requests.ConnectionError as exc:
        st.error(
            f"Cannot connect to the FastAPI backend at {config.API_URL.rstrip('/')}. "
            f"GET /predictions failed: {exc}. Start the API with "
            "the configured host and port, then refresh."
        )
        return
    except requests.Timeout as exc:
        st.error(f"The FastAPI request GET /predictions timed out: {exc}")
        return
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = exc.response.text[:500] if exc.response is not None else str(exc)
        st.error(f"FastAPI GET /predictions returned HTTP {status}: {detail}")
        return
    except requests.RequestException as exc:
        st.error(f"Could not retrieve prediction history from FastAPI: {type(exc).__name__}: {exc}")
        return
    items = data["items"]
    if not items:
        st.info("No predictions stored yet. Make one on the Churn Prediction page.")
        return
    df = pd.DataFrame(items).rename(columns={
        "prediction_id": "ID", "customer_id": "Customer ID", "predicted_churn": "Predicted churn",
        "churn_probability": "Churn probability", "risk_category": "Risk", "model_name": "Model",
        "prediction_timestamp": "Timestamp (UTC)"})
    df["Predicted churn"] = df["Predicted churn"].map({True: "Yes", False: "No"})
    df["Customer ID"] = df["Customer ID"].fillna("(not in database)")
    st.dataframe(df, use_container_width=True)
    st.plotly_chart(px.histogram(df, x="Risk", color="Risk", category_orders={"Risk": ["Low", "Medium", "High"]},
                                 title="Stored predictions by risk category"), use_container_width=True)


PAGES = {"Overview Dashboard": page_overview, "Customer Analysis": page_customers, "Churn Prediction": page_predict,
         "Model Performance": page_performance, "Explainable AI": page_explain, "Prediction History": page_history}

st.sidebar.title("📉 Churn Analytics")
choice = st.sidebar.radio("Navigate", list(PAGES))
PAGES[choice]()
