"""Offline teaching dashboard; score only fictional input scenarios."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from synthetic_data import generate_events, temporal_split, FEATURES, TARGET
from train import build_models, DISPLAY_NAMES

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Payment Risk Lab", page_icon="🔬", layout="wide")
st.caption("PESTINGO LEARNING LAB  /  MACHINE LEARNING PORTFOLIO")
st.title("Payment Risk Lab")
st.write("A reproducible machine-learning experiment exploring imbalanced classification and simulated payment review thresholds.")
st.warning("Educational simulation. All events and labels are fictional. Do not enter real payment, customer or account information. The outputs are not fraud findings or advice.")

@st.cache_data
def load_results():
    return json.loads((ROOT/"reports"/"metrics.json").read_text())

@st.cache_resource
def get_demo_model(name, rows, seed):
    # Rebuild exactly the selected training pipeline; no model downloads/pickle.
    training=temporal_split(generate_events(rows,seed))["train"]
    model=build_models(seed)[name]
    model.fit(training[FEATURES], training[TARGET])
    return model

summary=load_results()
name=summary["selection"]["model"]
threshold=summary["selection"]["threshold"]
metric=summary["selected_holdout_threshold"]
holdout=summary["holdout"][name]
cols=st.columns(4)
cols[0].metric("Synthetic events",f"{summary['dataset']['rows']:,}")
cols[1].metric("Holdout average precision",f"{holdout['average_precision']:.3f}")
cols[2].metric("Simulated review recall",f"{metric['recall']:.1%}")
cols[3].metric("Review rate",f"{metric['alert_rate']:.1%}")
overview, demo, methodology=st.tabs(["Experiment overview","Try a fictional scenario","Method and limitations"])

with overview:
    st.image(str(ROOT/"reports"/"evaluation_dashboard.png"), width="stretch")
    st.subheader("Out-of-time model comparison")
    records=[]
    for key,values in summary["holdout"].items():
        records.append({"Model": DISPLAY_NAMES[key], "Validation AP": summary["validation"][key]["average_precision"],
                   "Holdout AP": values["average_precision"], "Holdout ROC-AUC": values["roc_auc"],
                   "Holdout Brier score": values["brier_score"]})
    st.dataframe(pd.DataFrame(records).round(3), hide_index=True, width="stretch")
    st.info(f"{DISPLAY_NAMES[name]} selected on validation AP before test evaluation. "
            "The test result is not used to change that choice.")
    st.image(str(ROOT/"reports"/"split_prevalence.png"),width=680)

with demo:
    st.subheader("Compare hypothetical feature combinations")
    st.write("Adjust fictional snapshot features to inspect the model's simulated output. No input is saved.")
    with st.form("simulated_payment"):
        left,right=st.columns(2)
        with left:
            amount=st.number_input("Fictional amount (ZAR)",min_value=5.,max_value=40_000.,value=380.,step=50.)
            age=st.number_input("Hypothetical account age (days)",min_value=1,max_value=4000,value=600)
            recent=st.number_input("Simulated prior payments in 24h",min_value=0,max_value=25,value=2)
            declines=st.number_input("Simulated prior declines in 7d",min_value=0,max_value=10,value=0)
            hour=st.slider("Hour (UTC)",0,23,12)
        with right:
            channel=st.selectbox("Fictional payment channel",["mobile","web","pos"])
            merchant=st.selectbox("Fictional merchant category",["retail","food","travel","digital","utilities"])
            new_device=st.checkbox("Simulated new device")
            mismatch=st.checkbox("Simulated region mismatch")
        submit=st.form_submit_button("Score fictional event",type="primary")
    if submit:
        event=pd.DataFrame([{"amount_zar":float(amount),"account_age_days":age,"prior_payments_24h":recent,
                   "prior_declines_7d":declines,"hour":hour,"new_device":int(new_device),
                   "region_mismatch":int(mismatch),"channel":channel,"merchant_category":merchant}])
        model=get_demo_model(name,summary["dataset"]["rows"],summary["dataset"]["seed"])
        score=float(model.predict_proba(event[FEATURES])[0,1])
        a,b=st.columns(2)
        a.metric("Simulated model score",f"{score:.1%}")
        b.metric("Validation-chosen threshold",f"{threshold:.1%}")
        if score>=threshold:
            st.info("Illustrative flag: score meets or exceeds the simulated threshold.")
        else:
            st.info("Illustrative no-flag: score is below the simulated threshold.")
        st.caption("A score is not a real fraud probability, and no-flag does not mean safe.")

with methodology:
    st.markdown("""
### The experiment
1. Generate 18,000 seeded hypothetical events with stochastic labels.
2. Train a prior baseline, logistic regression and random forest on January–April.
3. Compare validation average precision in May; choose a simulated review threshold on that same validation split.
4. Report June holdout performance without changing the model or threshold.
5. Inspect the model behavior on invented scenarios.

### What this does not establish
- Generated labels depend on an illustrative equation and random noise, not actual fraud outcomes.
- Prior-activity fields are synthetic snapshots, not true cardholder histories.
- The date split simulates drift, but cannot validate real-world temporal or cross-customer generalization.
- The 5:1 missed-label/false-alert cost weights are arbitrary example units, not monetary costs.
- A real system would require authorization, governance, fairness, calibration, monitoring, security and operational testing.
    """)
    st.caption("Reproduce locally with Python, scikit-learn and the included notebook.")
