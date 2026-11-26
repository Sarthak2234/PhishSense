"""Streamlit demo:  .venv/bin/streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from pipeline import PhishSense  # noqa: E402

st.set_page_config(page_title="PhishSense", layout="wide")
LABELS = {"ensemble": "TF-IDF + DistilRoBERTa (Fusion v3, recommended)",
          "tfidf": "TF-IDF + LR (Fusion v1, fastest)",
          "distilroberta": "DistilRoBERTa (Fusion v2, deep learning only)"}


@st.cache_resource
def load(text_model):
    return PhishSense(text_model=text_model)


st.title("PhishSense - explainable phishing detection")
c1, c2 = st.columns([2, 3])
with c1:
    choice = st.selectbox("Text model", ["ensemble", "tfidf", "distilroberta"], format_func=LABELS.get)
    ps = load(choice)
    sender = st.text_input("Sender", "PayPal Security <alert@paypa1-secure.tk>")
    subject = st.text_input("Subject", "URGENT: Your account has been suspended")
    body = st.text_area("Body", "Dear customer, we detected unusual activity. Verify your account within 24 hours "
                        "or it will be locked. Click here: http://192.168.4.12/paypal.com/login/verify?id=8823", height=220)
    go = st.button("Analyse", type="primary")
if go:
    out = ps.analyse(subject, body, sender)
    with c2:
        color = "red" if out["label"] == "phishing" else "green"
        st.markdown(f"### :{color}[{out['label'].upper()}]  P(phishing) = {out['probability']:.2f}")
        st.caption(f"latency: {out['latency_ms']}")
        st.subheader("Branch scores")
        st.dataframe(pd.DataFrame([out["branch_scores"]]), hide_index=True)
        st.subheader("Indicators (model attribution)")
        st.dataframe(pd.DataFrame(out["indicators"])[["branch", "cue", "category", "weight"]], hide_index=True)
        st.subheader("Cited explanation")
        st.code(out["report"], language=None)
