"""
PhishGuard - Streamlit demo for phishing-email detection.

Loads the trained TF-IDF + Logistic Regression pipeline and classifies pasted
email text in real time, with keyword highlighting and token-level explanations.

Run locally:
    pip install -r requirements.txt
    python train_model.py        # creates models/phishguard.joblib
    streamlit run app.py
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

MODEL_PATH = Path("models/phishguard.joblib")
METRICS_PATH = Path("models/metrics.json")

# Lexicons used only for visual highlighting (not by the model itself).
URGENCY = [
    "urgent", "immediately", "asap", "act now", "expires", "deadline",
    "limited time", "24 hours", "suspended", "terminated", "locked",
    "compromised", "alert", "warning", "critical", "action required",
    "verify now", "confirm now", "final notice", "last chance", "do not delay",
]
CTA = [
    "click here", "click the link", "click below", "verify your", "confirm your",
    "log in", "login now", "sign in", "update your", "reset your password",
    "enter your", "provide your", "submit your", "download", "open the attachment",
]

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}


def top_token_contributions(pipe, text, k=8):
    """Return the word tokens in `text` that push most toward each class.

    The model's features are a union of word + char n-grams; the word
    vectorizer is first, so its coefficients are the leading slice of
    ``clf.coef_``. We explain using only that (human-readable) word slice.
    """
    word_vec = pipe.named_steps["feats"].transformer_list[0][1]
    clf = pipe.named_steps["clf"]
    feats = np.array(word_vec.get_feature_names_out())
    coef = clf.coef_[0][: len(feats)]
    x = word_vec.transform([text])
    contrib = x.multiply(coef).tocoo()
    pairs = [(feats[j], v) for j, v in zip(contrib.col, contrib.data)]
    pairs.sort(key=lambda p: p[1])
    legit = [(t, v) for t, v in pairs if v < 0][:k]
    phish = [(t, v) for t, v in pairs[::-1] if v > 0][:k]
    return phish, legit


def highlight(text):
    """Wrap urgency/CTA phrases in colored spans for display."""
    escaped = (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    for phrase in sorted(URGENCY + CTA, key=len, reverse=True):
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        color = "#e15759" if phrase in URGENCY else "#f28e2b"
        escaped = pattern.sub(
            lambda m: f'<mark style="background:{color};color:white;'
            f'border-radius:3px;padding:0 3px;">{m.group(0)}</mark>',
            escaped,
        )
    return escaped.replace("\n", "<br>")


SAMPLE_PHISH = (
    "Subject: URGENT: Your account has been suspended\n\n"
    "Dear Customer, we detected suspicious activity on your account. "
    "Your access has been temporarily locked. You must verify your identity "
    "immediately by clicking the link below and confirming your password, "
    "or your account will be permanently terminated within 24 hours.\n"
    "Click here: http://secure-verify-login.account-alert.com"
)
SAMPLE_LEGIT = (
    "Subject: Team sync moved to Thursday\n\n"
    "Hi everyone, quick heads up that I've moved our weekly sync from "
    "Wednesday to Thursday at 2pm so it doesn't clash with the product review. "
    "I'll send an updated calendar invite shortly. Let me know if that time "
    "doesn't work for anyone.\nThanks, Priya"
)

# ---------------- UI ----------------
st.title("🛡️ PhishGuard")
st.caption(
    "Phishing-email detector — TF-IDF + Logistic Regression trained on 27k "
    "human & LLM-generated emails."
)

model = load_model()
metrics = load_metrics()

if model is None:
    st.error(
        "Model artifact not found. Run `python train_model.py` first to create "
        "`models/phishguard.joblib`."
    )
    st.stop()

if metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.1f}%")
    c2.metric("F1 score", f"{metrics.get('f1', 0):.3f}")
    c3.metric("Recall", f"{metrics.get('recall', 0) * 100:.1f}%")
    c4.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")

st.divider()

col_l, col_r = st.columns([3, 2])

with col_l:
    st.subheader("Paste an email")
    b1, b2 = st.columns(2)
    if b1.button("Load phishing sample", use_container_width=True):
        st.session_state["email"] = SAMPLE_PHISH
    if b2.button("Load legit sample", use_container_width=True):
        st.session_state["email"] = SAMPLE_LEGIT

    email = st.text_area(
        "Email text (subject + body)",
        key="email",
        height=280,
        placeholder="Paste the email content here...",
    )
    analyze = st.button("Analyze", type="primary", use_container_width=True)

with col_r:
    st.subheader("Result")
    if analyze and email.strip():
        proba = float(model.predict_proba([email])[0][1])
        is_phish = proba >= 0.5

        if is_phish:
            st.error(f"⚠️ PHISHING — {proba * 100:.1f}% confidence")
        else:
            st.success(f"✅ LEGITIMATE — {(1 - proba) * 100:.1f}% confidence")
        st.progress(proba)

        phish, legit = top_token_contributions(model, email)
        if phish:
            st.markdown("**Top phishing signals**")
            st.markdown(
                " ".join(
                    f"`{t}`" for t, _ in phish
                )
                or "_none_"
            )
        if legit:
            st.markdown("**Top legitimate signals**")
            st.markdown(" ".join(f"`{t}`" for t, _ in legit) or "_none_")
    elif analyze:
        st.info("Please paste some email text first.")
    else:
        st.info("Paste an email and click **Analyze**.")

if analyze and email.strip():
    st.divider()
    st.subheader("Highlighted urgency / call-to-action phrases")
    st.markdown(
        f'<div style="line-height:1.6">{highlight(email)}</div>',
        unsafe_allow_html=True,
    )

st.divider()
st.caption(
    "Demo model is intentionally lightweight for free hosting. The full "
    "research pipeline (SBERT + PCA + 5-model ensemble) is in "
    "`notebooks/EMAIL_CLASSIFIER_FINAL_PROJECT.ipynb`."
)
