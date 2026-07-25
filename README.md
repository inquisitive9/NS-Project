# 🛡️ PhishGuard — Phishing Email Detection

An end-to-end machine-learning system that detects **phishing emails** vs.
legitimate ones. The project covers the full lifecycle: synthetic data
generation, LLM-based augmentation, semantic de-duplication, model training,
and a live interactive demo.

> **Live demo:** paste any email → get a phishing probability, the tokens that
> drove the decision, and highlighted urgency / call-to-action phrases.

---

## Demo

```bash
pip install -r requirements.txt
python train_model.py        # builds models/phishguard.joblib (~15s)
streamlit run app.py
```

Then open http://localhost:8501.

The app shows the verdict with a confidence score, the **top phishing vs.
legitimate word signals** for that specific email, and inline highlighting of
urgency/CTA phrases.

---

## Results

Deployment model — **TF-IDF (word + char n-grams) + Logistic Regression**,
evaluated on a stratified 20% hold-out set (≈5.5k emails):

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~0.99  |
| Precision | ~0.99  |
| Recall    | ~0.99  |
| F1        | ~0.99  |
| ROC-AUC   | ~0.999 |

Exact numbers are written to `models/metrics.json` at train time and surfaced
in the app header.

> **Note on generalization:** these scores are on data drawn from the same
> (partly synthetic) distribution as training, so they are optimistic. Char
> n-grams were added specifically because a word-only model over-fit the
> synthetic "legit" vocabulary (password / account / verify) and missed
> hand-written phishing. A stronger held-out evaluation (train on LLM emails,
> test on human emails, grouped by paraphrase cluster) is a natural next step.

---

## How it works

### Data pipeline (`notebooks/`)

| Phase | File | What it does |
|-------|------|--------------|
| 1 — Generate | `email_generator_phase_01.py` | Uses the Groq API (Llama-3.1-8B) to synthesize phishing & legit emails from intent templates × style variations. |
| 1 — Clean | `cleaner_phase_01.py` | Drops null bodies and exact duplicates. |
| 2 — Augment | `paraphraser_phase_02.ipynb` | Rewrites emails with **Mistral-7B** (4-bit) to add lexical diversity. |
| 3 — Polish | `semantic_polisher_phase_03.ipynb` | **SBERT + FAISS** semantic near-duplicate removal, relaxed cleaning, provenance tagging. |
| 4 — Research model | `EMAIL_CLASSIFIER_FINAL_PROJECT.ipynb` | Full "PhishGuard v3": stylometric + behavioural + SBERT/PCA features, IPR heads, and a weighted 5-model ensemble (RF/GB/LR/SVC/MLP). |

The four resulting datasets live in `data/` (`FINAL_human`, `FINAL_human_para`,
`FINAL_llm`, `FINAL_llm_para`) — ~27k cleaned, labelled emails.

### Deployment model (`train_model.py` + `app.py`)

The notebook pipeline uses SBERT + a 5-model ensemble, which is too heavy to
host for free. For the live demo, `train_model.py` trains a compact,
CPU-only, dependency-light model that reaches comparable accuracy and loads in
milliseconds:

- **Word TF-IDF** (1–2 grams) → interpretable token-level explanations
- **Char TF-IDF** (3–5 grams) → catches suspicious URLs / obfuscation
- **Logistic Regression** (balanced class weights) → calibrated probabilities

---

## Project structure

```
.
├── app.py                 # Streamlit demo
├── train_model.py         # Trains & saves the deployment model
├── requirements.txt
├── data/                  # FINAL_*.csv datasets (~27k emails)
├── models/                # phishguard.joblib + metrics.json (created by training)
└── notebooks/             # Full research pipeline (phases 1–4)
```

---

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), point it at the repo,
   set the main file to `app.py`.
3. The model artifact is committed, so no training happens at deploy time.

---

## Tech stack

Python · scikit-learn · pandas · Streamlit · SBERT / FAISS · Groq (Llama-3.1) ·
Mistral-7B · joblib
