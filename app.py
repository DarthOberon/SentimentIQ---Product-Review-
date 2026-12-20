"""
SentimentIQ – Streamlit Application
=====================================
Run with:
    streamlit run app.py

Default model  : Combined TF-IDF + Logistic Regression (default)
Artefacts used : dataset/features/combined/tfidf_vectorizer.pkl
                 dataset/features/combined/label_encoder.pkl
                 dataset/features/summary/tfidf_vectorizer.pkl
                 dataset/features/summary/label_encoder.pkl
                 dataset/models/{combined,summary}/{mnb,lr,lr_bal}.pkl

Input format per variant
------------------------
  combined : Review headline  +  " "  +  Summary body  (space-joined, stripped)
  summary  : Summary body only

Pages
-----
1. Single Prediction  – enter text, see sentiment + confidence bars
2. Bulk Upload        – upload CSV, pick text column(s), download results
3. Dashboard          – distribution charts and summary metrics for uploaded data
4. Model Comparison   – hard-coded evaluation metrics from training_report.txt
"""

import pickle
import re
import string
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent

# ---------------------------------------------------------------------------
# Preprocessing  (must exactly mirror nlp_preprocessing.py)
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> list[str]:
    """Minimal tokeniser identical to nlp_preprocessing.py."""
    if not isinstance(text, str) or not text.strip():
        return []
    s = text.lower()
    s = re.sub(r"(?<=[a-z])'(?=[a-z])", "\x00", s)
    s = s.translate(str.maketrans(string.punctuation,
                                  " " * len(string.punctuation)))
    s = s.replace("\x00", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return [t for t in s.split(" ") if t]


def preprocess(text: str) -> str:
    """Return the tokenised + rejoined string ready for TF-IDF."""
    return " ".join(_tokenise(text))


# ---------------------------------------------------------------------------
# Artefact loading  (cached so they are loaded only once per session)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model artefacts…")
def load_artefacts():
    """Load both vectorisers, label encoder and all six models.

    Returns
    -------
    vecs      : dict  {"combined": TfidfVectorizer, "summary": TfidfVectorizer}
    le        : LabelEncoder  (shared — both variants use the same label set)
    all_models: dict  {"combined/lr": LogisticRegression, …}
    """
    vecs = {}
    for variant in ("combined", "summary"):
        feat_dir = ROOT / "dataset" / "features" / variant
        with open(feat_dir / "tfidf_vectorizer.pkl", "rb") as f:
            vecs[variant] = pickle.load(f)

    # Label encoder: both variants share the same class set; use combined copy
    with open(ROOT / "dataset" / "features" / "combined" / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    models = {}
    for variant in ("combined", "summary"):
        mdir = ROOT / "dataset" / "models" / variant
        for key in ("mnb", "lr", "lr_bal"):
            path = mdir / f"{key}.pkl"
            if path.exists():
                with open(path, "rb") as f:
                    models[f"{variant}/{key}"] = pickle.load(f)
    return vecs, le, models


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

SENTIMENT_EMOJI = {"positive": "😊", "negative": "😞", "neutral": "😐"}
SENTIMENT_COLOR = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}


def predict_one(text: str, vec, model, le) -> dict:
    """
    Preprocess, vectorise and predict a single text.
    Returns a dict with keys: label, probs (dict class->float), clean_text.
    """
    clean = preprocess(text)
    if not clean:
        return {"label": None, "probs": {}, "clean_text": clean}
    X = vec.transform([clean])
    label_idx = model.predict(X)[0]
    label = le.inverse_transform([label_idx])[0]
    proba = model.predict_proba(X)[0]
    probs = {cls: float(p) for cls, p in zip(le.classes_, proba)}
    return {"label": label, "probs": probs, "clean_text": clean}


def predict_batch(texts: pd.Series, vec, model, le) -> pd.DataFrame:
    """
    Predict sentiment for a Series of texts.
    Returns a DataFrame with columns: clean_text, sentiment, negative,
    neutral, positive.  Rows with empty text after preprocessing are
    labelled 'empty'.
    """
    clean = texts.fillna("").apply(preprocess)
    nonempty = clean[clean.str.strip() != ""]

    preds   = ["empty"] * len(texts)
    neg_p   = [np.nan] * len(texts)
    neu_p   = [np.nan] * len(texts)
    pos_p   = [np.nan] * len(texts)

    if not nonempty.empty:
        X = vec.transform(nonempty.tolist())
        label_idx = model.predict(X)
        labels    = le.inverse_transform(label_idx)
        proba     = model.predict_proba(X)

        for i, (orig_i, lbl, prob_row) in enumerate(
                zip(nonempty.index, labels, proba)):
            preds[orig_i] = lbl
            neg_p[orig_i] = float(prob_row[0])
            neu_p[orig_i] = float(prob_row[1])
            pos_p[orig_i] = float(prob_row[2])

    return pd.DataFrame({
        "clean_text": clean.values,
        "sentiment" : preds,
        "prob_negative": neg_p,
        "prob_neutral" : neu_p,
        "prob_positive": pos_p,
    })


# ---------------------------------------------------------------------------
# Evaluation metrics  (hard-coded from training_report.txt)
# ---------------------------------------------------------------------------
EVAL_METRICS = [
    # variant, model_key, display_name, accuracy, macro_f1, weighted_f1
    ("summary",  "mnb",    "MultinomialNB",             0.9082, 0.6581, 0.8916),
    ("summary",  "lr",     "LR default",                0.9259, 0.7206, 0.9145),
    ("summary",  "lr_bal", "LR balanced",               0.8768, 0.7239, 0.8929),
    ("combined", "mnb",    "MultinomialNB",             0.9182, 0.6891, 0.9053),
    ("combined", "lr",     "LR default",                0.9340, 0.7704, 0.9274),
    ("combined", "lr_bal", "LR balanced",               0.8958, 0.7524, 0.9082),
]

# Per-class F1 from training_report.txt
PER_CLASS_F1 = {
    "summary/mnb"    : {"negative": 0.82, "neutral": 0.20, "positive": 0.95},
    "summary/lr"     : {"negative": 0.86, "neutral": 0.33, "positive": 0.96},
    "summary/lr_bal" : {"negative": 0.84, "neutral": 0.39, "positive": 0.94},
    "combined/mnb"   : {"negative": 0.84, "neutral": 0.27, "positive": 0.96},
    "combined/lr"    : {"negative": 0.87, "neutral": 0.47, "positive": 0.97},
    "combined/lr_bal": {"negative": 0.86, "neutral": 0.45, "positive": 0.95},
}


# ===========================================================================
# App layout
# ===========================================================================

st.set_page_config(
    page_title="SentimentIQ",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load artefacts once
vecs, le, all_models = load_artefacts()
default_model_key = "combined/lr"
default_model = all_models[default_model_key]

# ---------------------------------------------------------------------------
# Sidebar – model selector
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("**Active model** (used in Single Predict and Bulk Upload):")

model_display = {
    "combined/lr"    : "Combined – LR default  ⭐",
    "combined/lr_bal": "Combined – LR balanced",
    "combined/mnb"   : "Combined – MultinomialNB",
    "summary/lr"     : "Summary  – LR default",
    "summary/lr_bal" : "Summary  – LR balanced",
    "summary/mnb"    : "Summary  – MultinomialNB",
}

selected_key = st.sidebar.selectbox(
    "Model",
    options=list(model_display.keys()),
    format_func=lambda k: model_display[k],
    index=0,
)
active_model   = all_models[selected_key]
active_variant = selected_key.split("/")[0]          # "combined" or "summary"
active_vec     = vecs[active_variant]                # matching vectorizer

st.sidebar.markdown("---")
st.sidebar.caption(
    "⭐ = Best Macro F1 (combined/lr, 0.77). "
    "Use Macro F1 as the primary metric for imbalanced classes."
)

# ---------------------------------------------------------------------------
# Page tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Single Prediction",
    "📂 Bulk Upload",
    "📊 Dashboard",
    "📈 Model Comparison",
])


# ===========================================================================
# TAB 1 – Single Prediction
# ===========================================================================
with tab1:
    st.header("Single Text Sentiment Prediction")

    if active_variant == "combined":
        st.markdown(
            "The **Combined** model was trained on *Review headline* + *Summary body* "
            "concatenated with a space. Enter both below."
        )
        col_rev, col_sum = st.columns(2)
        with col_rev:
            inp_review = st.text_area(
                "Review headline (short)",
                placeholder="e.g. Great product!",
                height=100,
                key="inp_review",
            )
        with col_sum:
            inp_summary = st.text_area(
                "Summary / body",
                placeholder="e.g. Works exactly as described, very happy with the purchase.",
                height=100,
                key="inp_summary",
            )
        # Mirror training: (review + " " + summary).strip()
        user_input = (inp_review.strip() + " " + inp_summary.strip()).strip()
        clean_label = "Combined (review + summary)"
    else:
        st.markdown(
            "The **Summary** model was trained on the *Summary body* column only. "
            "Enter the summary/body text below."
        )
        inp_summary = st.text_area(
            "Summary / body text",
            placeholder="e.g. Good quality, fast delivery, works as expected.",
            height=120,
            key="inp_summary_only",
        )
        user_input = inp_summary.strip()
        clean_label = "Summary body"

    predict_btn = st.button("Predict", type="primary")

    if predict_btn:
        if not user_input.strip():
            st.warning("Please enter some text before predicting.")
        else:
            result = predict_one(user_input, active_vec, active_model, le)

            if result["label"] is None:
                st.error(
                    "The input reduced to an empty string after preprocessing. "
                    "Try a longer or different input."
                )
            else:
                label  = result["label"]
                probs  = result["probs"]
                emoji  = SENTIMENT_EMOJI[label]
                colour = SENTIMENT_COLOR[label]

                st.markdown(
                    f"<h2 style='color:{colour};'>{emoji} {label.capitalize()}</h2>",
                    unsafe_allow_html=True,
                )

                st.markdown("**Confidence scores:**")
                for cls in ["positive", "negative", "neutral"]:
                    p = probs.get(cls, 0.0)
                    st.progress(p, text=f"{cls.capitalize()}: {p:.1%}")

                with st.expander("🔎 Preprocessed text (what the model sees)"):
                    st.code(result["clean_text"])

                st.caption(
                    f"Model: `{model_display[selected_key]}`  |  "
                    f"Input: `{clean_label}`"
                )


# ===========================================================================
# TAB 2 – Bulk Upload
# ===========================================================================
with tab2:
    st.header("Bulk CSV Upload")

    if active_variant == "combined":
        st.markdown(
            "The **Combined** model needs both a *Review headline* column and a "
            "*Summary body* column. Select each below — they will be "
            "joined with a space before prediction."
        )
    else:
        st.markdown(
            "The **Summary** model needs a *Summary body* column. Select it below."
        )

    uploaded_file = st.file_uploader(
        "Upload CSV", type=["csv"], key="bulk_upload"
    )

    if uploaded_file is not None:
        try:
            bulk_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()

        st.success(f"Loaded {len(bulk_df):,} rows × {bulk_df.shape[1]} columns.")
        st.dataframe(bulk_df.head(5), use_container_width=True)

        col_options = bulk_df.columns.tolist()

        if active_variant == "combined":
            bcol1, bcol2 = st.columns(2)
            with bcol1:
                review_col = st.selectbox(
                    "Review headline column:",
                    options=col_options,
                    key="bulk_review_col",
                )
            with bcol2:
                summary_col = st.selectbox(
                    "Summary body column:",
                    options=col_options,
                    index=min(1, len(col_options) - 1),
                    key="bulk_summary_col",
                )
            # Mirror training: (review + " " + summary).strip()
            bulk_texts = (
                bulk_df[review_col].fillna("").astype(str).str.strip()
                + " "
                + bulk_df[summary_col].fillna("").astype(str).str.strip()
            ).str.strip()
            input_col_label = f"{review_col} + {summary_col} (combined)"
        else:
            summary_col = st.selectbox(
                "Summary body column:",
                options=col_options,
                key="bulk_summary_col_only",
            )
            bulk_texts = bulk_df[summary_col]
            input_col_label = summary_col

        run_bulk = st.button("Run predictions", type="primary", key="run_bulk")

        if run_bulk:
            with st.spinner("Running predictions…"):
                preds_df = predict_batch(bulk_texts, active_vec, active_model, le)

            # Merge predictions back; add the actual input text as a column
            # so the Dashboard can display it without a KeyError.
            result_df = bulk_df.copy()
            result_df["input_text"]    = bulk_texts.values      # always present
            result_df["sentiment"]     = preds_df["sentiment"].values
            result_df["prob_negative"] = preds_df["prob_negative"].round(4).values
            result_df["prob_neutral"]  = preds_df["prob_neutral"].round(4).values
            result_df["prob_positive"] = preds_df["prob_positive"].round(4).values

            n_empty = (preds_df["sentiment"] == "empty").sum()
            if n_empty > 0:
                st.warning(
                    f"{n_empty:,} row(s) had empty text after preprocessing "
                    "and were labelled 'empty'."
                )

            st.success("Done!")
            st.dataframe(result_df.head(20), use_container_width=True)

            # Download
            csv_buffer = io.StringIO()
            result_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="⬇️ Download results as CSV",
                data=csv_buffer.getvalue().encode("utf-8"),
                file_name="sentimentiq_predictions.csv",
                mime="text/csv",
            )

            # Store results for Dashboard tab
            # bulk_text_col is now always "input_text" — a real column in result_df.
            st.session_state["bulk_result_df"]   = result_df
            st.session_state["bulk_text_col"]    = "input_text"
            st.session_state["bulk_input_label"] = input_col_label


# ===========================================================================
# TAB 3 – Dashboard
# ===========================================================================
with tab3:
    st.header("Prediction Dashboard")

    if "bulk_result_df" not in st.session_state:
        st.info(
            "Upload a CSV in the **Bulk Upload** tab first. "
            "The dashboard will visualise the prediction results here."
        )
    else:
        df_dash  = st.session_state["bulk_result_df"]
        text_col = st.session_state["bulk_text_col"]

        # Filter out empty rows from the display stats
        valid = df_dash[df_dash["sentiment"] != "empty"]
        total = len(df_dash)
        n_valid = len(valid)
        n_empty = total - n_valid

        # ── Summary KPIs ──────────────────────────────────────────────────
        st.subheader("Summary")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total rows", f"{total:,}")
        k2.metric("Predicted rows", f"{n_valid:,}")
        k3.metric("Empty / skipped", f"{n_empty:,}")

        if n_valid > 0:
            top_sent = valid["sentiment"].value_counts().idxmax()
            k4.metric("Most common sentiment", top_sent.capitalize())

        # ── Sentiment distribution bar chart ─────────────────────────────
        if n_valid > 0:
            st.subheader("Sentiment Distribution")
            sent_counts = (
                valid["sentiment"]
                .value_counts()
                .reindex(["positive", "negative", "neutral"], fill_value=0)
                .reset_index()
            )
            sent_counts.columns = ["Sentiment", "Count"]
            sent_counts["Percent"] = (sent_counts["Count"] / n_valid * 100).round(1)

            # Colour map for Altair-like display using native st.bar_chart
            # (Streamlit's bar_chart doesn't support per-bar colours, so we
            # use a simple markdown table + st.bar_chart for the counts)
            col_left, col_right = st.columns([2, 1])

            with col_left:
                st.bar_chart(
                    sent_counts.set_index("Sentiment")["Count"],
                    color=["#5b8db8"],
                    height=300,
                )

            with col_right:
                st.markdown("**Breakdown**")
                for _, row in sent_counts.iterrows():
                    emoji = SENTIMENT_EMOJI.get(row["Sentiment"], "")
                    color = SENTIMENT_COLOR.get(row["Sentiment"], "#000")
                    st.markdown(
                        f"<span style='color:{color};font-weight:600'>"
                        f"{emoji} {row['Sentiment'].capitalize()}</span>: "
                        f"**{row['Count']:,}** ({row['Percent']}%)",
                        unsafe_allow_html=True,
                    )

            # ── Confidence distribution ───────────────────────────────────
            st.subheader("Prediction Confidence Distribution")
            conf_col = {
                "positive": "prob_positive",
                "negative": "prob_negative",
                "neutral" : "prob_neutral",
            }
            c1, c2, c3 = st.columns(3)
            for col_widget, (sent, prob_col) in zip(
                    [c1, c2, c3], conf_col.items()):
                sub = valid[valid["sentiment"] == sent][prob_col].dropna()
                if not sub.empty:
                    col_widget.metric(
                        f"{SENTIMENT_EMOJI[sent]} {sent.capitalize()} "
                        f"avg confidence",
                        f"{sub.mean():.1%}",
                    )

            # ── Sample predictions ────────────────────────────────────────
            st.subheader("Sample Predictions")
            input_label = st.session_state.get("bulk_input_label", text_col)
            show_sent = st.selectbox(
                "Filter by sentiment",
                ["All", "positive", "negative", "neutral"],
                key="dash_filter",
            )
            display_df = valid if show_sent == "All" else valid[valid["sentiment"] == show_sent]
            # text_col is always "input_text" now; guard in case session state
            # was set by an older run before this fix.
            show_cols = [c for c in [text_col, "sentiment",
                                     "prob_negative", "prob_neutral", "prob_positive"]
                         if c in display_df.columns]
            renamed = display_df[show_cols].rename(
                columns={text_col: input_label}
            )
            st.dataframe(renamed.head(20), use_container_width=True)


# ===========================================================================
# TAB 4 – Model Comparison
# ===========================================================================
with tab4:
    st.header("Model Comparison (Test-Set Evaluation)")
    st.markdown(
        "All metrics come from the **held-out test set** in `prepare_features.py` "
        "and `train_models.py`. No tuning was performed using test results."
    )
    st.markdown(
        "> **Primary metric: Macro F1** – unweighted average across all 3 classes. "
        "Accuracy is misleading here because the positive class is ~79% of the data."
    )

    # ── Overall metrics table ─────────────────────────────────────────────
    st.subheader("Overall Metrics")

    metrics_rows = []
    for variant, key, name, acc, mf1, wf1 in EVAL_METRICS:
        metrics_rows.append({
            "Variant" : variant.capitalize(),
            "Model"   : name,
            "Accuracy": f"{acc:.4f}",
            "Macro F1": f"{mf1:.4f}",
            "Weighted F1": f"{wf1:.4f}",
        })

    metrics_df = pd.DataFrame(metrics_rows)

    # Highlight best Macro F1
    best_idx = max(range(len(EVAL_METRICS)), key=lambda i: EVAL_METRICS[i][4])
    best_key = f"{EVAL_METRICS[best_idx][0]}/{EVAL_METRICS[best_idx][1]}"

    def highlight_best(row):
        label = f"{row['Variant'].lower()}/{[k for _, k, n, *_ in EVAL_METRICS if n == row['Model']][0]}"
        if label == best_key:
            return [
                "background-color: #d4edda; color: #155724; font-weight: bold"
            ] * len(row)
        return [""] * len(row)

    st.dataframe(
        metrics_df.style.apply(highlight_best, axis=1),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("🟢 Green row = best Macro F1 overall (combined / LR default, 0.7704)")

    # ── Bar chart – Macro F1 ─────────────────────────────────────────────
    st.subheader("Macro F1 by Model and Variant")
    chart_df = pd.DataFrame([
        {
            "Label": f"{v.capitalize()}\n{n}",
            "Macro F1": mf1,
        }
        for v, k, n, acc, mf1, wf1 in EVAL_METRICS
    ])
    st.bar_chart(chart_df.set_index("Label")["Macro F1"],
                 color=["#5b8db8"], height=320)

    # ── Per-class F1 table ───────────────────────────────────────────────
    st.subheader("Per-Class F1 Scores")
    per_class_rows = []
    for variant, key, name, acc, mf1, wf1 in EVAL_METRICS:
        f1s = PER_CLASS_F1[f"{variant}/{key}"]
        per_class_rows.append({
            "Variant"  : variant.capitalize(),
            "Model"    : name,
            "Negative F1": f"{f1s['negative']:.2f}",
            "Neutral F1" : f"{f1s['neutral']:.2f}",
            "Positive F1": f"{f1s['positive']:.2f}",
        })
    st.dataframe(pd.DataFrame(per_class_rows),
                 use_container_width=True, hide_index=True)

    st.markdown(
        "**Key observation:** `neutral` F1 is the weakest across all models "
        "(0.20–0.47). The balanced LR variant improves neutral recall at the "
        "cost of overall accuracy. The combined-text variant consistently "
        "outperforms the summary-only variant."
    )

    # ── Notes ────────────────────────────────────────────────────────────
    with st.expander("ℹ️ Notes on methodology"):
        st.markdown("""
**Train/test split**
- `StratifiedGroupKFold(n_splits=5)`, grouping by exact tokenised text.
- Identical texts never appear in both train and test.
- Split is 80% train / 20% test.

**TF-IDF settings**
- `max_features=20,000`, `min_df=5`, `sublinear_tf=True`, `ngram_range=(1,2)`
- Fitted on training data only; test data was transformed without refitting.

**Label imbalance**
- Positive: ~79%, Negative: ~15%, Neutral: ~5%
- `lr_bal` uses `class_weight="balanced"` to up-weight minority classes.

**Label provenance**
- Sentiment labels are strongly correlated with star ratings.
  The original annotation methodology is unverified.
  See `dataset/cleaned/cleaning_report.txt` for details.
        """)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "SentimentIQ – Flipkart product review sentiment analysis  |  "
    "Data pipeline: clean_data.py → nlp_preprocessing.py → "
    "prepare_features.py → train_models.py → app.py"
)