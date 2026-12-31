from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from reviewlens.config import METRICS_PATH, MODEL_PATH

st.set_page_config(page_title="ReviewLens | Sentiment Analyzer", page_icon="🔎", layout="wide")

st.title("🔎 ReviewLens")
st.subheader("NLP-Powered Review Sentiment Analyzer")
st.write("Explore whether a written review expresses a positive or negative opinion.")

if not MODEL_PATH.exists():
    st.warning("The trained model is not available yet. Complete the setup and run the training command first.")
    st.code("python -m reviewlens.download_data\npython -m reviewlens.train", language="bash")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

left, right = st.columns([3, 2])
with left:
    st.markdown("### Analyze a review")
    review = st.text_area(
        "Paste a movie review",
        height=180,
        placeholder="Example: The performances were excellent and the story kept me interested...",
    )
    if st.button("Analyze sentiment", type="primary", disabled=not review.strip()):
        prediction = model.predict([review])[0]
        if prediction == "positive":
            st.success("Predicted sentiment: POSITIVE")
        else:
            st.error("Predicted sentiment: NEGATIVE")
        st.caption("This is a model prediction, not a measure of how certain or correct the model is.")

with right:
    st.markdown("### What this demo does")
    st.markdown(
        "- Cleans review text\n"
        "- Converts text into TF-IDF features\n"
        "- Uses a trained machine-learning pipeline\n"
        "- Predicts positive or negative sentiment"
    )
    st.info("The model is trained on IMDb movie reviews. Predictions on other types of reviews may be less reliable.")

st.divider()
st.markdown("### Batch analysis")
st.write("Upload a CSV file containing a column named `review` to classify multiple reviews.")
upload = st.file_uploader("Upload review CSV", type=["csv"])
if upload is not None:
    try:
        batch_df = pd.read_csv(upload)
        if "review" not in batch_df.columns:
            st.error("Your CSV must contain a column named 'review'.")
        else:
            batch_df["predicted_sentiment"] = model.predict(batch_df["review"].fillna("").astype(str))
            st.dataframe(batch_df.head(100), use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="reviewlens_predictions.csv",
                mime="text/csv",
            )
    except Exception as exc:
        st.error(f"Could not process this file: {exc}")

if METRICS_PATH.exists():
    with st.expander("Model evaluation details"):
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.write(f"Selected model: **{metrics['selected_model']}**")
        m = metrics["test_metrics"]
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{m['accuracy']:.3f}")
        b.metric("Precision", f"{m['precision']:.3f}")
        c.metric("Recall", f"{m['recall']:.3f}")
        d.metric("F1-score", f"{m['f1']:.3f}")
        st.caption("Metrics are generated locally after you run the training script.")

st.caption("ReviewLens is an educational baseline. It classifies overall sentiment and does not identify specific product issues or aspects.")
