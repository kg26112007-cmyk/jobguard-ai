from pathlib import Path

import joblib
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model_files"
THRESHOLD = 0.5
MIN_CHARS = 30
MAX_CHARS = 20000
TOP_N = 8

st.set_page_config(page_title="JobGuard AI", layout="centered")


@st.cache_resource
def load_model():
    """Load the model files once and reuse them."""
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    model = joblib.load(MODEL_DIR / "model.joblib")
    words = vectorizer.get_feature_names_out()
    return vectorizer, model, words


def analyze(text):
    """Return the fraud score and the words that pushed the result."""
    vectorizer, model, words = load_model()
    vec = vectorizer.transform([text])
    score = float(model.predict_proba(vec)[0][1])

    row = vec.tocoo()
    influence = row.data * model.coef_[0][row.col]
    pairs = sorted(zip(influence, row.col), key=lambda p: p[0])

    toward_genuine = [words[c] for i, c in pairs if i < 0][:TOP_N]
    toward_fraud = [words[c] for i, c in reversed(pairs) if i > 0][:TOP_N]
    return score, toward_fraud, toward_genuine


def word_list(items):
    if not items:
        return "None found."
    return "\n".join(f"- {w}" for w in items)


st.title("JobGuard AI")
st.write("Paste a job posting to check whether it looks genuine or fraudulent.")

text = st.text_area(
    "Job posting text",
    height=260,
    placeholder="Paste the job title, description, requirements and benefits here...",
)

if st.button("Analyze", type="primary"):
    cleaned = text.strip()

    if len(cleaned) < MIN_CHARS:
        st.warning(f"Please paste at least {MIN_CHARS} characters of job text.")
    elif len(cleaned) > MAX_CHARS:
        st.warning(f"The text is too long. Please keep it under {MAX_CHARS:,} characters.")
    else:
        try:
            with st.spinner("Analyzing..."):
                score, fraud_words, genuine_words = analyze(cleaned)
        except Exception as e:
            # Details go to the terminal for us; the user sees a safe message.
            print(f"Analysis error: {e!r}")
            st.error("Something went wrong while analyzing the text. Please try again.")
        else:
            if score >= THRESHOLD:
                st.error("Prediction: likely fraudulent")
            else:
                st.success("Prediction: likely genuine")

            st.metric("Model score (0 to 1)", f"{score:.3f}")
            st.caption(
                "The score is the model's confidence from its training. "
                "It is not a verified probability that this job is a scam."
            )

            left, right = st.columns(2)
            with left:
                st.subheader("Pushed toward fraud")
                st.markdown(word_list(fraud_words))
            with right:
                st.subheader("Pushed toward genuine")
                st.markdown(word_list(genuine_words))

            st.warning(
                "This model can make mistakes. One suspicious word is not proof of fraud. "
                "Always verify the job and the employer through independent sources "
                "before sharing personal details or paying anything."
            )