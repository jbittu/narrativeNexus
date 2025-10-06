# app.py
import streamlit as st
import joblib
from text_processing import preprocess_series  


pipeline = joblib.load("../../models/topic_classifier.pkl")

st.title("📝 Topic Classifier App")
st.write("Paste text below to classify it into one of the categories.")


user_input = st.text_area("Enter your text:", height=150)

if st.button("Predict Category"):
    if user_input.strip():
        
        processed_text = preprocess_series([user_input])[0]
        prediction = pipeline.predict([processed_text])[0]
        st.success(f"**Predicted Category:** {prediction}")
    else:
        st.warning("⚠️ Please enter some text before predicting.")


st.subheader("Try Some Examples")
examples = [
    "The new graphics card from NVIDIA has amazing performance for 3D rendering.",
    "God does not exist, and religion is just a human creation.",
    "The new Windows update has caused issues with drivers.",
    "NASA discovered water on Mars, confirming planetary research findings."
]

if st.button("Run on Example Texts"):
    processed_examples = preprocess_series(examples)
    predictions = pipeline.predict(processed_examples)
    for text, label in zip(examples, predictions):
        st.markdown(f"**Text:** {text}\n\n👉 Predicted: `{label}`\n")
