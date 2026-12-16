
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="AI Hallucination Detector",
    page_icon="🤖",
    layout="centered"
)

# Application title
st.title("🤖 AI Hallucination Detection System")

st.write(
    "Evaluate AI-generated responses "
    "for relevance, accuracy and reliability."
)

st.divider()

st.header("Submit Your Response")

# Input form
with st.form("evaluation_form"):

    question = st.text_area(
        "Enter your Question *",
        placeholder="Enter your question here..."
    )

    ai_response = st.text_area(
        "Enter AI-generated Response *",
        placeholder="Paste the AI response here..."
    )

    reference_answer = st.text_area(
        "Reference Answer (Optional)",
        placeholder="Enter the correct reference answer..."
    )

    source_document = st.text_area(
        "Source Document (Optional)",
        placeholder="Paste supporting information..."
    )

    submitted = st.form_submit_button(
        "Submit for Evaluation"
    )

# Process submission
if submitted:

    if not question.strip() or not ai_response.strip():
        st.error("Please enter both question and AI response.")

    else:

        payload = {
            "question": question,
            "ai_response": ai_response,
            "reference_answer": reference_answer or None,
            "source_document": source_document or None
        }

        try:
            response = requests.post(
                "http://127.0.0.1:8000/evaluate",
                json=payload,
                timeout=30
            )

            if response.status_code == 200:

                result = response.json()

                st.success("Evaluation submitted successfully!")

                st.subheader("Submission Details")

                st.write(
                    "Evaluation ID:",
                    result["evaluation_id"]
                )

                st.write("Question:", result["question"])

                st.write(
                    "AI Response:",
                    result["ai_response"]
                )

                st.info(
                    "Your submission has been stored. "
                    "Hallucination analysis will be added "
                    "in the next implementation phase."
                )

            else:
                st.error(
                    f"Submission failed: {response.text}"
                )

        except requests.exceptions.RequestException as error:
            st.error(
                f"Could not connect to backend: {error}"
            )
