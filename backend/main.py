
from fastapi import FastAPI, HTTPException

from backend.schemas import EvaluationInput
from backend.database import create_table, save_evaluation
from backend.services.retrieval import retrieve_references


app = FastAPI(
    title="AI Hallucination Detection System",
    description="AI Response Evaluation and Hallucination Detection API",
    version="1.1.0"
)

create_table()


@app.get("/")
def home():

    return {
        "message": "AI Hallucination Detection API is running!"
    }


@app.post("/retrieve")
def search_references(question: str):

    if len(question.strip()) < 3:
        raise HTTPException(
            status_code=400,
            detail="Question must contain at least 3 characters."
        )

    try:

        references = retrieve_references(question)

        return {
            "question": question,
            "total_references": len(references),
            "references": references
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Reference retrieval failed: {str(error)}"
        )


@app.post("/evaluate")
def submit_evaluation(data: EvaluationInput):

    try:

        # Save user submission
        evaluation_id = save_evaluation(data)

        # Retrieve reference evidence
        references = retrieve_references(data.question)

        return {
            "message": "Evaluation submitted successfully",
            "evaluation_id": evaluation_id,
            "question": data.question,
            "ai_response": data.ai_response,
            "reference_answer": data.reference_answer,
            "source_document": data.source_document,
            "retrieved_references": references,
            "total_references": len(references),
            "status": "Submitted - awaiting AI evaluation"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Evaluation submission failed: {str(error)}"
        )
