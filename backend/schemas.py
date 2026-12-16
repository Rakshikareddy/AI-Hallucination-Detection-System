
from pydantic import BaseModel, Field
from typing import Optional


class EvaluationInput(BaseModel):

    question: str = Field(
        ...,
        min_length=3,
        description="User's question"
    )

    ai_response: str = Field(
        ...,
        min_length=3,
        description="AI-generated response"
    )

    reference_answer: Optional[str] = None

    source_document: Optional[str] = None
