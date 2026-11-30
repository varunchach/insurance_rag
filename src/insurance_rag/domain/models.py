"""Typed API inputs and graph state; no document-specific rules."""
from typing import Annotated, Any, Literal, TypedDict
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["vector", "lexical", "hybrid"] = "hybrid"
    k: Annotated[StrictInt, Field(ge=1, le=10)] = 5
    agent: StrictBool = False

    @field_validator("question")
    @classmethod
    def meaningful_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank")
        return value.strip()

class RAGState(TypedDict, total=False):
    request: QueryRequest
    query: str
    round: int
    documents: list[Any]
    evidence: list[dict]
    ranking: list[dict]
    candidate: dict
    answer: dict
    trace: list[dict]
    error: dict

class GraphExecutionError(RuntimeError):
    def __init__(self, error: dict, trace: list[dict]):
        super().__init__(error["message"])
        self.error = error
        self.trace = trace
