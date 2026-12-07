from pydantic import BaseModel, Field
from typing import Literal



# Outgoing response
class QueryResponse(BaseModel):

    query: str

    response: str

    source: str

    visited_sources: list[str]

    iteration_count: int

    references: list[str]

# Incoming request
class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(max_length=10000)

class QueryRequest(BaseModel):

    query: str = Field(min_length=1, max_length=2000)

    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20
    )

class MedicalAPIResponse(BaseModel):
    status: str
    query: str
    standalone_query: str
    answer: str
    source: str | None = None

    references: list[str] = Field(
        default_factory=list
    )

    iteration_count: int = 0

    visited_sources: list[str] = Field(
        default_factory=list
    )

    disclaimer: str
    
# class QueryRequest(BaseModel):
#     query: str = Field(min_length=1, max_length=2000)

# class QueryRequest(BaseModel):

#     query: str = Field(
#         min_length=1,
#         max_length=2000
#     )