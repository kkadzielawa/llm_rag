from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = False


class IngestResponse(BaseModel):
    status: str
    message: str


class RagSearchRequest(BaseModel):
    query: str = Field(min_length=1)


class RagSearchResponse(BaseModel):
    query: str
    hit: bool
    context: str
    matches: list[dict]

