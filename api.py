from fastapi import FastAPI
from pydantic import BaseModel

from rag.pipeline import retrieve, build_prompt, ask_llm

app = FastAPI(
    title="Assistant RAG – Documents de la commune",
    description="Pose une question, reçois une réponse sourcée.",
)


class Question(BaseModel):
    question: str


class Source(BaseModel):
    source: str
    title: str
    page: int


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health():
    """Check that the API is running."""
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(body: Question):
    """Answer a question from the indexed documents."""
    passages = retrieve(body.question)
    answer = ask_llm(build_prompt(body.question, passages))
    sources = [Source(source=m["source"], title=m["title"], page=m["page"])
               for _, m in passages]
    return Answer(answer=answer, sources=sources)