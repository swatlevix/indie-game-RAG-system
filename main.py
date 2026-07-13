from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_pipeline import run_rag_pipeline

app = FastAPI(title="Gaming Knowledge Production RAG Engine")

class QueryRequest(BaseModel):
    question: str

class Citation(BaseModel):
    source_file: str
    content_snippet: str

class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/v1/query", response_model=QueryResponse)
async def query_rag_system(payload: QueryRequest):
    try:
        answer, citations, _ = run_rag_pipeline(payload.question)
        return QueryResponse(
            answer=answer,
            citations=[Citation(**c) for c in citations],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))