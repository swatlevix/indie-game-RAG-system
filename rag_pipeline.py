from typing import Any
import ollama
from config import CHAT_MODEL, CHAT_TEMPERATURE, MATCH_COUNT, MATCH_THRESHOLD
from db import get_supabase
from embedding import embed_text

def retrieve(query_vector: list[float], threshold: float = MATCH_THRESHOLD, count: int = MATCH_COUNT) -> list[dict[str, Any]]:
    """Retrieve nearest text segments using Supabase RPC vector search."""
    supabase = get_supabase()
    result = supabase.rpc(
        "match_documents",
        {
            "query_embedding": query_vector,
            "match_threshold": threshold,
            "match_count": count,
        },
    ).execute()
    return result.data or []

def run_rag_pipeline(user_query: str, threshold: float = MATCH_THRESHOLD, count: int = MATCH_COUNT) -> tuple[str, list[dict[str, str]], list[dict[str, Any]]]:
    """Embed, retrieve close contexts, and formulate an objective grounded answer."""
    query_vector = embed_text(user_query)
    matches = retrieve(query_vector, threshold=threshold, count=count)

    if not matches:
        return "I don't know.", [], []

    context_blocks: list[str] = []
    citations: list[dict[str, str]] = []
    
    for row in matches:
        content = row.get("content", "")
        source_file = row.get("source_file", "unknown")
        context_blocks.append(content)
        citations.append({"source_file": source_file, "content_snippet": content})

    context = "\n---\n".join(context_blocks)
    
    system_instruction = f"""Answer the question based ONLY on the provided context block below.
If the answer is unknown or not directly supported by the context, say 'I don't know'.
Do not use outside knowledge. Do not speculate.

Context:
{context}
"""

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_query},
        ],
        options={"temperature": CHAT_TEMPERATURE},
    )
    answer = response["message"]["content"]
    return answer, citations, matches