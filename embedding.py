import requests
from config import EMBEDDING_MODEL, OLLAMA_BASE_URL

def health_check() -> bool:
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False

def embed_text(text: str) -> list[float]:
    payload = {"model": EMBEDDING_MODEL, "input": text}
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json=payload,
        timeout=120,
    )
    if not response.ok:
        try:
            err = response.json().get("error", response.text)
        except ValueError:
            err = response.text
        raise RuntimeError(f"Ollama embedding failed: {err}")

    data = response.json()
    embeddings = data.get("embeddings", [])
    if not embeddings:
        raise ValueError("Ollama returned no embeddings")
    return [float(v) for v in embeddings[0]]