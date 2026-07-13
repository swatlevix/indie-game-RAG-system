import os
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = "embeddinggemma"
EMBEDDING_DIM = 768
CHAT_MODEL = "gemma4:31b-cloud"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

MATCH_THRESHOLD = 0.3
MATCH_COUNT = 3

CHAT_TEMPERATURE = 0.5

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")